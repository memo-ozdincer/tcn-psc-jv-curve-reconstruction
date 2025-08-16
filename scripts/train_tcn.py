#!/usr/bin/env python3
import argparse, json, os, math
from pathlib import Path
import numpy as np, pandas as pd, joblib, torch
import torch.nn as nn
import pytorch_lightning as pl
from torch.utils.data import Dataset, DataLoader
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler
from src.utils.data import (
    COLNAMES,
    build_coarse_grid,
    build_interpolator,
    make_slice,
    scale_by_isc,
    curvature_weights,
)
from src.utils.transforms import get_param_transformer
from src.models.tcn_core import TCNBackbone
from scipy.interpolate import PchipInterpolator


# -------- Stage-1: Vmpp prediction (hybrid + param-only + isotonic + FF blend) --------
def vmpp_pred_for_ids(sids, params_df_valid, scalars_used, art_dir: Path):
    param_tf_pred = joblib.load(art_dir / "feature_transformer.joblib")
    Xp = param_tf_pred.transform(params_df_valid.loc[sids, COLNAMES])

    S = scalars_used.loc[sids, ["Isc", "Voc", "FF"]]
    Xs = np.c_[
        S["Isc"].values,
        S["Voc"].values,
        S["FF"].values,
        (S["Voc"] * S["FF"]).values,
    ].astype(np.float32)

    m_h = joblib.load(art_dir / "vmpp_model_hybrid.joblib")
    m_p = joblib.load(art_dir / "vmpp_model_param.joblib")
    ph = m_h.predict(np.concatenate([Xp, Xs], axis=1))
    pp = m_p.predict(Xp)

    ch = joblib.load(art_dir / "vmpp_calib_hybrid.joblib")
    cp = joblib.load(art_dir / "vmpp_calib_param.joblib")
    ph = ch.predict(ph)
    pp = cp.predict(pp)

    a, b = np.load(art_dir / "vmpp_blend.npy")
    w = 1.0 / (1.0 + np.exp(-(a * S["FF"].values + b)))
    blend = w * ph + (1.0 - w) * pp

    cf = joblib.load(art_dir / "vmpp_calib_final.joblib")
    out = cf.predict(blend)
    return np.clip(out, 0.0, 0.995 * S["Voc"].values).astype(np.float32)


# -------- Dataset / loss helpers (unchanged in spirit) --------
class SimpleDS(Dataset):
    def __init__(self, Xc, v, y, w, isc, vmpp, ff, sids):
        self.Xc, self.v, self.y, self.w = Xc, v, y, w
        self.isc, self.vmpp, self.ff = isc, vmpp, ff
        self.sids = sids

    def __len__(self): return len(self.v)

    def __getitem__(self, i):
        return {
            "Xc": self.Xc[i],
            "v": self.v[i],
            "y": self.y[i],
            "w": self.w[i],
            "isc": self.isc[i],
            "vmpp": self.vmpp[i],
            "ff": self.ff[i],
            "sid": int(self.sids[i]),
        }


def gaussian_knee_weights(v, vmpp, ff, k=1.2):
    sigma_frac = 0.05 + 0.20 * (1.0 - ff.clamp(0, 1)).unsqueeze(1)  # (B,1)
    vmax = torch.clamp(v.max(dim=1, keepdim=True).values, min=1e-6)
    sigma = sigma_frac * vmax
    return 1.0 + k * torch.exp(-0.5 * ((v - vmpp.unsqueeze(1)) / sigma).pow(2))


def soft_vmpp(v, y, tau=60.0):
    p = v * y
    w = torch.softmax(tau * p, dim=1)
    return (w * v).sum(dim=1)


def data_huber(yhat, y, base_w, v, vmpp, ff, delta=0.015):
    knee_w = gaussian_knee_weights(v, vmpp, ff)
    w = base_w * knee_w
    r = (yhat - y).abs()
    quad = torch.clamp(r, max=delta)
    lin = r - quad
    return ((0.5 * quad**2 + delta * lin) * w).mean()


def physics_loss(yhat, y, v, w, vmpp_feat, ff_feat, lw):
    data = data_huber(yhat, y, w, v, vmpp_feat, ff_feat, delta=0.015)
    mono = torch.relu(yhat[:, 1:] - yhat[:, :-1]).pow(2).mean()
    curv = torch.abs(yhat[:, :-2] - 2 * yhat[:, 1:-1] + yhat[:, 2:]).mean()

    d_pred = yhat[:, 1:] - yhat[:, :-1]
    d_true = y[:, 1:] - y[:, :-1]
    slope = torch.mean(torch.abs(d_pred - d_true))

    idx = torch.argmin((v - vmpp_feat.unsqueeze(1)).abs(), dim=1)
    i0 = torch.clamp(idx - 1, 0, v.shape[1] - 2)
    i1 = torch.clamp(idx + 1, 1, v.shape[1] - 1)
    s_hat = (yhat.gather(1, i1.unsqueeze(1)) - yhat.gather(1, i0.unsqueeze(1))) / (
        v.gather(1, i1.unsqueeze(1)) - v.gather(1, i0.unsqueeze(1)) + 1e-6
    )
    s_true = (y.gather(1, i1.unsqueeze(1)) - y.gather(1, i0.unsqueeze(1))) / (
        v.gather(1, i1.unsqueeze(1)) - v.gather(1, i0.unsqueeze(1)) + 1e-6
    )
    knee_slope = (s_hat - s_true).abs().mean()

    v_mpp_hat = soft_vmpp(v, yhat, tau=60.0)
    mpp_align = torch.mean((v_mpp_hat - vmpp_feat).abs())
    jsc_pen = (yhat[:, 0] - y[:, 0]).pow(2).mean()
    voc_pen = torch.relu(yhat[:, -1]).pow(2).mean()

    return (
        lw["mse"] * data
        + 0.004 * curv
        + 0.018 * slope
        + 0.010 * mpp_align
        + 0.008 * knee_slope
        + lw["mono"] * mono
        + 0.008 * jsc_pen
        + 0.002 * voc_pen
    )


class TCNSystem(pl.LightningModule):
    def __init__(self, in_dim, cfg, steps_per_epoch, max_epochs):
        super().__init__()
        self.save_hyperparameters(cfg)
        self.steps_per_epoch = steps_per_epoch
        self.max_epochs = max_epochs
        self.backbone = TCNBackbone(in_dim, cfg)

    def forward(self, Xc, v):
        return self.backbone(Xc, v)

    def _step(self, b, name):
        yhat = self(b["Xc"], b["v"])
        loss = physics_loss(
            yhat, b["y"], b["v"], b["w"], b["vmpp"], b["ff"], self.hparams["loss_w"]
        )
        self.log(name, loss, prog_bar=("val" in name), batch_size=len(b["v"]))
        return loss

    def training_step(self, b, _): return self._step(b, "train_loss")
    def validation_step(self, b, _): return self._step(b, "val_loss")
    def test_step(self, b, _): return self._step(b, "test_loss")

    def configure_optimizers(self):
        opt = torch.optim.AdamW(self.parameters(), lr=5.5e-3, weight_decay=5.4e-5)
        sch = torch.optim.lr_scheduler.OneCycleLR(
            opt,
            max_lr=5.5e-3,
            steps_per_epoch=self.steps_per_epoch,
            epochs=self.max_epochs,
            pct_start=0.15,
            anneal_strategy="cos",
        )
        return {"optimizer": opt, "lr_scheduler": {"scheduler": sch, "interval": "step"}}


# -------- Utilities specific to oracle-free training --------
def _build_slices_for_split(
    sids, vmpp_vec, iv_data, scalars, v_coarse, seq_len=8, n_pre=3, n_post=4
):
    """Return (kept_ids, v_slices, i_slices, isc_vals) using *predicted* Vmpp anchors."""
    kept_ids, v_list, i_list, isc_list = [], [], [], []
    for sid, vm in zip(sids, vmpp_vec):
        pi = build_interpolator(v_coarse, iv_data[sid])
        voc = float(scalars.loc[sid, "Voc"])
        isc = float(scalars.loc[sid, "Isc"])
        v_slice, i_slice = make_slice(
            pi, float(voc), float(vm), seq_len=seq_len, n_pre=n_pre, n_post=n_post, anchor=True
        )
        if v_slice is None:
            continue
        kept_ids.append(sid)
        v_list.append(v_slice.astype(np.float32))
        i_list.append(i_slice.astype(np.float32))
        isc_list.append(np.float32(isc))
    if not kept_ids:
        raise RuntimeError("No valid slices could be built for this split.")
    return (
        np.array(kept_ids, dtype=int),
        np.stack(v_list).astype(np.float32),
        np.stack(i_list).astype(np.float32),
        np.array(isc_list, dtype=np.float32),
    )


def _scale_and_weights(i_slices, isc_vals):
    _, i_scaled = zip(*[scale_by_isc(c, s) for c, s in zip(i_slices, isc_vals)])
    i_scaled = np.stack(i_scaled).astype(np.float32)
    w = curvature_weights(i_scaled)
    return i_scaled, w


def _vec_by_ids(all_ids, all_vals, pick_ids):
    ser = pd.Series(all_vals, index=all_ids)
    return ser.loc[pick_ids].to_numpy(dtype=np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--artifacts-dir", default="./artifacts")
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--precision", default="16-mixed", choices=["16-mixed", "32-true"])
    args = ap.parse_args()

    pl.seed_everything(args.seed, workers=True)
    data_dir = Path(args.data_dir)
    art_dir = Path(args.artifacts_dir)
    art_dir.mkdir(parents=True, exist_ok=True)

    # Base data
    params_df_all = pd.read_csv(data_dir / "LHS_parameters_m.txt", header=None, names=COLNAMES)
    iv_data = np.loadtxt(data_dir / "iV_m.txt", delimiter=",")
    scalars_df = pd.read_parquet(art_dir / "scalars.parquet")
    splits_df = pd.read_parquet(art_dir / "splits.parquet")

    params_df_valid_all = params_df_all.iloc[scalars_df.index.values].copy()
    params_df_valid_all["sample_id"] = scalars_df.index.values
    params_df_valid_all = params_df_valid_all.set_index("sample_id").sort_index()

    v_coarse = build_coarse_grid()

    # Split IDs
    train_sids = splits_df.index[splits_df["split"].eq("train")].tolist()
    val_sids = splits_df.index[splits_df["split"].eq("val")].tolist()
    test_sids = splits_df.index[splits_df["split"].eq("test")].tolist()

    params_df_valid = params_df_valid_all
    scalars_used = scalars_df

    # --- Stage-1: predicted Vmpp for ALL splits (only source of Vmpp)
    vmpp_tr_pred = vmpp_pred_for_ids(train_sids, params_df_valid, scalars_used, art_dir)
    vmpp_va_pred = vmpp_pred_for_ids(val_sids, params_df_valid, scalars_used, art_dir)
    vmpp_te_pred = vmpp_pred_for_ids(test_sids, params_df_valid, scalars_used, art_dir)

    # Optional tiny TRAIN noise on predicted Vmpp (robustness)
    rng = np.random.default_rng(args.seed)
    voc_tr = scalars_used.loc[train_sids, "Voc"].to_numpy(dtype=np.float32)
    mask_noise = rng.random(len(train_sids)) < 0.25
    noise = rng.normal(0.0, 0.015, size=len(train_sids))
    vmpp_tr_pred_noisy = vmpp_tr_pred.copy()
    vmpp_tr_pred_noisy[mask_noise] = np.clip(
        vmpp_tr_pred[mask_noise] + noise[mask_noise], 0.0, 0.995 * voc_tr[mask_noise]
    )

    # --- Build slices for each split using *predicted* Vmpp anchors
    ids_tr, v_tr, i_tr, isc_tr = _build_slices_for_split(
        train_sids, vmpp_tr_pred_noisy, iv_data, scalars_used, v_coarse
    )
    ids_va, v_va, i_va, isc_va = _build_slices_for_split(
        val_sids, vmpp_va_pred, iv_data, scalars_used, v_coarse
    )
    ids_te, v_te, i_te, isc_te = _build_slices_for_split(
        test_sids, vmpp_te_pred, iv_data, scalars_used, v_coarse
    )

    y_tr, w_tr = _scale_and_weights(i_tr, isc_tr)
    y_va, w_va = _scale_and_weights(i_va, isc_va)
    y_te, w_te = _scale_and_weights(i_te, isc_te)

    # --- Feature transformers (fit TRAIN ids actually used)
    param_tf_tcn = get_param_transformer(COLNAMES)
    Xp_tr = param_tf_tcn.fit_transform(params_df_valid.loc[ids_tr, COLNAMES])
    Xp_va = param_tf_tcn.transform(params_df_valid.loc[ids_va, COLNAMES])
    Xp_te = param_tf_tcn.transform(params_df_valid.loc[ids_te, COLNAMES])

    # Scalar blocks (I_ref + Vmpp_feat + Voc + FF) → fit/train only
    def build_scalar_df(ids, i_slices_block, vmpp_feat_vec):
        return pd.DataFrame(
            {
                "I_ref": i_slices_block[:, 0].astype(np.float32),
                "Vmpp_feat": vmpp_feat_vec.astype(np.float32),
                "Voc": scalars_used.loc[ids, "Voc"].to_numpy(dtype=np.float32),
                "FF": scalars_used.loc[ids, "FF"].to_numpy(dtype=np.float32),
            },
            index=ids,
        )

    Xs_tr_df = build_scalar_df(ids_tr, i_tr, _vec_by_ids(train_sids, vmpp_tr_pred_noisy, ids_tr))
    Xs_va_df = build_scalar_df(ids_va, i_va, _vec_by_ids(val_sids, vmpp_va_pred, ids_va))
    Xs_te_df = build_scalar_df(ids_te, i_te, _vec_by_ids(test_sids, vmpp_te_pred, ids_te))

    scaler = Pipeline([("mm", MinMaxScaler(feature_range=(-1, 1)))])
    Xs_tr = scaler.fit_transform(Xs_tr_df)
    Xs_va = scaler.transform(Xs_va_df)
    Xs_te = scaler.transform(Xs_te_df)

    # Persist transformers for inference
    joblib.dump(param_tf_tcn, art_dir / "param_tf_tcn.joblib")
    joblib.dump(scaler, art_dir / "scalar_tf.joblib")

    # --- Pack tensors
    def pack_split(ids, Xp, Xs, v, y, w, isc, vmpp_feat_vec):
        Xc = np.concatenate([Xp, Xs], axis=1).astype(np.float32)
        ff_vec = scalars_used.loc[ids, "FF"].to_numpy(dtype=np.float32)
        return (
            torch.from_numpy(Xc),
            torch.from_numpy(v),
            torch.from_numpy(y),
            torch.from_numpy(w),
            torch.from_numpy(isc),
            torch.from_numpy(vmpp_feat_vec.astype(np.float32)),
            torch.from_numpy(ff_vec),
            np.array(ids, dtype=int),
        )

    Xc_tr, v_tr_t, y_tr_t, w_tr_t, isc_tr_t, vmpp_tr_t, ff_tr_t, sids_tr = pack_split(
        ids_tr, Xp_tr, Xs_tr, v_tr, y_tr, w_tr, isc_tr, _vec_by_ids(train_sids, vmpp_tr_pred_noisy, ids_tr)
    )
    Xc_va, v_va_t, y_va_t, w_va_t, isc_va_t, vmpp_va_t, ff_va_t, sids_va = pack_split(
        ids_va, Xp_va, Xs_va, v_va, y_va, w_va, isc_va, _vec_by_ids(val_sids, vmpp_va_pred, ids_va)
    )
    Xc_te, v_te_t, y_te_t, w_te_t, isc_te_t, vmpp_te_t, ff_te_t, sids_te = pack_split(
        ids_te, Xp_te, Xs_te, v_te, y_te, w_te, isc_te, _vec_by_ids(test_sids, vmpp_te_pred, ids_te)
    )

    # --- DataLoaders
    bs = min(args.batch_size, len(Xc_tr))
    def mkdl(*tensors, shuffle):
        Xc, v, y, w, isc, vmpp, ff, sids_vec = tensors
        return DataLoader(
            SimpleDS(Xc, v, y, w, isc, vmpp, ff, sids_vec),
            batch_size=bs,
            shuffle=shuffle,
            num_workers=2,
            pin_memory=False,
            persistent_workers=False,
            prefetch_factor=2,
        )

    dl_tr = mkdl(Xc_tr, v_tr_t, y_tr_t, w_tr_t, isc_tr_t, vmpp_tr_t, ff_tr_t, sids_tr, shuffle=True)
    dl_va = mkdl(Xc_va, v_va_t, y_va_t, w_va_t, isc_va_t, vmpp_va_t, ff_va_t, sids_va, shuffle=False)
    dl_te = mkdl(Xc_te, v_te_t, y_te_t, w_te_t, isc_te_t, vmpp_te_t, ff_te_t, sids_te, shuffle=False)

    # --- Model & Trainer
    CFG = {
        "pchip": {"v_max": 1.4, "n_fine": 2000, "n_pre": 3, "n_post": 4, "seq_len": 8},
        "train": {"batch_size": bs, "max_epochs": args.epochs, "seed": args.seed},
        "model": {
            "dense_units": [256, 128, 128],
            "filters": 128,
            "kernel": 5,
            "dilations": [1, 2, 4, 8],
            "dropout": 0.05,
            "gaussian_bands": 18,
            "gaussian_sigma": 0.08,
        },
        "loss_w": {"mse": 0.98, "mono": 0.005, "excurv": 0.01, "excess_threshold": 0.8},
    }
    in_dim = Xc_tr.shape[1]
    steps_per_epoch = max(1, len(dl_tr))
    model = TCNSystem(in_dim, CFG, steps_per_epoch, args.epochs)

    if args.compile and hasattr(torch, "compile"):
        try:
            model = torch.compile(model, mode="default", fullgraph=False, dynamic=True)
            print("torch.compile enabled.")
        except Exception as e:
            print("torch.compile disabled (fallback):", repr(e))

    trainer = pl.Trainer(
        max_epochs=args.epochs,
        accelerator="gpu" if torch.cuda.is_available() else "cpu",
        devices=1,
        precision=args.precision,
        gradient_clip_val=1.0,
        callbacks=[
            pl.callbacks.EarlyStopping(monitor="val_loss", mode="min", patience=6),
            pl.callbacks.LearningRateMonitor(logging_interval="step"),
            pl.callbacks.ModelCheckpoint(
                dirpath=str(art_dir),
                filename="tcn",
                save_top_k=1,
                monitor="val_loss",
                mode="min",
            ),
        ],
        enable_progress_bar=True,
        enable_model_summary=False,
        log_every_n_steps=max(50, steps_per_epoch // 3),
    )

    trainer.fit(model, train_dataloaders=dl_tr, val_dataloaders=dl_va)
    trainer.test(model, dataloaders=dl_te)

    # =========================
    # EVALUATION & PLOTS (DEPLOY) — 6 random / 6 best / 6 worst
    # =========================
    plots_dir = art_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    def forward_safe(mdl, Xc, v):
        try:
            return mdl(Xc, v)
        except TypeError:
            return mdl(Xc, v)

    @torch.no_grad()
    def evaluate_and_plot(current_model, dl_test, ids_for_test, group_size=6, out_prefix="tcn"):
        current_model.eval()
        preds_denorm, trues_denorm, v_slices_list, sid_list = [], [], [], []

        for batch in dl_test:
            yhat_scaled = forward_safe(current_model, batch["Xc"], batch["v"])
            isc = batch["isc"].unsqueeze(1)
            yhat = ((yhat_scaled + 1.0) / 2.0) * isc
            ytrue = ((batch["y"] + 1.0) / 2.0) * isc
            preds_denorm.append(yhat.cpu().numpy())
            trues_denorm.append(ytrue.cpu().numpy())
            v_slices_list.append(batch["v"].cpu().numpy())
            sid_list += list(batch["sid"])

        preds = np.concatenate(preds_denorm, axis=0)
        trues = np.concatenate(trues_denorm, axis=0)
        v_slc = np.concatenate(v_slices_list, axis=0)
        sids = np.array(sid_list, dtype=int)

        # Scalar metrics
        from sklearn.metrics import r2_score, mean_squared_error
        mae = float(np.mean(np.abs(trues.ravel() - preds.ravel())))
        rmse = float(np.sqrt(((trues.ravel() - preds.ravel()) ** 2).mean()))
        r2_per = []
        for i in range(len(trues)):
            try:
                r2_per.append(r2_score(trues[i], preds[i]))
            except ValueError:
                r2_per.append(np.nan)
        r2_per = np.array(r2_per, dtype=np.float32)
        avg_r2 = float(np.nanmean(r2_per))
        q10, med, q90 = [float(x) for x in np.nanpercentile(r2_per, [10, 50, 90])]

        print(
            f"[TEST-DEPLOY] MAE={mae:.6f}  RMSE={rmse:.6f}  avg R²={avg_r2:.5f}  "
            f"R² percentiles: 10%={q10:.5f}, 50%={med:.5f}, 90%={q90:.5f}"
        )

        # Save metrics JSON
        (art_dir / "tcn_metrics.json").write_text(
            json.dumps(
                {
                    "test_deploy": {
                        "MAE": mae,
                        "RMSE": rmse,
                        "avg_R2": avg_r2,
                        "R2_p10": q10,
                        "R2_p50": med,
                        "R2_p90": q90,
                    }
                },
                indent=2,
            )
        )

        # pick indices
        N = len(r2_per)
        take = min(group_size, N)
        rng = np.random.default_rng(42)
        idx_random = rng.choice(np.arange(N), size=take, replace=False)
        idx_best = np.argsort(-r2_per)[:take]
        idx_worst = np.argsort(r2_per)[:take]
        groups = [("random", idx_random), ("best", idx_best), ("worst", idx_worst)]

        # reconstruct on fine grid
        v_coarse_local = build_coarse_grid()
        iv_full = np.loadtxt(data_dir / "iV_m.txt", delimiter=",")
        v_fine = np.linspace(0, 1.4, 2000)

        def plot_panel(name, idxs):
            rows = int(np.ceil(len(idxs) / 3))
            cols = 3
            import matplotlib.pyplot as plt

            fig, axes = plt.subplots(
                rows, cols, figsize=(5 * cols, 4.2 * rows), squeeze=False, constrained_layout=True
            )
            axes = axes.flatten()
            for i, k in enumerate(idxs):
                ax = axes[i]
                sid = sids[k]
                # ground truth (fine)
                pi_full = PchipInterpolator(v_coarse_local, iv_full[sid], extrapolate=False)
                y_fine = pi_full(v_fine)
                mask = ~np.isnan(y_fine)
                # predicted recon by PCHIP on the model slice
                try:
                    pred_recon = PchipInterpolator(v_slc[k], preds[k], extrapolate=False)(v_fine)
                except Exception:
                    pred_recon = np.full_like(v_fine, np.nan)

                ax.plot(v_fine[mask], y_fine[mask], "-", lw=2, label="Actual (fine)")
                ax.plot(v_fine, pred_recon, "--", lw=2, label="Pred (recon)")
                ax.plot(v_slc[k], trues[k], "o", ms=5, label="Actual pts")
                ax.plot(v_slc[k], preds[k], "x", ms=5, mew=2, label="Pred pts")
                ax.set_title(f"sid={sid}  R²={r2_per[k]:.4f}")
                ax.set_xlabel("Voltage (V)")
                ax.set_ylabel("Current")
                ax.grid(True, linestyle="--", alpha=0.5)
                ax.legend(loc="best", fontsize=9)
            for j in range(len(idxs), len(axes)):
                fig.delaxes(axes[j])
            out_file = plots_dir / f"{out_prefix}_samples_{name}_deploy.png"
            fig.savefig(out_file, dpi=150)
            plt.close(fig)
            print(f"Saved: {out_file}")

        for nm, ii in groups:
            plot_panel(nm, ii)

        # R² histogram
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(6, 4.2))
        ax.hist(r2_per[~np.isnan(r2_per)], bins=50, alpha=0.85)
        ax.set_title("R² distribution (DEPLOY)")
        ax.set_xlabel("R²")
        ax.set_ylabel("count")
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(plots_dir / "tcn_r2_hist_deploy.png", dpi=150)
        plt.close(fig)
        print(f"Saved: {plots_dir/'tcn_r2_hist_deploy.png'}")

    # run evaluation (deploy)
    evaluate_and_plot(model, dl_te, sids_te, group_size=6, out_prefix="tcn")

    # =========================
    # SAVE PLAIN STATE_DICT FOR INFERENCE
    # =========================
    backbone = model.backbone if hasattr(model, "backbone") else model
    torch.save(
        {"state_dict": backbone.state_dict(), "in_dim": in_dim, "cfg": CFG},
        art_dir / "tcn_state_dict.pt",
    )
    print("Saved TCN weights and cfg →", art_dir / "tcn_state_dict.pt")


if __name__ == "__main__":
    main()
