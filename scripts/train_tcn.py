#!/usr/bin/env python3
import argparse, json, os, math
from pathlib import Path
import numpy as np, pandas as pd, joblib, torch
import torch.nn as nn
import pytorch_lightning as pl
from torch.utils.data import Dataset, DataLoader
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler
from src.utils.data import COLNAMES, build_coarse_grid, build_interpolator, make_slice, scale_by_isc, curvature_weights
from src.utils.transforms import get_param_transformer
from src.models.tcn_core import TCNBackbone
from scipy.interpolate import PchipInterpolator

def vmpp_pred_for_ids(sids, params_df_valid, scalars_used, art_dir: Path):
    param_tf_pred = joblib.load(art_dir/"feature_transformer.joblib")
    Xp = param_tf_pred.transform(params_df_valid.loc[sids, COLNAMES])

    S = scalars_used.loc[sids, ["Isc","Voc","FF"]]
    Xs = np.c_[S["Isc"].values, S["Voc"].values, S["FF"].values, (S["Voc"]*S["FF"]).values].astype(np.float32)

    m_h = joblib.load(art_dir/"vmpp_model_hybrid.joblib")
    m_p = joblib.load(art_dir/"vmpp_model_param.joblib")
    ph  = m_h.predict(np.concatenate([Xp, Xs], axis=1))
    pp  = m_p.predict(Xp)

    ch = joblib.load(art_dir/"vmpp_calib_hybrid.joblib")
    cp = joblib.load(art_dir/"vmpp_calib_param.joblib")
    ph = ch.predict(ph); pp = cp.predict(pp)

    a,b = np.load(art_dir/"vmpp_blend.npy")
    w = 1/(1+np.exp(-(a*S["FF"].values + b)))
    blend = w*ph + (1-w)*pp

    cf = joblib.load(art_dir/"vmpp_calib_final.joblib")
    out = cf.predict(blend)
    return np.clip(out, 0.0, 0.995*S["Voc"].values).astype(np.float32)

class SimpleDS(Dataset):
    def __init__(self, Xc, v, y, w, isc, vmpp, ff):
        self.Xc, self.v, self.y, self.w, self.isc, self.vmpp, self.ff = Xc, v, y, w, isc, vmpp, ff
    def __len__(self): return len(self.v)
    def __getitem__(self, i):
        return {"Xc": self.Xc[i], "v": self.v[i], "y": self.y[i], "w": self.w[i],
                "isc": self.isc[i], "vmpp": self.vmpp[i], "ff": self.ff[i]}

def gaussian_knee_weights(v, vmpp, ff, k=1.2):
    sigma_frac = 0.05 + 0.20 * (1.0 - ff.clamp(0,1)).unsqueeze(1)  # (B,1)
    vmax = torch.clamp(v.max(dim=1, keepdim=True).values, min=1e-6)
    sigma = sigma_frac * vmax
    return 1.0 + k * torch.exp(-0.5 * ((v - vmpp.unsqueeze(1))/sigma).pow(2))

def soft_vmpp(v, y, tau=60.0):
    p = v * y
    w = torch.softmax(tau * p, dim=1)
    return (w * v).sum(dim=1)

def data_huber(yhat, y, base_w, v, vmpp, ff, delta=0.015):
    knee_w = gaussian_knee_weights(v, vmpp, ff)
    w = base_w * knee_w
    r = (yhat - y).abs()
    quad = torch.clamp(r, max=delta)
    lin  = r - quad
    return ((0.5*quad**2 + delta*lin) * w).mean()

def physics_loss(yhat, y, v, w, vmpp_feat, ff_feat, lw):
    data = data_huber(yhat, y, w, v, vmpp_feat, ff_feat, delta=0.015)
    mono = torch.relu(yhat[:,1:] - yhat[:,:-1]).pow(2).mean()
    curv = torch.abs(yhat[:,:-2] - 2*yhat[:,1:-1] + yhat[:,2:]).mean()
    d_pred = yhat[:,1:] - yhat[:,:-1]
    d_true = y[:,1:]  - y[:,:-1]
    slope = torch.mean(torch.abs(d_pred - d_true))
    idx = torch.argmin((v - vmpp_feat.unsqueeze(1)).abs(), dim=1)
    i0 = torch.clamp(idx-1, 0, v.shape[1]-2)
    i1 = torch.clamp(idx+1, 1, v.shape[1]-1)
    s_hat = (yhat.gather(1,i1.unsqueeze(1)) - yhat.gather(1,i0.unsqueeze(1))) / (v.gather(1,i1.unsqueeze(1)) - v.gather(1,i0.unsqueeze(1)) + 1e-6)
    s_true= (y.gather(1,i1.unsqueeze(1))  - y.gather(1,i0.unsqueeze(1)))  / (v.gather(1,i1.unsqueeze(1)) - v.gather(1,i0.unsqueeze(1)) + 1e-6)
    knee_slope = (s_hat - s_true).abs().mean()
    v_mpp_hat = soft_vmpp(v, yhat, tau=60.0)
    mpp_align = torch.mean((v_mpp_hat - vmpp_feat).abs())
    jsc_pen = (yhat[:,0] - y[:,0]).pow(2).mean()
    voc_pen = torch.relu(yhat[:,-1]).pow(2).mean()
    return (lw['mse']*data + 0.004*curv + 0.018*slope + 0.010*mpp_align + 0.008*knee_slope +
            lw['mono']*mono + 0.008*jsc_pen + 0.002*voc_pen)

class TCNSystem(pl.LightningModule):
    def __init__(self, in_dim, cfg, steps_per_epoch, max_epochs):
        super().__init__(); self.save_hyperparameters(cfg)
        self.steps_per_epoch = steps_per_epoch; self.max_epochs = max_epochs
        self.backbone = TCNBackbone(in_dim, cfg)

    def forward(self, Xc, v):
        return self.backbone(Xc, v)

    def _step(self, b, name):
        yhat = self(b["Xc"], b["v"])
        loss = physics_loss(yhat, b["y"], b["v"], b["w"], b["vmpp"], b["ff"], self.hparams["loss_w"])
        self.log(name, loss, prog_bar=("deploy" in name), batch_size=len(b["v"]))
        return loss

    def training_step(self, b, _): return self._step(b, "train_loss")
    def validation_step(self, b, batch_idx, dataloader_idx=0):
        return self._step(b, "val_oracle_loss" if dataloader_idx==0 else "val_deploy_loss")
    def test_step(self, b, batch_idx, dataloader_idx=0):
        return self._step(b, "test_oracle_loss" if dataloader_idx==0 else "test_deploy_loss")

    def configure_optimizers(self):
        opt = torch.optim.AdamW(self.parameters(), lr=5.5e-3, weight_decay=5.4e-5)
        sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=5.5e-3,
                                                  steps_per_epoch=self.steps_per_epoch,
                                                  epochs=self.max_epochs, pct_start=0.15, anneal_strategy='cos')
        return {"optimizer": opt, "lr_scheduler": {"scheduler": sch, "interval": "step"}}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--artifacts-dir", default="./artifacts")
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--precision", default="16-mixed", choices=["16-mixed","32-true"])
    args = ap.parse_args()

    pl.seed_everything(args.seed, workers=True)
    data_dir = Path(args.data_dir)
    art_dir  = Path(args.artifacts_dir); art_dir.mkdir(parents=True, exist_ok=True)

    # load base
    params_df_all = pd.read_csv(data_dir/"LHS_parameters_m.txt", header=None, names=COLNAMES)
    iv_data       = np.loadtxt(data_dir/"iV_m.txt", delimiter=',')
    scalars_df    = pd.read_parquet(art_dir/"scalars.parquet")
    splits_df     = pd.read_parquet(art_dir/"splits.parquet")

    params_df_valid_all = params_df_all.iloc[scalars_df.index.values].copy()
    params_df_valid_all["sample_id"] = scalars_df.index.values
    params_df_valid_all = params_df_valid_all.set_index("sample_id").sort_index()

    v_coarse = build_coarse_grid()

    # build slices with TRUE scalars
    v_slices, i_slices, isc_vals, kept_ids = [], [], [], []
    for sid in scalars_df.index.values:
        pi = build_interpolator(v_coarse, iv_data[sid])
        voc, vmpp, isc = scalars_df.loc[sid, ["Voc","Vmpp","Isc"]]
        v_slice, i_slice = make_slice(pi, float(voc), float(vmpp), seq_len=8, n_pre=3, n_post=4, anchor=True)
        if v_slice is None: continue
        v_slices.append(v_slice); i_slices.append(i_slice); isc_vals.append(float(isc)); kept_ids.append(sid)

    valid_ids = np.array(kept_ids, dtype=int)
    v_slices = np.array(v_slices, dtype=np.float32)
    i_slices = np.array(i_slices, dtype=np.float32)
    isc_vals = np.array(isc_vals, dtype=np.float32)

    _, i_scaled = zip(*[scale_by_isc(c, s) for c, s in zip(i_slices, isc_vals)])
    i_scaled = np.stack(i_scaled).astype(np.float32)
    w_samp   = curvature_weights(i_scaled)

    # splits
    train_ids = splits_df.index[splits_df["split"].eq("train")].tolist()
    val_ids   = splits_df.index[splits_df["split"].eq("val")].tolist()
    test_ids  = splits_df.index[splits_df["split"].eq("test")].tolist()

    id_to_row = {sid:i for i, sid in enumerate(valid_ids)}
    train_idx = [id_to_row[sid] for sid in train_ids if sid in id_to_row]
    val_idx   = [id_to_row[sid] for sid in val_ids   if sid in id_to_row]
    test_idx  = [id_to_row[sid] for sid in test_ids  if sid in id_to_row]

    params_df_valid = params_df_valid_all.loc[valid_ids]
    scalars_used    = scalars_df.loc[valid_ids]

    train_sids = [valid_ids[i] for i in train_idx]
    val_sids   = [valid_ids[i] for i in val_idx]
    test_sids  = [valid_ids[i] for i in test_idx]

    # param features (fit TRAIN only)
    param_tf_tcn = get_param_transformer(COLNAMES)
    Xp_train = param_tf_tcn.fit_transform(params_df_valid.loc[train_sids, COLNAMES])
    Xp_val   = param_tf_tcn.transform(params_df_valid.loc[val_sids,   COLNAMES])
    Xp_test  = param_tf_tcn.transform(params_df_valid.loc[test_sids,  COLNAMES])

    # Vmpp deploy predictions for val/test
    vmpp_val_pred  = vmpp_pred_for_ids(val_sids,  params_df_valid, scalars_used, art_dir)
    vmpp_test_pred = vmpp_pred_for_ids(test_sids, params_df_valid, scalars_used, art_dir)

    # tiny train noise on Vmpp
    rng = np.random.default_rng(args.seed)
    true_vmpp_tr = scalars_used.loc[train_sids, "Vmpp"].to_numpy(dtype=np.float32)
    voc_tr       = scalars_used.loc[train_sids, "Voc"].to_numpy(dtype=np.float32)
    mask_noise   = rng.random(len(train_sids)) < 0.25
    noise        = rng.normal(0.0, 0.015, size=len(train_sids))
    vmpp_tr_mix  = true_vmpp_tr.copy()
    vmpp_tr_mix[mask_noise] = np.clip(true_vmpp_tr[mask_noise] + noise[mask_noise], 0.0, 0.995*voc_tr[mask_noise])

    # scalar block: I_ref + Vmpp_feat + Voc + FF (fit TRAIN only)
    I_ref_all = i_slices[:,0]
    train_scalar_df = pd.DataFrame({
        "I_ref": I_ref_all[[id_to_row[s] for s in train_sids]],
        "Vmpp_feat": vmpp_tr_mix,
        "Voc": scalars_used.loc[train_sids,"Voc"].values,
        "FF":  scalars_used.loc[train_sids,"FF"].values
    }, index=train_sids)
    scaler = Pipeline([("mm", MinMaxScaler(feature_range=(-1,1)))])
    Xs_train = scaler.fit_transform(train_scalar_df)

    def build_scalar_for(ids, vmpp_feat):
        return scaler.transform(pd.DataFrame({
            "I_ref": I_ref_all[[id_to_row[s] for s in ids]],
            "Vmpp_feat": vmpp_feat,
            "Voc": scalars_used.loc[ids,"Voc"].values,
            "FF":  scalars_used.loc[ids,"FF"].values
        }, index=ids))

    Xs_val_or  = build_scalar_for(val_sids,  scalars_used.loc[val_sids, "Vmpp"].to_numpy(dtype=np.float32))
    Xs_val_dp  = build_scalar_for(val_sids,  vmpp_val_pred)
    Xs_test_or = build_scalar_for(test_sids, scalars_used.loc[test_sids,"Vmpp"].to_numpy(dtype=np.float32))
    Xs_test_dp = build_scalar_for(test_sids, vmpp_test_pred)

    # persist transformers
    joblib.dump(param_tf_tcn, art_dir/"param_tf_tcn.joblib")
    joblib.dump(scaler,       art_dir/"scalar_tf.joblib")

    # tensors
    def pack(Xp, Xs, idx, vmpp_feat_vec, ff_vec):
        Xc = np.concatenate([Xp, Xs], axis=1).astype(np.float32)
        return (torch.from_numpy(Xc),
                torch.from_numpy(v_slices[idx]),
                torch.from_numpy(i_scaled[idx]),
                torch.from_numpy(w_samp[idx]),
                torch.from_numpy(isc_vals[idx]),
                torch.from_numpy(vmpp_feat_vec[idx]).float(),
                torch.from_numpy(ff_vec[idx]).float())

    vmpp_all_true = scalars_used["Vmpp"].to_numpy(dtype=np.float32)
    vmpp_all_mix  = vmpp_all_true.copy()
    for i, sid in enumerate(valid_ids):
        if sid in train_sids:
            vmpp_all_mix[i] = vmpp_tr_mix[list(train_sids).index(sid)]
    ff_all = scalars_used["FF"].to_numpy(dtype=np.float32)

    Xc_tr, v_tr, y_tr, w_tr, isc_tr, vmpp_tr, ff_tr = pack(Xp_train, Xs_train,    train_idx, vmpp_all_mix,  ff_all)
    Xc_va_or,v_va_or,y_va_or,w_va_or,isc_va_or,vmpp_va_or,ff_va_or = pack(Xp_val,  Xs_val_or, val_idx, vmpp_all_true, ff_all)
    Xc_va_dp,v_va_dp,y_va_dp,w_va_dp,isc_va_dp,vmpp_va_dp,ff_va_dp = pack(Xp_val,  Xs_val_dp, val_idx, vmpp_all_true, ff_all)
    Xc_te_or,v_te_or,y_te_or,w_te_or,isc_te_or,vmpp_te_or,ff_te_or = pack(Xp_test, Xs_test_or,test_idx, vmpp_all_true, ff_all)
    Xc_te_dp,v_te_dp,y_te_dp,w_te_dp,isc_te_dp,vmpp_te_dp,ff_te_dp = pack(Xp_test, Xs_test_dp,test_idx, vmpp_all_true, ff_all)

    # loaders (compile-safe defaults)
    bs = min(args.batch_size, len(Xc_tr))
    def mkdl(*tensors, shuffle):
        return DataLoader(SimpleDS(*tensors), batch_size=bs, shuffle=shuffle,
                          num_workers=2, pin_memory=False, persistent_workers=False, prefetch_factor=2)
    dl_tr   = mkdl(Xc_tr,    v_tr,    y_tr,    w_tr,    isc_tr,    vmpp_tr,    ff_tr,    shuffle=True)
    dl_va_or= mkdl(Xc_va_or, v_va_or, y_va_or, w_va_or, isc_va_or, vmpp_va_or, ff_va_or, shuffle=False)
    dl_va_dp= mkdl(Xc_va_dp, v_va_dp, y_va_dp, w_va_dp, isc_va_dp, vmpp_va_dp, ff_va_dp, shuffle=False)
    dl_te_or= mkdl(Xc_te_or, v_te_or, y_te_or, w_te_or, isc_te_or, vmpp_te_or, ff_te_or, shuffle=False)
    dl_te_dp= mkdl(Xc_te_dp, v_te_dp, y_te_dp, w_te_dp, isc_te_dp, vmpp_te_dp, ff_te_dp, shuffle=False)

    # model
    CFG = {
        "pchip": {"v_max": 1.4, "n_fine": 2000, "n_pre": 3, "n_post": 4, "seq_len": 8},
        "train": {"batch_size": bs, "max_epochs": args.epochs, "seed": args.seed},
        "model": {"dense_units": [256,128,128], "filters": 128, "kernel": 5, "dilations": [1,2,4,8],
                  "dropout": 0.05, "gaussian_bands": 18, "gaussian_sigma": 0.08},
        "loss_w": {"mse":0.98,"mono":0.005,"excurv":0.01,"excess_threshold":0.8},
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
            pl.callbacks.EarlyStopping(monitor="val_deploy_loss/dataloader_idx_1", mode="min", patience=6),
            pl.callbacks.LearningRateMonitor(logging_interval="step"),
            pl.callbacks.ModelCheckpoint(dirpath=str(art_dir), filename="tcn", save_top_k=1,
                                         monitor="val_deploy_loss/dataloader_idx_1", mode="min")
        ],
        enable_progress_bar=True,
        enable_model_summary=False,
        log_every_n_steps=max(50, steps_per_epoch//3)
    )

    trainer.fit(model, train_dataloaders=dl_tr, val_dataloaders=[dl_va_or, dl_va_dp])
    trainer.test(model, dataloaders=[dl_te_or, dl_te_dp])
    # =========================
    # EVALUATION & PLOTS (DEPLOY) — 6 random / 6 best / 6 worst
    # =========================
    plots_dir = art_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    def forward_safe(mdl, Xc, v, vmpp):
        """Support both (Xc,v,vmpp) and (Xc,v) forward signatures."""
        try:
            return mdl(Xc, v, vmpp)  # models that use vmpp in forward
        except TypeError:
            return mdl(Xc, v)        # backbone-only models

    @torch.no_grad()
    def evaluate_and_plot(current_model, dl_test, group_size=6, out_prefix="tcn"):
        current_model.eval()
        preds_denorm, trues_denorm, v_slices_list, vmpp_list = [], [], [], []

        for batch in dl_test:
            yhat_scaled = forward_safe(current_model, batch["Xc"], batch["v"], batch.get("vmpp", None))
            isc = batch["isc"].unsqueeze(1)
            yhat  = ((yhat_scaled + 1.0) / 2.0) * isc
            ytrue = ((batch["y"] + 1.0) / 2.0) * isc
            preds_denorm.append(yhat.cpu().numpy())
            trues_denorm.append(ytrue.cpu().numpy())
            v_slices_list.append(batch["v"].cpu().numpy())
            if "vmpp" in batch: vmpp_list.append(batch["vmpp"].cpu().numpy())

        preds = np.concatenate(preds_denorm, axis=0)
        trues = np.concatenate(trues_denorm, axis=0)
        v_slc = np.concatenate(v_slices_list, axis=0)
        vmpp  = np.concatenate(vmpp_list, axis=0) if vmpp_list else None

        # --- scalar metrics
        mae  = float(np.mean(np.abs(trues.ravel() - preds.ravel())))
        rmse = float(np.sqrt(((trues.ravel() - preds.ravel())**2).mean()))
        from sklearn.metrics import r2_score, mean_squared_error
        r2_per = []
        for i in range(len(trues)):
            try: r2_per.append(r2_score(trues[i], preds[i]))
            except ValueError: r2_per.append(np.nan)
        r2_per = np.array(r2_per, dtype=np.float32)
        avg_r2 = float(np.nanmean(r2_per))
        q10, med, q90 = [float(x) for x in np.nanpercentile(r2_per, [10,50,90])]

        print(f"[TEST-DEPLOY] MAE={mae:.6f}  RMSE={rmse:.6f}  avg R²={avg_r2:.5f}  "
              f"R² percentiles: 10%={q10:.5f}, 50%={med:.5f}, 90%={q90:.5f}")

        # Save metrics JSON
        (art_dir/"tcn_metrics.json").write_text(
            json.dumps({"test_deploy": {"MAE": mae, "RMSE": rmse, "avg_R2": avg_r2,
                                        "R2_p10": q10, "R2_p50": med, "R2_p90": q90}}, indent=2)
        )

        # --- pick indices
        N = len(r2_per)
        take = min(group_size, N)
        rng = np.random.default_rng(42)
        idx_random = rng.choice(np.arange(N), size=take, replace=False)
        idx_best   = np.argsort(-r2_per)[:take]
        idx_worst  = np.argsort(r2_per)[:take]
        groups = [("random", idx_random), ("best", idx_best), ("worst", idx_worst)]

        # --- reconstruct on fine grid for pretty curves
        v_coarse_local = build_coarse_grid()
        iv_full = np.loadtxt(data_dir/"iV_m.txt", delimiter=',')
        v_fine = np.linspace(0, 1.4, 2000)

        def plot_panel(name, idxs):
            rows = int(np.ceil(len(idxs)/3)); cols = 3  # 6 plots → 2x3
            import matplotlib.pyplot as plt, math
            fig, axes = plt.subplots(rows, cols, figsize=(5*cols, 4.2*rows), squeeze=False, constrained_layout=True)
            axes = axes.flatten()
            for i, k in enumerate(idxs):
                ax = axes[i]
                sid = valid_ids[test_idx[k]]
                # ground truth (fine) via PCHIP
                pi_full = PchipInterpolator(v_coarse_local, iv_full[sid], extrapolate=False)
                y_fine = pi_full(v_fine); mask = ~np.isnan(y_fine)
                # predicted recon by PCHIP on the model slice
                try:
                    pred_recon = PchipInterpolator(v_slc[k], preds[k], extrapolate=False)(v_fine)
                except Exception:
                    pred_recon = np.full_like(v_fine, np.nan)

                ax.plot(v_fine[mask], y_fine[mask], '-', lw=2, label='Actual (fine)')
                ax.plot(v_fine, pred_recon, '--', lw=2, label='Pred (recon)')
                ax.plot(v_slc[k], trues[k], 'o', ms=5, label='Actual pts')
                ax.plot(v_slc[k], preds[k], 'x', ms=5, mew=2, label='Pred pts')

                title = f"sid={sid}  R²={r2_per[k]:.4f}"
                if vmpp is not None: title += f"  Vmpp≈{vmpp[k]:.3f}"
                ax.set_title(title)
                ax.set_xlabel("Voltage (V)"); ax.set_ylabel("Current")
                ax.grid(True, linestyle='--', alpha=0.5)
                ax.legend(loc='best', fontsize=9)
            for j in range(len(idxs), len(axes)):
                fig.delaxes(axes[j])
            out_file = plots_dir / f"{out_prefix}_samples_{name}_deploy.png"
            fig.savefig(out_file, dpi=150); plt.close(fig)
            print(f"Saved: {out_file}")

        # Save per-group panels
        for nm, ii in groups:
            plot_panel(nm, ii)

        # Optional: R² histogram, like before
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(6,4.2))
        ax.hist(r2_per[~np.isnan(r2_per)], bins=50, alpha=0.85)
        ax.set_title("R² distribution (DEPLOY)")
        ax.set_xlabel("R²"); ax.set_ylabel("count"); ax.grid(alpha=0.3)
        fig.tight_layout(); fig.savefig(plots_dir/"tcn_r2_hist_deploy.png", dpi=150); plt.close(fig)
        print(f"Saved: {plots_dir/'tcn_r2_hist_deploy.png'}")

    # run evaluation
    evaluate_and_plot(model, dl_te_dp, group_size=6, out_prefix="tcn")

    # =========================
    # SAVE PLAIN STATE_DICT FOR INFERENCE
    # =========================
    backbone = model.backbone if hasattr(model, "backbone") else model
    torch.save({"state_dict": backbone.state_dict(),
                "in_dim": in_dim,
                "cfg": CFG}, art_dir/"tcn_state_dict.pt")
    print("Saved TCN weights and cfg →", art_dir/"tcn_state_dict.pt")

if __name__ == "__main__":
    main()
