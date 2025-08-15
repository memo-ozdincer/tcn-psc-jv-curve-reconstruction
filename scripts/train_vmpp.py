#!/usr/bin/env python3
import argparse, json
from pathlib import Path
import numpy as np, pandas as pd, joblib
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import mean_absolute_error, r2_score
import lightgbm as lgb
import matplotlib.pyplot as plt
from src.utils.data import COLNAMES
from src.utils.transforms import get_param_transformer

BEST_PARAMS = {
    'n_estimators': 634, 'num_leaves': 100, 'max_depth': 11,
    'learning_rate': 0.0407, 'subsample': 1.0, 'colsample_bytree': 1.0,
    'min_child_samples': 20, 'reg_alpha': 1e-9, 'reg_lambda': 1e-9
}

def make_scalar_block(df):
    s = df[["Isc","Voc","FF"]].to_numpy(dtype=np.float32)
    vocff = (df["Voc"]*df["FF"]).to_numpy(dtype=np.float32).reshape(-1,1)
    return np.concatenate([s, vocff], axis=1)

def grid_search_blend(ff, ph, pp, y):
    a_grid = np.linspace(-8, 8, 33)
    b_grid = np.linspace(-4, 4, 33)
    best = (1e9, 0.0, 0.0)
    for a in a_grid:
        g = a*ff.reshape(-1,1) + b_grid.reshape(1,-1)
        w = 1/(1+np.exp(-g))
        pred = (w*ph.reshape(-1,1) + (1-w)*pp.reshape(-1,1))
        mae = np.mean(np.abs(pred - y.reshape(-1,1)), axis=0)
        j = int(np.argmin(mae))
        m = float(mae[j])
        if m < best[0]:
            best = (m, float(a), float(b_grid[j]))
    return best[1], best[2]

def scatter_true_pred(ax, y, yhat, title):
    ax.scatter(y, yhat, s=6, alpha=0.35)
    lo, hi = float(np.min(y)), float(np.max(y))
    ax.plot([lo,hi],[lo,hi], 'k--', lw=1)
    mae = mean_absolute_error(y, yhat)
    r2  = r2_score(y, yhat)
    ax.set_title(f"{title}\nMAE={mae:.5f}, R²={r2:.5f}")
    ax.set_xlabel("True Vmpp"); ax.set_ylabel("Pred Vmpp"); ax.grid(alpha=0.3)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--artifacts-dir", default="./artifacts")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    data_dir = Path(args.data_dir)
    art_dir  = Path(args.artifacts_dir); art_dir.mkdir(parents=True, exist_ok=True)
    plots_dir = art_dir / "plots"; plots_dir.mkdir(parents=True, exist_ok=True)

    scalars_df = pd.read_parquet(art_dir/"scalars.parquet")
    splits_df  = pd.read_parquet(art_dir/"splits.parquet")
    params_df_all = pd.read_csv(data_dir/"LHS_parameters_m.txt", header=None, names=COLNAMES)

    params_df_valid = params_df_all.iloc[scalars_df.index.values].copy()
    params_df_valid["sample_id"] = scalars_df.index.values
    params_df_valid = params_df_valid.set_index("sample_id").sort_index()

    df = scalars_df.join(params_df_valid, how="inner")
    df["Voc_x_FF"] = df["Voc"] * df["FF"]

    train_ids = splits_df.index[splits_df["split"].eq("train")]
    val_ids   = splits_df.index[splits_df["split"].eq("val")]
    test_ids  = splits_df.index[splits_df["split"].eq("test")]

    # transformer (fit on TRAIN only)
    param_tf = get_param_transformer(COLNAMES)
    Xp_tr = param_tf.fit_transform(df.loc[train_ids, COLNAMES])
    Xp_va = param_tf.transform(df.loc[val_ids,   COLNAMES])
    Xp_te = param_tf.transform(df.loc[test_ids,  COLNAMES])

    Xs_tr = make_scalar_block(df.loc[train_ids])
    Xs_va = make_scalar_block(df.loc[val_ids])
    Xs_te = make_scalar_block(df.loc[test_ids])

    y_tr = df.loc[train_ids, "Vmpp"].to_numpy()
    y_va = df.loc[val_ids,   "Vmpp"].to_numpy()
    y_te = df.loc[test_ids,  "Vmpp"].to_numpy()

    # hybrid
    m_h = lgb.LGBMRegressor(random_state=args.seed, n_jobs=-1, verbose=-1, **BEST_PARAMS)
    m_h.fit(np.concatenate([Xp_tr, Xs_tr], axis=1), y_tr)
    ph_tr = m_h.predict(np.concatenate([Xp_tr, Xs_tr], axis=1))
    ph_va = m_h.predict(np.concatenate([Xp_va, Xs_va], axis=1))
    ph_te = m_h.predict(np.concatenate([Xp_te, Xs_te], axis=1))

    # param-only
    m_p = lgb.LGBMRegressor(random_state=args.seed+1, n_jobs=-1, verbose=-1, **BEST_PARAMS)
    m_p.fit(Xp_tr, y_tr)
    pp_tr = m_p.predict(Xp_tr)
    pp_va = m_p.predict(Xp_va)
    pp_te = m_p.predict(Xp_te)

    # isotonic calibrators (VAL)
    cal_h = IsotonicRegression(out_of_bounds="clip").fit(ph_va, y_va)
    cal_p = IsotonicRegression(out_of_bounds="clip").fit(pp_va, y_va)
    ph_va_c = cal_h.predict(ph_va); pp_va_c = cal_p.predict(pp_va)

    # blend (VAL)
    a,b = grid_search_blend(df.loc[val_ids,"FF"].to_numpy(dtype=np.float32), ph_va_c, pp_va_c, y_va)
    w_va = 1/(1+np.exp(-(a*df.loc[val_ids,"FF"].to_numpy() + b)))
    blend_va = w_va*ph_va_c + (1-w_va)*pp_va_c
    cal_final = IsotonicRegression(out_of_bounds="clip").fit(blend_va, y_va)

    # test report
    ph_te_c = cal_h.predict(ph_te)
    pp_te_c = cal_p.predict(pp_te)
    w_te = 1/(1+np.exp(-(a*df.loc[test_ids,"FF"].to_numpy() + b)))
    blend_te = w_te*ph_te_c + (1-w_te)*pp_te_c
    pred_te = cal_final.predict(blend_te)

    val_mae = mean_absolute_error(y_va, blend_va); val_r2 = r2_score(y_va, blend_va)
    te_mae  = mean_absolute_error(y_te, pred_te);  te_r2  = r2_score(y_te, pred_te)
    print(f"[val]  MAE={val_mae:.6f} R2={val_r2:.5f}")
    print(f"[test] MAE={te_mae:.6f}  R2={te_r2:.5f}")

    # ---- plots ----
    fig, ax = plt.subplots(1,2, figsize=(11,4.2))
    scatter_true_pred(ax[0], y_va, blend_va, "VAL (blended+cal)")
    scatter_true_pred(ax[1], y_te, pred_te, "TEST (blended+cal)")
    fig.tight_layout(); fig.savefig(plots_dir/"vmpp_val_test_true_vs_pred.png", dpi=140)
    plt.close(fig)

    # separate saves
    fig, ax = plt.subplots(figsize=(5.5,4.2))
    scatter_true_pred(ax, y_va, blend_va, "VAL (blended+cal)")
    fig.tight_layout(); fig.savefig(plots_dir/"vmpp_val_true_vs_pred.png", dpi=140); plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.5,4.2))
    scatter_true_pred(ax, y_te, pred_te, "TEST (blended+cal)")
    fig.tight_layout(); fig.savefig(plots_dir/"vmpp_test_true_vs_pred.png", dpi=140); plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.5,4.2))
    res = pred_te - y_te
    ax.hist(res, bins=60, alpha=0.8)
    ax.set_title("TEST residuals (pred − true)"); ax.set_xlabel("V"); ax.set_ylabel("count"); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(plots_dir/"vmpp_test_residual_hist.png", dpi=140); plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.5,4.2))
    ax.scatter(df.loc[val_ids,"FF"], w_va, s=6, alpha=0.4, label="VAL")
    ax.scatter(df.loc[test_ids,"FF"], w_te, s=6, alpha=0.4, label="TEST")
    ax.set_title(f"Blend weight vs FF  (w = σ(a·FF+b), a={a:.3f}, b={b:.3f})")
    ax.set_xlabel("FF"); ax.set_ylabel("w (→ hybrid)"); ax.legend(); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(plots_dir/"vmpp_blend_weight_vs_ff.png", dpi=140); plt.close(fig)

    # save artifacts
    joblib.dump(param_tf,  art_dir/"feature_transformer.joblib")
    joblib.dump(m_h,       art_dir/"vmpp_model_hybrid.joblib")
    joblib.dump(m_p,       art_dir/"vmpp_model_param.joblib")
    joblib.dump(cal_h,     art_dir/"vmpp_calib_hybrid.joblib")
    joblib.dump(cal_p,     art_dir/"vmpp_calib_param.joblib")
    np.save(art_dir/"vmpp_blend.npy", np.array([a,b], dtype=np.float32))
    joblib.dump(cal_final, art_dir/"vmpp_calib_final.joblib")

    metrics = {"val": {"MAE": float(val_mae), "R2": float(val_r2)},
               "test":{"MAE": float(te_mae),  "R2": float(te_r2)},
               "blend":{"a": float(a), "b": float(b)}}
    (art_dir/"vmpp_metrics.json").write_text(json.dumps(metrics, indent=2))
    print("Saved Vmpp artifacts and plots →", art_dir)

if __name__ == "__main__":
    main()
