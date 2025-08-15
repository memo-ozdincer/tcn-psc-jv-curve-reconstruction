#!/usr/bin/env python3
import argparse, json
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib.pyplot as plt

def _pick_col(df, names):
    for n in names:
        if n in df.columns: return n
        for c in df.columns:
            if c.lower() == n.lower(): return c
    raise KeyError(f"Need one of {names}, have {list(df.columns)}")

def _safe_read_csv(p: Path):
    try:
        return pd.read_csv(p)
    except Exception:
        return None

def _zero_cross_voc(v, i):
    """Return first V where I crosses <= 0 (linear interp). If never crosses, use max(v)."""
    v = np.asarray(v); i = np.asarray(i)
    # find first index j with i[j] <= 0
    j = np.where(i <= 0)[0]
    if len(j) == 0:  # never crosses
        return float(v.max())
    j = int(j[0])
    if j == 0:  # starts non-positive
        return float(v[0])
    # linear interp between (j-1, j)
    v0, v1 = v[j-1], v[j]
    i0, i1 = i[j-1], i[j]
    if abs(i1 - i0) < 1e-12:
        return float(v1)
    t = (0.0 - i0) / (i1 - i0)
    return float(v0 + t*(v1 - v0))

def _crop_to_voc(v, i, voc):
    v = np.asarray(v); i = np.asarray(i)
    mask = v <= (voc + 1e-9)
    return v[mask], i[mask]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifacts-dir", default="./artifacts")
    ap.add_argument("--samples-dir",   default="./samples")
    ap.add_argument("--plots-dir",     default=None, help="Defaults to artifacts/eval/plots")
    ap.add_argument("--topk", type=int, default=6, help="# of best/worst/random curves per variant")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    art = Path(args.artifacts_dir)
    eval_dir = art / "eval"
    plots_dir = Path(args.plots_dir) if args.plots_dir else (eval_dir / "plots")
    plots_dir.mkdir(parents=True, exist_ok=True)

    metrics_csv = eval_dir / "metrics.csv"
    if not metrics_csv.exists():
        raise FileNotFoundError(f"Missing {metrics_csv}. Run the batch eval first.")

    df = pd.read_csv(metrics_csv)
    col_var = _pick_col(df, ["variant"])
    col_sid = _pick_col(df, ["sid","sample_id","id"])
    col_mae = _pick_col(df, ["mae","MAE"])
    col_rmse= _pick_col(df, ["rmse","RMSE"])
    col_r2  = _pick_col(df, ["r2","R2"])

    col_pred = next((c for c in ["pred_csv","pred_path","pred_file"] if c in df.columns), None)
    col_truth= next((c for c in ["truth_csv","truth_path","truth_file"] if c in df.columns), None)

    variants = sorted(df[col_var].dropna().unique().tolist())

    # ----- Distributions -----
    rows = 2 if len(variants) > 2 else 1
    cols = int(np.ceil(len(variants)/rows))
    fig, axes = plt.subplots(rows, cols, figsize=(5.5*cols, 4.2*rows), squeeze=False, sharex=True, sharey=True)
    bins = np.linspace(-1.0, 1.0, 50)
    for ax, var in zip(axes.flat, variants):
        s = df.loc[df[col_var]==var, col_r2].dropna()
        ax.hist(s, bins=bins, alpha=0.85)
        ax.set_title(f"{var} (n={len(s)})")
        ax.set_xlabel("R²"); ax.set_ylabel("count"); ax.grid(alpha=0.3)
    fig.tight_layout(); p = plots_dir/"r2_hists.png"; fig.savefig(p, dpi=150); plt.close(fig); print(f"Saved: {p}")

    def _box(metric, fname, ylabel):
        data = [df.loc[df[col_var]==v, metric].dropna().values for v in variants]
        fig, ax = plt.subplots(figsize=(1.8*len(variants)+2, 4.8))
        ax.boxplot(data, labels=variants, showmeans=True, meanline=True)
        ax.set_ylabel(ylabel); ax.grid(axis="y", alpha=0.3)
        fig.tight_layout(); out = plots_dir/fname; fig.savefig(out, dpi=150); plt.close(fig); print(f"Saved: {out}")

    _box(col_mae,  "box_mae.png",  "MAE")
    _box(col_rmse, "box_rmse.png", "RMSE")
    _box(col_r2,   "box_r2.png",   "R²")

    # ----- Curve panels: best/worst/random, cropped to truth Voc -----
    samples_dir = Path(args.samples_dir)
    preds_dir   = eval_dir / "preds"

    def _truth_csv(sid):
        if col_truth is not None:
            p = Path(df.loc[df[col_sid]==sid, col_truth].iloc[0])
            if p.exists(): return p
        p = samples_dir / f"sample_{sid}_truth_curve.csv"
        return p if p.exists() else None

    def _pred_csv(sid, var):
        if col_pred is not None:
            row = df[(df[col_sid]==sid) & (df[col_var]==var)].iloc[0]
            p = Path(row[col_pred])
            if p.exists(): return p
        p = preds_dir / f"{var}_{sid}.csv"
        return p if p.exists() else None

    rng = np.random.default_rng(args.seed)

    def _panel(rows_df, var, label):
        n = len(rows_df)
        cols = 3
        rows = int(np.ceil(n/cols))
        fig, axes = plt.subplots(rows, cols, figsize=(5.2*cols, 4.2*rows), squeeze=False, constrained_layout=True)
        axes = axes.flatten()
        for ax, (_, r) in zip(axes, rows_df.iterrows()):
            sid = int(r[col_sid])
            tp = _truth_csv(sid)
            pp = _pred_csv(sid, var)
            tdf = _safe_read_csv(tp) if tp else None
            pdf = _safe_read_csv(pp) if pp else None

            # Determine Voc from truth if available, else pred
            voc = None
            if tdf is not None and {"V","I_true"}.issubset(tdf.columns):
                voc = _zero_cross_voc(tdf["V"].values, tdf["I_true"].values)
            elif tdf is not None and {"V","I"}.issubset(tdf.columns):
                voc = _zero_cross_voc(tdf["V"].values, tdf["I"].values)
            elif pdf is not None and {"V","I_pred"}.issubset(pdf.columns):
                voc = _zero_cross_voc(pdf["V"].values, pdf["I_pred"].values)
            elif pdf is not None and {"V","I"}.issubset(pdf.columns):
                voc = _zero_cross_voc(pdf["V"].values, pdf["I"].values)

            # Plot (cropped)
            if tdf is not None:
                if {"V","I_true"}.issubset(tdf.columns):
                    v_true, i_true = tdf["V"].values, tdf["I_true"].values
                else:
                    v_true, i_true = tdf["V"].values, tdf["I"].values
                if voc is not None: v_true, i_true = _crop_to_voc(v_true, i_true, voc)
                ax.plot(v_true, i_true, "-", lw=2, label="Actual (≤Voc)")

            if pdf is not None:
                if {"V","I_pred"}.issubset(pdf.columns):
                    v_pred, i_pred = pdf["V"].values, pdf["I_pred"].values
                else:
                    v_pred, i_pred = pdf["V"].values, pdf["I"].values
                if voc is not None: v_pred, i_pred = _crop_to_voc(v_pred, i_pred, voc)
                ax.plot(v_pred, i_pred, "--", lw=2, label="Pred (≤Voc)")

            if voc is not None:
                ax.set_xlim(0.0, voc)

            ax.set_title(f"sid={sid}  R²={r[col_r2]:.4f}  MAE={r[col_mae]:.2f}")
            ax.set_xlabel("Voltage (V)"); ax.set_ylabel("Current")
            ax.grid(alpha=0.35); ax.legend(loc="best", fontsize=9)

        for j in range(n, len(axes)):
            fig.delaxes(axes[j])

        out = plots_dir / f"{var}_{label}.png"
        fig.savefig(out, dpi=150); plt.close(fig)
        print(f"Saved: {out}")

    for var in variants:
        sub = df[df[col_var]==var].copy()
        sub = sub[np.isfinite(sub[col_r2])]
        if sub.empty: continue

        k = min(args.topk, len(sub))
        # best / worst
        sub_sorted = sub.sort_values(col_r2, ascending=False)
        _panel(sub_sorted.head(k), var, "best")
        _panel(sub_sorted.tail(k), var, "worst")
        # random
        idx = rng.choice(sub.index.values, size=k, replace=False)
        _panel(sub.loc[idx], var, "random")

    print("All plots saved →", plots_dir)

if __name__ == "__main__":
    main()
