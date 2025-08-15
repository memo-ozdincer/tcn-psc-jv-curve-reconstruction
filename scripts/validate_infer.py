#!/usr/bin/env python3
"""
Batch validator for the 'samples' folder produced by make_eval_samples.py.

- Loads samples/index.json
- For each base + noisy JSON:
    * runs library inference predict_curve() using the TRUE (Isc, Voc, FF) from index.json
    * interpolates prediction to the truth voltage grid
    * computes MAE, RMSE, R², and Vmpp error (optional)
    * saves an overlay plot (truth vs base pred + noisy preds)
- Aggregates a CSV with per-sample/per-variant metrics and a summary.

Usage:
python -m scripts.validate_infer --artifacts-dir ./artifacts --samples-dir samples --out-dir artifacts/eval
"""
import argparse, json
from pathlib import Path
import numpy as np, pandas as pd
from scipy.interpolate import PchipInterpolator
import matplotlib.pyplot as plt

from src.utils.data import COLNAMES
from scripts.infer_cli import predict_curve  # library entrypoint, no subprocess

def _read_json(p: Path):
    return json.loads(Path(p).read_text())

def _read_params_as_row31(p: Path):
    payload = _read_json(p)
    if isinstance(payload, dict):
        missing = [c for c in COLNAMES if c not in payload]
        if missing: raise KeyError(f"{p} missing keys: {missing}")
        return [payload[c] for c in COLNAMES]
    assert isinstance(payload, (list,tuple)) and len(payload)==len(COLNAMES)
    return list(payload)

def _align_on_truth(V_true, I_true, V_pred, I_pred):
    # interpolate prediction to truth grid
    pi = PchipInterpolator(V_pred, I_pred, extrapolate=False)
    I_pred_on_true = pi(V_true)
    mask = ~np.isnan(I_pred_on_true)
    return V_true[mask], I_true[mask], I_pred_on_true[mask]

def _metrics(y, yhat):
    mae  = float(np.mean(np.abs(y - yhat)))
    rmse = float(np.sqrt(np.mean((y - yhat)**2)))
    # R² guarded
    ybar = float(np.mean(y))
    ss_res = float(np.sum((y - yhat)**2))
    ss_tot = float(np.sum((y - ybar )**2)) + 1e-12
    r2 = 1.0 - ss_res/ss_tot
    return mae, rmse, r2

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifacts-dir", default="./artifacts")
    ap.add_argument("--samples-dir", default="samples")
    ap.add_argument("--index-file", default=None, help="override samples/index.json")
    ap.add_argument("--out-dir", default="artifacts/eval")
    ap.add_argument("--vmax", type=float, default=1.4)
    ap.add_argument("--npts", type=int, default=2000)
    args = ap.parse_args()

    samples_dir = Path(args.samples_dir)
    index_path = Path(args.index_file) if args.index_file else samples_dir/"index.json"
    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    plots_dir = out_dir/"plots"; plots_dir.mkdir(parents=True, exist_ok=True)

    index = _read_json(index_path)["samples"]
    rows = []
    for item in index:
        sid = item["sid"]
        truth_df = pd.read_csv(item["truth_csv"])
        V_true = truth_df["V"].to_numpy(dtype=np.float32)
        I_true = truth_df["I_true"].to_numpy(dtype=np.float32)
        sc = item["scalars"]
        jsc, voc, ff = float(sc["Isc"]), float(sc["Voc"]), float(sc["FF"])

        # BASE prediction
        base_row = _read_params_as_row31(item["base_json"])
        V_pred, I_pred = predict_curve(base_row, jsc, voc, ff, Path(args.artifacts_dir), vmax=args.vmax, npts=args.npts)
        V_eval, Y_true, Yhat_base = _align_on_truth(V_true, I_true, V_pred, I_pred)
        mae, rmse, r2 = _metrics(Y_true, Yhat_base)
        rows.append({"sid": sid, "variant": "base", "MAE": mae, "RMSE": rmse, "R2": r2})

        # NOISY variants
        noisy_curves = {"base": (V_pred, I_pred)}  # for plotting reuse
        for p in item["noisy_jsons"]:
            name = Path(p).stem.split("_")[-1]  # "noisy1"...
            noisy_row = _read_params_as_row31(p)
            V_p, I_p = predict_curve(noisy_row, jsc, voc, ff, Path(args.artifacts_dir), vmax=args.vmax, npts=args.npts)
            V_eval_n, Y_true_n, Yhat_n = _align_on_truth(V_true, I_true, V_p, I_p)
            mae_n, rmse_n, r2_n = _metrics(Y_true_n, Yhat_n)
            rows.append({"sid": sid, "variant": name, "MAE": mae_n, "RMSE": rmse_n, "R2": r2_n})
            noisy_curves[name] = (V_p, I_p)

        # per-sample overlay plot
        fig, ax = plt.subplots(figsize=(6.5, 4.3))
        ax.plot(V_true, I_true, "-", lw=2.2, label="Truth")
        for nm, (Vp, Ip) in noisy_curves.items():
            ax.plot(Vp, Ip, "--", lw=1.8, label=f"Pred {nm}")
        ax.set_xlabel("Voltage (V)"); ax.set_ylabel("Current")
        ax.set_title(f"SID {sid} — truth vs preds"); ax.grid(alpha=0.35); ax.legend()
        fig.tight_layout()
        fig.savefig(plots_dir/f"sid_{sid}_overlay.png", dpi=160)
        plt.close(fig)

    # aggregate
    res = pd.DataFrame(rows).sort_values(["sid","variant"])
    res.to_csv(out_dir/"metrics.csv", index=False)
    print(f"Saved per-curve metrics → {out_dir/'metrics.csv'}")

    # small summary
    summary = (res.groupby("variant")[["MAE","RMSE","R2"]]
               .agg(["mean","median","std"])
               .round(6))
    summary.to_csv(out_dir/"summary_by_variant.csv")
    print(f"Saved summary → {out_dir/'summary_by_variant.csv'}")
    print(summary)

if __name__ == "__main__":
    main()
