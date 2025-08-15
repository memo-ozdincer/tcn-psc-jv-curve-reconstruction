#!/usr/bin/env python3
"""
Validate an inferred curve (e.g., curve.csv from infer_cli).

Checks:
- monotonic decreasing
- I(0)≈Jsc, I(Voc)≈0
- Vmpp/FF recomputed from the predicted curve
- optional comparison to provided Jsc/Voc/FF (from a JSON or CLI flags)
- optional PNG plot

Examples:
  python -m scripts.validate_infer_curve --curve curve.csv --inputs inputs_abcd.json --out plot.png
  python -m scripts.validate_infer_curve --curve curve.csv --jsc 75 --voc 1.12 --ff 0.79
"""
import json, sys, argparse
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib.pyplot as plt

def _estimate_scalars(v, i):
    v = np.asarray(v); i = np.asarray(i)
    jsc_hat = float(i[0])

    # Voc by first zero-crossing using linear interp
    sign = i <= 0
    z = np.where(sign)[0]
    if len(z) == 0:
        voc_hat = np.nan
    else:
        k = z[0]
        if k == 0:
            voc_hat = float(v[0])
        else:
            x0, x1 = v[k-1], v[k]
            y0, y1 = i[k-1], i[k]
            t = (0 - y0) / (y1 - y0 + 1e-12)
            voc_hat = float(x0 + t*(x1 - x0))

    # Vmpp & FF (use only region V<=Voc)
    vmax = voc_hat if np.isfinite(voc_hat) else v.max()
    m = v <= vmax
    p = v[m] * i[m]
    if p.size == 0:
        vmpp_hat = np.nan; impp_hat = np.nan; ff_hat = np.nan
    else:
        idx = int(np.nanargmax(p))
        vmpp_hat = float(v[m][idx]); impp_hat = float(i[m][idx])
        denom = (voc_hat * jsc_hat) if (np.isfinite(voc_hat) and jsc_hat > 0) else np.nan
        ff_hat = float((vmpp_hat * impp_hat) / denom) if denom and np.isfinite(denom) else np.nan
    return {"Isc": jsc_hat, "Voc": voc_hat, "Vmpp": vmpp_hat, "FF": ff_hat}

def _load_inputs_json(p: Path):
    obj = json.loads(Path(p).read_text())
    if "scalars" in obj:
        s = obj["scalars"]
        return float(s["Jsc"]), float(s["Voc"]), float(s["FF"])
    # fallback fields
    return float(obj["Jsc"]), float(obj["Voc"]), float(obj["FF"])

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--curve", required=True, help="CSV with columns V, I or V, I_pred")
    ap.add_argument("--inputs", help="JSON produced by gradio_app (contains Jsc/Voc/FF)")
    ap.add_argument("--jsc", type=float)
    ap.add_argument("--voc", type=float)
    ap.add_argument("--ff",  type=float)
    ap.add_argument("--out", help="Optional PNG path for a plot")
    args = ap.parse_args()

    df = pd.read_csv(args.curve)
    v = df["V"].to_numpy()
    col = "I" if "I" in df.columns else ("I_pred" if "I_pred" in df.columns else None)
    if col is None:
        raise ValueError("Curve CSV must contain column 'I' or 'I_pred'.")
    i = df[col].to_numpy()

    # recompute scalars from the predicted curve
    pred = _estimate_scalars(v, i)

    # monotonic ratio
    d = np.diff(i)
    mono_ratio = float((d <= 1e-9).sum() / max(len(d), 1))
    neg_post_voc = float(np.mean(i[v >= pred["Voc"]] <= 1e-9)) if np.isfinite(pred["Voc"]) else np.nan

    print("=== Predicted curve summary ===")
    print(f"  points          : {len(v)}")
    print(f"  I(0) (Jsc_hat)  : {pred['Isc']:.6f}")
    print(f"  Voc_hat         : {pred['Voc']:.6f}")
    print(f"  Vmpp_hat        : {pred['Vmpp']:.6f}")
    print(f"  FF_hat          : {pred['FF']:.6f}")
    print(f"  monotone ratio  : {mono_ratio:.3f}  (1.0 is perfect)")
    print(f"  I<=0 for V>=Voc : {neg_post_voc}")

    # optional comparison to given scalars
    if args.inputs or (args.jsc is not None and args.voc is not None and args.ff is not None):
        if args.inputs:
            jsc, voc, ff = _load_inputs_json(Path(args.inputs))
        else:
            jsc, voc, ff = args.jsc, args.voc, args.ff
        def rel(a, b): 
            return np.nan if not np.isfinite(a) or not np.isfinite(b) or b==0 else float((a-b)/b)
        print("=== Comparison to provided scalars ===")
        print(f"  Jsc err (rel) : {rel(pred['Isc'], jsc): .4%}  (target {jsc:.6f})")
        print(f"  Voc err (rel) : {rel(pred['Voc'], voc): .4%}  (target {voc:.6f})")
        print(f"  FF  err (rel) : {rel(pred['FF'],  ff): .4%}  (target {ff:.6f})")

    # optional plot
    if args.out:
        import matplotlib.pyplot as plt
        fig = plt.figure(figsize=(6,4))
        ax = fig.add_subplot(111)
        ax.plot(v, i, lw=2, label="Predicted")
        if np.isfinite(pred["Voc"]):
            ax.axvline(pred["Voc"], ls="--", lw=1.2, label=f"Voc≈{pred['Voc']:.3f}")
        ax.axvline(pred["Vmpp"], ls="--", lw=1.2, label=f"Vmpp≈{pred['Vmpp']:.3f}")
        ax.axhline(pred["Isc"], ls=":", lw=1.2, label=f"Jsc≈{pred['Isc']:.3f}")
        ax.grid(alpha=0.35); ax.set_xlabel("Voltage (V)"); ax.set_ylabel("Current"); ax.legend()
        fig.tight_layout(); fig.savefig(args.out, dpi=150)
        print(f"Saved plot → {args.out}")

if __name__ == "__main__":
    main()
