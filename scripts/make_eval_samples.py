#!/usr/bin/env python3
import argparse, json, math
from pathlib import Path
import numpy as np, pandas as pd
from scipy.interpolate import PchipInterpolator

from src.utils.data import (
    COLNAMES, build_coarse_grid, compute_true_scalars
)

def _load_data(data_dir: Path, art_dir: Path):
    v_coarse = build_coarse_grid()
    iv_data  = np.loadtxt(data_dir/"iV_m.txt", delimiter=",")
    scalars  = pd.read_parquet(art_dir/"scalars.parquet")
    splits   = pd.read_parquet(art_dir/"splits.parquet")
    params   = pd.read_csv(data_dir/"LHS_parameters_m.txt", header=None, names=COLNAMES)
    # keep only rows that have valid scalars
    params = params.iloc[scalars.index.values].copy()
    params["sample_id"] = scalars.index.values
    params = params.set_index("sample_id").sort_index()
    return v_coarse, iv_data, scalars, splits, params

def _pick_test_sids(splits: pd.DataFrame, n: int, seed: int):
    sids = splits.index[splits["split"].eq("test")].to_numpy()
    rng = np.random.default_rng(seed)
    rng.shuffle(sids)
    return list(map(int, sids[:n]))

def _param_json_for_sid(params_df: pd.DataFrame, sid: int):
    row = params_df.loc[sid, COLNAMES].astype(float).to_dict()
    return row

def _truth_curve(v_coarse, iv_data, sid: int, vmax=1.4, npts=2000):
    # Reconstruct truth on a dense grid for nice overlays
    v_fine = np.linspace(0.0, float(vmax), int(npts))
    pi = PchipInterpolator(v_coarse, iv_data[sid], extrapolate=False)
    i_fine = pi(v_fine)
    mask = ~np.isnan(i_fine)
    return v_fine[mask], i_fine[mask]

# simple param noise: multiplicative for positive-only params; additive for possibly-signed
_POSITIVE_KEYS = {
    'lH','lP','lE','muHh','muPh','muPe','muEe','NvH','NcH','NvE','NcE','NvP','NcP',
    'Wlm','Whm','epsH','epsP','epsE','Gavg','Aug','Brad','Taue','Tauh','vII','vIII'
}
def _noisify(params: dict, pct: float, rng: np.random.Generator):
    noisy = params.copy()
    for k, v in params.items():
        if not isinstance(v, (int, float)) or not math.isfinite(v):
            continue
        if k in _POSITIVE_KEYS:
            noisy[k] = float(max(1e-12, v * (1.0 + rng.normal(0.0, pct))))
        else:
            noisy[k] = float(v + rng.normal(0.0, abs(v)*pct))
    return noisy

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--artifacts-dir", default="./artifacts")
    ap.add_argument("--out-dir", default="samples")
    ap.add_argument("--num", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--noise-pct", type=float, default=0.05, help="std as fraction of value")
    ap.add_argument("--vmax", type=float, default=1.4)
    ap.add_argument("--npts", type=int, default=2000)
    args = ap.parse_args()

    data_dir = Path(args.data_dir)
    art_dir  = Path(args.artifacts_dir)
    out_dir  = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)

    v_coarse, iv_data, scalars, splits, params_df = _load_data(data_dir, art_dir)
    sids = _pick_test_sids(splits, args.num, args.seed)

    rng = np.random.default_rng(args.seed)
    index = []
    for sid in sids:
        base_params = _param_json_for_sid(params_df, sid)
        v_true, i_true = _truth_curve(v_coarse, iv_data, sid, args.vmax, args.npts)
        # compute true scalars (for passing to inference)
        sc = compute_true_scalars(v_true, i_true)
        if sc is None:
            # fall back to catalog scalars if PCHIP failed on mask
            sc = scalars.loc[sid, ["Isc","Voc","Vmpp","FF"]].to_dict()

        # write base JSON + truth CSV
        base_json = out_dir/f"sample_{sid}.json"
        truth_csv = out_dir/f"sample_{sid}_truth_curve.csv"
        Path(base_json).write_text(json.dumps(base_params, indent=2))
        pd.DataFrame({"V": v_true, "I_true": i_true}).to_csv(truth_csv, index=False)

        noisy_files = []
        for k in (1,2,3):
            noisy = _noisify(base_params, args.noise_pct, rng)
            p = out_dir/f"sample_{sid}_noisy{k}.json"
            Path(p).write_text(json.dumps(noisy, indent=2))
            noisy_files.append(str(p))

        index.append({
            "sid": sid,
            "base_json": str(base_json),
            "noisy_jsons": noisy_files,
            "truth_csv": str(truth_csv),
            "scalars": {"Isc": sc["Isc"], "Voc": sc["Voc"], "Vmpp": sc["Vmpp"], "FF": sc["FF"]}
        })

    Path(out_dir/"index.json").write_text(json.dumps({"samples": index}, indent=2))
    print(f"Wrote {len(index)} samples to {out_dir} (and index.json)")
py
if __name__ == "__main__":
    main()
