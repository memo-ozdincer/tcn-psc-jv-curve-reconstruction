#!/usr/bin/env python3
import argparse, json
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split
from src.utils.data import COLNAMES, build_coarse_grid, compute_true_scalars

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True, help="Folder with LHS_parameters_m.txt and iV_m.txt")
    ap.add_argument("--artifacts-dir", default="./artifacts", help="Output folder for scalars/splits")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--test-frac", type=float, default=0.20)
    args = ap.parse_args()

    data_dir = Path(args.data_dir)
    art_dir  = Path(args.artifacts_dir); art_dir.mkdir(parents=True, exist_ok=True)

    params_df = pd.read_csv(data_dir/"LHS_parameters_m.txt", header=None, names=COLNAMES)
    iv_data   = np.loadtxt(data_dir/"iV_m.txt", delimiter=',')

    v_coarse = build_coarse_grid()
    rows, valid_mask = [], np.zeros(len(iv_data), dtype=bool)
    for i in range(len(iv_data)):
        s = compute_true_scalars(v_coarse, iv_data[i])
        if s is None: continue
        rows.append({"sample_id": i, **s}); valid_mask[i] = True

    scalars_df = pd.DataFrame(rows).set_index("sample_id").sort_index()
    params_df_valid = params_df.iloc[valid_mask.nonzero()[0]].reset_index(drop=True)
    params_df_valid["sample_id"] = scalars_df.index.values
    params_df_valid = params_df_valid.set_index("sample_id").sort_index()
    assert len(params_df_valid) == len(scalars_df)

    all_ids = scalars_df.index.values
    train_ids, test_ids = train_test_split(all_ids, test_size=args.test_frac, random_state=args.seed)
    train_ids, val_ids  = train_test_split(train_ids, test_size=args.val_frac, random_state=args.seed)

    splits = pd.Series(index=all_ids, dtype=object)
    splits.loc[train_ids] = "train"; splits.loc[val_ids] = "val"; splits.loc[test_ids] = "test"
    splits_df = splits.rename("split").to_frame()

    scalars_path = art_dir/"scalars.parquet"
    splits_path  = art_dir/"splits.parquet"
    scalars_df.to_parquet(scalars_path)
    splits_df.to_parquet(splits_path)
    print(f"Saved TRUE scalars → {scalars_path} (rows={len(scalars_df)})")
    print(f"Saved splits       → {splits_path}   (train={len(train_ids)}, val={len(val_ids)}, test={len(test_ids)})")

if __name__ == "__main__":
    main()
