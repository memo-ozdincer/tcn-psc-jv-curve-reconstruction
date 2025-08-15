#!/usr/bin/env python3
import argparse
from pathlib import Path
import numpy as np, pandas as pd, joblib, torch
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.utils.data import COLNAMES, build_coarse_grid, build_interpolator, make_slice, scale_by_isc, curvature_weights
from src.utils.transforms import get_param_transformer
from scripts.train_tcn import SimpleDS, TCNSystem, vmpp_pred_for_ids

def load_model(art_dir):
    ckpt = torch.load(art_dir/"tcn_state_dict.pt", map_location="cpu")
    model = TCNSystem(ckpt["in_dim"], ckpt["cfg"], steps_per_epoch=1, max_epochs=1)
    model.backbone.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model

def evaluate(data_dir, art_dir, plot=False):
    data_dir, art_dir = Path(data_dir), Path(art_dir)

    # Load core data
    params_df_all = pd.read_csv(data_dir/"LHS_parameters_m.txt", header=None, names=COLNAMES)
    iv_data       = np.loadtxt(data_dir/"iV_m.txt", delimiter=',')
    scalars_df    = pd.read_parquet(art_dir/"scalars.parquet")
    splits_df     = pd.read_parquet(art_dir/"splits.parquet")

    # Keep only valid IDs
    params_df_valid_all = params_df_all.iloc[scalars_df.index.values].copy()
    params_df_valid_all["sample_id"] = scalars_df.index.values
    params_df_valid_all = params_df_valid_all.set_index("sample_id").sort_index()

    v_coarse = build_coarse_grid()

    # Build slices
    v_slices, i_slices, isc_vals, kept_ids = [], [], [], []
    for sid in scalars_df.index.values:
        pi = build_interpolator(v_coarse, iv_data[sid])
        voc, vmpp, isc = scalars_df.loc[sid, ["Voc","Vmpp","Isc"]]
        v_slice, i_slice = make_slice(pi, float(voc), float(vmpp), seq_len=8, n_pre=3, n_post=4, anchor=True)
        if v_slice is None: continue
        v_slices.append(v_slice); i_slices.append(i_slice); isc_vals.append(float(isc)); kept_ids.append(sid)

    valid_ids = np.array(kept_ids, dtype=int)
    v_slices = np.array(v_slices, dtype=np.float32)
    _, i_scaled = zip(*[scale_by_isc(c, s) for c, s in zip(i_slices, isc_vals)])
    i_scaled = np.stack(i_scaled).astype(np.float32)
    w_samp   = curvature_weights(i_scaled)

    test_ids  = splits_df.index[splits_df["split"].eq("test")].tolist()
    id_to_row = {sid:i for i, sid in enumerate(valid_ids)}
    test_idx  = [id_to_row[sid] for sid in test_ids if sid in id_to_row]

    params_df_valid = params_df_valid_all.loc[valid_ids]
    scalars_used    = scalars_df.loc[valid_ids]

    # Features
    param_tf_tcn = joblib.load(art_dir/"param_tf_tcn.joblib")
    Xp_test  = param_tf_tcn.transform(params_df_valid.loc[test_ids, COLNAMES])

    vmpp_test_pred = vmpp_pred_for_ids(test_ids, params_df_valid, scalars_used, art_dir)
    scalar_tf = joblib.load(art_dir/"scalar_tf.joblib")
    I_ref_all = i_slices[:,0]
    Xs_test_dp = scalar_tf.transform(pd.DataFrame({
        "I_ref": I_ref_all[[id_to_row[s] for s in test_ids]],
        "Vmpp_feat": vmpp_test_pred,
        "Voc": scalars_used.loc[test_ids,"Voc"].values,
        "FF":  scalars_used.loc[test_ids,"FF"].values
    }, index=test_ids))

    # Dataset
    Xc_test = np.concatenate([Xp_test, Xs_test_dp], axis=1).astype(np.float32)
    ff_all = scalars_used["FF"].to_numpy(dtype=np.float32)
    ds_test = SimpleDS(torch.from_numpy(Xc_test),
                       torch.from_numpy(v_slices[test_idx]),
                       torch.from_numpy(i_scaled[test_idx]),
                       torch.from_numpy(w_samp[test_idx]),
                       torch.from_numpy(np.array(isc_vals)[test_idx]),
                       torch.from_numpy(vmpp_test_pred[test_idx]).float(),
                       torch.from_numpy(ff_all[test_idx]).float())
    dl_test = DataLoader(ds_test, batch_size=128, shuffle=False)

    # Model
    model = load_model(art_dir)

    all_true, all_pred = [], []
    with torch.no_grad():
        for b in dl_test:
            yhat = model(b["Xc"], b["v"])
            all_pred.append(yhat.numpy())
            all_true.append(b["y"].numpy())
    all_pred = np.vstack(all_pred)
    all_true = np.vstack(all_true)

    mae = mean_absolute_error(all_true, all_pred)
    rmse = math.sqrt(mean_squared_error(all_true, all_pred))
    r2 = r2_score(all_true, all_pred)

    print(f"MAE={mae:.6f}  RMSE={rmse:.6f}  R²={r2:.6f}")

    if plot:
        plt.figure()
        plt.plot(all_true[0], label="True")
        plt.plot(all_pred[0], label="Pred")
        plt.legend()
        plt.show()

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--artifacts-dir", default="./artifacts")
    ap.add_argument("--plot", action="store_true")
    args = ap.parse_args()
    evaluate(args.data_dir, args.artifacts_dir, args.plot)
