#!/usr/bin/env python3
"""
Inference CLI + library entrypoint.

- Reads one param row (JSON dict with COLNAMES keys OR a 31-length list)
- Stage-1: Vmpp via hybrid + param-only + isotonic + FF-blend
- Stage-2: TCN is queried ONLY at the same 8-point knee-anchored slice as training,
           then PCHIP reconstructs to the requested dense grid.

Example CLI:
python -m scripts.infer_cli --artifacts-dir ./artifacts \
  --input-file samples/one_param.json --jsc 20 --voc 1.1 --ff 0.75 \
  --vmax 1.4 --npts 2000 --output-file curve.csv
"""
import argparse, json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from scipy.interpolate import PchipInterpolator

from src.utils.data import COLNAMES
from src.models.tcn_core import TCNBackbone


# -------- Stage-1: Vmpp prediction (hybrid + param-only + isotonic + FF blend) --------
def _load_vmpp_artifacts(art_dir: Path):
    tf  = joblib.load(art_dir / "feature_transformer.joblib")
    m_h = joblib.load(art_dir / "vmpp_model_hybrid.joblib")
    m_p = joblib.load(art_dir / "vmpp_model_param.joblib")
    ch  = joblib.load(art_dir / "vmpp_calib_hybrid.joblib")
    cp  = joblib.load(art_dir / "vmpp_calib_param.joblib")
    a, b = np.load(art_dir / "vmpp_blend.npy")
    cf  = joblib.load(art_dir / "vmpp_calib_final.joblib")
    return tf, m_h, m_p, ch, cp, float(a), float(b), cf


def _predict_vmpp(row31, jsc: float, voc: float, ff: float, art_dir: Path) -> float:
    tf, m_h, m_p, ch, cp, a, b, cf = _load_vmpp_artifacts(art_dir)
    Xp = tf.transform(pd.DataFrame([row31], columns=COLNAMES))
    Xs = np.array([[jsc, voc, ff, voc * ff]], dtype=np.float32)
    ph = m_h.predict(np.concatenate([Xp, Xs], axis=1))
    pp = m_p.predict(Xp)
    ph_c = ch.predict(ph)
    pp_c = cp.predict(pp)
    w = 1.0 / (1.0 + np.exp(-(a * ff + b)))
    blend = w * ph_c + (1.0 - w) * pp_c
    vmpp = float(cf.predict([blend])[0])
    return float(np.clip(vmpp, 0.0, 0.995 * voc))


# -------- Stage-2 helpers (match training geometry) --------
def _make_infer_slice(voc: float, vmpp: float, seq_len=8, n_pre=3, n_post=4):
    """Build the SAME knee-anchored slice used in training (no PCHIP here)."""
    voc = float(voc); vmpp = float(vmpp)
    safe_vmpp = float(np.clip(vmpp, 1e-6, 0.99 * voc))
    v_pre  = np.linspace(0.0,        safe_vmpp, n_pre  + 2, endpoint=True)[:-1]
    v_post = np.linspace(safe_vmpp,  voc,       n_post + 2, endpoint=True)[1:]
    v_grid = np.unique(np.concatenate([v_pre, v_post]))
    v_slice = np.interp(np.linspace(0,1,seq_len),
                        np.linspace(0,1,len(v_grid)), v_grid).astype(np.float32)
    v_slice[0]  = 0.0
    v_slice[-1] = min(voc * 0.995, float(v_slice[-1]))
    return v_slice  # shape (T=8,)


def _load_tcn(art_dir: Path):
    ckpt = torch.load(art_dir / "tcn_state_dict.pt", map_location="cpu")
    in_dim = int(ckpt["in_dim"])
    cfg = ckpt["cfg"]
    model = TCNBackbone(in_dim=in_dim, cfg=cfg)
    sd_load = model.load_state_dict(ckpt["state_dict"], strict=False)
    missing = getattr(sd_load, "missing_keys", [])
    unexpected = getattr(sd_load, "unexpected_keys", [])
    if missing or unexpected:
        raise RuntimeError(
            f"TCN state_dict mismatch. Missing: {missing}; Unexpected: {unexpected}. "
            "Ensure src/models/tcn_core.py matches the version used to train."
        )
    model.eval()
    return model, cfg, in_dim


def _build_scalar_block_for_tcn(jsc: float, vmpp_feat: float, voc: float, ff: float, art_dir: Path):
    """
    Exact scalar feature block the TCN was trained with:
    columns = ['I_ref','Vmpp_feat','Voc','FF'] scaled by saved MinMaxScaler.
    I_ref == Jsc (current at 0 V).
    """
    scaler = joblib.load(art_dir / "scalar_tf.joblib")
    df = pd.DataFrame([[jsc, vmpp_feat, voc, ff]],
                      columns=["I_ref", "Vmpp_feat", "Voc", "FF"])
    Xs = scaler.transform(df).astype(np.float32)
    return Xs


def _build_param_block_for_tcn(row31, art_dir: Path):
    tf_tcn = joblib.load(art_dir / "param_tf_tcn.joblib")
    Xp = tf_tcn.transform(pd.DataFrame([row31], columns=COLNAMES)).astype(np.float32)
    return Xp


def predict_curve(row31, jsc, voc, ff, art_dir: Path, vmax=1.4, npts=2000):
    """
    Library entry used by Gradio. Returns (v: np.ndarray, i_pred: np.ndarray).

    IMPORTANT: We first predict at the 8-point training slice, then PCHIP
    to a dense grid; we return only the portion with valid support (≤~Voc).
    """
    art_dir = Path(art_dir)
    jsc = float(jsc); voc = float(voc); ff = float(ff)

    # Stage-1: Vmpp
    vmpp = _predict_vmpp(row31, jsc, voc, ff, art_dir)

    # Stage-2 features
    Xp = _build_param_block_for_tcn(row31, art_dir)                     # (1, P)
    Xs = _build_scalar_block_for_tcn(jsc, vmpp, voc, ff, art_dir)       # (1, 4_scaled)
    Xc = np.concatenate([Xp, Xs], axis=1).astype(np.float32)            # (1, in_dim)
    Xc_t = torch.from_numpy(Xc)

    # Voltage slice (like training)
    v_slice = _make_infer_slice(voc, vmpp, seq_len=8, n_pre=3, n_post=4)  # (8,)
    v_slc_t = torch.from_numpy(v_slice).unsqueeze(0)                       # (1, 8)

    # Load TCN & forward on the slice
    tcn, cfg, in_dim = _load_tcn(art_dir)
    if Xc.shape[1] != in_dim:
        raise ValueError(
            f"Inference feature dim {Xc.shape[1]} != trained in_dim {in_dim}. "
            "Likely mismatch between param_tf_tcn/scalar_tf and tcn_state_dict.pt."
        )

    with torch.no_grad():
        y_scaled = tcn(Xc_t, v_slc_t).numpy()[0]            # (8,) in [-1, +1]
        y_slice  = ((y_scaled + 1.0) / 2.0) * jsc           # denorm by Jsc

    # Reconstruct dense curve via PCHIP (no extrapolation)
    v_dense = np.linspace(0.0, float(vmax), int(npts)).astype(np.float32)
    recon = PchipInterpolator(v_slice, y_slice, extrapolate=False)(v_dense)
    mask = ~np.isnan(recon)
    return v_dense[mask], recon[mask]


# -------- CLI --------
def _read_input_json(path: Path):
    payload = json.loads(Path(path).read_text())
    if isinstance(payload, dict):
        missing = [c for c in COLNAMES if c not in payload]
        if missing:
            raise KeyError(f"Missing param keys in JSON: {missing}")
        return [payload[c] for c in COLNAMES]
    if not isinstance(payload, (list, tuple)) or len(payload) != len(COLNAMES):
        raise ValueError(f"Expected a 31-length list for params; got {type(payload)}")
    return list(payload)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifacts-dir", default="./artifacts")
    ap.add_argument("--input-file", required=True, help="JSON with {COLNAMES: value} or [31 values]")
    ap.add_argument("--jsc", type=float, required=True)
    ap.add_argument("--voc", type=float, required=True)
    ap.add_argument("--ff",  type=float, required=True)
    ap.add_argument("--vmax", type=float, default=1.4)
    ap.add_argument("--npts", type=int, default=2000)
    ap.add_argument("--output-file", required=True)
    args = ap.parse_args()

    art_dir = Path(args.artifacts_dir)
    row31 = _read_input_json(Path(args.input_file))

    v, i = predict_curve(row31, args.jsc, args.voc, args.ff, art_dir, args.vmax, args.npts)
    pd.DataFrame({"V": v, "I_pred": i}).to_csv(args.output_file, index=False)
    print("Saved curve →", args.output_file)


if __name__ == "__main__":
    main()
