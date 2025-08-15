# src/utils/data.py
from pathlib import Path
import numpy as np
from scipy.interpolate import PchipInterpolator
import pandas as pd

COLNAMES = [
    'lH','lP','lE','muHh','muPh','muPe','muEe','NvH','NcH','NvE','NcE','NvP','NcP',
    'chiHh','chiHe','chiPh','chiPe','chiEh','chiEe','Wlm','Whm','epsH','epsP','epsE',
    'Gavg','Aug','Brad','Taue','Tauh','vII','vIII'
]

def build_coarse_grid():
    return np.concatenate([
        np.arange(0, 0.4 + 1e-8, 0.1),
        np.arange(0.425, 1.4 + 1e-8, 0.025)
    ]).astype(np.float32)

def compute_true_scalars(v_grid: np.ndarray, i_curve: np.ndarray):
    """Isc (at 0V), Voc (first zero crossing by PCHIP), Vmpp/FF on fine grid."""
    if np.count_nonzero(~np.isnan(i_curve)) < 4:
        return None
    isc = float(i_curve[0])
    if isc <= 1e-9:
        return None
    pi = PchipInterpolator(v_grid, i_curve, extrapolate=False)
    v_fine = np.linspace(v_grid[0], v_grid[-1], 2000)
    i_fine = pi(v_fine)
    zero_idx = np.where(i_fine <= 0)[0]
    if len(zero_idx) == 0:
        return None
    voc = float(v_fine[zero_idx[0]])
    mask = v_fine <= voc
    v_s, i_s = v_fine[mask], i_fine[mask]
    if len(v_s) == 0:
        return None
    p = v_s * i_s
    k = int(np.argmax(p))
    vmpp, impp = float(v_s[k]), float(i_s[k])
    if voc * isc < 1e-9:
        return None
    ff = float((vmpp * impp) / (voc * isc))
    return {"Isc": isc, "Voc": voc, "Vmpp": vmpp, "FF": ff}

def build_interpolator(v_coarse: np.ndarray, i_raw: np.ndarray):
    return PchipInterpolator(v_coarse, i_raw, extrapolate=False)

def make_slice(pi, voc_true, vmpp_true, seq_len=8, n_pre=3, n_post=4, anchor=True):
    safe_vmpp = np.clip(vmpp_true, 1e-6, voc_true*0.99)
    v_pre  = np.linspace(0, safe_vmpp, n_pre + 2, endpoint=True)[:-1]
    v_post = np.linspace(safe_vmpp, voc_true, n_post + 2, endpoint=True)[1:]
    v_grid = np.unique(np.concatenate([v_pre, v_post]))
    v_slice = np.interp(np.linspace(0,1,seq_len), np.linspace(0,1,len(v_grid)), v_grid).astype(np.float32)
    if anchor:
        v_slice[0]  = 0.0
        v_slice[-1] = min(float(voc_true)*0.995, float(v_slice[-1]))
    i_slice = pi(v_slice).astype(np.float32)
    if np.any(np.isnan(i_slice)) or i_slice.size != seq_len:
        return None, None
    return v_slice, i_slice

def scale_by_isc(i_slice, isc):
    return float(isc), (2.0 * (i_slice / isc) - 1.0).astype(np.float32)

def curvature_weights(y_scaled, alpha=4.0, power=1.5):
    pad = np.pad(y_scaled, ((0,0),(1,1)), mode='edge')
    kappa = np.abs(pad[:,2:] - 2*pad[:,1:-1] + pad[:,:-2])
    m = np.max(kappa, axis=1, keepdims=True); m[m<1e-9]=1.0
    return (1.0 + alpha * (kappa/m)**power).astype(np.float32)
