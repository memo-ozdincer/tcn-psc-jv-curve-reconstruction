# solar-jv-net — Physics-Informed J–V Reconstruction (2-Stage: Vmpp → TCN + PCHIP)

Two-stage pipeline to reconstruct smooth, physically-plausible J–V curves from a device’s **31 parameters** plus **Jsc/Voc/FF**:

* **Stage-1:** Predict $V_\text{mpp}$ using a **blended LightGBM** (param-only + hybrid) with **isotonic calibration**.
* **Stage-2:** Query a **TCN** on the same **8-point, knee-anchored voltage slice** used in training, then **PCHIP** to a dense curve (masked past \~$V_\text{oc}$).

> **Note:** The model is now **pure TCN (no attention)**. An ablation study found attention added complexity without consistent gains for this task.

---

## Badges

![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)
![PyTorch](https://img.shields.io/badge/pytorch-%3E%3D2.1-orange)

---

## Table of Contents

1. [Why this exists](#why-this-exists)
2. [Key contributions](#key-contributions)
3. [Model architecture (concise)](#model-architecture-concise)
4. [Data & preprocessing](#data--preprocessing)
5. [Setup](#setup)
6. [Quickstart (end-to-end)](#quickstart-end-to-end)
7. [Artifacts saved](#artifacts-saved)
8. [Inference (CLI)](#inference-cli)
9. [Gradio app](#gradio-app)
10. [Evaluation & plots](#evaluation--plots)
11. [Configuration & hyperparameters](#configuration--hyperparameters)
12. [Repository layout](#repository-layout)
13. [Bring your own data](#bring-your-own-data)
14. [Reproducibility & performance notes](#reproducibility--performance-notes)
15. [Troubleshooting](#troubleshooting)
16. [Extending & customization](#extending--customization)
17. [Citations & references](#citations--references)
18. [License](#license)

---

## Why this exists

High-fidelity device simulation (e.g., COMSOL) is slow for large parameter sweeps. This repository replaces full sweeps with a **fast**, **physics-aware** regressor that respects J–V structure near the knee and open-circuit region.

---

## Key contributions

* **Two-stage design:** robust $V_\text{mpp}$ via **blended** LGBM + isotonic; curve detail via **TCN at 8 pts** → PCHIP.
* **Physics-aware loss:** monotonicity, curvature, global+local slope, $V_\text{mpp}$ alignment, $J_\text{sc}$/$V_\text{oc}$ penalties; **FF-adaptive knee weighting**.
* **Training-inference geometry match:** same knee-anchored 8-point slice used across both.
* **No Attention:** ablation showed **pure TCN** is simpler and just as strong here.

---

## Model architecture (concise)

| Block             | Notes                                                                                                                                   |
| ----------------- | --------------------------------------------------------------------------------------------------------------------------------------- |
| Param path        | MLP: 256 → 128 → 128, GELU + BatchNorm + Dropout                                                                                        |
| Voltage embedding | **Gaussian RBF** features on query voltages                                                                                             |
| Temporal core     | Dilated **TCN** (kernel=5, dilations \[1,2,4,8]) + channel-LayerNorm                                                                    |
| Output            | Linear head to current                                                                                                                  |
| Loss (weighted)   | Huber (FF-adaptive knee), monotonicity, curvature, global slope, knee-local slope, MPP alignment, $J_\text{sc}$/$V_\text{oc}$ penalties |
| Optimizer/sched   | AdamW + OneCycleLR                                                                                                                      |

---

## Data & preprocessing

Place **raw** data in `data/`:

* `LHS_parameters_m.txt` — shape `[N, 31]`, columns in **this order**:
  `lH, lP, lE, muHh, muPh, muPe, muEe, NvH, NcH, NvE, NcE, NvP, NcP, chiHh, chiHe, chiPh, chiPe, chiEh, chiEe, Wlm, Whm, epsH, epsP, epsE, Gavg, Aug, Brad, Taue, Tauh, vII, vIII`
* `iV_m.txt` — shape `[N, 29]` IVs on the coarse grid
  `v = [0:0.1:0.4, 0.425:0.025:1.4]`

Scripts will compute TRUE scalars ($J_\text{sc}, V_\text{oc}, V_\text{mpp}, FF$) and build splits.

---

## Setup

```bash
python3 -m venv venv
source venv/bin/activate
pip install -U pip
pip install -r requirements.txt
# Recommended: enable package imports
pip install -e .
# (Alternatively) export PYTHONPATH
# export PYTHONPATH=.
```

---

## Quickstart (end-to-end)

```bash
# 1) Extract scalars + splits
python -m scripts.extract_scalars_and_splits \
  --data-dir data \
  --artifacts-dir artifacts

# 2) Train Vmpp blender + calibrators
python -m scripts.train_vmpp \
  --data-dir data \
  --artifacts-dir artifacts

# 3) Train TCN (metrics + 6/6/6 plots)
python -m scripts.train_tcn \
  --data-dir data \
  --artifacts-dir artifacts \
  --epochs 50 --batch-size 128 --precision 16-mixed
  # add --compile on compatible GPUs if you want torch.compile
```

Outputs: metrics JSON, plots, and `tcn_state_dict.pt` in `artifacts/`.

---

## Artifacts saved

| File                         | Purpose                                      |
| ---------------------------- | -------------------------------------------- |
| `scalars.parquet`            | TRUE $Jsc, Voc, Vmpp, FF$                    |
| `splits.parquet`             | Train/val/test split                         |
| `feature_transformer.joblib` | Stage-1 params ColumnTransformer             |
| `vmpp_model_hybrid.joblib`   | LGBM (params + Isc/Voc/FF/Voc·FF)            |
| `vmpp_model_param.joblib`    | LGBM (params only)                           |
| `vmpp_calib_hybrid.joblib`   | Isotonic (hybrid branch)                     |
| `vmpp_calib_param.joblib`    | Isotonic (param branch)                      |
| `vmpp_blend.npy`             | `[a,b]` for $w = \sigma(a·FF+b)$             |
| `vmpp_calib_final.joblib`    | Final isotonic on blended output             |
| `param_tf_tcn.joblib`        | TCN params transformer                       |
| `scalar_tf.joblib`           | TCN scaler for `[I_ref, Vmpp_feat, Voc, FF]` |
| `tcn_state_dict.pt`          | TCN state\_dict + cfg + in\_dim              |
| `tcn_metrics.json`           | Test metrics (deploy)                        |
| `plots/*.png`                | Random/Best/Worst panels + R² histogram      |

---

## Inference (CLI)

The CLI reproduces training geometry: **predict Vmpp → build 8-pt slice → TCN on slice → PCHIP to dense grid → mask beyond \~Voc**.

```bash
python -m scripts.infer_cli \
  --artifacts-dir artifacts \
  --input-file samples/one_param.json \
  --jsc 20 --voc 1.1 --ff 0.75 \
  --vmax 1.4 --npts 2000 \
  --output-file artifacts/curve.csv
```

**Input JSON formats:**

* Dict with 31 keys matching column names.
* List of 31 values in the exact order above.

**Output CSV columns:**

* `V`
* `I_pred`
  (Only the **valid support** is returned; points past $V_\text{oc}$ are masked.)

---

## Gradio app

Interactive one-row inference UI: paste params JSON and Jsc/Voc/FF, preview a table, view a plot, download CSV.

```bash
python -m scripts.gradio_app
# For LAN access:
# python -m scripts.gradio_app --server-name 0.0.0.0
```

---

## Evaluation & plots

`train_tcn.py` writes metrics and plots to `artifacts/`:

* **Text metrics** (deploy view): MAE, RMSE, avg R², 10/50/90% R².
* **Panels (6 each):** Random / Best / Worst
  Ground truth (fine PCHIP from full IV), predicted recon (PCHIP from 8 pts), and the 8 sample points.
* **R² histogram**.

Files:

* `plots/tcn_samples_random_deploy.png`
* `plots/tcn_samples_best_deploy.png`
* `plots/tcn_samples_worst_deploy.png`
* `plots/tcn_r2_hist_deploy.png`
* `tcn_metrics.json`

---

## Configuration & hyperparameters

Set via script args + saved cfg:

* **Train:** `--epochs`, `--batch-size`, `--precision {16-mixed,32-true}`, `--compile`
* **TCN core:** dense units, filters, kernel, dilations, dropout, RBF bands/sigma
* **Loss weights:** Huber base + physics terms
* **Slice:** 8 points (3 pre-, 4 post-Vmpp), knee-anchored

Edit `scripts/train_tcn.py` to adjust defaults.

---

## Repository layout

```
.
├── scripts/
│   ├── extract_scalars_and_splits.py   # Cell 1
│   ├── train_vmpp.py                   # Cell 2
│   ├── train_tcn.py                    # Cell 3 + plots
│   ├── infer_cli.py                    # CLI + library inference
│   └── gradio_app.py                   # Simple UI
├── src/
│   ├── models/
│   │   └── tcn_core.py                 # MLP + RBF PE + dilated TCN
│   └── utils/
│       ├── data.py                     # coarse grid, PCHIP, slices, scaling, weights
│       └── transforms.py               # ColumnTransformer for the 31 params
├── artifacts/                          # outputs (created by scripts)
├── data/                               # put your raw files here
├── requirements.txt
├── README.md
└── LICENSE
```

---

## Bring your own data

**Have parameters + IVs?**
Just drop them in `data/` with the required filenames and run the 3 training commands.

**Have parameters + Jsc/Voc/FF but no IVs?**
You can **infer** new curves without retraining (that’s the main use case). Training requires IVs only to create supervision.

**Have different voltage grids?**
Training expects the provided coarse grid. For new datasets, adapt `src/utils/data.py` if the base grid changes.

---

## Reproducibility & performance notes

* Seeds are set, but cuDNN/autotune can add tiny noise. For strict determinism, disable cuDNN benchmark or run on CPU.
* `--precision 16-mixed` is great on modern GPUs; use `32-true` on CPU/older GPUs.
* Inference is fast: one 8-point forward + small PCHIP.

---

## Troubleshooting

**`ModuleNotFoundError: No module named 'src'`**
Run `pip install -e .` or `export PYTHONPATH=.`.

**LightGBM on macOS (OpenMP)**
Install `libomp`: `brew install libomp`, then `pip install lightgbm`.

**`Inference feature dim X != trained in_dim Y`**
Artifacts are mixed. Ensure `feature_transformer.joblib`, `param_tf_tcn.joblib`, `scalar_tf.joblib`, and `tcn_state_dict.pt` are from the **same run**.

**Curve ends early**
We mask beyond $V_\text{oc}$ (no PCHIP extrapolation). That’s expected.

---

## Extending & customization

* **Loss shaping:** Add/retune terms in `train_tcn.py` (`physics_loss`).
* **Embeddings:** Swap RBF for Fourier if desired (requires retrain).
* **Architectures:** Try different dilations/widths; keep the 8-point geometry for consistency.

---

## Citations & references

**Core ideas**

* Physics-Informed NNs: Raissi et al., *JCP* (2019).
* TCNs for sequence modeling: Bai et al., *arXiv:1803.01271* (2018).
* Positional encodings (general): Tancik et al., *arXiv:2006.10739* (2020).

**Notes**

* Earlier experiments included attention; **ablation** showed no consistent gains here → final model is **pure TCN**.

---

## License

MIT — see [LICENSE](LICENSE).

---

### TL;DR

1. Put your raw data in `data/`.
2. Run the 3 training scripts to fill `artifacts/`.
3. Use the CLI or Gradio to reconstruct curves for new parameters with Jsc/Voc/FF.
4. Inspect `artifacts/plots/` + `tcn_metrics.json` to judge quality.
