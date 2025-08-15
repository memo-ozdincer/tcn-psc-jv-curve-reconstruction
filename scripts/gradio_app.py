#!/usr/bin/env python3
import json, uuid
from pathlib import Path

import gradio as gr
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from scripts.infer_cli import predict_curve
from src.utils.data import COLNAMES

ART_DIR = Path("./artifacts")

TEMPLATE = json.dumps({c: 0.0 for c in COLNAMES}, indent=2)


def _parse_params(json_text: str):
    try:
        payload = json.loads(json_text)
    except Exception as e:
        raise ValueError(f"JSON parse error: {e}")

    if isinstance(payload, dict):
        missing = [c for c in COLNAMES if c not in payload]
        if missing:
            raise KeyError(f"Missing keys in JSON: {missing}")
        row = [payload[c] for c in COLNAMES]
    elif isinstance(payload, (list, tuple)):
        if len(payload) != len(COLNAMES):
            raise ValueError(f"Expected a 31-length list; got length={len(payload)}")
        row = list(payload)
    else:
        raise TypeError("Params must be a JSON object (dict) or a 31-length list.")
    return row


def run_infer(json_text, jsc, voc, ff, vmax, npts):
    # Basic input validation early
    try:
        row = _parse_params(json_text)
        jsc = float(jsc); voc = float(voc); ff = float(ff)
        vmax = float(vmax); npts = int(npts)
        if not (0.0 < voc <= 2.0):
            raise ValueError("Voc must be in (0, 2].")
        if not (0.0 < ff <= 1.0):
            raise ValueError("FF must be in (0, 1].")
        if jsc <= 0:
            raise ValueError("Jsc (I_ref) must be > 0.")
        if npts < 16:
            raise ValueError("npts must be ≥ 16.")
    except Exception as e:
        return pd.DataFrame({"error": [str(e)]}), None, None

    # Predict (TCN on 8-pt slice; PCHIP to dense; masked to valid support)
    try:
        v, i = predict_curve(row, jsc, voc, ff, ART_DIR, vmax, npts)
    except Exception as e:
        return pd.DataFrame({"error": [f"Inference error: {e}"]}), None, None

    df = pd.DataFrame({"V": v, "I_pred": i})

    # Save CSV (only valid support returned by predict_curve)
    out_path = Path(f"curve_{uuid.uuid4().hex[:8]}.csv")
    df.to_csv(out_path, index=False)

    # Quick line plot
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(v, i, lw=2)
    ax.set_xlabel("Voltage (V)")
    ax.set_ylabel("Predicted Current")
    ax.grid(alpha=0.3)
    ax.set_title("Predicted J–V (PCHIP from training 8-pt slice)")
    fig.tight_layout()

    return df.head(50), str(out_path), fig


with gr.Blocks(title="J–V Reconstructor") as demo:
    gr.Markdown("### Paste JSON for the 31 params (keys must match column names) and enter Jsc/Voc/FF")

    with gr.Row():
        with gr.Column(scale=2):
            json_tb = gr.Textbox(
                lines=14, label="Params JSON", value=TEMPLATE, show_label=True
            )
            reset_btn = gr.Button("Reset to template", variant="secondary")
        with gr.Column(scale=1):
            jsc  = gr.Number(value=20.0, label="Jsc (I_ref)")
            voc  = gr.Number(value=1.10, label="Voc (V)")
            ff   = gr.Number(value=0.75, label="FF (0..1)")
            vmax = gr.Number(value=1.40, label="Vmax for CSV")
            npts = gr.Number(value=2000, label="Points for CSV")
            btn  = gr.Button("Predict", variant="primary")

    out_df   = gr.Dataframe(label="Preview (first 50 rows)")
    out_file = gr.File(label="Download CSV")
    out_plot = gr.Plot(label="Predicted curve")

    reset_btn.click(lambda: TEMPLATE, outputs=json_tb)
    btn.click(run_infer, [json_tb, jsc, voc, ff, vmax, npts], [out_df, out_file, out_plot])

if __name__ == "__main__":
    # If you want LAN access: demo.launch(server_name="0.0.0.0")
    demo.launch()
