import os
import sys
import socket
import torch
import numpy as np
import pandas as pd
import shap
import gradio as gr
import plotly.graph_objects as go
from functools import lru_cache

# -------------------------------
# Project Info
# -------------------------------
APP_TITLE = "💓 Heart AI — Deep Learning for ECG SHA Detection"
APP_DESC = """
An interactive deep learning demo that detects SHA patterns from ECG signals.
Explore how a multimodal ResNet1D model combines signal and metadata inputs to
make predictions, with SHAP highlighting the most influential ECG regions.

👤 **Created by Marwan Shamsan**
"""

# -------------------------------
# Paths
# -------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(BASE_DIR, "models"))

from resnet1d import resnet1d18  # Ensure models/resnet1d.py exists

# -------------------------------
# Model Definition
# -------------------------------
class MultimodalResNet1D_18(torch.nn.Module):
    def __init__(self, metadata_input_dim: int = 4):
        super().__init__()
        self.signal_model = resnet1d18(input_channels=12, num_classes=128)
        self.metadata_fc1 = torch.nn.Linear(metadata_input_dim, 32)
        self.metadata_fc2 = torch.nn.Linear(32, 16)
        self.combined_fc1 = torch.nn.Linear(128 + 16, 64)
        self.dropout = torch.nn.Dropout(0.6)
        self.output = torch.nn.Linear(64, 1)

    def forward(self, signal_input, metadata_input):
        signal_features = self.signal_model(signal_input)
        meta = torch.nn.functional.relu(self.metadata_fc1(metadata_input))
        meta = torch.nn.functional.relu(self.metadata_fc2(meta))
        combined = torch.cat([signal_features, meta], dim=1)
        combined = torch.nn.functional.relu(self.combined_fc1(combined))
        combined = self.dropout(combined)
        out = torch.sigmoid(self.output(combined))
        return out

# -------------------------------
# Load Artifacts
# -------------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model_path = os.path.join(BASE_DIR, "weights", "best_model_weights.pth")
signals_path = os.path.join(BASE_DIR, "data", "processed_signals_demo.npy")
metadata_path = os.path.join(BASE_DIR, "data", "metadata_with_sha_label_demo.csv")

model = MultimodalResNet1D_18(metadata_input_dim=4).to(device)
model.load_state_dict(torch.load(model_path, map_location=device))
model.eval()

signals = np.load(signals_path, mmap_mode="r")  # shape [N, 12, 5000]
metadata_df = pd.read_csv(metadata_path)
metadata = metadata_df[["age", "sex", "height", "weight"]].values
labels = metadata_df["sha_label"].values.astype(int)
N = signals.shape[0]

# -------------------------------
# SHAP Utilities
# -------------------------------
@lru_cache(maxsize=1)
def _background_tensors(k: int = 3):
    """Small cached background for SHAP (optimized for CPU)."""
    k = min(k, max(1, N))
    bg_sig = torch.tensor(signals[:k], dtype=torch.float32).permute(0, 2, 1).to(device)
    bg_meta = torch.tensor(metadata[:k], dtype=torch.float32).to(device)
    return bg_sig, bg_meta

def _make_fig(x, y, title, highlights=None):
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=x, y=y, mode="lines", name=title, line=dict(color="blue")))
    if highlights:
        for i in highlights:
            fig.add_vrect(x0=i, x1=i+1, fillcolor="rgba(255,0,0,0.6)", opacity=0.8, line_width=0)
    fig.update_layout(title=title, xaxis_title="Time", yaxis_title="Amplitude", height=300)
    return fig

# -------------------------------
# Inference & SHAP
# -------------------------------
def explain_all_leads(index, top_n):
    try:
        index = int(index)
        top_n = int(top_n)
        assert 0 <= index < N
        assert 1 <= top_n <= 5
    except Exception:
        return "Invalid", "N/A", "Index must be between 0 and N-1", *[_make_fig([], [], f"Lead {i+1}") for i in range(12)]

    signal = torch.tensor(signals[index], dtype=torch.float32).unsqueeze(0).permute(0, 2, 1).to(device)
    meta = torch.tensor(metadata[index], dtype=torch.float32).unsqueeze(0).to(device)
    true_label = int(labels[index])

    with torch.no_grad():
        prob = float(model(signal, meta).squeeze().item())
        pred = 1 if prob >= 0.5 else 0

    report = f"Prediction: {'SHA' if pred else 'Non-SHA'} (prob={prob:.4f})"

    bg_sig, bg_meta = _background_tensors()
    explainer = shap.GradientExplainer(model, [bg_sig, bg_meta])
    shap_values = explainer.shap_values([signal, meta], nsamples=20)

    lead_scores = [(l, np.mean(np.abs(shap_values[0][0, l]))) for l in range(12)]
    top_leads_idx = [l for l, _ in sorted(lead_scores, key=lambda x: x[1], reverse=True)[:top_n]]

    figs = []
    ecg_np = signal[0].cpu().numpy()
    T = ecg_np.shape[1]
    x = np.arange(T)
    for l in range(12):
        highlights = None
        title = f"Lead {l+1}"
        if l in top_leads_idx:
            sv = shap_values[0][0, l]
            thr = np.percentile(np.abs(sv), 98)
            highlights = np.where(np.abs(sv) >= thr)[0].tolist()
            title += " (Top SHAP)"
        figs.append(_make_fig(x, ecg_np[l], title, highlights))

    return ("SHA" if pred else "Non-SHA"), f"{prob:.4f}", report, *figs

# -------------------------------
# Gradio UI
# -------------------------------
index_help = f"Patient Index (0–{N-1})"
demo = gr.Interface(
    fn=explain_all_leads,
    inputs=[
        gr.Number(label=index_help, precision=0, value=0),
        gr.Slider(minimum=1, maximum=5, step=1, label="Top-N SHAP Leads", value=3),
    ],
    outputs=[
        gr.Label(label="Prediction"),
        gr.Textbox(label="SHA Probability"),
        gr.Textbox(label="Explanation Summary", lines=4),
        *[gr.Plot(label=f"Lead {i+1}") for i in range(12)],
    ],
    title=APP_TITLE,
    description=APP_DESC,
)

if __name__ == "__main__":
    port = int(os.getenv("PORT", "7860"))
    demo.launch(server_name="0.0.0.0", server_port=port, show_error=True)
