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

signals = np.load(signals_path)
signals = signals.astype(np.float32, copy=False)  # <-- add this line

metadata_df = pd.read_csv(metadata_path)
metadata = metadata_df[["age", "sex", "height", "weight"]].values
labels = metadata_df["sha_label"].values.astype(int)
N = signals.shape[0]

# -------------------------------
# Debug signal structure
# -------------------------------
print(f"✅ Loaded signals shape: {signals.shape}")
if signals.shape[1] != 12:
    print(f"⚠️ Detected wrong orientation, transposing from {signals.shape} to (N,12,5000)...")
    signals = np.transpose(signals, (0, 2, 1))
print(f"✅ Final signal shape after check: {signals.shape}")

# -------------------------------
# SHAP Utilities
# -------------------------------
lead_regions = {
    1: "lateral", 2: "inferior", 3: "inferior",
    4: "anterior", 5: "anterior", 6: "anterior",
    7: "anteroseptal", 8: "lateral", 9: "lateral",
    10: "augmented limb", 11: "augmented limb", 12: "augmented limb"
}

@lru_cache(maxsize=1)
def _background_tensors(k: int = 3):
    k = min(k, max(1, N))
    bg_sig = torch.tensor(signals[:k], dtype=torch.float32).to(device)
    bg_meta = torch.tensor(metadata[:k], dtype=torch.float32).to(device)
    return bg_sig, bg_meta

def _make_fig(x, y, title, highlights=None):
    # ---- sanitize data so Plotly always has something to draw ----
    y = np.asarray(y).astype(float).ravel()
    if y.size == 0 or not np.isfinite(y).any():
        # fallback: a short flat line so the panel is never empty
        y = np.zeros(50, dtype=float)
        x = np.arange(y.size)
    else:
        # if x wasn't provided correctly, rebuild it
        if x is None or len(x) != len(y):
            x = np.arange(len(y))
        # replace NaNs/infs with zeros
        y = np.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0)

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=x, y=y, mode="lines", name=title, line=dict(color="blue")))

    # SHAP highlights (if any)
    if highlights:
        for i in highlights:
            fig.add_vrect(x0=i, x1=i + 1,
                          fillcolor="rgba(255,0,0,0.6)",
                          opacity=0.8, line_width=0)

    # autoscale so tiny amplitudes are visible
    ymin = float(np.min(y)) if y.size else -1.0
    ymax = float(np.max(y)) if y.size else 1.0
    if ymin == ymax:  # avoid flat range
        ymin -= 1.0
        ymax += 1.0

    fig.update_layout(
        title=title,
        xaxis_title="Time",
        yaxis_title="Amplitude",
        height=300,
        yaxis=dict(range=[ymin, ymax], autorange=True)
    )
    fig.update_yaxes(showgrid=True, zeroline=True)

    return fig



# -------------------------------
# Debug: prove Plotly can draw
# -------------------------------
def _debug_plot_one():
    y = np.sin(np.linspace(0, 20*np.pi, 1000)).astype(np.float32) * 0.2
    x = np.arange(y.size, dtype=int)
    return _make_fig(x, y, "Debug Sine")

# Call it once at import to verify Plotly renders:
try:
    _ = _debug_plot_one()
    print("✅ Plotly debug figure created successfully.")
except Exception as e:
    print("❌ Plotly debug failed:", e)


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
        empty = tuple(_make_fig([], [], f"Lead {i+1}") for i in range(12))
        return "Invalid", "N/A", f"Index must be 0–{N-1}; Top-N 1–5.", *empty

    # Build tensors
    signal = torch.tensor(signals[index], dtype=torch.float32).unsqueeze(0).to(device)
    meta   = torch.tensor(metadata[index], dtype=torch.float32).unsqueeze(0).to(device)
    true_label = int(labels[index])

    # --- Fix possible wrong orientation (Hugging Face bug sometimes flips axes) ---
    if signal.shape[-2] != 12:
        print("⚠️ Fixing signal orientation for plotting")
        signal = signal.permute(0, 2, 1)

    # Debug print to verify signal data
    print(f"🩺 DEBUG Patient {index}: signal shape {signal.shape}, "
          f"min={signal.min().item():.3f}, max={signal.max().item():.3f}")

    # Predict
    with torch.no_grad():
        prob = float(model(signal, meta).squeeze().item())
        pred = 1 if prob >= 0.5 else 0

    report = f"Prediction: {'SHA' if pred else 'Non-SHA'} (prob={prob:.4f})"

    # SHAP (optional)
    show_shap = (true_label == 1 and prob > 0.5) or (true_label == 0 and prob >= 0.7)
    top_leads_idx, shap_values = [], None
    if show_shap:
        bg_sig, bg_meta = _background_tensors(5)
        explainer = shap.GradientExplainer(model, [bg_sig, bg_meta])
        shap_values = explainer.shap_values([signal, meta], nsamples=50)
        lead_scores = [(l, np.mean(np.abs(shap_values[0][0, l]))) for l in range(12)]
        lead_scores.sort(key=lambda x: x[1], reverse=True)
        top_leads_idx = [l for l, _ in lead_scores[:top_n]]

    # ---- build figures for all 12 leads (robust) ----
    figs = []
    ecg_np = signal[0].cpu().numpy()  # [12, T]

    # normalize for visibility but keep it numerically safe
    mean = ecg_np.mean(axis=1, keepdims=True)
    std  = ecg_np.std(axis=1, keepdims=True)
    std  = np.where(std < 1e-8, 1.0, std)  # avoid divide-by-0 -> NaNs
    ecg_vis = (ecg_np - mean) / std
    ecg_vis = np.nan_to_num(ecg_vis, nan=0.0, posinf=0.0, neginf=0.0)
    ecg_vis *= 8.0  # <<< amplify signal visibility

    print("Lead 1 raw min/max:", float(ecg_np[0].min()), float(ecg_np[0].max()))
    print("Lead 1 vis first 12:", ecg_vis[0, :12])

    T = ecg_vis.shape[1]
    x = np.arange(T, dtype=int)
    print(f"📊 Plotting {T} samples per lead. y-range lead-1: "
          f"[{ecg_vis[0].min():.3f}, {ecg_vis[0].max():.3f}]")

    for l in range(12):
        highlights = None
        title = f"Lead {l+1}"
        if show_shap and l in top_leads_idx:
            sv = shap_values[0][0, l]
            sv = np.nan_to_num(sv, nan=0.0, posinf=0.0, neginf=0.0)
            thr = np.percentile(np.abs(sv), 98)
            mask_idx = np.where(np.abs(sv) >= thr)[0].tolist()
            highlights = mask_idx
            title += " (Top SHAP)"
        figs.append(_make_fig(x, ecg_vis[l], title, highlights))

    if show_shap and top_leads_idx:
        top_leads = [f"Lead {l+1}" for l in top_leads_idx]
        regions = sorted({lead_regions[l+1] for l in top_leads_idx})
        report += f"\nSHAP applied to top {len(top_leads_idx)} leads: {', '.join(top_leads)}."
        report += f"\nAffected regions: {', '.join(regions)}."
    else:
        report += "\nSHAP explanation was not triggered."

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
