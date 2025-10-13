# make_demo_subset.py  (balanced by sha_label)
import numpy as np
import pandas as pd
from pathlib import Path

# === CONFIG ===
BASE_DIR = Path(__file__).resolve().parent
signals_path  = BASE_DIR / "data" / "processed_signals_5000.npy"
metadata_path = BASE_DIR / "data" / "metadata_with_sha_label.csv"

# Number of samples from each class
N_SAMPLES_PER_CLASS = 10  # you can change this (e.g. 20 or 30)

# Output paths
out_signals = BASE_DIR / "data" / "processed_signals_demo.npy"
out_meta    = BASE_DIR / "data" / "metadata_with_sha_label_demo.csv"

def main():
    print("Loading full dataset...")
    signals = np.load(signals_path, mmap_mode="r")
    meta = pd.read_csv(metadata_path)

    assert "sha_label" in meta.columns, "CSV must contain a column named 'sha_label'."

    # Separate SHA and Non-SHA indices
    sha_idx = meta.index[meta["sha_label"] == 1].tolist()
    nonsha_idx = meta.index[meta["sha_label"] == 0].tolist()

    print(f"Full dataset has {len(sha_idx)} SHA and {len(nonsha_idx)} Non-SHA patients")

    # Randomly sample from each class (to balance)
    np.random.seed(42)
    n = min(len(sha_idx), len(nonsha_idx), N_SAMPLES_PER_CLASS)
    sampled_sha = np.random.choice(sha_idx, n, replace=False)
    sampled_nonsha = np.random.choice(nonsha_idx, n, replace=False)

    subset_idx = np.concatenate([sampled_sha, sampled_nonsha])
    meta_subset = meta.iloc[subset_idx].copy()
    sig_subset = np.asarray(signals[subset_idx], dtype=np.float32)

    # Optional: sort by sha_label for cleaner display (Non-SHA first)
    order = np.argsort(meta_subset["sha_label"].values)
    meta_subset = meta_subset.iloc[order].reset_index(drop=True)
    sig_subset = sig_subset[order]

    # Add a clean demo_id (0–N-1)
    meta_subset["demo_id"] = np.arange(len(meta_subset))

    # Keep only needed columns
    keep_cols = ["demo_id", "patient_id", "age", "sex", "height", "weight", "sha_label"]
    meta_subset = meta_subset[keep_cols]

    # Save results
    out_signals.parent.mkdir(parents=True, exist_ok=True)
    np.save(out_signals, sig_subset)
    meta_subset.to_csv(out_meta, index=False)

    print(f"Saved balanced subset -> {out_signals} (shape={sig_subset.shape})")
    print(f"Saved metadata -> {out_meta} (rows={len(meta_subset)})")
    print("Demo dataset ready for Gradio! Update app.py paths to *_demo files.")
    

if __name__ == "__main__":
    main()
