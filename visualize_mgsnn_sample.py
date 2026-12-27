"""Visualize one 3-frame input + target mask from MGSNNEventDataset."""

import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

from mg_snn_adapter import MGSNNEventDataset


def render_mgsnn_sample(stem: str = "camera0_250120_111420", t_start_ms: float = 11950.0):
    """Build one (3, 100, 120) input + (100, 120) target mask and save a 4-panel PNG."""
    ds = MGSNNEventDataset.__new__(MGSNNEventDataset)
    ds.csv_dir = Path("Tagged_data/raw/Metavision_Output")
    ds.npy_dir = Path("Tagged_data/npy_bboxes")
    ds.win_us = 50000
    ds.orig_w, ds.orig_h = 1280, 720
    ds.out_h, ds.out_w = 100, 120
    ds.tmax = 256

    events = np.loadtxt(ds.csv_dir / f"{stem}.csv", delimiter=",", dtype=np.int64)
    bboxes = np.load(ds.npy_dir / f"{stem}.npy")
    unique_ts = np.unique(bboxes["ts"]).astype(np.int64)
    ds._cache = {stem: (events, bboxes, unique_ts)}
    ds.samples = [(stem, int(t_start_ms * 1000))]

    frames, label = ds[0]

    # Invert latency (tmax - latency) so active spikes appear bright white
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.5), dpi=120)
    titles = ["Input t-1", "Input t (middle)", "Input t+1", "MG-SNN Target Mask"]
    panels = [ds.tmax - frames[0], ds.tmax - frames[1], ds.tmax - frames[2], ds.tmax - label]

    for ax, img, title in zip(axes, panels, titles):
        ax.imshow(img, cmap="gray", vmin=0, vmax=ds.tmax)
        ax.set_title(title, fontsize=10)
        ax.axis("off")

    out_path = ds.csv_dir / f"{stem}_mgsnn_sample_{int(t_start_ms)}ms.png"
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_path}")
    return out_path


if __name__ == "__main__":
    s = sys.argv[1] if len(sys.argv) > 1 else "camera0_250120_111420"
    t = float(sys.argv[2]) if len(sys.argv) > 2 else 11950.0
    render_mgsnn_sample(s, t)
