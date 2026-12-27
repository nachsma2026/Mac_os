"""Mini experiment running Zhang's MG-SNN temporal-coding math on MGSNNEventDataset."""

import time
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm

from mg_snn_adapter import MGSNNEventDataset


def mgsnn_forward_step(W: np.ndarray, img_lat: np.ndarray, tmax: int = 256, base_thr: float = 0.0, de_factor: float = 0.5):
    """Exact MG-SNN forward pass (vectorized for speed, float32)."""
    h, w = img_lat.shape
    num_neurons = h * w
    spike_img = np.zeros((h, w, tmax + 1), dtype=np.float32)
    yy, xx = np.mgrid[0:h, 0:w]
    spike_img[yy, xx, img_lat] = 1.0

    # Voltage[n, t] = cumulative sum of weights from input pixels that fired <= t
    voltage = np.cumsum(np.tensordot(W, spike_img, axes=([1, 2], [0, 1])), axis=1)

    flat_lat = img_lat.flatten().astype(np.float32)
    dynamic_thr = (base_thr + flat_lat[:, None] * de_factor)
    voltage[:, tmax] = dynamic_thr[:, 0] + 1.0

    firing_time = np.argmax(voltage > dynamic_thr, axis=1).astype(np.float32) + 1.0
    firing_time[firing_time > tmax] = float(tmax)
    return firing_time


def run_mini_experiment(
    stem: str = "camera0_250120_111420",
    train_start_ms: float = 10800.0,
    num_train_frames: int = 12,
    test_ms: float = 12000.0,
    epochs: int = 3,
):
    """Train MG-SNN on a short sequence of drone frames and visualize prediction on an unseen frame."""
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

    train_samples = [(stem, int((train_start_ms + i * 50.0) * 1000)) for i in range(num_train_frames)]
    test_sample = (stem, int(test_ms * 1000))
    ds.samples = train_samples + [test_sample]

    H, W_dim, tmax = ds.out_h, ds.out_w, ds.tmax
    num_classes = H * W_dim
    lr = 0.05
    lamda = 1e-6

    np.random.seed(0)
    W = np.random.uniform(-1.0, 1.0, size=(num_classes, H, W_dim)).astype(np.float32)

    print(f"Training MG-SNN on {num_train_frames} samples for {epochs} epochs...", flush=True)
    for ep in range(1, epochs + 1):
        t0 = time.time()
        mae_sum = 0.0
        for idx in tqdm(range(num_train_frames), desc=f"Epoch {ep}/{epochs}", leave=False):
            frames, label = ds[idx]
            target = label.flatten().astype(np.float32)
            # Use middle frame (or all 3) as in MG-SNN loop
            for img in frames:
                ft = mgsnn_forward_step(W, img, tmax=tmax)
                diff = target - ft
                delta_o = np.where(diff > 0, (diff ** 2) / (tmax ** 2), -(diff ** 2) / (tmax ** 2))
                norm = np.linalg.norm(delta_o)
                if norm > 0:
                    delta_o = delta_o / norm
                has_fired = img[None, :, :] < ft[:, None, None]
                W -= lr * delta_o[:, None, None] * has_fired
                W -= lr * lamda * W
                mae_sum += float(np.mean(np.abs(diff)))
        print(f"Epoch {ep}/{epochs} ({time.time()-t0:.1f}s) | Mean Train MAE: {mae_sum / (num_train_frames * 3):.2f}", flush=True)

    # Evaluate on unseen test frame
    t_frames, t_label = ds[num_train_frames]
    pred_ft = mgsnn_forward_step(W, t_frames[1], tmax=tmax).reshape(H, W_dim)

    fig, axes = plt.subplots(1, 5, figsize=(17, 3.5), dpi=120)
    titles = [
        "Input t-1",
        "Input t (middle)",
        "Input t+1",
        "MG-SNN Output (Predicted)",
        "Ground Truth (NPY)",
    ]
    panels = [
        tmax - t_frames[0],
        tmax - t_frames[1],
        tmax - t_frames[2],
        tmax - pred_ft,
        tmax - t_label,
    ]
    for ax, img, title in zip(axes, panels, titles):
        ax.imshow(img, cmap="gray", vmin=0, vmax=tmax)
        ax.set_title(title, fontsize=9)
        ax.axis("off")

    out_path = ds.csv_dir / f"{stem}_mgsnn_pred_{int(test_ms)}ms.png"
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved 5-panel comparison: {out_path}", flush=True)


if __name__ == "__main__":
    run_mini_experiment()
