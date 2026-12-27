"""Render a single polarity-colored time-slice image from a Metavision CSV file."""

import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt


def render_polarity_slice(
    csv_path: str,
    t_start_ms: float = 10000.0,
    window_ms: float = 20.0,
    width: int = 1280,
    height: int = 720,
) -> Path:
    """Load events from CSV, slice [t_start_ms, t_start_ms + window_ms], and save PNG."""
    events = np.loadtxt(csv_path, delimiter=",", dtype=np.int64)

    t_start_us = int(t_start_ms * 1000)
    t_end_us = int((t_start_ms + window_ms) * 1000)

    mask = (events[:, 3] >= t_start_us) & (events[:, 3] < t_end_us)
    win = events[mask]

    img = np.zeros((height, width, 3), dtype=np.uint8)
    off_ev = win[win[:, 2] == 0]
    on_ev = win[win[:, 2] == 1]

    # Paint OFF events red and ON events green
    img[off_ev[:, 1], off_ev[:, 0]] = [255, 0, 0]
    img[on_ev[:, 1], on_ev[:, 0]] = [0, 255, 0]

    out_path = Path(csv_path).with_name(
        f"{Path(csv_path).stem}_slice_{int(t_start_ms)}ms_{int(window_ms)}ms.png"
    )
    plt.imsave(out_path, img)

    print(f"Window: {t_start_ms:.1f} ms -> {t_start_ms + window_ms:.1f} ms")
    print(f"Events in window: {len(win)} (ON={len(on_ev)}, OFF={len(off_ev)})")
    print(f"Saved: {out_path}")
    return out_path


if __name__ == "__main__":
    csv_file = (
        sys.argv[1]
        if len(sys.argv) > 1
        else "Tagged_data/raw/Metavision_Output/camera0_250120_093719.csv"
    )
    start = float(sys.argv[2]) if len(sys.argv) > 2 else 10000.0
    win_ms = float(sys.argv[3]) if len(sys.argv) > 3 else 20.0
    render_polarity_slice(csv_file, t_start_ms=start, window_ms=win_ms)
