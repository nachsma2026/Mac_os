"""Render a polarity time-slice from CSV with matching NPY bounding boxes overlaid."""

import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches

CLASS_NAMES = {
    0: "drone",
    1: "uav",
    2: "bird",
    3: "fly",
    4: "noise",
}


def render_slice_with_bbox(
    csv_path: str,
    npy_path: str,
    t_start_ms: float = 12000.0,
    window_ms: float = 20.0,
    width: int = 1280,
    height: int = 720,
) -> Path:
    """Slice events in [t_start_ms, t_start_ms + window_ms] and draw closest NPY boxes."""
    events = np.loadtxt(csv_path, delimiter=",", dtype=np.int64)
    bboxes = np.load(npy_path)

    t_start_us = int(t_start_ms * 1000)
    t_end_us = int((t_start_ms + window_ms) * 1000)
    t_mid_us = (t_start_us + t_end_us) // 2

    # 1. Filter events inside the chosen time window
    ev_mask = (events[:, 3] >= t_start_us) & (events[:, 3] < t_end_us)
    win = events[ev_mask]

    img = np.zeros((height, width, 3), dtype=np.uint8)
    off_ev = win[win[:, 2] == 0]
    on_ev = win[win[:, 2] == 1]
    img[off_ev[:, 1], off_ev[:, 0]] = [255, 0, 0]
    img[on_ev[:, 1], on_ev[:, 0]] = [0, 255, 0]

    # 2. Find the nearest timestamp in the NPY annotations (cast to int64 to avoid uint64 underflow)
    unique_ts = np.unique(bboxes["ts"]).astype(np.int64)
    nearest_ts = int(unique_ts[np.argmin(np.abs(unique_ts - t_mid_us))])
    matched_boxes = bboxes[bboxes["ts"] == nearest_ts]

    # 3. Plot image and overlay bounding boxes
    fig, ax = plt.subplots(figsize=(12.8, 7.2), dpi=100)
    ax.imshow(img)

    for box in matched_boxes:
        x, y, w, h = float(box["x"]), float(box["y"]), float(box["w"]), float(box["h"])
        cls_id = int(box["class_id"])
        cls_name = CLASS_NAMES.get(cls_id, f"class_{cls_id}")

        rect = patches.Rectangle(
            (x, y),
            w,
            h,
            linewidth=1.5,
            edgecolor="yellow",
            facecolor="none",
        )
        ax.add_patch(rect)
        ax.text(
            x,
            max(y - 5, 10),
            f"{cls_name} ({cls_id})",
            color="yellow",
            fontsize=10,
            weight="bold",
        )

    ax.set_title(
        f"{Path(csv_path).stem} | events: {t_start_ms:.0f}-{t_start_ms + window_ms:.0f} ms "
        f"| bbox ts: {nearest_ts / 1000:.0f} ms"
    )
    ax.axis("off")

    out_path = Path(csv_path).with_name(
        f"{Path(csv_path).stem}_bbox_{int(t_start_ms)}ms_{int(window_ms)}ms.png"
    )
    fig.savefig(out_path, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)

    print(f"Events window: {t_start_ms:.1f} -> {t_start_ms + window_ms:.1f} ms ({len(win)} events)")
    print(f"Matched NPY timestamp: {nearest_ts / 1000:.1f} ms ({len(matched_boxes)} boxes)")
    for box in matched_boxes:
        cls_name = CLASS_NAMES.get(int(box["class_id"]), "unknown")
        print(
            f"  -> {cls_name}: x={box['x']:.1f}, y={box['y']:.1f}, "
            f"w={box['w']:.1f}, h={box['h']:.1f}"
        )
    print(f"Saved: {out_path}")
    return out_path


if __name__ == "__main__":
    csv_file = (
        sys.argv[1]
        if len(sys.argv) > 1
        else "Tagged_data/raw/Metavision_Output/camera0_250120_111420.csv"
    )
    npy_file = (
        sys.argv[2]
        if len(sys.argv) > 2
        else "Tagged_data/npy_bboxes/camera0_250120_111420.npy"
    )
    start = float(sys.argv[3]) if len(sys.argv) > 3 else 12000.0
    win_ms = float(sys.argv[4]) if len(sys.argv) > 4 else 20.0
    render_slice_with_bbox(csv_file, npy_file, t_start_ms=start, window_ms=win_ms)
