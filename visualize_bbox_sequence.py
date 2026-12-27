"""Generate an animated GIF of polarity time-slices with NPY bounding boxes overlaid."""

import sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw

CLASS_NAMES = {
    0: "drone",
    1: "uav",
    2: "bird",
    3: "fly",
    4: "noise",
}


def render_bbox_gif(
    csv_path: str,
    npy_path: str,
    t_start_ms: float = 10500.0,
    t_end_ms: float = 15500.0,
    window_ms: float = 50.0,
    width: int = 1280,
    height: int = 720,
) -> Path:
    """Slice [t_start_ms, t_end_ms] into window_ms frames, overlay NPY boxes, save GIF."""
    events = np.loadtxt(csv_path, delimiter=",", dtype=np.int64)
    bboxes = np.load(npy_path)
    unique_ts = np.unique(bboxes["ts"]).astype(np.int64)

    frames = []
    cur_ms = t_start_ms
    while cur_ms < t_end_ms:
        w_start_us = int(cur_ms * 1000)
        w_end_us = int((cur_ms + window_ms) * 1000)
        w_mid_us = (w_start_us + w_end_us) // 2

        mask = (events[:, 3] >= w_start_us) & (events[:, 3] < w_end_us)
        win = events[mask]

        canvas = np.zeros((height, width, 3), dtype=np.uint8)
        off_ev = win[win[:, 2] == 0]
        on_ev = win[win[:, 2] == 1]
        canvas[off_ev[:, 1], off_ev[:, 0]] = [255, 0, 0]
        canvas[on_ev[:, 1], on_ev[:, 0]] = [0, 255, 0]

        img = Image.fromarray(canvas)
        draw = ImageDraw.Draw(img)

        nearest_ts = int(unique_ts[np.argmin(np.abs(unique_ts - w_mid_us))])
        if abs(nearest_ts - w_mid_us) <= int(window_ms * 1000):
            for box in bboxes[bboxes["ts"] == nearest_ts]:
                x, y, w, h = float(box["x"]), float(box["y"]), float(box["w"]), float(box["h"])
                cls_id = int(box["class_id"])
                cls_name = CLASS_NAMES.get(cls_id, f"class_{cls_id}")
                color = (255, 255, 0) if cls_id in (0, 1) else (150, 150, 150)

                draw.rectangle([x, y, x + w, y + h], outline=color, width=2)
                draw.text((x, max(y - 12, 2)), f"{cls_name} ({cls_id})", fill=color)

        draw.text((15, 15), f"t = {cur_ms / 1000:.2f} s", fill=(255, 255, 255))
        frames.append(img)
        cur_ms += window_ms

    out_path = Path(csv_path).with_name(
        f"{Path(csv_path).stem}_bbox_{int(t_start_ms)}ms_{int(t_end_ms)}ms.gif"
    )
    frames[0].save(
        out_path,
        save_all=True,
        append_images=frames[1:],
        duration=int(window_ms),
        loop=0,
    )

    print(f"Rendered {len(frames)} frames ({t_start_ms:.0f} -> {t_end_ms:.0f} ms)")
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
    start = float(sys.argv[3]) if len(sys.argv) > 3 else 10500.0
    end = float(sys.argv[4]) if len(sys.argv) > 4 else 15500.0
    win_ms = float(sys.argv[5]) if len(sys.argv) > 5 else 50.0
    render_bbox_gif(csv_file, npy_file, t_start_ms=start, t_end_ms=end, window_ms=win_ms)
