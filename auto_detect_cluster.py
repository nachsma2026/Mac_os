"""Automatic event-cluster detector (no NPY used for detection; NPY used only to evaluate)."""

import sys
from collections import deque
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw


def find_event_boxes(
    win_events: np.ndarray,
    width: int = 1280,
    height: int = 720,
    cell_size: int = 16,
    min_events_per_cell: int = 8,
    min_cluster_events: int = 20,
):
    """Group dense events into bounding boxes using a coarse spatial grid."""
    if len(win_events) == 0:
        return []

    gx_count = width // cell_size
    gy_count = height // cell_size

    # Count how many events fall into each (cell_size x cell_size) grid block
    grid = np.zeros((gy_count, gx_count), dtype=np.int32)
    cx = np.clip(win_events[:, 0] // cell_size, 0, gx_count - 1)
    cy = np.clip(win_events[:, 1] // cell_size, 0, gy_count - 1)
    np.add.at(grid, (cy, cx), 1)

    active = grid >= min_events_per_cell
    visited = np.zeros_like(active, dtype=bool)
    boxes = []

    # Connected components (8-neighborhood) over active grid cells
    for sy, sx in np.argwhere(active):
        if visited[sy, sx]:
            continue
        q = deque([(int(sy), int(sx))])
        visited[sy, sx] = True
        comp_cells = set()

        while q:
            y, x = q.popleft()
            comp_cells.add((y, x))
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    ny, nx = y + dy, x + dx
                    if 0 <= ny < gy_count and 0 <= nx < gx_count:
                        if active[ny, nx] and not visited[ny, nx]:
                            visited[ny, nx] = True
                            q.append((ny, nx))

        # Collect actual events belonging to this cluster of cells
        in_comp = np.array([(int(cy[i]), int(cx[i])) in comp_cells for i in range(len(win_events))])
        pts = win_events[in_comp]
        if len(pts) < min_cluster_events:
            continue

        x1, y1 = int(pts[:, 0].min()), int(pts[:, 1].min())
        x2, y2 = int(pts[:, 0].max()), int(pts[:, 1].max())
        boxes.append((x1, y1, x2 - x1 + 1, y2 - y1 + 1, len(pts)))

    return boxes


class SimpleTracker:
    """Confirm objects only if they persist across frames and actually move."""

    def __init__(self, max_dist: float = 45.0, min_hits: int = 5, min_travel_px: float = 10.0):
        self.max_dist = max_dist
        self.min_hits = min_hits
        self.min_travel_px = min_travel_px
        self.tracks = []  # dicts: cx, cy, start_cx, start_cy, box, hits, missed

    def update(self, boxes):
        """Match candidate boxes to existing tracks and return confirmed boxes."""
        for tr in self.tracks:
            tr["missed"] += 1

        for box in boxes:
            x, y, w, h, cnt = box
            cx, cy = x + w / 2.0, y + h / 2.0

            best_tr = None
            best_d = self.max_dist
            for tr in self.tracks:
                d = float(np.hypot(cx - tr["cx"], cy - tr["cy"]))
                if d < best_d:
                    best_d = d
                    best_tr = tr

            if best_tr is not None:
                best_tr["cx"] = cx
                best_tr["cy"] = cy
                best_tr["box"] = box
                best_tr["hits"] += 1
                best_tr["missed"] = 0
            else:
                self.tracks.append(
                    {
                        "cx": cx,
                        "cy": cy,
                        "start_cx": cx,
                        "start_cy": cy,
                        "box": box,
                        "hits": 1,
                        "missed": 0,
                    }
                )

        self.tracks = [tr for tr in self.tracks if tr["missed"] <= 1]

        confirmed = []
        for tr in self.tracks:
            if tr["missed"] == 0 and tr["hits"] >= self.min_hits:
                travel = float(np.hypot(tr["cx"] - tr["start_cx"], tr["cy"] - tr["start_cy"]))
                if travel >= self.min_travel_px:
                    confirmed.append(tr["box"])
        return confirmed


def run_auto_detection(
    csv_path: str,
    npy_path: str,
    t_start_ms: float = 10500.0,
    t_end_ms: float = 15500.0,
    window_ms: float = 50.0,
    width: int = 1280,
    height: int = 720,
) -> Path:
    """Detect moving clusters from CSV alone and compare visually against NPY."""
    events = np.loadtxt(csv_path, delimiter=",", dtype=np.int64)
    bboxes = np.load(npy_path)
    unique_ts = np.unique(bboxes["ts"]).astype(np.int64)
    tracker = SimpleTracker()

    frames = []
    detected_frames = 0
    raw_candidates_total = 0
    confirmed_total = 0
    total_frames = 0

    cur_ms = t_start_ms
    while cur_ms < t_end_ms:
        total_frames += 1
        w_start_us = int(cur_ms * 1000)
        w_end_us = int((cur_ms + window_ms) * 1000)
        w_mid_us = (w_start_us + w_end_us) // 2

        win = events[(events[:, 3] >= w_start_us) & (events[:, 3] < w_end_us)]
        raw_boxes = find_event_boxes(win, width=width, height=height)
        pred_boxes = tracker.update(raw_boxes)
        raw_candidates_total += len(raw_boxes)
        confirmed_total += len(pred_boxes)
        if pred_boxes:
            detected_frames += 1

        canvas = np.zeros((height, width, 3), dtype=np.uint8)
        off_ev = win[win[:, 2] == 0]
        on_ev = win[win[:, 2] == 1]
        canvas[off_ev[:, 1], off_ev[:, 0]] = [255, 0, 0]
        canvas[on_ev[:, 1], on_ev[:, 0]] = [0, 255, 0]

        img = Image.fromarray(canvas)
        draw = ImageDraw.Draw(img)

        # Draw Ground-Truth NPY boxes in yellow (for comparison only)
        nearest_ts = int(unique_ts[np.argmin(np.abs(unique_ts - w_mid_us))])
        if abs(nearest_ts - w_mid_us) <= int(window_ms * 1000):
            for box in bboxes[bboxes["ts"] == nearest_ts]:
                if int(box["class_id"]) in (0, 1):
                    x, y, w, h = float(box["x"]), float(box["y"]), float(box["w"]), float(box["h"])
                    draw.rectangle([x, y, x + w, y + h], outline=(255, 255, 0), width=2)

        # Draw our algorithm's automatic detection in cyan
        for x, y, w, h, cnt in pred_boxes:
            draw.rectangle([x - 2, y - 2, x + w + 2, y + h + 2], outline=(0, 255, 255), width=2)
            draw.text((x, max(y - 14, 2)), f"auto ({cnt} ev)", fill=(0, 255, 255))

        draw.text(
            (15, 15),
            f"t = {cur_ms / 1000:.2f} s | Yellow=GT (NPY) | Cyan=Auto (CSV only)",
            fill=(255, 255, 255),
        )
        frames.append(img)
        cur_ms += window_ms

    out_path = Path(csv_path).with_name(
        f"{Path(csv_path).stem}_autodetect_{int(t_start_ms)}ms_{int(t_end_ms)}ms.gif"
    )
    frames[0].save(
        out_path,
        save_all=True,
        append_images=frames[1:],
        duration=int(window_ms),
        loop=0,
    )

    print(f"Frames with confirmed detection: {detected_frames}/{total_frames}")
    print(f"Raw candidate boxes: {raw_candidates_total} -> After tracking filter: {confirmed_total}")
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
    run_auto_detection(csv_file, npy_file, t_start_ms=start, t_end_ms=end, window_ms=win_ms)
