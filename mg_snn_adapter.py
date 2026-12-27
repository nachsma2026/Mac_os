"""Adapter that feeds our CSV events + NPY boxes into Zhang's MG-SNN format (3 frames of 100x120)."""

import json
from pathlib import Path
import numpy as np
from torch.utils.data import Dataset


class MGSNNEventDataset(Dataset):
    """Build 3-frame (100x120) spike-latency inputs and middle-frame drone masks from CSV+NPY."""

    def __init__(
        self,
        split_name: str = "train",
        splits_path: str = "splits.json",
        csv_dir: str = "Tagged_data/raw/Metavision_Output",
        npy_dir: str = "Tagged_data/npy_bboxes",
        window_ms: float = 50.0,
        orig_w: int = 1280,
        orig_h: int = 720,
        out_h: int = 100,
        out_w: int = 120,
        tmax: int = 256,
        max_files: int = 0,
    ):
        self.csv_dir = Path(csv_dir)
        self.npy_dir = Path(npy_dir)
        self.win_us = int(window_ms * 1000)
        self.orig_w = orig_w
        self.orig_h = orig_h
        self.out_h = out_h
        self.out_w = out_w
        self.tmax = tmax

        splits = json.loads(Path(splits_path).read_text(encoding="utf-8"))
        stems = splits[split_name]
        if max_files > 0:
            stems = stems[:max_files]

        self.samples = []  # (stem, t_start_us)
        self._cache = {}   # stem -> (events, bboxes, unique_ts)

        for stem in stems:
            csv_file = self.csv_dir / f"{stem}.csv"
            npy_file = self.npy_dir / f"{stem}.npy"
            if not csv_file.exists() or not npy_file.exists():
                continue

            events = np.loadtxt(csv_file, delimiter=",", dtype=np.int64)
            if events.ndim == 1 or len(events) == 0:
                continue

            bboxes = np.load(npy_file)
            unique_ts = np.unique(bboxes["ts"]).astype(np.int64)
            self._cache[stem] = (events, bboxes, unique_ts)

            t_min = int(events[:, 3].min())
            t_max = int(events[:, 3].max())
            # Need 3 consecutive windows (3 * win_us)
            for t0 in range(t_min, t_max - 3 * self.win_us + 1, self.win_us):
                self.samples.append((stem, t0))

    def __len__(self) -> int:
        return len(self.samples)

    def _events_to_latency_frame(self, sub_events: np.ndarray) -> np.ndarray:
        """Convert events into a 100x120 spike-latency frame (exact MG-SNN encoding)."""
        img = np.zeros((self.out_h, self.out_w), dtype=np.float32)
        if len(sub_events) > 0:
            gx = np.clip((sub_events[:, 0] * self.out_w) // self.orig_w, 0, self.out_w - 1)
            gy = np.clip((sub_events[:, 1] * self.out_h) // self.orig_h, 0, self.out_h - 1)
            np.add.at(img, (gy, gx), 1.0)
            img = np.clip(img * 40.0, 0.0, 255.0)
        # MG-SNN encoding: brighter pixels (more events) fire earlier (smaller latency)
        return np.floor((255.0 - img) * self.tmax / 255.0).astype(np.int64)

    def _boxes_to_latency_mask(self, bboxes: np.ndarray, unique_ts: np.ndarray, t_mid_us: int) -> np.ndarray:
        """Build 100x120 target mask for the middle frame from drone/uav NPY boxes."""
        mask = np.zeros((self.out_h, self.out_w), dtype=np.float32)
        if len(unique_ts) > 0:
            nearest_ts = int(unique_ts[np.argmin(np.abs(unique_ts - t_mid_us))])
            if abs(nearest_ts - t_mid_us) <= self.win_us:
                for b in bboxes[bboxes["ts"] == nearest_ts]:
                    if int(b["class_id"]) in (0, 1):
                        x1 = max(0, int(float(b["x"]) * self.out_w / self.orig_w))
                        y1 = max(0, int(float(b["y"]) * self.out_h / self.orig_h))
                        x2 = min(self.out_w, int((float(b["x"]) + float(b["w"])) * self.out_w / self.orig_w) + 1)
                        y2 = min(self.out_h, int((float(b["y"]) + float(b["h"])) * self.out_h / self.orig_h) + 1)
                        mask[y1:y2, x1:x2] = 255.0
        return np.floor((255.0 - mask) * self.tmax / 255.0).astype(np.int64)

    def __getitem__(self, idx: int):
        stem, t0 = self.samples[idx]
        events, bboxes, unique_ts = self._cache[stem]

        frames = []
        for k in range(3):
            w0 = t0 + k * self.win_us
            w1 = w0 + self.win_us
            sub = events[(events[:, 3] >= w0) & (events[:, 3] < w1)]
            frames.append(self._events_to_latency_frame(sub))

        t_mid = t0 + self.win_us + self.win_us // 2
        label_frame = self._boxes_to_latency_mask(bboxes, unique_ts, t_mid)
        return np.stack(frames, axis=0), label_frame
