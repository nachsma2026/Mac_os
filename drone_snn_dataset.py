"""PyTorch Dataset that turns CSV events + NPY boxes into [T, 2, H, W] SpikingJelly tensors."""

import json
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset


class EventDroneDataset(Dataset):
    """Load event clips of T time-slices (2 polarity channels) with binary drone labels."""

    def __init__(
        self,
        split_name: str = "train",
        splits_path: str = "splits.json",
        csv_dir: str = "Tagged_data/raw/Metavision_Output",
        npy_dir: str = "Tagged_data/npy_bboxes",
        num_steps: int = 10,
        step_ms: float = 20.0,
        orig_w: int = 1280,
        orig_h: int = 720,
        downsample: int = 4,
        max_files: int = 0,
    ):
        self.csv_dir = Path(csv_dir)
        self.npy_dir = Path(npy_dir)
        self.num_steps = num_steps
        self.step_us = int(step_ms * 1000)
        self.clip_us = self.num_steps * self.step_us
        self.downsample = downsample
        self.w = orig_w // downsample
        self.h = orig_h // downsample

        splits = json.loads(Path(splits_path).read_text(encoding="utf-8"))
        stems = splits[split_name]
        if max_files > 0:
            stems = stems[:max_files]

        self.samples = []  # list of (stem, t_start_us, label)
        self._cache = {}   # stem -> (events_array, drone_ts_array)

        for stem in stems:
            csv_file = self.csv_dir / f"{stem}.csv"
            npy_file = self.npy_dir / f"{stem}.npy"
            if not csv_file.exists() or not npy_file.exists():
                continue

            events = np.loadtxt(csv_file, delimiter=",", dtype=np.int64)
            if events.ndim == 1 or len(events) == 0:
                continue

            bboxes = np.load(npy_file)
            drone_mask = (bboxes["class_id"] == 0) | (bboxes["class_id"] == 1)
            drone_ts = np.sort(np.unique(bboxes["ts"][drone_mask]).astype(np.int64))

            ts_col = np.ascontiguousarray(events[:, 3])
            self._cache[stem] = (events, ts_col, drone_ts)

            t_min = int(ts_col[0])
            t_max = int(ts_col[-1])
            for t0 in range(t_min, t_max - self.clip_us + 1, self.clip_us):
                t1 = t0 + self.clip_us
                i0 = int(np.searchsorted(drone_ts, t0, side="left"))
                i1 = int(np.searchsorted(drone_ts, t1, side="left"))
                has_drone = int(i1 > i0)
                self.samples.append((stem, t0, has_drone))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        stem, t0, label = self.samples[idx]
        events, ts_col, _ = self._cache[stem]

        clip = np.zeros((self.num_steps, 2, self.h, self.w), dtype=np.float32)
        t1 = t0 + self.clip_us
        i0 = int(np.searchsorted(ts_col, t0, side="left"))
        i1 = int(np.searchsorted(ts_col, t1, side="left"))
        sub = events[i0:i1]

        if len(sub) > 0:
            step_idx = np.clip((sub[:, 3] - t0) // self.step_us, 0, self.num_steps - 1)
            pol = np.clip(sub[:, 2], 0, 1)
            gx = np.clip(sub[:, 0] // self.downsample, 0, self.w - 1)
            gy = np.clip(sub[:, 1] // self.downsample, 0, self.h - 1)
            np.add.at(clip, (step_idx, pol, gy, gx), 1.0)
            # Clamp to binary spikes (0 or 1) for clean SNN input
            clip = np.clip(clip, 0.0, 1.0)

        return torch.from_numpy(clip), torch.tensor(label, dtype=torch.long)
