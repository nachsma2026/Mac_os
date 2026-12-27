"""Build stratified Train / Val / Test splits at the recording level (no frame leakage)."""

import json
import random
from pathlib import Path
import numpy as np


def build_splits(
    csv_dir: str = "Tagged_data/raw/Metavision_Output",
    npy_dir: str = "Tagged_data/npy_bboxes",
    out_path: str = "splits.json",
    seed: int = 42,
):
    """Pair each CSV with its matching NPY file and split recordings 70/15/15."""
    csv_root = Path(csv_dir)
    npy_root = Path(npy_dir)

    drone_stems = []
    other_stems = []

    for csv_file in sorted(csv_root.glob("*.csv")):
        stem = csv_file.stem
        npy_file = npy_root / f"{stem}.npy"
        if not npy_file.exists():
            continue

        arr = np.load(npy_file)
        has_drone = bool(np.any((arr["class_id"] == 0) | (arr["class_id"] == 1)))
        if has_drone:
            drone_stems.append(stem)
        else:
            other_stems.append(stem)

    rng = random.Random(seed)
    rng.shuffle(drone_stems)
    rng.shuffle(other_stems)

    def split_list(items):
        n = len(items)
        n_train = int(0.70 * n)
        n_val = int(0.15 * n)
        return (
            items[:n_train],
            items[n_train : n_train + n_val],
            items[n_train + n_val :],
        )

    d_tr, d_va, d_te = split_list(drone_stems)
    o_tr, o_va, o_te = split_list(other_stems)

    splits = {
        "train": sorted(d_tr + o_tr),
        "val": sorted(d_va + o_va),
        "test": sorted(d_te + o_te),
        "stats": {
            "total_paired": len(drone_stems) + len(other_stems),
            "drone_recordings": len(drone_stems),
            "non_drone_recordings": len(other_stems),
        },
    }

    Path(out_path).write_text(json.dumps(splits, indent=2), encoding="utf-8")
    print(f"Saved {out_path}:")
    print(f"  Total paired recordings: {splits['stats']['total_paired']}")
    print(f"  Train: {len(splits['train'])} | Val: {len(splits['val'])} | Test: {len(splits['test'])}")
    return splits


if __name__ == "__main__":
    build_splits()
