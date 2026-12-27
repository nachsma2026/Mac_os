"""Evaluate a saved Conv-SNN checkpoint on the held-out Test (or Val) split."""

import argparse
import time
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from drone_snn_dataset import EventDroneDataset
from train_snn_baseline import DroneConvSNN


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, default="best_snn.pt")
    parser.add_argument("--split", type=str, default="test", choices=["val", "test"])
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-files", type=int, default=0)
    args = parser.parse_args()

    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    ckpt = torch.load(args.checkpoint, map_location=device)
    downsample = int(ckpt.get("downsample", 4))

    ds = EventDroneDataset(args.split, downsample=downsample, max_files=args.max_files)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False)

    model = DroneConvSNN().to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    tp = fp = tn = fn = 0
    total_time = 0.0
    total_clips = 0

    with torch.no_grad():
        for x, y in tqdm(loader, desc=f"Evaluating {args.split}"):
            x = x.permute(1, 0, 2, 3, 4).to(device)
            y = y.to(device)

            t0 = time.time()
            preds = model(x).argmax(dim=1)
            total_time += time.time() - t0
            total_clips += len(y)

            tp += int(((preds == 1) & (y == 1)).sum().item())
            fp += int(((preds == 1) & (y == 0)).sum().item())
            tn += int(((preds == 0) & (y == 0)).sum().item())
            fn += int(((preds == 0) & (y == 1)).sum().item())

    acc = (tp + tn) / max(total_clips, 1)
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-8)
    fpr = fp / max(fp + tn, 1)
    ms_per_clip = (total_time / max(total_clips, 1)) * 1000.0

    print(f"\n=== Evaluation on '{args.split}' ({total_clips} clips, device={device}) ===")
    print(f"Accuracy:          {acc * 100:.2f}%")
    print(f"Precision:         {precision * 100:.2f}%")
    print(f"Drone Recall:      {recall * 100:.2f}%")
    print(f"F1-Score:          {f1 * 100:.2f}%")
    print(f"False Alarm (FPR): {fpr * 100:.2f}%")
    print(f"Confusion Matrix:  TP={tp}, FP={fp}, TN={tn}, FN={fn}")
    print(f"Inference Speed:   {ms_per_clip:.2f} ms / clip")


if __name__ == "__main__":
    main()
