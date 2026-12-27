"""Benchmark Zhang's MG-SNN (indirect motion extractor) on splits.json with PyTorch GPU/CPU."""

import argparse
import time
import numpy as np
import torch
from tqdm import tqdm

from mg_snn_adapter import MGSNNEventDataset


def mgsnn_forward_torch(
    W: torch.Tensor,
    img_lat: torch.Tensor,
    tmax: int = 256,
    base_thr: float = 0.0,
    de_factor: float = 0.5,
) -> torch.Tensor:
    """Vectorized MG-SNN forward pass in PyTorch (runs on CUDA/MPS/CPU)."""
    h, w = img_lat.shape
    device = W.device

    spike_img = torch.zeros((h, w, tmax + 1), dtype=torch.float32, device=device)
    yy = torch.arange(h, device=device)[:, None].expand(h, w)
    xx = torch.arange(w, device=device)[None, :].expand(h, w)
    spike_img[yy, xx, img_lat.long()] = 1.0

    # Voltage[n, t] = cumulative sum of weights for spikes arriving <= t
    voltage = torch.cumsum(torch.tensordot(W, spike_img, dims=([1, 2], [0, 1])), dim=1)

    flat_lat = img_lat.reshape(-1).float()
    dynamic_thr = (base_thr + flat_lat[:, None] * de_factor).expand(-1, tmax + 1).clone()
    voltage[:, tmax] = dynamic_thr[:, 0] + 1.0

    firing_time = torch.argmax((voltage > dynamic_thr).to(torch.int8), dim=1).float() + 1.0
    firing_time = torch.clamp(firing_time, max=float(tmax))
    return firing_time


def evaluate_mgsnn(W: torch.Tensor, ds: MGSNNEventDataset, max_samples: int, device: torch.device, tmax: int = 256):
    """Evaluate MG-SNN mask MAE, drone-region hit rate, false alarms, and ms/frame."""
    n = min(len(ds), max_samples) if max_samples > 0 else len(ds)
    mae_sum = 0.0
    tp = fp = tn = fn = 0
    total_time = 0.0

    for idx in tqdm(range(n), desc="Evaluating MG-SNN", leave=False):
        frames, label = ds[idx]
        mid_img = torch.from_numpy(frames[1]).to(device)
        target_mask = (label < tmax)  # True where drone exists in Ground Truth

        t0 = time.time()
        pred_ft = mgsnn_forward_torch(W, mid_img, tmax=tmax).cpu().numpy().reshape(ds.out_h, ds.out_w)
        total_time += time.time() - t0

        mae_sum += float(np.mean(np.abs(pred_ft - label)))

        # Active pixels in MG-SNN output (fired noticeably before tmax)
        pred_active = pred_ft < (tmax * 0.7)
        gt_has_drone = bool(np.any(target_mask))
        pred_has_drone = bool(np.sum(pred_active) >= 2)

        if gt_has_drone and pred_has_drone:
            tp += 1
        elif not gt_has_drone and pred_has_drone:
            fp += 1
        elif not gt_has_drone and not pred_has_drone:
            tn += 1
        else:
            fn += 1

    acc = (tp + tn) / max(n, 1)
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-8)
    fpr = fp / max(fp + tn, 1)
    ms_per_frame = (total_time / max(n, 1)) * 1000.0
    return {
        "samples": n,
        "mae": mae_sum / max(n, 1),
        "acc": acc,
        "prec": prec,
        "rec": rec,
        "f1": f1,
        "fpr": fpr,
        "cm": (tp, fp, tn, fn),
        "ms_per_frame": ms_per_frame,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--max-train-files", type=int, default=10)
    parser.add_argument("--max-test-files", type=int, default=5)
    parser.add_argument("--max-train-samples", type=int, default=200)
    parser.add_argument("--max-test-samples", type=int, default=100)
    parser.add_argument("--lr", type=float, default=0.05)
    args = parser.parse_args()

    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    print(f"MG-SNN Benchmark | Device: {device}", flush=True)

    train_ds = MGSNNEventDataset("train", max_files=args.max_train_files)
    test_ds = MGSNNEventDataset("test", max_files=args.max_test_files)

    H, W_dim, tmax = train_ds.out_h, train_ds.out_w, train_ds.tmax
    num_classes = H * W_dim
    lamda = 1e-6

    torch.manual_seed(0)
    W = (torch.rand((num_classes, H, W_dim), dtype=torch.float32, device=device) * 2.0) - 1.0

    n_train = min(len(train_ds), args.max_train_samples) if args.max_train_samples > 0 else len(train_ds)
    print(f"Train samples used: {n_train}/{len(train_ds)} | Test pool: {len(test_ds)}", flush=True)

    for ep in range(1, args.epochs + 1):
        t0 = time.time()
        mae_sum = 0.0
        for idx in tqdm(range(n_train), desc=f"MG-SNN Epoch {ep}/{args.epochs}", leave=False):
            frames, label = train_ds[idx]
            target = torch.from_numpy(label.reshape(-1)).float().to(device)
            for k in range(3):
                img = torch.from_numpy(frames[k]).to(device)
                ft = mgsnn_forward_torch(W, img, tmax=tmax)
                diff = target - ft
                delta_o = torch.where(diff > 0, (diff ** 2) / (tmax ** 2), -(diff ** 2) / (tmax ** 2))
                norm = torch.linalg.norm(delta_o)
                if norm > 0:
                    delta_o = delta_o / norm
                has_fired = (img[None, :, :] < ft[:, None, None]).float()
                W -= args.lr * delta_o[:, None, None] * has_fired
                W -= args.lr * lamda * W
                mae_sum += float(torch.mean(torch.abs(diff)).item())
        print(f"Epoch {ep}/{args.epochs} ({time.time()-t0:.1f}s) | Train MAE: {mae_sum/(n_train*3):.2f}", flush=True)

    res = evaluate_mgsnn(W, test_ds, args.max_test_samples, device, tmax=tmax)
    print(f"\n=== MG-SNN Evaluation on 'test' ({res['samples']} frames, device={device}) ===")
    print(f"Mask MAE:          {res['mae']:.2f}")
    print(f"Accuracy:          {res['acc']*100:.2f}%")
    print(f"Precision:         {res['prec']*100:.2f}%")
    print(f"Drone Recall:      {res['rec']*100:.2f}%")
    print(f"F1-Score:          {res['f1']*100:.2f}%")
    print(f"False Alarm (FPR): {res['fpr']*100:.2f}%")
    print(f"Confusion Matrix:  TP={res['cm'][0]}, FP={res['cm'][1]}, TN={res['cm'][2]}, FN={res['cm'][3]}")
    print(f"Inference Speed:   {res['ms_per_frame']:.2f} ms / frame")


if __name__ == "__main__":
    main()
