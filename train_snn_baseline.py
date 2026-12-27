"""First Conv-SNN baseline training experiment using SpikingJelly on EventDroneDataset."""

import argparse
import time
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from spikingjelly.activation_based import neuron, functional, surrogate
from tqdm import tqdm

from drone_snn_dataset import EventDroneDataset


class DroneConvSNN(nn.Module):
    """Lightweight 3-layer Convolutional SNN for binary drone presence detection."""

    def __init__(self, num_classes: int = 2):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(2, 16, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(16),
            neuron.LIFNode(surrogate_function=surrogate.ATan()),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            neuron.LIFNode(surrogate_function=surrogate.ATan()),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            neuron.LIFNode(surrogate_function=surrogate.ATan()),
            nn.AdaptiveMaxPool2d((1, 1)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64, num_classes),
        )

    def forward(self, x_seq: torch.Tensor) -> torch.Tensor:
        """x_seq shape: [T, B, 2, H, W] -> returns mean logits [B, num_classes]."""
        functional.reset_net(self)
        out_sum = 0.0
        T = x_seq.shape[0]
        for t in range(T):
            feat = self.features(x_seq[t])
            out_sum = out_sum + self.classifier(feat)
        return out_sum / T


def evaluate(model: nn.Module, loader: DataLoader, device: torch.device):
    """Compute accuracy, drone recall, and false-positive rate on a split."""
    model.eval()
    correct = total = 0
    tp = fp = tn = fn = 0
    with torch.no_grad():
        for x, y in loader:
            x = x.permute(1, 0, 2, 3, 4).to(device)
            y = y.to(device)
            preds = model(x).argmax(dim=1)
            correct += int((preds == y).sum().item())
            total += len(y)
            tp += int(((preds == 1) & (y == 1)).sum().item())
            fp += int(((preds == 1) & (y == 0)).sum().item())
            tn += int(((preds == 0) & (y == 0)).sum().item())
            fn += int(((preds == 0) & (y == 1)).sum().item())

    acc = correct / max(total, 1)
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-8)
    fpr = fp / max(fp + tn, 1)
    return acc, precision, recall, f1, fpr, (tp, fp, tn, fn)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--max-train", type=int, default=12)
    parser.add_argument("--max-val", type=int, default=6)
    parser.add_argument("--downsample", type=int, default=4)
    parser.add_argument("--save-path", type=str, default="best_snn.pt")
    args = parser.parse_args()

    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    print(f"Using device: {device}", flush=True)

    train_ds = EventDroneDataset("train", max_files=args.max_train, downsample=args.downsample)
    val_ds = EventDroneDataset("val", max_files=args.max_val, downsample=args.downsample)

    train_labels = [lbl for _, _, lbl in train_ds.samples]
    n_pos = sum(train_labels)
    n_neg = len(train_labels) - n_pos
    print(f"Train samples: {len(train_ds)} (drone={n_pos}, non-drone={n_neg})")
    print(f"Val samples:   {len(val_ds)}")

    # Balance class weights so the SNN does not ignore the minority class
    w0 = len(train_labels) / (2.0 * max(n_neg, 1))
    w1 = len(train_labels) / (2.0 * max(n_pos, 1))
    class_weights = torch.tensor([w0, w1], dtype=torch.float32, device=device)

    loader_kwargs = {"num_workers": 2, "pin_memory": True} if device.type == "cuda" else {}
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, **loader_kwargs)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, **loader_kwargs)

    model = DroneConvSNN().to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    best_f1 = -1.0

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        loss_sum = 0.0
        for x, y in tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs}", leave=False):
            x = x.permute(1, 0, 2, 3, 4).to(device)
            y = y.to(device)

            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            loss_sum += float(loss.item()) * len(y)

        avg_loss = loss_sum / max(len(train_ds), 1)
        val_acc, val_prec, val_rec, val_f1, val_fpr, cm = evaluate(model, val_loader, device)
        dt = time.time() - t0
        saved_mark = ""
        if val_f1 >= best_f1:
            best_f1 = val_f1
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "downsample": args.downsample,
                    "val_f1": val_f1,
                    "val_acc": val_acc,
                },
                args.save_path,
            )
            saved_mark = f" [saved -> {args.save_path}]"
        print(
            f"Epoch {epoch}/{args.epochs} ({dt:.1f}s) | "
            f"Loss: {avg_loss:.4f} | Val Acc: {val_acc*100:.1f}% | "
            f"Prec: {val_prec*100:.1f}% | Recall: {val_rec*100:.1f}% | "
            f"F1: {val_f1*100:.1f}% | False Alarm: {val_fpr*100:.1f}% | "
            f"CM={cm}{saved_mark}",
            flush=True,
        )


if __name__ == "__main__":
    main()
