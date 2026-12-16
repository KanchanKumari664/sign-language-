"""Step 2 - Train the BiLSTM sign classifier on the recorded landmark sequences.

    python train.py
    python train.py --epochs 120 --hidden 192

Outputs (in models/): sign_model.pt, training_curves.png, confusion_matrix.png,
classification_report.txt
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader

from slr import config
from slr.dataset import SignDataset, load_dataset
from slr.model import SignLSTM, save_checkpoint


def run_epoch(model, loader, criterion, device, optimizer=None):
    train = optimizer is not None
    model.train(train)
    total_loss, correct, n = 0.0, 0, 0
    preds, targets = [], []
    with torch.set_grad_enabled(train):
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            logits = model(xb)
            loss = criterion(logits, yb)
            if train:
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            total_loss += loss.item() * len(yb)
            p = logits.argmax(1)
            correct += (p == yb).sum().item()
            n += len(yb)
            preds.append(p.cpu())
            targets.append(yb.cpu())
    return total_loss / n, correct / n, torch.cat(preds).numpy(), torch.cat(targets).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(config.DATA_DIR))
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--val-split", type=float, default=0.2)
    ap.add_argument("--patience", type=int, default=20, help="early-stopping patience (epochs)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=str(config.DEFAULT_CHECKPOINT))
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    X, y, labels = load_dataset(args.data)
    print(f"Loaded {len(X)} samples, {len(labels)} classes: {labels}  (device: {device})")
    counts = np.bincount(y, minlength=len(labels))
    stratify = y if counts.min() >= 2 else None
    X_tr, X_val, y_tr, y_val = train_test_split(X, y, test_size=args.val_split,
                                                random_state=args.seed, stratify=stratify)

    train_dl = DataLoader(SignDataset(X_tr, y_tr, train=True, seed=args.seed),
                          batch_size=args.batch_size, shuffle=True)
    val_dl = DataLoader(SignDataset(X_val, y_val), batch_size=args.batch_size)

    model = SignLSTM(config.FEATURE_DIM, len(labels), args.hidden, args.layers, args.dropout).to(device)
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    best_acc, best_loss, stale = -1.0, float("inf"), 0

    for epoch in range(1, args.epochs + 1):
        tr_loss, tr_acc, _, _ = run_epoch(model, train_dl, criterion, device, optimizer)
        va_loss, va_acc, _, _ = run_epoch(model, val_dl, criterion, device)
        scheduler.step()
        for k, v in zip(history, (tr_loss, va_loss, tr_acc, va_acc)):
            history[k].append(v)
        improved = va_acc > best_acc or (va_acc == best_acc and va_loss < best_loss)
        if improved:
            best_acc, best_loss, stale = va_acc, va_loss, 0
            save_checkpoint(out_path, model, labels, config.SEQ_LEN,
                            {"val_acc": va_acc, "val_loss": va_loss, "epoch": epoch})
        else:
            stale += 1
        print(f"epoch {epoch:3d} | train loss {tr_loss:.3f} acc {tr_acc:.3f} | "
              f"val loss {va_loss:.3f} acc {va_acc:.3f}{'  *' if improved else ''}")
        if stale >= args.patience:
            print(f"Early stopping (no improvement for {args.patience} epochs).")
            break

    # ---- Evaluate best checkpoint -------------------------------------------
    model.load_state_dict(torch.load(out_path, map_location=device, weights_only=False)["state_dict"])
    _, acc, preds, targets = run_epoch(model, val_dl, criterion, device)
    report = classification_report(targets, preds, labels=range(len(labels)),
                                   target_names=labels, zero_division=0)
    print(f"\nBest validation accuracy: {acc:.3f}\n{report}")
    out_dir = out_path.parent
    (out_dir / "classification_report.txt").write_text(report)
    (out_dir / "history.json").write_text(json.dumps(history))

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, key in zip(axes, ("loss", "acc")):
        ax.plot(history[f"train_{key}"], label="train")
        ax.plot(history[f"val_{key}"], label="validation")
        ax.set_title(key)
        ax.set_xlabel("epoch")
        ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "training_curves.png", dpi=120)

    cm = confusion_matrix(targets, preds, labels=range(len(labels)))
    fig, ax = plt.subplots(figsize=(1 + 0.7 * len(labels), 1 + 0.6 * len(labels)))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(labels)), labels, rotation=45, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.tight_layout()
    fig.savefig(out_dir / "confusion_matrix.png", dpi=120)
    print(f"Saved model + reports to {out_dir}")


if __name__ == "__main__":
    main()
