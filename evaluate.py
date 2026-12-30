"""Score a trained model on held-out samples (default: data_test/, signers not used in training).

    python evaluate.py
    python evaluate.py --data data_test --model models/sign_model.pt
"""
import argparse
from pathlib import Path

import torch
from sklearn.metrics import classification_report

from slr import config
from slr.dataset import load_dataset
from slr.model import load_checkpoint


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=str(config.ROOT / "data_test"))
    ap.add_argument("--model", default=str(config.DEFAULT_CHECKPOINT))
    ap.add_argument("--out", help="also save the report to this file")
    args = ap.parse_args()

    model, labels, seq_len = load_checkpoint(args.model)
    X, y, data_labels = load_dataset(args.data, seq_len)
    unknown = set(data_labels) - set(labels)
    if unknown:
        raise SystemExit(f"The model was not trained on: {sorted(unknown)}")
    targets = [data_labels[i] for i in y]
    with torch.no_grad():
        preds = [labels[i] for b in torch.from_numpy(X).split(256) for i in model(b).argmax(1).tolist()]
    acc = sum(p == t for p, t in zip(preds, targets)) / len(targets)
    report = f"Held-out accuracy: {acc:.3f} on {len(targets)} samples\n\n" + \
        classification_report(targets, preds, labels=data_labels, zero_division=0)
    print(report)
    if args.out:
        Path(args.out).write_text(report)


if __name__ == "__main__":
    main()
