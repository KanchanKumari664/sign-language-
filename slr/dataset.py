"""Dataset loading and data augmentation."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from . import config


def load_dataset(data_dir: Path = config.DATA_DIR, seq_len: int = config.SEQ_LEN):
    """Load data/<label>/*.npy -> X (N, T, F), y (N,), labels (sorted)."""
    data_dir = Path(data_dir)
    labels = sorted(d.name for d in data_dir.iterdir() if d.is_dir() and any(d.glob("*.npy")))
    X, y = [], []
    for idx, label in enumerate(labels):
        for f in sorted((data_dir / label).glob("*.npy")):
            arr = np.load(f)
            if arr.shape != (seq_len, config.FEATURE_DIM):
                print(f"  skipping {f} (shape {arr.shape})")
                continue
            X.append(arr)
            y.append(idx)
    if not X:
        raise RuntimeError(f"No samples found in {data_dir}. Run collect_data.py first.")
    return np.stack(X).astype(np.float32), np.array(y, dtype=np.int64), labels


def augment(seq: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Random temporal + spatial jitter so the model generalises across signers."""
    T, F = seq.shape
    # 1. Speed change: resample the sequence at 0.8x-1.2x speed.
    speed = rng.uniform(0.8, 1.2)
    src = np.clip(np.linspace(0, (T - 1) * speed, T) + rng.uniform(-2, 2), 0, T - 1)
    seq = seq[np.round(src).astype(int)]
    # 2. Small Gaussian noise only where a hand is present (keep zero padding zero).
    mask = (seq != 0).astype(np.float32)
    seq = seq + rng.normal(0, 0.01, seq.shape).astype(np.float32) * mask
    # 3. Random frame dropout (simulates tracking misses).
    if rng.random() < 0.3:
        drop = rng.random(T) < 0.1
        seq[drop] = 0
    return seq.astype(np.float32)


class SignDataset(Dataset):
    def __init__(self, X: np.ndarray, y: np.ndarray, train: bool = False, seed: int = 0):
        self.X, self.y, self.train = X, y, train
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, i):
        seq = self.X[i].copy()
        if self.train:
            seq = augment(seq, self.rng)
        return torch.from_numpy(seq), torch.tensor(self.y[i])
