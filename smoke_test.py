"""Quick end-to-end check without a webcam.

Generates a synthetic dataset, trains for a few epochs, reloads the checkpoint
and runs inference.  Run:  python smoke_test.py
"""
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from slr import config
from slr.landmarks import features_from_result, normalize_hand
from slr.model import load_checkpoint


def fake_landmarks(rng, offset):
    return [SimpleNamespace(x=offset + rng.random() * 0.1, y=0.5 + rng.random() * 0.1,
                            z=rng.random() * 0.01) for _ in range(21)]


def main():
    rng = np.random.default_rng(0)

    # 1. Feature extraction on a fake MediaPipe result.
    result = SimpleNamespace(
        hand_landmarks=[fake_landmarks(rng, 0.2)],
        handedness=[[SimpleNamespace(category_name="Right")]],
    )
    feats, found = features_from_result(result)
    assert found and feats.shape == (config.FEATURE_DIM,)
    assert np.all(feats[: config.PER_HAND_DIM] == 0), "left-hand slot should be empty"
    assert normalize_hand(np.zeros((21, 3), np.float32)).shape == (config.PER_HAND_DIM,)
    print("feature extraction OK")

    # 2. Synthetic dataset: each class is a distinct motion pattern + noise.
    tmp = Path(tempfile.mkdtemp())
    data, ckpt = tmp / "data", tmp / "model.pt"
    t = np.linspace(0, 2 * np.pi, config.SEQ_LEN)[:, None]
    for c, label in enumerate(["alpha", "beta", "gamma"]):
        (data / label).mkdir(parents=True)
        base = np.sin(t * (c + 1) + np.arange(config.FEATURE_DIM) * 0.1) * 0.5
        for i in range(20):
            sample = base + rng.normal(0, 0.05, base.shape)
            np.save(data / label / f"{i}.npy", sample.astype(np.float32))

    # 3. Train via the real CLI.
    subprocess.run([sys.executable, "train.py", "--data", str(data), "--out", str(ckpt),
                    "--epochs", "15", "--hidden", "32", "--layers", "1"], check=True)

    # 4. Reload and predict.
    model, labels, seq_len = load_checkpoint(ckpt)
    x = torch.from_numpy(np.stack([np.load(data / "beta" / "0.npy")]))
    pred = labels[model(x).argmax(1).item()]
    print(f"prediction for a 'beta' sample: {pred}")
    assert pred == "beta"
    shutil.rmtree(tmp, ignore_errors=True)
    print("\nSMOKE TEST PASSED")


if __name__ == "__main__":
    main()
