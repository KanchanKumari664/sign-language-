"""Build the ASL letter dataset (A-Y, without the motion letters J and Z).

Sources (see DATASET.md for licences):
  ASL-HG   photos, 10 participants   https://huggingface.co/datasets/juanjodurillo/asl-hg
  ASLNow!  MediaPipe landmarks       https://huggingface.co/datasets/sid220/asl-now-fingerspelling

    pip install pyarrow
    python tools/build_letters_dataset.py --aslhg <dir with train.parquet, test.parquet> --aslnow <repo dir>

Writes data/<letter>/<n>.npy for training and data_test/<letter>/<n>.npy, which
holds only the two participants (P9, P10) that never appear in data/.
Each source is a single still, so a sample is that hand pose held for SEQ_LEN frames.
"""
import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from slr import config
from slr.landmarks import ensure_hand_model, features_from_result, normalize_hand

LETTERS = [c for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ" if c not in "JZ"]
W, H = 1280, 720    # same canvas as the webcam, so features have the same aspect ratio
_detector = None


def init_worker():
    global _detector
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision
    cv2.setNumThreads(1)
    _detector = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(config.HAND_MODEL_PATH)), num_hands=1))


def photo_to_features(job):
    """Paste a hand crop at a random place/size on a webcam-shaped canvas and detect it."""
    import mediapipe as mp
    letter, name, data = job
    rng = random.Random(name)
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if rng.random() < 0.5:                       # cover left- and right-handed signers
        img = cv2.flip(img, 1)
    scale = rng.uniform(220, 420) / max(img.shape[:2])
    img = cv2.resize(img, None, fx=scale, fy=scale)
    h, w = img.shape[:2]
    border = np.concatenate([img[0], img[:, 0], img[:, -1]])
    canvas = np.full((H, W, 3), np.median(border, axis=0), np.uint8)
    x, y = rng.randint(0, W - w), rng.randint(H // 8, H - h)
    canvas[y:y + h, x:x + w] = img
    rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
    feats, found = features_from_result(_detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)))
    return letter, name, feats if found else None


def photo_jobs(parquet, per_person):
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    table = pq.read_table(parquet)
    offset = 10                                  # class ids are 0-9 then A-Z
    ids = [offset + ord(c) - 65 for c in LETTERS]
    import pyarrow as pa
    table = table.filter(pc.is_in(table["label"], pa.array(ids, table["label"].type)))
    groups = defaultdict(list)
    for i, key in enumerate(zip(table["participant_id"].to_pylist(), table["label"].to_pylist())):
        groups[key].append(i)
    rng = random.Random(0)
    for (_, label), rows in sorted(groups.items()):
        for i in rng.sample(rows, min(per_person, len(rows))):
            im = table["image"][i].as_py()
            yield chr(65 + label - offset), im["path"], im["bytes"]


def convert_photos(pool, parquet, per_person):
    out, misses, total = defaultdict(list), Counter(), 0
    for letter, name, feats in pool.imap_unordered(photo_to_features, photo_jobs(parquet, per_person), chunksize=16):
        total += 1
        if feats is None:
            misses[letter] += 1
        else:
            out[letter].append((name, feats))
    print(f"{Path(parquet).name}: {total} photos, no hand found in {sum(misses.values())} {dict(misses)}")
    return {k: [f for _, f in sorted(v, key=lambda t: t[0])] for k, v in out.items()}


def convert_aslnow(root, reference):
    """ASLNow! stores no handedness; take it from the most similar ASL-HG pose of the same letter."""
    D, out = config.PER_HAND_DIM, defaultdict(list)
    for letter in LETTERS:
        ref = np.stack(reference[letter]).reshape(-1, 2, D)
        slots = np.abs(ref).sum(-1).argmax(1)
        poses = ref[np.arange(len(ref)), slots, :D - 2]
        for f in sorted((Path(root) / letter).glob("*.json")):
            pts = np.array([[p["x"], p["y"], p["z"]] for p in json.loads(f.read_text())], np.float32)
            if pts.shape != (21, 3):
                continue
            hand = normalize_hand(pts)
            slot = slots[np.linalg.norm(poses - hand[:D - 2], axis=1).argmin()]
            feats = np.zeros((2, D), np.float32)
            feats[slot] = hand
            out[letter].append(feats.flatten())
    print(f"ASLNow!: {sum(map(len, out.values()))} samples")
    return out


def write(samples, root):
    for letter, items in samples.items():
        d = root / letter
        d.mkdir(parents=True, exist_ok=True)
        if any(d.glob("*.npy")):
            raise SystemExit(f"{d} already has samples; refusing to overwrite them.")
        for i, feats in enumerate(items):
            np.save(d / f"{i}.npy", np.tile(feats, (config.SEQ_LEN, 1)).astype(np.float32))
    print(f"wrote {sum(map(len, samples.values()))} samples to {root}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--aslhg", required=True)
    ap.add_argument("--aslnow", required=True)
    ap.add_argument("--per-person", type=int, default=12, help="training photos per participant and letter")
    ap.add_argument("--per-person-test", type=int, default=25)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out", default=str(config.ROOT))
    args = ap.parse_args()

    ensure_hand_model()
    with Pool(args.workers, init_worker) as pool:
        train = convert_photos(pool, Path(args.aslhg) / "train.parquet", args.per_person)
        test = convert_photos(pool, Path(args.aslhg) / "test.parquet", args.per_person_test)
    now = convert_aslnow(args.aslnow, train)
    write({c: train[c] + now[c] for c in LETTERS}, Path(args.out) / "data")
    write(test, Path(args.out) / "data_test")


if __name__ == "__main__":
    main()
