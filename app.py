"""Web app for the Sign Language Recognition project.

    python app.py            ->  open http://127.0.0.1:8000

The browser does webcam capture + MediaPipe hand tracking + feature extraction
(identical to slr/landmarks.py); this server stores recorded samples, trains the
PyTorch model and serves predictions.
"""
import argparse
import re
import subprocess
import sys
import threading

import numpy as np
import torch
from flask import Flask, abort, jsonify, request, send_from_directory

from slr import config
from slr.landmarks import ensure_hand_model
from slr.model import load_checkpoint

app = Flask(__name__, static_folder=None)
WEB_DIR = config.ROOT / "web"
LABEL_RE = re.compile(r"^[A-Za-z0-9_\-]{1,32}$")

_model_lock = threading.Lock()
_model = {"net": None, "labels": [], "seq_len": config.SEQ_LEN, "metrics": {}}
_train = {"running": False, "log": [], "returncode": None}


def reload_model():
    with _model_lock:
        if config.DEFAULT_CHECKPOINT.exists():
            net, labels, seq_len = load_checkpoint(config.DEFAULT_CHECKPOINT)
            ckpt = torch.load(config.DEFAULT_CHECKPOINT, map_location="cpu", weights_only=False)
            _model.update(net=net, labels=labels, seq_len=seq_len, metrics=ckpt.get("metrics", {}))
        else:
            _model.update(net=None, labels=[], seq_len=config.SEQ_LEN, metrics={})


def sample_counts():
    if not config.DATA_DIR.exists():
        return {}
    return {d.name: len(list(d.glob("*.npy")))
            for d in sorted(config.DATA_DIR.iterdir()) if d.is_dir()}


# ---------------------------------------------------------------- static files
@app.get("/")
def index():
    return send_from_directory(WEB_DIR, "index.html")


@app.get("/web/<path:name>")
def web_files(name):
    return send_from_directory(WEB_DIR, name)


@app.get("/assets/hand_landmarker.task")
def hand_model():
    ensure_hand_model()
    return send_from_directory(config.ASSETS_DIR, "hand_landmarker.task")


@app.get("/reports/<name>")
def reports(name):
    if name not in {"training_curves.png", "confusion_matrix.png", "classification_report.txt", "history.json"}:
        abort(404)
    resp = send_from_directory(config.MODELS_DIR, name)
    resp.headers["Cache-Control"] = "no-store"
    return resp


# ------------------------------------------------------------------------ API
@app.get("/api/status")
def status():
    return jsonify(
        model_loaded=_model["net"] is not None,
        labels=_model["labels"],
        metrics=_model["metrics"],
        seq_len=config.SEQ_LEN,
        feature_dim=config.FEATURE_DIM,
        default_labels=config.DEFAULT_LABELS,
        samples=sample_counts(),
        training=_train["running"],
    )


@app.post("/api/predict")
def predict():
    if _model["net"] is None:
        return jsonify(error="No trained model yet - collect data and train first."), 409
    frames = np.asarray(request.get_json(force=True)["frames"], dtype=np.float32)
    if frames.shape != (_model["seq_len"], config.FEATURE_DIM):
        return jsonify(error=f"expected {(_model['seq_len'], config.FEATURE_DIM)}, got {frames.shape}"), 400
    with _model_lock, torch.no_grad():
        probs = torch.softmax(_model["net"](torch.from_numpy(frames)[None]), dim=1)[0]
    return jsonify(labels=_model["labels"], probs=probs.tolist())


@app.post("/api/samples")
def save_sample():
    body = request.get_json(force=True)
    label = str(body.get("label", "")).strip()
    if not LABEL_RE.match(label):
        return jsonify(error="Label must be 1-32 letters, digits, '_' or '-'."), 400
    frames = np.asarray(body["frames"], dtype=np.float32)
    if frames.shape != (config.SEQ_LEN, config.FEATURE_DIM):
        return jsonify(error=f"bad sample shape {frames.shape}"), 400
    out_dir = config.DATA_DIR / label
    out_dir.mkdir(parents=True, exist_ok=True)
    idx = max([int(p.stem) for p in out_dir.glob("*.npy") if p.stem.isdigit()], default=-1) + 1
    np.save(out_dir / f"{idx}.npy", frames)
    return jsonify(saved=f"{label}/{idx}.npy", samples=sample_counts())


@app.delete("/api/samples/<label>/last")
def delete_last_sample(label):
    if not LABEL_RE.match(label):
        abort(400)
    files = [p for p in (config.DATA_DIR / label).glob("*.npy") if p.stem.isdigit()]
    if files:
        max(files, key=lambda p: int(p.stem)).unlink()
    return jsonify(samples=sample_counts())


@app.delete("/api/samples/<label>")
def delete_label(label):
    if not LABEL_RE.match(label):
        abort(400)
    d = config.DATA_DIR / label
    if d.is_dir():
        for f in d.glob("*.npy"):
            f.unlink()
        d.rmdir()
    return jsonify(samples=sample_counts())


def _run_training(cmd):
    proc = subprocess.Popen(cmd, cwd=config.ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, bufsize=1)
    for line in proc.stdout:
        _train["log"].append(line.rstrip())
    _train["returncode"] = proc.wait()
    if _train["returncode"] == 0:
        reload_model()
    _train["running"] = False


@app.post("/api/train")
def start_training():
    if _train["running"]:
        return jsonify(error="Training already running"), 409
    counts = sample_counts()
    if len([c for c in counts.values() if c > 0]) < 2:
        return jsonify(error="Need samples for at least 2 signs."), 400
    epochs = int(request.get_json(force=True).get("epochs", 80))
    cmd = [sys.executable, "-u", "train.py", "--epochs", str(max(1, min(epochs, 500)))]
    _train.update(running=True, log=[f"$ {' '.join(cmd[2:])}"], returncode=None)
    threading.Thread(target=_run_training, args=(cmd,), daemon=True).start()
    return jsonify(started=True)


@app.get("/api/train")
def training_status():
    return jsonify(running=_train["running"], returncode=_train["returncode"], log=_train["log"][-400:])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args()
    ensure_hand_model()
    reload_model()
    print(f"\n  Sign Language Recognition web app:  http://{args.host}:{args.port}\n")
    app.run(host=args.host, port=args.port, threaded=True)
