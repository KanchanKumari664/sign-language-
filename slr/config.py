"""Central configuration for the Sign Language Recognition project."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"            # data/<label>/<n>.npy, each (SEQ_LEN, FEATURE_DIM)
MODELS_DIR = ROOT / "models"        # trained checkpoints + reports
ASSETS_DIR = ROOT / "assets"        # MediaPipe hand landmarker model

# Default vocabulary. Override on the command line: --labels hello thanks ...
DEFAULT_LABELS = ["hello", "thanks", "yes", "no", "please", "iloveyou"]

# Temporal window: number of frames that make up one sign sample (~1 s at 30 FPS).
SEQ_LEN = 30

# Per-frame features: 2 hands x (21 landmarks x 3 coords + 2 wrist position) = 130
NUM_HANDS = 2
NUM_LANDMARKS = 21
PER_HAND_DIM = NUM_LANDMARKS * 3 + 2
FEATURE_DIM = NUM_HANDS * PER_HAND_DIM

# MediaPipe Hand Landmarker (Tasks API) model, downloaded on first use.
HAND_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)
HAND_MODEL_PATH = ASSETS_DIR / "hand_landmarker.task"

DEFAULT_CHECKPOINT = MODELS_DIR / "sign_model.pt"
