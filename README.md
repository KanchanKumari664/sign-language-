# Real-Time Sign Language Recognition System

This system recognises hand signs from a webcam as they are made. It uses
**computer vision** (MediaPipe hand tracking and OpenCV) and **deep learning**
(a PyTorch BiLSTM with attention). Recognised signs are joined into a running
sentence on screen.

```
Webcam frame ──► MediaPipe HandLandmarker ──► 2 × 21 3-D landmarks
                  (computer vision)                 │
                                                    ▼
                            normalise (wrist-relative, scale-invariant) + wrist position
                                                    │  130 features / frame
                                                    ▼
                         sliding window of 30 frames (≈1 s)  +  velocity features
                                                    │
                                                    ▼
             BiLSTM (2 layers) ─► temporal attention pooling ─► softmax over signs
                                                    │
                                                    ▼
                    confidence threshold + stability voting ─► sentence on screen
```

## Why landmarks instead of raw pixels?
- **Robust:** background, lighting and skin tone matter much less, because the model only sees hand geometry.
- **Data-efficient:** about 30 recordings per sign are enough. A CNN trained on raw images would need thousands.
- **Fast:** it runs in real time on a laptop CPU (25–30 FPS).
- **Handles both static and dynamic signs:** static signs such as letters and dynamic signs such as "hello" use the same model, because each sample is a sequence of frames.

## Project structure
```
sign-language-recognition/
├── slr/
│   ├── config.py       # labels, sequence length, feature sizes, paths
│   ├── landmarks.py    # MediaPipe hand tracking, feature extraction, drawing
│   ├── model.py        # BiLSTM + attention model, checkpoint save/load
│   └── dataset.py      # dataset loading + augmentation (speed, noise, dropout)
├── collect_data.py     # Step 1: record your own sign dataset from the webcam
├── train.py            # Step 2: train + evaluate (curves, confusion matrix, report)
├── realtime.py         # Step 3: live recognition with sentence building
├── app.py              # web app server (Flask): http://127.0.0.1:8000
├── web/                # browser UI: index.html, style.css, app.js (MediaPipe JS)
├── evaluate.py         # score the model on held-out signers
├── data/, data_test/   # included ASL letter dataset (see DATASET.md)
├── models/             # trained model + reports
├── tools/              # script that built the letter dataset
├── smoke_test.py       # end-to-end test on synthetic data (no webcam needed)
└── requirements.txt
```

## Setup
Python 3.9–3.12 is needed. MediaPipe does not support every new Python release.
```bash
cd sign-language-recognition
python -m venv .venv
.venv\Scripts\activate            # Windows   (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt
python smoke_test.py              # checks the setup without a webcam
```
The first webcam run downloads the MediaPipe hand model (~7 MB) to `assets/`.

## Included dataset and model
The repository comes with a trained model for 24 ASL letters (A–Y without J), so
recognition works without collecting data first. It scores **92.5%** on two signers
who were not in the training data. See [DATASET.md](DATASET.md) for the results,
limits, sources and licences.

To train on your own signs only, move the letter folders out of `data/` first.
Training again replaces `models/sign_model.pt`.

## Web app (browser)
```bash
python app.py                      # then open http://127.0.0.1:8000
```
The page has three tabs: **Recognize**, **Collect data** and **Train**. They do
the same work as the three scripts below, but in your browser.
- Your browser accesses the webcam and runs MediaPipe hand tracking.
- The page extracts the same 130 features per frame as `slr/landmarks.py`.
- The Flask server saves samples to `data/`, runs `train.py`, and gives predictions from the PyTorch model.
- Samples recorded in the browser and with the scripts are interchangeable.
- The browser version can also speak recognised words aloud.

## Usage (desktop scripts)
**1. Record data.** By default you record 30 samples of each of 6 signs. Each
sample is 30 frames, about 1 second.
```bash
python collect_data.py
python collect_data.py --labels hello thanks yes no A B C -n 40
```
Do each sign during the red **REC** phase. Vary your position, distance and
speed between samples, because more variation gives a model that generalises
better. If you run the script again, it adds new samples to the existing ones.

**2. Train.**
```bash
python train.py                    # default: 80 epochs, early stopping
```
Training saves the following to `models/`: `sign_model.pt`, `training_curves.png`,
`confusion_matrix.png` and `classification_report.txt`.

**3. Recognise in real time.**
```bash
python realtime.py
python realtime.py --threshold 0.85 --stable 8   # stricter: fewer false positives
```
Keys: `q` quits, `c` clears the sentence, and `Backspace` deletes the last word.

## How it works (details)
| Stage | Technique |
|---|---|
| Hand detection & tracking | MediaPipe Tasks `HandLandmarker` (VIDEO mode, up to 2 hands) |
| Feature engineering | Wrist-relative coordinates divided by hand size (translation/scale invariant), plus absolute wrist (x, y); fixed left/right hand slots |
| Temporal modelling | Per-frame features + frame-to-frame velocity → Linear+LayerNorm → 2-layer bidirectional LSTM |
| Pooling | Learned attention over the time steps, so the model focuses on the frames that define the sign |
| Training | AdamW, cosine learning-rate schedule, label smoothing, gradient clipping, early stopping, stratified train/validation split |
| Augmentation | Random speed change (0.8–1.2×), time shift, Gaussian jitter, random frame dropout |
| Real-time decoding | 30-frame sliding window; a word is accepted only when it clears the confidence threshold for N frames in a row; the window resets when the hands leave the frame |

## Tips for good accuracy
- Use even lighting, and keep your whole hand inside the frame.
- Record 30–50 samples per sign, preferably from more than one person.
- If two signs are often confused (see the confusion matrix), record more samples of both.
- To recognise "no sign", add an `idle` label and record random hand movements for it.

## Extending
- **Public datasets:** you can train on WLASL, MS-ASL or INCLUDE (Indian Sign Language). Run their videos through `HandTracker` to get landmark sequences, and save them in the same `data/<label>/*.npy` format.
- **Body and face cues:** you can add MediaPipe Pose/Face landmarks to the feature vector and update `FEATURE_DIM`.
- **Text-to-speech:** you can pass each accepted word to `pyttsx3` in `realtime.py`.
- **Deployment:** you can export with `torch.onnx.export` for ONNX Runtime, or use MediaPipe + TF.js in the browser.
