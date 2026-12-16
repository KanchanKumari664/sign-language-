"""Step 3 - Real-time sign language recognition from the webcam.

    python realtime.py
    python realtime.py --threshold 0.85 --stable 8

Keys: q = quit, c = clear sentence, backspace = delete last word.
"""
import argparse
import time
from collections import Counter, deque

import cv2
import numpy as np
import torch

from slr import config
from slr.landmarks import HandTracker, draw_hands, open_camera, put_text
from slr.model import load_checkpoint


def draw_probabilities(frame, probs, labels, top_k=5):
    order = np.argsort(probs)[::-1][:top_k]
    x0, y0, bar_w = frame.shape[1] - 290, 30, 180
    for row, i in enumerate(order):
        y = y0 + row * 32
        cv2.rectangle(frame, (x0 + 100, y - 16), (x0 + 100 + bar_w, y + 4), (60, 60, 60), -1)
        cv2.rectangle(frame, (x0 + 100, y - 16), (x0 + 100 + int(bar_w * probs[i]), y + 4),
                      (0, 200, 0) if row == 0 else (0, 140, 255), -1)
        put_text(frame, f"{labels[i][:9]}", (x0, y), scale=0.55, thickness=1)
        cv2.putText(frame, f"{probs[i]:.2f}", (x0 + 105, y), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, (255, 255, 255), 1, cv2.LINE_AA)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(config.DEFAULT_CHECKPOINT))
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--threshold", type=float, default=0.8, help="min confidence to accept a sign")
    ap.add_argument("--stable", type=int, default=6, help="consecutive agreeing predictions required")
    ap.add_argument("--max-words", type=int, default=8)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, labels, seq_len = load_checkpoint(args.model, device)
    print(f"Loaded model with {len(labels)} signs: {labels}")

    window = deque(maxlen=seq_len)       # sliding window of per-frame features
    recent = deque(maxlen=args.stable)   # recent top-1 predictions for smoothing
    sentence: list[str] = []
    no_hand_frames = 0
    probs = np.zeros(len(labels))
    fps, t_prev = 0.0, time.time()

    cap = open_camera(args.camera)
    with HandTracker() as tracker:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.flip(frame, 1)
            result, feats, found = tracker.process(frame)
            draw_hands(frame, result)

            no_hand_frames = 0 if found else no_hand_frames + 1
            if no_hand_frames > seq_len // 2:
                # Hands left the frame: reset so stale motion doesn't trigger a sign.
                window.clear()
                recent.clear()
                probs[:] = 0
            else:
                window.append(feats)

            if len(window) == seq_len:
                x = torch.from_numpy(np.stack(window)).unsqueeze(0).to(device)
                with torch.no_grad():
                    probs = torch.softmax(model(x), dim=1)[0].cpu().numpy()
                top = int(probs.argmax())
                recent.append(top if probs[top] >= args.threshold else -1)
                if len(recent) == args.stable:
                    label_id, votes = Counter(recent).most_common(1)[0]
                    if label_id >= 0 and votes == args.stable:
                        word = labels[label_id]
                        if not sentence or sentence[-1] != word:
                            sentence.append(word)
                            sentence = sentence[-args.max_words:]
                        recent.clear()

            # ---- HUD ----------------------------------------------------------
            now = time.time()
            fps = 0.9 * fps + 0.1 / max(now - t_prev, 1e-6)
            t_prev = now
            if probs.any():
                draw_probabilities(frame, probs, labels)
                top = int(probs.argmax())
                put_text(frame, f"{labels[top]} ({probs[top]:.0%})", (20, 40), scale=1.0,
                         color=(0, 255, 0) if probs[top] >= args.threshold else (0, 200, 255))
            else:
                put_text(frame, "Show your hands" if not found else "Buffering...", (20, 40))
            put_text(frame, f"FPS {fps:.0f}", (20, 80), scale=0.6, thickness=1)
            h = frame.shape[0]
            cv2.rectangle(frame, (0, h - 60), (frame.shape[1], h), (30, 30, 30), -1)
            cv2.putText(frame, " ".join(sentence) or "...", (20, h - 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.imshow("Sign Language Recognition", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("c"):
                sentence.clear()
            if key == 8 and sentence:  # backspace
                sentence.pop()

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
