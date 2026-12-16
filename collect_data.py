"""Step 1 - Record sign samples from the webcam.

For each label you perform the sign N times. Each sample is SEQ_LEN frames of
hand-landmark features saved to data/<label>/<n>.npy.

    python collect_data.py                              # default vocabulary, 30 samples each
    python collect_data.py --labels hello thanks -n 40  # custom signs

Keys: q = quit, p = pause/resume.
"""
import argparse
import time

import cv2
import numpy as np

from slr import config
from slr.landmarks import HandTracker, draw_hands, open_camera, put_text


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--labels", nargs="+", default=config.DEFAULT_LABELS)
    ap.add_argument("-n", "--num-samples", type=int, default=30, help="samples to record per label")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--pause", type=float, default=1.5, help="seconds between samples")
    args = ap.parse_args()

    cap = open_camera(args.camera)
    quit_flag = False

    def next_frame(tracker):
        ok, frame = cap.read()
        if not ok:
            raise RuntimeError("Camera read failed")
        frame = cv2.flip(frame, 1)  # mirror view, natural for the signer
        result, feats, found = tracker.process(frame)
        draw_hands(frame, result)
        return frame, feats, found

    with HandTracker() as tracker:
        for label in args.labels:
            out_dir = config.DATA_DIR / label
            out_dir.mkdir(parents=True, exist_ok=True)
            start = len(list(out_dir.glob("*.npy")))
            saved = 0
            while saved < args.num_samples and not quit_flag:
                idx = start + saved
                # --- get-ready phase -------------------------------------------
                t0, paused = time.time(), False
                while True:
                    frame, _, _ = next_frame(tracker)
                    remaining = args.pause - (time.time() - t0)
                    msg = "PAUSED - press p" if paused else f"Get ready... {max(remaining, 0):.1f}s"
                    put_text(frame, f"Sign: '{label}'  sample {saved + 1}/{args.num_samples}", (20, 40))
                    put_text(frame, msg, (20, 80), color=(0, 255, 255))
                    cv2.imshow("Collect data", frame)
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord("q"):
                        quit_flag = True
                        break
                    if key == ord("p"):
                        paused = not paused
                        t0 = time.time()
                    if not paused and remaining <= 0:
                        break
                if quit_flag:
                    break
                # --- recording phase --------------------------------------------
                seq, hand_frames = [], 0
                for i in range(config.SEQ_LEN):
                    frame, feats, found = next_frame(tracker)
                    seq.append(feats)
                    hand_frames += found
                    put_text(frame, f"REC '{label}'  {i + 1}/{config.SEQ_LEN}", (20, 40), color=(0, 0, 255))
                    cv2.imshow("Collect data", frame)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        quit_flag = True
                        break
                if quit_flag:
                    break
                if hand_frames < config.SEQ_LEN // 2:
                    print(f"  [{label}] too few frames with hands ({hand_frames}) - retrying")
                    continue
                np.save(out_dir / f"{idx}.npy", np.stack(seq))
                saved += 1
            print(f"[{label}] saved {saved} samples -> {out_dir}")
            if quit_flag:
                break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
