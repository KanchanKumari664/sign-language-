# Dataset and trained model

The repository includes a ready-to-use American Sign Language (ASL) fingerspelling
dataset and a model trained on it. They cover 24 letters: A–Y without J. The
letters J and Z are left out because they are drawn with movement, which still
photos cannot show.

| Folder | Samples | Signers |
|---|---:|---|
| `data/` (training) | 3,807 | ASL-HG participants P1–P8, plus ASLNow! contributors |
| `data_test/` (held out) | 974 | ASL-HG participants P9 and P10 only |

Each file is `<letter>/<n>.npy` with shape `(30, 130)`: 30 frames of the hand
landmark features described in the README. No photos are stored. Every source is a
single still, so a sample is one hand pose held for 30 frames.

## Results

| Test | Accuracy |
|---|---:|
| Held-out signers P9 and P10 (`data_test/`) | **92.5%** |
| Random 20% validation split of `data/` | 98.0% |
| Separate check: trained on ASL-HG only, tested on ASLNow! | 69.2% |

- Use the held-out figure as the main result. The validation split contains the same
  people as the training data, so it is optimistic.
- The last row used a separate model and shows how much accuracy can fall when people
  and cameras differ from the training data. The included model trains on both sources.
- The weakest letters on held-out signers are R, U, X, G, M and N. R and U are often
  difficult because both hold up two fingers close together.
- MediaPipe found no hand in 226 of the 1,200 held-out photos and 371 of the 2,304
  training photos. Those photos are excluded, so the accuracy covers detected hands only.
- The model has not been measured on live webcam video.

Full per-letter scores are in `models/heldout_report.txt`. To reproduce them:

```bash
python evaluate.py
```

## Sources and licences

- **ASL-HG: American Sign Language Hand Gesture Image Dataset**, by Md. Famidul Islam
  Pranto, Md. Rifatul Islam, Md. Ali Akbor, Nabonita Ghosh, Md. Rahatun Alam, Sudipto
  Chaki and Md Masudul Islam. [Mendeley Data, version 1](https://doi.org/10.17632/j4y5w2c8w9.1),
  accessed through [juanjodurillo/asl-hg](https://huggingface.co/datasets/juanjodurillo/asl-hg).
  Licence: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Changes made: a
  subset of the letter photos was resized, half were mirrored, and all were converted to
  hand landmarks.
- **ASLNow! fingerspelling dataset**,
  [sid220/asl-now-fingerspelling](https://huggingface.co/datasets/sid220/asl-now-fingerspelling),
  published under the MIT License. Changes made: landmarks were normalised, and the
  left/right hand was inferred because the source does not record it.

Keep these credits if you share the dataset.

## Rebuilding

Download the two sources, then run the builder. It will not overwrite existing samples.

```bash
pip install pyarrow
python tools/build_letters_dataset.py --aslhg <folder with train.parquet and test.parquet> --aslnow <cloned repo> --out <new folder>
python train.py --epochs 40 --patience 10
```
