# DARPA Eye-State Classifier

A camera/video pipeline that decides whether a casualty's eyes are **OPEN**, **CLOSED**, or **NON-TESTABLE**, intended for automated triage assessment.

Developed as part of UAS-DTU's DARPA Triage Challenge work.

The system detects a face in every frame, extracts a tight eye strip, classifies it with a two-model ensemble (ResNet-18 + DeiT-Tiny), and aggregates the per-frame predictions over a fixed window of frames into a single, stable decision.

---

## Table of Contents

- [How It Works](#how-it-works)
  - [How NON-TESTABLE Is Decided](#how-non-testable-is-decided)
- [Repository Layout](#repository-layout)
- [Installation](#installation)
- [Dependencies](#dependencies)
- [Usage](#usage)
- [Training & Calibration](#training--calibration)
- [Tests & Results](#tests--results)
- [Known Limitations](#known-limitations)

---

## How It Works

The pipeline (`pipeline.py`) runs five stages per frame.

### 1. Face detection (two-tier)

| Tier | Detector | Role |
|---|---|---|
| Primary | **InsightFace** (`FaceAnalysis`, `det_size=640x640`) | Gives a bounding box **and** 5 facial keypoints (`kps`), including left/right eye centres. |
| Fallback | **YOLOv8n** (`yolov8n.pt`) | Used only when InsightFace returns no face. Gives a bounding box, no keypoints. |

### 2. Area gate

The face bounding-box area must fall inside `[--min-area, --max-area]` (default **4 000 – 30 000 px²**). Anything outside that range means the subject is too far away or too close for a reliable read, and the frame is scored **non-testable** without ever reaching the classifier.

### 3. Eye cropping (auto-routed)

The classifier was trained on **tight eye strips** (~2:1 aspect, eyebrow to under-eye, ~76×38 px). Feeding it anything wider is out-of-distribution and made closed eyes read as "open". Two crop strategies are therefore selected automatically:

- **Rotation-aligned eye strip (preferred, upright subjects).** Using the two InsightFace eye keypoints, the frame is rotated so the eye line is horizontal, then a strip of `2.2 × d` wide by `1.1 × d` high is cut, where `d` is the inter-ocular distance. This matches the training distribution exactly.
- **Legacy top-60 % of the face box (fallback).** Used when the eye keypoints cannot be trusted.

The strip is used only if `eye_crop_is_reliable()` passes both checks:

| Check | Threshold | Reason for rejection |
|---|---|---|
| Head roll | `> 30°` → reject | A **lying casualty** has a heavily rolled head; InsightFace's eye keypoints drift and the strip lands on skin/hair. |
| Inter-ocular / face width | `< 0.22` → reject | Profile view or bad keypoints — eyes appear too close together. |

The fallback is also used for every YOLO-detected face (no keypoints available).

### 4. Classification (calibrated ensemble)

The crop is resized to 224×224, ImageNet-normalised, and pushed through both models. Logits are averaged and divided by the temperature learned in `calibration.pth`:

```
logits = (resnet18(x) + deit_tiny(x)) / 2
probs  = softmax(logits / T)
```

Two post-processing rules are then applied:

1. **Non-testable down-weighting** — `p(non-testable)` is multiplied by `0.5` and the distribution renormalised. The class is over-predicted at inference time relative to its training frequency, so it is deliberately damped.
2. **Low-confidence abstention** — if `max(p_open, p_closed) < 0.3`, the frame is returned as non-testable rather than forced into a guess.

Otherwise the frame is `open` or `closed`, whichever probability is higher.

Class map: `0 = closed`, `1 = open`, `2 = non-testable`.

### 5. Temporal aggregation

The pipeline collects `--frames` valid frames (default **100**) and then applies a threshold vote (default `--threshold 0.4`):

| Condition (evaluated in order) | Decision |
|---|---|
| `non-testable ≥ 40 %` and `open > closed` | `OPEN` |
| `non-testable ≥ 40 %` and `closed > open` | `CLOSED` |
| `non-testable ≥ 40 %` and tie | `NON-TESTABLE` |
| `closed ≥ 40 %` | `CLOSED` |
| `open ≥ 40 %` | `OPEN` |
| `open > 15 %` **and** `closed > 15 %` | `OPEN (BLINKING)` |
| none of the above | `UNCERTAIN` |

Note that a high non-testable rate does **not** by itself force a NON-TESTABLE verdict — if the readable frames lean clearly one way, that lean wins. `OPEN (BLINKING)` exists because a blinking subject is a live, responsive subject, and mixed open/closed evidence should not be read as "eyes closed".

### How NON-TESTABLE Is Decided

`non-testable` is not a class the network usually chooses on its own — it is mostly an **abstention**, reached by four separate routes at two different levels.

**Per-frame (a frame is scored non-testable if):**

| # | Route | Where | Trigger |
|---|---|---|---|
| 1 | **Area gate** | before the classifier | Face bbox area outside `[--min-area, --max-area]` (4 000–30 000 px²). Subject too far or too close. The crop is never made and the model never runs. |
| 2 | **Low-confidence abstention** | inside `predict()` | After temperature scaling, damping and renormalisation, `max(p_open, p_closed) < 0.3`. Neither eye state is supported strongly enough to commit. |

Route 2 is the only way the classifier itself yields non-testable: `predict()` returns `1` or `0` by comparing `p_open` against `p_closed`, so **`argmax = non-testable` never directly produces the label**. A high `p(non-testable)` acts only indirectly — it drains probability mass from open and closed, pushing both under the `0.3` floor. And because `p(non-testable)` is first multiplied by `0.5` and renormalised, that drain is deliberately weakened: the class must be very strongly predicted to force an abstention.

**Not the same as "no face":** if no detector finds a face in a frame, that frame produces *no prediction at all*. It is not counted as non-testable — it is not counted at all, and the capture loop simply keeps reading until `--frames` valid frames accumulate. Only frames with a detected face ever enter the vote.

**At the run level, the final verdict is NON-TESTABLE in exactly two cases:**

| # | Route | Condition |
|---|---|---|
| 3 | **No valid frames** | The run ended with zero predictions — no face was ever detected. Written as `NON-TESTABLE (no valid frames)`. |
| 4 | **Non-testable majority with a dead tie** | `non-testable ≥ --threshold` (40 %) **and** `open == closed` among the rest. If either side leads even by one frame, that side wins instead. |

Route 4 is why video 3 below returned `CLOSED` rather than `NON-TESTABLE` despite a 65.6 % non-testable rate: it entered the `≥ 40 %` branch, but closed led open 17 to 4, so closed won. (Video 4, at 23.3 %, never reached that branch at all — it fell straight through to the plain `closed ≥ 40 %` rule.) The design intent is that abstention should never outvote real evidence — a scan that is mostly unreadable but consistently closed on the frames it *can* read is a closed-eye result, not a failed test.

**Telling the two per-frame routes apart in saved output:** an area-gate rejection (route 1) has no crop, so the run folder stores the **full annotated frame** under that filename; an abstention (route 2) stores the actual **224×224 crop**. File size separates them cleanly (hundreds of KB vs. ~15 KB).

Every run writes to `captured_frames/<YYYYMMDD_HHMMSS>/`:
- the **actual crop the model saw**, one JPEG per face per frame, named `NNNN_<label>.jpg` so labels can be spot-checked by eye;
- annotated full frames (`frame_NNNN.jpg`) with bounding boxes, labels and box area;
- `decision.txt` with the source, the final decision, the raw counts and the percentage split.

---

## Repository Layout

```
eye_classifier/
├── pipeline.py            # Inference pipeline (camera / video / single frame)
├── train.py               # Trains the ResNet-18 + DeiT-Tiny ensemble
├── calibrate.py           # Fits the temperature scaling parameter
└── visualize_crop.py      # Debug tool: draws landmarks and candidate eye crops
```

> **Not included in this repository:** the training images, `labels.csv`, the trained weights (`best_resnet.pth`, `best_deit.pth`, `calibration.pth`) and the test-run outputs (`captured_frames/`). `pipeline.py` and `calibrate.py` need weights, so train on your own labelled eye crops first: put the images in `images/` and a `labels.csv` with `filename,label` columns next to `train.py`, then run `train.py` followed by `calibrate.py`. `yolov8n.pt` is downloaded automatically by `ultralytics` on first use.

---

## Installation

```bash
git clone https://github.com/rohan-2608/eye_classifier-public.git
cd eye_classifier-public

python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

pip install --upgrade pip
pip install -r requirements.txt
```

On the first run InsightFace downloads its `buffalo_l` detection/recognition pack (~300 MB) into `~/.insightface/models/`, so the first launch needs an internet connection and takes a minute longer.

For CUDA acceleration, install the matching PyTorch build first (see [pytorch.org](https://pytorch.org/get-started/locally/)) and swap `onnxruntime` for `onnxruntime-gpu`. The pipeline auto-detects CUDA and falls back to CPU, where it runs fine at reduced frame rate.

### `requirements.txt`

```
torch>=2.0
torchvision>=0.15
timm>=0.9
opencv-python>=4.8
numpy>=1.24
pandas>=2.0
Pillow>=10.0
insightface>=0.7.3
onnxruntime>=1.16
ultralytics>=8.0
```

---

## Dependencies

| Package | Used for |
|---|---|
| `torch`, `torchvision` | ResNet-18 backbone, tensor ops, training loop |
| `timm` | `deit_tiny_patch16_224` backbone |
| `insightface` + `onnxruntime` | Primary face detector and 5-point / 106-point landmarks |
| `ultralytics` | YOLOv8n fallback detector |
| `opencv-python` | Video/camera I/O, rotation-aligned cropping, annotation, display |
| `numpy` | Geometry for roll angle and inter-ocular distance |
| `pandas` | Reading `labels.csv` in `train.py` / `calibrate.py` |
| `Pillow` | Image loading in the training dataset |

Python **3.9+** (developed on 3.13).

---

## Usage

**Live camera:**
```bash
python pipeline.py --camera 0
```

**IP / phone camera:**
```bash
python pipeline.py --camera http://192.168.1.42:8080/video
```

**Video file (headless batch run):**
```bash
python pipeline.py --video 1.mp4 --frames 60 --headless
```

**Single image:**
```bash
python pipeline.py --frame frame1.jpg
```

**Inspect what the crop logic is actually selecting:**
```bash
python visualize_crop.py captured_frames/20260617_102827
# writes annotated frames + per-eye crops to crop_debug/
```

### Command-line arguments

| Flag | Default | Description |
|---|---|---|
| `--camera` | `0` | Camera index, or an HTTP/RTSP stream URL. |
| `--video` | – | Path to a video file. Overrides `--camera`. |
| `--frame` | – | Path to a single image. Runs once and exits. Overrides both of the above. |
| `--frames` | `100` | Number of valid frames to collect before deciding. |
| `--threshold` | `0.4` | Fraction of frames a class needs to win the vote. |
| `--min-area` | `4000` | Minimum face bbox area in px²; below this → non-testable. |
| `--max-area` | `30000` | Maximum face bbox area in px²; above this → non-testable. |
| `--headless` | off | Skip `cv2.imshow`; required for batch runs and servers with no display. |

Press **ESC** during a live run to abort early; the decision is still computed from whatever frames were collected.

---

## Training & Calibration

### Training (`train.py`)

- **Dataset:** 12 960 labelled eye crops in `labels.csv`, split 85 / 15 train / validation.
  | Label | Class | Count |
  |---|---|---|
  | 0 | closed | 5 285 |
  | 1 | open | 5 888 |
  | 2 | non-testable | 1 787 |
- **Augmentation (train split only):** horizontal flip (p = 0.5), random rotation ±10° (important for lying/tilted faces), colour jitter (brightness 0.2, contrast 0.2, saturation 0.1). The validation split gets resize + normalise only.
- **Ensemble:** logits from ImageNet-pretrained ResNet-18 and DeiT-Tiny are averaged and trained jointly against a single cross-entropy loss.
- **Class weights:** `[1.2, 1.4, 1.0]` for closed / open / non-testable.
- **Schedule:** two phases. Phase 1 — DeiT frozen except its head, Adam at `lr=1e-4`, up to 30 epochs with `ReduceLROnPlateau` (patience 3, factor 0.3) and early stopping (patience 5) on validation loss; the best-validation-loss checkpoints are saved as `best_resnet.pth` / `best_deit.pth`. Phase 2 — DeiT fully unfrozen, Adam at `lr=1e-5` for 5 more epochs, saved as `final_resnet.pth` / `final_deit.pth`.

```bash
python train.py      # expects labels.csv and images/ in the working directory
```

> The inference pipeline deliberately loads the **`best_*`** (early-stopped) checkpoints, not the `final_*` fine-tuned ones.

### Calibration (`calibrate.py`)

Raw ensemble logits were over-confident, which made the frame vote brittle. `calibrate.py` fits a single temperature `T` on a 20 % held-out sample (`random_state=42`) by minimising NLL with LBFGS (50 iterations), and saves it to `calibration.pth`. `pipeline.py` loads it at startup and prints the value.

```bash
python calibrate.py
```

---

## Tests & Results

### End-to-end video test — 4 videos, 60 frames each

Full-pipeline run on 2026-06-17 across four test videos, using the rotation-aligned eye strip with the legacy top-60 % fallback. The raw run outputs are not included in this repository.

| Run folder | Video | Decision | Open | Closed | Non-testable | Total frames |
|---|---|---|---:|---:|---:|---:|
| `20260617_102827` | `1.mp4` | **CLOSED** | 2 (3.3 %) | 58 (96.7 %) | 0 (0.0 %) | 60 |
| `20260617_103006` | `2.mp4` | **OPEN** | 38 (63.3 %) | 21 (35.0 %) | 1 (1.7 %) | 60 |
| `20260617_103149` | `3.mp4` | **CLOSED** | 4 (6.6 %) | 17 (27.9 %) | 40 (65.6 %) | 61 |
| `20260617_103211` | `4.mp4` | **CLOSED** | 0 (0.0 %) | 46 (76.7 %) | 14 (23.3 %) | 60 |

**Decision-level result: 4 / 4 videos classified correctly.**

### What the runs show

- **Video 1 — clean closed-eye case.** 96.7 % of frames agreed and zero frames were rejected. This is the behaviour the tight eye strip was introduced to produce: before the landmark-aligned crop, wide face-box crops on closed eyes leaked heavily into the "open" class.
- **Video 2 — open with blinks.** 63.3 % open against 35.0 % closed. The closed frames are genuine blinks, not errors. It clears the 40 % open threshold and returns `OPEN` outright; had it landed lower it would still have been caught by the `OPEN (BLINKING)` rule (both classes above 15 %).
- **Video 3 — the hard case.** 65.6 % of frames were non-testable. Splitting those 40 frames by route (see [How NON-TESTABLE Is Decided](#how-non-testable-is-decided)): **24 were area-gate rejections** — the face bbox fell outside 4 000–30 000 px², so the classifier never ran — and **16 were low-confidence abstentions**. Among the *readable* frames the split was 17 closed to 4 open, so the non-testable branch correctly returned `CLOSED` rather than throwing the read away. This video is the strongest argument for the aggregation rules: two thirds of the frames were unusable, but the remaining 21 still gave a consistent answer.
- **Video 4 — closed, partly out of range.** 23.3 % non-testable (5 area-gate rejections, 9 abstentions), 0 open, 76.7 % closed. Unambiguous.

### Per-frame verification

Because every saved crop carries its predicted label in its filename (`0001_closed.jpg`), the four run folders double as a hand-checkable audit set — 244 classified crops in total. Reviewing them is how the "eye in the corner of the box" failure mode was found and fixed.

### Not yet measured

- **No per-frame accuracy / precision / recall against ground truth** has been computed for the video test. The videos have decision-level ground truth only; the 244 individual crops are not frame-labelled. Frame-level metrics need a labelled evaluation set that does not overlap `labels.csv`.
- The **validation accuracy** printed by `train.py` each epoch was not logged to a file and is therefore not reported here, to avoid quoting a number that cannot be reproduced from this repository. Re-running `train.py` regenerates it.
- No confusion matrix, ROC or per-class breakdown yet.

---

## Known Limitations

- **Lying / heavily rolled subjects** fall back to the coarse top-60 % face-box crop, which is out-of-distribution for the classifier and is the main source of non-testable frames (see video 3).
- **The area gate is resolution-dependent.** `4 000 – 30 000 px²` was tuned for the test camera; a different sensor or standoff distance needs `--min-area` / `--max-area` retuned, or every frame will be marked non-testable.
- **The `0.5` non-testable damping factor and the `0.3` abstention floor are hand-tuned,** not learned.
- **Fixed frame budget.** The pipeline always collects `--frames` valid frames rather than stopping early once a decision is statistically settled.
- **YOLOv8n's fallback boxes are person/object boxes, not face boxes,** so a fallback detection can carry a badly-scaled crop into the classifier.
