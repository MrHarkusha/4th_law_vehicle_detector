# Drone Vehicle Detector

## Intro
I spent much more time than 8 hours, but I liked it and want to say - thank you for the opportunity `:)`  
Below, you can find instructions for installing and running the project, plus detailed info.

## How to run project

Install required dependencies:  
`pip install opencv-python`  
`pip install torch torchvision`  
`pip install transformers`  

Run scripts:  
1. Extract frames: `python scripts/preparation/extract_frames.py`
2. Add labels to train frames: `python scripts/preparation/auto_label.py --frames-dir data/frames/train --auto-dir data/labels_auto/train --labels-dir data/labels/train`
3. Add labels to eval frames: `python scripts/preparation/auto_label.py --frames-dir data/frames/eval --auto-dir data/labels_auto/eval --labels-dir data/labels/eval`
4. (Optional) check labels on train frames: `python scripts/preparation/review_labels.py --frames-dir data/frames/train --labels-dir data/labels/train`
5. (Optional) check labels on eval frames: `python scripts/preparation/review_labels.py --frames-dir data/frames/eval --labels-dir data/labels/eval`
6. Check detector: `python scripts/model/detector.py`
7. Start training: `python scripts/model/train/run_training.py`
8. Evaluate model: `python scripts/model/evaluation/run_evaluation.py`


## Data
* **Training clips (Pexels):**
  * Train A (`pexels.com/video/8968356` — highway interchange)
  * Train B (`pexels.com/video/5382494` — rural highway, light traffic)
  * Train C (`pexels.com/video/8457857` — simple highway, top-down)
  * Train D (`pexels.com/video/3405804` — urban intersection)
* **Evaluation clip (Pexels):**
  * Eval (`pexels.com/video/aerial-view-of-busy-highway-intersection-at-daytime-32840102/` — city highway, daytime)
    > **Note (Rule 4):** Changed video for evaluation with cars on distance 0-200 and 200-400m.

## Labels
- **Auto-labeling model (Rule 3):** `IDEA-Research/grounding-dino-base` (zero-shot text prompt for vehicles, e.g., `car . truck . bus . van . motorcycle . vehicle .`, mapped to a single class `0`). No aerial datasets (`VisDrone`, `AU-AIR`, `UAVDT`) were used.
- **Manual review & correction process (Rule 2):** Frames were reviewed visually with an OpenCV label reviewer (`review_labels.py`) on top of initial Grounding DINO predictions. False positives on road markings, shadows, guardrails, foliage, or buildings were removed; missed vehicles (especially small/distant cars or partially occluded ones) were added; loose or shifted boxes were tightened around visible vehicle bounds.
- **Approximate edit counts:**
  - Added boxes in eval: ~65
  - Added boxes in train: 351
  - Removed boxes in train: 52

## Detector parameters
| Parameter | Value |
| :--- | :--- |
| **Backbone** | `mobilenet_v3_small` (ImageNet) |
| **Total parameters** | `491,485` |
| **Trainable parameters** | `491,485` |
| **Input shape** | `(1, 3, 1080, 1920)` |
| **Output shape** | `(1, 5, 68, 120)` |

## Training
- **Final detector architecture & parameter count (Rule 5):**
  - Base: `MobileNetV3-Small` (ImageNet weights), truncated at `features[:9]` (`48` output channels) + custom head with two `3x3` conv blocks (`160` channels each, `BatchNorm2d` + `SiLU`) and a `1x1` prediction head (`5` channels, producing a `68x120` grid at `1080x1920` input with `stride = 16`).
  - **Total / trainable parameters:** `491,485` (`< 500,000`).
- **Loss, hyperparameters & training setup:**
  - Trained for `50` epochs on `cuda` (`185` training samples, batch size `4`, `1080x1920` resolution; `AdamW` optimizer with `lr = 5e-4`, `weight_decay = 1e-4`, and total loss `loss_obj + 10.0 * loss_box`, where `loss_obj` uses `BCEWithLogitsLoss(pos_weight=10.0)` and `loss_box` sums `SmoothL1Loss(beta=0.03)` and IoU loss).
  - Over `50` epochs on training data, total loss decreased from `8.7387` (`E01`) to `2.0571` (`E50`), with `obj` loss dropping from `0.6237` to `0.0339` and `box` loss dropping from `0.8115` to `0.2023` (full per-epoch logs are kept outside `README.md` per Rule 6).
- **Rule 1 compliance:** Checkpoint selection, confidence threshold, and NMS were chosen strictly on training/validation data without inspecting `eval` results.

## Eval setup
- **Distance estimation formula & assumptions:**
  - Distance `d` is estimated from pixel box size, reference vehicle length `L_ref = 3.5` m (`car_len=3.5 m`), and horizontal camera field of view `FOV_h = 60.0` deg corresponding to focal length in pixels `f_px = 1662.8` px (`FOV_h=60.0 deg | f_px=1662.8 px`), with `FPS=2.0` across `119` evaluation frames (`frames=119`).
- **Metric definitions & band split:**
  - Predictions and ground truth are split into `0–200 m` and `200–400 m` bands using the estimated distance `d`.
  - Per-band metrics are computed as: detection rate (`TP / (TP + FN)`), precision (`TP / (TP + FP)`), false alarms per minute (`FP * 60 / N_frames` with `N_frames = 119`), time to first detection (seconds from sequence start to first true positive), and `mAP@0.5` (`0.232` mean across `0–200 m` and `200–400 m`).

## Results
| Metric | 0–200 m | 200–400 m |
| :--- | :---: | :---: |
| Detection rate (`TP / (TP + FN)`) | 0.302 | 0.454 |
| Precision (`TP / (TP + FP)`) | 0.744 | 0.351 |
| False alarms / min (`FP × 60 / N_frames`) | 75.63 | 550.08 |
| Time to first detection (seconds) | 0.00 | 0.00 |
| `mAP@0.5` | 0.250 | 0.214 |

- **Key findings & failure modes:** Precision is higher at `0–200 m` (`0.744`, `TP=435`, `FP=150`, `FN=1004`) than at `200–400 m` (`0.351`, `TP=591`, `FP=1091`, `FN=711`). At longer distances (`200–400 m`), detection rate improves (`0.454` vs. `0.302`), but false alarms per minute jump from `75.63` to `550.08` (`mAP@0.5` mean `0.232`). Missed small/occluded vehicles (`FN`) and background false positives (`FP`) remain the main bottlenecks.

## What next
* **Next steps & improvements:** Improve small and distant vehicle recall to reduce missed detections (`FN`), add harder negative examples to lower background false positives (`FP`) at `200–400 m`.
* **What we intentionally did not do:** Didn't use external aerial datasets (Rule 3), didn't tune confidence/NMS thresholds on `eval` (Rule 1), didn't exceed `500,000` model parameters (Rule 5), and kept detailed training logs outside `README.md` (Rule 6).

- **AI usage disclosure:** AI tools were used iteratively across all project stages:
  - **Planning & setup:** structuring the pipeline, repository layout, and `README.md` sections.
  - **Coding & debugging:** drafting and refining scripts for frame extraction, label reviewing, detector architecture and evaluation.