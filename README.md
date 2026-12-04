
AI usage: 
- created plan
- help with writing exctract frames script

Changed video for evaluation with cars on distanse 0-200 and 200-400 m
Choosed video pexels.com/video/aerial-view-of-busy-highway-intersection-at-daytime-32840102/

Lebeling:
<!-- Added boxes in eval: 160 -->
 Added boxes in train: 351
 Removed boxes in train: 52

------------------------------------------------------------------------------

Install required dependencies:
pip install opencv-python
pip install torch torchvision
pip install transformers

Run scripts:
1. Extract frames: `puthon scripts/preparation/extract_frames.py`
2. Add labels to train frames: `python scripts/preparation/auto_label.py --frames-dir data/frames/train --auto-dir data/labels_auto/train --labels-dir data/labels/train`
3. Add labels to eval frames: `python scripts/preparation/auto_label.py --frames-dir data/frames/eval --auto-dir data/labels_auto/eval --labels-dir data/labels/eval`
4. (Optional) check labels on train frames: `python scripts/preparation/review_labels.py --frames-dir data/frames/train --labels-dir data/labels/train`
5. (Optional) check labels on eval frames: `python scripts/preparation/review_labels.py --frames-dir data/frames/eval --labels-dir data/labels/eval`
6. Check detector: `python scripts/model/detector.py`
7. Start training: `python scripts/model/train/run_training.py`
8. Evaluate model: `python scripts/model/evaluation/run_evaluation.py`


Example of detector parameters:
| Parameter / Spec | Value |
| :--- | :--- |
| **Backbone** | `mobilenet_v3_small` (ImageNet) |
| **Total parameters** | `491,485` |
| **Trainable parameters** | `491,485` |
| **Input shape** | `(1, 3, 1080, 1920)` |
| **Output shape** | `(1, 5, 68, 120)` |

# Drone Vehicle Detector (`< 500k` parameters)

> Short 1–2 sentence summary of the pipeline, final parameter count (`491,485`), and evaluation focus across `0–200 m` and `200–400 m`.

## Data
* **Training clips (Pexels):**
  * Train A (`8968356` — highway interchange): [N] frames sampled at [fps / interval]
  * Train B (`5382494` — rural highway, light traffic): [N] frames sampled at [fps / interval]
  * Train C (`8457857` — simple highway, top-down): [N] frames sampled at [fps / interval]
  * Train D (`3405804` — urban intersection): [N] frames sampled at [fps / interval]
* **Evaluation clip (Pexels):**
  * Eval (`32179597` — city highway, daytime): [N] frames sampled at [fps / interval]
* **Distance band coverage (Rule 4):**
  * Note whether both `0–200 m` and `200–400 m` contain vehicles in the eval clip; if `200–400 m` had no vehicles, list the extra clip added and why.
  * Note any dead links or replacement clips used.

## Labels
* **Auto-labeling model (Rule 3):** [Model name / weights, e.g., general pretrained detector; no VisDrone / AU-AIR / UAVDT].
* **Manual review & correction process (Rule 2):** How frames were checked and how edge cases (small/distant cars, occlusions, false positives on buildings/trees/road markings) were handled.
* **Approximate edit counts:**
  * Added boxes: ~[X]
  * Removed boxes: ~[Y]
  * Adjusted / fixed boxes: ~[Z]

## Training
* **Final detector architecture & parameter count (Rule 5):**
  * Base: `MobileNetV3-Small` (ImageNet weights), pruned to `features[:9]` (`48` output channels) + custom two-block `3x3` head (`160` channels each with `BatchNorm2d` + `SiLU`) and `1x1` output head (`5` channels, grid `68x120` at `1080x1920`, `stride = 16`).
  * **Total / trainable parameters:** `491,485` (`< 500,000`).
* **Loss, hyperparameters & training setup:**
  * Input resolution, batch size, epochs, optimizer, learning rate, loss weights (`obj`, `box` / `IoU`).
* **Rule 1 compliance:** Checkpoint selection, confidence threshold, and NMS were chosen strictly on training/validation data without inspecting `eval` results.

## Eval setup
* **Distance estimation formula & assumptions:**
  * Explain how distance `d` is estimated from pixel box size (e.g., width/length or diagonal in pixels), reference vehicle length `L_ref` (e.g., `[4.5]` m), and camera `FOV` / focal length in pixels (`f_px`), plus any geometric assumptions (horizontal plane / camera tilt if used).
* **Metric definitions & band split:**
  * Split predictions and ground truth into `0–200 m` and `200–400 m` using the estimated distance.
  * Explain how `TP`, `FP`, `FN`, `False alarms / min` (`FP * 60 / N_frames` or adjusted for frame rate/duration — state exact convention), `Time to first detection` (seconds), and optional `mAP@0.5` are computed.

## Results
| Metric | 0–200 m | 200–400 m |
| :--- | :---: | :---: |
| Detection rate (`TP / (TP + FN)`) | [0.00] | [0.00] |
| Precision (`TP / (TP + FP)`) | [0.00] | [0.00] |
| False alarms / min (`FP × 60 / N_frames`) | [0.0] | [0.0] |
| Time to first detection (seconds) | [0.0] | [0.0] |
| `mAP@0.5` (bonus, if computed) | [0.00] | [0.00] |

* **Key findings & failure modes:** Where the model works well, where it misses distant cars or triggers false alarms, and what visual samples/video in the repo show.

## What next
* **Next steps & improvements:** Concrete follow-ups (better multi-scale/small-object features, cleaner hard-negative labels, onboard latency benchmarking).
* **What we intentionally did not do (and why):** E.g., didn't use aerial datasets (Rule 3), didn't tune thresholds on `eval` (Rule 1), didn't push parameters near/above `500k` (Rule 5), kept detailed logs/experiments outside `README.md` (Rule 6).
* **AI usage disclosure:** State how AI tools were used during planning, coding, labeling/review, or writing.