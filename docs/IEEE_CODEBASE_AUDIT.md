# VisionClass Codebase Audit for IEEE Paper Preparation

**Audit date:** 2026-12-08
**Scope:** Source, configuration, dataset artifacts available in the workspace and the referenced dataset export under `<LOCAL_DATASET_PATH>`, run artifacts, reports, and test suite.
**Code changes:** None. This report is the only file created for this audit.

## 1. Executive Summary

VisionClass is a Python application with a Flask/HTML/CSS/JavaScript interface for webcam behavior visualization and uploaded-video analysis. The video workflow uses a person detector/tracker and a separate six-class behavior detector, spatially associates behavior boxes with tracked person boxes, carries recent labels forward for up to 30 frames, and exports per-frame CSV, per-tracker seconds, annotated video, and analytics artifacts. The live webcam path detects behavior boxes and displays them, but does not assign persistent student identities.

The repository does **not** implement a classroom engagement score, a weighted attention formula, or a measurement of learning or psychological attention. Its outputs are detections and descriptive statistics of visible behavior labels. Tracker IDs are video-scoped labels, not verified identities.

The final checkpoint identified by run artifacts and the evaluation report is `runs/detect/runs/phase6/visionclass_960-2/weights/best.pt`. Its run arguments identify a pretrained `yolo11n.pt` model, 20 epochs, batch 4, and 960-pixel training size. The saved test per-class CSV supports the reported 6-class results; the supplied aggregate metrics (P 0.8090, R 0.8072, mAP50 0.8288, mAP50–95 0.4957) agree with the final evaluation report. A raw console summary or metrics JSON for that final test run is not preserved, so aggregate values are corroborated by the saved per-class rows and report rather than a complete raw evaluation log.

The strongest dataset evidence points to the Roboflow `student_classroom_behavior` v1 six-class export. The training args refer to its YAML, and the matching export is present outside the repository with 10,780/1,539/771 train/validation/test images. However, that YAML currently points to missing sibling split folders, while the actual split folders are nested in the export directory. The in-repository YAML also points to split directories that are absent. Thus the dataset family and reported split sizes are supported, but the exact files resolved by the training process and the integrity of the training-time snapshot are **not fully verified**. No evidence supports describing the final training set as an integration of the separately mentioned SCB5 datasets.

The existing software suite was run: **245 passed, 0 failed, 0 skipped**. These are software tests and do not establish detector accuracy.

## 2. Verified Project Overview

| Area | Verified implementation | Status |
|---|---|---|
| Web application | Flask routes, server-rendered pages, static JavaScript/CSS, webcam and video workflows | Implemented |
| Live webcam behavior view | Webcam frames are passed through the behavior model and streamed with detections and class counts | Implemented; no tracking or saved student history in this path |
| Uploaded-video analysis | Video validation, per-frame inference, person tracking, behavior association, cache, CSVs, annotated output | Implemented |
| Analytics | Per-run descriptive statistics and behavior timelines derived from history CSVs | Implemented; not an engagement score |
| Model training/evaluation | Ultralytics YOLO CLI scripts and saved run artifacts | Implemented; provenance caveat in Sections 5–7 |
| Database | No SQL or document database integration found; JSON manifests and CSV artifacts are used | Not implemented |
| MediaPipe feature extraction | Separate optional files/dependencies; not connected to the VisionClass behavior application | Experimental/separate |
| Psychological attention, learning, or engagement measurement | No labels, ground truth, formula, or model output for these constructs found | Not implemented |

## 3. Repository Architecture

The repository has an application layer, standalone ML utilities, assets, tests, configuration, documentation, and experiments. Compatibility shims in `src/` forward some commands to relocated implementations under `scripts/`.

| Component | Responsibility and evidence |
|---|---|
| `src/web_app.py` | Flask app factory, page/API routes, request validation, loopback server entry point (`:48-98`, `:122-198`, `:202-378`, `:401-453`). |
| `src/templates/`, `src/static/` | Jinja page templates and plain JavaScript/CSS client. Pages include live, video analysis, and analytics (`src/web_app.py:126-140`; API calls in `src/static/js/live.js`, `video.js`, `analytics.js`). |
| `src/session_manager.py` | Single active worker/job lifecycle, status, progress, cancellation, live frame/history buffering (`:15-54`, `:112-168`, `:177-228`, `:388-455`). |
| `src/realtime_behavior.py`, `src/live_dashboard.py` | Webcam capture, behavior inference, annotated frame publication, live stream and counts (`src/realtime_behavior.py:18-48`, `:51-148`; `src/live_dashboard.py:150-248`, `:256-385`). |
| `src/video_jobs.py` | Upload/run storage, decoder validation, JSON manifests, analytics bundle, and video worker (`:40-194`, `:211-268`, `:271-440`). |
| `src/behavior_history.py` | Per-frame video processing, tracking, prediction, CSV history/summary, annotated video output and validation (`:315-590`). |
| `src/association.py` | Person record creation, behavior-to-person geometry matching, highest-confidence selection, and 30-frame temporal cache (`:77-152`, `:155-282`). |
| `src/analyze_behavior.py` | CSV-derived counts, per-tracker descriptive and temporal statistics, confidence/cache/unknown summaries (`:73-154`, `:159+`, `:300-360`, `:451-481`). |
| `src/generate_analytics_report.py` | Run-level Markdown and standalone HTML analytics output (`:493-594`). |
| `src/config.py` | Settings and defaults/environment overrides for weights, thresholds, image size, tracker and output paths (`:23-77`, `:119-209`). |
| `scripts/training/`, `scripts/evaluation/` | Actual training/evaluation entry points; `src/train_behavior.py` and `src/evaluate_behavior.py` are compatibility shims (`src/train_behavior.py:1-20`, `src/evaluate_behavior.py:1-20`). |
| `scripts/diagnostics/`, `scripts/benchmarking/`, `scripts/validation/` | Dataset/model diagnostics, image-size/tiled benchmarks, long-video validation. These do not by themselves establish final-model training provenance. |
| `tests/` | Unit and integration-style tests for configuration, association/cache, routes, job lifecycle, video processing and utility behavior. |
| `data/`, `runs/`, `weights/`, `datasets/` | CSV/report outputs, YOLO run artifacts/checkpoints, initial weights, dataset config and dataset inspection utility. The in-repo canonical dataset split directories are absent. |

### System interaction

```mermaid
flowchart LR
    Browser[Browser UI: HTML / JS / CSS] -->|HTTP pages, JSON, upload| Flask[Flask app]
    Flask --> Jobs[SessionManager / video job worker]
    Jobs -->|webcam frames| Live[Behavior model inference]
    Live -->|annotated JPEG, detections, counts| Flask
    Flask -->|MJPEG / sampled history| Browser
    Jobs -->|uploaded video frames| Video[Video processing pipeline]
    Video --> Person[Person YOLO tracker]
    Video --> Behavior[Behavior YOLO detector]
    Person --> Associate[Box association + tracker IDs]
    Behavior --> Associate
    Associate --> Cache[30-frame behavior cache]
    Cache --> Artifacts[History CSV / summary CSV / annotated MP4]
    Artifacts --> Analytics[CSV analytics + Markdown / HTML report]
    Analytics -->|JSON APIs / artifact downloads| Browser
    Jobs --> Manifest[Per-run JSON manifest]
```

This diagram reflects implemented paths only. No database or persistent person-identity service is shown because neither exists in the inspected code.

## 4. Actual Processing Workflow

### Live webcam

1. The UI requests a webcam session through Flask; the session manager starts a worker (`src/web_app.py:202-226`; `src/session_manager.py:177-228`).
2. The worker opens the configured camera and loads the behavior checkpoint (`src/realtime_behavior.py:51-98`).
3. Each frame is passed to `YOLO.predict` at the configured image size and behavior confidence threshold. The code collects behavior names/confidences, renders the frame, and publishes class counts and JPEG bytes (`src/realtime_behavior.py:18-41`, `:101-148`).
4. The Flask stream/state routes provide the frame and metrics to the browser (`src/web_app.py:152-197`).

This live path does not use person tracking, student IDs, temporal behavior cache, or the video analytics CSV pipeline.

### Uploaded video

1. The upload route validates the extension/size, stores a run-specific input, and checks that OpenCV can decode frames (`src/web_app.py:228-276`; `src/video_jobs.py:40-117`). A UUID run directory and JSON manifest are used (`src/video_jobs.py:43-55`, `:118-194`).
2. For each frame, the person model calls `track` for COCO class 0 with `persist=True`, configured ByteTrack YAML, person confidence and inference image size. A second model calls `predict` for the six behavior classes (`src/behavior_history.py:407-423`).
3. Behavior boxes that overlap a person box are assigned to the candidate with maximum IoU; ties prefer smaller person box then lower tracker ID. If several detections map to one student in a frame, the highest-confidence label wins (`src/association.py:77-104`, `:132-152`). Non-overlapping detections are not assigned.
4. A per-tracker cache replays the latest live label for at most 30 frames; cached confidence is linearly decayed toward the configured floor. A fresh live detection takes precedence (`src/association.py:199-248`, `:250-278`).
5. Each tracked person/frame writes a history row with frame, timestamp, tracker ID, behavior, confidence, cache flag and `unknown_cause`. Unknown means no behavior label was assigned in that frame; it does not establish inactivity (`src/behavior_history.py:70-78`, `:444-460`).
6. Per-tracker behavior seconds are calculated as `frame_count_for_behavior / video_fps`, rounded to two decimals (`src/behavior_history.py:532-540`). The app writes an annotated video and validates its decodability/frame count before making it available as an artifact (`src/behavior_history.py:232-312`, `:541-586`).
7. Analytics derive distributions, tracker summaries, temporal runs, confidence, cache and unknown counts from the CSVs. Reports are generated in Markdown and HTML (`src/video_jobs.py:211-268`; `src/generate_analytics_report.py:493-594`).

## 5. Dataset Audit

### Dataset attribution and splits

The strongest available provenance is a six-class Roboflow export named `student_classroom_behavior`, version 1, from workspace `steven-r2d9x`, licensed CC BY 4.0. The active training args reference `<LOCAL_DATASET_PATH>\student_classroom_behavior.v1i.yolov11\data.yaml` (`runs/detect/runs/phase6/visionclass_960-2/args.yaml:3-4`). That external package is present and its current split folders contain:

| Split | Images | Label files | Annotation boxes by class ID (counted from current labels) |
|---|---:|---:|---|
| Train | 10,780 | 10,780 | 0: 7,456; 1: 6,132; 2: 7,976; 3: 1,914; 4: 5,560; 5: 6,184 |
| Validation | 1,539 | 1,539 | 0: 1,070; 1: 885; 2: 1,101; 3: 304; 4: 771; 5: 852 |
| Test | 771 | 771 | 0: 595; 1: 457; 2: 530; 3: 161; 4: 372; 5: 502 |

The class IDs/names are 0 `handrise`, 1 `read`, 2 `sleep`, 3 `stand`, 4 `using_electronic_devices`, 5 `write` (`datasets/student_classroom_behavior/data.yaml:1-13`; same mapping in external export YAML). The export README describes YOLOv11 bounding-box annotations, EXIF orientation correction, resize to 640×640 by stretching, and export-time augmentation variants (horizontal/vertical flips, 90-degree rotations, and brightness changes). Training-time Ultralytics augmentation is separate and listed in Section 6.

### Provenance limitation

The in-repository YAML currently specifies `train/images`, `valid/images`, `test/images`, but those directories are not present beneath `datasets/student_classroom_behavior` (`datasets/student_classroom_behavior/data.yaml:1-3`). The external YAML currently specifies `../train/images`, `../valid/images`, `../test/images`; those paths resolve to missing directories beside the export, although the split folders exist inside the export itself. The run args do name that external YAML, and the report names 10,780/1,539/771 images, but no immutable copy of the training-time resolved YAML or dataset hash is preserved. Therefore:

- **Dataset family:** partially verified as the `student_classroom_behavior` Roboflow v1 export.
- **Current split folder counts and class box counts:** verified by direct inspection of that present export.
- **Exact training-time file list/revision and paths actually loaded:** not fully verified.
- **Use of `SCB5-Handrise-Read-write-2024-9-17`:** not verified; no final-run reference or dataset directory found.
- **Use of `action_detection`:** not verified; the only inspected project reference is a class-isolation inspection utility (`datasets/tools/inspect_action_classes.py:1-65`), not a training-data pipeline.
- **Dataset merging/filtering:** no implementation or run evidence found for merging these datasets. The “SCB5 Integrated” label in `data/phase10_1_final_model_evaluation_report.md:100` conflicts with the run args naming the `student_classroom_behavior` export. Do not claim an integrated dataset without the training-time source evidence.
- **Invalid/missing annotations:** image and label file counts match per split; exhaustive parsing/validity of every box and image-label semantic correctness are not established. The available dataset report does not provide a label audit log.
- **Class distribution:** the box-row counts above are from the current export, not image-level prevalence or the missing training-time snapshot.
- **Test leakage:** the training run args show `val: true` and `split: val`; the evaluation script explicitly calls `model.val(..., split="test")` (`scripts/evaluation/evaluate_behavior.py:242-255`). This supports the intended train/validation versus test separation, subject to the path/snapshot limitation above.

## 6. Model and Training Configuration

| Item | Evidence-based finding |
|---|---|
| Architecture | Standard Ultralytics YOLO11n initialized from `yolo11n.pt`; run args name that weights file (`args.yaml:3`) and `pretrained: true` (`:18`). No custom network module or architecture edit is used in the behavior pipeline. |
| Final checkpoint | `runs/detect/runs/phase6/visionclass_960-2/weights/best.pt` (exists; evaluation report `data/phase10_1_final_model_evaluation_report.md:6-10`; run `save_dir` in args `:115`). |
| Epochs | 20; `results.csv` contains epochs 1–20. The report identifies epoch 20 as best (`data/phase10_1_final_model_evaluation_report.md:18-23`). |
| Batch / image size | Batch 4; 960 (`args.yaml:8-9`). |
| Pretraining / seed | Pretrained true; seed 42; deterministic true (`args.yaml:18`, `:22-23`). Training script also passes `seed=42` (`scripts/training/train_behavior.py:84-99`). |
| Device / workers | Device index `0`, workers `0` (`args.yaml:13-14`). The specific GPU model used for this historical run is **not verified** by the run args. The evaluation report’s RTX 3050 claim is documentation only. |
| Optimizer | `auto` (`args.yaml:20`); the resolved optimizer choice is not recorded in the preserved run artifact. |
| Learning rate / decay | `lr0=0.01`, `lrf=0.01`, `weight_decay=0.0005` (`args.yaml:74-77`). Momentum 0.937 is also recorded (`:76`). |
| Early stopping | `patience=100` (`args.yaml:7`); the run ended at epoch 20, so the artifact does not show early stopping being triggered. |
| Loss weights | Detection box 7.5, class 0.5 and DFL 1.5 (`args.yaml:83-86`). The exact runtime loss implementation is Ultralytics; no custom loss code was found. |
| Augmentation | HSV h/s/v 0.015/0.7/0.4, translate 0.1, scale 0.5, horizontal flip 0.5, mosaic 1.0, mixup 0.0, close mosaic 10, RandAugment and erasing 0.4 (`args.yaml:27`, `:95-112`). |
| Training duration | The final row of `results.csv` records `time=13188.9` (about 3 h 40 min if interpreted as elapsed seconds). A separate timing log is unavailable, so this is a CSV field interpretation, not independently timed wall-clock evidence. |
| Best checkpoint rule | Ultralytics saved `best.pt` and `last.pt`; the evaluation report selects `best.pt`. The source training call requests `save=True` (`scripts/training/train_behavior.py:84-99`). |

The exact software versions are pinned in `requirements.txt`, but that file is not proof of the packages installed during the historical training run. CUDA/GPU runtime details and a resolved optimizer log remain unavailable.

**Checkpoint selection (AUD-02, fixed):** the application does not search `runs/` or select by modification time. It resolves `runs/detect/runs/phase6/visionclass_960-2/weights/best.pt` relative to the project root by default. Priority is explicit `behavior_model` argument, then `VISIONCLASS_BEHAVIOR_MODEL`, then this default. A missing selected checkpoint raises an actionable `FileNotFoundError`, with no fallback. The weight file is excluded from Git and must be provisioned separately; set `VISIONCLASS_BEHAVIOR_MODEL` when it is stored elsewhere.

## 7. Model Evaluation

The evaluation entry point validates the model and data file, calls Ultralytics validation with `split="test"`, and writes per-class precision, recall, AP50 and AP50–95 when the API exposes them (`scripts/evaluation/evaluate_behavior.py:167-255`, `:273-319`). The saved output directory `runs/final_eval_provenance_20261205/visionclass_960_test/` contains a confusion-matrix image, normalized confusion-matrix image, PR/P/R/F1 curves, prediction/label samples, and `per_class_metrics.csv`.

| Metric | Verified/report value |
|---|---:|
| Precision | 0.8090 |
| Recall | 0.8072 |
| mAP@0.50 | 0.8288 |
| mAP@0.50:0.95 | 0.4957 |
| Test images | 771, from the current export split and evaluation report |
| Evaluation image size | 960×960 |

The six rows in `per_class_metrics.csv:2-7` average to the reported aggregate P/R/AP values after rounding. The reported December 5 numbers are therefore consistent with the saved per-class evaluation artifact and the report (`data/phase10_1_final_model_evaluation_report.md:25-44`). They are **not** independently reproduced during this audit because the evaluation dataset path currently does not resolve as saved. No complete final-run console log or machine-readable aggregate metrics JSON was found.

| Class | Precision | Recall | AP50 | AP50–95 |
|---|---:|---:|---:|---:|
| handrise | 0.908842 | 0.910924 | 0.931405 | 0.591751 |
| read | 0.796899 | 0.827133 | 0.868017 | 0.531374 |
| sleep | 0.867880 | 0.917165 | 0.908871 | 0.521275 |
| stand | 0.798711 | 0.826087 | 0.782071 | 0.398301 |
| using_electronic_devices | 0.693750 | 0.481183 | 0.620151 | 0.394466 |
| write | 0.787939 | 0.880795 | 0.862119 | 0.537177 |

The evaluation report records 127 false negatives for `using_electronic_devices`, 13 wrong-class cases and 12 localization errors, plus 11 false negatives and 12 localization errors for `stand` (`data/phase10_1_final_model_evaluation_report.md:55-68`). These counts are report claims, not independently recalculated here from a preserved per-instance error table. Numeric confusion-matrix cells and total false-positive count are not available in text form. Inference speed was not reliably measured for this evaluation; live webcam code calculates a short rolling processing-FPS value, which is not a saved benchmark (`src/realtime_behavior.py:101-126`). No baseline model comparison was found.

Precision is the fraction of predicted positives that are correct; recall is the fraction of ground-truth positives detected. AP is area under a precision–recall curve for a class. mAP50 averages class AP at IoU 0.50; mAP50–95 averages AP across IoU thresholds 0.50–0.95 in 0.05 steps. These are object-detection metrics; they do not measure classroom attention or learning.

## 8. Tracking and Engagement Methodology

### Tracking and aggregation

- The video path tracks person class 0 with Ultralytics `track`, `persist=True`, and the configured tracker (`src/behavior_history.py:407-415`; configuration in `src/config.py:185-188`; tracker file `config/bytetrack.yaml`).
- Tracker IDs are generated by the tracking library and scoped to a video. The application explicitly describes them as non-identity labels (`src/templates/analytics.html:24`; `src/video_jobs.py:262-267`).
- Behavior detection confidence defaults to 0.20 and person confidence to 0.30; inference size defaults to 960 (`src/config.py:178-184`).
- Assignment uses positive-area overlap as candidate eligibility and maximum IoU to select among multiple person boxes; confidence breaks multiple behavior detections assigned to a person (`src/association.py:77-104`, `:132-152`).
- Cache age defaults to 30 frames. If a tracked student has no live label, the latest label is replayed until it expires; confidence decays linearly: `c(age) = c0 × (1 − age/max_age) + floor × (age/max_age)` (`src/association.py:199-248`).
- Per-tracker behavior duration is `count(labelled frames) / fps`, rounded to 0.01 seconds (`src/behavior_history.py:532-540`). Unknown is a distinct state for an unassigned frame, not an inferred “not engaged” state.
- Analytics add observed-record counts/percentages, dominant known behavior, runs/transitions, cache contribution, confidence summaries, coverage and unknown ratios (`src/analyze_behavior.py:73-154`, `:159+`, `:300-360`; bundle in `src/video_jobs.py:211-267`). These are descriptive calculations over model outputs, not validated behavioral outcomes.

### Engagement claim

**No engagement score or engagement classification is implemented.** No weighted formula or engagement threshold exists in the inspected code. Consequently, the paper should describe “observable behavior detection and video-scoped behavior summaries,” not engagement measurement. A detected behavior is not evidence of attention, intent, comprehension, fatigue, distraction, or learning. This semantic limitation is also stated in the existing evaluation report (`data/phase10_1_final_model_evaluation_report.md:84-90`).

## 9. Application Functionality

| Feature | Relevant implementation | Status and limitation |
|---|---|---|
| Live classroom monitoring | `src/realtime_behavior.py:51-148`; routes/stream `src/web_app.py:152-197`, `:202-226`; `src/templates/live.html`, `src/static/js/live.js` | Implemented as webcam behavior detection and annotated stream. Does not track people, save per-student history or calculate engagement. |
| Video upload and processing | `src/web_app.py:228-276`; `src/video_jobs.py:40-117`, `:271-440`; `src/behavior_history.py:315-590` | Implemented. One active worker model; videos are validated and processed frame-by-frame. Throughput depends on video, model, hardware and image size; historical speed evidence is absent. |
| Behavior detection | `src/behavior_history.py:417-423`; `src/realtime_behavior.py:18-41` | Implemented with six detector classes. Class semantics remain visual labels. |
| Classroom tracking | `src/behavior_history.py:407-415`; `src/association.py:77-152` | Implemented for uploaded video. Tracker IDs can switch, disappear or be reassigned; they are not verified student identities. |
| Student history | `src/behavior_history.py:444-460`; `/api/runs/<run_id>/timeline` in `src/web_app.py:326-352` | Implemented per tracker within a processed video only; no cross-video identity history. |
| Analytics dashboard | `src/web_app.py:302-352`; `src/video_jobs.py:211-268`; `src/static/js/analytics.js` | Implemented from existing CSV semantics; reports counts, summaries and temporal behavior information. No engagement percentage. |
| Downloadable reports/artifacts | `src/web_app.py:354-378`; `src/video_jobs.py:151-192`; `src/generate_analytics_report.py:493-594` | Implemented for manifested run outputs including CSV, annotated video, Markdown and HTML report when generation succeeds. |
| Database storage | No database package/import or database module found. Run manifests are JSON and analytical tables are CSV. | Not implemented. |
| MediaPipe facial/pose features | `scripts/utilities/features.py`, `feature_extraction.py`, `features_test.py`, `requirements-mediapipe.txt` | Experimental/separate; not integrated into the Flask monitoring and training pipeline (`docs/KNOWN_LIMITATIONS.md:12`). |

## 10. Verified Technology Stack

| Layer | Technology | Evidence/version |
|---|---|---|
| Language | Python | All backend/training modules; dependency/config files |
| ML framework | Ultralytics YOLO | `ultralytics==8.4.160` declared in `requirements.txt:19-20` |
| Tensor framework | PyTorch, TorchVision, TorchAudio | `torch==2.11.0+cu128`, `torchvision==0.26.0+cu128`, `torchaudio==2.11.0+cu128` declared in `requirements.txt:22-25`; historical active runtime not logged |
| Computer vision | OpenCV | `opencv-python==4.11.0.86` in `requirements.txt:17`; imported by video/webcam modules |
| Numerical | NumPy | `numpy==1.26.4` in `requirements.txt:28` |
| Tracker support | `lap` | `lap==0.5.13` in `requirements.txt:30-31`; ByteTrack config at `config/bytetrack.yaml` |
| Backend | Flask | `Flask==3.1.3` in `requirements.txt:33-34`; routes in `src/web_app.py` |
| Frontend | Jinja templates, vanilla JavaScript, CSS, HTML | `src/templates/`, `src/static/js/`, `src/static/css/`; no frontend framework dependency found |
| Storage | Python JSON/CSV and filesystem | `src/video_jobs.py`, `src/behavior_history.py`; no database dependency |
| Tests | pytest | `pytest>=8.0` in `requirements.txt:36-39`; `pytest.ini` points to `tests/` |
| Optional experiment | MediaPipe, OpenCV contrib | `mediapipe==0.10.21`, `opencv-contrib-python==4.11.0.86` in `requirements-mediapipe.txt:1-7`; separate environment and not integrated |

Pandas, Polars, Chart.js, React, Vue, and a database are not dependencies of the implemented application. Dependency versions above are declared pins, not proof of the exact historical runtime environment.

## 11. Software Testing Results

Command executed: `venv\Scripts\python.exe -m pytest -q`
Result: **245 passed in 34.29 s; 0 failed; 0 skipped.**

Test modules cover configuration, behavior association/cache, history CSV semantics, evaluation CSV extraction, dashboard routes, live webcam worker/dashboard behavior, job management, video upload/processing/artifacts, app security/routes, import safety and version consistency. Synthetic video and mocked model/camera tests are software behavior checks. They do not run final-checkpoint validation and do not substantiate the 80.90% precision or any other model metric.

## 12. Limitations and Future Scope

### Supported by current evidence

- The lowest per-class recall is `using_electronic_devices` at 0.481183; the error-analysis report attributes many misses to small/occluded objects and records 127 false negatives (`per_class_metrics.csv:6`; `data/phase10_1_final_model_evaluation_report.md:63-68`).
- Aggregate mAP falls from 0.8288 at IoU 0.50 to 0.4957 across 0.50–0.95, indicating sensitivity to stricter localization thresholds (`data/phase10_1_final_model_evaluation_report.md:25-33`).
- Spatial association is based on bounding-box overlap, and cached labels can remain visible for 30 frames; both can propagate association error or stale labels (`src/association.py:77-104`, `:199-248`).
- Track IDs are video-local, and the code/report disclaim identity linkage (`src/video_jobs.py:262-267`).
- No engagement ground truth, human attention labels, cross-classroom test, or independent external test set is present in the inspected artifacts. Generalization and psychological validity are therefore unverified.
- The model processes uploaded video frame-by-frame, with two model calls per frame in the history workflow (`src/behavior_history.py:407-423`). Historical end-to-end FPS for a named device is not preserved.
- Dataset split path/snapshot inconsistencies limit reproducibility as described in Section 5.

Lighting, camera placement, demographic robustness, privacy outcomes, and classroom-to-classroom performance were not measured in preserved evaluation artifacts. They should be framed as future evaluation questions, not as observed defects or established properties.

### Reasonable future research directions (not implemented results)

1. Preserve a versioned dataset manifest, resolved YAML, split hashes, and annotation audit; rerun final evaluation from that immutable snapshot.
2. Improve small-object/device detection and report per-class precision–recall/error analysis on independently sourced classroom data.
3. Evaluate tracking identity consistency and behavior association under occlusion, crowded seating and camera changes.
4. If the research goal is engagement, define an operational construct, obtain ethically collected human annotations/ground truth, and validate a clearly specified estimator. Behavior counts alone should not be relabeled as engagement.
5. Measure latency and resource use across documented hardware, image sizes and video conditions, with a reproducible benchmark protocol.

## 13. IEEE Paper Section Preparation Notes

These are evidence-bound draft notes, not a complete paper. The dataset-path provenance caveat must be resolved or stated clearly before presenting results as fully reproducible.

### 1. Abstract

VisionClass is a Python-based classroom video analysis prototype that applies a pretrained YOLO11n detector fine-tuned for six visible classroom behavior classes. For uploaded videos, a person tracker supplies video-scoped track IDs; behavior detections are associated spatially with person boxes, and short gaps are filled using a bounded behavior cache. The implementation exports per-frame records, per-tracker behavior durations, annotated video and descriptive analytics. The preserved final evaluation artifacts report precision 0.8090, recall 0.8072, mAP@0.50 0.8288 and mAP@0.50:0.95 0.4957 on a 771-image test split at 960-pixel input size. Dataset path provenance is incomplete, and the system does not estimate psychological engagement or learning.

### 2. Index Terms

Object detection, classroom video analysis, behavior recognition, YOLO, multi-object tracking, computer vision.

### 3. Introduction

Introduce the engineering problem as automated detection and summarization of visible classroom behaviors in video. Describe VisionClass only as implemented: webcam behavior visualization and uploaded-video processing with tracker-associated behavior records. Avoid claims about improving learning, measuring attention, or reducing instructor workload unless separately evaluated.

### 4. Related Work

External literature review is required. Search and cite primary papers on classroom behavior recognition, object detection, multi-object tracking, temporal action recognition, educational analytics, and responsible/valid measurement of student engagement. Do not present the project’s internal reports as peer-reviewed related work. Verify model naming/version citations against primary Ultralytics publications/documentation.

### 5. Problem Statement

Given a classroom frame, detect instances of the six labeled visible behavior categories. For uploaded video, associate behavior detections with person tracks to create video-scoped behavior histories. This is a computer-vision detection/association problem; the implementation does not define or solve latent attention, comprehension, or learning-state inference.

### 6. Proposed System

Describe two inference paths: (a) live webcam behavior-only inference and display; (b) uploaded-video processing with person tracking, behavior detection, spatial assignment, temporal label caching and output generation. State that the “engagement monitoring” title is broader than the implemented measurement, which is behavior detection and descriptive summaries.

### 7. System Architecture

Use the verified Mermaid diagram in Section 3. Explain browser-to-Flask endpoints, worker lifecycle, model calls, CSV/JSON artifacts and analytics generation. Note that live mode does not create tracker-level history and that JSON/CSV/filesystem storage replaces any database claim.

### 8. Dataset Description

The available evidence identifies a Roboflow `student_classroom_behavior` v1 export, six classes, YOLO bounding boxes, and current split sizes 10,780/1,539/771. Include the direct box counts from Section 5 only if the training-time dataset snapshot is confirmed to match. Resolve the inconsistent YAML paths and report source/license/augmentation accurately. Do not claim SCB5 integration without evidence.

### 9. Methodology

Describe YOLO behavior inference and, for videos, person class tracking using ByteTrack, overlap/IoU association, confidence arbitration and 30-frame cache. Give the cache equation in Section 8. Define duration as label-frame count divided by source FPS. Explicitly state that this is an operational summary of model outputs, not an engagement formula.

### 10. Model Training

Report the preserved run settings: YOLO11n pretrained weights, 960 image size, 20 epochs, batch 4, seed 42, deterministic mode, optimizer `auto`, device index 0, workers 0 and recorded augmentations. State patience 100 and that training ended at epoch 20. Identify the checkpoint path. GPU model and resolved optimizer remain unverified.

### 11. Experimental Setup

Report test split of 771 images, 960 inference size, test split evaluation, Ultralytics evaluation path and checkpoint. Clarify that current YAML paths are inconsistent with split locations and full run logs are absent. Do not claim an independently reproduced test unless the path issue is resolved and the run repeated.

### 12. Results and Discussion

Use the aggregate and per-class values in Section 7 with the evidence caveat. Discuss the device class as the weakest recall/AP class, and note the mAP50-to-mAP50–95 decrease. Do not provide model-to-model comparisons or numeric false-positive counts without underlying data.

### 13. Application Implementation

Describe Flask, plain JS/CSS/Jinja, webcam stream, upload processing, video-scoped tracking, artifacts, dashboards and reports. Distinguish the live detector from the richer uploaded-video pipeline.

### 14. Limitations

Use only the evidence-backed points in Section 12. State lack of engagement ground truth, external classroom generalization tests, exact historical hardware details and fully reproducible dataset paths.

### 15. Future Scope

Use Section 12’s proposed validation work as future directions. Present them as plans, not implemented features or achieved outcomes.

### 16. Conclusion

Conclude that the codebase implements classroom behavior detection, tracker-linked video summaries and a local analytics interface. The test artifacts show moderate aggregate detection results with substantially weaker device recall and stricter-IoU localization. The repository does not implement a psychological engagement score; reproducible dataset provenance and external validation remain needed for stronger research claims.

## 14. Unverified Information and Missing Evidence

Before submitting a paper, obtain or create the following manually:

1. The exact training-time dataset YAML, resolved absolute split paths, export archive/hash, and confirmation of whether SCB5/action_detection data were ever included.
2. A reproducible fresh `split=test` evaluation from the selected checkpoint and immutable dataset snapshot, preserving the aggregate log/JSON, per-class CSV and confusion matrix data.
3. The historical GPU model, CUDA/PyTorch runtime versions and resolved optimizer; the configured device index alone does not prove the GPU model.
4. The source video/sampling protocol, annotation guide, annotator agreement and ethics/privacy approvals if relevant to the study.
5. Human-validated engagement ground truth and a defined engagement construct before claiming engagement measurement.
6. A controlled inference-speed/resource benchmark if real-time performance is discussed.
7. A numeric confusion matrix and reproducible per-instance false-positive/false-negative analysis if those numbers are included.
8. External related-work literature and citations; no fabricated citations are supplied here.

## 15. Claim Verification Table

| Claim | Evidence | Verification Status |
|---|---|---|
| Application supports webcam behavior visualization | `src/realtime_behavior.py:51-148`; Flask routes `src/web_app.py:152-197` | VERIFIED |
| Application supports uploaded-video analysis and artifacts | `src/web_app.py:228-378`; `src/video_jobs.py:271-440`; `src/behavior_history.py:315-590` | VERIFIED |
| Uploaded video tracks people and associates behaviors | `src/behavior_history.py:407-442`; `src/association.py:77-152` | VERIFIED |
| System computes engagement using weighted behavior scores | No such formula found; summary is frame counts divided by FPS (`src/behavior_history.py:532-540`) | NOT IMPLEMENTED |
| Tracker IDs are persistent real-world student identities | `src/video_jobs.py:262-267`; IDs are video-scoped | NOT IMPLEMENTED |
| A 30-frame behavior cache is used | `src/association.py:199-248`; instantiated in `src/behavior_history.py:397` | VERIFIED |
| Final checkpoint is `runs/detect/runs/phase6/visionclass_960-2/weights/best.pt` | Checkpoint exists; evaluation report `data/phase10_1_final_model_evaluation_report.md:6-10`; run args `:115` | VERIFIED |
| Final training architecture is standard YOLO11n initialized from `yolo11n.pt` | `args.yaml:3`, `:18`; training call `scripts/training/train_behavior.py:84-99`; no custom architecture source found | VERIFIED |
| Final dataset is exactly a merged SCB5 dataset | Report says “SCB5 Integrated” at `data/phase10_1_final_model_evaluation_report.md:100`, but run args point to `student_classroom_behavior`; no merge implementation found | NOT VERIFIED |
| Final model used the `student_classroom_behavior` Roboflow v1 export | Run args `args.yaml:4`; class map `datasets/student_classroom_behavior/data.yaml:5-13`; external export present, but YAML split paths mismatch current folders | PARTIALLY VERIFIED |
| Test split was configured separately from training | Training args say `split: val`; evaluator uses `split="test"` (`scripts/evaluation/evaluate_behavior.py:242-255`); path snapshot caveat applies | PARTIALLY VERIFIED |
| December 5 metrics are P .8090, R .8072, mAP50 .8288, mAP50–95 .4957 | `runs/final_eval_provenance_20261205/visionclass_960_test/per_class_metrics.csv:2-7`; report `data/phase10_1_final_model_evaluation_report.md:25-44` | PARTIALLY VERIFIED |
| Test set contains 771 images | Current external export has 771 test images; evaluation report lines 14-16; training snapshot is not immutable | PARTIALLY VERIFIED |
| Dataset annotation format is YOLO boxes with six listed classes | External export README; YAML `datasets/student_classroom_behavior/data.yaml:5-13` | VERIFIED |
| SCB5-Handrise-Read-write-2024-9-17 was used for final training | No run/config/source evidence found | NOT VERIFIED |
| `action_detection` was used for final training | Only class-isolation inspection utility `datasets/tools/inspect_action_classes.py:1-65`; no final-run reference | NOT VERIFIED |
| App uses a relational/database backend | No database implementation/dependency; filesystem, CSV and JSON used | NOT IMPLEMENTED |
| All software tests pass | `pytest -q`: 245 passed, 0 failed, 0 skipped (audit execution) | VERIFIED |
| RTX 3050 6GB was the historical final training/evaluation GPU | Evaluation report assertion only; saved run args record device 0, not hardware identity | NOT VERIFIED |
| Model was compared to alternative architectures | No preserved comparative evaluation | NOT IMPLEMENTED |

## 16. Evidence Index

Key source and artifact locations (line numbers refer to the current workspace files):

- `src/web_app.py:48-98, 122-197, 202-378, 401-453` — Flask pages, APIs, video upload/artifacts and server.
- `src/session_manager.py:112-168, 177-228, 388-455` — worker and job lifecycle.
- `src/realtime_behavior.py:18-48, 51-148` — live inference and frame publishing.
- `src/video_jobs.py:40-194, 211-268, 271-440` — run storage, analytics, video worker.
- `src/behavior_history.py:315-590` — frame pipeline, CSVs, duration aggregation and output validation.
- `src/association.py:77-152, 155-282` — box assignment and behavior cache formula.
- `src/analyze_behavior.py:73-154, 159+, 300-360, 451-481` — analytics definitions.
- `scripts/training/train_behavior.py:15-99` — training arguments and call.
- `scripts/evaluation/evaluate_behavior.py:167-319` — test-split evaluation and per-class CSV.
- `src/config.py:23-63, 105-176` — configuration, device selection and deterministic checkpoint resolution.
- `datasets/student_classroom_behavior/data.yaml:1-13` — canonical in-repo dataset YAML and class map.
- `<LOCAL_DATASET_PATH>\student_classroom_behavior.v1i.yolov11\data.yaml` — external export YAML; current split path mismatch noted above.
- `runs/detect/runs/phase6/visionclass_960-2/args.yaml:3-115` — final training run metadata.
- `runs/detect/runs/phase6/visionclass_960-2/results.csv:1-21` — epoch metrics and time field.
- `runs/detect/runs/phase6/visionclass_960-2/weights/best.pt` — selected checkpoint.
- `runs/final_eval_provenance_20261205/visionclass_960_test/per_class_metrics.csv:1-7` — final per-class test metrics.
- `runs/final_eval_provenance_20261205/visionclass_960_test/confusion_matrix.png` and `confusion_matrix_normalized.png` — visual confusion matrices; no numeric table extracted.
- `data/phase10_1_final_model_evaluation_report.md:6-44, 55-106` — reported checkpoint, dataset counts, aggregate/per-class metrics and error claims.
- `data/phase10_2_error_analysis_summary.md:5-25` — qualitative error-analysis claims.
- `requirements.txt:13-39`, `requirements-mediapipe.txt:1-7` — declared dependencies.
- `tests/` — tests run; pytest result recorded in Section 11.

## 17. Reproducibility Addendum — 2026-12-08

### Dataset YAML path audit

Inspected every dataset/config YAML in the repository and all preserved YOLO training `args.yaml` files. `config/bytetrack.yaml` is tracker configuration, and `model_capabilities.yaml` is capability metadata; neither defines image splits. Dataset YAMLs are:

| YAML | Split declarations | Resolution/finding |
|---|---|---|
| `datasets/student_classroom_behavior/data.yaml` | `train/images`, `valid/images`, `test/images` | Relative to the YAML directory, these resolve to `<PROJECT_ROOT>\datasets\student_classroom_behavior\{train,valid,test}\images`. The split folders are absent there. |
| `<LOCAL_DATASET_PATH>\student_classroom_behavior.v1i.yolov11\data.yaml` | `../train/images`, `../valid/images`, `../test/images` | Relative resolution points to `<LOCAL_DATASET_PATH>\{train,valid,test}\images`, which are absent. The actual export folders are `<LOCAL_DATASET_PATH>\student_classroom_behavior.v1i.yolov11\{train,valid,test}\images`, containing 10,780, 1,539 and 771 images respectively. |

The final run's `args.yaml:4` references the external YAML path. That proves which config path was recorded, but not which split files it resolved to during training. The current external YAML has a path/layout mismatch. The historical training-time YAML contents and dataset snapshot/hash were not preserved, so the original training dataset cannot be conclusively identified at file/revision level. The best-supported attribution remains Roboflow `student_classroom_behavior` v1; a merged SCB5 dataset is unsupported.

### Fresh test-only evaluation

Evaluation was successfully run without changing model weights or either original dataset YAML. A temporary corrected YAML was written outside the original export at `data/reproducibility_20261208/data.yaml`, with absolute `path` set to the existing export root and train/val/test split entries relative to that root. The existing evaluation entry point was invoked with the specified checkpoint and `--imgsz 960`; it explicitly selects `split="test"` (`scripts/evaluation/evaluate_behavior.py:245-249`). Ultralytics scanned **771 test images**, including 9 background images and 0 corrupt images, and evaluated 2,617 labeled instances on CUDA:0 (NVIDIA GeForce RTX 3050 6GB Laptop GPU). The warning about slow image access is in the saved console output.

Fresh aggregate results:

| Metric | Fresh (Dec. 8) | Dec. 5 report/artifact | Difference at displayed precision |
|---|---:|---:|---:|
| Precision | 0.8090 | 0.8090 | 0.0000 |
| Recall | 0.8072 | 0.8072 | 0.0000 |
| mAP@0.50 | 0.8288 | 0.8288 | 0.0000 |
| mAP@0.50:0.95 | 0.4957 | 0.4957 | 0.0000 |

Fresh per-class metrics match the December 5 CSV to the displayed six decimal places. Thus the December metrics are reproduced on the **currently available** export when its split paths are corrected. This does not establish that the exact same bytes/revision were used during historical training or on December 5.

### Preserved outputs

- Temporary evaluation dataset config: `<PROJECT_ROOT>\data\reproducibility_20261208\data.yaml`
- Full console output: `<PROJECT_ROOT>\data\reproducibility_20261208\console.txt`
- Ultralytics evaluation directory: `<PROJECT_ROOT>\runs\detect\runs\visionclass_test-18\`
- Per-class metrics: `runs/detect/runs/visionclass_test-18/per_class_metrics.csv`
- Evaluation configuration: `data/reproducibility_20261208/data.yaml`; invocation was `venv\Scripts\python.exe -u src/evaluate_behavior.py --dataset data/reproducibility_20261208/data.yaml --model runs/detect/runs/phase6/visionclass_960-2/weights/best.pt --imgsz 960`. Ultralytics did not emit a validation `args.yaml`; the temporary YAML and full console capture preserve the evaluation inputs and output.
- Confusion matrices: `runs/detect/runs/visionclass_test-18/confusion_matrix.png` and `confusion_matrix_normalized.png`
- Curves and sampled predictions/labels: `runs/detect/runs/visionclass_test-18/BoxP_curve.png`, `BoxR_curve.png`, `BoxPR_curve.png`, `BoxF1_curve.png`, and `val_batch*_pred.jpg` / `val_batch*_labels.jpg`

### Reproducibility conclusion

**Path issue resolved for fresh evaluation; historical training provenance remains unresolved.** A corrected temporary configuration made the extant test split evaluable and yielded the same rounded metrics. The final checkpoint was conclusively evaluated on this currently available six-class export at 960 pixels using the test split only. The checkpoint's training-time dataset snapshot/revision is not conclusively established because the referenced YAML's current paths do not resolve to the present split folders and no immutable snapshot/hash or historical resolved config is preserved. Do not state exact training provenance beyond the recorded `student_classroom_behavior` YAML reference.
