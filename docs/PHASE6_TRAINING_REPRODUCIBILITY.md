# Phase 6 Training Reproducibility Record

**Status:** evidence-based record, not a claim of bit-for-bit reproducibility. Prepared 2026-12-09 from saved run artifacts and checkpoint metadata. It contains no dataset image or label content.

## Run identity and evidence

- Run: `runs/detect/runs/phase6/visionclass_960-2/`
- Human-readable training arguments: `runs/detect/runs/phase6/visionclass_960-2/args.yaml`
- Checkpoint: `runs/detect/runs/phase6/visionclass_960-2/weights/best.pt`
- Run outputs also include `results.csv`, plots, and preview images. No raw training console log, immutable dataset archive, or training-time dataset hash manifest was found.
- Checkpoint metadata records date `2026-09-30T21:42:06.085434+05:30`, Ultralytics `8.4.160`, license metadata `AGPL-3.0`, and embedded Git metadata: branch `master`, commit `d39c1ad56ec4758274f8941231fe3fed4223db14`. The checkpoint metadata has no origin URL. Embedded Git metadata does not prove the state of all source files or the dataset contents.
- The saved run arguments and checkpoint `train_args` agree on the key run setup except for `warmup_bias_lr`: `args.yaml` records `0.1`, embedded checkpoint metadata records `0.0`. The run's `save_dir` is recorded in `args.yaml` but not embedded as `save_dir` in checkpoint `train_args`. Preserve this discrepancy; do not silently choose one value as the definitive runtime setting.

## Dataset

- Configured source/version: Roboflow `student_classroom_behavior`, version 1, from `student_classroom_behavior.v1i.yolov11/data.yaml`.
- Evidence: both `args.yaml` and embedded checkpoint `train_args` record that export YAML path (the machine-specific root is intentionally redacted here); the YAML/README identify version 1 and six classes. The project inventory and currently available export have 10,780 train, 1,539 validation, and 771 test images. Current repo/export image and label files match byte-for-byte. This supports identifying the configured dataset version, but it does **not** establish the exact training-time file snapshot because there is no saved per-file manifest or immutable archive from training.
- Other dataset names (`SCB5-Handrise-Read-write-2024-9-17`, `action_detection.v1i.yolov11`) are not referenced by this final run's args or checkpoint `train_args`; available evidence does not show that they contributed.
- Dataset licence and redistribution uncertainty are documented in `RIGHTS_AND_RELEASE_CHECKLIST.md`; version identification is not a rights clearance.

## Model, classes, and checkpoint identity

- Architecture/task: Ultralytics YOLO11n object detection, initialized with `yolo11n.pt` (`pretrained: true` in the saved run arguments). No custom network architecture is evidenced by the saved configuration.
- Classes, checkpoint indices 0–5: `0 handrise`, `1 read`, `2 sleep`, `3 stand`, `4 using_electronic_devices`, `5 write`.
- Checkpoint size: 5,536,026 bytes.
- Checkpoint SHA-256: `28d15e477414f5780c8e47dd41ca6bd5774ddf17ba9080fdb088143008c2821e`.
- Initial model file recorded in args: project-root `yolo11n.pt`; its embedded metadata says Ultralytics `8.2.100`, COCO config, 80 classes, and class 0 `person`. Its local SHA-256 is `0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1` (5,613,764 bytes). Exact official upstream file identity is unresolved; see `docs/CHECKPOINT_PROVENANCE.md`.

## Software and execution environment

| Detail | Evidence / value | Historical certainty |
|---|---|---|
| Ultralytics | 8.4.160 in checkpoint metadata and saved args | Recorded by checkpoint |
| Python | NOT SPECIFIED for training | No preserved training environment lock/log |
| PyTorch | NOT SPECIFIED for training | Current audit venv has 2.11.0+cu128; not proof of training-time version |
| CUDA/cuDNN/driver/GPU model | NOT SPECIFIED in training artifacts | `device: '0'` only identifies a CUDA ordinal, not hardware or driver |
| OS | Windows path syntax in saved args/metadata | Windows environment is indicated, exact OS build NOT SPECIFIED |
| Seed/determinism | `seed: 42`, `deterministic: true` | Recorded in args; this alone does not guarantee bitwise reproduction |
| Device/workers | `device: '0'`, `workers: 0` | Recorded in args |

Current audit environment (not necessarily the historical training environment): Python `3.12.7`, PyTorch `2.11.0+cu128`, TorchVision `0.26.0+cu128`, Ultralytics `8.4.160`, OpenCV Python API `4.11.0`, NumPy `1.26.4`, and `lap` `0.5.13`.

## Complete saved `args.yaml`

Machine-specific absolute paths are replaced with neutral placeholders; parameter names and values otherwise reproduce the saved `args.yaml`:

```yaml
task: detect
mode: train
model: <PROJECT_ROOT>/yolo11n.pt
data: <LOCAL_DATASET_EXPORT_ROOT>/student_classroom_behavior.v1i.yolov11/data.yaml
epochs: 20
time: null
patience: 100
batch: 4
imgsz: 960
save: true
save_period: -1
cache: false
device: '0'
workers: 0
project: runs\phase6
name: visionclass_960-2
exist_ok: false
pretrained: true
cls_remap: true
optimizer: auto
verbose: true
seed: 42
deterministic: true
single_cls: false
rect: false
cos_lr: false
close_mosaic: 10
resume: false
amp: true
fraction: 1.0
profile: false
freeze: null
multi_scale: 0.0
compile: false
channels_last: null
overlap_mask: true
mask_ratio: 4
dropout: 0.0
val: true
split: val
save_json: false
conf: null
iou: 0.7
max_det: 300
quantize: null
dnn: false
plots: true
nms: null
source: null
vid_stride: 1
stream_buffer: false
visualize: false
augment: false
agnostic_nms: false
classes: null
retina_masks: false
embed: null
show: false
save_frames: false
save_txt: false
save_conf: false
save_crop: false
show_labels: true
show_conf: true
show_boxes: true
line_width: null
format: torchscript
keras: false
optimize: false
dynamic: false
simplify: true
opset: null
workspace: null
lr0: 0.01
lrf: 0.01
momentum: 0.937
weight_decay: 0.0005
warmup_epochs: 3.0
warmup_momentum: 0.8
warmup_bias_lr: 0.1
distill_model: null
dis: 6.0
box: 7.5
cls: 0.5
cls_pw: 0.0
dfl: 1.5
pose: 12.0
kobj: 1.0
rle: 1.0
angle: 1.0
dlog: 1.0
dgrad: 0.5
dlam: 1.0
nbs: 64
hsv_h: 0.015
hsv_s: 0.7
hsv_v: 0.4
degrees: 0.0
translate: 0.1
scale: 0.5
shear: 0.0
perspective: 0.0
flipud: 0.0
fliplr: 0.5
bgr: 0.0
mosaic: 1.0
mixup: 0.0
cutmix: 0.0
copy_paste: 0.0
copy_paste_mode: flip
auto_augment: randaugment
erasing: 0.4
cfg: null
tracker: tracktrack.yaml
save_dir: <PROJECT_ROOT>/runs/detect/runs/phase6/visionclass_960-2
```

## Future snapshot capture

For future training, first create and freeze a complete dataset export, then generate its manifest before training. The script hashes every regular file (including images, labels, and YAML/metadata files), uses sorted relative paths, records byte sizes, and writes JSON only to the requested output location. It rejects output inside the dataset and, by default, inside the repository. It does not copy or embed file contents.

```powershell
python scripts/reproducibility/create_dataset_manifest.py `
  "<DATASET_SNAPSHOT_DIRECTORY>" `
  --output "$env:TEMP/VisionClass-evidence/student_classroom_behavior-vN.manifest.json"
```

Store that manifest in a controlled evidence location outside tracked source, record the dataset snapshot identifier and manifest SHA-256 in the training run log, and keep the export immutable. The manifest is useful for future provenance; it cannot reconstruct or prove the contents of this historical run.
