---
title: VisionClass Classroom Behavior Demo
emoji: 🏫
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: 5.49.1
python_version: "3.12.12"
app_file: app.py
---

# VisionClass ZeroGPU demonstration

This Space packages the separate Gradio proof of concept and calls the existing VisionClass video pipeline. It does not replace the Flask application. **The adapter has been tested locally, but this Space has not been built or validated on Hugging Face ZeroGPU.** No supported video duration is claimed.

## Build the Space source tree

From the VisionClass repository root, use the allowlisted packager to assemble these deployment files into a new, empty directory outside the repository:

```powershell
python deploy/huggingface_space/prepare_space.py --destination C:/path/to/empty/visionclass-space
```

The packager refuses a non-empty destination and never copies model weights, datasets, local environments, run outputs, secrets, or generated data. Review its printed file list before using the resulting directory as a Space repository. The bundle includes the thin root `app.py`, this Space metadata, Space-specific dependencies, the existing adapter at `deploy/zerogpu_poc/app.py`, and only the shared runtime modules/configuration it imports.

## Model assets

The behavior checkpoint and `yolo11n.pt` are not included. Provide them separately only after the project owners have cleared redistribution and provenance. Configure either local file paths through `VISIONCLASS_BEHAVIOR_MODEL` and `VISIONCLASS_PERSON_MODEL`, or set the matching model repository, filename, and immutable 40-character revision variables documented in the adapter guide. Use Space Secrets for `HF_TOKEN` if a private model repository requires it. The existing Hugging Face model repository contains unusable zero-byte placeholders, so do not configure those placeholders as model assets.

Missing assets produce an inference error; the app does not substitute another checkpoint. The tracker configuration is included at `config/bytetrack.yaml`.

## Space build and hardware

The Space metadata selects Gradio 5.49.1 and Python 3.12.12. The runtime manages `gradio`, `spaces`, `huggingface_hub`, and a supported ZeroGPU PyTorch version. The requirements file pins the application packages observed in the local POC (`ultralytics`, `opencv-python`, `numpy`, and `lap`) and leaves `torchvision` unpinned so it resolves against the platform Torch minor. It deliberately does not pin `torch`, `gradio`, `spaces`, or `huggingface_hub`. This is a reasoned preliminary dependency set, not a validated image lock; build and inspect the actual Space before release. The local root `venv` has `opencv-contrib-python` instead of declared `opencv-python`, and `pip check` reports the declared distribution missing. The Space requirements explicitly request `opencv-python`; do not treat the root venv as proof of a clean Space dependency install. Select ZeroGPU in Space settings; metadata alone does not provision hardware.

`packages.txt` requests the OS-level FFmpeg executable used by `src/behavior_history.py` through `subprocess`. It is not a Python requirement. After the Space builds, check its logs for an H.264 encoder and run an actual inference to validate the encoded video. Installing FFmpeg does not guarantee that the build exposes `libx264` or `libopenh264`; record the package/build and encoder details from the actual image.

## Privacy, licence, and release state

Uploads and outputs are handled through temporary Gradio and job workspaces with cleanup as described in the adapter guide; this is not a production retention guarantee. Do not use sensitive classroom footage without the required permissions and safeguards.

All four team members' and faculty/institution's release permissions are owner-reported confirmations; written evidence and any conditions must be retained. Dataset and model redistribution rights remain unresolved. No project licence is declared in this Space metadata. Do not publish this Space until the rights checklist is resolved and the running version has the notices and corresponding-source access required for its eventual licence.

## Local and cloud verification

For local setup and the detailed ZeroGPU validation procedure, see the source repository's `deploy/zerogpu_poc/README.md`. Bundle generation includes `SOURCE_MANIFEST.json` with the VisionClass source Git commit, dirty-tree flag, and SHA-256 for each allowlisted source file. Before enabling a future Space, record the destination Space repository commit SHA and make the corresponding-source URL point to that exact immutable revision; confirm the manifest file hashes against it. A local RTX 3050 result does not establish ZeroGPU compatibility. Verify model placement, inference inside `@spaces.GPU`, tracker reset between requests, queue behavior, output playback/download, and real Space resource limits before describing the deployment as working.
