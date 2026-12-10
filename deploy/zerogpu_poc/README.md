# VisionClass ZeroGPU proof of concept

This is a separate Gradio adapter for the existing `src/behavior_history.py::process_video` pipeline. It reuses the project's person tracking, behavior association/cache, CSV history, annotation and analytics code. It does not modify or replace the Flask application.

**This POC has not been executed on a Hugging Face ZeroGPU Space. No supported video duration or ZeroGPU compatibility is claimed until the runtime test below succeeds.**

## What it does

1. Accepts one MP4, AVI, MOV or MKV upload.
2. Checks the file, decoder, first frame, resolution, upload size and known frame count before requesting a GPU allocation.
3. Copies the upload into a unique temporary job directory.
4. Runs the existing `process_video` function using YOLO11n person tracking and the VisionClass behavior checkpoint on explicit `cuda:0`.
5. Uses the existing analytics module to display student-frame behavior record counts and percentages.
6. Returns a validated annotated video with Gradio's download button enabled.

The initial safety caps are 100 MiB per upload, 300 decoded frames and 1920×1080 pixels per frame. These are resource guards for the POC, **not tested or supported clip-duration claims**. The decorated GPU call requests a 60-second maximum by default. Adjusting the request duration does not establish that a video size is supported.

## Model assets and configuration

The behavior and person checkpoints are not included in this repository. They must be provisioned separately:

- VisionClass behavior checkpoint: the exact `runs/detect/runs/phase6/visionclass_960-2/weights/best.pt` asset.
- Person checkpoint: `yolo11n.pt`.
- Tracker config: `config/bytetrack.yaml`.

Each checkpoint can be supplied as a local file path or downloaded from a Hugging Face **model** repository pinned to an immutable revision. The app does not substitute a different checkpoint when a configured path is missing.

Local path settings (paths can be absolute, or relative to the project root):

```text
VISIONCLASS_BEHAVIOR_MODEL
VISIONCLASS_PERSON_MODEL
```

Optional Hugging Face model repository settings, used only when the corresponding local default file is absent and no explicit path variable was supplied:

```text
VISIONCLASS_BEHAVIOR_MODEL_REPO
VISIONCLASS_BEHAVIOR_MODEL_FILENAME   # defaults to best.pt
VISIONCLASS_BEHAVIOR_MODEL_REVISION   # required immutable commit revision
VISIONCLASS_PERSON_MODEL_REPO
VISIONCLASS_PERSON_MODEL_FILENAME     # defaults to yolo11n.pt
VISIONCLASS_PERSON_MODEL_REVISION     # required immutable commit revision
HF_TOKEN                              # Space Secret for private model repositories
```

For local development the defaults are the project-relative VisionClass checkpoint and project-root `yolo11n.pt`. For an actual Space, configure paths or model repository IDs/revisions in Space variables. Store private access tokens as Space Secrets, never in source files. Model files download to the Hugging Face cache and are not copied into this Git repository.

Other optional resource settings:

| Variable | Default | Purpose |
|---|---:|---|
| `VISIONCLASS_POC_MAX_UPLOAD_BYTES` | `104857600` | Maximum upload payload in bytes. |
| `VISIONCLASS_POC_MAX_FRAMES` | `300` | Maximum decoded frames. |
| `VISIONCLASS_POC_MAX_PIXELS` | `2073600` | Maximum width × height. |
| `VISIONCLASS_POC_GPU_DURATION_SECONDS` | `60` | Requested `spaces.GPU` call duration; must be allowed by the current ZeroGPU tier. |
| `VISIONCLASS_POC_TEMP_RETENTION_SECONDS` | `600` | Expiry for output workspaces and Gradio cache cleanup interval. |

The copied source video and intermediate CSV files are deleted after processing. Gradio temporarily caches the original upload and returned output; the configured cache cleanup runs every 600 seconds and expires cache entries at that age. The annotated output also stays in its unique temporary workspace until its 600-second cleanup timer runs, allowing Gradio to stage its response first. Space storage is ephemeral. This is a short-lived POC retention policy, not a production data-retention guarantee.

## Dependencies

`requirements.txt` here is the local POC environment and is intentionally separate from the Flask root requirements. It pins the project CUDA 12.8 PyTorch/TorchVision pair, Ultralytics, OpenCV, NumPy, `lap`, Gradio 5.49.1, Spaces 0.53.0, and huggingface_hub 1.33.0. In this audit, both models loaded on the local RTX 3050 and the shared two-model pipeline processed the sample clip; `pip check` reported no broken requirements in this POC environment. Hugging Face currently documents Gradio 4+ and PyTorch versions from 2.8 through the latest supported release (the published list currently extends through 2.13.0); the Space's pinned Gradio 5.49.1 and Python 3.12.12 fall within the documented compatibility. This does not establish that this application builds or runs in ZeroGPU. `spaces==0.53.0` is for local use only: Hugging Face manages/pins `spaces` in ZeroGPU Space builds, so do not put it in the Space root requirements. The Space's exact Gradio version belongs in the root README metadata as `sdk_version: 5.49.1`, not in its root requirements. Recheck the live ZeroGPU documentation before each Space build because the supported platform versions can change.

For a separate Space repository, assemble the allowlisted layout in `deploy/huggingface_space/` by running `python deploy/huggingface_space/prepare_space.py --destination <new-empty-directory-outside-the-checkout>`. The script prints the exact files copied and refuses to overwrite a non-empty directory. The bundle keeps this adapter under `deploy/zerogpu_poc/app.py`; its Space-root `app.py` is a thin launcher, and the shared pipeline modules remain the single implementation. Review the bundle before transferring it to a Space repository. The generated root requirements file does not pin `torch`, `gradio`, `spaces`, or `huggingface_hub`: the current ZeroGPU Gradio runtime manages these, while `torchvision` and application libraries are included. The README metadata specifies Gradio 5.49.1 and Python 3.12.12. These settings follow current published configuration guidance, but do not establish that the VisionClass app works on ZeroGPU. The local nested requirements file remains for local POC setup only. Do not copy model weights into Git; configure approved model repository IDs and immutable revisions or provision accessible paths before launching.

Choose the Gradio SDK and Python 3.12.12 in the Space metadata, select ZeroGPU hardware in Space Settings, and add any private `HF_TOKEN` as a Space Secret. The app detects the Space using `HF_SPACE_ID` (or the legacy `SPACE_ID`) and binds to `0.0.0.0`; outside Spaces it binds to `127.0.0.1`. The Space should use the regular Gradio Spaces runtime; Flask is not part of this POC.

## Run locally

Keep the optional POC dependencies isolated from the Flask application's environment. From the project root, create/use the dedicated POC environment and install its pinned dependencies:

```powershell
py -3.12 -m venv deploy\zerogpu_poc\.venv
.\deploy\zerogpu_poc\.venv\Scripts\python.exe -m pip install -r deploy\zerogpu_poc\requirements.txt
$env:VISIONCLASS_BEHAVIOR_MODEL = (Resolve-Path 'runs\detect\runs\phase6\visionclass_960-2\weights\best.pt').Path
$env:VISIONCLASS_PERSON_MODEL = (Resolve-Path 'yolo11n.pt').Path
.\deploy\zerogpu_poc\.venv\Scripts\python.exe deploy\zerogpu_poc\app.py
```

If the dedicated environment already exists, do not recreate it; run its Python directly. Alternatively, set the model repository variables above. Local execution uses CUDA device 0 and `spaces.GPU` is expected to act as a no-op outside ZeroGPU. A local success does **not** establish ZeroGPU compatibility.

On Linux/macOS, activate a Python 3.12 CUDA-capable environment, install `deploy/zerogpu_poc/requirements.txt`, set the two model path variables, then run:

```sh
python deploy/zerogpu_poc/app.py
```

The source pipeline requires a working H.264 encoder. In the actual Space container, verify both FFmpeg and an encoder with:

```sh
command -v ffmpeg
ffmpeg -hide_banner -encoders 2>/dev/null | grep -E 'libx264|libopenh264'
```

The output analytics also reports the selected validated codec. `H.264 (libx264)` or `H.264 (libopenh264)` means the FFmpeg path was used; `H.264 (OpenCV avc1)` means the OpenCV fallback was used. If FFmpeg or a listed encoder is absent, add a Space-root `packages.txt` containing `ffmpeg`, rebuild, and repeat the check; the installed build must still expose `libx264` or `libopenh264`. A package install alone does not prove H.264 output works.

## Actual ZeroGPU validation procedure

Use a throwaway or separate Hugging Face Space so the local Flask runtime is untouched.

1. Build and review the allowlisted bundle with `deploy/huggingface_space/prepare_space.py`. Use its root README metadata and requirements in a clean Space build; select ZeroGPU hardware in Space settings. Do not include the local POC requirements file in the Space bundle.
2. Provision the exact VisionClass behavior checkpoint and `yolo11n.pt` from model repositories pinned to immutable commit revisions. If private, configure `HF_TOKEN` as a Space Secret. Confirm the logs do not expose token values.
3. Begin with a small valid video comfortably below the POC frame cap. Submit once and confirm the decorated callback reports a CUDA device, both model parameter checks pass on CUDA, the pipeline processes frames, and its H.264 output validation succeeds.
4. Confirm the annotated output plays and its download button returns a usable file. Compare displayed frame count and analytics with the generated output/history for that run.
5. Submit two different videos sequentially. Confirm tracker state is reset before and after each call, tracker IDs begin a fresh per-video sequence, and no detections/artifacts from the first run appear in the second. Repeat with one invalid/corrupt file and verify a clear rejection and temporary workspace cleanup.
6. Record startup/model-download time, GPU call duration, frames processed, upload size, output size, encoder used, and failures. Repeat with representative clips before changing the 300-frame cap or GPU call duration. Do not advertise a clip duration until these measurements establish a limit that fits the Space's current per-call rules and visitor quotas.

## Tracker isolation and ZeroGPU model placement

The POC attempts to load each model and place its parameters on CUDA during module startup, matching Hugging Face's recommended ZeroGPU model-placement pattern. If assets are unavailable at startup, it keeps the UI available and retries when a request arrives; this fallback is useful for local diagnostics, but a real Space should have its model paths or immutable Hub repository settings available at startup so the ZeroGPU module-level CUDA placement path can be exercised. It is not a claim that lazy loading will work or be efficient on ZeroGPU.

The shared pipeline calls `person_model.track(..., persist=True)`, which retains a tracker on the Ultralytics predictor. The adapter serializes inference, resets each attached tracker before and after a request, resets its video-path markers, and fails closed if the installed tracker does not expose `reset()`. This behavior must still be verified on the exact ZeroGPU Ultralytics runtime, including success, failure, and back-to-back requests.

## Known unverified points

- No actual Space build or ZeroGPU inference has succeeded yet.
- The availability of the required exact behavior checkpoint in an external model repository has not been established by this POC.
- CUDA emulation/model placement during Space startup, Ultralytics inference inside the decorated function, ByteTrack reset semantics, FFmpeg H.264 output, runtime duration and visitor quotas require real Space measurements.
- A local CUDA run is useful for debugging but cannot substitute for the actual ZeroGPU procedure above.
