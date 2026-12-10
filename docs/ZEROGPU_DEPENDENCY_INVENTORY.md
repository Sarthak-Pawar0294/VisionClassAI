# ZeroGPU Space Dependency Inventory (Preliminary)

**Status:** planned dependency closure, not a final SBOM. The Space has not been built. This inventory reflects `deploy/huggingface_space/requirements.txt`, `packages.txt`, the actual Space entrypoint/import graph, current Hugging Face Space configuration guidance, and local POC package versions. Re-run after the Space build and record its exact image and package inventory before release.

## Actual entrypoint and imported application dependencies

The root Space `app.py` imports the Gradio adapter. The adapter imports `cv2`, `gradio`, `spaces`, `torch`, `huggingface_hub.hf_hub_download`, and `ultralytics.YOLO`, then imports the shared `src.behavior_history`, `src.association`, `src.analyze_behavior`, and `src.config` modules. The shared modules use OpenCV, Ultralytics/PyTorch, Python standard-library CSV/math/path/process APIs, and `lap` through Ultralytics ByteTrack. FFmpeg is invoked as an OS executable through `subprocess`; no Python `ffmpeg` module is used. Flask, pytest, MediaPipe, and the local POC `spaces` pin are not needed in the Space bundle.

## Space requirements selected for the next build

| Component | Space source/configuration | Planned version policy | Local evidence / reason |
|---|---|---|---|
| Python | `README.md` frontmatter | 3.12.12 | Matches the local POC Python 3.12 environment and current ZeroGPU supported Python guidance. |
| Gradio | `sdk_version` in `README.md` frontmatter | 5.49.1 | POC was tested locally with Gradio 5.49.1; the SDK metadata selects the Space version. Do not duplicate it in `requirements.txt`. |
| PyTorch | ZeroGPU platform image | Platform-managed; do not pin in Space requirements | Local POC used `2.11.0+cu128`. The current official ZeroGPU documentation lists supported releases from 2.8 through the latest, currently including 2.8.0, 2.9.1, 2.10.0, 2.11.0, 2.12.1, and 2.13.0; the future image's exact version remains unknown. Recheck this live list before building. |
| Spaces runtime package | ZeroGPU platform image | Platform-managed; do not pin | `spaces` is installed/controlled by Spaces. Local POC's `0.53.0` is not a future Space guarantee. |
| Hugging Face Hub | Gradio/Spaces platform image | Platform-managed; do not pin unless a build proves it necessary | Local POC used `1.33.0`; future Space version is unknown. |
| TorchVision | `requirements.txt` | Unpinned to resolve against the platform Torch minor | Local POC used `0.26.0+cu128` with Torch `2.11.0+cu128`. Current HF guidance recommends leaving this Torch sidecar unpinned when platform Torch is preinstalled. Verify the built pair. |
| Ultralytics | `requirements.txt` | `8.4.160` | Same version recorded in the Phase 6 checkpoint and used in the local POC. |
| OpenCV Python | `requirements.txt` | `opencv-python==4.11.0.86` | Explicitly required by the Space's `import cv2`; local POC had this distribution. Root venv instead has `opencv-contrib-python==4.11.0.86`, and `pip check` reports required `opencv-python` missing. |
| NumPy | `requirements.txt` | `1.26.4` | Local POC version; pin also avoids NumPy 2.x drift while retaining compatibility with the tested OpenCV/Ultralytics environment. |
| `lap` | `requirements.txt` | `0.5.13` | Local POC version; Ultralytics tracking dependency used by ByteTrack path. |
| FFmpeg executable | OS-level `packages.txt` | `ffmpeg` distro package; exact build unknown | Shared video processing uses FFmpeg through `subprocess` when an H.264 encoder is available. It is not a pip dependency. |

Hugging Face's current Spaces dependency guidance identifies `gradio` as platform-provided (selected with `sdk_version`) and supports adding application dependencies in root `requirements.txt`; common Debian packages such as FFmpeg are available, while `packages.txt` can request OS packages. The official [ZeroGPU documentation](https://huggingface.co/docs/hub/spaces-zerogpu) lists Gradio 4+, Python 3.12.12 or 3.10.13, and supported PyTorch versions from 2.8 through the latest (currently through 2.13.0). It also states that model CUDA placement should occur at module startup and that GPU work must be called inside `@spaces.GPU`. The app's metadata matches a documented Python/Gradio version, but its actual dependency resolution and inference remain unverified until the Space image is built and run. Review the live compatibility guidance before each build because these versions can change.

## Transitive and native dependency limits

- The repository has a local `THIRD_PARTY_NOTICES.md` audit snapshot, but the source-only candidate excludes it because it is preliminary and not a complete notice bundle. Its local package closures are planning evidence, not the resolved package closure of the future Space image.
- Pip may resolve different transitive versions against the platform's managed Gradio, Spaces, Torch, TorchVision, Python, and CUDA versions. No complete lock for those versions is available without building the image.
- The root development venv is not a clean match for the declared dependencies: it has `opencv-contrib-python` but not `opencv-python`. Do not combine both OpenCV wheels in the Space; the Space requirements choose `opencv-python` explicitly. Recheck `pip check`, `import cv2`, and `cv2.__version__` after the actual build.
- FFmpeg package version, build flags, linked libraries, encoder availability, and codec licence are unknown until image build. `packages.txt` requests only the executable. The app needs a usable H.264 path; inspect `ffmpeg -hide_banner -encoders` for `libx264` or `libopenh264`, then verify actual generated video. Do not infer encoder availability from apt installation success.
- PyTorch/TorchVision native CUDA components and platform base-image notices cannot be inventoried from the source requirements alone.

## Preliminary package inventory

The exact deployable Python package inventory available before an image build is therefore:

```text
ultralytics==8.4.160
opencv-python==4.11.0.86
numpy==1.26.4
lap==0.5.13
torchvision (resolved against platform Torch)
```

Platform-managed: Python/Gradio SDK, `gradio==5.49.1` via metadata, `spaces`, `huggingface_hub`, and the supported PyTorch/CUDA runtime. OS package: `ffmpeg`.

This is not a complete SBOM. After an actual Space build, capture `python -m pip list --format=json`, `python -m pip check`, the Python version, Torch/TorchVision/CUDA versions, the OS package version, FFmpeg build configuration and encoder list, and all wheel/OS-package licence notices. Record the Space image/build identifier and retain that report with the exact deployed source revision.
