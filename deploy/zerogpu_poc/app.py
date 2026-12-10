"""Minimal Gradio adapter for the existing VisionClass video pipeline."""

from __future__ import annotations

import logging
import math
import os
import re
import shutil
import sys
import tempfile
import threading
import time
from dataclasses import replace
from pathlib import Path
from threading import Timer

# Support both running this file from the project checkout and placing it at
# the root of a separate Hugging Face Space repository.
for _candidate in Path(__file__).resolve().parents:
    if (_candidate / "src" / "behavior_history.py").is_file():
        PROJECT_ROOT = _candidate
        break
else:  # pragma: no cover - installation error, exercised when Space is mispacked
    raise RuntimeError(
        "VisionClass inference modules were not found. Include src/behavior_history.py, "
        "src/association.py, src/analyze_behavior.py, and src/config.py alongside this app."
    )

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cv2
import gradio as gr
import spaces
import torch
from huggingface_hub import hf_hub_download
from ultralytics import YOLO

from src import analyze_behavior
from src.behavior_history import process_video
from src.config import DEFAULT_BEHAVIOR_MODEL, SUMMARY_BEHAVIOR_COLUMNS, get_settings

LOGGER = logging.getLogger("visionclass.zerogpu_poc")
GPU_DEVICE = "cuda:0"
EXPECTED_BEHAVIORS = frozenset(
    {
        "handrise",
        "read",
        "sleep",
        "stand",
        "using_electronic_devices",
        "write",
    }
)


def _server_host() -> str:
    """Bind publicly in a Hugging Face Space, locally to loopback otherwise."""
    if os.environ.get("HF_SPACE_ID") or os.environ.get("SPACE_ID"):
        return "0.0.0.0"
    return "127.0.0.1"

def _positive_int_env(name: str, default: int) -> int:
    raw = os.environ.get(name)
    try:
        value = int(raw) if raw is not None else default
    except ValueError as exc:
        raise ValueError(f"{name} must be a positive integer.") from exc
    if value <= 0:
        raise ValueError(f"{name} must be a positive integer.")
    return value


MAX_UPLOAD_BYTES = _positive_int_env("VISIONCLASS_POC_MAX_UPLOAD_BYTES", 100 * 1024 * 1024)
MAX_VIDEO_FRAMES = _positive_int_env("VISIONCLASS_POC_MAX_FRAMES", 300)
MAX_VIDEO_PIXELS = _positive_int_env("VISIONCLASS_POC_MAX_PIXELS", 1920 * 1080)
GPU_DURATION_SECONDS = _positive_int_env("VISIONCLASS_POC_GPU_DURATION_SECONDS", 60)
TEMP_RETENTION_SECONDS = _positive_int_env("VISIONCLASS_POC_TEMP_RETENTION_SECONDS", 600)

TEMP_ROOT = Path(tempfile.gettempdir()) / "visionclass-zerogpu-poc"
TEMP_ROOT.mkdir(parents=True, exist_ok=True)
_MODEL_LOCK = threading.Lock()
_INFERENCE_LOCK = threading.Lock()
_PERSON_MODEL: YOLO | None = None
_BEHAVIOR_MODEL: YOLO | None = None


def _configured_asset(
    *,
    label: str,
    path_env: str,
    default_path: Path,
    repo_env: str,
    filename_env: str,
    revision_env: str,
    default_filename: str,
) -> Path:
    """Resolve a local checkpoint path or fetch an explicitly pinned Hub asset."""
    configured_path = os.environ.get(path_env)
    if configured_path:
        path = Path(configured_path).expanduser()
        if not path.is_absolute():
            path = PROJECT_ROOT / path
        path = path.resolve()
        if not path.is_file():
            raise FileNotFoundError(
                f"Configured {label} checkpoint does not exist: {path}. "
                f"Correct {path_env} or provision the checkpoint at that path."
            )
        return path

    default_path = default_path.resolve()
    if default_path.is_file():
        return default_path

    repo_id = os.environ.get(repo_env)
    if not repo_id:
        raise FileNotFoundError(
            f"{label} checkpoint is missing. Set {path_env} to an existing local .pt file, "
            f"or set {repo_env}, {filename_env}, and {revision_env} to a pinned Hugging Face model asset."
        )
    revision = os.environ.get(revision_env)
    if not revision or not re.fullmatch(r"[0-9a-fA-F]{40}", revision):
        raise ValueError(
            f"{revision_env} must be a 40-character commit SHA when downloading {label} from the Hub; "
            "use an immutable commit revision for this proof of concept."
        )
    filename = os.environ.get(filename_env, default_filename)
    try:
        return Path(
            hf_hub_download(
                repo_id=repo_id,
                filename=filename,
                revision=revision,
                repo_type="model",
            )
        ).resolve()
    except Exception as exc:
        raise RuntimeError(
            f"Could not download the configured {label} checkpoint from its Hugging Face model repository. "
            f"Check {repo_env}, {filename_env}, {revision_env}, and Space secret HF_TOKEN if the repository is private."
        ) from exc


def _make_settings():
    behavior_path = _configured_asset(
        label="VisionClass behavior",
        path_env="VISIONCLASS_BEHAVIOR_MODEL",
        default_path=PROJECT_ROOT / DEFAULT_BEHAVIOR_MODEL,
        repo_env="VISIONCLASS_BEHAVIOR_MODEL_REPO",
        filename_env="VISIONCLASS_BEHAVIOR_MODEL_FILENAME",
        revision_env="VISIONCLASS_BEHAVIOR_MODEL_REVISION",
        default_filename="best.pt",
    )
    person_path = _configured_asset(
        label="YOLO11n person",
        path_env="VISIONCLASS_PERSON_MODEL",
        default_path=PROJECT_ROOT / "yolo11n.pt",
        repo_env="VISIONCLASS_PERSON_MODEL_REPO",
        filename_env="VISIONCLASS_PERSON_MODEL_FILENAME",
        revision_env="VISIONCLASS_PERSON_MODEL_REVISION",
        default_filename="yolo11n.pt",
    )
    tracker_path = (PROJECT_ROOT / "config" / "bytetrack.yaml").resolve()
    if not tracker_path.is_file():
        raise FileNotFoundError(f"ByteTrack configuration is missing: {tracker_path}")

    settings = get_settings(device_spec="0", behavior_model=behavior_path)
    return replace(
        settings,
        behavior_model=behavior_path,
        person_model=person_path,
        tracker=str(tracker_path),
        device=0,
    )


def _assert_model_on_gpu(model: YOLO, label: str) -> None:
    inner_model = getattr(model, "model", None)
    parameters = iter(inner_model.parameters()) if inner_model is not None else iter(())
    parameter = next(parameters, None)
    if parameter is None:
        raise RuntimeError(f"{label} model has no PyTorch parameters to verify on CUDA.")
    if parameter.device.type != "cuda":
        raise RuntimeError(
            f"{label} model is on {parameter.device}, expected {GPU_DEVICE}. "
            "The ZeroGPU CUDA placement check failed."
        )


def _load_models(settings) -> tuple[YOLO, YOLO]:
    global _PERSON_MODEL, _BEHAVIOR_MODEL
    with _MODEL_LOCK:
        if _PERSON_MODEL is None or _BEHAVIOR_MODEL is None:
            if not torch.cuda.is_available():
                raise RuntimeError(
                    "CUDA is unavailable. On ZeroGPU, run this operation through the spaces.GPU function; "
                    "locally, use a CUDA-enabled PyTorch environment."
                )
            person_model = YOLO(str(settings.person_model), verbose=False)
            behavior_model = YOLO(str(settings.behavior_model), verbose=False)
            # Hugging Face recommends CUDA placement during module startup.
            person_model.to(GPU_DEVICE)
            behavior_model.to(GPU_DEVICE)
            _assert_model_on_gpu(person_model, "YOLO11n person")
            _assert_model_on_gpu(behavior_model, "VisionClass behavior")
            names = behavior_model.names
            class_names = tuple(names[index] for index in range(len(names)))
            if len(class_names) != len(EXPECTED_BEHAVIORS) or set(class_names) != EXPECTED_BEHAVIORS:
                raise RuntimeError(
                    "The configured behavior checkpoint classes are unexpected. "
                    f"Expected {EXPECTED_BEHAVIORS}; found {class_names}."
                )
            _PERSON_MODEL = person_model
            _BEHAVIOR_MODEL = behavior_model
        _assert_model_on_gpu(_PERSON_MODEL, "YOLO11n person")
        _assert_model_on_gpu(_BEHAVIOR_MODEL, "VisionClass behavior")
        return _PERSON_MODEL, _BEHAVIOR_MODEL


def _try_module_startup_preload() -> None:
    """Follow ZeroGPU's module-level CUDA placement guidance when assets exist."""
    try:
        settings = _make_settings()
        if torch.cuda.is_available():
            _load_models(settings)
            LOGGER.info("VisionClass POC checkpoints loaded and placed on CUDA during startup.")
    except Exception as exc:
        # Keep the UI available so a missing asset or unsupported local runtime
        # appears as an actionable inference error, not an import-time crash.
        LOGGER.warning("VisionClass POC model preload deferred: %s", exc)


def _reset_person_tracker(person_model: YOLO) -> None:
    """Clear ByteTrack state between requests; fail closed if the API changes."""
    predictor = getattr(person_model, "predictor", None)
    trackers = getattr(predictor, "trackers", None) if predictor is not None else None
    if trackers is None:
        return
    for tracker in trackers:
        reset = getattr(tracker, "reset", None)
        if not callable(reset):
            raise RuntimeError(
                "The installed Ultralytics tracker does not expose reset(); refusing to reuse "
                "person tracking state across videos. Verify tracker isolation for this version."
            )
        reset()
    if hasattr(predictor, "vid_path"):
        predictor.vid_path = [None] * len(trackers)


@spaces.GPU(duration=GPU_DURATION_SECONDS)
def _infer_video(
    input_path: str,
    history_path: str,
    summary_path: str,
    output_path: str,
    output_root: str,
    max_frames: int,
    max_pixels: int,
) -> tuple[dict, str]:
    """Run the existing pipeline on ZeroGPU and return runtime diagnostics."""
    if not torch.cuda.is_available():
        raise RuntimeError(
            "The decorated function did not receive CUDA. Confirm the Space is configured for ZeroGPU."
        )
    device_name = torch.cuda.get_device_name(0)
    settings = _make_settings()
    person_model, behavior_model = _load_models(settings)
    _reset_person_tracker(person_model)
    try:
        result = process_video(
            input_path,
            history_path,
            summary_path,
            output_path,
            settings=settings,
            person_model=person_model,
            behavior_model=behavior_model,
            output_root=output_root,
            # process_video checks the cap before attempting an EOF read.
            # The validator enforces max_frames; +1 lets exactly-cap-sized
            # videos reach EOF without changing the shared inference module.
            max_frames=max_frames + 1,
            max_pixels=max_pixels,
        )
        _assert_model_on_gpu(person_model, "YOLO11n person")
        _assert_model_on_gpu(behavior_model, "VisionClass behavior")
        output = result.get("output_video")
        if not isinstance(output, dict) or output.get("validated") is not True:
            raise RuntimeError("The inference pipeline did not validate its annotated video output.")
        return result, device_name
    finally:
        # process_video uses track(..., persist=True), so state belongs to the
        # model predictor and must be cleared even after an inference failure.
        _reset_person_tracker(person_model)


def _validate_video(path: Path) -> tuple[int | None, int, int]:
    if not path.is_file() or path.stat().st_size <= 0:
        raise ValueError("The uploaded video is empty or unavailable.")
    if path.stat().st_size > MAX_UPLOAD_BYTES:
        raise ValueError(f"Video exceeds the {MAX_UPLOAD_BYTES}-byte POC upload limit.")

    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            raise ValueError("OpenCV could not open this video. Try a valid MP4, AVI, MOV, or MKV file.")
        ok, frame = capture.read()
        if not ok or frame is None:
            raise ValueError("The video opened but no decodable frame was found.")
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if width <= 0 or height <= 0:
            raise ValueError("The video has invalid frame dimensions.")
        if width * height > MAX_VIDEO_PIXELS:
            raise ValueError(
                f"Video resolution exceeds the POC safety limit of {MAX_VIDEO_PIXELS} pixels per frame."
            )
        count_value = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        frame_count = count_value if count_value > 0 else None
        if frame_count is not None and frame_count > MAX_VIDEO_FRAMES:
            raise ValueError(
                f"Video has {frame_count} frames; the current POC safety cap is {MAX_VIDEO_FRAMES} frames."
            )
        return frame_count, width, height
    finally:
        capture.release()


def _remove_workspace(path: Path) -> None:
    try:
        root = TEMP_ROOT.resolve()
        resolved = path.resolve()
        if resolved.parent != root or not resolved.name.startswith("job-"):
            LOGGER.error("Refusing to remove an unexpected POC temporary path.")
            return
        shutil.rmtree(resolved, ignore_errors=True)
    except OSError:
        LOGGER.exception("Could not clean a VisionClass POC temporary directory.")


def _cleanup_stale_workspaces() -> None:
    now = time.time()
    for child in TEMP_ROOT.iterdir():
        try:
            if (
                child.is_dir()
                and child.name.startswith("job-")
                and now - child.stat().st_mtime > TEMP_RETENTION_SECONDS
            ):
                _remove_workspace(child)
        except OSError:
            LOGGER.exception("Could not inspect an old VisionClass POC temporary directory.")


def _analytics_markdown(rows: list[dict], result: dict, device_name: str) -> str:
    distribution = analyze_behavior.overall_distribution(rows)
    if rows:
        session = analyze_behavior.session_stats(rows)
        student_count = session["n_students"]
        duration = session["duration_seconds"]
    else:
        student_count = 0
        duration = 0.0

    counts = distribution["counts"]
    percentages = distribution["percentages"]
    lines = [
        "### POC run summary",
        f"- ZeroGPU device: `{device_name}`",
        f"- Validated output codec: `{result.get('output_video', {}).get('codec', 'unknown')}`",
        f"- Frames processed: {result['processed_frames']}",
        f"- Tracker IDs observed: {student_count}",
        f"- Recorded video duration: {duration:.2f} seconds",
        f"- Student-frame behavior records: {distribution['total_rows']} "
        "(includes cached labels)",
        "",
        "| Behavior | Student-frame records | Share |",
        "|---|---:|---:|",
    ]
    for behavior in SUMMARY_BEHAVIOR_COLUMNS:
        lines.append(
            f"| {behavior} | {counts.get(behavior, 0)} | {percentages.get(behavior, 0.0):.2f}% |"
        )
    lines.extend(
        [
            "",
            "Tracker IDs are local to this video and do not identify real people. "
            "Counts are records, not unique behavior events.",
        ]
    )
    return "\n".join(lines)


def run_demo(uploaded_video: str | Path | None) -> tuple[str | None, str]:
    """Validate an upload, run one isolated job, and return its output video."""
    if uploaded_video is None:
        raise gr.Error("Upload a short video first.")
    upload_path = Path(uploaded_video).expanduser().resolve()
    if upload_path.suffix.lower() not in {".mp4", ".avi", ".mov", ".mkv"}:
        raise gr.Error("Use an MP4, AVI, MOV, or MKV video.")
    if not upload_path.is_file():
        raise gr.Error("The uploaded video is no longer available. Upload it again.")
    if upload_path.stat().st_size > MAX_UPLOAD_BYTES:
        raise gr.Error(f"Video exceeds the {MAX_UPLOAD_BYTES}-byte POC upload limit.")

    # Validate checkpoint configuration before requesting a ZeroGPU allocation.
    try:
        _make_settings()
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        raise gr.Error(str(exc)) from exc

    _cleanup_stale_workspaces()
    workspace = Path(tempfile.mkdtemp(prefix="job-", dir=TEMP_ROOT)).resolve()
    if workspace.parent != TEMP_ROOT.resolve():
        _remove_workspace(workspace)
        raise gr.Error("Could not create an isolated temporary workspace.")

    copied_input = workspace / f"input{upload_path.suffix.lower()}"
    history_path = workspace / "behavior_history.csv"
    summary_path = workspace / "behavior_summary.csv"
    output_path = workspace / "annotated.mp4"

    try:
        shutil.copyfile(upload_path, copied_input)
        _validate_video(copied_input)

        # The UI queue and this lock both limit model use to one video at a time.
        with _INFERENCE_LOCK:
            result, device_name = _infer_video(
                str(copied_input),
                str(history_path),
                str(summary_path),
                str(output_path),
                str(workspace),
                MAX_VIDEO_FRAMES,
                MAX_VIDEO_PIXELS,
            )

        rows = analyze_behavior.load_history(history_path)
        analytics = _analytics_markdown(rows, result, device_name)
        if not output_path.is_file() or output_path.stat().st_size <= 0:
            raise RuntimeError("The annotated video output is missing or empty.")

        # The output path must outlive this callback so Gradio can copy it into
        # its download cache. Remove all input/CSV working artifacts now, then
        # expire the output workspace after the documented short retention.
        copied_input.unlink(missing_ok=True)
        history_path.unlink(missing_ok=True)
        summary_path.unlink(missing_ok=True)
        timer = Timer(TEMP_RETENTION_SECONDS, _remove_workspace, args=(workspace,))
        timer.daemon = True
        timer.start()
        return str(output_path), analytics
    except gr.Error:
        _remove_workspace(workspace)
        raise
    except Exception as exc:
        _remove_workspace(workspace)
        LOGGER.exception("VisionClass POC inference failed.")
        raise gr.Error(f"Video processing failed: {exc}") from exc


_try_module_startup_preload()

with gr.Blocks(
    title="VisionClass ZeroGPU POC",
    delete_cache=(TEMP_RETENTION_SECONDS, TEMP_RETENTION_SECONDS),
) as demo:
    gr.Markdown(
        "# VisionClass classroom behavior POC\n"
        "Upload a short clip to test the shared VisionClass detection, tracking, "
        "association, annotation, and analytics pipeline. This proof of concept "
        "temporarily caches uploads through Gradio and removes them through its "
        "configured cache cleanup. The app deletes its own source working copy after processing."
    )
    input_video = gr.Video(
        label="Classroom video",
        sources=["upload"],
        format="mp4",
        show_download_button=False,
    )
    submit = gr.Button("Analyze video", variant="primary")
    output_video = gr.Video(label="Annotated output", show_download_button=True)
    analytics_output = gr.Markdown(label="Behavior analytics")
    submit.click(
        run_demo,
        inputs=[input_video],
        outputs=[output_video, analytics_output],
        concurrency_limit=1,
        concurrency_id="visionclass-video-inference",
    )

demo.queue(default_concurrency_limit=1, max_size=2)


if __name__ == "__main__":
    demo.launch(
        server_name=_server_host(),
        share=False,
        max_file_size=MAX_UPLOAD_BYTES,
    )
