"""Read-only pre-demo checks for the local VisionClass Flask application.

The script loads local checkpoints for validation but does not run training,
write model files, or perform video inference. It creates the configured run
directory if needed and removes its uniquely named write-test file afterward.
"""

from __future__ import annotations

import argparse
import importlib
import importlib.metadata
import os
import platform
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

EXPECTED_BEHAVIOR_CLASSES = (
    "handrise",
    "read",
    "sleep",
    "stand",
    "using_electronic_devices",
    "write",
)
DEFAULT_BEHAVIOR_CHECKPOINT = Path(
    "runs/detect/runs/phase6/visionclass_960-2/weights/best.pt"
)
DEFAULT_PERSON_CHECKPOINT = Path("yolo11n.pt")
DEFAULT_TRACKER_CONFIG = Path("config/bytetrack.yaml")
DEFAULT_SAMPLE_VIDEO = Path("data/videos/classroom.mp4")

_counts = {"PASS": 0, "WARNING": 0, "FAIL": 0}


def report(status: str, label: str, detail: str) -> None:
    _counts[status] += 1
    print(f"{status:<7} {label}: {detail}")


def _configured_path(
    env_name: str,
    default: Path,
    *,
    env_relative_to_root: bool = False,
) -> Path:
    raw = os.environ.get(env_name)
    value = Path(raw).expanduser() if raw else default
    if not value.is_absolute() and (raw is None or env_relative_to_root):
        value = PROJECT_ROOT / value
    return value.resolve()


def _load_module(module_name: str, label: str):
    try:
        return importlib.import_module(module_name)
    except Exception as exc:
        report("FAIL", label, f"import failed ({type(exc).__name__}: {exc})")
        return None


def _check_packages() -> dict[str, object]:
    packages = {
        "torch": ("torch", "PyTorch"),
        "torchvision": ("torchvision", "TorchVision"),
        "ultralytics": ("ultralytics", "Ultralytics"),
        "Flask": ("flask", "Flask"),
        "lap": ("lap", "lap / ByteTrack assignment"),
        "PyYAML": ("yaml", "PyYAML"),
        "opencv-python": ("cv2", "OpenCV module"),
    }
    loaded: dict[str, object] = {}
    for distribution, (module_name, label) in packages.items():
        try:
            module = importlib.import_module(module_name)
            loaded[module_name] = module
            try:
                version = importlib.metadata.version(distribution)
            except importlib.metadata.PackageNotFoundError:
                if distribution == "opencv-python":
                    try:
                        version = importlib.metadata.version("opencv-contrib-python")
                        report(
                            "WARNING",
                            label,
                            f"cv2 imports from opencv-contrib-python {version}; requirements.txt declares opencv-python, so pip metadata is mismatched",
                        )
                        continue
                    except importlib.metadata.PackageNotFoundError:
                        report("FAIL", label, "module imported but no OpenCV wheel distribution is installed")
                        continue
                report("FAIL", label, "module imported but package version metadata is missing")
                continue
            report("PASS", label, f"version {version}; import succeeded")
        except Exception as exc:
            report("FAIL", label, f"import failed ({type(exc).__name__}: {exc})")
    return loaded


def _check_model(path: Path, label: str, yolo_class, *, expected_classes=None) -> None:
    if not path.is_file():
        report("FAIL", label, f"checkpoint not found: {path}")
        return
    try:
        model = yolo_class(str(path))
        report("PASS", label, f"checkpoint loaded: {path} ({path.stat().st_size:,} bytes)")
        names = model.names
        if isinstance(names, dict):
            ordered = tuple(str(names[index]).strip() for index in sorted(names))
            person_name = str(names.get(0, "")).strip().lower()
        else:
            ordered = tuple(str(name).strip() for name in names)
            person_name = ordered[0].lower() if ordered else ""
        if expected_classes is not None:
            if ordered == expected_classes:
                report("PASS", "Behavior class names", ", ".join(ordered))
            else:
                report(
                    "FAIL",
                    "Behavior class names",
                    f"expected {expected_classes}; checkpoint contains {ordered}",
                )
        elif person_name == "person":
            report("PASS", "Person model class", "class ID 0 is person")
        else:
            report("FAIL", "Person model class", f"class ID 0 is {person_name or 'missing'}, expected person")
    except Exception as exc:
        report("FAIL", label, f"checkpoint could not be loaded ({type(exc).__name__}: {exc})")


def _check_tracker(path: Path, yaml_module, ultralytics_version: str) -> None:
    if not path.is_file():
        report("FAIL", "ByteTrack configuration", f"file not found: {path}")
        return
    try:
        config = yaml_module.safe_load(path.read_text(encoding="utf-8"))
        required = {
            "tracker_type",
            "track_high_thresh",
            "track_low_thresh",
            "new_track_thresh",
            "track_buffer",
            "match_thresh",
            "fuse_score",
        }
        missing = sorted(required - set(config or {}))
        if not isinstance(config, dict) or missing or config.get("tracker_type") != "bytetrack":
            report(
                "FAIL",
                "ByteTrack configuration",
                f"invalid ByteTrack YAML; missing={missing}, tracker_type={getattr(config, 'get', lambda *_: None)('tracker_type')}",
            )
            return
        report(
            "PASS",
            "ByteTrack configuration",
            f"valid required fields in {path}; checked with installed Ultralytics {ultralytics_version}",
        )
    except Exception as exc:
        report("FAIL", "ByteTrack configuration", f"could not parse YAML ({type(exc).__name__}: {exc})")


def _check_ffmpeg() -> None:
    executable = shutil.which("ffmpeg")
    if not executable:
        report("WARNING", "FFmpeg H.264", "ffmpeg is not on PATH; OpenCV may still encode MP4, but fallback H.264 transcoding is unavailable")
        return
    try:
        result = subprocess.run(
            [executable, "-hide_banner", "-encoders"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        report("WARNING", "FFmpeg H.264", f"encoder query failed ({type(exc).__name__}: {exc})")
        return
    if result.returncode != 0:
        report("WARNING", "FFmpeg H.264", f"ffmpeg returned {result.returncode}: {result.stderr.strip()[:240]}")
        return
    encoders = [name for name in ("libx264", "libopenh264") if name in result.stdout]
    if encoders:
        report("PASS", "FFmpeg H.264", f"{executable}; encoder(s): {', '.join(encoders)}")
    else:
        report("WARNING", "FFmpeg H.264", f"{executable} is available but libx264/libopenh264 were not listed")


def _check_video(path: Path, cv2_module) -> None:
    if not path.is_file():
        report("FAIL", "Sample video", f"file not found: {path}")
        return
    capture = cv2_module.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            report("FAIL", "Sample video", f"OpenCV could not open {path}")
            return
        ok, frame = capture.read()
        if not ok or frame is None:
            report("FAIL", "Sample video", f"OpenCV opened but could not decode the first frame: {path}")
            return
        frames = int(capture.get(cv2_module.CAP_PROP_FRAME_COUNT))
        fps = float(capture.get(cv2_module.CAP_PROP_FPS))
        width = int(capture.get(cv2_module.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2_module.CAP_PROP_FRAME_HEIGHT))
        report(
            "PASS",
            "Sample video",
            f"first frame decoded: {path}; {width}x{height}, {frames} frames, {fps:.3f} FPS",
        )
    finally:
        capture.release()


def _check_writable_directory(path: Path, label: str) -> None:
    try:
        path.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(prefix=".visionclass-preflight-", dir=path, delete=False) as probe:
            probe_path = Path(probe.name)
            probe.write(b"write-check")
        probe_path.unlink()
        report("PASS", label, f"directory exists and write test passed: {path}")
    except OSError as exc:
        report("FAIL", label, f"cannot create/write in {path} ({type(exc).__name__}: {exc})")


def _check_flask(run_dir: Path) -> None:
    try:
        from src.web_app import LOOPBACK_HOST, create_app

        app = create_app({"TESTING": True, "RUNS_DIR": run_dir})
        health = app.test_client().get("/api/health")
        if (
            health.status_code == 200
            and health.get_json().get("host") == LOOPBACK_HOST
            and 1 <= app.config["APP_PORT"] <= 65535
            and app.config["DEBUG"] is False
        ):
            report(
                "PASS",
                "Flask configuration",
                f"health route OK; loopback host {LOOPBACK_HOST}; port {app.config['APP_PORT']}; debug disabled; upload cap {app.config['MAX_UPLOAD_BYTES']:,} bytes",
            )
        else:
            report("FAIL", "Flask configuration", f"unexpected local config or health response: HTTP {health.status_code}")
    except Exception as exc:
        report("FAIL", "Flask configuration", f"app import/configuration failed ({type(exc).__name__}: {exc})")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, help="sample video to decode (default: configured classroom sample)")
    args = parser.parse_args(argv)

    print(f"VisionClass pre-demo check · project: {PROJECT_ROOT}")
    version = platform.python_version()
    if sys.version_info[:2] == (3, 12):
        report("PASS", "Python", version)
    else:
        report("WARNING", "Python", f"{version}; project instructions target Python 3.12")

    loaded = _check_packages()
    torch_module = loaded.get("torch")
    ultralytics_version = "unknown"
    try:
        ultralytics_version = importlib.metadata.version("ultralytics")
    except importlib.metadata.PackageNotFoundError:
        pass

    if torch_module is not None:
        try:
            cuda_available = bool(torch_module.cuda.is_available())
            if cuda_available:
                device_name = torch_module.cuda.get_device_name(0)
                cuda_version = getattr(torch_module.version, "cuda", None) or "unknown CUDA build"
                report("PASS", "CUDA / NVIDIA GPU", f"{device_name}; PyTorch CUDA {cuda_version}")
            else:
                report("WARNING", "CUDA / NVIDIA GPU", f"CUDA unavailable; inference will use CPU (PyTorch CUDA build: {getattr(torch_module.version, 'cuda', None)})")
        except Exception as exc:
            report("FAIL", "CUDA / NVIDIA GPU", f"device check failed ({type(exc).__name__}: {exc})")

    root = PROJECT_ROOT
    behavior_path = _configured_path(
        "VISIONCLASS_BEHAVIOR_MODEL",
        DEFAULT_BEHAVIOR_CHECKPOINT,
        env_relative_to_root=True,
    )
    person_path = _configured_path(
        "VISIONCLASS_PERSON_MODEL", DEFAULT_PERSON_CHECKPOINT
    )
    tracker_path = _configured_path(
        "VISIONCLASS_TRACKER", DEFAULT_TRACKER_CONFIG
    )
    sample_path = (args.video or Path(os.environ.get("VISIONCLASS_VIDEO", root / DEFAULT_SAMPLE_VIDEO))).expanduser()
    if not sample_path.is_absolute():
        sample_path = root / sample_path
    sample_path = sample_path.resolve()
    run_dir = Path(os.environ.get("VISIONCLASS_RUNS_DIR", root / "data" / "visionclass_runs")).expanduser()
    if not run_dir.is_absolute():
        run_dir = root / run_dir
    run_dir = run_dir.resolve()

    ultralytics_module = loaded.get("ultralytics")
    if ultralytics_module is not None:
        _check_model(
            behavior_path,
            "Behavior checkpoint",
            ultralytics_module.YOLO,
            expected_classes=EXPECTED_BEHAVIOR_CLASSES,
        )
        _check_model(person_path, "Person checkpoint", ultralytics_module.YOLO)
    else:
        report("FAIL", "Checkpoint loadability", "cannot load checkpoints because Ultralytics is unavailable")

    yaml_module = loaded.get("yaml")
    if yaml_module is not None:
        _check_tracker(tracker_path, yaml_module, ultralytics_version)
    else:
        report("FAIL", "ByteTrack configuration", "cannot verify YAML because PyYAML is unavailable")

    _check_ffmpeg()
    cv2_module = loaded.get("cv2")
    if cv2_module is not None:
        _check_video(sample_path, cv2_module)
    else:
        report("FAIL", "Sample video", "cannot decode sample because OpenCV is unavailable")

    _check_writable_directory(run_dir, "Run output directory")
    _check_flask(run_dir)
    print(
        "Summary: "
        + ", ".join(f"{status} {count}" for status, count in _counts.items())
    )
    if _counts["FAIL"]:
        print("Pre-demo check failed. Resolve FAIL items before presenting.")
        return 1
    if _counts["WARNING"]:
        print("Pre-demo check passed with warnings. Review them before presenting.")
    else:
        print("Pre-demo check passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
