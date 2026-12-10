"""Tests for configuration helpers (no GPU required)."""

from pathlib import Path

import pytest

from src.config import (
    DEFAULT_BEHAVIOR_MODEL,
    PROJECT_ROOT,
    get_settings,
    require_checkpoint_file,
    resolve_device,
)


def test_project_root_has_expected_project_structure():
    assert PROJECT_ROOT.is_dir()
    assert (PROJECT_ROOT / "src" / "config.py").is_file()
    assert (PROJECT_ROOT / "README.md").is_file()
    assert (PROJECT_ROOT / "config" / "bytetrack.yaml").is_file()


def test_resolve_device_cpu():
    assert resolve_device("cpu") == "cpu"


def test_resolve_device_auto_returns_cpu_or_int():
    device = resolve_device("auto")
    assert device == "cpu" or isinstance(device, int)


def test_resolve_device_explicit_index():
    assert resolve_device("0") == 0
    assert resolve_device("1") == 1


def test_webcam_index_defaults_to_zero():
    settings = get_settings()
    assert settings.webcam_index == 0


def test_webcam_index_from_env(monkeypatch):
    monkeypatch.setenv("VISIONCLASS_WEBCAM_INDEX", "2")
    settings = get_settings()
    assert settings.webcam_index == 2


def test_dataset_yaml_defaults_to_canonical_dataset(monkeypatch):
    monkeypatch.delenv("VISIONCLASS_DATASET_YAML", raising=False)

    settings = get_settings()
    canonical_path = PROJECT_ROOT / "datasets" / "student_classroom_behavior" / "data.yaml"

    assert settings.dataset_yaml == canonical_path
    assert settings.dataset_yaml.is_absolute()
    assert settings.dataset_yaml == canonical_path.resolve()


def test_dataset_yaml_from_env(monkeypatch, tmp_path):
    dataset_yaml = tmp_path / "custom-data.yaml"
    monkeypatch.setenv("VISIONCLASS_DATASET_YAML", str(dataset_yaml))
    settings = get_settings()
    assert settings.dataset_yaml == dataset_yaml.resolve()


def test_behavior_model_default_resolves_without_local_weights(monkeypatch, tmp_path):
    import src.config as config

    monkeypatch.delenv("VISIONCLASS_BEHAVIOR_MODEL", raising=False)
    monkeypatch.setattr(config, "PROJECT_ROOT", tmp_path)

    intended = (tmp_path / config.DEFAULT_BEHAVIOR_MODEL).resolve()
    unrelated = tmp_path / "runs" / "new-experiment" / "weights" / "best.pt"
    unrelated.parent.mkdir(parents=True, exist_ok=True)
    unrelated.touch()
    settings = get_settings()

    assert settings.behavior_model == intended
    assert not settings.behavior_model.exists()
    assert settings.behavior_model != unrelated.resolve()


def test_explicit_behavior_model_overrides_environment_and_default(monkeypatch, tmp_path):
    """The explicit get_settings argument has highest path-selection priority."""
    env_model = tmp_path / "environment.pt"
    fake_model = tmp_path / "explicit.pt"
    monkeypatch.setenv("VISIONCLASS_BEHAVIOR_MODEL", str(env_model))

    settings = get_settings(behavior_model=fake_model)
    assert settings.behavior_model == fake_model.resolve()
    assert not settings.behavior_model.exists()


def test_env_behavior_model_overrides_default_without_weights(monkeypatch, tmp_path):
    """VISIONCLASS_BEHAVIOR_MODEL selects a path without requiring the asset."""
    fake_model = tmp_path / "env_best.pt"
    monkeypatch.setenv("VISIONCLASS_BEHAVIOR_MODEL", str(fake_model))
    settings = get_settings()
    assert settings.behavior_model == fake_model.resolve()
    assert not settings.behavior_model.exists()


def test_missing_behavior_checkpoint_fails_actionably_when_validated(tmp_path):
    settings = get_settings(behavior_model=tmp_path / "missing.pt")
    with pytest.raises(FileNotFoundError, match="VISIONCLASS_BEHAVIOR_MODEL.*existing .pt file"):
        require_checkpoint_file(settings.behavior_model)


def test_existing_behavior_checkpoint_passes_load_validation(tmp_path):
    checkpoint = tmp_path / "behavior.pt"
    checkpoint.write_bytes(b"test fixture")

    assert require_checkpoint_file(checkpoint) == checkpoint.resolve()


def test_behavior_model_default_is_independent_of_working_directory(monkeypatch, tmp_path):
    import src.config as config

    monkeypatch.delenv("VISIONCLASS_BEHAVIOR_MODEL", raising=False)
    monkeypatch.setattr(config, "PROJECT_ROOT", tmp_path)
    expected = (tmp_path / config.DEFAULT_BEHAVIOR_MODEL).resolve()
    other_cwd = tmp_path / "other"
    other_cwd.mkdir()
    monkeypatch.chdir(other_cwd)

    assert get_settings().behavior_model == expected
    assert not expected.exists()


def test_no_hardcoded_windows_paths_in_settings():
    """All default paths in Settings must resolve under PROJECT_ROOT.

    This verifies that no absolute Windows paths from a specific developer's
    machine are baked into config.py defaults — all paths are derived from the
    dynamically-computed PROJECT_ROOT.
    """
    import inspect
    import src.config as cfg_module

    # Read the raw source of config.py and verify no absolute user paths appear
    source = inspect.getsource(cfg_module)
    assert "C:\\\\Users\\\\" not in source, \
        "Absolute Windows path found in config.py source"
    windows_user_path_prefix = "C:/" + "Users" + "/"
    assert windows_user_path_prefix not in source, \
        "Absolute Windows path found in config.py source"

    # Also verify that all resolved default paths sit under PROJECT_ROOT
    settings = get_settings()
    root = settings.project_root
    path_fields = [
        settings.person_model,
        settings.pretrained_model,
        settings.video_path,
        settings.video_output,
        settings.tracking_output_video,
        settings.history_output_video,
        settings.history_csv,
        settings.summary_csv,
    ]
    for p in path_fields:
        try:
            p.relative_to(root)
        except ValueError:
            raise AssertionError(
                f"Default path is not under PROJECT_ROOT: {p}\n"
                f"PROJECT_ROOT: {root}"
            )


def test_inference_imgsz_default_is_960():
    """Verify that inference_imgsz is set to the validated 960 resolution."""
    settings = get_settings()
    assert settings.inference_imgsz == 960


def test_evaluation_imgsz_defaults_to_configured_inference_size():
    from src.evaluate_behavior import _resolve_evaluation_imgsz

    settings = get_settings()
    assert _resolve_evaluation_imgsz(None, settings.inference_imgsz) == 960


def test_evaluation_imgsz_explicit_override_is_preserved():
    from src.evaluate_behavior import _resolve_evaluation_imgsz

    settings = get_settings()
    assert _resolve_evaluation_imgsz(640, settings.inference_imgsz) == 640


def test_project_local_tracker_config():
    """Verify that the tracker defaults to the project-local config/bytetrack.yaml."""
    settings = get_settings()
    tracker_path = Path(settings.tracker)
    assert tracker_path.is_file(), f"Tracker config missing: {tracker_path}"
    assert tracker_path.parent.name == "config"
    assert tracker_path.name == "bytetrack.yaml"


def test_tracker_config_has_buffer_60():
    """Verify that the local tracker config specifies track_buffer: 60."""
    import yaml
    settings = get_settings()
    with open(settings.tracker, "r", encoding="utf-8") as f:
        tracker_cfg = yaml.safe_load(f)
    
    assert tracker_cfg.get("track_buffer") == 60, "track_buffer must be exactly 60"
    assert tracker_cfg.get("tracker_type") == "bytetrack"
