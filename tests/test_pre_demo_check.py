from pathlib import Path

from scripts.diagnostics import pre_demo_check


def test_default_checkpoint_paths_resolve_from_project_root_outside_repo(
    tmp_path, monkeypatch
):
    project_root = tmp_path / "project"
    caller_dir = tmp_path / "caller"
    project_root.mkdir()
    caller_dir.mkdir()
    monkeypatch.setattr(pre_demo_check, "PROJECT_ROOT", project_root)
    monkeypatch.chdir(caller_dir)
    monkeypatch.delenv("VISIONCLASS_PERSON_MODEL", raising=False)
    monkeypatch.delenv("VISIONCLASS_BEHAVIOR_MODEL", raising=False)

    behavior_path = pre_demo_check._configured_path(
        "VISIONCLASS_BEHAVIOR_MODEL",
        Path("runs/model/best.pt"),
        env_relative_to_root=True,
    )
    person_path = pre_demo_check._configured_path(
        "VISIONCLASS_PERSON_MODEL", Path("yolo11n.pt")
    )

    assert behavior_path == (project_root / "runs/model/best.pt").resolve()
    assert person_path == (project_root / "yolo11n.pt").resolve()


def test_configured_checkpoint_paths_follow_application_resolution_rules(
    tmp_path, monkeypatch
):
    project_root = tmp_path / "project"
    caller_dir = tmp_path / "caller"
    project_root.mkdir()
    caller_dir.mkdir()
    monkeypatch.setattr(pre_demo_check, "PROJECT_ROOT", project_root)
    monkeypatch.chdir(caller_dir)
    monkeypatch.setenv("VISIONCLASS_BEHAVIOR_MODEL", "weights/custom.pt")
    monkeypatch.setenv("VISIONCLASS_PERSON_MODEL", "weights/person.pt")

    behavior_path = pre_demo_check._configured_path(
        "VISIONCLASS_BEHAVIOR_MODEL",
        Path("runs/model/best.pt"),
        env_relative_to_root=True,
    )
    person_path = pre_demo_check._configured_path(
        "VISIONCLASS_PERSON_MODEL", Path("yolo11n.pt")
    )

    assert behavior_path == (project_root / "weights/custom.pt").resolve()
    assert person_path == (caller_dir / "weights/person.pt").resolve()
