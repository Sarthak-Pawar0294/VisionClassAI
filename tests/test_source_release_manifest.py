import hashlib
import json
from pathlib import Path

import pytest

from scripts.release import prepare_source_release as release


def test_release_manifest_allowlist_excludes_assets_secrets_and_local_artifacts(tmp_path: Path) -> None:
    (tmp_path / "README.md").write_text("source readme", encoding="utf-8")
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "app.py").write_text("print('source')", encoding="utf-8")
    (tmp_path / "runs" / "weights").mkdir(parents=True)
    (tmp_path / "runs" / "weights" / "best.pt").write_bytes(b"model")
    (tmp_path / "datasets" / "train" / "images").mkdir(parents=True)
    (tmp_path / "datasets" / "train" / "images" / "frame.jpg").write_bytes(b"image")
    (tmp_path / "data" / "videos").mkdir(parents=True)
    (tmp_path / "data" / "videos" / "input.mp4").write_bytes(b"video")
    (tmp_path / "venv" / "Scripts").mkdir(parents=True)
    (tmp_path / "venv" / "Scripts" / "python.exe").write_bytes(b"env")
    (tmp_path / "scripts").mkdir()
    (tmp_path / "scripts" / "validate-agents.sh").write_text("internal workflow", encoding="utf-8")
    (tmp_path / "scripts" / "validate-all.sh").write_text("depends on excluded validators", encoding="utf-8")
    (tmp_path / "datasets" / "student_classroom_behavior").mkdir(parents=True)
    (tmp_path / "datasets" / "student_classroom_behavior" / "data.yaml").write_text("dataset config", encoding="utf-8")
    (tmp_path / "datasets" / "student_classroom_behavior" / "README.dataset.txt").write_text("dataset metadata", encoding="utf-8")
    (tmp_path / "THIRD_PARTY_NOTICES.md").write_text("preliminary local inventory", encoding="utf-8")
    (tmp_path / ".env").write_text("placeholder", encoding="utf-8")
    (tmp_path / "credentials.json").write_text("{}", encoding="utf-8")

    selected = {path.as_posix() for path in release.collect_source_files(tmp_path)}

    assert selected == {"README.md", "src/app.py"}
    assert "THIRD_PARTY_NOTICES.md" not in selected
    assert "scripts/validate-agents.sh" not in selected
    assert "scripts/validate-all.sh" not in selected
    for forbidden in (
        "runs/weights/best.pt",
        "datasets/train/images/frame.jpg",
        "data/videos/input.mp4",
        "venv/Scripts/python.exe",
        ".env",
        "credentials.json",
        "scripts/validate-all.ps1",
        "scripts/validate-all.sh",
    ):
        assert release.is_excluded_path(forbidden)


def test_built_candidate_manifest_hashes_only_allowlisted_source(tmp_path: Path) -> None:
    destination = tmp_path / "candidate"

    written = release.prepare_source_release(destination)

    expected_source = {path.as_posix() for path in release.collect_source_files()}
    actual = {path.relative_to(destination).as_posix() for path in written}
    assert actual == expected_source | {"SOURCE_RELEASE_MANIFEST.json"}
    assert "LICENSE" not in actual
    assert not any(release.is_excluded_path(path.relative_to(destination)) for path in destination.rglob("*"))

    manifest = json.loads((destination / "SOURCE_RELEASE_MANIFEST.json").read_text(encoding="utf-8"))
    assert manifest["candidate_status"] == "DRAFT_NOT_READY_FOR_PUBLIC_RELEASE"
    assert manifest["project_license"] == "NOT_DECLARED"
    assert manifest["separately_licensed_assets"][0]["notice_path"] == "src/static/fonts/OFL.txt"
    assert len(manifest["separately_licensed_assets"]) == 1
    assert manifest["third_party_dependency_notices"]["inventory_path"] is None
    assert manifest["third_party_dependency_notices"]["status"] == "NOT_INCLUDED_NO_FINAL_NOTICE_BUNDLE_AVAILABLE"
    assert {item["path"] for item in manifest["files"]} == expected_source
    for excluded in (
        "scripts/validate-all.ps1",
        "scripts/validate-all.sh",
        "datasets/student_classroom_behavior/data.yaml",
        "datasets/student_classroom_behavior/README.dataset.txt",
        "datasets/student_classroom_behavior/README.roboflow.txt",
    ):
        assert excluded not in expected_source
        assert not (destination / excluded).exists()
    assert "THIRD_PARTY_NOTICES.md" not in expected_source
    assert not (destination / "THIRD_PARTY_NOTICES.md").exists()
    for entry in manifest["files"]:
        source_file = destination / entry["path"]
        assert entry["sha256"] == hashlib.sha256(source_file.read_bytes()).hexdigest()


def test_source_release_refuses_nonempty_destination(tmp_path: Path) -> None:
    destination = tmp_path / "not-empty"
    destination.mkdir()
    sentinel = destination / "keep.txt"
    sentinel.write_text("preserve", encoding="utf-8")

    with pytest.raises(FileExistsError, match="new or empty directory"):
        release.prepare_source_release(destination)

    assert sentinel.read_text(encoding="utf-8") == "preserve"
