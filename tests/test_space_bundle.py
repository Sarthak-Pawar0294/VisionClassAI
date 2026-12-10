import hashlib
import json
from pathlib import Path
import subprocess

import pytest

from deploy.huggingface_space.prepare_space import SPACE_FILES, prepare_space


def test_space_bundle_contains_only_allowlisted_source(tmp_path: Path) -> None:
    destination = tmp_path / "space-bundle"

    written = prepare_space(destination)

    expected = {target for _, target in SPACE_FILES}
    actual = {path.relative_to(destination).as_posix() for path in written}
    expected_with_manifest = expected | {"SOURCE_MANIFEST.json"}
    assert actual == expected_with_manifest
    bundled_files = {path.relative_to(destination).as_posix() for path in destination.rglob("*") if path.is_file()}
    assert bundled_files == expected_with_manifest
    forbidden_suffixes = {
        ".pt", ".onnx", ".engine", ".safetensors", ".mp4", ".avi", ".mov", ".mkv",
        ".zip", ".tar", ".gz", ".7z", ".key", ".pem",
    }
    assert not any(path.suffix.lower() in forbidden_suffixes for path in destination.rglob("*"))
    assert not any(
        path.name.lower().startswith(".env") or path.name.lower() in {"credentials.json", "secrets.json"}
        for path in destination.rglob("*")
    )
    assert not any(path.name.lower() in {"datasets", "runs", "venv", ".venv", ".git"} for path in destination.rglob("*"))
    assert "deploy/zerogpu_poc/app.py" in actual
    assert "src/behavior_history.py" in actual
    assert "config/bytetrack.yaml" in actual

    manifest = json.loads((destination / "SOURCE_MANIFEST.json").read_text(encoding="utf-8"))
    expected_revision = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=Path(__file__).resolve().parents[1],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    assert manifest["source_repository_commit"] == expected_revision
    assert {item["path"] for item in manifest["files"]} == expected
    for item in manifest["files"]:
        assert item["sha256"] == hashlib.sha256((destination / item["path"]).read_bytes()).hexdigest()


def test_space_bundle_refuses_to_overwrite_nonempty_destination(tmp_path: Path) -> None:
    destination = tmp_path / "existing"
    destination.mkdir()
    existing = destination / "keep.txt"
    existing.write_text("preserve", encoding="utf-8")

    with pytest.raises(FileExistsError, match="new or empty directory"):
        prepare_space(destination)

    assert existing.read_text(encoding="utf-8") == "preserve"


def test_space_metadata_and_platform_managed_dependencies_are_consistent() -> None:
    deployment_dir = Path(__file__).resolve().parents[1] / "deploy" / "huggingface_space"
    readme = (deployment_dir / "README.md").read_text(encoding="utf-8")
    requirements = (deployment_dir / "requirements.txt").read_text(encoding="utf-8")

    frontmatter = readme.split("---", maxsplit=2)[1]
    assert "sdk: gradio" in frontmatter
    assert 'sdk_version: 5.49.1' in frontmatter
    assert 'python_version: "3.12.12"' in frontmatter
    assert "license:" not in frontmatter
    requirement_names = {
        line.split("==", maxsplit=1)[0].strip().lower()
        for line in requirements.splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    }
    assert requirement_names.isdisjoint({"torch", "gradio", "spaces", "huggingface_hub"})
    requirement_lines = {line.strip() for line in requirements.splitlines() if line.strip()}
    assert "ultralytics==8.4.160" in requirement_lines
    assert "opencv-python==4.11.0.86" in requirement_lines
    assert "numpy==1.26.4" in requirement_lines
    assert "lap==0.5.13" in requirement_lines
    assert "torchvision" in requirement_lines
    assert "torchvision==0.26.0" not in requirement_lines
    assert "ffmpeg" not in requirement_names
    packages = (deployment_dir / "packages.txt").read_text(encoding="utf-8").splitlines()
    assert "ffmpeg" in {line.strip() for line in packages if line.strip() and not line.lstrip().startswith("#")}
