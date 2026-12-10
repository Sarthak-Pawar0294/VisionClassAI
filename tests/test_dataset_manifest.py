import hashlib
import json
from pathlib import Path

import pytest

from scripts.reproducibility import create_dataset_manifest as manifest_module


def test_dataset_manifest_records_sorted_relative_sha256_entries(tmp_path: Path) -> None:
    dataset = tmp_path / "snapshot"
    (dataset / "train" / "images").mkdir(parents=True)
    (dataset / "train" / "labels").mkdir(parents=True)
    (dataset / "train" / "images" / "frame2.jpg").write_bytes(b"frame-two")
    (dataset / "train" / "labels" / "frame2.txt").write_bytes(b"0 0.5 0.5 0.2 0.2\n")
    output = tmp_path / "outside" / "manifest.json"

    result = manifest_module.write_manifest(dataset, output)
    data = json.loads(result.read_text(encoding="utf-8"))

    assert data["hash_algorithm"] == "sha256"
    assert data["file_count"] == 2
    assert data["files"] == [
        {
            "path": "train/images/frame2.jpg",
            "size_bytes": len(b"frame-two"),
            "sha256": hashlib.sha256(b"frame-two").hexdigest(),
        },
        {
            "path": "train/labels/frame2.txt",
            "size_bytes": len(b"0 0.5 0.5 0.2 0.2\n"),
            "sha256": hashlib.sha256(b"0 0.5 0.5 0.2 0.2\n").hexdigest(),
        },
    ]
    assert str(dataset) not in result.read_text(encoding="utf-8")


def test_manifest_output_is_kept_outside_repo_and_dataset_by_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "repo"
    dataset = repo / "dataset"
    dataset.mkdir(parents=True)
    (dataset / "sample.txt").write_text("sample", encoding="utf-8")
    monkeypatch.setattr(manifest_module, "REPOSITORY_ROOT", repo)

    with pytest.raises(ValueError, match="outside the repository"):
        manifest_module.write_manifest(dataset, repo / "manifest.json")
    with pytest.raises(ValueError, match="outside the dataset"):
        manifest_module.write_manifest(dataset, dataset / "manifest.json")

    assert not (repo / "manifest.json").exists()
    explicit = manifest_module.write_manifest(
        dataset,
        repo / "manifest.json",
        allow_inside_repository=True,
    )
    assert json.loads(explicit.read_text(encoding="utf-8"))["file_count"] == 1


def test_manifest_refuses_to_overwrite_without_explicit_flag(tmp_path: Path) -> None:
    dataset = tmp_path / "snapshot"
    dataset.mkdir()
    output = tmp_path / "manifest.json"
    output.write_text("keep", encoding="utf-8")

    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        manifest_module.write_manifest(dataset, output)

    assert output.read_text(encoding="utf-8") == "keep"
