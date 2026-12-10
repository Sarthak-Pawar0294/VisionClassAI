"""Assemble an allowlisted Hugging Face Space bundle without model/data files."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
from pathlib import Path


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
SPACE_FILES = (
    ("deploy/huggingface_space/README.md", "README.md"),
    ("deploy/huggingface_space/app.py", "app.py"),
    ("deploy/huggingface_space/requirements.txt", "requirements.txt"),
    ("deploy/huggingface_space/packages.txt", "packages.txt"),
    ("deploy/zerogpu_poc/app.py", "deploy/zerogpu_poc/app.py"),
    ("src/__init__.py", "src/__init__.py"),
    ("src/analyze_behavior.py", "src/analyze_behavior.py"),
    ("src/association.py", "src/association.py"),
    ("src/behavior_history.py", "src/behavior_history.py"),
    ("src/config.py", "src/config.py"),
    ("config/bytetrack.yaml", "config/bytetrack.yaml"),
)


def prepare_space(destination: Path) -> list[Path]:
    """Copy only the declared runtime files into a new or empty directory."""
    destination = destination.expanduser().resolve()
    if destination == REPOSITORY_ROOT or REPOSITORY_ROOT in destination.parents:
        raise ValueError("Choose a Space bundle destination outside the VisionClass repository.")

    missing = [source for source, _ in SPACE_FILES if not (REPOSITORY_ROOT / source).is_file()]
    if missing:
        raise FileNotFoundError("Required Space source files are missing: " + ", ".join(missing))

    if destination.exists() and (not destination.is_dir() or any(destination.iterdir())):
        raise FileExistsError(f"Space destination must be a new or empty directory: {destination}")
    destination.mkdir(parents=True, exist_ok=True)

    written: list[Path] = []
    bundle_files: list[dict[str, str]] = []
    for source, relative_target in SPACE_FILES:
        source_path = REPOSITORY_ROOT / source
        target_path = destination / relative_target
        target_path.parent.mkdir(parents=True, exist_ok=True)
        if target_path.exists():
            raise FileExistsError(f"Refusing to overwrite an existing Space file: {target_path}")
        shutil.copy2(source_path, target_path)
        written.append(target_path)

        digest = hashlib.sha256(target_path.read_bytes()).hexdigest()
        bundle_files.append({"path": relative_target, "sha256": digest})

    source_revision = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=REPOSITORY_ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    worktree_dirty = bool(
        subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=REPOSITORY_ROOT,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    )
    manifest_path = destination / "SOURCE_MANIFEST.json"
    manifest_path.write_text(
        json.dumps(
            {
                "manifest_version": 1,
                "source_repository_commit": source_revision,
                "source_worktree_dirty": worktree_dirty,
                "files": bundle_files,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    written.append(manifest_path)
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--destination",
        required=True,
        type=Path,
        help="new or empty bundle directory outside the VisionClass repository",
    )
    args = parser.parse_args()
    for path in prepare_space(args.destination):
        print(path)


if __name__ == "__main__":
    main()
