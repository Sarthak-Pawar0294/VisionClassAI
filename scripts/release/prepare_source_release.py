"""Build a local, allowlisted VisionClass source-only release candidate."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
from pathlib import Path


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]

# Only these source/configuration/documentation paths can enter the candidate.
# Model files, data, generated outputs, environments, and personal workflow
# directories are deliberately outside every include pattern.
INCLUDE_PATTERNS = (
    ".env.example",
    ".gitignore",
    ".github/workflows/tests.yml",
    "README.md",
    "VERSION",
    "pytest.ini",
    "requirements.txt",
    "requirements-mediapipe.txt",
    "detect_students.py",
    "feature_extraction.py",
    "features_test.py",
    "config/bytetrack.yaml",
    "datasets/tools/inspect_action_classes.py",
    "docs/ARCHITECTURE.md",
    "docs/CONFIGURATION.md",
    "docs/DEVELOPMENT.md",
    "docs/HOW_IT_WORKS.md",
    "docs/KNOWN_LIMITATIONS.md",
    "docs/CHECKPOINT_PROVENANCE.md",
    "docs/PHASE6_TRAINING_REPRODUCIBILITY.md",
    "docs/ZEROGPU_DEPENDENCY_INVENTORY.md",
    "scripts/**/*.py",
    "scripts/**/*.ps1",
    "scripts/**/*.sh",
    "src/**/*.py",
    "src/static/**/*",
    "src/templates/**/*",
    "tests/**/*.py",
    "deploy/huggingface_space/README.md",
    "deploy/huggingface_space/app.py",
    "deploy/huggingface_space/packages.txt",
    "deploy/huggingface_space/prepare_space.py",
    "deploy/huggingface_space/requirements.txt",
    "deploy/zerogpu_poc/README.md",
    "deploy/zerogpu_poc/app.py",
    "deploy/zerogpu_poc/requirements.txt",
    "THIRD_PARTY_NOTICES.md",
)

EXCLUDED_CATEGORIES = {
    "model checkpoints and weights": "Separate model assets are not part of a source-only release; provenance and redistribution rights remain unresolved.",
    "dataset files": "Dataset YAML, attribution metadata, image/label payloads, and archives are excluded pending rights and attribution review; the source utility remains included.",
    "training and evaluation outputs": "runs/, generated reports, metrics, logs, plots, caches, and local evaluation evidence are not source files.",
    "user media and generated artifacts": "Videos, CSV outputs, dashboards, contact sheets, and classroom annotation samples remain local.",
    "local environments and caches": "Virtual environments, Python caches, IDE state, and test caches are excluded.",
    "secrets and local configuration": "Only the secret-free .env.example is allowlisted; actual .env files and credential files cannot enter the candidate.",
    "personal development workflow": ".agent/, .agents/, .gemini/, .gsd/, adapters/, model_capabilities.yaml, and validators tied to those hidden workflows are excluded from the public app source package.",
    "broken development aggregators": "scripts/validate-all.ps1 and .sh depend on intentionally excluded GSD validators and are omitted rather than shipped broken.",
    "third-party notices limitations": "THIRD_PARTY_NOTICES.md is included as a preliminary local-environment inventory only; it is not a complete release notice bundle or final SBOM.",
    "internal release/audit records": "The owner-permission checklist, draft release plan, and repository audit reports are internal release-control records, not product source files.",
    "project license": "No LICENSE file exists. The candidate is marked NOT READY and this script does not create a license grant.",
}

FORBIDDEN_DIRECTORY_NAMES = {
    ".git",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    ".venv",
    "venv",
    "env",
    "__pycache__",
    ".agent",
    ".agents",
    ".gemini",
    ".gsd",
    "adapters",
    "runs",
    "data",
}
FORBIDDEN_SUFFIXES = {
    ".pt", ".pth", ".onnx", ".engine", ".safetensors", ".ckpt",
    ".mp4", ".avi", ".mov", ".mkv", ".webm",
    ".zip", ".7z", ".rar", ".tar", ".gz",
    ".pem", ".key", ".p12", ".pfx",
}
FORBIDDEN_FILENAMES = {"credentials.json", "secrets.json", "id_rsa", "id_ed25519"}
DEVELOPMENT_ONLY_FILES = {
    "scripts/validate-all.ps1",
    "scripts/validate-all.sh",
    "scripts/validate-agents.ps1",
    "scripts/validate-agents.sh",
    "scripts/validate-skills.ps1",
    "scripts/validate-skills.sh",
    "scripts/validate-templates.ps1",
    "scripts/validate-templates.sh",
    "scripts/validate-workflows.ps1",
    "scripts/validate-workflows.sh",
}


def is_excluded_path(relative_path: str | Path) -> bool:
    """Return true for files that must never be copied into a candidate."""
    path = Path(relative_path)
    parts = tuple(part.lower() for part in path.parts)
    name = path.name.lower()
    if path.as_posix().lower() in DEVELOPMENT_ONLY_FILES:
        return True
    if any(part in FORBIDDEN_DIRECTORY_NAMES for part in parts):
        return True
    if parts and parts[0] == "datasets" and any(
        part in {"train", "valid", "test", "images", "labels"} for part in parts[1:]
    ):
        return True
    if path.suffix.lower() in FORBIDDEN_SUFFIXES or name in FORBIDDEN_FILENAMES:
        return True
    if name.startswith(".env") and name != ".env.example":
        return True
    return False


def collect_source_files(repository_root: Path = REPOSITORY_ROOT) -> list[Path]:
    """Expand only explicit source allowlist patterns; never walk ignored trees."""
    root = repository_root.resolve()
    selected: set[Path] = set()
    for pattern in INCLUDE_PATTERNS:
        for path in root.glob(pattern):
            if not path.is_file():
                continue
            relative = path.relative_to(root)
            if is_excluded_path(relative):
                continue
            selected.add(relative)
    return sorted(selected, key=lambda path: path.as_posix().casefold())


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def prepare_source_release(destination: Path, repository_root: Path = REPOSITORY_ROOT) -> list[Path]:
    """Copy the allowlisted source to an external empty folder and add a manifest."""
    root = repository_root.resolve()
    target = destination.expanduser().resolve()
    if target == root or root in target.parents:
        raise ValueError("Choose a source-release destination outside the VisionClass repository.")
    if target.exists() and (not target.is_dir() or any(target.iterdir())):
        raise FileExistsError(f"Source-release destination must be a new or empty directory: {target}")

    files = collect_source_files(root)
    if not files:
        raise RuntimeError("The source release allowlist resolved to no files.")
    target.mkdir(parents=True, exist_ok=True)

    entries: list[dict[str, object]] = []
    written: list[Path] = []
    for relative in files:
        source = root / relative
        destination_file = target / relative
        destination_file.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination_file)
        entries.append(
            {
                "path": relative.as_posix(),
                "size_bytes": destination_file.stat().st_size,
                "sha256": _sha256(destination_file),
            }
        )
        written.append(destination_file)

    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=root, check=True, capture_output=True, text=True
    ).stdout.strip()
    dirty = bool(
        subprocess.run(
            ["git", "status", "--porcelain"], cwd=root, check=True, capture_output=True, text=True
        ).stdout.strip()
    )
    manifest = {
        "manifest_version": 1,
        "candidate_status": "DRAFT_NOT_READY_FOR_PUBLIC_RELEASE",
        "project_license": "NOT_DECLARED",
        "source_repository_commit": commit,
        "source_worktree_dirty": dirty,
        "separately_licensed_assets": [
            {
                "path": "src/static/fonts/*.woff2",
                "license": "SIL Open Font License 1.1",
                "notice_path": "src/static/fonts/OFL.txt",
            },
        ],
        "third_party_dependency_notices": {
            "inventory_path": "THIRD_PARTY_NOTICES.md",
            "status": "PRELIMINARY_LOCAL_INVENTORY_NOT_A_FINAL_SBOM_OR_NOTICE_BUNDLE",
        },
        "files": entries,
        "excluded_categories": EXCLUDED_CATEGORIES,
    }
    manifest_path = target / "SOURCE_RELEASE_MANIFEST.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    written.append(manifest_path)
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--destination", required=True, type=Path, help="external new or empty directory")
    args = parser.parse_args()
    for path in prepare_source_release(args.destination):
        print(path)


if __name__ == "__main__":
    main()
