"""Create a deterministic SHA-256 manifest for a dataset snapshot."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
CHUNK_SIZE = 1024 * 1024


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(CHUNK_SIZE), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_manifest(dataset_root: Path) -> dict:
    """Hash every regular file under a dataset root, using relative paths only."""
    root = dataset_root.expanduser().resolve(strict=True)
    if not root.is_dir():
        raise NotADirectoryError(f"Dataset snapshot root is not a directory: {root}")

    files: list[dict[str, object]] = []
    total_bytes = 0
    for path in sorted(root.rglob("*"), key=lambda item: item.relative_to(root).as_posix()):
        if path.is_symlink():
            raise ValueError(f"Dataset snapshot contains a symlink; refusing an incomplete manifest: {path}")
        if not path.is_file():
            continue
        size = path.stat().st_size
        total_bytes += size
        files.append(
            {
                "path": path.relative_to(root).as_posix(),
                "size_bytes": size,
                "sha256": _sha256(path),
            }
        )

    return {
        "manifest_version": 1,
        "hash_algorithm": "sha256",
        "path_base": "dataset_root",
        "file_count": len(files),
        "total_size_bytes": total_bytes,
        "files": files,
    }


def write_manifest(
    dataset_root: Path,
    output: Path,
    *,
    allow_inside_repository: bool = False,
    overwrite: bool = False,
) -> Path:
    """Write the manifest outside the dataset and, by default, outside the repo."""
    root = dataset_root.expanduser().resolve(strict=True)
    destination = output.expanduser().resolve()
    if destination == root or root in destination.parents:
        raise ValueError("Manifest output must be outside the dataset snapshot directory.")
    if not allow_inside_repository and (
        destination == REPOSITORY_ROOT or REPOSITORY_ROOT in destination.parents
    ):
        raise ValueError(
            "Manifest output must be outside the repository. Pass --allow-inside-repository "
            "only when intentionally creating a tracked/in-repository artifact."
        )
    if destination.exists() and not overwrite:
        raise FileExistsError(f"Refusing to overwrite an existing manifest: {destination}")

    manifest = build_manifest(root)
    destination.parent.mkdir(parents=True, exist_ok=True)
    content = json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    fd, temporary_name = tempfile.mkstemp(prefix=f".{destination.name}.", dir=destination.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as stream:
            stream.write(content)
        Path(temporary_name).replace(destination)
    except Exception:
        Path(temporary_name).unlink(missing_ok=True)
        raise
    return destination


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset_root", type=Path, help="immutable dataset snapshot directory")
    parser.add_argument("--output", required=True, type=Path, help="manifest JSON output path")
    parser.add_argument(
        "--allow-inside-repository",
        action="store_true",
        help="explicitly allow output under the VisionClass repository",
    )
    parser.add_argument("--overwrite", action="store_true", help="replace an existing manifest")
    args = parser.parse_args()
    path = write_manifest(
        args.dataset_root,
        args.output,
        allow_inside_repository=args.allow_inside_repository,
        overwrite=args.overwrite,
    )
    manifest = json.loads(path.read_text(encoding="utf-8"))
    print(f"Wrote {manifest['file_count']} file hashes ({manifest['total_size_bytes']} bytes) to {path}")


if __name__ == "__main__":
    main()
