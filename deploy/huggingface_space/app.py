"""Hugging Face Space entrypoint for the existing VisionClass POC adapter."""

from __future__ import annotations

import sys
from pathlib import Path


for _candidate in Path(__file__).resolve().parents:
    if (_candidate / "src" / "behavior_history.py").is_file():
        PROJECT_ROOT = _candidate
        break
else:  # pragma: no cover - deployment packaging error
    raise RuntimeError(
        "VisionClass source modules are missing. Build this Space with "
        "deploy/huggingface_space/prepare_space.py and include its allowlisted files."
    )

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from deploy.zerogpu_poc.app import MAX_UPLOAD_BYTES, _server_host, demo  # noqa: E402


if __name__ == "__main__":
    demo.launch(
        server_name=_server_host(),
        share=False,
        max_file_size=MAX_UPLOAD_BYTES,
    )
