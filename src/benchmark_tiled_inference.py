"""Compatibility shim for the relocated standalone VisionClass command."""

from importlib import import_module as _import_module
from pathlib import Path as _Path
import sys as _sys

_PROJECT_ROOT = str(_Path(__file__).resolve().parents[1])
if _PROJECT_ROOT not in _sys.path:
    _sys.path.insert(0, _PROJECT_ROOT)

if __name__ == "__main__":
    import runpy as _runpy
    _runpy.run_module("scripts.benchmarking.benchmark_tiled_inference", run_name="__main__")
else:
    _implementation = _import_module("scripts.benchmarking.benchmark_tiled_inference")
    # Re-export every non-dunder name explicitly from the implementation
    # namespace, including private helpers used by existing imports and tests.
    for _name, _value in vars(_implementation).items():
        if not (_name.startswith("__") and _name.endswith("__")):
            globals()[_name] = _value
