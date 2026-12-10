# VisionClass Third-Party Notices Inventory (Audit Snapshot)

**Prepared:** 2026-12-09. **Status:** preliminary inventory for review, not a project licence declaration, complete release SBOM, or legal conclusion. This file does not replace any upstream licence or notice text.

## Scope and limitations

- The dependency snapshots below traverse installed distribution metadata from the existing `venv` (local Flask profile) and `deploy/zerogpu_poc/.venv` (local Gradio POC profile), starting from the declared direct runtime/test requirements. Versions describe those local environments only; requirements do not lock all transitive dependencies.
- The eventual Hugging Face ZeroGPU image has not been built. Its platform-managed PyTorch, Gradio, Spaces, Hugging Face Hub, OS packages and transitive resolutions are not established by these local snapshots.
- The root `venv` does not contain the declared `opencv-python==4.11.0.86`; it has `opencv-contrib-python==4.11.0.86` instead. `pip check` reports that installed Ultralytics requires missing `opencv-python`. The POC venv contains the declared `opencv-python` package. Do not treat the root venv as a clean installation of `requirements.txt`.
- Package licence values are distribution metadata declarations/classifiers linked to the release record, not an independent review of each source licence or every bundled binary. Preserve and inspect the exact wheel/sdist licence files and notices before redistribution.
- Native and bundled components require separate review. In particular, PyTorch wheels declare multiple bundled-component licences; NumPy wheels may bundle BLAS/GCC runtime components; OpenCV and FFmpeg/codec build details are artifact/platform dependent.

## Declared direct dependencies

| Component | Declared version/profile | Observed local version | Licence evidence / note |
|---|---|---|---|
| Ultralytics | `ultralytics==8.4.160` (root, local POC, Space) | `8.4.160` in both | AGPL-3.0 per package metadata and [Ultralytics YOLO11 licence guidance](https://docs.ultralytics.com/models/yolo11/).
| PyTorch | Root `2.11.0+cu128`; local POC `2.11.0+cu128`; ZeroGPU platform manages a supported version | `2.11.0+cu128` locally | Main PyTorch project is BSD-3-Clause; distribution declares additional licenses for bundled components. See [PyTorch package metadata](https://github.com/pytorch/pytorch/blob/main/pyproject.toml) and preserve the exact wheel notices.
| TorchVision | `0.26.0+cu128` local; Space leaves `torchvision` unpinned to resolve against ZeroGPU's platform Torch minor | `0.26.0+cu128` locally | BSD-family per installed metadata/upstream package. Verify the resolved wheel and preserve its exact licence files in the built Space inventory.
| TorchAudio | Root requirements only: `2.11.0+cu128` | `2.11.0+cu128` in root venv; absent from POC requirements | BSD-family per PyTorch Audio package metadata. Not imported by the VisionClass runtime paths reviewed; retain only if needed by the chosen build.
| OpenCV Python | Root/local POC `opencv-python==4.11.0.86`; Space `opencv-python==4.11.0.86` | POC `4.11.0.86`; root has `opencv-contrib-python==4.11.0.86` instead | Apache-2.0 for OpenCV 4.5+ per [OpenCV licence page](https://opencv.org/license/). The exact wheel and included codec notices still need review.
| NumPy | `numpy==1.26.4` in root, local POC, Space | `1.26.4` | BSD-3-Clause project licence; compiled wheels carry additional platform-specific bundled-library licences. See [NumPy licence and wheel notes](https://numpy.org/doc/stable/license.html).
| `lap` | `lap==0.5.13` | `0.5.13` in both | BSD-2-Clause; [PyPI release metadata](https://pypi.org/project/lap/0.5.13/) links the release and licence declaration.
| Flask | `Flask==3.1.3` (root application only) | `3.1.3` in root venv | BSD-3-Clause per [Flask licence](https://flask.palletsprojects.com/en/stable/license/).
| Gradio | `gradio==5.49.1` (local POC); Space metadata `sdk_version: 5.49.1` | `5.49.1` in POC venv | Apache-2.0 per [Gradio package metadata](https://github.com/gradio-app/gradio/blob/main/pyproject.toml). Space build not tested.
| Hugging Face Spaces package | `spaces==0.53.0` (local POC only; omitted from Space requirements) | `0.53.0` in POC venv | Apache-2.0 per [PyPI release metadata](https://pypi.org/project/spaces/0.53.0/); platform-managed version in a Space is not yet recorded.
| Hugging Face Hub client | `huggingface_hub==1.33.0` (local POC only; platform-managed in Space) | `1.33.0` in POC venv | Apache-2.0 per [PyPI release metadata](https://pypi.org/project/huggingface-hub/1.33.0/).
| pytest | Root development/test requirement `pytest>=8.0` | `9.1.1` in root venv | Test-only dependency; release packaging should not include it unless tests are shipped/run in the image.
| MediaPipe | Optional separate tool: `mediapipe==0.10.21` in `requirements-mediapipe.txt` | Not in the audited root or POC dependency profiles | Apache-2.0 per [MediaPipe upstream](https://github.com/google-ai-edge/mediapipe/blob/master/LICENSE). It has its own separate OpenCV environment and is not part of the ZeroGPU POC bundle.
| FFmpeg | `ffmpeg` in `deploy/huggingface_space/packages.txt` (OS package; unpinned) | No Space OS build exists | Exact Debian package build and enabled encoders are unknown. Record package version, build configuration, and encoder licences from the actual Space image before distributing the runtime.
| IBM Plex font files | Tracked WOFF2 assets in `src/static/fonts/` | Included in repository | SIL Open Font License 1.1; keep `src/static/fonts/OFL.txt` and do not relicense the font files under the project licence. See [IBM Plex licence](https://github.com/IBM/plex/blob/master/LICENSE.txt).

## Installed direct/transitive package snapshots

The following table is the resolved dependency closure in each local environment. “Declared licence” comes from installed distribution metadata (SPDX expression, licence classifier, or short `License` field). A missing/opaque value must be checked against the corresponding source distribution or wheel; it is not permission to omit that component.

| Distribution | Root Flask venv version | POC venv version | Declared licence metadata | Release record evidence |
|---|---:|---:|---|---|
| `aiofiles` | `—` | `24.1.0` | Apache Software License | [local Gradio POC environment metadata](https://pypi.org/project/aiofiles/24.1.0/) |
| `annotated-doc` | `—` | `0.0.7` | MIT | [local Gradio POC environment metadata](https://pypi.org/project/annotated-doc/0.0.7/) |
| `annotated-types` | `—` | `0.8.0` | MIT | [local Gradio POC environment metadata](https://pypi.org/project/annotated-types/0.8.0/) |
| `anyio` | `4.15.1` | `4.16.0` | MIT | [local Flask environment metadata](https://pypi.org/project/anyio/4.15.1/), [local Gradio POC environment metadata](https://pypi.org/project/anyio/4.16.0/) |
| `blinker` | `1.9.0` | `—` | MIT License | [local Flask environment metadata](https://pypi.org/project/blinker/1.9.0/) |
| `brotli` | `—` | `1.2.1` | MIT | [local Gradio POC environment metadata](https://pypi.org/project/brotli/1.2.1/) |
| `certifi` | `2026.7.22` | `2026.11.20` | Mozilla Public License 2.0 (MPL 2.0) | [local Flask environment metadata](https://pypi.org/project/certifi/2026.7.22/), [local Gradio POC environment metadata](https://pypi.org/project/certifi/2026.11.20/) |
| `charset-normalizer` | `3.5.1` | `3.5.3` | MIT | [local Flask environment metadata](https://pypi.org/project/charset-normalizer/3.5.1/), [local Gradio POC environment metadata](https://pypi.org/project/charset-normalizer/3.5.3/) |
| `click` | `8.5.0` | `8.5.1` | BSD-3-Clause | [local Flask environment metadata](https://pypi.org/project/click/8.5.0/), [local Gradio POC environment metadata](https://pypi.org/project/click/8.5.1/) |
| `cloudpickle` | `3.1.2` | `3.1.3` | BSD License; BSD-3-Clause | [local Flask environment metadata](https://pypi.org/project/cloudpickle/3.1.2/), [local Gradio POC environment metadata](https://pypi.org/project/cloudpickle/3.1.3/) |
| `colorama` | `0.4.6` | `0.4.6` | BSD License | [local Flask environment metadata](https://pypi.org/project/colorama/0.4.6/), [local Gradio POC environment metadata](https://pypi.org/project/colorama/0.4.6/) |
| `contourpy` | `1.3.3` | `1.3.3` | BSD License | [local Flask environment metadata](https://pypi.org/project/contourpy/1.3.3/), [local Gradio POC environment metadata](https://pypi.org/project/contourpy/1.3.3/) |
| `cycler` | `0.12.1` | `0.12.1` | BSD License | [local Flask environment metadata](https://pypi.org/project/cycler/0.12.1/), [local Gradio POC environment metadata](https://pypi.org/project/cycler/0.12.1/) |
| `fastapi` | `—` | `0.163.2` | MIT | [local Gradio POC environment metadata](https://pypi.org/project/fastapi/0.163.2/) |
| `ffmpy` | `—` | `1.0.0` | MIT | [local Gradio POC environment metadata](https://pypi.org/project/ffmpy/1.0.0/) |
| `filelock` | `4.0.1` | `4.4.1` | MIT | [local Flask environment metadata](https://pypi.org/project/filelock/4.0.1/), [local Gradio POC environment metadata](https://pypi.org/project/filelock/4.4.1/) |
| `Flask` | `3.1.3` | `—` | BSD-3-Clause | [local Flask environment metadata](https://pypi.org/project/Flask/3.1.3/) |
| `fonttools` | `4.65.0` | `4.69.1` | MIT | [local Flask environment metadata](https://pypi.org/project/fonttools/4.65.0/), [local Gradio POC environment metadata](https://pypi.org/project/fonttools/4.69.1/) |
| `fsspec` | `2026.9.0` | `2026.9.0` | BSD-3-Clause | [local Flask environment metadata](https://pypi.org/project/fsspec/2026.9.0/), [local Gradio POC environment metadata](https://pypi.org/project/fsspec/2026.9.0/) |
| `gradio` | `—` | `5.49.1` | Apache-2.0 | [local Gradio POC environment metadata](https://pypi.org/project/gradio/5.49.1/) |
| `gradio_client` | `—` | `1.13.3` | Apache-2.0 | [local Gradio POC environment metadata](https://pypi.org/project/gradio_client/1.13.3/) |
| `groovy` | `—` | `0.1.2` | MIT License | [local Gradio POC environment metadata](https://pypi.org/project/groovy/0.1.2/) |
| `h11` | `0.16.0` | `0.16.0` | MIT License | [local Flask environment metadata](https://pypi.org/project/h11/0.16.0/), [local Gradio POC environment metadata](https://pypi.org/project/h11/0.16.0/) |
| `hf-xet` | `—` | `1.8.2` | Apache-2.0 | [local Gradio POC environment metadata](https://pypi.org/project/hf-xet/1.8.2/) |
| `httpcore` | `1.0.9` | `1.0.9` | BSD-3-Clause | [local Flask environment metadata](https://pypi.org/project/httpcore/1.0.9/), [local Gradio POC environment metadata](https://pypi.org/project/httpcore/1.0.9/) |
| `httpx` | `0.28.1` | `0.29.0` | BSD License; BSD-3-Clause | [local Flask environment metadata](https://pypi.org/project/httpx/0.28.1/), [local Gradio POC environment metadata](https://pypi.org/project/httpx/0.29.0/) |
| `huggingface_hub` | `—` | `1.33.0` | Apache Software License | [local Gradio POC environment metadata](https://pypi.org/project/huggingface_hub/1.33.0/) |
| `idna` | `3.20` | `3.21` | BSD-3-Clause | [local Flask environment metadata](https://pypi.org/project/idna/3.20/), [local Gradio POC environment metadata](https://pypi.org/project/idna/3.21/) |
| `iniconfig` | `2.3.0` | `—` | MIT | [local Flask environment metadata](https://pypi.org/project/iniconfig/2.3.0/) |
| `itsdangerous` | `2.2.0` | `—` | BSD License | [local Flask environment metadata](https://pypi.org/project/itsdangerous/2.2.0/) |
| `Jinja2` | `3.1.6` | `3.1.6` | BSD License | [local Flask environment metadata](https://pypi.org/project/Jinja2/3.1.6/), [local Gradio POC environment metadata](https://pypi.org/project/Jinja2/3.1.6/) |
| `kiwisolver` | `1.5.1` | `1.5.1` | BSD License | [local Flask environment metadata](https://pypi.org/project/kiwisolver/1.5.1/), [local Gradio POC environment metadata](https://pypi.org/project/kiwisolver/1.5.1/) |
| `lap` | `0.5.13` | `0.5.13` | BSD-2-Clause | [local Flask environment metadata](https://pypi.org/project/lap/0.5.13/), [local Gradio POC environment metadata](https://pypi.org/project/lap/0.5.13/) |
| `markdown-it-py` | `—` | `4.3.0` | MIT License | [local Gradio POC environment metadata](https://pypi.org/project/markdown-it-py/4.3.0/) |
| `MarkupSafe` | `3.0.3` | `3.0.4` | BSD-3-Clause | [local Flask environment metadata](https://pypi.org/project/MarkupSafe/3.0.3/), [local Gradio POC environment metadata](https://pypi.org/project/MarkupSafe/3.0.4/) |
| `matplotlib` | `3.11.2` | `3.11.2` | Python Software Foundation License | [local Flask environment metadata](https://pypi.org/project/matplotlib/3.11.2/), [local Gradio POC environment metadata](https://pypi.org/project/matplotlib/3.11.2/) |
| `mdurl` | `—` | `0.1.2` | MIT License | [local Gradio POC environment metadata](https://pypi.org/project/mdurl/0.1.2/) |
| `mpmath` | `1.3.0` | `1.3.0` | BSD License | [local Flask environment metadata](https://pypi.org/project/mpmath/1.3.0/), [local Gradio POC environment metadata](https://pypi.org/project/mpmath/1.3.0/) |
| `networkx` | `3.7` | `3.7` | BSD-3-Clause | [local Flask environment metadata](https://pypi.org/project/networkx/3.7/), [local Gradio POC environment metadata](https://pypi.org/project/networkx/3.7/) |
| `numpy` | `1.26.4` | `1.26.4` | BSD License | [local Flask environment metadata](https://pypi.org/project/numpy/1.26.4/), [local Gradio POC environment metadata](https://pypi.org/project/numpy/1.26.4/) |
| `nvidia-ml-py` | `13.610.43` | `13.615.71` | BSD License | [local Flask environment metadata](https://pypi.org/project/nvidia-ml-py/13.610.43/), [local Gradio POC environment metadata](https://pypi.org/project/nvidia-ml-py/13.615.71/) |
| `opencv-python` | `—` | `4.11.0.86` | Apache Software License | [local Gradio POC environment metadata](https://pypi.org/project/opencv-python/4.11.0.86/) |
| `opentelemetry-api` | `—` | `1.46.1` | Apache-2.0 | [local Gradio POC environment metadata](https://pypi.org/project/opentelemetry-api/1.46.1/) |
| `orjson` | `—` | `3.13.0` | MPL-2.0 AND (Apache-2.0 OR MIT) | [local Gradio POC environment metadata](https://pypi.org/project/orjson/3.13.0/) |
| `packaging` | `26.3` | `26.4` | Apache-2.0 OR BSD-2-Clause | [local Flask environment metadata](https://pypi.org/project/packaging/26.3/), [local Gradio POC environment metadata](https://pypi.org/project/packaging/26.4/) |
| `pandas` | `—` | `2.3.3` | BSD License | [local Gradio POC environment metadata](https://pypi.org/project/pandas/2.3.3/) |
| `pillow` | `12.3.0` | `11.3.0` | MIT-CMU | [local Flask environment metadata](https://pypi.org/project/pillow/12.3.0/), [local Gradio POC environment metadata](https://pypi.org/project/pillow/11.3.0/) |
| `pluggy` | `1.6.0` | `—` | MIT License | [local Flask environment metadata](https://pypi.org/project/pluggy/1.6.0/) |
| `polars` | `1.44.2` | `2.2.0` | MIT License | [local Flask environment metadata](https://pypi.org/project/polars/1.44.2/), [local Gradio POC environment metadata](https://pypi.org/project/polars/2.2.0/) |
| `polars-runtime-32` | `1.44.2` | `2.2.0` | MIT License | [local Flask environment metadata](https://pypi.org/project/polars-runtime-32/1.44.2/), [local Gradio POC environment metadata](https://pypi.org/project/polars-runtime-32/2.2.0/) |
| `psutil` | `7.2.2` | `7.2.2` | BSD-3-Clause | [local Flask environment metadata](https://pypi.org/project/psutil/7.2.2/), [local Gradio POC environment metadata](https://pypi.org/project/psutil/7.2.2/) |
| `pydantic` | `—` | `2.11.10` | MIT | [local Gradio POC environment metadata](https://pypi.org/project/pydantic/2.11.10/) |
| `pydantic_core` | `—` | `2.33.2` | MIT License | [local Gradio POC environment metadata](https://pypi.org/project/pydantic_core/2.33.2/) |
| `pydub` | `—` | `0.25.1` | MIT License | [local Gradio POC environment metadata](https://pypi.org/project/pydub/0.25.1/) |
| `Pygments` | `2.21.0` | `2.21.0` | BSD-2-Clause | [local Flask environment metadata](https://pypi.org/project/Pygments/2.21.0/), [local Gradio POC environment metadata](https://pypi.org/project/Pygments/2.21.0/) |
| `pyparsing` | `3.3.3` | `3.3.3` | MIT | [local Flask environment metadata](https://pypi.org/project/pyparsing/3.3.3/), [local Gradio POC environment metadata](https://pypi.org/project/pyparsing/3.3.3/) |
| `pytest` | `9.1.1` | `—` | MIT | [local Flask environment metadata](https://pypi.org/project/pytest/9.1.1/) |
| `python-dateutil` | `2.9.0.post0` | `4.0.0` | BSD License; Apache Software License; BSD-3-Clause | [local Flask environment metadata](https://pypi.org/project/python-dateutil/2.9.0.post0/), [local Gradio POC environment metadata](https://pypi.org/project/python-dateutil/4.0.0/) |
| `python-multipart` | `—` | `0.0.34` | Apache-2.0 | [local Gradio POC environment metadata](https://pypi.org/project/python-multipart/0.0.34/) |
| `pytz` | `—` | `2026.6` | MIT License | [local Gradio POC environment metadata](https://pypi.org/project/pytz/2026.6/) |
| `PyYAML` | `6.0.3` | `6.0.4` | MIT License | [local Flask environment metadata](https://pypi.org/project/PyYAML/6.0.3/), [local Gradio POC environment metadata](https://pypi.org/project/PyYAML/6.0.4/) |
| `requests` | `2.34.2` | `2.34.2` | Apache Software License | [local Flask environment metadata](https://pypi.org/project/requests/2.34.2/), [local Gradio POC environment metadata](https://pypi.org/project/requests/2.34.2/) |
| `rich` | `—` | `15.0.0` | MIT License | [local Gradio POC environment metadata](https://pypi.org/project/rich/15.0.0/) |
| `ruff` | `—` | `0.17.6` | MIT | [local Gradio POC environment metadata](https://pypi.org/project/ruff/0.17.6/) |
| `safehttpx` | `—` | `0.1.7` | MIT License | [local Gradio POC environment metadata](https://pypi.org/project/safehttpx/0.1.7/) |
| `semantic-version` | `—` | `2.10.0` | BSD License | [local Gradio POC environment metadata](https://pypi.org/project/semantic-version/2.10.0/) |
| `setuptools` | `78.1.0` | `81.0.0` | MIT; MIT License | [local Flask environment metadata](https://pypi.org/project/setuptools/78.1.0/), [local Gradio POC environment metadata](https://pypi.org/project/setuptools/81.0.0/) |
| `shellingham` | `—` | `1.5.4` | ISC License (ISCL) | [local Gradio POC environment metadata](https://pypi.org/project/shellingham/1.5.4/) |
| `six` | `1.17.0` | `—` | MIT License | [local Flask environment metadata](https://pypi.org/project/six/1.17.0/) |
| `spaces` | `—` | `0.53.0` | Apache-2.0 | [local Gradio POC environment metadata](https://pypi.org/project/spaces/0.53.0/) |
| `starlette` | `—` | `0.52.1` | BSD-3-Clause | [local Gradio POC environment metadata](https://pypi.org/project/starlette/0.52.1/) |
| `sympy` | `1.14.0` | `1.14.0` | BSD License | [local Flask environment metadata](https://pypi.org/project/sympy/1.14.0/), [local Gradio POC environment metadata](https://pypi.org/project/sympy/1.14.0/) |
| `tomlkit` | `—` | `0.13.3` | MIT License | [local Gradio POC environment metadata](https://pypi.org/project/tomlkit/0.13.3/) |
| `torch` | `2.11.0+cu128` | `2.11.0+cu128` | BSD-3-Clause | [local Flask environment metadata](https://pypi.org/project/torch/2.11.0%2Bcu128/), [local Gradio POC environment metadata](https://pypi.org/project/torch/2.11.0%2Bcu128/) |
| `torchaudio` | `2.11.0+cu128` | `—` | BSD License | [local Flask environment metadata](https://pypi.org/project/torchaudio/2.11.0%2Bcu128/) |
| `torchvision` | `0.26.0+cu128` | `0.26.0+cu128` | BSD | [local Flask environment metadata](https://pypi.org/project/torchvision/0.26.0%2Bcu128/), [local Gradio POC environment metadata](https://pypi.org/project/torchvision/0.26.0%2Bcu128/) |
| `tqdm` | `—` | `4.70.1` | MPL-2.0 AND MIT | [local Gradio POC environment metadata](https://pypi.org/project/tqdm/4.70.1/) |
| `typer` | `—` | `0.29.3` | MIT | [local Gradio POC environment metadata](https://pypi.org/project/typer/0.29.3/) |
| `typing_extensions` | `4.16.0` | `4.16.0` | PSF-2.0 | [local Flask environment metadata](https://pypi.org/project/typing_extensions/4.16.0/), [local Gradio POC environment metadata](https://pypi.org/project/typing_extensions/4.16.0/) |
| `typing-inspection` | `—` | `0.4.5` | MIT | [local Gradio POC environment metadata](https://pypi.org/project/typing-inspection/0.4.5/) |
| `tzdata` | `—` | `2026.6` | Apache-2.0 | [local Gradio POC environment metadata](https://pypi.org/project/tzdata/2026.6/) |
| `ultralytics` | `8.4.160` | `8.4.160` | GNU Affero General Public License v3 or later (AGPLv3+) | [local Flask environment metadata](https://pypi.org/project/ultralytics/8.4.160/), [local Gradio POC environment metadata](https://pypi.org/project/ultralytics/8.4.160/) |
| `ultralytics-platform` | `0.1.57` | `0.1.145` | AGPL-3.0-only | [local Flask environment metadata](https://pypi.org/project/ultralytics-platform/0.1.57/), [local Gradio POC environment metadata](https://pypi.org/project/ultralytics-platform/0.1.145/) |
| `ultralytics-thop` | `2.1.6` | `2.2.5` | GNU Affero General Public License v3 or later (AGPLv3+) | [local Flask environment metadata](https://pypi.org/project/ultralytics-thop/2.1.6/), [local Gradio POC environment metadata](https://pypi.org/project/ultralytics-thop/2.2.5/) |
| `urllib3` | `2.8.0` | `2.8.0` | MIT | [local Flask environment metadata](https://pypi.org/project/urllib3/2.8.0/), [local Gradio POC environment metadata](https://pypi.org/project/urllib3/2.8.0/) |
| `uvicorn` | `—` | `0.56.0` | BSD-3-Clause | [local Gradio POC environment metadata](https://pypi.org/project/uvicorn/0.56.0/) |
| `websockets` | `—` | `15.0.1` | BSD License | [local Gradio POC environment metadata](https://pypi.org/project/websockets/15.0.1/) |
| `Werkzeug` | `3.1.9` | `—` | BSD-3-Clause | [local Flask environment metadata](https://pypi.org/project/Werkzeug/3.1.9/) |

## Data and model assets (not dependency packages)

| Asset/source | Local evidence | Rights status for redistribution |
|---|---|---|
| Roboflow `student_classroom_behavior` v1 | Phase 6 `args.yaml` and checkpoint embedded `train_args` reference `<LOCAL_DATASET_PATH>\student_classroom_behavior.v1i.yolov11\data.yaml`; current repo and export trees have 26,180 matching image/label file hashes and split counts 10,780/1,539/771. Metadata is in `datasets/student_classroom_behavior/data.yaml`, `datasets/student_classroom_behavior/README.dataset.txt`, and `datasets/student_classroom_behavior/README.roboflow.txt`; [Roboflow version page](https://universe.roboflow.com/steven-r2d9x/student_classroom_behavior/dataset/1). | The recorded CC BY 4.0 terms allow sharing/adaptation with appropriate credit, licence link, and change indication. The publisher's authority over every included image, separate privacy/publicity/consent rights, and exact training-time payload are not established. Do not publish the image/label export until clarified.
| Phase 6 `best.pt` | `runs/detect/runs/phase6/visionclass_960-2/weights/best.pt`; 5,536,026 bytes; SHA-256 `28d15e477414f5780c8e47dd41ca6bd5774ddf17ba9080fdb088143008c2821e`. Embedded metadata: Ultralytics 8.4.160, AGPL-3.0 label, `train_args` reference the Roboflow v1 YAML and `yolo11n.pt`; six behavior class names. | The metadata records an AGPL-3.0 declaration, consistent with Ultralytics' trained-model guidance, but it does not clear training-data rights or establish an immutable training snapshot. No independent owner/data permission for public weight redistribution was evidenced. Do not redistribute pending those checks.
| `yolo11n.pt` | Repository-root `yolo11n.pt`; 5,613,764 bytes; SHA-256 `0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1`. Embedded metadata: Ultralytics 8.2.100, AGPL-3.0 label, COCO configuration, 80 class names including `person` at class 0. | No preserved download URL or upstream checksum ties this exact local file to a specific official release. The COCO configuration does not itself grant image rights: COCO says annotations are CC BY 4.0 while source images follow Flickr terms. Do not infer all underlying rights from the architecture/software licence; verify source artifact and redistribution terms before copying this file publicly.
| IBM Plex | `src/static/fonts/OFL.txt` and WOFF2 files are tracked. | Redistribute only under the font OFL and retain its notices.

## Outstanding notice work

- Obtain the exact release dependency resolution (including platform-managed Space packages) and generate a build-specific SBOM; the current requirement files are not a complete transitive lock.
- The preliminary planned ZeroGPU application dependency closure and build-time inventory requirements are in `docs/ZEROGPU_DEPENDENCY_INVENTORY.md`; it is not a final image SBOM.
- Collect and preserve the licence/NOTICE files carried in each exact wheel or OS package, including bundled CUDA/PyTorch, NumPy, OpenCV, FFmpeg and codec components. Resolve multi-licence and opaque metadata entries from upstream source artifacts.
- Confirm whether any bundled FFmpeg build enables GPL codecs such as libx264; no actual Space image or codec build record exists.
- Preserve Ultralytics AGPL and all other upstream notices; this inventory does not declare VisionClass under any licence and does not replace the future project licence text.
- Resolve dataset/model redistribution and ownership permissions before copying any data or weights to a public repository.
