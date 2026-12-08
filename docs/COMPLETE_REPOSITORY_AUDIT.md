# VisionClass Complete Repository Audit

**Audit date:** 2026-12-08
**Mode:** Read-only inspection. No source, config, data, or model weights were changed by this audit. Existing user modifications were present before inspection and were preserved.

## A. Executive Summary

VisionClass is a substantial local Flask application with tested route/job/video components and a YOLO behavior pipeline. The complete pytest suite passes in the repository venv. That evidence supports software-level behavior covered by the tests, but it does not establish physical webcam operation, browser compatibility across browsers, production readiness, or generalization of the detector.

Most important risks: (1) required model and dataset artifacts are not guaranteed in a clean checkout; (2) the final training data provenance has unresolved YAML path/snapshot mismatch (documented in `docs/IEEE_CODEBASE_AUDIT.md`); (3) upload/video inference remains resource intensive and has no deployment load test; (4) live webcam was not tested against physical hardware; and (5) no static-analysis or dependency-audit tool was installed. No critical security defect was reproduced during this audit. This is **not a deployment-ready certification**.

## B. Test Results

Environment: `venv\Scripts\python.exe`, Python 3.12.7, project requirements file, pytest configured by `pytest.ini` with `testpaths=tests` and `pythonpath=.`.

| Command | Result |
|---|---|
| `venv\Scripts\python.exe -m pytest -q` | **245 passed, 0 failed, 0 skipped, 17.83 s** |

The tests cover settings, behavior association/cache, CSV analytics, live worker state, Flask routes/security, session lifecycle, upload validation, video worker processing with synthetic/mocked inputs, and artifact routes. They do not validate the true final checkpoint against a held-out dataset (that was separately done in the preceding reproducibility audit), physical camera capture, full browser console/layout behavior, or production-scale concurrent/large uploads. Tests use temporary paths and mocks in many workflows; no observed dependence on the checked-in/generated sample outputs was detected from the test code reviewed.

Static tool availability: `ruff`, `mypy`, `flake8`, `bandit`, and `pip-audit` were **not installed**. They were not silently skipped or reported as passing. Python syntax was exercised for imported modules by pytest, but this is not a full static type/security scan.

CI: `.github/workflows/tests.yml` runs on Ubuntu 24.04/Python 3.12, installs CPU PyTorch and FFmpeg with an H.264 encoder, then pytest. Workflow was inspected, not executed remotely. Windows-specific webcam behavior and CUDA inference are outside CI coverage.

## C. Bugs and Issues

No new deterministic application defect was reproduced in this read-only pass. The following issues/risks are supported by code inspection and/or execution evidence.

### AUD-01 — Final training dataset provenance unresolved

- **Severity:** High for research reproducibility; medium for software operation.
- **Location:** `runs/detect/runs/phase6/visionclass_960-2/args.yaml:4`; `datasets/student_classroom_behavior/data.yaml:1-3`; external `<LOCAL_DATASET_PATH>\student_classroom_behavior.v1i.yolov11\data.yaml`.
- **Description:** The run records the external YAML, but its current `../train/images` entries resolve to missing sibling directories. The actual present split folders are nested under the export. No training-time YAML snapshot or dataset hash is preserved.
- **Reproduction:** Resolve the external YAML split paths against its directory; then compare with present split directories.
- **Expected:** Recorded config resolves to the exact immutable split snapshot used for training.
- **Actual:** Current paths do not resolve; the available export is compatible in class names/counts but exact historical revision is unprovable.
- **Recommended fix:** For future runs, preserve the exact resolved YAML, dataset archive/hash and split manifest next to run metadata. Do not retroactively claim exact provenance.

### AUD-02 — Runtime model selection was mtime-based — FIXED

- **Severity:** Medium.
- **Historical location:** `src/config.py` before the AUD-02 fix.
- **Historical finding:** Unless overridden, the app selected the newest `best.pt` under `runs/`, allowing an unrelated training run to change the selected model.
- **Resolution:** Fixed in the staged change. The default is now project-relative `runs/detect/runs/phase6/visionclass_960-2/weights/best.pt`; an explicit `behavior_model` argument takes priority, followed by `VISIONCLASS_BEHAVIOR_MODEL`, then that default. A missing selected file raises an actionable `FileNotFoundError`; there is no timestamp search or fallback.
- **Verification:** `tests/test_config.py` verifies stable default selection, explicit/environment overrides, missing checkpoint failure, and resistance to unrelated newer `best.pt` files.

### AUD-03 — Historical performance claims are not fully reproducible from checkout alone

- **Severity:** High for paper claims.
- **Location:** `docs/IEEE_CODEBASE_AUDIT.md:17` (dataset/evaluation evidence); `scripts/evaluation/evaluate_behavior.py:245-255`.
- **Description:** A fresh test run reproduced the published metrics using the current external export and a temporary corrected YAML, but that does not prove the training checkpoint used those exact dataset bytes.
- **Actual:** Current export evaluation succeeded and matched rounded December 5 values; historical training snapshot remains unknown.
- **Recommended fix:** Separate “re-evaluated on available export” from “trained on exact export revision” in paper wording.

### AUD-04 — Webcam hardware path not exercised

- **Severity:** Medium deployment risk.
- **Location:** `src/realtime_behavior.py:44-98, 101-148`.
- **Description:** The code has camera-open/read error handling and cleanup, but this audit did not access a physical webcam. Mocked tests do not verify driver/backend permissions, camera contention, actual sustained FPS, or device release behavior on the target machine.
- **Recommended fix:** Perform and record a physical-camera smoke test on the intended host before relying on live monitoring.

### AUD-05 — Large-upload/resource behavior is bounded by bytes but not load-tested

- **Severity:** Medium.
- **Location:** `src/web_app.py:31-32, 56-71, 82-92, 228-276`; `src/behavior_history.py:349-460`.
- **Description:** Upload size is limited (default video payload 1 GiB plus multipart overhead), but a permitted large video is processed frame-by-frame with person tracking and behavior inference. No admission based on duration/frame count, disk quota, worker timeout, or stress/load benchmark was run here. Incremental history writes bound CSV memory, but inference/video runtime and output disk use still scale with input length.
- **Recommended fix:** Establish tested upload/duration/disk limits and a resource budget for intended deployment environments.

### AUD-06 — Secure-cookie flag is false

- **Severity:** Low for loopback HTTP, high if exposed over HTTPS/proxy without configuration.
- **Location:** `src/web_app.py:56-63`.
- **Description:** `SESSION_COOKIE_SECURE=False` is explicit. The app is designed to bind to loopback HTTP, so this is consistent with its local mode, but the cookie would not be marked Secure if deployment topology changes.
- **Recommended fix:** Keep the app loopback-only as implemented, or make cookie security deployment-aware before exposing it beyond local HTTP.

### AUD-07 — Optional report generation can fail independently of core video processing

- **Severity:** Low/Medium.
- **Location:** `src/video_jobs.py:271-440`.
- **Description:** Report/dashboard artifacts are optional relative to core processing and failures are handled separately. Users may receive a completed video run with missing optional analytics artifacts; UI does include an optional-analytics message. This is not a silent success, but downstream consumers must check the artifact manifest rather than assume all files exist.
- **Recommended fix:** Preserve per-artifact status in API/UI and document optional artifacts (already partly implemented).

No confirmed path traversal was found in the inspected artifact/upload routes: filenames are reduced with `secure_filename`, run IDs are constrained, and artifact access is manifest/path scoped (`src/web_app.py:228-276, 354-378`; `src/video_jobs.py:34-57, 145-192`). This is code-inspection evidence, not an external penetration test.

## D. Architecture and Integration Issues

- `src/web_app.py` routes through `SessionManager`; `src/video_jobs.py` owns per-run storage and video workers; `src/behavior_history.py` shares association/cache logic with the standalone tracker utility. This shared path is preferable to duplicate behavior assignment implementations.
- Live webcam mode is a separate behavior-only path: it does not track people, persist history, or run the uploaded-video analytics path. The UI should not imply equivalent per-student history across live and uploaded-video modes.
- Data storage uses per-run JSON manifests and CSV files, not a database. Analytics are recomputed from history CSVs.
- Frontend JavaScript uses same-origin `fetch`/XHR against Flask APIs. Route tests cover many response contracts; browser-level console and visual QA were not run.
- Repository includes compatibility wrappers under `src/` and implementations under `scripts/`. This is intentional relocation, but maintainers must keep wrappers and package entry points aligned.
- Configuration behavior is distributed across defaults in `src/config.py`, environment variables, CLI parameters and Ultralytics run args. The AUD-02 timestamp-based selection risk is fixed; deployment environments must still provision the expected checkpoint or set `VISIONCLASS_BEHAVIOR_MODEL`.

## E. ML Pipeline Findings

- The final identified checkpoint is `runs/detect/runs/phase6/visionclass_960-2/weights/best.pt`; fresh evaluation at 960 px on the available corrected test split reproduced P .8090, R .8072, mAP50 .8288, mAP50–95 .4957. Full metrics and provenance are in the prior audit and reproducibility addendum.
- Class mapping is six classes and agrees across dataset config, model metrics and application behavior list: `handrise`, `read`, `sleep`, `stand`, `using_electronic_devices`, `write`.
- Uploaded video uses person tracking (class 0, persistent tracker) plus behavior prediction, spatial overlap/IoU association and a 30-frame cache. Live webcam performs behavior inference only.
- The confidence/image-size/device settings have CPU fallback logic (`src/config.py:23-37, 178-191`). Actual CUDA success was shown in the fresh test evaluation on an RTX 3050; CPU fallback was covered by config tests, but a full CPU model inference run was not performed.
- No custom YOLO architecture or custom loss is implemented in the inspected app. Training uses Ultralytics defaults/configured arguments.
- Test performance is weaker for device use (recall 0.481183), a confirmed model limitation; this is not a software bug.

## F. Frontend and UX Findings

- Pages/routes exist for live, video analysis and analytics. The test suite exercises route rendering and API flows.
- Upload progress, cancellation, run selection, analytics and downloads are connected to Flask routes in the JS sources; route/worker tests cover data-level behavior.
- No browser automation or browser console inspection was performed. Responsive CSS and accessibility were inspected only at source/test level, not visually certified.
- Webcam UI depends on the local worker/camera; physical rendering and stream behavior remain not tested here.
- The product label “engagement” exceeds what the implementation measures: visible behavior predictions and summaries only. Avoid presenting these as psychological attention or learning measurements.

## G. Security and Deployment Risks

- Flask debug is set false and the server binds to `127.0.0.1` (`src/web_app.py:29-30, 56-60, 401-453`). No remote deployment configuration was verified.
- CSRF/session-bound token checks, Host/Origin validation, upload byte limits, safe run IDs, manifest-scoped downloads, and response security headers are implemented (`src/web_app.py:108-120, 228-276, 354-395`). Their route behavior is covered by tests.
- `SESSION_COOKIE_SECURE=False` is appropriate only for current local HTTP assumptions (AUD-06).
- No exposed secret value is included in this report. `.env.example` is a template; no secret-file contents were inspected.
- Model weights and dataset are local artifacts and are not guaranteed to be included in a clean deployment checkout. The app returns an error if a model is missing; it does not bundle or provision a checkpoint automatically in the application code.
- Requirements pin a CUDA PyTorch build for local setup; CI rewrites those pins to CPU wheels. Deployment on CPU/CUDA requires environment-specific installation and performance qualification.
- `pip-audit` was unavailable, so dependency vulnerabilities were **not assessed**.
- No deployment manifest/container/service configuration was identified in the inspected repo file inventory. Deployment readiness is therefore not established.

## H. Test Coverage Gaps

1. Physical webcam/device driver and camera contention tests.
2. Browser-level end-to-end testing, console errors, keyboard/screen-reader and responsive layout checks.
3. Large, long-duration and high-resolution upload/load tests, disk exhaustion and worker timeout tests.
4. Full CPU inference fallback and target-machine hardware matrix.
5. Dataset provenance/hash and automated split-path validation.
6. Per-instance test error audit and repeatability across a frozen environment.
7. Deployment/package smoke test from a clean checkout with only documented dependencies/artifacts.
8. Static type/lint/security/dependency scans because tools were unavailable.

## I. Deployment Readiness

| Area | Status | Evidence/limit |
|---|---|---|
| Python unit/integration suite | PASS | 245 pytest tests passed locally |
| Flask routes and security contracts | PASS WITH WARNINGS | Route tests; no external penetration/browser test |
| Uploaded video pipeline | PASS WITH WARNINGS | Synthetic/mock integration tests; existing sample video present, but no fresh full application upload was run in this read-only audit |
| Model test evaluation | PASS WITH WARNINGS | Fresh 771-image test evaluation succeeded in preceding reproducibility audit; historical training snapshot remains unresolved |
| Webcam | NOT TESTED | No claim of physical camera operation |
| Frontend/browser UX | NOT TESTED | No browser automation/console inspection |
| Static analysis | NOT TESTED | Tools unavailable |
| Dependency vulnerability audit | NOT TESTED | `pip-audit` unavailable |
| Production deployment | FAIL / NOT READY | No deployment package/config/load qualification established; local loopback app and model/data dependencies only |
| Research reproducibility | PASS WITH WARNINGS | Metrics reproduced; exact training dataset revision not established |

## J. Prioritized Action Plan

### 1. Must fix before deployment

1. Define and test a supported deployment topology, pin the model path, and verify model/dataset provisioning from a clean installation.
2. Set resource limits for video duration, frame count, disk use and worker lifetime; stress-test expected workload.
3. Run physical webcam and browser end-to-end checks on the intended host if live mode is part of deployment.
4. Run an installed dependency vulnerability audit and address findings.

### 2. Should fix before final submission

1. Preserve a hashed dataset snapshot and resolved split configuration for any future training/evaluation claims.
2. Clearly distinguish behavior counts/detections from psychological engagement.
3. Preserve evaluation environment metadata and full machine-readable metrics/error outputs.
4. Add browser and target hardware smoke-test evidence.

### 3. Improvements for future versions

1. Add CI static checks and browser automation when dependencies are available.
2. Add explicit resource/worker observability and user-facing per-artifact status.
3. Add cross-room evaluation, track-association analysis and small-object improvements as research work, not assumed functionality.

## Scope and files reviewed

Inspected application modules under `src/`, templates/static assets, `scripts/`, `tests/`, requirements, config, GitHub Actions, docs/README, dataset/model/run artifacts and sample media. `.env`/secret contents were not read. Existing uncommitted changes were preserved. This audit created only `docs/COMPLETE_REPOSITORY_AUDIT.md`.
