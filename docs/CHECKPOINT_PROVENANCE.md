# Model Checkpoint Provenance Record

**Prepared:** 2026-12-09. **Scope:** read-only provenance check; no checkpoint was downloaded, replaced, uploaded, or changed. This is evidence documentation, not a licence opinion.

## Local checkpoint evidence

| Checkpoint | Local metadata | Size | SHA-256 | Provenance conclusion |
|---|---|---:|---|---|
| `yolo11n.pt` | Embedded Ultralytics version `8.2.100`; metadata date `2024-09-25T21:10:26.629566`; license field `AGPL-3.0 License`; training args identify `yolo11n.yaml`, `/usr/src/ultralytics/.../coco.yaml`, COCO classes, and class 0 `person`. | 5,613,764 bytes | `0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1` | Metadata is consistent with an Ultralytics YOLO11n COCO detection checkpoint, but does not identify a download URL, release tag, or upstream digest. Filename and size alone cannot establish byte identity. |
| Phase 6 VisionClass `best.pt` | Embedded Ultralytics version `8.4.160`; date `2026-09-30T21:42:06.085434+05:30`; license field `AGPL-3.0`; embedded Git commit `d39c1ad56ec4758274f8941231fe3fed4223db14`; model names are the six VisionClass behavior classes. | 5,536,026 bytes | `28d15e477414f5780c8e47dd41ca6bd5774ddf17ba9080fdb088143008c2821e` | This is the local Phase 6 checkpoint. Embedded training args point to the student_classroom_behavior v1 export and `yolo11n.pt`, but no complete training-time dataset manifest or immutable snapshot is embedded/preserved. The embedded Git commit and AGPL field do not independently establish ownership or all redistribution rights. |

## Official `yolo11n.pt` release comparison

- The official Ultralytics assets repository published release `v8.3.0`, titled “New YOLO11 Models Release,” on 2024-09-29. The release contains the official YOLO11 model assets. The direct asset URL used by Ultralytics tooling is `https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt`.
- GitHub's official release API reports the `yolo11n.pt` asset size as **5,613,764 bytes**, equal to the local file size. Its asset `digest` field is empty; no SHA-256 checksum was available in the release metadata inspected.
- The local file's embedded metadata date is 2024-09-25, before the public v8.3.0 release date. Its version is `8.2.100`; the local file size matches the official release asset size. These facts are consistent with, but do not prove, identical content.
- No asset was downloaded for byte comparison, and no checksum from a trusted source was found to compare with the local SHA-256. The exact local upstream provenance therefore remains **unverified**.
- The release project's [YOLO11 documentation](https://docs.ultralytics.com/models/yolo11/) says YOLO11 code and models trained with YOLO11 default to AGPL-3.0. That software/model statement does not independently clear the rights in COCO source images or prove the provenance of this local file.

## What remains unresolved

1. Obtain an upstream checksum/signature or a provenance record that securely ties the local `yolo11n.pt` hash to the official v8.3.0 asset. Do not infer a match from identical byte size, embedded version, or filename.
2. Preserve the original model download record (URL, date, release tag, hash, and applicable licence/notice) for future checkpoints.
3. Resolve whether the official asset and its training-data provenance permit the intended public weight redistribution. The local AGPL metadata and COCO config are not a complete rights determination; COCO distinguishes CC BY 4.0 annotations from images governed by Flickr terms ([COCO terms](https://cocodataset.org/dataset/termsofuse.htm)).
4. Resolve the separate training-data provenance and redistribution questions for the Phase 6 behavior checkpoint in `RIGHTS_AND_RELEASE_CHECKLIST.md`.

Until these points are resolved, do not publish either weight file. No file hash is a substitute for a licence or rights-holder permission.
