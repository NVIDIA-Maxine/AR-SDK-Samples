BodyPose3DApp
=============

This application demonstrates the use of NVIDIA AR SDK's 3D Body Pose Estimation feature to compute per-person 2D and 3D body keypoints from a video. Tracking bounding boxes can be read from a file or produced in the app by the Body Detection feature.

Overview
--------

The BodyPose3DApp processes a video file and obtains tracking bounding boxes in one of two ways:

- If `--input_tracking_bboxes` is supplied, the app reads frame-indexed tracking boxes from that file.
- If `--input_tracking_bboxes` is omitted, the app runs the Body Detection SDK feature to produce tracking boxes.

It then:

- Detects 2D body keypoints for each tracked person in every frame (2D mode and 3D mode)
- In 3D mode, additionally produces 3D keypoints, rest pose, joint rotations, and root pose per person
- Draws tracking bounding boxes and optional 2D / 3D keypoint or camera-space debug mesh wireframe overlays on the output video
- Optionally writes per-frame keypoint data as JSONL
- Optionally writes tracked 3D bodies as one animated binary glTF (`.glb`) file

Mode is chosen at load time via `--mode`:

- `--mode=1` (default) selects **3D mode**. Outputs are paired 2D + 3D keypoints, produced by a chunked SDK pipeline. Each input frame is delayed inside the SDK by a warm-up window before its committed output is emitted; the app caches input frames in a FIFO and reads the `uint32_t` `Output(Ready)` parameter after each `NvAR_Run`. When `Ready` is 1, the app pairs the committed output with the oldest cached source frame. At end-of-stream, the app sets the `uint32_t` `Input(Flush)` parameter to 1 and continues calling `NvAR_Run` until cached outputs are drained and `Output(StreamFlushed)` reports 1.
- `--mode=0` selects **2D mode**. Outputs are only 2D keypoints, produced with zero pipeline latency. Every non-flush `NvAR_Run` produces one committed output for the current input frame (`Output(Ready)` is 1), so the app consumes the output directly without polling `Ready` or entering flush mode.

Input expectations
------------------

- **Video:** OpenCV decodes each frame and the app passes it to the SDK as 8-bit BGR. Any resolution supported by the SDK.
- **Tracking bboxes (optional):** Plain-text file giving one record per active track per frame (format below). Frame IDs are zero-based and must be frame-accurate with the video. If this file is omitted, the app uses the Body Detection feature.
- **Models:** TRT model directory (`--model_path` or `NVAR_MODEL_DIR`).

Required Features
-----------------
The current CMake target requires both of the following features, including when a tracked-bbox file is supplied. Make sure to install them using *install_feature.ps1* (Windows) or *install_feature.sh* (Linux) in your AR SDK features directory before building the app.

- nvAR3DBodyPoseEstimation
- nvARBodyDetection

Optional Canonical Mesh Asset
-----------------------------

The SOMA 0.0.1 canonical mesh asset, `soma_0_0_1.glb`, is not required to run
the feature or the app. It is used only when `--mesh_asset` explicitly requests
canonical mesh metadata validation for debug mesh rendering or GLB export.

Installing `nvAR3DBodyPoseEstimation` with `install_feature.ps1` or
`install_feature.sh` downloads the asset to `bin/models` on Windows or
`lib/models` on Linux. For manual installation, locate NGC model
`nvar3dbodyposeestimation` under organization `nvidia` and team `maxine`, select
the model version matching the SDK version, platform, and GPU architecture,
then download `soma_0_0_1.glb` and pass its local path through `--mesh_asset`.

Usage
-----

### Basic Usage

```bash
./run_bodypose3dapp.bat    # Windows
./run_bodypose3dapp.sh   # Linux
```

### Command Line Arguments

| Argument                          | Description |
|-----------------------------------|-------------|
| `--cache_dir=<path>`              | Model cache directory (default: `model_path/cache`). WoA only (e.g. RTX Spark) |
| `--cache_mode=(0\|1\|2)`          | Model cache mode: `0`=Auto (default), `1`=Disabled, `2`=ForceRegenerate. WoA only (e.g. RTX Spark) |
| `--codec=<fourcc>`                | FourCC for output video (default: `mp4v`) |
| `--focal_length=<float>`          | Positive focal length in pixels used for the app's projected-3D overlay. If omitted or non-positive, the SDK uses its default and the overlay uses the frame diagonal |
| `--glb_freeze_bind_shape[=<bool>]` | Keep the first bind shape for each continuous tracked-person lifetime in GLB output (default: false) |
| `--help`                          | Print this help |
| `--in_file=<path>`                | Input video file path (required; alias: `--in`) |
| `--input_tracking_bboxes=<path>`  | Per-frame tracked-bbox file, optional. If omitted, Body Detection feature used |
| `--log=<path\|stderr>`            | NvAR log destination (default: `stderr`) |
| `--log_level=<0\|1\|2\|3>`        | NvAR log level: `FATAL\|ERROR\|WARNING\|INFO` (default: 1) |
| `--mesh_asset=<path>`              | Optional path to the canonical mesh GLB; valid only with debug mesh view bit `8` or `--out_glb` |
| `--mode=(0\|1)`                   | `0` = 2D mode (live), `1` = 3D mode (default, delayed paired 2D + 3D) |
| `--model_path=<path>`             | Directory containing the TRT models (defaults to env `NVAR_MODEL_DIR`) |
| `--out_file=<path>`               | Output video file path (default: `bodyPose3DOutput.mp4`; alias: `--out`) |
| `--out_glb=<path>`                | Animated binary glTF output path (optional, 3D mode only) |
| `--out_json=<path>`               | Output JSONL file path (optional) |
| `--use_pinned_memory[=<bool>]`    | Use `NVCV_CPU_PINNED` (page-locked) memory for input images. Recommended on WoA (iGPU systems; shared CPU/GPU memory) to avoid extra host↔device copies (default: false) |
| `--view_mode=<uint>`              | Overlay bitmask: `1` = bboxes, `2` = 2D keypoints, `4` = projected 3D joints, `8` = debug mesh wireframe. Combine overlays with bitwise OR or by adding their values (default: `7` = `1 + 2 + 4`). Debug mesh rendering requires `--mode=1` |
| `--verbose[=(true\|false)]`       | Enable verbose output (default: false) |

`--view_mode` is a bit field. The app accepts any combination of the supported
bits and rejects values containing other bits. Common values are:

- `0`: no video overlays
- `3 = 1 | 2`: bboxes and 2D keypoints
- `5 = 1 | 4`: bboxes and projected 3D joints
- `7 = 1 | 2 | 4`: bboxes, 2D keypoints, and projected 3D joints (default)
- `15 = 1 | 2 | 4 | 8`: all overlays, including the debug mesh wireframe

In 2D mode (`--mode=0`), projected 3D bit `4` has no effect and debug mesh bit `8` is
invalid. In 3D mode (`--mode=1`), all four bits are available.

`--out_glb` requires `--mode=1` and cannot be combined with debug mesh overlay bit
`8`. GLB export may still be combined with bbox, 2D-keypoint, and projected
3D-joint overlays.

The debug mesh overlay is a simple CPU wireframe projection intended only for
diagnostics. It does not provide depth testing, occlusion handling, materials,
lighting, or production rendering guarantees. Applications should consume the
SDK mesh outputs or GLB export with their own renderer.

By default, the app reads immutable topology and skinning metadata from the
public SDK API. To validate or consume the installed or manually downloaded
canonical asset, pass `--mesh_asset=<asset-directory>/soma_0_0_1.glb` with
debug mesh rendering or GLB export. An explicitly supplied asset must match the
loaded feature.

### Example

Normal usage with externally supplied tracked bounding boxes:

```bash
BodyPose3DApp \
  --model_path="<models>" \
  --in_file="<input>.mp4" \
  --mode=1 \
  --input_tracking_bboxes="<bboxes>.txt" \
  --out_file="<output>.mp4" \
  --out_json="<output>.jsonl" \
  --view_mode=7 \
  --verbose \
  --log_level=3
```

The equivalent 3D-mode invocation using in-app Body Detection omits
`--input_tracking_bboxes`:

```bash
BodyPose3DApp \
  --model_path="<models>" \
  --in_file="<input>.mp4" \
  --mode=1 \
  --out_file="<output>.mp4" \
  --out_json="<output>.jsonl" \
  --view_mode=7 \
  --verbose \
  --log_level=3
```

The supplied run scripts use the sample video and tracked-bbox file copied next
to the executable by the build.

On Windows, pass output overrides to the launcher, for example:

```bat
run_bodypose3dapp.bat --out_file="output files\pose.mp4" --out_json="output files\pose.jsonl"
```

On Linux, use `./run_bodypose3dapp.sh` with the same options. Use the app's
`--name=value` syntax, not `--name value`. The launchers parse output overrides
before running the app and check that the requested video and optional JSONL
exist and are non-empty. Later arguments override the defaults; app failures
preserve their exit code.
On Windows, quote output path values, including empty values and filenames with
spaces or command delimiters such as `=`.

```bash
# 2D mode with bboxes and 2D keypoints (view mode 3 = 1 | 2)
BodyPose3DApp \
  --model_path="<models>" \
  --in_file="<input>.mp4" \
  --input_tracking_bboxes="<bboxes>.txt" \
  --out_file="<output>.mp4" \
  --mode=0 \
  --view_mode=3
```

```bash
# 3D mode with bboxes and projected 3D joints (view mode 5 = 1 | 4)
BodyPose3DApp \
  --model_path="<models>" \
  --in_file="<input>.mp4" \
  --input_tracking_bboxes="<bboxes>.txt" \
  --out_file="<output>.mp4" \
  --view_mode=5
```

```bash
# 3D mode with all overlays, including the debug mesh wireframe (view mode 15 = 1 | 2 | 4 | 8)
BodyPose3DApp \
  --model_path="<models>" \
  --in_file="3DBPSampleTrackedBBoxes.mp4" \
  --input_tracking_bboxes="3DBPSampleTrackedBBoxes.txt" \
  --view_mode=15 \
  --out_file="bodyPose3DMeshOutput.mp4"
```

```bash
# 3D mode with video overlays and animated GLB export
BodyPose3DApp \
  --model_path="<models>" \
  --in_file="3DBPSampleTrackedBBoxes.mp4" \
  --input_tracking_bboxes="3DBPSampleTrackedBBoxes.txt" \
  --view_mode=7 \
  --out_file="bodyPose3DOutput.mp4" \
  --out_glb="bodyPose3DAnimation.glb"
```

The same export using canonical GLB metadata is:

```bash
BodyPose3DApp \
  --model_path="<models>" \
  --mesh_asset="<asset-directory>/soma_0_0_1.glb" \
  --in_file="<input>.mp4" \
  --input_tracking_bboxes="<bboxes>.txt" \
  --mode=1 \
  --view_mode=7 \
  --out_glb="bodyPose3DAnimation.glb"
```

## Tracking Bboxes Input

`--input_tracking_bboxes=<path>` provides per-frame tracked bounding boxes that
the pose feature consumes. When this argument is present, the app does not run
Body Detection. When it is absent, the app runs Body Detection on each input
frame and passes its `Output(TrackingBoundingBoxes)` to the pose feature.

The file is plain text:

```
<num_people>
<frame_id> <track_id> <x> <y> <w> <h>
<frame_id> <track_id> <x> <y> <w> <h>
...
```

- The first line is a positive integer declaring the number of distinct tracks in the file.
- Each subsequent line is whitespace-separated. `(x, y, w, h)` is the bbox in pixel coordinates.
- `frame_id` is zero-based. A frame ID may appear multiple times (one entry per active track).
- Rows with non-positive `w` or `h`, including sentinel rows such as `-1 -1 -1 -1`, are ignored.
- A frame with no valid row is passed to the pose feature with zero tracking boxes.
- Body Pose exposes `MaxBoxesPerFrame` as a fixed, read-only capacity. The app rejects an input file if any frame exceeds it; it does not silently truncate a valid input frame.

The matching sample file is `3DBPSampleTrackedBBoxes.txt`, shipped alongside `3DBPSampleTrackedBBoxes.mp4` in the SDK resources.

## Output

**Output file size and codec:** Output video uses **`mp4v` (MPEG-4 Part 2)** by default since it works out of the box on Windows/Linux without external codecs. Use `--codec=<fourcc>` to pick a different codec, e.g. `--codec=avc1` for H.264 (requires `openh264-1.7.0-win64.dll` on Windows; download from https://github.com/cisco/openh264/releases) or `--codec=MJPG` for Motion-JPEG.

If `--out_json` is provided, the app writes one JSON object per committed output frame to the JSONL file.

If `--out_glb` is provided, the app writes a self-contained glTF 2.0 binary
containing camera-space bind meshes, skins, and joint animation for each
continuous tracked-person segment. The file keeps all 12 SDK skinning
influences as `JOINTS_0..2` and `WEIGHTS_0..2`; exact playback requires a glTF
viewer that supports all three influence sets. Mesh data is not added to the
JSONL output.

By default, a bind-shape update starts a new glTF mesh and skin segment. With
`--glb_freeze_bind_shape`, the exporter instead keeps the first bind shape for
each continuous tracked-person lifetime and rebases later pose transforms to
that shape. A disappearance ends the lifetime, so a reappearing tracking ID
starts with a new bind shape.

The application generates an output video file with:

- **Per-track bounding box and `ID:` label**: color is selected deterministically from a 10-color palette using the tracking ID, so colors repeat for some IDs
- **Green keypoints / skeleton**: 2D keypoints
- **Red keypoints / skeleton**: projected 3D keypoints (3D mode only)
- **Track-colored debug wireframe**: optional posed mesh using SDK camera-space vertices and shared topology; its color matches the corresponding bbox (3D mode only)
- The 2D overlay renders joints with confidence greater than `0.3`; JSONL retains all raw keypoints and confidences
- `--view_mode` controls only video overlays; setting debug mesh bit `8` also enables the SDK mesh output needed for rendering
- In 2D mode (`--mode=0`) no 3D keypoints are produced, and the debug mesh bit is rejected
- 2D keypoints (and, in 3D mode, 3D keypoints + rest pose + joint rotations + root pose) are always written to `--out_json` when JSON output is enabled, regardless of `--view_mode`
- Mesh vertices and topology are not added to JSONL. CPU debug wireframe drawing adds work proportional to visible bodies and unique mesh edges.

JSONL record schema (one object per committed output frame).

```json
{
  "frame_id": 12,
  "detections": [
    {
      "tracking_id": 1,
      "bbox": [100.0, 200.0, 80.0, 200.0],
      "keypoints_2d": [[x, y], ...],
      "keypoints_confidence": [c, ...],
      "keypoints_3d": [[x, y, z], ...],
      "rest_pose": [[x, y, z], ...],
      "joint_rotations": [[x, y, z, w], ...],
      "root_pose": {
        "rotation": [x, y, z, w],
        "translation": [x, y, z]
      }
    }
  ]
}
```

Each record has:

- `frame_id`: zero-based committed-output index assigned by the app.
- `detections`: one object per SDK output tracking box, or an empty array when
  there are no output bodies.

Each detection always contains:

- `tracking_id`: unsigned tracking ID from the SDK output box.
- `bbox`: four numbers in `[x, y, width, height]` pixel coordinates.
- `keypoints_2d`: 77 `[x, y]` entries in NOVA-77 joint order.
- `keypoints_confidence`: 77 confidence values in the same joint order.

In 3D mode only, each detection additionally contains:

- `keypoints_3d`: 77 `[x, y, z]` entries in camera coordinates.
- `rest_pose`: 77 root-relative `[x, y, z]` entries.
- `joint_rotations`: 77 quaternions in `[x, y, z, w]` order.
- `root_pose`: one transform with quaternion `rotation` in `[x, y, z, w]`
  order and `translation` in `[x, y, z]` order.

The app obtains the array length from the SDK's read-only
`Config(NumKeyPoints)` value; the current API value is 77. The four 3D-only
fields are absent, not empty, in 2D mode. JSON object key order is not a
contract. The app does not emit the `Ready`, `StreamFlushed`, or `NumBodies`
scalar API outputs as JSON fields.

## FFmpeg Video Backend (Optional)

### Windows x64

To use the FFmpeg video backend instead of the default Microsoft Media Foundation decoder, install the OpenCV FFmpeg backend DLL that matches the OpenCV version and architecture used by the sample app:

1. Download the OpenCV Windows package that matches the OpenCV version used by the sample app. For example, OpenCV 3.4.6 is available from https://sourceforge.net/projects/opencvlibrary/files/3.4.6/opencv-3.4.6-vc14_vc15.exe/download
2. Extract the package to a local folder.
3. In the extracted folder, locate the FFmpeg backend DLL in the `opencv\build\bin` folder. The name depends on the OpenCV version, for example `opencv_ffmpeg*.dll` or `opencv_videoio_ffmpeg*.dll`.
4. Copy the matching FFmpeg backend DLL into the same folder as `BodyPose3DApp.exe`.

The app will default to the FFmpeg backend if it is available.

### Windows ARM64

There are no prebuilt OpenCV binaries with FFmpeg support for Windows on ARM, so OpenCV FFMPEG plugin has to be built from source on an ARM64 machine. 
[`external/README.md`](../../external/README.md) walks through the build step by step -- clone OpenCV, unpack the `winarm64` FFmpeg, configure with the native ARM64 toolchain, build, and deploy. `external/build-opencv-arm64.ps1` automates all of it.

### Linux

When using `build_samples.sh`, the required Linux dependencies are installed by the build script.
For manual builds, make sure `ffmpeg` and `ffprobe` are available on `PATH` using your distribution's package manager.
