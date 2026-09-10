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
- Draws tracking bounding boxes and optional 2D / 3D keypoint overlays on the output video
- Optionally writes per-frame keypoint data as JSONL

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
| `--codec=<fourcc>`                | FourCC for output video (default: `mp4v`) |
| `--draw_keypoints=(0\|1\|2)`      | Keypoint overlay: `0` = 2D only, `1` = 3D only, `2` = both (default) |
| `--focal_length=<float>`          | Positive focal length in pixels used for the app's projected-3D overlay. If omitted or non-positive, the SDK uses its default and the overlay uses the frame diagonal |
| `--help`                          | Print this help |
| `--in_file=<path>`                | Input video file path (required; alias: `--in`) |
| `--input_tracking_bboxes=<path>`  | Per-frame tracked-bbox file, optional. If omitted, Body Detection feature used |
| `--log=<path\|stderr>`            | NvAR log destination (default: `stderr`) |
| `--log_level=<0\|1\|2\|3>`        | NvAR log level: `FATAL\|ERROR\|WARNING\|INFO` (default: 1) |
| `--mode=(0\|1)`                   | `0` = 2D mode (live), `1` = 3D mode (default, delayed paired 2D + 3D) |
| `--model_path=<path>`             | Directory containing the TRT models (defaults to env `NVAR_MODEL_DIR`) |
| `--out_file=<path>`               | Output video file path (default: `bodyPose3DOutput.mp4`; alias: `--out`) |
| `--out_json=<path>`               | Output JSONL file path (optional) |
| `--verbose[=(true\|false)]`       | Enable verbose output (default: false) |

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
  --draw_keypoints=2 \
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
  --draw_keypoints=2 \
  --verbose \
  --log_level=3
```

The supplied run scripts use the sample video and tracked-bbox file copied next
to the executable by the build.

```bash
# 2D mode with externally supplied tracked bounding boxes
BodyPose3DApp \
  --model_path="<models>" \
  --in_file="<input>.mp4" \
  --input_tracking_bboxes="<bboxes>.txt" \
  --out_file="<output>.mp4" \
  --mode=0
```

```bash
# 3D mode with 3D-only keypoint overlay (no 2D drawn on top)
BodyPose3DApp \
  --model_path="<models>" \
  --in_file="<input>.mp4" \
  --input_tracking_bboxes="<bboxes>.txt" \
  --out_file="<output>.mp4" \
  --draw_keypoints=1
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
- If a frame contains more boxes than the pose feature's `MaxBoxesPerFrame`, the app uses the first `MaxBoxesPerFrame` rows for that frame.

The matching sample file is `3DBPSampleTrackedBBoxes.txt`, shipped alongside `3DBPSampleTrackedBBoxes.mp4` in the SDK resources.

## Output

**Output file size and codec:** Output video uses **`mp4v` (MPEG-4 Part 2)** by default since it works out of the box on Windows/Linux without external codecs. Use `--codec=<fourcc>` to pick a different codec, e.g. `--codec=avc1` for H.264 (requires `openh264-1.7.0-win64.dll` on Windows; download from https://github.com/cisco/openh264/releases) or `--codec=MJPG` for Motion-JPEG.

If `--out_json` is provided, the app writes one JSON object per committed output frame to the JSONL file.

The application generates an output video file with:

- **Per-track bounding box and `ID:` label**: color is selected deterministically from a 10-color palette using the tracking ID, so colors repeat for some IDs
- **Green keypoints / skeleton**: 2D keypoints
- **Red keypoints / skeleton**: projected 3D keypoints (3D mode only)
- `--draw_keypoints` controls only the overlay; bounding boxes are always drawn
- In 2D mode (`--mode=0`) no 3D keypoints are produced; `--draw_keypoints=1` therefore draws no keypoints
- 2D keypoints (and, in 3D mode, 3D keypoints + rest pose + joint rotations + root pose) are always written to `--out_json` when JSON output is enabled, regardless of `--draw_keypoints`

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

### Windows

To use the FFmpeg video backend instead of the default Microsoft Media Foundation decoder, install the OpenCV FFmpeg backend DLL that matches the OpenCV version and architecture used by the sample app:

1. Download the OpenCV Windows package that matches the OpenCV version used by the sample app. For example, OpenCV 3.4.6 is available from https://sourceforge.net/projects/opencvlibrary/files/3.4.6/opencv-3.4.6-vc14_vc15.exe/download
2. Extract the package to a local folder.
3. In the extracted folder, locate the FFmpeg backend DLL in the `opencv\build\bin` folder. The name depends on the OpenCV version, for example `opencv_ffmpeg*.dll` or `opencv_videoio_ffmpeg*.dll`.
4. Copy the matching FFmpeg backend DLL into the same folder as `BodyPose3DApp.exe`.

The app will default to the FFmpeg backend if it is available.

### Linux

When using `build_samples.sh`, the required Linux dependencies are installed by the build script.
For manual builds, make sure `ffmpeg` and `ffprobe` are available on `PATH` using your distribution's package manager.
