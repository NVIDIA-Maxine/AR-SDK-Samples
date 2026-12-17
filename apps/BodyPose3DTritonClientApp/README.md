BodyPose3DTritonClientApp
=========================

The BodyPose3DTritonClientApp is a sample app for the Triton-enabled AR SDK. It runs the 3D Body Pose Estimation
feature on the Triton server, using caller-supplied tracked bounding boxes as input and
producing the delayed 2D and in-camera 3D keypoints.

For the input video it writes one overlay clip, `<video>_<tag>.mp4`. The `--view_mode` bit field selects the visible
layers: `1` = tracked bboxes, `2` = 2D keypoints, `4` = projected 3D joints, and `8` = camera-space debug mesh
wireframe. Combine layers with bitwise OR or by adding their values; the default `7` draws bboxes, 2D keypoints, and
3D joints.
Debug mesh wireframes use the same deterministic tracking-ID color as their corresponding bboxes.
The 2D overlay renders joints with confidence greater than `0.3`; JSONL output retains all raw keypoints and
confidences.

The debug mesh overlay is a simple CPU wireframe projection intended only for diagnostics. It does not provide depth
testing, occlusion handling, materials, lighting, or production rendering guarantees. Applications should consume the
SDK mesh outputs or GLB export with their own renderer.

`--out_glb=<path>` exports the delayed tracked bodies as an animated binary glTF file. GLB export cannot be combined
with debug mesh overlay bit `8`, but other overlays remain valid.

By default, debug mesh and GLB output read immutable topology and skinning metadata through the Triton client API.
Alternatively, `--mesh_asset=<path-to-soma_0_0_1.glb>` uses an installed or manually downloaded SOMA 0.0.1 canonical
asset and validates it against the Triton mesh contract. Runs without a mesh consumer reject an unused explicit asset
path.

With `--save_json`, it additionally writes `<video>_<tag>.jsonl` containing every delayed output as
[JSON Lines](https://jsonlines.org/): one JSON object per output frame, one object per line. Each line has the shape:
```
{
  "frame_id": <int>,
  "detections": [
    {
      "tracking_id": <uint>,
      "bbox": [x, y, w, h],
      "keypoints_2d": [[x, y], ...],               // 77 points
      "keypoints_confidence": [c, ...],            // 77 values
      "keypoints_3d": [[x, y, z], ...],            // 77 points (in camera space)
      "rest_pose": [[x, y, z], ...],               // 77 points
      "joint_rotations": [[x, y, z, w], ...],      // 77 quaternions
      "root_pose": {"rotation": [x, y, z, w], "translation": [x, y, z]}
    },
    ...
  ]
}
```

Its usage is:
```
BodyPose3DTritonClientApp [flags ...]
```

The input video and its tracked-bbox annotation file are supplied via `--video` and `--tracking_bbox`
(e.g. `--video=clip.mp4 --tracking_bbox=clip.bbox.txt`). To process multiple videos concurrently, launch multiple
`BodyPose3DTritonClientApp` instances against the same Triton server; the backend handles concurrent clients.
The annotation file format is:
```
<number_of_tracked_bodies>
<frame_id> <tracking_id> <x> <y> <width> <height>
...
```
Every frame lists all tracked bodies; a body that is absent on a given frame is encoded as a sentinel row with
non-positive width and height (e.g. `-1 -1 -1 -1`) and is skipped.

Required Features
-----------------
This app requires the following feature to be installed. Make sure to install it using *install_feature.sh* (Linux) in
your AR SDK features directory before building it.
- nvAR3DBodyPoseEstimation

Optional Canonical Mesh Asset
-----------------------------

The SOMA 0.0.1 canonical mesh asset, `soma_0_0_1.glb`, is not required to run
the feature or the app. It is used only when `--mesh_asset` explicitly requests
canonical mesh metadata validation for debug mesh rendering or GLB export.

The standalone asset also supports deployments that use the Triton backend
without the AR SDK Triton client. Such consumers can read the immutable mesh
topology and skinning metadata from the GLB instead of obtaining it through the
SDK client's configuration getters.

Installing `nvAR3DBodyPoseEstimation` with `install_feature.sh` downloads the
asset to `lib/models`. For manual installation, including a standalone Triton
backend deployment, locate NGC model `nvar3dbodyposeestimation` under
organization `nvidia` and team `maxine`, select the model version matching the
SDK version and GPU architecture, then download `soma_0_0_1.glb`. Pass its
local path through `--mesh_asset` when using this sample.

Note on delayed outputs and flushing
-------------------------------------
The 3D pipeline is a streaming, stateful feature. Both the 2D and 3D keypoints are *delayed* outputs: the result
emitted on a given inference run belongs to an earlier input frame, and they are only valid once `Output(Ready)` is set.
After the last real frame, the app drains the buffered tail by feeding empty frames with `Input(Flush)` set until the
stream reports `Output(StreamFlushed)`.

Run the Triton Client Application
---------------------------------

First make sure you have the Triton server application running. See the base README.md for information on this.

The following sets up the AR SDK library path and then runs 3D body pose estimation to produce the overlay video.

```
source setup_env.sh

./BodyPose3DTritonClientApp --video=video1.mp4 --tracking_bbox=video1.bbox.txt
```

Alternatively, run the bundled offline script. With no arguments it falls back to the default sample assets
(`3DBPSampleTrackedBBoxes.mp4` + `3DBPSampleTrackedBBoxes.txt`):

```
./run_bodypose3dtritonclientapp_offline.sh
```

Command-Line arguments for the 3D Body Pose Triton Client Application
--------------------------------------------------------------------

| Argument                       | Description |
|--------------------------------|-------------|
| `--enable_contact[={true\|false}]` | Enable static-camera contact correction and IK (default `true`). Load-time setting applied before the feature loads; server-wide (the first stream to load the feature fixes it for all streams) |
| `--focal_length=<f>`           | Pinhole focal length used for inference and 3D->2D reprojection (default `0` = frame diagonal) |
| `--grpc[={true\|false}]`       | Use gRPC for data transfer to the Triton server instead of CUDA shared memory. |
| `--log=<file>`                 | Log SDK errors to a file, "stderr" or "" (default stderr) |
| `--log_level=<N>`              | The desired log level: {`0`, `1`, `2`, `3`} = {FATAL, ERROR, WARNING, INFO} (default `1`) |
| `--mesh_asset=<path>`          | Optional path to the canonical mesh GLB; valid only with debug mesh view bit `8` or `--out_glb` |
| `--output_name_tag=<string>`   | A string used in the output overlay file names (default: the app launch timestamp `YYYYMMDD_HHMMSS`) |
| `--output_path=<path>`         | Base path for the output video (default: same as the input video) |
| `--out_glb=<path>`             | Write animated binary glTF output. The path must end in `.glb`; cannot be combined with debug mesh overlay bit `8`. |
| `--save_json[={true\|false}]`  | Also dump every delayed output to `<output>.jsonl` (see below) |
| `--tracking_bbox=<f>`          | Tracked-bbox annotation file for the input video |
| `--url=<URL>`                  | URL to the Triton server (default `localhost:8001`) |
| `--verbose[={true\|false}]`    | Produce verbose output |
| `--video=<f>`                  | Input video file |
| `--view_mode=<uint>`           | Overlay bitmask: `1` = bboxes, `2` = 2D keypoints, `4` = projected 3D joints, `8` = debug mesh wireframe. Combine values to select multiple layers (default: `7`). |
