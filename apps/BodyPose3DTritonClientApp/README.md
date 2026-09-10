BodyPose3DTritonClientApp
=========================

The BodyPose3DTritonClientApp is a sample app for the Triton-enabled AR SDK. It runs the 3D Body Pose Estimation
feature on the Triton server, using caller-supplied tracked bounding boxes as input and
producing the delayed 2D and in-camera 3D keypoints.

For the input video it writes two overlay clips:
- `<video>_<tag>_2d_keypoints.mp4`  -- the input frames with the 2D keypoints drawn on top.
- `<video>_<tag>_3d_projected.mp4`  -- the input frames with the in-camera 3D keypoints reprojected back to 2D.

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

Note on delayed outputs and flushing
-------------------------------------
The 3D pipeline is a streaming, stateful feature. Both the 2D and 3D keypoints are *delayed* outputs: the result
emitted on a given inference run belongs to an earlier input frame, and they are only valid once `Output(Ready)` is set.
After the last real frame, the app drains the buffered tail by feeding empty frames with `Input(Flush)` set until the
stream reports `Output(StreamFlushed)`.

Run the Triton Client Application
---------------------------------

First make sure you have the Triton server application running. See the base README.md for information on this.

The following sets up the AR SDK library path and then runs 3D body pose estimation to produce the overlay clips.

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
| `--output_name_tag=<string>`   | A string used in the output overlay file names (default: the app launch timestamp `YYYYMMDD_HHMMSS`) |
| `--output_path=<path>`         | Base path for the output clips (default: same as the input video) |
| `--save_json[={true\|false}]`  | Also dump every delayed output to `<output>.jsonl` (see below) |
| `--tracking_bbox=<f>`          | Tracked-bbox annotation file for the input video |
| `--url=<URL>`                  | URL to the Triton server (default `localhost:8001`) |
| `--verbose[={true\|false}]`    | Produce verbose output |
| `--video=<f>`                  | Input video file |
