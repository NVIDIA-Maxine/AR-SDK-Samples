BodyDetectionTritonClientApp
============================

The BodyDetectionTritonClientApp is a sample app, only for the Triton enabled AR SDK, which can be used to run the AR SDK BodyDetection feature on the server. One instance can handle multiple video streams with different frame rates and lengths. Each independently supports raw detection boxes or persistent tracking.

All input streams in a single App call must have the same video resolution.

Required Features
------------------

Install `nvARBodyDetection` using `install_feature.sh` in the AR SDK features directory before building this Linux sample.

- A running AR SDK Triton server with the `BodyDetection` model ready.
- The `nvARBodyDetection` feature and `body_detector_fp16` model installed on the server.
- An input video. The packaged sample includes `3DBPSampleTrackedBBoxes.mp4`.

Run the Triton Client Application
---------------------------------

Multiple equal-resolution videos are supplied in one comma-separated `--src_videos` list. A single `--out_dir` path
contains all output videos and bbox text files. The directory must already exist and defaults to the current directory.
The `--mode` and `--temporal` lists also follow source-video order and must each contain exactly one value per video
when supplied. 

Modes
-----

Two modes are supported:

| Mode | Name     | Output                           | Confidence                             |
| ---- | -------- | -------------------------------- | -------------------------------------- |
| 0    | Raw      | Bounding boxes without tracking  | Returned if output is bound as in App. |
| 1    | Tracking | Bounding boxes with tracking IDs | Not returned                           |

Omitted options default to tracking mode and disabled temporal smoothing for every stream.
Temporal smoothing can be enabled only for a stream in raw mode.

In raw mode, `Temporal=1` smooths boxes only when exactly one person is detected; with multiple people, it returns their boxes without smoothing. It does not  limit output to one person.

**Raw detection with multiple videos:**
```
source setup_env.sh

./BodyDetectionTritonClientApp --src_videos=video0.mp4,video1.mp4 --out_dir=outputs/raw --mode=0,0 --temporal=0,1
```

**Tracking with multiple videos:**
```
source setup_env.sh

./BodyDetectionTritonClientApp --src_videos=video0.mp4,video1.mp4 --out_dir=outputs/tracking --mode=1,1 --temporal=0,0
```

**Mixed raw and tracking output:**
```sh
./BodyDetectionTritonClientApp --src_videos=video0.mp4,video1.mp4 --out_dir=outputs/mixed --mode=0,1 --temporal=1,0
```

Command-Line Arguments for the BodyDetection Triton Client Application
---------------------------------------------------------------------

| Argument                     | Description                                                                                                                                  |
| ---------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------- |
| `--src_videos=<v0[,v1,...]>` | Required comma-separated input videos. All videos in one process must have the same resolution.                                              |
| `--url=<host:port>`          | Triton endpoint; default `localhost:8001`.                                                                                                   |
| `--mode=<m0,m1,...>`         | One `0` (raw) or `1` (tracking) value per video; defaults to `1` for every video if omitted.                                                 |
| `--temporal=<t0,t1,...>`     | One `0` (disabled) or `1` (enabled) value per video; `1` requires mode `0` (raw) for that video. Defaults to `0` for every video if omitted. |
| `--grpc[=<bool>]`            | Use ordinary gRPC transfer; default uses CUDA shared memory.                                                                                 |
| `--output_tag=<prefix>`      | Prefix for output video and bbox filenames (default: `output`).                                                                              |
| `--output_codec=<fourcc>`    | Output codec (default: `mp4v` -- MPEG-4).                                                                                                    |
| `--output_format=<format>`   | Output format, `mp4` or `avi` (default: `mp4`).                                                                                              |
| `--out_dir=<path>`           | Single directory path for all output videos and bbox text files; must already exist. Default: current directory (`.`).                        |
| `--log=<file>`               | Log SDK errors to a file, `"stderr"` or `""` (default: stderr).                                                                              |
| `--log_level=<N>`            | Log level: FATAL=0, ERROR=1, WARNING=2, INFO=3 (default: 1).                                                                                 |
| `--verbose[=<bool>]`         | Print connection and output details (default: false); `-v` enables this option.                                                              |
| `--help`                     | Print usage.                                                                                                                                 |

For `--grpc` and `--verbose`, omitting the value enables the option. Accepted values are `true`/`false`, `on`/`off`, `yes`/`no`, or `1`/`0` (case-insensitive).

Run the offline wrapper with the packaged video:

```sh
./run_bodydetectiontritonclientapp_offline.sh --src_videos=3DBPSampleTrackedBBoxes.mp4 --out_dir=outputs
```

The app reads each stream's frame rate from its video metadata. If the metadata does not expose a valid rate, it tries
to derive it from consecutive frame timestamps and finally falls back to 30 FPS.

Output
------

For every input video, the app writes `<output_tag>_<src_basename>.<output_format>` and
`<output_tag>_<src_basename>.txt` inside `--out_dir`. Here, `<src_basename>` is the input filename without its
directory or extension. The defaults are `--output_tag=output`, `--output_format=mp4`, and `--out_dir=.`;
for example, `videos/clip.mp4` produces `./output_clip.mp4` and `./output_clip.txt`.
The output video includes bounding boxes and labels. Input videos must have distinct basenames to avoid
output filename collisions. The app rejects output video paths that would overwrite an input video.

In tracking mode, the text format is as follows: the first line is the number of distinct track IDs,
followed by whitespace-separated rows containing `frame_id track_id x y w h`. Frame IDs are zero-based; box coordinates
are rounded to two decimal places in pixel units. Tracking mode preserves the SDK track IDs, sorted in ascending order.
Each frame has rows only for tracks detected in that frame. Missing tracks are omitted. For example:

Suppose frame 0 has tracks 0 and 1, and frame 1 has tracks 0, 1, and a new track 2:

```text
3
0 0 100.37 200.82 50.16 80.59
0 1 300.64 150.23 40.78 90.45
1 0 105.29 202.71 50.43 80.86
1 1 305.92 152.48 40.35 90.67
1 2 500.54 250.19 60.83 100.26
```

The first number '3' refers to the number of distinct tracks in the video. 

Raw mode writes whitespace-separated rows containing `frame_id x y w h confidence`, with no header or track-ID column.
Frame IDs are zero-based; box coordinates and confidence scores are rounded to two decimal places. Each detected box gets one
row; frames with no detections have no rows, and a video with no detections produces an empty text file. For example:

```text
0 100.37 200.82 50.16 80.59 0.95
0 300.64 150.23 40.78 90.45 0.87
2 110.58 205.34 50.72 80.91 0.92
```

Raw-mode confidence scores are displayed on the video and included in the text output. Tracking text has no confidence
column. A tracking video with no detections writes only a `0` header.

The offline wrapper accepts an empty raw-mode text file, but requires nonempty video and tracking text outputs.

The app writes both raw and tracking rows directly to their final text files as each frame finishes. Only the distinct
track IDs and one frame's detections are retained in memory. No temporary file is needed.
