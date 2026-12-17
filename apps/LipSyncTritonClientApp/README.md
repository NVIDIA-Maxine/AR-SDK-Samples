LipSyncTritonClientApp
======================

The LipSyncTritonClientApp is a sample app for the Triton-enabled AR SDK. It runs LipSync on a Triton server and can process multiple video
and audio pairs in one batch.

Overview
--------

The app requires comma-separated lists of source videos and audio files, plus optional Active Speaker Detection (ASD) JSONL files.

Start a Triton server first (see the base README.md). List all flags with `./LipSyncTritonClientApp --help`.

Required Features
-----------------

This app requires the following features to be installed. Make sure to install them using *install_feature.ps1* (Windows) or
*install_feature.sh* (Linux) in your AR SDK features directory before building it.
- nvARLipSync

Additional Dependencies
-----------------------

In order for the sample app and scripts to work correctly, `ffmpeg` and `ffprobe` must be available on `PATH`.
When using `build_samples.sh`, the required Linux dependencies are installed by the build script.
For manual builds, install FFmpeg using your distribution's package manager.

Usage
-----

The `run_lipsynctritonclientapp_offline.sh` script sets up the AR SDK library path, runs LipSyncTritonClientApp, muxes each result with its
source audio, and fixes output metadata. App flags are forwarded to the executable, subject to the output constraints below.

The number of source videos must equal the number of source audio files. Each pair is lip-synced independently. For input `vid1.mp4`, the
script typically produces `vid1_output.<extension>` in the current working directory (same extension as the source video).

### Basic Usage

```bash
# Single video and audio file
./run_lipsynctritonclientapp_offline.sh --src_videos=vid1.mp4 --src_audios=audio1.wav

# Multiple videos and audio files (same resolution and frame rate)
./run_lipsynctritonclientapp_offline.sh --src_videos=vid1.mp4,vid2.mp4,vid3.mp4 --src_audios=audio1.wav,audio2.wav,audio3.wav

# Optional ASD JSONL files, one per source video in the same order
./run_lipsynctritonclientapp_offline.sh --src_videos=vid1.mp4 --src_audios=audio1.wav --src_asd=vid1.jsonl
```

General form:

```bash
./run_lipsynctritonclientapp_offline.sh --src_videos=<video1[,video2,...]> --src_audios=<audio1[,audio2,...]> [--src_asd=<regions1[,regions2,...]>] [additional app flags]
```

The run script writes an intermediate `{basename}_output.avi` from the app, then muxes and re-encodes to
`{basename}_output.<source-extension>`.

Use custom `--output_name_tag` and `--output_format` values only when running the app directly. The script expects the default `output` tag
and AVI intermediate files.

#### Input video

- Passed via `--src_videos` as a comma-separated list with no spaces after commas
- All source videos in a batch must have the same resolution and the same frame rate
- Up to 4096x2160 pixels, up to 60 FPS
- Subject's face must remain visible within the frame
- Minimum face height is 70 pixels; for best results the face region should not exceed 512x512 pixels
- Head rotation is supported; LipSync reduces or disables animation when rotation exceeds 45 degrees left or right, or 25 degrees upward
- Partial occlusion by hands or a microphone is supported; LipSync reduces or disables animation when overall face occlusion exceeds 20%, or
  when individual facial regions (eyes, nose, mouth) are occluded
- Moderate to good lighting condition
- If `--src_asd` is not provided, LipSync will track the largest face in the video

#### Input audio

- Passed via `--src_audios` as a comma-separated list with no spaces after commas
- Mono, 16 kHz PCM WAV. `WAVE_FORMAT_EXTENSIBLE` is not supported
- Clean speech with little-to-no background noise is recommended

For example, use FFmpeg to create a compatible file:

```bash
ffmpeg -i input_audio.wav -ac 1 -ar 16000 -c:a pcm_s16le output_audio.wav
```

#### Input active speaker detection JSONL files (optional)

- Passed via `--src_asd` as a comma-separated list with no spaces after commas
- When used, there must be one JSONL file per source video, in the same order as `--src_videos`
- Each file must be produced by ActiveSpeakerDetectionApp's `--out_json` option
- See "Active Speaker Detection Regions" below for more details

### Command Line Arguments

LipSyncTritonClientApp supports the following command-line arguments. Pass them through `run_lipsynctritonclientapp_offline.sh`, subject to
the output constraints above, or run `./LipSyncTritonClientApp` directly after sourcing `. ./setup_env.sh` in the same shell.

#### Basic Arguments

| Argument                     | Description |
|------------------------------|-------------|
| `--verbose[={true\|false}]`  | Print verbose information (default `false`). |
| `--url=<URL>`                | URL to the Triton server (default `localhost:8001`). |
| `--grpc[={true\|false}]`     | Use gRPC for data transfer to the Triton server instead of CUDA shared memory (default `false`). |
| `--log=<file>`               | Log SDK errors to a file, `"stderr"` or `""` (default `"stderr"`). |
| `--log_level=<N>`            | The desired log level: `{0, 1, 2}` = `{FATAL, ERROR, WARNING}`, respectively (default `1`). |
| `--src_videos=<src1[, ...]>` | Comma-separated list of source video files (required). All must have identical resolution and frame rate. |
| `--src_audios=<src1[, ...]>` | Comma-separated list of source audio files (required). Count must match `--src_videos`. |
| `--src_asd=<src1[, ...]>`    | Optional comma-separated list of ActiveSpeakerDetectionApp JSONL files. Count must match `--src_videos` when provided. |
| `--output_name_tag=<string>` | A string appended to each input video basename to create output file names (default `"output"`). Custom values require direct app execution. |
| `--output_codec=<fourcc>`    | FourCC code for the desired codec (default `"avc1"` — H.264). The offline run script supplies `ULRG` for the intermediate AVI unless overridden by a forwarded flag. |
| `--output_format=<format>`   | Format of the app output video: `mp4` or `avi` (default `"mp4"`). The offline run script requires `avi`; custom values require direct app execution. |
| `--output_overlay[={true\|false}]` | Save optional `OverlayMatte` and `OverlayImage` streams with `_overlay_matte` and `_overlay_image` suffixes (default `false`). |
| `--head_movement_speed=<N>`  | Specifies the expected speed of head motion in the input video. The default value is 0.<br>- `0`: slow<br>- `1`: fast |
| `--language=<N>`             | Specify whether to use a language-specific model for processing, or the generic multi-language model: 0=Generic, 1=German, 2=French, 3=Spanish, 4=Hindi (default: 0) |

### Overlay Outputs

Set `--output_overlay=true` to save two frame-aligned overlay videos in addition to each primary output.
`OverlayMatte` is a grayscale opacity mask: black preserves the original frame, white replaces it with the lip-synced
result, and gray blends the two. `OverlayImage` is the lip-synced color layer, premultiplied by the matte.

Compared to the primary output video, which contains a complete lip-synced video, the Overlay output videos only capture
the pixels that have changed from the original video.

For each pixel and color channel, the relationship between the input, output, and overlay images is:

```text
OutputImage = OverlayImage + (1 - OverlayMatte / 255) * InputImage
```

Overlay paths include `_overlay_matte` and `_overlay_image` after the output name tag. For example, the default
output tag for `vid1.mp4` creates `vid1_output_overlay_matte.mp4` and `vid1_output_overlay_image.mp4`.

To construct a complete lip-synced video from the Overlay outputs, use FFmpeg to perform the composition:

```bash
ffmpeg -i vid1.mp4 -i audio1.wav -i vid1_output_overlay_image.mp4 -i vid1_output_overlay_matte.mp4 -filter_complex "[0:v]format=gbrp[in];[3:v]format=gray,format=gbrp,negate[m];[2:v]format=gbrp[fg];[in][m]blend=all_mode=multiply,format=gbrp[bg];[bg][fg]blend=all_mode=addition,format=gbrp[out]" -map "[out]" -map 1:a:0 -c:v libx264 -c:a aac -shortest vid1_composited.mp4
```

The filters multiply the original by the inverse matte, then add the premultiplied overlay color.
The `gbrp` format keeps this arithmetic in RGB before video encoding.
Do not multiply the overlay color by the matte again.

This uses `audio1.wav` as the output audio. The input and overlay videos are assumed to have the same frame rate.
Lossy video encoding and integer rounding can introduce differences from the primary output.

#### Active Speaker Detection Regions

Use `--src_asd` to pass one ActiveSpeakerDetectionApp JSONL file per source video, in the same order as `--src_videos`:

```bash
./run_lipsynctritonclientapp_offline.sh \
  --src_videos=vid1.mp4,vid2.mp4 \
  --src_audios=audio1.wav,audio2.wav \
  --src_asd=vid1.jsonl,vid2.jsonl
```

LipSyncTritonClientApp passes every detection in each JSON frame to the LipSync feature as a face bounding box,
preserving its tracking ID, audio ID, and speaking state. For each stream, JSON frame indices must be contiguous,
start at zero, and cover exactly the same number of frames as that source video. Empty `detections` arrays are
supported. Multiple faces may be present in each stream, but only one speaking region per stream is selected for LipSync at a time.

Either omit `--src_asd` for the whole batch (largest-face tracking on every stream) or supply a JSONL file for every
stream in the batch. Partial lists are not supported.
