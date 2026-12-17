LipSyncApp
==========

This application demonstrates the use of NVIDIA AR SDK's LipSync feature to perform lip-syncing on a video to match an audio file.

Overview
--------

The LipSyncApp requires a video file and an audio file, as specified with command-line arguments, enumerated by executing:
`LipSyncApp.exe --help` (on Windows) or `./LipSyncApp --help` (on Linux).

Required Features
-----------------

This app requires the following features to be installed. Make sure to install them using *install_feature.ps1* (Windows) or
*install_feature.sh* (Linux) in your AR SDK features directory before building it.
- nvARLipSync
- nvARLandmarkDetection
- nvARFaceBoxDetection
- nvARFaceExpressions

Additional Dependencies
-----------------------

In order for the sample app and scripts to work correctly, the following dependencies must be installed for FFmpeg support.

### Windows x64

#### FFmpeg command-line tools

1. Download <ffmpeg-release-essentials.zip> from https://www.gyan.dev/ffmpeg/builds/
2. Unzip the file and locate <ffmpeg.exe> and <ffprobe.exe> in the extracted `bin` folder.
3. Copy <ffmpeg.exe> and <ffprobe.exe> into the same folder as LipSyncApp.exe.

#### OpenCV FFmpeg backend library

1. Download the OpenCV Windows package that matches the OpenCV version used by the sample app. For example, OpenCV 3.4.6 is available from
   https://sourceforge.net/projects/opencvlibrary/files/3.4.6/opencv-3.4.6-vc14_vc15.exe/download
2. Extract the package to a local folder.
3. In the extracted folder, locate the FFmpeg backend DLL in the `opencv\build\bin` folder. The name depends on the OpenCV version, for
   example `opencv_ffmpeg*.dll` or `opencv_videoio_ffmpeg*.dll`.
4. Copy the matching FFmpeg backend DLL into the `external\opencv\x64\bin` folder, which already contains `opencv_world*.dll`.

### Windows ARM64

#### OpenCV FFmpeg backend library

There are no prebuilt OpenCV binaries with FFmpeg support for Windows on ARM, so OpenCV FFMPEG plugin has to be built from source on an
ARM64 machine.
[`external/README.md`](../../external/README.md) walks through the build step by step -- clone OpenCV, unpack the `winarm64` FFmpeg,
configure with the native ARM64 toolchain, build, and deploy. `external/build-opencv-arm64.ps1` automates all of it.

#### FFmpeg command-line tools

The `winarm64` FFmpeg package unpacked during that build also ships the command-line tools: `ffmpeg.exe` and `ffprobe.exe` are in
`external\ffmpeg-arm64\bin`. Copy them next to `LipSyncApp.exe`, or add that `bin` directory to `PATH`. It is a GPL build, so `libx264` is
available for the final mux in `run_lipsyncapp_offline.bat`. No separate download is needed.

### Linux

#### FFmpeg command-line tools and libraries

When using `build_samples.sh`, the required Linux dependencies are installed by the build script.
For manual builds, make sure `ffmpeg` and `ffprobe` are available on `PATH` using your distribution's package manager.

Usage
-----

The `run_lipsyncapp_offline.bat` (Windows) or `run_lipsyncapp_offline.sh` (Linux) script will set up the AR SDK library path and then run
the app to produce an output video file. The output video file will contain the lip-synced video and the original audio.

The script will print the name of the output video file to the console.

### Basic Usage

To run LipSyncApp with the default source video and driving audio:
```bash
# Windows
./run_lipsyncapp_offline.bat
# Linux
./run_lipsyncapp_offline.sh
```

* Default source video is "lipsyncSampleVideo.mp4" from the "samples/resources" directory
* Default driving audio is "lipsyncSampleAudio.wav" (in German) from the "samples/resources" directory
  * For other input languages, bring your own audio file and use the `--language` argument to specify the language
* Default output file is "lipsync_final.mp4" in the current working directory

```bash
# Windows
./run_lipsyncapp_offline.bat [<INPUT_VIDEO>] [<INPUT_AUDIO>] [<OUTPUT_VIDEO>] [<INPUT_ASD_JSONL>]
# Linux
./run_lipsyncapp_offline.sh [<INPUT_VIDEO>] [<INPUT_AUDIO>] [<OUTPUT_VIDEO>] [<INPUT_ASD_JSONL>]
```

#### Input video
- The `INPUT_VIDEO` placeholder above is passed to the `--in_video` argument
- Up to 4096x2160 pixels, up to 60 FPS
- Subject's face must remain visible within the frame
- Minimum face height is 70 pixels; for best results the face region should not exceed 512x512 pixels
- Head rotation is supported; LipSync reduces or disables animation when rotation exceeds 45 degrees left or right, or 25 degrees upward
- Partial occlusion by hands or a microphone is supported; LipSync reduces or disables animation when overall face occlusion exceeds 20%,
  or when individual facial regions (eyes, nose, mouth) are occluded
- Moderate to good lighting condition
- If `--in_asd` is not provided, LipSync will track the largest face in the video

#### Input audio
- The `INPUT_AUDIO` placeholder above is passed to the `--in_audio` argument
- Mono, 16 kHz PCM WAV. `WAVE_FORMAT_EXTENSIBLE` is not supported
- Clean speech with little-to-no background noise is recommended

For example, use FFmpeg to create a compatible file:
```bash
ffmpeg -i input_audio.wav -ac 1 -ar 16000 -c:a pcm_s16le output_audio.wav
```

#### Input active speaker detection JSONL file (optional)
- The `INPUT_ASD_JSONL` placeholder above is passed to the `--in_asd` argument
- Must be a JSONL file produced by ActiveSpeakerDetectionApp's `--out_json` option
- See "Active Speaker Detection Regions" below for more details

### Command Line Arguments

The LipSyncApp supports the following command-line arguments. These can be passed to the app by editing
`run_lipsyncapp_offline.bat` or `run_lipsyncapp_offline.sh` and adding the arguments to the LipSyncApp command line.

#### Basic Arguments

| Argument | Description |
|----------|-------------|
| `--in_video=<path>` | Input video file path (required) |
| `--in_audio=<path>` | Input audio file path (required) |
| `--in_asd=<path>` | ActiveSpeakerDetectionApp JSONL output containing per-frame face regions (optional) |
| `--model_path=<path>` | Directory containing the TRT models (required) |
| `--cache_dir=<path>` | Model cache directory (default: `model_path/cache`). WoA only (e.g. RTX Spark). |
| `--cache_mode={0\|1\|2}` | Model cache mode: `0`=Auto (default), `1`=Disabled, `2`=ForceRegenerate. WoA only (e.g. RTX Spark). |
| `--use_pinned_memory[={true\|false}]` | Use `NVCV_CPU_PINNED` (page-locked) memory for input and output images. Recommended on WoA (iGPU systems; shared CPU/GPU memory) to avoid extra host↔device copies. Default is false. |
| `--out_video=<path>` | Generated output video path. The video is not saved when omitted. |
| `--out=<path>` | Alias for `--out_video`. |
| `--out_file=<path>` | Alias for `--out_video`. |
| `--out_overlay_video=<path>` | `OverlayImage` output video path. The video is not saved when omitted. |
| `--out_overlay_matte=<path>` | `OverlayMatte` output video path. The video is not saved when omitted. |
| `--codec=<fourcc>`                  | FourCC code for the desired codec (default `avc1`). |
| `--log=<file>` | Log SDK errors to file, `"stderr"` or `""` (default: `stderr`) |
| `--log_level=<N>` | Log level: `{0, 1, 2, 3}` = `{FATAL, ERROR, WARNING, INFO}` (default: 1) |
| `--verbose[={true\|false}]` | Enable verbose application output (default: false) |
| `--debug[={true\|false}]` | Print and annotate output video with debug information (default: false) |
| `--language=<N>`             | Specify whether to use a language-specific model for processing, or the generic multi-language model: 0=Generic, 1=German, 2=French, 3=Spanish, 4=Hindi (default: 0) |

The LipSync feature accepts `NVCV_CUDA` or mapped `NVCV_CPU_PINNED` input and output images independently. Pinned
images must be allocated with `cudaHostAllocMapped`; `NvCVImage_Alloc` does this for `NVCV_CPU_PINNED`.

### Overlay Outputs

Use `--out_overlay_video` or `--out_overlay_matte` to save either frame-aligned overlay video independently.
`OverlayMatte` is a grayscale opacity mask: black preserves the original frame, white replaces it with the lip-synced
result, and gray blends the two. `OverlayImage` is the lip-synced color layer, premultiplied by the matte.

Compared to the primary output video, which contains a complete lip-synced video, the Overlay output videos only capture
the pixels that have changed from the original video.

For each pixel and color channel, the relationship between the input, output, and overlay images is:
```text
OutputImage = OverlayImage + (1 - OverlayMatte / 255) * InputImage
```

For example, use `--out_overlay_video=result_overlay_image.mp4` and
`--out_overlay_matte=result_overlay_matte.mp4` to save both overlay outputs. Use `--out_video=result.mp4` to also save
the primary output.

To construct a complete lip-synced video from the Overlay outputs, use FFmpeg to perform the composition:

```bash
ffmpeg -i input.mp4 -i input.wav -i result_overlay_image.mp4 -i result_overlay_matte.mp4 -filter_complex "[0:v]format=gbrp[in];[3:v]format=gray,format=gbrp,negate[m];[2:v]format=gbrp[fg];[in][m]blend=all_mode=multiply,format=gbrp[bg];[bg][fg]blend=all_mode=addition,format=gbrp[out]" -map "[out]" -map 1:a:0 -c:v libx264 -c:a aac -shortest composited.mp4
```

The filters multiply the original by the inverse matte, then add the premultiplied overlay color.
The `gbrp` format keeps this arithmetic in RGB before video encoding.
Do not multiply the overlay color by the matte again.

This uses `input.wav` as the output audio. The input and overlay videos are assumed to have the same frame rate. 
Lossy video encoding and integer rounding can introduce differences from the primary output.

#### Algorithm Tuning Arguments

| Argument | Description |
|----------|-------------|
| `--head_movement_speed=<N>` | Specifies the expected speed of head motion in the input video. The default value is 0.<br>- `0`: slow<br>- `1`: fast
| `--bypass_factor=<[0.0,..1.0]>` | Specifies the bypass factor, a value between 0.0 and 1.0 for partial bypass.<br>- `0.0`: effect fully enabled<br>- `1.0`: effect fully bypassed (default: 0.0) |
| `--roi_rect=<x,y,w,h>` | Specifies a region of interest rectangle as x,y,width,height (no space allowed after comma). If this is specified, face detection will only be applied to this region. |
| `--roi_skip_fd[={true\|false}]` | If `--roi_rect` is specified, this flag specifies whether to skip face detection and use the ROI rectangle directly as the face bounding box (default: false) |

#### Active Speaker Detection Regions

Use `--in_asd` to pass the JSONL file produced by ActiveSpeakerDetectionApp's `--out_json` option:

```bash
./LipSyncApp --in_video=<video> --in_audio=<audio> --in_asd=<active-speaker-output.jsonl>
```

LipSyncApp passes every detection in each JSON frame to the LipSync feature as a face bounding box, preserving its
tracking ID, audio ID, and speaking state. JSON frame indices must be contiguous, start at zero, and cover exactly the
same number of frames as the input video. Empty `detections` arrays are supported. Multiple faces may be present but only one speaking
region is selected for LipSync at a time.

`--in_asd` cannot be combined with `--roi_rect`, enabled `--roi_skip_fd`, nonzero `--bypass_factor`, or
`--extend_short_video`.

#### Handling Video and Audio Duration Mismatches

If the video and audio input files have different duration, by default the sample app will stop processing when the shortest input finishes.
To change this behavior, you can edit `run_lipsyncapp_offline.bat` or `run_lipsyncapp_offline.sh` and add arguments to the LipSyncApp
command as follows:

| Argument                            | Description |
|-------------------------------------|-------------|
| `--extend_short_video=<str>`        | Specifies the desired behavior when the input video is shorter than the input audio<br>- `off`: Truncate the output when the input video ends (default).<br>- `forward_loop`: Extend the video by restarting it from the beginning.<br>- `reverse_loop`: Extend the video by reversing it and playing frames backward from the end. |
| `--extend_short_audio=<str>`        | Specifies the desired behavior when the input audio is shorter than the input video<br>- `off`: Truncate the output when the input audio ends (default).<br>- `silence`: Extend the audio by adding silence. |
