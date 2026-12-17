NVIDIA AR SDK Samples
=====================

Overview
--------

The NVIDIA Augmented Reality SDK (AR SDK) is a comprehensive collection of AI-powered features for real-time modeling and tracking of human faces and bodies from video.

The AR SDK enables developers to build state-of-the-art video processing applications with AI-powered features, such as body pose estimation, face detection, landmark tracking, gaze redirection, and facial expressions. The SDK is powered by NVIDIA graphics processing units (GPUs) with Tensor Cores, supporting high throughput and low latency processing.

This repository contains lightweight sample applications showcasing AR SDK features. The applications process real-time webcam or video streams via the SDK, with processing varying by application. The source code demonstrates SDK usage.

<p align="center">
<img src="resources/reference_images/ar_001.png" alt="Face tracking" width="320" height="180"/>
<img src="resources/reference_images/ar_002.png" alt="Face landmark tracking - 68 pts" width="320" height="180" />
</p><p align="center">
<img src="resources/reference_images/ar_003.png" alt="Face landmark tracking - 126 pts" width="320" height="180"/>
<img src="resources/reference_images/ar_004.png" alt="Face mesh" width="320" height="180"/>
</p>
</p><p align="center">
<img src="resources/reference_images/ar_005.png" alt="Body Pose estimation" width="480" height="270"/>
</p><p align="center">
<img src="resources/reference_images/ar_006.png" alt="Eye contact" width="640" height="237"/>
</p><p align="center">
<img src="resources/reference_images/ar_007.png" alt="Face Expression Estimation" width="640" height="175"/>
</p>

Requirements
------------

Refer to the [Get Started on Windows](https://docs.nvidia.com/maxine/ar/latest/WindowsARSDK/Windows.html)
and [Get Started on Linux](https://docs.nvidia.com/maxine/ar/latest/LinuxARSDK/Linux.html) sections of the
[AR SDK Documentation](https://docs.nvidia.com/maxine/ar/index.html) for the list of supported GPUs, operating systems, and NVIDIA graphics driver versions.

Setup
-----

### Prerequisites

In order to access and compile the sample applications, the following prerequisites must be installed:

- Git: https://git-scm.com/install/
- Git LFS: https://github.com/git-lfs/git-lfs#installing. Git LFS is required for the bundled sample media.
- CMake v3.21 or later: https://cmake.org/download/
- FFmpeg command-line tools (`ffmpeg` and `ffprobe` on `PATH`), required by sample scripts that extract or mux audio.

#### Windows

- Microsoft Visual Studio 2022 (MSVC17.0) or later: https://visualstudio.microsoft.com/downloads/
  - Ensure the **Desktop development with C++** workload is selected and installed
  - On Windows on Arm (ARM64), use Visual Studio 2022 version 17.4 or later, the first version that builds natively on ARM64

### NVIDIA AR SDK

In order to build and run the sample applications, the NVIDIA AR SDK must be installed.

The AR SDK is comprised of the SDK Core and a set of optional features that can be downloaded and installed individually.
The SDK Core and features are distributed through the NVIDIA GPU Cloud (NGC) platform.

The SDK Core includes the API headers, library files, and runtime dependencies. It does not include the libraries
and models that are required to run any of the features. Once installed, the SDK Core provides a script to fetch and
install features from NGC.

To install the SDK Core and features, navigate to the [AR SDK Documentation](https://docs.nvidia.com/maxine/ar/index.html)
and follow the installation instructions for [Windows](https://docs.nvidia.com/maxine/ar/latest/WindowsARSDK/InstalltheARSDK.html)
or [Linux](https://docs.nvidia.com/maxine/ar/latest/LinuxARSDK/InstalltheARSDK.html).

#### AR SDK Features

Each sample application requires a particular set of AR SDK features to be installed. See the README.md file in each
sample application directory for details of the features required for that application.

### Accessing the sample code

Clone using git:
  - `git clone git@github.com:NVIDIA-Maxine/AR-SDK-Samples.git`
  - `cd AR-SDK-Samples`

Verify Git LFS is available before pulling the sample assets:
  - `git lfs version`

Initialize Git LFS and download the sample assets:
  - `git lfs install`
  - `git lfs pull`

### Using AI coding agents

This repository includes [Agent Skills](https://agentskills.io) in `skills/` that help AI coding agents
install the AR SDK, run the sample applications, add AR SDK features to your own applications, and troubleshoot
errors. The skills support the same platforms as the SDK; see [Requirements](#requirements).

| Skill                                                                | Use it when you want to                                           |
| -------------------------------------------------------------------- | ----------------------------------------------------------------- |
| [`ai4m-ar-sdk-setup`](skills/ai4m-ar-sdk-setup/SKILL.md)               | Install the AR SDK and its features, and build the samples        |
| [`ai4m-ar-sdk-run`](skills/ai4m-ar-sdk-run/SKILL.md)                   | Run a sample application on your own video, image, or webcam      |
| [`ai4m-ar-sdk-dev`](skills/ai4m-ar-sdk-dev/SKILL.md)                   | Add AR SDK features to your own C or C++ application              |
| [`ai4m-ar-sdk-troubleshoot`](skills/ai4m-ar-sdk-troubleshoot/SKILL.md) | Diagnose build errors, crashes, wrong output, or slow performance |

If you haven't installed the AR SDK yet, start with `ai4m-ar-sdk-setup`, which walks you through installing the SDK and
the features each sample requires.

#### Install the skills

The agent skills are in the `skills/` folder. From the repository root, copy them
into the folder used by your agent:

**Codex** and other agents that read `.agents/skills/`:

Windows (Command Prompt):

```bat
xcopy skills\* .agents\skills\ /E /I /Y
```

Linux:

```sh
mkdir -p .agents/skills
cp -R skills/. .agents/skills/
```

**Claude Code**, which reads `.claude/skills/`:

Windows (Command Prompt):

```bat
xcopy skills\* .claude\skills\ /E /I /Y
```

Linux:

```sh
mkdir -p .claude/skills
cp -R skills/. .claude/skills/
```

#### Try it out

- "Set up the AR SDK on my Windows 11 machine and build FaceTrackApp."
- "Draw the facial landmarks on my_video.mp4 and save the result as a new video."
- "Add face landmark detection to my existing CMake project on Windows."
- "CMake says FaceTrackApp is skipped because a required feature is missing. How do I fix it?"

Each skill is signed (`skill.oms.sig`) and includes a `skill-card.md` that describes what it does.

Building and running
--------------------

By default, CMake will build all sample applications whose required features are installed.
Any sample application that does not have all of its required features installed will be skipped.

**Note:** Some sample applications have additional requirements beyond those mentioned here.
See the README.md in each individual application directory for specific requirements.

### Build applications - Windows - Command prompt

In a Visual Studio 2022 Developer Command Prompt:

```
cd AR-SDK-Samples
cmake.exe -S . -B build -G "Visual Studio 17 2022" -DARSDK_ROOT=</path/to/AR_SDK>
cmake.exe --build build --config Release
```

Replace `</path/to/AR_SDK>` with the root path of your AR SDK installation.

### Build applications - Windows on Arm - Command prompt

On a Windows on Arm (ARM64) machine, in a Developer Command Prompt for your installed Visual Studio version:

```
cd AR-SDK-Samples
cmake.exe -S . -B build -DARSDK_ROOT=</path/to/AR_SDK>
cmake.exe --build build --config Release
```

CMake selects the newest installed Visual Studio and targets ARM64 natively. To pin a specific version, add
`-G "Visual Studio 17 2022"` or `-G "Visual Studio 18 2026"`.

### Run applications - Windows - Command prompt

To run the sample applications, use the provided wrapper scripts `run_<app name>_<mode>.bat`, which set required
environment variables and run the application.

For example, to run FaceTrackApp with webcam input, built in Release configuration:

```
cd build\apps\FaceTrackApp\Release
run_facetrackapp_webcam.bat
```

**Non-ASCII file names:** For non-ASCII file paths, switch the console to UTF-8 (code page 65001) before running
the launcher:

```
chcp 65001
run_<name>.bat
```

### Build applications - Windows - GUI

1. From Windows Start menu, open CMake GUI
   - In "Where is the source code:" select the path to AR-SDK-Samples
   - In "Where to build the binaries:" select the path to AR-SDK-Samples/build
2. Click "Configure"
3. Set the variable `ARSDK_ROOT` to the location where the AR SDK is installed
4. Click "Configure" again
5. Click "Generate"
6. Click "Open Project" to open the generated solution file in Visual Studio
7. In Visual Studio: *Build -> Build Solution*, (or **Ctrl+Shift+B**)

### Run applications - Windows - GUI

For example, to run FaceTrackApp:

1. Right click **FaceTrackApp** in the Solution Explorer of Visual Studio
2. Set as Startup Project
3. Run **Local Windows Debugger** 


### Build applications - Linux - Terminal

For convenience, use the script `build_samples.sh` to install required dependencies and build all sample applications.
The script should not be run as root; it will prompt for elevated privileges to install dependencies, if necessary.
The script will also prompt for the desired location to build the sample applications, which is set to `~/mysamples` by default.

```
cd AR-SDK-Samples
./build_samples.sh
```

### Run applications - Linux - Terminal

To run the sample applications, use the provided wrapper scripts `run_<app name>_<mode>.sh`, which set required
environment variables and run the application.

For example, to run FaceTrackApp with webcam input, built in the default location of `~/mysamples`:

```
cd ~/mysamples/build/apps/FaceTrackApp
run_facetrackapp_webcam.sh
```


Triton - Linux Only
-------------------

Triton client applications are applications that communicate with an NVIDIA Triton Inference Server allowing off-client inference processing. The Triton backend application comes with the SDK and needs to run in a separate process from the client sample applications in this repository.

To set up the Triton server, follow the instructions on [Triton Installation](https://docs.nvidia.com/maxine/triton/latest/GetStarted/InstallServerandSDK.html)

### Building the Triton Client Applications

To build Triton client applications, pass the flag `-DENABLE_TRITON=ON` to the CMake command during configuration. The flag will be enabled by default when running the `build_samples.sh` script on Linux.

### Run the Triton Server

Before running the sample applications, you must start the
Triton server by running the ``run_triton_server.sh`` script in the server
package. Refer to the [Triton Installation](https://docs.nvidia.com/maxine/triton/latest/GetStarted/InstallServerandSDK.html)
section of the Triton documentation for more details.

### Run the Triton Client Applications

The sample applications need to be run as a separate process from the server. When
running manually, the server and the sample applications can be run
on separate terminals or using utilities such as tmux.

Most features have a corresponding Triton client app. For example, FaceTrackTritonClientApp
can be used to run Face Detection and Landmark Detection. Similarly, EyeContactTritonClient
can be used to run the Eye Contact features.

See README.md in each Triton client app directory for details on how to run the corresponding app.

Saving the Output Video in a Lossless Format
--------------------------------------------

You can use a lossless codec, such as the Ut Video Codec, to save output video from the sample applications without compression artifacts. For example, to save an output video with the Ut codec, specify the option `--codec=ULY0` in the command-line arguments of the application.

Windows on Arm (WoA, such as RTX Spark)
---------------------------------------

On **Windows on Arm (WoA, e.g. RTX Spark)**, the following sample apps support model runtime caching:

- `FaceTrackApp` (Face Box Detection, Landmark Detection)
- `ExpressionApp` (Face Expressions)
- `GazeRedirectionApp` (Gaze Redirection / Eye Contact)
- `LipSyncApp` (Lip Sync)
- `ActiveSpeakerDetectionApp` (Active Speaker Detection)
- `BodyPose3DApp` (3D Body Pose Estimation)
- `legacy/BodyTrackApp` (Body Detection / Body Pose, legacy)

### Model cache (WoA only)

On WoA, portable inference engines finish optimization on the device via JIT. The **first** load of each model can take about **~5 seconds per model** while a `.cache` file is written. Later launches reuse the cache and load much faster; inference quality is unchanged.

- Default cache location: `{model_path}/cache/` (or `{model_dir}/cache/` where that flag is used)
- Optional flags (WoA only, e.g. RTX Spark): `--cache_dir=<path>`, `--cache_mode={0|1|2}` where `0`=Auto (default), `1`=Disabled, `2`=ForceRegenerate

See each app's README for the exact flag list.

### CUDA graphs and pinned memory (performance on WoA)

Where exposed by a sample app:

- `--use_cuda_graph` — enables CUDA graphs to reduce per-frame kernel launch overhead (`GazeRedirectionApp`)
- `--use_pinned_memory` — allocates input/output images as `NVCV_CPU_PINNED`. On WoA (iGPU systems) the CPU and GPU share memory, so pinned buffers avoid unnecessary host↔device copies (`FaceTrackApp`, `ExpressionApp`, `GazeRedirectionApp`, `LipSyncApp`, `ActiveSpeakerDetectionApp`, `BodyPose3DApp`, `BodyTrackApp`)

Prefer these options for steady-state performance when running the corresponding samples on WoA.

Common Issues
-------------

### App won't start

If the apps cannot find required libraries, they may not run. Please ensure you run the apps using the provided wrapper
scripts, named `run_<app name>_<mode>.bat` (Windows) or `run_<app name>_<mode>.sh` (Linux). These scripts will set up
environment variables required to run the app, and ensure required libraries for the SDK and dependencies can be loaded.

### Missing Feature Installations

If CMake complains with a warning message:
```
Required feature <feature name> is not available.
```
or
```
REQUIRED FEATURE: <feature name> VERSION: <version> is not available.
```
followed by
```
Skipping <app name>.
```
Make sure that the latest version of the feature is installed (see section on Features under Setup).

Note that it is possible to build a subset of the sample apps by installing a subset of all features, say only the ones that are required for the sample app you want to build.

### Missing Git LFS

An error like:

`moov atom not found`, followed by
`Error: Could not open video`, is likely due to OpenCV trying to interpret temporary text files as video. These larger files are maintained using git-lfs, which needs to be installed and initialized in the repository for any of the applications to be able to load the provided sample videos. See the section on **Accessing the sample code** to initialize git-lfs.

If CMake reports that a sample asset is still a Git LFS pointer file, install Git LFS and run:

```bash
git lfs install
git lfs pull
```

### Video codec error

The video codec error message from OpenCV when running the applications in offline mode can be ignored. OpenCV should fall back to the default codec on both Windows and Linux. Some example error messages could be:
"Could not open codec 'libopenh264': Unspecified error"
"OpenCV: FFMPEG: tag 0x34363248/'H264' is not supported with codec id 27 and format 'mp4 / MP4 (MPEG-4 Part 14)'"

Documentation
-------------

Please refer to the online documentation guides
- [NVIDIA AR SDK User Guide](https://docs.nvidia.com/maxine/ar/index.html)
- [NVIDIA Triton Inference Guide](https://docs.nvidia.com/maxine/triton/index.html)
- [NvCVImage API Guide](https://docs.nvidia.com/maxine/nvcvimage/index.html)

License
-------

- **Software license** - Refer to [LICENSE](LICENSE)
- **Agent skills license** - Files under `skills/`: Refer to [skills/LICENSE](skills/LICENSE)
- **Third party licenses** - Refer to [external/ThirdPartyLicenses.txt](external/ThirdPartyLicenses.txt)
- **Sample data** - Refer to [resources/NVIDIA Sample Data License (2025.10.22).pdf](resources/NVIDIA%20Sample%20Data%20License%20(2025.10.22).pdf)
