/*
 * SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: MIT
 *
 * Permission is hereby granted, free of charge, to any person obtaining a
 * copy of this software and associated documentation files (the "Software"),
 * to deal in the Software without restriction, including without limitation
 * the rights to use, copy, modify, merge, publish, distribute, sublicense,
 * and/or sell copies of the Software, and to permit persons to whom the
 * Software is furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in
 * all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL
 * THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
 * FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
 * DEALINGS IN THE SOFTWARE.
 */

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <algorithm>
#include <cassert>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <ctime>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "asdReader.h"
#include "nvAR.h"
#include "nvARLipSync.h"
#include "nvAR_defs.h"
#include "nvCVOpenCV.h"
#include "opencv2/core/utils/filesystem.hpp"
#include "opencv2/opencv.hpp"
#include "unicodeUtf8Utils.h"
#include "waveReadWrite.h"

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

#if CV_MAJOR_VERSION >= 4
#define CV_CAP_PROP_FRAME_WIDTH cv::CAP_PROP_FRAME_WIDTH
#define CV_CAP_PROP_FRAME_HEIGHT cv::CAP_PROP_FRAME_HEIGHT
#define CV_CAP_PROP_FPS cv::CAP_PROP_FPS
#define CV_CAP_PROP_FRAME_COUNT cv::CAP_PROP_FRAME_COUNT
#define CV_WINDOW_AUTOSIZE cv::WINDOW_AUTOSIZE
#endif

#ifdef _MSC_VER
#define strcasecmp _stricmp
#endif /* _MSC_VER */

/********************************************************************************
 * Command-line arguments
 ********************************************************************************/
static const char* kExtendOff = "off";
static const char* kExtendVideoForward = "forward_loop";
static const char* kExtendVideoReverse = "reverse_loop";
static const char* kExtendAudioSilence = "silence";
static constexpr int kHelpRequested = -1;

// clang-format off
bool          FLAG_debug = false,
              FLAG_verbose = false,
              FLAG_usePinnedMemory = false,
              FLAG_captureOutputs = true,              // retained for command-line compatibility
              FLAG_enableLookAway = false,
              FLAG_roiSkipFaceDetect = false;
unsigned      FLAG_headMovementSpeed = 0,              // set to default value for Head Movement Speed (SLOW)
              FLAG_language = 0,
              FLAG_cacheMode = 0;
unsigned      FLAG_logLevel = NVCV_LOG_ERROR;
double        FLAG_bypassFactor = 0.0f;
std::string   FLAG_inVid,
              FLAG_inAudio,
              FLAG_inAsd,
              FLAG_outVideo,
              FLAG_outOverlayVideo,
              FLAG_outOverlayMatte,
              FLAG_modelPath,
              FLAG_cacheDir,
              FLAG_extendVideo = kExtendOff,
              FLAG_extendAudio = kExtendOff,
              FLAG_captureCodec = "avc1",
              FLAG_inBgImg,
              FLAG_log = "stderr",
              FLAG_roiRect;
// clang-format on

bool CheckResult(NvCV_Status nvErr, unsigned line) {
  if (NVCV_SUCCESS == nvErr) return true;
  std::cout << "ERROR: " << NvCV_GetErrorStringFromCode(nvErr) << ", line " << line << std::endl;
  return false;
}

#define BAIL(err, code) \
  do {                  \
    err = code;         \
    goto bail;          \
  } while (0)

#define BAIL_IF_ERR(err) \
  do {                   \
    if (0 != (err)) {    \
      goto bail;         \
    }                    \
  } while (0)

#define BAIL_IF_NVERR(nvErr, err, code)  \
  do {                                   \
    if (!CheckResult(nvErr, __LINE__)) { \
      err = code;                        \
      goto bail;                         \
    }                                    \
  } while (0)
#define RETURN_APPERR_IF_NVERR(nv_err, app_err)         \
  do {                                                  \
    if (!CheckResult(nv_err, __LINE__)) return app_err; \
  } while (0)
/********************************************************************************
 * Usage
 ********************************************************************************/

static void Usage() {
  // todo: clear the misuse of square and curly braces
  printf(
      "LipSyncApp <args...>\n"
      "where <args...> is one or more of\n"
      " --verbose[=(true|false)]              report interesting info\n"
      " --debug[=(true|false)]                report debugging info\n"
      " --log=<file>                          log SDK errors to a file, \"stderr\" or \"\" (default stderr)\n"
      " --log_level=<N>                       the desired log level: {0, 1, 2, 3} = {FATAL, ERROR, WARNING, INFO}, "
      "respectively (default 1)\n"
      " --model_path=<path>                   specify the directory containing the TRT models\n"
      " --cache_dir=<path>                    model cache directory (default: model_path/cache) [WoA only, e.g. RTX "
      "Spark]\n"
      " --cache_mode=(0|1|2)                  model cache mode: 0=Auto, 1=Disabled, 2=ForceRegenerate (default 0) [WoA "
      "only, e.g. RTX Spark]\n"
      " --use_pinned_memory                   use NVCV_CPU_PINNED memory for input and output images.\n"
      " --codec=<fourcc>                      FOURCC code for the desired codec (default H264)\n"
      " --in_video=<file>                     specify the input video file\n"
      " --in_audio=<file>                     specify the input audio file.\n"
      " --in_asd=<file>                       specify ActiveSpeakerDetectionApp JSONL regions\n"
      " --roi_rect=<x,y,w,h>                  specify the region of interest rectangle as x,y,width,height (no space "
      "allowed after comma) \n"
      " --roi_skip_fd[=(true|false)]          specify true to skip face detection and use the ROI rectangle as the "
      "face bounding box "
      "(default is false (perform face detection on ROI))\n"
      " --bypass_factor=<[0.0,..1.0]>         specify the bypass factor, value in between 0.0 and 1.0 for partial "
      "bypass."
      "0.0 = effect fully enabled, 1.0 = effect fully bypassed (default 0.0)\n"
      " --out=<file>                          alias for --out_video\n"
      " --out_file=<file>                     alias for --out_video\n"
      " --out_video=<file>                    specify the generated output video file; omit to disable\n"
      " --out_overlay_video=<file>            specify the OverlayImage output video file; omit to disable\n"
      " --out_overlay_matte=<file>            specify the OverlayMatte output video file; omit to disable\n"
      " --extend_short_video=<str>            desired behavior when the input video is shorter than the input audio "
      "(default off):\n"
      "                                         off - truncate the output when the input video ends\n"
      "                                         forward_loop - extend the video by restarting it from the "
      "beginning\n"
      "                                         reverse_loop - extend the video by reversing it and playing frames "
      "backwards from the end. Warning: This may increase execution time compared to forward_loop.\n"
      " --extend_short_audio=<str>            desired behavior when the input audio is shorter than the input video "
      "(default off):\n"
      "                                         off - truncate the output when the input audio ends\n"
      "                                         silence - extend the audio by adding silence\n"
      " --head_movement_speed=<N>             specify the expected speed of head motion in the input video: 0=SLOW, "
      "1=FAST. Default: 0 (SLOW).\n"
      " --language=<N>                        specify whether to use a language-specific model for processing, or the "
      "generic multi-language model: 0=Generic, 1=German, 2=French, 3=Spanish, 4=Hindi (default: 0 (Generic))\n");
}

static bool GetFlagArgVal(const char* flag, const char* arg, const char** val) {
  if (*arg != '-') {
    return false;
  }
  while (*++arg == '-') {
    continue;
  }
  const char* s = strchr(arg, '=');
  if (s == NULL) {
    if (strcmp(flag, arg) != 0) {
      return false;
    }
    *val = NULL;
    return true;
  }
  unsigned n = (unsigned)(s - arg);
  if ((strlen(flag) != n) || (strncmp(flag, arg, n) != 0)) {
    return false;
  }
  const char* v = s + 1;
  while (std::isspace(static_cast<unsigned char>(*v))) ++v;  // Ignore leading whitespace
  if (*v == '\0') {
    printf("ERROR: Value is missing for flag: \"%s\"\n", flag);
    return false;
  }
  *val = v;
  return true;
}

static bool GetFlagArgVal(const char* flag, const char* arg, std::string* val) {
  const char* val_str;
  if (!GetFlagArgVal(flag, arg, &val_str)) return false;
  val->assign(val_str ? val_str : "");
  return true;
}

static bool GetFlagArgVal(const char* flag, const char* arg, bool* val) {
  const char* val_str;
  bool success = GetFlagArgVal(flag, arg, &val_str);
  if (success) {
    *val = (val_str == NULL || strcasecmp(val_str, "true") == 0 || strcasecmp(val_str, "on") == 0 ||
            strcasecmp(val_str, "yes") == 0 || strcasecmp(val_str, "1") == 0);
  }
  return success;
}

bool GetFlagArgVal(const char* flag, const char* arg, long* val) {
  const char* valStr;
  bool success = GetFlagArgVal(flag, arg, &valStr);
  if (!success) return false;
  char* end = nullptr;
  long v = strtol(valStr, &end, 0);  // accommodate 123 decimal, 0x123 hex and 0123 octal
  if (end == valStr || *end != '\0') {
    printf("ERROR: Invalid integer value for flag: \"%s\"\n", flag);
    return false;
  }
  *val = v;
  return true;
}

static bool GetFlagArgVal(const char* flag, const char* arg, unsigned* val) {
  long long_val;
  bool success = GetFlagArgVal(flag, arg, &long_val);
  if (!success) return false;
  if (long_val < 0) {
    printf("ERROR: Value for flag: \"%s\" cannot be negative\n", flag);
    return false;
  }
  *val = (unsigned)long_val;
  return true;
}

static bool GetFlagArgVal(const char* flag, const char* arg, int* val) {
  long longVal;
  bool success = GetFlagArgVal(flag, arg, &longVal);
  if (success) *val = (int)longVal;
  return success;
}

bool GetFlagArgVal(const char* flag, const char* arg, double* val) {
  const char* valStr;
  bool success = GetFlagArgVal(flag, arg, &valStr);
  if (success) *val = valStr ? strtod(valStr, nullptr) : 1.0;
  return success;
}

/********************************************************************************
 * StringToFourcc
 ********************************************************************************/

static int StringToFourcc(const std::string& str) {
  union chint {
    int i;
    char c[4];
  };
  chint x = {0};
  for (int n = (str.size() < 4) ? (int)str.size() : 4; n--;) x.c[n] = str[n];
  return x.i;
}

/********************************************************************************
 * ParseMyArgs
 ********************************************************************************/
static int ParseMyArgs(int argc, char** argv) {
  // query NVAR_MODEL_DIR environment variable first before checking the command line arguments
  const char* model_path = getenv("NVAR_MODEL_DIR");
  if (model_path) {
    FLAG_modelPath = model_path;
  }

  int errs = 0;
  for (--argc, ++argv; argc--; ++argv) {
    bool help;
    const char* arg = *argv;
    if (arg[0] != '-') {
      continue;
    } else if ((arg[1] == '-') &&                                                      //
               (GetFlagArgVal("verbose", arg, &FLAG_verbose) ||                        //
                GetFlagArgVal("debug", arg, &FLAG_debug) ||                            //
                GetFlagArgVal("log", arg, &FLAG_log) ||                                //
                GetFlagArgVal("log_level", arg, &FLAG_logLevel) ||                     //
                GetFlagArgVal("in_video", arg, &FLAG_inVid) ||                         //
                GetFlagArgVal("in_audio", arg, &FLAG_inAudio) ||                       //
                GetFlagArgVal("in_asd", arg, &FLAG_inAsd) ||                           //
                GetFlagArgVal("out", arg, &FLAG_outVideo) ||                           //
                GetFlagArgVal("out_file", arg, &FLAG_outVideo) ||                      //
                GetFlagArgVal("out_video", arg, &FLAG_outVideo) ||                     //
                GetFlagArgVal("out_overlay_video", arg, &FLAG_outOverlayVideo) ||      //
                GetFlagArgVal("out_overlay_matte", arg, &FLAG_outOverlayMatte) ||      //
                GetFlagArgVal("extend_short_video", arg, &FLAG_extendVideo) ||         //
                GetFlagArgVal("extend_short_audio", arg, &FLAG_extendAudio) ||         //
                GetFlagArgVal("head_movement_speed", arg, &FLAG_headMovementSpeed) ||  //
                GetFlagArgVal("language", arg, &FLAG_language) ||                      //
                GetFlagArgVal("codec", arg, &FLAG_captureCodec) ||                     //
                GetFlagArgVal("bypass_factor", arg, &FLAG_bypassFactor) ||             //
                GetFlagArgVal("roi_skip_fd", arg, &FLAG_roiSkipFaceDetect) ||          //
                GetFlagArgVal("roi_rect", arg, &FLAG_roiRect) ||                       //
                GetFlagArgVal("capture_outputs", arg, &FLAG_captureOutputs) ||         //
                GetFlagArgVal("use_pinned_memory", arg, &FLAG_usePinnedMemory) ||      //
                GetFlagArgVal("model_path", arg, &FLAG_modelPath) ||                   //
                GetFlagArgVal("cache_dir", arg, &FLAG_cacheDir) ||                     //
                GetFlagArgVal("cache_mode", arg, &FLAG_cacheMode))) {
      continue;
    } else if (GetFlagArgVal("help", arg, &help)) {
      Usage();
      return kHelpRequested;
    } else if (arg[1] != '-') {
      for (++arg; *arg; ++arg) {
        if (*arg == 'v') {
          FLAG_verbose = true;
        } else {
          // printf("Unknown flag: \"-%c\"\n", *arg);
        }
      }
      continue;
    } else {
      printf("Unknown flag: \"%s\"\n", arg);
      Usage();
      return -2;
    }
  }

  if (!FLAG_captureOutputs) {
    FLAG_outVideo.clear();
    FLAG_outOverlayVideo.clear();
    FLAG_outOverlayMatte.clear();
  }

  return errs;
}

constexpr float kMaxFPS = 60.0f;
constexpr float kFPSTolerance = 1.0f;  // Allow small floating-point errors

class MyTimer {
 public:
  MyTimer() { m_dt = m_dt.zero(); }                                          /**< Clear the duration to 0. */
  void Start() { m_t0 = std::chrono::high_resolution_clock::now(); }         /**< Start  the timer. */
  void Pause() { m_dt = std::chrono::high_resolution_clock::now() - m_t0; }  /**< Pause  the timer. */
  void Resume() { m_t0 = std::chrono::high_resolution_clock::now() - m_dt; } /**< Resume the timer. */
  void Stop() { Pause(); }                                                   /**< Stop   the timer. */
  double ElapsedTimeFloat() const {
    return std::chrono::duration<double>(m_dt).count();
  } /**< Report the elapsed time as a float. */
 private:
  std::chrono::high_resolution_clock::time_point m_t0;
  std::chrono::high_resolution_clock::duration m_dt;
};

class App {
 public:
  enum Err {
    errNone = 0,
    errGeneral,
    errRun,
    errInitialization,
    errRead,
    errEffect,
    errParameter,
    errUnimplemented,
    errMode,
    errMissing,
    errAudio,
    errImageSize,
    errNotFound,
    errNoFace,
    errSDK,
    errCuda,
    errCancel,
    errAudioFile,
    errSourceFile,
    errSmallVideo
  };

  App();
  ~App();
  Err CreateEffect();
  Err InitOfflineMode();
  Err ReadActiveSpeakerDetectionFile();
  Err InitOutput();
  Err ProcessOutputVideo();
  Err Run();
  Err Stop();

  static const char* ErrorStringFromCode(Err code);

 private:
  MyTimer m_frameTimer;
  double m_frameTime;

  bool m_showFPS;
  float m_fps;
  NvAR_FeatureHandle m_lipSyncHandle{};
  CUstream m_stream{};
  // Must be declared before `m_cap` so that it is destroyed after the video is closed.
  TempFileRemover m_inVidLink;
  cv::VideoCapture m_cap{};
  NvCVImage* m_srcImgGpu;                      // source image
  NvCVImage m_tmp;                             // tmp image
  NvCVImage m_cDst, m_gDst;                    // output image
  NvCVImage m_cOverlayMatte, m_gOverlayMatte;  // output overlay matte
  NvCVImage m_cOverlayImage, m_gOverlayImage;  // output overlay image
  cv::VideoWriter m_genVideo{};                // output video file
  cv::VideoWriter m_overlayMatteVideo{};
  cv::VideoWriter m_overlayImageVideo{};
  // (name written, requested name) of output videos written under an ASCII temporary name; renamed in Stop().
  std::vector<std::pair<std::string, std::string>> m_pendingRenames;
  unsigned m_srcWidth, m_srcHeight;
  unsigned m_frameCount;
  std::vector<std::vector<NvAR_LipSyncRegion>> m_lipSyncRegions;

  // Output values for debugging.
  NvAR_LipSyncActivation m_lipSyncActivation = {};
};

App::App() {
  // Make sure things are initialized properly
  m_frameTime = -1;
  m_showFPS = false;
  m_srcImgGpu = nullptr;
  m_frameCount = 0;
}

App::~App() {
  if (m_stream) {
    NvAR_CudaStreamDestroy(m_stream);
  }
  NvAR_Destroy(m_lipSyncHandle);
}

App::Err App::CreateEffect() {
  NvCV_Status err = NVCV_SUCCESS;

  // load trt plugins
  err = NvAR_Create(NvAR_Feature_LipSync, &m_lipSyncHandle);
  if (err) {
    std::cout << NvCV_GetErrorStringFromCode(err) << std::endl;
    return Err::errSDK;
  }

  err = NvAR_CudaStreamCreate(&m_stream);
  if (err) {
    std::cout << NvCV_GetErrorStringFromCode(err) << std::endl;
    return Err::errSDK;
  }

  err = NvAR_SetCudaStream(m_lipSyncHandle, NvAR_Parameter_Config(CUDAStream), m_stream);
  if (err) {
    std::cout << NvCV_GetErrorStringFromCode(err) << std::endl;
    return Err::errSDK;
  }

  err = NvAR_SetString(m_lipSyncHandle, NvAR_Parameter_Config(ModelDir), FLAG_modelPath.c_str());
  if (err) {
    std::cout << NvCV_GetErrorStringFromCode(err) << std::endl;
    return Err::errSDK;
  }

  if (!FLAG_cacheDir.empty()) {
    err = NvAR_SetString(m_lipSyncHandle, NvAR_Parameter_Config(ModelCacheDir), FLAG_cacheDir.c_str());
    if (err) {
      std::cout << NvCV_GetErrorStringFromCode(err) << std::endl;
      return Err::errSDK;
    }
  }

  err = NvAR_SetU32(m_lipSyncHandle, NvAR_Parameter_Config(ModelCacheMode), FLAG_cacheMode);
  if (err) {
    std::cout << NvCV_GetErrorStringFromCode(err) << std::endl;
    return Err::errSDK;
  }

  err = NvAR_SetU32(m_lipSyncHandle, NvAR_Parameter_Config(Language), FLAG_language);
  if (err) {
    std::cout << NvCV_GetErrorStringFromCode(err) << std::endl;
    return Err::errSDK;
  }

  err = NvAR_SetF32(m_lipSyncHandle, NvAR_Parameter_Config(VideoFPS), m_fps);
  if (err) {
    std::cout << NvCV_GetErrorStringFromCode(err) << std::endl;
    return Err::errSDK;
  }

  err = NvAR_Load(m_lipSyncHandle);
  if (err) {
    std::cout << NvCV_GetErrorStringFromCode(err) << std::endl;
    return Err::errSDK;
  }

  return Err::errNone;
}

App::Err App::InitOfflineMode() {
  // OpenCV takes ANSI names on Windows: convert the UTF-8 name, if needed through a temporary ASCII-named link/copy.
  const std::string native_input = Utf8ToAnsiPath(FLAG_inVid.c_str(), &m_inVidLink.name);
  if (native_input.empty() || !m_cap.open(native_input)) {
    printf("ERROR: Unable to open the source video file \"%s\" \n", FLAG_inVid.c_str());
    return Err::errSourceFile;
  }
  m_srcWidth = (unsigned)m_cap.get(CV_CAP_PROP_FRAME_WIDTH);
  m_srcHeight = (unsigned)m_cap.get(CV_CAP_PROP_FRAME_HEIGHT);
  m_fps = m_cap.get(CV_CAP_PROP_FPS);
  m_frameCount = static_cast<unsigned>(m_cap.get(CV_CAP_PROP_FRAME_COUNT));

  if (m_fps > kMaxFPS + kFPSTolerance) {
    printf("ERROR: Unsupported FPS %f in source video file \"%s\" \n", m_fps, FLAG_inVid.c_str());
    return Err::errSourceFile;
  }

  if (m_srcWidth > 4096 || m_srcHeight > 2160) {
    printf("ERROR: Unsupported high resolution (%u x %u) source video file \"%s\" \n", m_srcWidth, m_srcHeight,
           FLAG_inVid.c_str());
    return Err::errSourceFile;
  }

  if (m_srcHeight < 360) {
    printf("WARNING: Low resolution (%u x %u) source video file \"%s\" \n", m_srcWidth, m_srcHeight,
           FLAG_inVid.c_str());
  }

  return Err::errNone;
}

App::Err App::ReadActiveSpeakerDetectionFile() {
  NvCV_Status err = NVCV_SUCCESS;
  std::string asd_error_message;

  err = ReadActiveSpeakerDetectionAsLipSyncRegions(FLAG_inAsd, m_frameCount, &m_lipSyncRegions, &asd_error_message);
  if (err != NVCV_SUCCESS) {
    printf("ERROR: %s\n", (asd_error_message.empty() ? NvCV_GetErrorStringFromCode(err) : asd_error_message.c_str()));
    return Err::errSourceFile;
  }

  return Err::errNone;
}

// Create a directory, and any missing parents, given its UTF-8 path. OpenCV's createDirectories takes an ANSI path on
// Windows, so it cannot create a directory whose name has characters outside the system code page.
static bool CreateDirectoriesUtf8(const std::string& dir) {
#ifdef _WIN32
  const std::wstring wide = Utf8ToWide(dir.c_str());
  if (wide.empty()) return false;
  for (size_t i = 1; i < wide.size(); ++i) {  // Each prefix up to a separator; failures such as "exists" are fine
    if ((wide[i] == L'\\' || wide[i] == L'/') && wide[i - 1] != L':') CreateDirectoryW(wide.substr(0, i).c_str(), nullptr);
  }
  CreateDirectoryW(wide.c_str(), nullptr);
  const DWORD attrs = GetFileAttributesW(wide.c_str());
  return attrs != INVALID_FILE_ATTRIBUTES && (attrs & FILE_ATTRIBUTE_DIRECTORY) != 0;
#else
  return cv::utils::fs::createDirectories(dir);
#endif
}

App::Err App::InitOutput() {
  cv::Size frame_size(m_srcWidth, m_srcHeight);

  auto open_output = [&](const std::string& output_path, const char* output_name, cv::VideoWriter* writer) {
    if (output_path.empty()) {
      return true;
    }

    const size_t separator_index = output_path.find_last_of("/\\");
    if (separator_index != std::string::npos) {
      const std::string parent_path = output_path.substr(0, separator_index + 1);
      if (!CreateDirectoriesUtf8(parent_path)) {
        printf("ERROR: Unable to create the output directory \"%s\" \n", parent_path.c_str());
        return false;
      }
    }

    // OpenCV takes ANSI names on Windows: a name that cannot be expressed in the system code page is written under an
    // ASCII temporary name, and renamed in Stop() once the video is closed.
    bool needs_rename = false;
    const std::string native_output = Utf8ToAnsiWritePath(output_path.c_str(), &needs_rename);
    if (native_output.empty() ||
        !writer->open(native_output, StringToFourcc(FLAG_captureCodec), static_cast<double>(m_fps), frame_size)) {
      printf("ERROR: Unable to open the %s output video file \"%s\" \n", output_name, output_path.c_str());
      return false;
    }
    if (needs_rename) m_pendingRenames.emplace_back(native_output, output_path);

    return true;
  };

  if (!open_output(FLAG_outVideo, "generated", &m_genVideo) ||
      !open_output(FLAG_outOverlayVideo, "OverlayImage", &m_overlayImageVideo) ||
      !open_output(FLAG_outOverlayMatte, "OverlayMatte", &m_overlayMatteVideo)) {
    return Err::errGeneral;
  }

  if (FLAG_debug && (!FLAG_outVideo.empty() || !FLAG_outOverlayVideo.empty() || !FLAG_outOverlayMatte.empty())) {
    printf("fps of generated video is %f\n", m_fps);
  }

  return Err::errNone;
}

App::Err App::Run(void) {
  App::Err app_err = errNone;
  NvCV_Status err = NVCV_SUCCESS;
  NvCVImage c_src, g_src, tmp;
  NvAR_LipSyncRegion lip_sync_region = {};
  NvAR_LipSyncRegionData lip_sync_region_data = {};

  if (!FLAG_inAsd.empty()) {
    app_err = ReadActiveSpeakerDetectionFile();
    if (app_err != errNone) return app_err;
  }

  NvAR_Rect roi = {0.0f, 0.0f, 0.0f, 0.0f};
  if (!FLAG_roiRect.empty()) {
    int n = sscanf(FLAG_roiRect.c_str(), "%f,%f,%f,%f", &roi.x, &roi.y, &roi.width, &roi.height);
    if (n == 4) {
      if (FLAG_debug) printf("Using ROI: %f, %f, %f, %f\n", roi.x, roi.y, roi.width, roi.height);
    } else {
      std::cerr << "Error: Invalid ROI format (expected x,y,w,h with no spaces between commas), but recieved: "
                << FLAG_roiRect << std::endl;
      return errParameter;
    }
  }
  if (!(FLAG_bypassFactor >= 0.0f && FLAG_bypassFactor <= 1.0f)) {
    try {
      std::cerr << "Error: Invalid bypass factor (expected value in between 0.0 to 1.0), but recieved: "
                << FLAG_bypassFactor << std::endl;
      return errParameter;
    } catch (const std::exception& e) {
      std::cerr << "ERROR: Exception in Run(): " << e.what() << std::endl;
      return errGeneral;
    } catch (...) {
      std::cerr << "ERROR: Unknown exception in Run()" << std::endl;
      return errGeneral;
    }
  }

  if (FLAG_debug) {
    printf("Size of the video frame: %dx%d\n", m_srcWidth, m_srcHeight);
  }

  // Keep the decoded frame in mapped host memory when requested.
  const unsigned host_mem_space = FLAG_usePinnedMemory ? NVCV_CPU_PINNED : NVCV_CPU;
  RETURN_APPERR_IF_NVERR(
      err = NvCVImage_Alloc(&c_src, m_srcWidth, m_srcHeight, NVCV_BGR, NVCV_U8, NVCV_CHUNKY, host_mem_space, 1),
      errSDK);
  if (!FLAG_usePinnedMemory) {
    RETURN_APPERR_IF_NVERR(
        err = NvCVImage_Alloc(&g_src, m_srcWidth, m_srcHeight, NVCV_BGR, NVCV_U8, NVCV_CHUNKY, NVCV_GPU, 1), errSDK);
  }

  // get input sample rate
  unsigned int input_sample_rate = 0;
  RETURN_APPERR_IF_NVERR(err = NvAR_GetU32(m_lipSyncHandle, NvAR_Parameter_Config(SampleRate), &input_sample_rate),
                         errSDK);

  // get input num channels
  unsigned int num_channels = 0;
  RETURN_APPERR_IF_NVERR(err = NvAR_GetU32(m_lipSyncHandle, NvAR_Parameter_Config(NumChannels), &num_channels), errSDK);

  // Number of initial input video frames to process before retrieving an output frame.
  uint32_t init_latency_frame_cnt = 0;
  RETURN_APPERR_IF_NVERR(
      err = NvAR_GetU32(m_lipSyncHandle, NvAR_Parameter_Config(NumInitialFrames), &init_latency_frame_cnt), errSDK);

  // Read audio file
  std::vector<float>* input_wav_samples;
  unsigned int input_num_samples = 0;
  // read the input audio file
  if (!ReadWavFile(FLAG_inAudio.c_str(), input_sample_rate, num_channels, &input_wav_samples, &input_num_samples,
                   nullptr, /* align_samples */ -1, FLAG_debug || FLAG_verbose)) {
    std::cerr << "Unable to read wav file: " << FLAG_inAudio << std::endl;
    return errAudioFile;
  }

  // Setup output images
  RETURN_APPERR_IF_NVERR(
      err = NvCVImage_Alloc(&m_cDst, m_srcWidth, m_srcHeight, NVCV_BGR, NVCV_U8, NVCV_CHUNKY, host_mem_space, 1),
      errSDK);
  NvCVImage* output_image = &m_cDst;
  if (!FLAG_usePinnedMemory) {
    RETURN_APPERR_IF_NVERR(
        err = NvCVImage_Alloc(&m_gDst, m_srcWidth, m_srcHeight, NVCV_BGR, NVCV_U8, NVCV_CHUNKY, NVCV_GPU, 1), errSDK);
    output_image = &m_gDst;
  }
  RETURN_APPERR_IF_NVERR(
      err = NvAR_SetObject(m_lipSyncHandle, NvAR_Parameter_Output(Image), output_image, sizeof(NvCVImage)), errSDK);

  if (!FLAG_outOverlayMatte.empty()) {
    RETURN_APPERR_IF_NVERR(err = NvCVImage_Alloc(&m_cOverlayMatte, m_srcWidth, m_srcHeight, NVCV_A, NVCV_U8,
                                                 NVCV_PLANAR, host_mem_space, 1),
                           errSDK);
    NvCVImage* output_overlay_matte = &m_cOverlayMatte;
    if (!FLAG_usePinnedMemory) {
      RETURN_APPERR_IF_NVERR(
          err = NvCVImage_Alloc(&m_gOverlayMatte, m_srcWidth, m_srcHeight, NVCV_A, NVCV_U8, NVCV_PLANAR, NVCV_GPU, 1),
          errSDK);
      output_overlay_matte = &m_gOverlayMatte;
    }
    RETURN_APPERR_IF_NVERR(err = NvAR_SetObject(m_lipSyncHandle, NvAR_Parameter_Output(OverlayMatte),
                                                output_overlay_matte, sizeof(NvCVImage)),
                           errSDK);
  }

  if (!FLAG_outOverlayVideo.empty()) {
    RETURN_APPERR_IF_NVERR(err = NvCVImage_Alloc(&m_cOverlayImage, m_srcWidth, m_srcHeight, NVCV_BGR, NVCV_U8,
                                                 NVCV_CHUNKY, host_mem_space, 1),
                           errSDK);
    NvCVImage* output_overlay_image = &m_cOverlayImage;
    if (!FLAG_usePinnedMemory) {
      RETURN_APPERR_IF_NVERR(
          err = NvCVImage_Alloc(&m_gOverlayImage, m_srcWidth, m_srcHeight, NVCV_BGR, NVCV_U8, NVCV_CHUNKY, NVCV_GPU, 1),
          errSDK);
      output_overlay_image = &m_gOverlayImage;
    }
    RETURN_APPERR_IF_NVERR(err = NvAR_SetObject(m_lipSyncHandle, NvAR_Parameter_Output(OverlayImage),
                                                output_overlay_image, sizeof(NvCVImage)),
                           errSDK);
  }

  RETURN_APPERR_IF_NVERR(err = NvAR_SetObject(m_lipSyncHandle, NvAR_Parameter_Output(Activation), &m_lipSyncActivation,
                                              sizeof(NvAR_LipSyncActivation)),
                         errSDK);

  // Flag that will be set when we run the feature, to indicate whether an output image is ready.
  unsigned int output_ready = 0;
  RETURN_APPERR_IF_NVERR(err = NvAR_SetU32Array(m_lipSyncHandle, NvAR_Parameter_Output(Ready), &output_ready, 1),
                         errSDK);

  const unsigned int samples_per_second = input_sample_rate;  // 16000 Hz
  unsigned int last_audio_end_sample = 0;
  float estimated_video_frame_duration = 1.0f / m_fps;
  cv::Mat img;
  (void)CVWrapperForNvCVImage(&c_src, &img);

  bool audio_finished = false;
  bool video_finished = false;
  int frame_step = 1;

  // The end_frame_index will be set when the inputs end.
  unsigned end_frame_index = std::numeric_limits<unsigned>::max();
  for (unsigned input_frame_index = 0; input_frame_index < end_frame_index; ++input_frame_index) {
    const int pos_frames = static_cast<int>(m_cap.get(cv::CAP_PROP_POS_FRAMES));
    // Check if we have more video to read.
    bool got_video_frame = m_cap.read(img);
    if (frame_step < 0) {
      if (pos_frames == 0) {
        // We are at frame 0, trying to step backwards.
        frame_step = 1;
      } else {
        if (!m_cap.set(cv::CAP_PROP_POS_FRAMES, pos_frames - 1)) {
          std::cerr << "Error: Unable to seek video" << std::endl;
          return errRead;
        }
      }
    }

    // Get timestamp from video frame in seconds
    double frame_timestamp = input_frame_index * estimated_video_frame_duration;

    // Calculate audio window based on video timestamp
    const unsigned int audio_start_sample = last_audio_end_sample;
    const unsigned int audio_end_sample =
        static_cast<unsigned int>((frame_timestamp + estimated_video_frame_duration) * samples_per_second);
    const unsigned audio_frame_length = audio_end_sample - audio_start_sample;
    // Store end sample for next frame.
    last_audio_end_sample = audio_end_sample;

    if (FLAG_debug) std::cerr << "Processing frame index: " << input_frame_index << std::endl;

    if (!video_finished && !got_video_frame) {
      // The first time we fail to read a frame, it's the end of the video.
      video_finished = true;
    }

    if (video_finished && !got_video_frame) {
      // If the video has finished and we didn't get a frame, we must be at the end of the video going forwards.
      // What to do next...
      if (FLAG_extendVideo == kExtendVideoForward) {
        if (FLAG_debug) std::cerr << "Looping video forwards from beginning" << std::endl;
        if (!m_cap.set(cv::CAP_PROP_POS_FRAMES, 0)) {
          std::cerr << "Error: Unable to seek video" << std::endl;
          return errRead;
        }
        got_video_frame = m_cap.read(img);
        if (!got_video_frame) {
          std::cerr << "Error: Failed to read video frame after looping" << std::endl;
          return errRead;
        }
      } else if (FLAG_extendVideo == kExtendVideoReverse) {
        if (FLAG_debug) std::cerr << "Looping video backwards from end" << std::endl;
        frame_step = -1;
        if (!m_cap.set(cv::CAP_PROP_POS_FRAMES, pos_frames - 1)) {
          std::cerr << "Error: Unable to seek video" << std::endl;
          return errRead;
        }
        got_video_frame = m_cap.read(img);
        if (!got_video_frame) {
          std::cerr << "Error: Failed to read video frame after looping" << std::endl;
          return errRead;
        }
        if (!m_cap.set(cv::CAP_PROP_POS_FRAMES, pos_frames - 1)) {
          std::cerr << "Error: Unable to seek video" << std::endl;
          return errRead;
        }
      }
    }

    // Create audio frame initialized to zero.
    // Generates silence if audio file has finished
    std::vector<float> audio_frame(audio_frame_length, 0.0f);
    // Copy valid audio into the frame.
    const size_t valid_audio_start_sample = std::min<size_t>(audio_start_sample, input_wav_samples->size());
    const size_t valid_audio_end_sample = std::min<size_t>(audio_end_sample, input_wav_samples->size());
    std::copy(input_wav_samples->begin() + valid_audio_start_sample,
              input_wav_samples->begin() + valid_audio_end_sample, audio_frame.begin());

    // Check if we have more audio to read.
    bool got_audio_frame = audio_start_sample < input_wav_samples->size();

    if (!audio_finished && !got_audio_frame) {
      // The first time we fail to read a frame, it's the end of the audio.
      audio_finished = true;
    }

    if (audio_finished && !got_audio_frame) {
      if (FLAG_extendAudio == kExtendAudioSilence) {
        got_audio_frame = true;
      }
    }

    // Check if we should stop processing.
    const bool should_stop = (video_finished && audio_finished) || !got_video_frame || !got_audio_frame;
    // Only update `end_frame_index` once, the first time `should_stop` is true.
    if (end_frame_index == std::numeric_limits<unsigned>::max() && should_stop) {
      // We will process `init_latency_frame_cnt` more frames to flush the pipeline.
      end_frame_index = input_frame_index + init_latency_frame_cnt;
    }

    if (!FLAG_inAsd.empty() && got_video_frame) {
      if (input_frame_index >= m_lipSyncRegions.size()) {
        std::cerr << "ERROR: No ASD regions are available for video frame " << input_frame_index << std::endl;
        return errRead;
      }
      std::vector<NvAR_LipSyncRegion>& frame_regions = m_lipSyncRegions[input_frame_index];
      lip_sync_region_data = frame_regions.empty() ? NvAR_LipSyncRegionData{nullptr, 0}
                                                   : NvAR_LipSyncRegionData{frame_regions.data(),
                                                                            static_cast<uint8_t>(frame_regions.size())};
      RETURN_APPERR_IF_NVERR(err = NvAR_SetObject(m_lipSyncHandle, NvAR_Parameter_Input(LipSyncRegionData),
                                                  &lip_sync_region_data, sizeof(lip_sync_region_data)),
                             errSDK);
    } else if (FLAG_inAsd.empty() && (FLAG_bypassFactor != 0 || (roi.width > 0 && roi.height > 0))) {
      lip_sync_region.bypass = FLAG_bypassFactor;
      lip_sync_region.region_type = static_cast<int>(FLAG_roiSkipFaceDetect);
      lip_sync_region.bbox = roi;
      lip_sync_region.is_speaking = 1;
      lip_sync_region_data = {&lip_sync_region, 1};
      RETURN_APPERR_IF_NVERR(err = NvAR_SetObject(m_lipSyncHandle, NvAR_Parameter_Input(LipSyncRegionData),
                                                  &lip_sync_region_data, sizeof(lip_sync_region_data)),
                             errSDK);
    }
    // Set Audio Frame
    RETURN_APPERR_IF_NVERR(err = NvAR_SetF32Array(m_lipSyncHandle, NvAR_Parameter_Input(AudioFrameBuffer),
                                                  audio_frame.data(), audio_frame.size()),
                           errSDK);

    RETURN_APPERR_IF_NVERR(
        err = NvAR_SetU32(m_lipSyncHandle, NvAR_Parameter_Input(HeadMovementSpeed), FLAG_headMovementSpeed), errSDK);

    if (got_video_frame) {
      NvCVImage* input_image = &c_src;
      if (!FLAG_usePinnedMemory) {
        RETURN_APPERR_IF_NVERR(err = NvCVImage_Transfer(&c_src, &g_src, 1, m_stream, &tmp), errSDK);
        input_image = &g_src;
      }
      RETURN_APPERR_IF_NVERR(
          err = NvAR_SetObject(m_lipSyncHandle, NvAR_Parameter_Input(Image), input_image, sizeof(NvCVImage)), errSDK);
    }

    // Run the feature.
    RETURN_APPERR_IF_NVERR(err = NvAR_Run(m_lipSyncHandle), errSDK);

    // If we are after the initial input frames, there should be an output frame available.
    if (output_ready) {
      app_err = ProcessOutputVideo();
      if (app_err) return app_err;
    }
  }

  return Err::errNone;
}

App::Err App::ProcessOutputVideo() {
  NvCV_Status err = NVCV_SUCCESS;
  cv::Mat o_dst;

  if (!FLAG_usePinnedMemory) {
    RETURN_APPERR_IF_NVERR(err = NvCVImage_Transfer(&m_gDst, &m_cDst, 1.f, m_stream, &m_tmp), errSDK);
  }
  (void)CVWrapperForNvCVImage(&m_cDst, &o_dst);

  if (FLAG_debug) {
    const int font_face = cv::FONT_HERSHEY_DUPLEX;
    const int pixel_height = m_srcHeight / 50;
    const int thickness = 2;
    const double font_scale = cv::getFontScaleFromHeight(font_face, pixel_height);

    // Set color based on the activation score (green for active, red for inactive).
    const cv::Scalar circle_color =
        cv::Scalar(0.0f, 255.0f * m_lipSyncActivation.strength, 255.0f * (1.0f - m_lipSyncActivation.strength));
    const std::string text = cv::format("%d%%", static_cast<int>(std::ceil(m_lipSyncActivation.strength * 100.0f)));

    // Draw circle at face location if valid
    if (m_lipSyncActivation.size > 0.0f) {
      const cv::Point center(static_cast<int>(m_lipSyncActivation.center_x),
                             static_cast<int>(m_lipSyncActivation.center_y));
      const int radius = static_cast<int>(m_lipSyncActivation.size * 0.75f);

      // Draw the circle
      cv::circle(o_dst, center, radius, circle_color, thickness);

      // Draw activation text near the circle (below it)
      int baseline = 0;
      const cv::Size text_size = cv::getTextSize(text, font_face, font_scale, thickness, &baseline);
      const cv::Point text_origin(center.x - text_size.width / 2, center.y + radius + text_size.height + 5);

      // Draw text background for better visibility
      const int pad = 3;
      const cv::Rect text_bg_rect(text_origin.x - pad, text_origin.y - text_size.height - pad,
                                  text_size.width + 2 * pad, text_size.height + baseline + 2 * pad);
      cv::rectangle(o_dst, text_bg_rect, cv::Scalar(0, 0, 0), -1);

      // Draw the text
      cv::putText(o_dst, text, text_origin, font_face, font_scale, circle_color, thickness);
    }
  }

  if (m_genVideo.isOpened()) {
    m_genVideo.write(o_dst);
  }

  if (m_overlayMatteVideo.isOpened()) {
    cv::Mat overlay_matte;
    cv::Mat overlay_matte_bgr;
    if (!FLAG_usePinnedMemory) {
      RETURN_APPERR_IF_NVERR(err = NvCVImage_Transfer(&m_gOverlayMatte, &m_cOverlayMatte, 1.f, m_stream, &m_tmp),
                             errSDK);
    }
    (void)CVWrapperForNvCVImage(&m_cOverlayMatte, &overlay_matte);
    cv::cvtColor(overlay_matte, overlay_matte_bgr, cv::COLOR_GRAY2BGR);
    m_overlayMatteVideo.write(overlay_matte_bgr);
  }

  if (m_overlayImageVideo.isOpened()) {
    cv::Mat overlay_image;
    if (!FLAG_usePinnedMemory) {
      RETURN_APPERR_IF_NVERR(err = NvCVImage_Transfer(&m_gOverlayImage, &m_cOverlayImage, 1.f, m_stream, &m_tmp),
                             errSDK);
    }
    (void)CVWrapperForNvCVImage(&m_cOverlayImage, &overlay_image);
    m_overlayImageVideo.write(overlay_image);
  }

  return Err::errNone;
}

App::Err App::Stop(void) {
  if (m_cap.isOpened()) {
    m_cap.release();
  }
  if (m_genVideo.isOpened()) {
    m_genVideo.release();
  }
  if (m_overlayMatteVideo.isOpened()) {
    m_overlayMatteVideo.release();
  }
  if (m_overlayImageVideo.isOpened()) {
    m_overlayImageVideo.release();
  }
  // The videos are closed now, so those written under a temporary name can get their requested name.
  Err err = Err::errNone;
  for (const auto& names : m_pendingRenames) {
    if (!AnsiRenameToUtf8(names.first.c_str(), names.second.c_str())) {
      // Keep the written video under its temporary name rather than delete the only copy.
      printf("ERROR: Unable to rename \"%s\" to \"%s\"; the output is left in \"%s\"\n", names.first.c_str(),
             names.second.c_str(), names.first.c_str());
      err = Err::errGeneral;
    }
  }
  m_pendingRenames.clear();
  return err;
}

const char* App::ErrorStringFromCode(App::Err code) {
  struct LUTEntry {
    Err code;
    const char* str;
  };
  static const LUTEntry lut[] = {
      {errNone, "no error"},
      {errGeneral, "an error has occured"},
      {errRun, "an error has occured while the feature is running"},
      {errInitialization, "Initializing Face Engine failed"},
      {errRead, "an error has occured while reading a file"},
      {errEffect, "an error has occured while creating a feature"},
      {errParameter, "an error has occured while setting a parameter for a feature"},
      {errUnimplemented, "the feature is unimplemented"},
      {errMissing, "missing input parameter"},
      {errAudio, "no audio source has been found"},
      {errImageSize, "the image size cannot be accommodated"},
      {errNotFound, "the item cannot be found"},
      {errNoFace, "no face has been found"},
      {errSDK, "an SDK error has occurred"},
      {errCuda, "a CUDA error has occurred"},
      {errCancel, "the user cancelled"},
      {errAudioFile, "unable to open source audio file"},
      {errSourceFile, "unable to open source image file"},
      {errMode, "unsupported mode or wrong source image size in that mode"},
  };
  for (const LUTEntry* p = lut; p < &lut[sizeof(lut) / sizeof(lut[0])]; ++p)
    if (p->code == code) return p->str;
  static char msg[18];
  snprintf(msg, sizeof(msg), "error #%d", code);
  return msg;
}

char* g_nvARSDKPath = NULL;

/********************************************************************************
 * main
 ********************************************************************************/

static int SamplesMain(int argc, char** argv) {
  // Parse the arguments
  const int num_errs = ParseMyArgs(argc, argv);
  if (num_errs == kHelpRequested) return 0;
  if (num_errs) return num_errs;

  App app;
  App::Err app_err = App::Err::errNone;

  NvCV_Status err = NvAR_ConfigureLogger(FLAG_logLevel, FLAG_log.c_str(), nullptr, nullptr);
  if (NVCV_SUCCESS != err)
    printf("%s: while configuring logger to \"%s\"\n", NvCV_GetErrorStringFromCode(err), FLAG_log.c_str());

  if (FLAG_modelPath.empty()) {
    printf(
        "WARNING: Model path not specified. Please set --model_path=/path/to/trt/and/lipsync/models, "
        "SDK will attempt to load the models from NVAR_MODEL_DIR environment variable, "
        "please restart your application after the SDK Installation. \n");
  }

  if (FLAG_inVid.empty()) {
    app_err = App::errMissing;
    printf("ERROR: %s, please specify your source video file using --in_video \n", app.ErrorStringFromCode(app_err));
    goto bail;
  }

  if (FLAG_inAudio.empty()) {
    app_err = App::errMissing;
    printf("ERROR: %s, please specify source audio file using --in_audio\n", app.ErrorStringFromCode(app_err));
    goto bail;
  }

  if (!FLAG_inAsd.empty() &&
      (!FLAG_roiRect.empty() || FLAG_roiSkipFaceDetect || FLAG_bypassFactor != 0.0 || FLAG_extendVideo != kExtendOff)) {
    app_err = App::errParameter;
    printf(
        "ERROR: --in_asd cannot be combined with --roi_rect, enabled --roi_skip_fd, nonzero --bypass_factor, or "
        "--extend_short_video\n");
    goto bail;
  }

  app_err = app.InitOfflineMode();
  BAIL_IF_ERR(app_err);

  app_err = app.CreateEffect();
  BAIL_IF_ERR(app_err);

  app_err = app.InitOutput();
  BAIL_IF_ERR(app_err);

  app_err = app.Run();

  BAIL_IF_ERR(app_err);

  if (FLAG_verbose) {
    if (!FLAG_outVideo.empty()) {
      printf("Output video saved at %s\n", FLAG_outVideo.c_str());
    }
    if (!FLAG_outOverlayVideo.empty()) {
      printf("OverlayImage video saved at %s\n", FLAG_outOverlayVideo.c_str());
    }
    if (!FLAG_outOverlayMatte.empty()) {
      printf("OverlayMatte video saved at %s\n", FLAG_outOverlayMatte.c_str());
    }
  }

bail:
  if (app_err) printf("ERROR: %s\n", app.ErrorStringFromCode(app_err));
  {
    const App::Err stop_err = app.Stop();  // Closes the videos and gives temporarily-named outputs their names
    if (!app_err) app_err = stop_err;
  }
  return (int)app_err;
}

#ifdef _WIN32
// On Windows, main() receives the arguments in the ANSI code page. Take them as UTF-16 and pass them on as UTF-8, so
// that file names and the model path may contain any character.
int wmain(int argc, wchar_t* wargv[]) {
  std::vector<std::string> u8args(argc);
  std::vector<char*> u8argv(argc);
  for (int i = 0; i < argc; ++i) {
    u8args[i] = WideToUtf8(wargv[i]);
    u8argv[i] = &u8args[i][0];
  }
  return SamplesMain(argc, u8argv.data());
}
#else
int main(int argc, char** argv) { return SamplesMain(argc, argv); }
#endif
