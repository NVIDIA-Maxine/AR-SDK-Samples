/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

#include <stdarg.h>
#include <stdio.h>
#include <string.h>

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include "asdReader.h"
#include "batchUtilities.h"
#include "nvAR.h"
#include "nvARLipSync.h"
#include "nvCVOpenCV.h"
#include "waveReadWrite.h"

#define BAIL_IF_ERR(err) \
  do {                   \
    if (0 != (err)) {    \
      goto bail;         \
    }                    \
  } while (0)
#define BAIL_IF_FALSE(x, err, code) \
  do {                              \
    if (!(x)) {                     \
      err = code;                   \
      goto bail;                    \
    }                               \
  } while (0)

static constexpr int kHelpRequested = -1;

char* g_nvARSDKPath = NULL;

namespace LipsyncConstants {
constexpr unsigned kInputSampleRate = 16000;
constexpr unsigned kAudioNumChannels = 1;
constexpr const char* kOverlayMatteOutputSuffix = "_overlay_matte";
constexpr const char* kOverlayImageOutputSuffix = "_overlay_image";
}  // namespace LipsyncConstants

bool FLAG_verbose = false;
bool FLAG_useTritonGRPC = false;
bool FLAG_outputOverlay = false;
std::string FLAG_tritonURL = "localhost:8001";
std::string FLAG_outputNameTag = "output";
std::string FLAG_outputCodec = "avc1";
std::string FLAG_outputFormat = "mp4";
std::string FLAG_log = "stderr";
std::vector<std::string> FLAG_srcVideoFiles;
std::vector<std::string> FLAG_srcAudioFiles;
std::vector<std::string> FLAG_srcAsdFiles;
unsigned FLAG_logLevel = NVCV_LOG_ERROR;
unsigned FLAG_headMovementSpeed = 0;  // set to default value for Head Movement Speed (SLOW)
unsigned FLAG_language = 0;

static bool GetFlagArgVal(const char* flag, const char* arg, const char** val) {
  if (*arg != '-') return false;
  while (*++arg == '-') continue;
  const char* s = strchr(arg, '=');
  if (s == NULL) {
    if (strcmp(flag, arg) != 0) return false;
    *val = NULL;
    return true;
  }
  size_t n = s - arg;
  if ((strlen(flag) != n) || (strncmp(flag, arg, n) != 0)) return false;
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
  const char* valStr;
  if (!GetFlagArgVal(flag, arg, &valStr)) return false;
  val->assign(valStr ? valStr : "");
  return true;
}

static bool GetFlagArgVal(const char* flag, const char* arg, bool* val) {
  const char* valStr;
  bool success = GetFlagArgVal(flag, arg, &valStr);
  if (success) {
    *val = (valStr == NULL || strcasecmp(valStr, "true") == 0 || strcasecmp(valStr, "on") == 0 ||
            strcasecmp(valStr, "yes") == 0 || strcasecmp(valStr, "1") == 0);
  }
  return success;
}

static bool GetFlagArgVal(const char* flag, const char* arg, float* val) {
  const char* valStr;
  bool success = GetFlagArgVal(flag, arg, &valStr);
  if (success) *val = strtof(valStr, NULL);
  return success;
}

static bool GetFlagArgVal(const char* flag, const char* arg, long* val) {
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
  long longVal;
  bool success = GetFlagArgVal(flag, arg, &longVal);
  if (!success) return false;
  if (longVal < 0) {
    printf("ERROR: Value for flag: \"%s\" cannot be negative\n", flag);
    return false;
  }
  *val = (unsigned)longVal;
  return true;
}

static bool GetFlagArgValAndSplit(const char* flag, const char* arg, std::vector<std::string>& vals) {
  const char* valStr;
  if (!GetFlagArgVal(flag, arg, &valStr)) return false;

  if (valStr) {
    std::string value(valStr);
    std::istringstream iss(value);
    std::string part;
    while (std::getline(iss, part, ',')) {
      if (!part.empty()) {  // Making sure not to add empty strings
        vals.push_back(part);
      }
    }
  }
  return true;
}

static void Usage() {
  printf(
      "LipSyncTritonClientApp [flags ...]\n"
      "  where flags are:\n"
      "  --verbose[=(true|false)]           Print verbose information (default false).\n"
      "  --url=<URL>                        URL to the Triton server\n"
      "  --grpc[=(true|false)]              Use gRPC for data transfer to the Triton server instead of CUDA shared "
      "memory.\n"
      "  --output_name_tag=<string>         A string appended to each input video file to create the corresponding "
      "output file name\n"
      "  --output_codec=<fourcc>            FOURCC code for the desired codec (default H264)\n"
      "  --output_format=<format>           Format of the output video (default mp4)\n"
      "  --output_overlay[=(true|false)]    Save OverlayImage and OverlayMatte output with `_overlay_image` and "
      "`_overlay_matte` suffixes (default false)\n"
      "  --log=<file>                       Log SDK errors to a file, \"stderr\" or \"\" (default stderr)\n"
      "  --log_level=<N>                    The desired log level: {0, 1, 2} = {FATAL, ERROR, WARNING}, respectively "
      "(default 1)\n"
      "  --src_videos=<src1[, ...]>         Comma separated list of identically sized source video files\n"
      "  --src_audios=<src1[, ...]>         Comma separated list of source audio files\n"
      "  --src_asd=<src1[, ...]>            Comma separated list of ActiveSpeakerDetectionApp JSONL files\n"
      "  --head_movement_speed=<N>          Specify the expected speed of head motion in the input video: 0=SLOW, "
      "1=FAST. Default: 0 (SLOW)\n"
      " --language=<N>                      Specify whether to use a language-specific model for processing, or the "
      "generic multi-language model: 0=Generic, 1=German, 2=French, 3=Spanish, 4=Hindi. Default: 0 (Generic)\n"
      "  --help                             Print out this message\n");
}

static int StringToFourcc(const std::string& str) {
  union chint {
    int i;
    char c[4];
  };
  chint x = {0};
  for (int n = (str.size() < 4) ? (int)str.size() : 4; n--;) x.c[n] = str[n];
  return x.i;
}

static std::string GetOutputVideoPath(const std::string& src_video, const char* suffix = "") {
  const size_t period_loc = src_video.find_last_of(".");
  const std::string base_path = src_video.substr(0, period_loc);
  return base_path + "_" + FLAG_outputNameTag + suffix + "." + FLAG_outputFormat;
}

static int ParseMyArgs(int argc, char** argv) {
  int errs = 0;
  for (--argc, ++argv; argc--; ++argv) {
    bool help;
    const char* arg = *argv;
    if (arg[0] == '-') {
      if (arg[1] == '-') {                                                         // double-dash
        if (GetFlagArgVal("verbose", arg, &FLAG_verbose) ||                        //
            GetFlagArgVal("url", arg, &FLAG_tritonURL) ||                          //
            GetFlagArgVal("grpc", arg, &FLAG_useTritonGRPC) ||                     //
            GetFlagArgVal("output_name_tag", arg, &FLAG_outputNameTag) ||          //
            GetFlagArgVal("log", arg, &FLAG_log) ||                                //
            GetFlagArgVal("output_codec", arg, &FLAG_outputCodec) ||               //
            GetFlagArgVal("output_format", arg, &FLAG_outputFormat) ||             //
            GetFlagArgVal("output_overlay", arg, &FLAG_outputOverlay) ||           //
            GetFlagArgVal("head_movement_speed", arg, &FLAG_headMovementSpeed) ||  //
            GetFlagArgVal("language", arg, &FLAG_language) ||                      //
            GetFlagArgVal("log_level", arg, &FLAG_logLevel)) {
          continue;
        } else if (GetFlagArgVal("help", arg, &help)) {  // --help
          Usage();
          return kHelpRequested;
        } else if (GetFlagArgValAndSplit("src_videos", arg, FLAG_srcVideoFiles)) {
          continue;
        } else if (GetFlagArgValAndSplit("src_audios", arg, FLAG_srcAudioFiles)) {
          continue;
        } else if (GetFlagArgValAndSplit("src_asd", arg, FLAG_srcAsdFiles)) {
          continue;
        } else {
          printf("ERROR: Unknown flag or invalid value: \"%s\"\n", arg);
          Usage();
          errs = 1;
        }
      } else {  // single dash
        for (++arg; *arg; ++arg) {
          if (*arg == 'v') {
            FLAG_verbose = true;
          } else {
            printf("Unknown flag: \"-%c\"\n", *arg);
            Usage();
            errs = 1;
            break;
          }
        }
        continue;
      }
    } else {  // no dash
      FLAG_srcAudioFiles.push_back(arg);
    }
  }
  return errs;
}

static bool HasSuffix(const char* str, const char* suf) {
  size_t strSize = strlen(str), sufSize = strlen(suf);
  if (strSize < sufSize) return false;
  return (0 == strcasecmp(suf, str + strSize - sufSize));
}

static bool HasOneOfTheseSuffixes(const char* str, ...) {
  bool matches = false;
  const char* suf;
  va_list ap;
  va_start(ap, str);
  while (nullptr != (suf = va_arg(ap, const char*))) {
    if (HasSuffix(str, suf)) {
      matches = true;
      break;
    }
  }
  va_end(ap);
  return matches;
}

class BaseApp {
 public:
  std::string m_effectName;
  NvAR_TritonServer m_triton;
  NvAR_FeatureHandle m_effect;
  NvCVImage m_srcVid, m_tmpImg;
  CUstream m_cudaStream;
  unsigned m_numOfStreams;
  unsigned m_outputImgVizWidth, m_outputImgVizHeight;
  std::vector<NvAR_StateHandle> m_arrayOfAllStateObjects;
  std::vector<NvAR_StateHandle> m_batchOfStateObjects;

  static BaseApp* Create(const char* effect_name);
  virtual ~BaseApp() {
    if (m_effect) {
      NvAR_Destroy(m_effect);
      m_effect = nullptr;
    }
    if (m_cudaStream) NvAR_CudaStreamDestroy(m_cudaStream);
    if (m_triton) NvAR_DisconnectTritonServer(m_triton);
  }
  virtual NvCV_Status Init(unsigned num_streams) {
    NvCV_Status err = NVCV_SUCCESS;
    m_numOfStreams = num_streams;
    err = NvAR_ConnectTritonServer(FLAG_tritonURL.c_str(), &m_triton);
    if (err != NVCV_SUCCESS) printf("Error connecting to the server at %s.\n", FLAG_tritonURL.c_str());
    BAIL_IF_ERR(err);
    err = NvAR_CreateTriton(m_effectName.c_str(), &m_effect);
    if (err != NVCV_SUCCESS)
      printf("Error creating the %s feature on the server at %s.\n", m_effectName.c_str(), FLAG_tritonURL.c_str());
    BAIL_IF_ERR(err);
    err = NvAR_SetTritonServer(m_effect, m_triton);
    if (err != NVCV_SUCCESS)
      printf("Error creating the %s feature on the server at %s.\n", m_effectName.c_str(), FLAG_tritonURL.c_str());
    BAIL_IF_ERR(err);
    m_arrayOfAllStateObjects.resize(m_numOfStreams, nullptr);
    m_batchOfStateObjects.resize(m_numOfStreams, nullptr);
    if (FLAG_verbose) {
      printf("Using triton server\n");
    }
  bail:
    return err;
  }
  virtual NvCV_Status AllocateBuffers(unsigned src_vid_width, unsigned src_vid_height, unsigned num_streams) {
    return NVCV_SUCCESS;
  }
  virtual NvCV_Status SetParameters(double src_video_fps, unsigned max_num_regions) { return NVCV_SUCCESS; }
  virtual NvCV_Status GetNumInitialFrames(unsigned int& num_initial_frames) { return NVCV_SUCCESS; }
  virtual NvCV_Status GenerateNthOutputVizImage(unsigned n, cv::Mat& result) = 0;
  virtual NvCV_Status GenerateNthOverlayMatteVizImage(unsigned n, cv::Mat& result) = 0;
  virtual NvCV_Status GenerateNthOverlayImageVizImage(unsigned n, cv::Mat& result) = 0;
  virtual NvCV_Status Load() { return NvAR_Load(m_effect); }
  virtual NvCV_Status Run(std::vector<float>& audio_batched, std::vector<unsigned>& audio_num_samples,
                          const unsigned* batch_indices, unsigned batchsize,
                          std::vector<NvAR_LipSyncRegionData>& lip_sync_region_batch) {
    NvCV_Status err = NVCV_SUCCESS;
    BAIL_IF_ERR(err = NvAR_SetF32Array(m_effect, NvAR_Parameter_Input(AudioFrameBuffer), audio_batched.data(), -1));

    BAIL_IF_ERR(err = NvAR_SetObject(m_effect, NvAR_Parameter_Input(AudioFrameLength), (void*)audio_num_samples.data(),
                                     batchsize));
    if (!lip_sync_region_batch.empty()) {
      BAIL_IF_ERR(err = NvAR_SetObject(m_effect, NvAR_Parameter_Input(LipSyncRegionData), lip_sync_region_batch.data(),
                                       batchsize));
    }
    BAIL_IF_ERR(err = NvAR_SetU32(m_effect, NvAR_Parameter_Input(HeadMovementSpeed), FLAG_headMovementSpeed));

    for (int i = 0; i < batchsize; i++) {
      m_batchOfStateObjects[i] = m_arrayOfAllStateObjects[batch_indices[i]];
    }
    BAIL_IF_ERR(err = NvAR_SetU32(m_effect, NvAR_Parameter_Config(BatchSize), batchsize));
    BAIL_IF_ERR(err = NvAR_SetObject(m_effect, NvAR_Parameter_InOut(State), m_batchOfStateObjects.data(),
                                     batchsize));  // This can change every Run
    BAIL_IF_ERR(err = NvAR_Run(m_effect));
    BAIL_IF_ERR(err = NvAR_SynchronizeTriton(m_effect));
  bail:
    return err;
  }
  virtual NvCV_Status InitStream(unsigned n) { return NvAR_AllocateState(m_effect, &m_arrayOfAllStateObjects[n]); }
  virtual NvCV_Status ReleaseStream(unsigned n) { return NvAR_DeallocateState(m_effect, m_arrayOfAllStateObjects[n]); }

 protected:
  BaseApp() : m_triton(nullptr), m_effect(nullptr), m_cudaStream(0), m_numOfStreams(0) {}
};

class LipsyncApp : public BaseApp {
 public:
  NvCVImage m_outVid, m_nthDstImg, m_nthSrcImg, m_firstSrcImg;
  NvCVImage m_nvTempResult, m_nthImg;
  NvCVImage m_outOverlayMatte = {}, m_nthOverlayMatte = {};
  NvCVImage m_outOverlayImage = {}, m_nthOverlayImage = {};

  NvCV_Status AllocateBuffers(unsigned src_vid_width, unsigned src_vid_height, unsigned num_streams) {
    NvCV_Status err = NVCV_SUCCESS;
    BAIL_IF_ERR(err = AllocateBatchBuffer(&m_srcVid, num_streams, src_vid_width, src_vid_height, NVCV_BGR, NVCV_U8,
                                          NVCV_CHUNKY, FLAG_useTritonGRPC ? NVCV_CPU : NVCV_CUDA, 1));
    // Allocate the output image
    BAIL_IF_ERR(err = AllocateBatchBuffer(&m_outVid, num_streams, src_vid_width, src_vid_height, NVCV_BGR, NVCV_U8,
                                          NVCV_CHUNKY, FLAG_useTritonGRPC ? NVCV_CPU : NVCV_CUDA, 1));
    if (FLAG_outputOverlay) {
      BAIL_IF_ERR(err = AllocateBatchBuffer(&m_outOverlayMatte, num_streams, src_vid_width, src_vid_height, NVCV_A,
                                            NVCV_U8, NVCV_PLANAR, FLAG_useTritonGRPC ? NVCV_CPU : NVCV_CUDA, 1));
      BAIL_IF_ERR(err = AllocateBatchBuffer(&m_outOverlayImage, num_streams, src_vid_width, src_vid_height, NVCV_BGR,
                                            NVCV_U8, NVCV_CHUNKY, FLAG_useTritonGRPC ? NVCV_CPU : NVCV_CUDA, 1));
    }

  bail:
    return err;
  }

  ~LipsyncApp() {
    NvCVImage_Dealloc(&m_outVid);
    NvCVImage_Dealloc(&m_nthDstImg);
    NvCVImage_Dealloc(&m_nthSrcImg);
    NvCVImage_Dealloc(&m_firstSrcImg);
    NvCVImage_Dealloc(&m_nvTempResult);
    NvCVImage_Dealloc(&m_nthImg);
    NvCVImage_Dealloc(&m_outOverlayMatte);
    NvCVImage_Dealloc(&m_nthOverlayMatte);
    NvCVImage_Dealloc(&m_outOverlayImage);
    NvCVImage_Dealloc(&m_nthOverlayImage);
  }

  // Source image, Generated image
  NvCV_Status SetParameters(double src_video_fps, unsigned max_num_regions) {
    NvCV_Status err = NVCV_SUCCESS;
    cv::Mat src_img_cv_buffer;

    BAIL_IF_ERR(err = NvAR_SetObject(m_effect, NvAR_Parameter_Input(Image),
                                     NthImage(0, m_srcVid.height / m_numOfStreams, &m_srcVid, &m_firstSrcImg),
                                     sizeof(NvCVImage)));  // Set the first of the batched images in ...

    BAIL_IF_ERR(err = NvAR_SetObject(m_effect, NvAR_Parameter_Output(Image),
                                     NthImage(0, m_outVid.height / m_numOfStreams, &m_outVid, &m_nthDstImg),
                                     sizeof(NvCVImage)));  // Set the first of the batched images in ...

    if (FLAG_outputOverlay) {
      BAIL_IF_ERR(err = NvAR_SetObject(
                      m_effect, NvAR_Parameter_Output(OverlayMatte),
                      NthImage(0, m_outOverlayMatte.height / m_numOfStreams, &m_outOverlayMatte, &m_nthOverlayMatte),
                      sizeof(NvCVImage)));
      BAIL_IF_ERR(err = NvAR_SetObject(
                      m_effect, NvAR_Parameter_Output(OverlayImage),
                      NthImage(0, m_outOverlayImage.height / m_numOfStreams, &m_outOverlayImage, &m_nthOverlayImage),
                      sizeof(NvCVImage)));
    }

    BAIL_IF_ERR(err = NvAR_SetF32(m_effect, NvAR_Parameter_Config(VideoFPS), src_video_fps));
    BAIL_IF_ERR(err = NvAR_SetU32(m_effect, NvAR_Parameter_Config(Language), FLAG_language));
    if (max_num_regions > 0) {
      BAIL_IF_ERR(err = NvAR_SetU32(m_effect, NvAR_Parameter_Config(MaxNumRegions), max_num_regions));
    }
  bail:
    return err;
  }

  NvCV_Status GenerateNthOutputVizImage(unsigned n, cv::Mat& result) {
    // get NvAR_Parameter_Config(Ready) to check if the video is ready
    NvCV_Status err = NVCV_SUCCESS;
    unsigned* video_generation_ready;
    const void** video_generation_ready_ptr =
        const_cast<const void**>(reinterpret_cast<void**>(&video_generation_ready));
    BAIL_IF_ERR(err = NvAR_GetObject(m_effect, NvAR_Parameter_Output(Ready), video_generation_ready_ptr, 0));
    if (!video_generation_ready[n]) return NVCV_SUCCESS;
    BAIL_IF_ERR(err = GenerateNthVizImage(&m_outVid, n, CV_8UC3, result));

  bail:
    return err;
  }

  NvCV_Status GenerateNthOverlayMatteVizImage(unsigned n, cv::Mat& result) {
    cv::Mat alpha_mask;
    const NvCV_Status err = GenerateNthVizImage(&m_outOverlayMatte, n, CV_8UC1, alpha_mask);
    if (err != NVCV_SUCCESS) return err;
    cv::cvtColor(alpha_mask, result, cv::COLOR_GRAY2BGR);
    return NVCV_SUCCESS;
  }

  NvCV_Status GenerateNthOverlayImageVizImage(unsigned n, cv::Mat& result) {
    return GenerateNthVizImage(&m_outOverlayImage, n, CV_8UC3, result);
  }

  NvCV_Status GetNumInitialFrames(unsigned int& num_initial_frames) {
    NvCV_Status err = NVCV_SUCCESS;
    BAIL_IF_ERR(err = NvAR_GetU32(m_effect, NvAR_Parameter_Config(NumInitialFrames), &num_initial_frames));
  bail:
    return err;
  }

 private:
  NvCV_Status GenerateNthVizImage(NvCVImage* batched_output, unsigned n, int cv_type, cv::Mat& result) {
    const unsigned output_height = batched_output->height / m_numOfStreams;
    result = cv::Mat(output_height, batched_output->width, cv_type);
    NvCVImage_Init(&m_nvTempResult, result.cols, result.rows, static_cast<int>(result.step), result.data,
                   batched_output->pixelFormat, batched_output->componentType, batched_output->planar, NVCV_CPU);
    return NvCVImage_Transfer(NthImage(n, output_height, batched_output, &m_nthImg), &m_nvTempResult, 1, m_cudaStream,
                              &m_tmpImg);
  }
};

BaseApp* BaseApp::Create(const char* effect_name) {
  BaseApp* obj;

  if (!strcasecmp(effect_name, NvAR_Feature_LipSync))
    obj = new LipsyncApp;
  else
    return nullptr;
  obj->m_effectName = effect_name;
  return obj;
}

NvCV_Status BatchProcessVideos() {
  NvCV_Status err = NVCV_SUCCESS;
  unsigned num_streams = (unsigned)FLAG_srcAudioFiles.size();
  std::unique_ptr<BaseApp> app(BaseApp::Create(NvAR_Feature_LipSync));
  cv::Mat cv_img;
  NvCVImage nv_img;
  unsigned src_video_width = 0, src_video_height = 0;
  unsigned max_num_regions = 0;
  double src_video_fps;
  unsigned int init_latency_frame_count = 0;
  std::vector<std::vector<float>*> list_of_audio(num_streams);
  std::vector<cv::Mat> frames(num_streams), frames_t_1(num_streams);
  std::vector<unsigned> audio_nr_chunks(num_streams);
  std::vector<cv::Mat> src_img_buffer(num_streams);
  std::vector<cv::VideoWriter> list_of_writers(num_streams);
  std::vector<cv::VideoWriter> overlay_matte_writers(num_streams);
  std::vector<cv::VideoWriter> overlay_image_writers(num_streams);
  std::vector<cv::VideoCapture> list_of_captures(num_streams);
  std::vector<unsigned> batch_indices(num_streams);
  std::vector<unsigned> input_frame_indices(num_streams, 0);
  std::vector<unsigned> video_frame_counts(num_streams, 0);
  std::vector<std::vector<std::vector<NvAR_LipSyncRegion>>> lip_sync_regions(num_streams);
  std::vector<NvAR_LipSyncRegionData> lip_sync_region_batch;
  std::string asd_error_message;
  std::vector<float> audio_frame_batched;  // Contiguous buffer of all audio samples from all streams
  std::vector<unsigned> audio_frame_num_samples(num_streams, 0);  // Number of audio frame samples in each stream
  float* audio_input;
  unsigned batchsize = 0;
  unsigned frame_count = 0;
  unsigned input_num_samples = 0;
  const unsigned int samples_per_second = LipsyncConstants::kInputSampleRate;  // 16000 Hz
  std::vector<unsigned int> last_audio_end_sample(num_streams, 0);
  std::vector<double> frame_timestamp(num_streams);
  std::vector<bool> audio_finished(num_streams, false);
  std::vector<int> flush_frames_remaining;
  NvAR_LipSyncActivation* activation = nullptr;
  const void** activation_ptr = const_cast<const void**>(reinterpret_cast<void**>(&activation));
  BAIL_IF_FALSE(app != nullptr, err, NVCV_ERR_UNIMPLEMENTED);
  BAIL_IF_FALSE(num_streams > 0, err, NVCV_ERR_MISSINGINPUT);
  if (FLAG_srcVideoFiles.size() != num_streams) {
    printf("Error: The number of source video files must equal the number of source audio files.\n");
    return NVCV_ERR_MISMATCH;
  }
  if (!FLAG_srcAsdFiles.empty() && FLAG_srcAsdFiles.size() != num_streams) {
    printf("Error: The number of ASD JSONL files must equal the number of source video files.\n");
    return NVCV_ERR_MISMATCH;
  }
  BAIL_IF_FALSE(FLAG_outputFormat == "mp4" || FLAG_outputFormat == "avi", err, NVCV_ERR_GENERAL);

  // Assert video resolutions are the same
  for (unsigned i = 0; i < num_streams; i++) {
    // Open the video file
    list_of_captures[i].open(FLAG_srcVideoFiles[i], cv::CAP_FFMPEG);
    if (!list_of_captures[i].isOpened()) {
      printf("Error: Could not open %s.\n", FLAG_srcVideoFiles[i].c_str());
      return NVCV_ERR_READ;
    }

    // Retrieve resolution from metadata with implicit conversion
    unsigned width = list_of_captures[i].get(cv::CAP_PROP_FRAME_WIDTH);
    unsigned height = list_of_captures[i].get(cv::CAP_PROP_FRAME_HEIGHT);
    double fps = list_of_captures[i].get(cv::CAP_PROP_FPS);
    video_frame_counts[i] = static_cast<unsigned>(list_of_captures[i].get(cv::CAP_PROP_FRAME_COUNT));

    if (width == 0 || height == 0) {
      printf("Error: Could not retrieve resolution for %s.\n", FLAG_srcVideoFiles[i].c_str());
      return NVCV_ERR_READ;
    }

    if (i == 0) {
      src_video_width = width;
      src_video_height = height;
      src_video_fps = fps;
    } else if (src_video_width != width || src_video_height != height) {
      // For subsequent videos, compare against the first video's resolution
      printf("Error: Resolution of the videos must be the same.\n");
      return NVCV_ERR_MISMATCH;
    } else if (src_video_fps != fps) {
      printf("Error: FPS of the videos must be the same.\n");
      return NVCV_ERR_MISMATCH;
    }

    list_of_captures[i].set(cv::CAP_PROP_POS_FRAMES, 0);
  }

  if (!FLAG_srcAsdFiles.empty()) {
    for (unsigned i = 0; i < num_streams; ++i) {
      err = ReadActiveSpeakerDetectionAsLipSyncRegions(FLAG_srcAsdFiles[i], video_frame_counts[i], &lip_sync_regions[i],
                                                       &asd_error_message);
      if (err != NVCV_SUCCESS) {
        printf("ERROR: %s\n", asd_error_message.empty() ? NvCV_GetErrorStringFromCode(err) : asd_error_message.c_str());
        return NVCV_ERR_READ;
      }
      for (const std::vector<NvAR_LipSyncRegion>& frame_regions : lip_sync_regions[i]) {
        max_num_regions = std::max(max_num_regions, static_cast<unsigned>(frame_regions.size()));
      }
    }
  }

  // Read audio
  for (int i = 0; i < num_streams; i++) {
    if (!ReadWavFile(FLAG_srcAudioFiles[i], LipsyncConstants::kInputSampleRate, LipsyncConstants::kAudioNumChannels,
                     &list_of_audio[i], &input_num_samples, nullptr, -1, FLAG_verbose)) {
      printf("Unable to read wav file: %s\n", FLAG_srcAudioFiles[i].c_str());
      return NVCV_ERR_READ;
    }
  }

  BAIL_IF_ERR(err = app->Init(num_streams));                                                // Init effect
  BAIL_IF_ERR(err = app->AllocateBuffers(src_video_width, src_video_height, num_streams));  // Allocate buffers
  BAIL_IF_ERR(err = app->SetParameters(src_video_fps, max_num_regions));                    // Set IO and config
  BAIL_IF_ERR(err = app->Load());                                                           // Load the feature
  BAIL_IF_ERR(err = app->GetNumInitialFrames(init_latency_frame_count));
  flush_frames_remaining.resize(num_streams, init_latency_frame_count);

  for (unsigned i = 0; i < num_streams; i++) {
    if (!list_of_captures[i].isOpened()) continue;  // if video is not opened, we skip
    list_of_captures[i] >> frames[i];
    if (frames[i].empty() || audio_finished[i])  // if nothing read
      list_of_captures[i].release();             // closing the video
    else                                         // if a frame is read
      BAIL_IF_ERR(app->InitStream(i));           // Initialize stream
  }

  // Open video writers
  for (unsigned i = 0; i < num_streams; i++) {
    const std::string dst_video = GetOutputVideoPath(FLAG_srcVideoFiles[i]);

    list_of_writers[i].open(dst_video, StringToFourcc(FLAG_outputCodec), src_video_fps,
                            cv::Size(src_video_width, src_video_height));
    if (!list_of_writers[i].isOpened()) {
      printf("Error: Could not open video writer for video %s.\n", dst_video.c_str());
      return NVCV_ERR_WRITE;
    }

    if (FLAG_outputOverlay) {
      const std::string overlay_matte_video =
          GetOutputVideoPath(FLAG_srcVideoFiles[i], LipsyncConstants::kOverlayMatteOutputSuffix);
      overlay_matte_writers[i].open(overlay_matte_video, StringToFourcc(FLAG_outputCodec), src_video_fps,
                                    cv::Size(src_video_width, src_video_height));
      if (!overlay_matte_writers[i].isOpened()) {
        printf("Error: Could not open OverlayMatte video writer for video %s.\n", overlay_matte_video.c_str());
        return NVCV_ERR_WRITE;
      }

      const std::string overlay_image_video =
          GetOutputVideoPath(FLAG_srcVideoFiles[i], LipsyncConstants::kOverlayImageOutputSuffix);
      overlay_image_writers[i].open(overlay_image_video, StringToFourcc(FLAG_outputCodec), src_video_fps,
                                    cv::Size(src_video_width, src_video_height));
      if (!overlay_image_writers[i].isOpened()) {
        printf("Error: Could not open OverlayImage video writer for video %s.\n", overlay_image_video.c_str());
        return NVCV_ERR_WRITE;
      }
    }
  }

  while (1) {
    // Read inputs
    batchsize = 0;  // batchsize = number of active videos
    lip_sync_region_batch.clear();

    for (unsigned i = 0; i < num_streams; i++) {
      frame_timestamp[i] += 1.0f / src_video_fps;
      if (list_of_captures[i].isOpened()) {
        list_of_captures[i] >> frames_t_1[i];  // Reading the next frame to know if the video has ended
                                               // as it is not possible to know if current frame is last
                                               // without reading the next frame
        if (frames_t_1[i].empty()) {
          if (FLAG_verbose) {
            printf("Video Stream %d ending at frame %d\n ", i, frame_count);
          }
          list_of_captures[i].release();  // release the capture if video stream is ending
        }
      }

      if (frames[i].empty() || audio_finished[i]) {
        if (flush_frames_remaining[i] > 0) {
          // The LipSync feature has internal latency/lookahead that requires additional frames
          // to generate complete output for the last few input frames.
          flush_frames_remaining[i]--;
          if (FLAG_verbose) {
            printf("Flush frames remaining for stream %d: %d\n", i, flush_frames_remaining[i]);
          }
          if (flush_frames_remaining[i] == 0) {
            // Current frame is the last frame to be processed for this stream
            app->ReleaseStream(i);  // Triton requires NvAR_DeallocateState() to be called just before the last
                                    // inference for that video stream
          }
        } else {
          if (audio_finished[i]) {
            list_of_captures[i].release();  // release the capture if audio is finished
          }
          continue;
        }
      }
      if (!frames[i].empty()) {
        NVWrapperForCVMat(&frames[i], &nv_img);
        BAIL_IF_ERR(err = TransferToNthImage(batchsize, &nv_img, &app->m_srcVid, 1, app->m_cudaStream, &app->m_tmpImg));
      }
      std::vector<float> audio_frame;
      unsigned int audio_start_sample = last_audio_end_sample[i];
      unsigned requested_audio_end_sample = static_cast<unsigned int>(frame_timestamp[i] * samples_per_second);
      unsigned int audio_end_sample =
          std::min(static_cast<size_t>(requested_audio_end_sample), list_of_audio[i]->size());
      // Store end sample for next frame.
      last_audio_end_sample[i] = requested_audio_end_sample;
      // Pad with zeros for when audio is finished
      if (audio_finished[i]) {
        audio_frame.insert(audio_frame.end(), requested_audio_end_sample - audio_start_sample, 0.0f);
      } else {
        audio_frame.insert(audio_frame.end(), list_of_audio[i]->begin() + audio_start_sample,
                           list_of_audio[i]->begin() + audio_end_sample);
        // If we need padding, insert the required number of zeros and set audio_finished to true
        if (requested_audio_end_sample >= list_of_audio[i]->size()) {
          unsigned int num_padding = requested_audio_end_sample - audio_end_sample;
          if (FLAG_verbose) {
            printf("Audio Stream %d ending at frame %d\n", i, frame_count);
          }
          audio_finished[i] = true;
          audio_frame.insert(audio_frame.end(), num_padding, 0.0f);
        }
      }

      audio_frame_batched.insert(audio_frame_batched.end(), audio_frame.begin(), audio_frame.end());
      audio_frame_num_samples[batchsize] = audio_frame.size();
      if (!FLAG_srcAsdFiles.empty()) {
        size_t region_frame_index = input_frame_indices[i];
        if (frames[i].empty()) {
          if (region_frame_index == 0) {
            printf("Error: Cannot flush stream %u before processing an ASD frame.\n", i);
            return NVCV_ERR_READ;
          }
          --region_frame_index;
        }
        if (region_frame_index >= lip_sync_regions[i].size()) {
          printf("Error: No ASD regions are available for stream %u frame %zu.\n", i, region_frame_index);
          return NVCV_ERR_READ;
        }
        std::vector<NvAR_LipSyncRegion>& frame_regions = lip_sync_regions[i][region_frame_index];
        lip_sync_region_batch.push_back(
            frame_regions.empty()
                ? NvAR_LipSyncRegionData{nullptr, 0}
                : NvAR_LipSyncRegionData{frame_regions.data(), static_cast<uint8_t>(frame_regions.size())});
      }
      batch_indices[batchsize] = i;  // storing video indices for creating output videos
      batchsize++;                   // counting the number of active videos
    }

    if (batchsize == 0) break;
    if (FLAG_verbose) {
      std::cout << "Batchsize : " << batchsize << std::endl;
    }

    // Run batched inference
    BAIL_IF_ERR(err = app->Run(audio_frame_batched, audio_frame_num_samples, batch_indices.data(), batchsize,
                               lip_sync_region_batch));

    // Get activation values for the batch
    BAIL_IF_ERR(err = NvAR_GetObject(app->m_effect, NvAR_Parameter_Output(Activation), activation_ptr, 0));

    for (unsigned i = 0; i < batchsize; i++) {
      unsigned video_idx = batch_indices[i];

      // Write Output
      cv::Mat display_frame;
      BAIL_IF_ERR(err = app->GenerateNthOutputVizImage(i, display_frame));
      if (!display_frame.empty()) {
        list_of_writers[video_idx] << display_frame;

        if (FLAG_outputOverlay) {
          cv::Mat overlay_matte_frame;
          BAIL_IF_ERR(err = app->GenerateNthOverlayMatteVizImage(i, overlay_matte_frame));
          overlay_matte_writers[video_idx] << overlay_matte_frame;

          cv::Mat overlay_image_frame;
          BAIL_IF_ERR(err = app->GenerateNthOverlayImageVizImage(i, overlay_image_frame));
          overlay_image_writers[video_idx] << overlay_image_frame;
        }
      }

      // Update current frame
      if (!frames[video_idx].empty()) {
        ++input_frame_indices[video_idx];
      }
      frames[video_idx] = frames_t_1[video_idx].clone();  // copying the t+1 frame to current frame
      if (FLAG_verbose && activation) {
        std::cout << "Activation strength for video " << video_idx << " for frame " << frame_count << " is "
                  << activation[i].strength << std::endl;
      }
    }
    if (FLAG_verbose) {
      std::cout << "Finished processing for frame index : " << frame_count << std::endl;
    }
    frame_count++;
    audio_frame_batched.clear();
  }
bail:
  for (auto& writer : list_of_writers) writer.release();
  for (auto& writer : overlay_matte_writers) writer.release();
  for (auto& writer : overlay_image_writers) writer.release();
  return err;
}

int main(int argc, char** argv) {
  int num_errs;
  NvCV_Status nv_err;

  num_errs = ParseMyArgs(argc, argv);
  if (num_errs == kHelpRequested) return 0;
  if (num_errs) return num_errs;

  nv_err = NvAR_ConfigureLogger(FLAG_logLevel, FLAG_log.c_str(), nullptr, nullptr);
  if (NVCV_SUCCESS != nv_err)
    printf("%s: while configuring logger to \"%s\"\n", NvCV_GetErrorStringFromCode(nv_err), FLAG_log.c_str());
  nv_err = BatchProcessVideos();
  if (NVCV_SUCCESS != nv_err) {
    printf("Error: %s\n", NvCV_GetErrorStringFromCode(nv_err));
    num_errs = (int)nv_err;
  }
  return num_errs;
}
