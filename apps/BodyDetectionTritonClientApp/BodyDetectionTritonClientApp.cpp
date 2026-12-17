/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

#include <stdio.h>
#include <string.h>

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <limits>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "batchUtilities.h"
#include "nvAR.h"
#include "nvARBodyDetection.h"
#include "nvCVOpenCV.h"
#include "opencv2/core/utils/filesystem.hpp"
#include "opencv2/opencv.hpp"

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// Macros                                                                                                             //
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

// clang-format off
#define BAIL_IF_ERR(err) do { if (0 != (err)) { goto bail; } } while (0)
#define BAIL_IF_FALSE(x, err, code) do { if (!(x)) { err = code; goto bail; } } while (0)
#define BAIL(err, code) do { err = code; goto bail; } while (0)
// clang-format on

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// Static constants                                                                                                   //
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static constexpr int kHelpRequested = -1;
static constexpr double kFallbackFrameRate = 30.0;
static constexpr double kMillisecondsPerSecond = 1000.0;
static constexpr int kTrackCountHeaderWidth = std::numeric_limits<uint32_t>::digits10 + 1;

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// Global variables                                                                                                   //
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

bool FLAG_verbose = false;
bool FLAG_useTritonGRPC = false;
std::string FLAG_tritonURL = "localhost:8001";
std::string FLAG_outputCodec = "mp4v";
std::string FLAG_outputFormat = "mp4";
std::string FLAG_outputTag = "output";
std::string FLAG_log = "stderr";
std::string FLAG_outDir = ".";
std::vector<std::string> FLAG_srcVideoFiles;
uint32_t FLAG_logLevel = NVCV_LOG_ERROR;
std::vector<uint32_t> FLAG_mode;
std::vector<uint32_t> FLAG_temporal;

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// Static function declarations                                                                                       //
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static bool GetFlagArgVal(const char* flag, const char* arg, const char** val);
static bool GetFlagArgVal(const char* flag, const char* arg, std::string* val);
static bool GetFlagArgVal(const char* flag, const char* arg, bool* val);
static bool GetFlagArgVal(const char* flag, const char* arg, bool* val, int* errs);
static bool GetFlagArgVal(const char* flag, const char* arg, int64_t* val);
static bool GetFlagArgVal(const char* flag, const char* arg, uint32_t* val);
static bool GetFlagArgValAndSplit(const char* flag, const char* arg, std::vector<std::string>* vals,
                                  bool preserve_empty = false);
static bool GetFlagArgValAndSplit(const char* flag, const char* arg, std::vector<uint32_t>* vals, int* errs);
static bool WriteRawBboxFrame(std::ostream& output, size_t frame_id, const NvAR_BBoxes& boxes,
                             const float* confidence);
static bool WriteTrackedBboxFrame(std::ostream& output, size_t frame_id, const NvAR_TrackingBBoxes& boxes);
static void Usage();
static int32_t StringToFourcc(const std::string& str);
static int ParseMyArgs(int argc, char** argv);
static cv::Rect ClipRect(const NvAR_Rect& box, int width, int height);
static cv::Scalar ColorForTrackId(unsigned int tracking_id);
static double ResolveFrameRate(cv::VideoCapture* capture);
static std::string OutputPath(const std::string& source_video, const std::string& extension);

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// Class definitions                                                                                                  //
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

class App {
 public:
  App();
  ~App();

  NvCV_Status Initialize();
  NvCV_Status OpenInputVideo();
  NvCV_Status OpenOutputVideo();
  NvCV_Status OpenOutputBboxTxtFile();
  NvCV_Status Run();
  NvCV_Status CloseInputVideo();
  NvCV_Status CloseOutputVideo();
  NvCV_Status CloseOutputText();

 private:
  enum class StreamStatus { Allocated, Active, StartUncertain, EndUncertain, Finished };

  NvCV_Status InitTriton();
  NvCV_Status Load();
  NvCV_Status InitStream(uint32_t n);
  NvCV_Status ReleaseStream(uint32_t n);
  NvCV_Status RollbackStreamInitialization();
  NvCV_Status AllocateBuffers();
  NvCV_Status SetParameters();
  NvCV_Status BindStateParameters(uint32_t batch_index, uint32_t video_idx);
  NvCV_Status RunBatch(const std::vector<bool>& batch_active, std::vector<cv::Mat>& frames,
                      bool* inference_attempted = nullptr);
  NvCV_Status BindStreamForCleanup(uint32_t v);
  NvCV_Status FinalizeUnusedStream(uint32_t v);
  NvCV_Status FinalizeSubmittedStream(uint32_t v, StreamStatus stream_status, std::vector<cv::Mat>& frames);
  NvCV_Status FinalizeStreamsAfterFailure(const std::vector<StreamStatus>& stream_status, std::vector<cv::Mat>& frames);
  void DrawOutputs(unsigned batch_index, unsigned video_idx, cv::Mat* frame) const;

  // Triton connection
  std::string m_effectName;
  NvAR_TritonServer m_triton;
  NvAR_FeatureHandle m_effect;
  CUstream m_cudaStream;

  // Stream management
  uint32_t m_numVideoStreams;
  std::vector<NvAR_StateHandle> m_arrayOfAllStateObjects;
  std::vector<NvAR_StateHandle> m_batchOfStateObjects;

  // Video I/O
  std::vector<cv::VideoCapture> m_videoCaptures;
  std::vector<cv::VideoWriter> m_videoWriters;
  std::vector<std::ofstream> m_textOutputStreams;
  // Retain only distinct tracking IDs to update the text header at close.
  std::vector<std::set<uint32_t>> m_textOutputTrackIds;
  std::vector<size_t> m_textOutputFrameCounts;
  uint32_t m_srcVideoWidth;
  uint32_t m_srcVideoHeight;
  std::vector<double> m_videoFpsPerStream;

  // Image buffers
  NvCVImage m_srcVid{};
  NvCVImage m_tmpImg{};
  NvCVImage m_inputImgView{};

  // Output storage indexed by video stream.
  unsigned int m_maxBoxesPerFrame = 0U;
  std::vector<std::vector<NvAR_Rect>> m_outputRawBoxesPerStream;
  std::vector<std::vector<NvAR_TrackingBBox>> m_outputBoxesPerStream;

  // Batch-position-indexed output arrays.
  std::vector<NvAR_BBoxes> m_batchRawBoxes;
  std::vector<NvAR_TrackingBBoxes> m_batchOutputTrackingData;
  std::vector<float> m_batchConfidence;
  std::vector<size_t> m_batchConfidenceOffsets;
};

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// Static function definitions                                                                                        //
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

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
  *val = s + 1;
  return true;
}

static bool WriteRawBboxFrame(std::ostream& output, size_t frame_id, const NvAR_BBoxes& boxes,
                             const float* confidence) {
  for (unsigned i = 0U; i < boxes.num_boxes; ++i) {
    const NvAR_Rect& box = boxes.boxes[i];
    output << frame_id << ' ' << box.x << ' ' << box.y << ' ' << box.width << ' ' << box.height << ' '
           << confidence[i] << '\n';
  }
  output.flush();
  return output.good();
}

static bool WriteTrackedBboxFrame(std::ostream& output, size_t frame_id, const NvAR_TrackingBBoxes& boxes) {
  std::map<uint32_t, NvAR_Rect> frame;
  for (unsigned i = 0U; i < boxes.num_boxes; ++i)
    frame.emplace(boxes.boxes[i].tracking_id, boxes.boxes[i].bbox);
  for (const auto& entry : frame) {
    const NvAR_Rect& box = entry.second;
    output << frame_id << ' ' << entry.first << ' ' << box.x << ' ' << box.y << ' ' << box.width << ' '
           << box.height << '\n';
  }
  output.flush();
  return output.good();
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
    if (valStr == NULL || strcasecmp(valStr, "true") == 0 || strcasecmp(valStr, "on") == 0 ||
        strcasecmp(valStr, "yes") == 0 || strcasecmp(valStr, "1") == 0) {
      *val = true;
    } else if (strcasecmp(valStr, "false") == 0 || strcasecmp(valStr, "off") == 0 || strcasecmp(valStr, "no") == 0 ||
               strcasecmp(valStr, "0") == 0) {
      *val = false;
    } else {
      success = false;
    }
  }
  return success;
}

static bool GetFlagArgVal(const char* flag, const char* arg, bool* val, int* errs) {
  const char* valStr;
  if (!GetFlagArgVal(flag, arg, &valStr)) return false;
  if (!GetFlagArgVal(flag, arg, val)) {
    printf("ERROR: --%s expects true/false, on/off, yes/no, or 1/0; got \"%s\"\n", flag, valStr ? valStr : "");
    ++(*errs);
  }
  return true;
}

static bool GetFlagArgVal(const char* flag, const char* arg, int64_t* val) {
  const char* valStr;
  bool success = GetFlagArgVal(flag, arg, &valStr);
  if (success) *val = strtol(valStr, NULL, 10);
  return success;
}

static bool GetFlagArgVal(const char* flag, const char* arg, uint32_t* val) {
  int64_t longVal;
  bool success = GetFlagArgVal(flag, arg, &longVal);
  if (success) {
    *val = static_cast<uint32_t>(longVal);
  }
  return success;
}

static bool GetFlagArgValAndSplit(const char* flag, const char* arg, std::vector<std::string>* vals,
                                  bool preserve_empty) {
  const char* valStr;
  if (!GetFlagArgVal(flag, arg, &valStr)) return false;

  if (valStr) {
    std::string value(valStr);
    std::istringstream iss(value);
    std::string part;
    while (std::getline(iss, part, ',')) {
      if (preserve_empty || !part.empty()) {
        vals->push_back(part);
      }
    }
    if (preserve_empty && (value.empty() || value.back() == ',')) vals->push_back("");
  } else if (preserve_empty) {
    vals->push_back("");
  }
  return true;
}

static bool GetFlagArgValAndSplit(const char* flag, const char* arg, std::vector<uint32_t>* vals, int* errs) {
  std::vector<std::string> entries;
  if (!GetFlagArgValAndSplit(flag, arg, &entries, true)) return false;
  const size_t first_entry = vals->size();
  for (size_t i = 0U; i < entries.size(); ++i) {
    uint32_t value = 0U;
    bool valid = !entries[i].empty();
    for (char digit : entries[i]) {
      if (digit < '0' || digit > '9' ||
          value > (std::numeric_limits<uint32_t>::max() - static_cast<uint32_t>(digit - '0')) / 10U) {
        valid = false;
        break;
      }
      value = value * 10U + static_cast<uint32_t>(digit - '0');
    }
    if (!valid) {
      printf("ERROR: --%s entry %zu must be an unsigned integer\n", flag, first_entry + i + 1U);
      ++(*errs);
      continue;
    }
    vals->push_back(value);
  }
  return true;
}

static void Usage() {
  printf(
      "BodyDetectionTritonClientApp [flags ...]\n"
      "  where flags are:\n"
      "  --verbose[=(true|false)]           Print verbose information (default: false)\n"
      "  --url=<URL>                        URL to the Triton server\n"
      "  --grpc[=(true|false)]              Use gRPC instead of CUDA shared memory (default: false)\n"
      "  --out_dir=<path>                   Directory for all output videos and bbox text files (default: .)\n"
      "  --output_tag=<prefix>              Prefix for output video and bbox filenames (default: output)\n"
      "  --output_codec=<fourcc>            Output codec (default: mp4v -- MPEG-4)\n"
      "  --output_format=<format>           Output video format (default: mp4)\n"
      "  --log=<file>                       Log SDK errors to a file, stderr or empty (default: stderr)\n"
      "  --log_level=<N>                    Log level: FATAL=0, ERROR=1, WARNING=2, INFO=3 (default: 1)\n"
      "  --src_videos=<v0,v1,...>           Comma separated list of identically sized source video files\n"
      "  --mode=<m0,m1,...>                 One 0 (raw) or 1 (tracking) value per source video (default: 1 for each)\n"
      "  --temporal=<t0,t1,...>             One 0 (disabled) or 1 (enabled) value per source video (default: 0 for each)\n"
      "                                     Temporal 1 requires mode 0 (raw) for that video\n"
      "  --help                             Print out this message\n");
}

static int32_t StringToFourcc(const std::string& str) {
  union chint {
    int32_t i;
    char c[4];
  };
  chint x = {0};
  for (int32_t n = (str.size() < 4) ? static_cast<int32_t>(str.size()) : 4; n--;) x.c[n] = str[n];
  return x.i;
}

static int ParseMyArgs(int argc, char** argv) {
  int errs = 0;
  for (--argc, ++argv; argc--; ++argv) {
    bool help;
    const char* arg = *argv;
    if (arg[0] == '-') {
      if (arg[1] == '-') {                                                 // double-dash
        if (GetFlagArgVal("verbose", arg, &FLAG_verbose, &errs) ||         //
            GetFlagArgVal("url", arg, &FLAG_tritonURL) ||                  //
            GetFlagArgVal("grpc", arg, &FLAG_useTritonGRPC, &errs) ||      //
            GetFlagArgVal("out_dir", arg, &FLAG_outDir) ||                 //
            GetFlagArgVal("output_tag", arg, &FLAG_outputTag) ||          //
            GetFlagArgVal("log", arg, &FLAG_log) ||                        //
            GetFlagArgVal("output_codec", arg, &FLAG_outputCodec) ||       //
            GetFlagArgVal("output_format", arg, &FLAG_outputFormat) ||     //
            GetFlagArgVal("log_level", arg, &FLAG_logLevel)) {
          continue;
        } else if (GetFlagArgVal("help", arg, &help)) {
          Usage();
          return kHelpRequested;
        } else if (GetFlagArgValAndSplit("src_videos", arg, &FLAG_srcVideoFiles)) {
          continue;
        } else if (GetFlagArgValAndSplit("mode", arg, &FLAG_mode, &errs) ||
                   GetFlagArgValAndSplit("temporal", arg, &FLAG_temporal, &errs)) {
          continue;
        } else {
          printf("Unknown flag: \"%s\"\n", arg);
          ++errs;
        }
      } else {  // single dash
        for (++arg; *arg; ++arg) {
          if (*arg == 'v') {
            FLAG_verbose = true;
          } else {
            printf("Unknown flag: \"-%c\"\n", *arg);
            ++errs;
          }
        }
      }
    } else {
      printf("Unknown argument: \"%s\"\n", arg);
      ++errs;
    }
  }
  return errs;
}

static std::string OutputPath(const std::string& source_video, const std::string& extension) {
  const size_t separator = source_video.find_last_of("/\\");
  const std::string filename = source_video.substr(separator == std::string::npos ? 0U : separator + 1U);
  const std::string stem = filename.substr(0, filename.find_last_of('.'));
  const char last = FLAG_outDir.back();
  return FLAG_outDir + (last == '/' || last == '\\' ? "" : "/") + FLAG_outputTag + "_" + stem + "." + extension;
}

static cv::Scalar ColorForTrackId(unsigned int tracking_id) {
  static const cv::Scalar kPalette[] = {
      cv::Scalar(0, 0, 255),   cv::Scalar(0, 255, 0),   cv::Scalar(255, 0, 0),   cv::Scalar(0, 255, 255),
      cv::Scalar(255, 0, 255), cv::Scalar(255, 255, 0), cv::Scalar(255, 128, 0), cv::Scalar(128, 0, 255),
      cv::Scalar(0, 128, 255), cv::Scalar(128, 255, 0),
  };
  return kPalette[tracking_id % (sizeof(kPalette) / sizeof(kPalette[0]))];
}

static cv::Rect ClipRect(const NvAR_Rect& box, int width, int height) {
  const int left = std::max(0, static_cast<int>(std::lround(box.x)));
  const int top = std::max(0, static_cast<int>(std::lround(box.y)));
  const int right = std::min(width, static_cast<int>(std::lround(box.x + box.width)));
  const int bottom = std::min(height, static_cast<int>(std::lround(box.y + box.height)));
  return cv::Rect(left, top, std::max(0, right - left), std::max(0, bottom - top));
}

static double ResolveFrameRate(cv::VideoCapture* capture) {
  if (!capture) return kFallbackFrameRate;
  double frame_rate = capture->get(cv::CAP_PROP_FPS);
  if (std::isfinite(frame_rate) && frame_rate > 0.0) return frame_rate;

  const double original_frame = capture->get(cv::CAP_PROP_POS_FRAMES);
  cv::Mat first;
  cv::Mat second;
  capture->set(cv::CAP_PROP_POS_FRAMES, 0.0);
  if (capture->read(first)) {
    const double first_timestamp = capture->get(cv::CAP_PROP_POS_MSEC);
    if (capture->read(second)) {
      const double second_timestamp = capture->get(cv::CAP_PROP_POS_MSEC);
      const double delta_ms = second_timestamp - first_timestamp;
      if (std::isfinite(delta_ms) && delta_ms > 0.0) frame_rate = kMillisecondsPerSecond / delta_ms;
    }
  }
  capture->set(cv::CAP_PROP_POS_FRAMES, original_frame);
  return std::isfinite(frame_rate) && frame_rate > 0.0 ? frame_rate : kFallbackFrameRate;
}

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// Member function definitions                                                                                        //
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

App::App()
    : m_triton(nullptr),
      m_effect(nullptr),
      m_cudaStream(0),
      m_numVideoStreams(0),
      m_srcVideoWidth(0),
      m_srcVideoHeight(0) {
  m_effectName = NvAR_Feature_BodyDetection;
}

App::~App() {
  if (m_effect) {
    for (uint32_t v = 0; v < m_arrayOfAllStateObjects.size(); ++v) {
      if (m_arrayOfAllStateObjects[v]) ReleaseStream(v);
    }
  }
  NvCVImage_Dealloc(&m_srcVid);
  NvCVImage_Dealloc(&m_tmpImg);

  if (m_effect) {
    NvAR_Destroy(m_effect);
    m_effect = nullptr;
  }
  if (m_cudaStream) NvAR_CudaStreamDestroy(m_cudaStream);
  if (m_triton) NvAR_DisconnectTritonServer(m_triton);

  CloseInputVideo();
  CloseOutputVideo();
  CloseOutputText();
}

NvCV_Status App::InitTriton() {
  NvCV_Status err = NVCV_SUCCESS;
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
  if (FLAG_verbose) {
    printf("Using triton server\n");
  }
bail:
  return err;
}
NvCV_Status App::Load() { return NvAR_Load(m_effect); }

NvCV_Status App::InitStream(uint32_t n) { return NvAR_AllocateState(m_effect, &m_arrayOfAllStateObjects[n]); }

NvCV_Status App::ReleaseStream(uint32_t n) { return NvAR_DeallocateState(m_effect, m_arrayOfAllStateObjects[n]); }

NvCV_Status App::RollbackStreamInitialization() {
  NvCV_Status err = NVCV_SUCCESS;
  // No request has been submitted: mark each allocated state END and synchronize to delete it locally.
  for (uint32_t v = 0; v < m_numVideoStreams; ++v) {
    if (!m_arrayOfAllStateObjects[v]) continue;
    BAIL_IF_ERR(err = NvAR_SetU32(m_effect, NvAR_Parameter_Config(BatchSize), 1U));
    BAIL_IF_ERR(err = NvAR_SetObject(m_effect, NvAR_Parameter_InOut(State), &m_arrayOfAllStateObjects[v], 1U));
    BAIL_IF_ERR(err = ReleaseStream(v));
    BAIL_IF_ERR(err = NvAR_SynchronizeTriton(m_effect));
    m_arrayOfAllStateObjects[v] = nullptr;
  }
  BAIL_IF_ERR(err = NvAR_SetObject(m_effect, NvAR_Parameter_InOut(State), nullptr, 0U));

bail:
  return err;
}

NvCV_Status App::AllocateBuffers() {
  NvCV_Status err = NVCV_SUCCESS;

  BAIL_IF_ERR(err = NvAR_GetU32(m_effect, NvAR_Parameter_Config(MaxBoxesPerFrame), &m_maxBoxesPerFrame));
  BAIL_IF_FALSE(m_maxBoxesPerFrame > 0U && m_maxBoxesPerFrame <= std::numeric_limits<uint8_t>::max(), err,
                NVCV_ERR_PARAMETER);

  // Allocate batched image buffer.
  BAIL_IF_ERR(err = AllocateBatchBuffer(&m_srcVid, m_numVideoStreams, m_srcVideoWidth, m_srcVideoHeight, NVCV_BGR,
                                        NVCV_U8, NVCV_CHUNKY, FLAG_useTritonGRPC ? NVCV_CPU : NVCV_CUDA, 1));

                                           
  m_arrayOfAllStateObjects.resize(m_numVideoStreams, nullptr);
  m_batchOfStateObjects.resize(m_numVideoStreams, nullptr);
  
  // Allocate output buffers
  m_outputRawBoxesPerStream.resize(m_numVideoStreams);
  m_outputBoxesPerStream.resize(m_numVideoStreams);
  for (uint32_t i = 0; i < m_numVideoStreams; ++i) {
    m_outputRawBoxesPerStream[i].resize(m_maxBoxesPerFrame);
    m_outputBoxesPerStream[i].resize(m_maxBoxesPerFrame);
  }

bail:
  return err;
}

NvCV_Status App::SetParameters() {
  NvCV_Status err = NVCV_SUCCESS;

  BAIL_IF_ERR(err = NvAR_SetU32(m_effect, NvAR_Parameter_Config(BatchSize), m_numVideoStreams));
  BAIL_IF_ERR(err = NvAR_SetObject(m_effect, NvAR_Parameter_Input(Image),
                                   NthImage(0, m_srcVid.height / m_numVideoStreams, &m_srcVid, &m_inputImgView),
                                   sizeof(NvCVImage)));

bail:
  return err;
}

NvCV_Status App::BindStateParameters(uint32_t batch_index, uint32_t video_idx) {
  NvCV_Status err = NVCV_SUCCESS;
  NvAR_StateHandle state_object = m_arrayOfAllStateObjects[video_idx];

  BAIL_IF_ERR(err = NvAR_SetU32(m_effect, NvAR_Parameter_Config(BatchSize), 1));
  BAIL_IF_ERR(err = NvAR_SetObject(m_effect, NvAR_Parameter_InOut(State), &state_object, 1));
  BAIL_IF_ERR(err = NvAR_SetF64(m_effect, NvAR_Parameter_Config(FrameRate), m_videoFpsPerStream[video_idx]));
  BAIL_IF_ERR(err = NvAR_SetU32(m_effect, NvAR_Parameter_Config(Temporal), 0));
  BAIL_IF_ERR(err = NvAR_SetU32(m_effect, NvAR_Parameter_Config(TrackingEnabled),
                                FLAG_mode[video_idx]));
  if (FLAG_temporal[video_idx] == 1U)
    BAIL_IF_ERR(err = NvAR_SetU32(m_effect, NvAR_Parameter_Config(Temporal), 1));

  if (FLAG_mode[video_idx] == 1U) {
    m_batchOutputTrackingData[batch_index] = {m_outputBoxesPerStream[video_idx].data(), 0,
                                              static_cast<uint8_t>(m_maxBoxesPerFrame)};
    BAIL_IF_ERR(err = NvAR_SetObject(m_effect, NvAR_Parameter_Output(BoundingBoxes), nullptr, 0));
    BAIL_IF_ERR(err = NvAR_SetF32Array(m_effect, NvAR_Parameter_Output(BoundingBoxesConfidence), nullptr, 0));
    BAIL_IF_ERR(err = NvAR_SetObject(m_effect, NvAR_Parameter_Output(TrackingBoundingBoxes),
                                     &m_batchOutputTrackingData[batch_index], sizeof(NvAR_TrackingBBoxes)));
  } else {
    m_batchRawBoxes[batch_index] = {m_outputRawBoxesPerStream[video_idx].data(), 0,
                                    static_cast<uint8_t>(m_maxBoxesPerFrame)};
    BAIL_IF_ERR(err = NvAR_SetObject(m_effect, NvAR_Parameter_Output(TrackingBoundingBoxes), nullptr, 0));
    BAIL_IF_ERR(err = NvAR_SetObject(m_effect, NvAR_Parameter_Output(BoundingBoxes), &m_batchRawBoxes[batch_index],
                                     sizeof(NvAR_BBoxes)));
    BAIL_IF_ERR(err = NvAR_SetF32Array(m_effect, NvAR_Parameter_Output(BoundingBoxesConfidence),
                                       &m_batchConfidence[batch_index * m_maxBoxesPerFrame], m_maxBoxesPerFrame));
  }

bail:
  return err;
}

NvCV_Status App::Initialize() {
  NvCV_Status err = NVCV_SUCCESS;
  BAIL_IF_ERR(err = InitTriton());
  BAIL_IF_ERR(err = AllocateBuffers());
  BAIL_IF_ERR(err = SetParameters());
  BAIL_IF_ERR(err = Load());

  if (FLAG_verbose) {
    printf("Number of video streams: %u\n", m_numVideoStreams);
  }

bail:
  return err;
}

NvCV_Status App::OpenInputVideo() {
  NvCV_Status err = NVCV_SUCCESS;

  m_numVideoStreams = static_cast<uint32_t>(FLAG_srcVideoFiles.size());
  BAIL_IF_FALSE(m_numVideoStreams > 0, err, NVCV_ERR_MISSINGINPUT);
  BAIL_IF_FALSE(FLAG_outputFormat == "mp4" || FLAG_outputFormat == "avi", err, NVCV_ERR_PARAMETER);

  m_videoCaptures.resize(m_numVideoStreams);
  m_videoFpsPerStream.resize(m_numVideoStreams);

  for (uint32_t i = 0; i < m_numVideoStreams; i++) {
    m_videoCaptures[i].open(FLAG_srcVideoFiles[i], cv::CAP_FFMPEG);
    if (!m_videoCaptures[i].isOpened()) {
      printf("Error: Could not open %s.\n", FLAG_srcVideoFiles[i].c_str());
      BAIL(err, NVCV_ERR_READ);
    }

    uint32_t width = static_cast<uint32_t>(m_videoCaptures[i].get(cv::CAP_PROP_FRAME_WIDTH));
    uint32_t height = static_cast<uint32_t>(m_videoCaptures[i].get(cv::CAP_PROP_FRAME_HEIGHT));

    if (width == 0 || height == 0) {
      printf("Error: Could not retrieve resolution for %s.\n", FLAG_srcVideoFiles[i].c_str());
      BAIL(err, NVCV_ERR_READ);
    }

    if (i == 0) {
      m_srcVideoWidth = width;
      m_srcVideoHeight = height;
    } else if (m_srcVideoWidth != width || m_srcVideoHeight != height) {
      printf("Error: Resolution of all videos must be the same.\n");
      BAIL(err, NVCV_ERR_MISMATCH);
    }

    m_videoFpsPerStream[i] = ResolveFrameRate(&m_videoCaptures[i]);
    m_videoCaptures[i].release();
    m_videoCaptures[i].open(FLAG_srcVideoFiles[i], cv::CAP_FFMPEG);
    BAIL_IF_FALSE(m_videoCaptures[i].isOpened(), err, NVCV_ERR_READ);
    m_videoCaptures[i].set(cv::CAP_PROP_POS_FRAMES, 0);

    if (FLAG_verbose) {
      printf("Opened video %u: %s (%ux%u @ %.2f fps)\n", i, FLAG_srcVideoFiles[i].c_str(), width, height,
             m_videoFpsPerStream[i]);
    }
  }

bail:
  return err;
}

NvCV_Status App::OpenOutputVideo() {
  NvCV_Status err = NVCV_SUCCESS;

  m_videoWriters.resize(m_numVideoStreams);

  for (uint32_t i = 0; i < m_numVideoStreams; i++) {
    const std::string dst_video = OutputPath(FLAG_srcVideoFiles[i], FLAG_outputFormat);

    m_videoWriters[i].open(dst_video, StringToFourcc(FLAG_outputCodec), m_videoFpsPerStream[i],
                           cv::Size(m_srcVideoWidth, m_srcVideoHeight));
    if (!m_videoWriters[i].isOpened()) {
      printf("Error: Could not open video writer for %s.\n", dst_video.c_str());
      BAIL(err, NVCV_ERR_WRITE);
    }

    if (FLAG_verbose) {
      printf("Output video %u: %s\n", i, dst_video.c_str());
    }
  }

bail:
  return err;
}

NvCV_Status App::OpenOutputBboxTxtFile() {
  NvCV_Status err = NVCV_SUCCESS;

  m_textOutputStreams.resize(m_numVideoStreams);
  m_textOutputTrackIds.resize(m_numVideoStreams);
  m_textOutputFrameCounts.resize(m_numVideoStreams, 0U);

  for (uint32_t i = 0; i < m_numVideoStreams; i++) {
    const std::string dst_text = OutputPath(FLAG_srcVideoFiles[i], "txt");
    m_textOutputStreams[i].open(dst_text);
    if (!m_textOutputStreams[i].good())
      printf("Error: Could not open bbox text output file %s.\n", dst_text.c_str());
    BAIL_IF_FALSE(m_textOutputStreams[i].good(), err, NVCV_ERR_WRITE);
    m_textOutputStreams[i] << std::fixed << std::setprecision(2);
    if (FLAG_mode[i] == 1U) {
      // Reserve a fixed-width count so finalization can update it without moving rows.
      m_textOutputStreams[i] << std::left << std::setw(kTrackCountHeaderWidth) << 0U << std::right << '\n';
      BAIL_IF_FALSE(m_textOutputStreams[i].good(), err, NVCV_ERR_WRITE);
    }

    if (FLAG_verbose) {
      printf("Output bbox text %u: %s\n", i, dst_text.c_str());
    }
  }

bail:
  return err;
}

NvCV_Status App::RunBatch(const std::vector<bool>& batch_active, std::vector<cv::Mat>& frames,
                        bool* inference_attempted) {
  NvCV_Status err = NVCV_SUCCESS;
  const unsigned batch_size_to_process = static_cast<unsigned>(std::count(batch_active.begin(), batch_active.end(), true));
  unsigned batch_index = 0U;
  if (inference_attempted) *inference_attempted = false;
  if (batch_size_to_process == 0U) goto bail;

  for (unsigned video_idx = 0U; video_idx < batch_active.size(); ++video_idx) {
    if (!batch_active[video_idx]) continue;
    NvCVImage source{};
    (void)NVWrapperForCVMat(&frames[video_idx], &source);
    BAIL_IF_ERR(err = TransferToNthImage(batch_index, &source, &m_srcVid, 1.0F, m_cudaStream, &m_tmpImg));
    m_batchOfStateObjects[batch_index] = m_arrayOfAllStateObjects[video_idx];
    ++batch_index;
  }

  BAIL_IF_ERR(err = NvAR_SetU32(m_effect, NvAR_Parameter_Config(BatchSize), batch_size_to_process));
  BAIL_IF_ERR(err = NvAR_SetObject(m_effect, NvAR_Parameter_Input(Image), &m_inputImgView, sizeof(m_inputImgView)));
  BAIL_IF_ERR(err = NvAR_SetObject(m_effect, NvAR_Parameter_InOut(State), m_batchOfStateObjects.data(),
                                   static_cast<unsigned long>(batch_size_to_process)));

  m_batchRawBoxes.assign(batch_size_to_process, NvAR_BBoxes{});
  m_batchOutputTrackingData.assign(batch_size_to_process, NvAR_TrackingBBoxes{});
  m_batchConfidence.clear();
  m_batchConfidenceOffsets.assign(batch_size_to_process, 0U);
  batch_index = 0U;
  for (unsigned video_idx = 0U; video_idx < batch_active.size(); ++video_idx) {
    if (!batch_active[video_idx]) continue;
    if (FLAG_mode[video_idx] == 1U) {
      std::vector<NvAR_TrackingBBox>& storage = m_outputBoxesPerStream[video_idx];
      m_batchOutputTrackingData[batch_index] = {storage.data(), 0U, static_cast<uint8_t>(storage.size())};
    } else {
      std::vector<NvAR_Rect>& storage = m_outputRawBoxesPerStream[video_idx];
      m_batchRawBoxes[batch_index] = {storage.data(), 0U, static_cast<uint8_t>(storage.size())};
      m_batchConfidenceOffsets[batch_index] = m_batchConfidence.size();
      m_batchConfidence.resize(m_batchConfidence.size() + storage.size(), 0.0F);
    }
    ++batch_index;
  }
  BAIL_IF_ERR(err = NvAR_SetObject(m_effect, NvAR_Parameter_Output(BoundingBoxes), m_batchRawBoxes.data(),
                                   sizeof(NvAR_BBoxes)));
  BAIL_IF_ERR(err = NvAR_SetObject(m_effect, NvAR_Parameter_Output(TrackingBoundingBoxes),
                                   m_batchOutputTrackingData.data(), sizeof(NvAR_TrackingBBoxes)));
  BAIL_IF_ERR(err = NvAR_SetF32Array(m_effect, NvAR_Parameter_Output(BoundingBoxesConfidence),
                                     m_batchConfidence.empty() ? nullptr : m_batchConfidence.data(),
                                     static_cast<int>(m_batchConfidence.size())));

  if (FLAG_verbose) printf("Running client batch of %u active streams\n", batch_size_to_process);
  if (inference_attempted) *inference_attempted = true;
  BAIL_IF_ERR(err = NvAR_Run(m_effect));
  BAIL_IF_ERR(err = NvAR_SynchronizeTriton(m_effect));

bail:
  return err;
}

NvCV_Status App::BindStreamForCleanup(uint32_t v) {
  NvCV_Status err = NVCV_SUCCESS;
  BAIL_IF_ERR(err = NvAR_SetU32(m_effect, NvAR_Parameter_Config(BatchSize), 1U));
  BAIL_IF_ERR(err = NvAR_SetObject(m_effect, NvAR_Parameter_InOut(State), &m_arrayOfAllStateObjects[v], 1U));

bail:
  return err;
}

NvCV_Status App::FinalizeUnusedStream(uint32_t v) {
  NvCV_Status err = NVCV_SUCCESS;
  // No request was attempted for this stream. Delete only its local state through SDK synchronization.
  BAIL_IF_ERR(err = BindStreamForCleanup(v));
  BAIL_IF_ERR(err = ReleaseStream(v));
  BAIL_IF_ERR(err = NvAR_SynchronizeTriton(m_effect));

bail:
  return err;
}

NvCV_Status App::FinalizeSubmittedStream(uint32_t v, StreamStatus stream_status, std::vector<cv::Mat>& frames) {
  NvCV_Status err = NVCV_SUCCESS;
  std::vector<bool> cleanup_active(m_numVideoStreams, false);
  if (stream_status == StreamStatus::StartUncertain) {
    // No END was marked. Clear START before marking END, without deleting the handle.
    BAIL_IF_ERR(err = BindStreamForCleanup(v));
    BAIL_IF_ERR(err = NvAR_SynchronizeTriton(m_effect));
  }
  // Submit one final END request; cleanup failures are not retried.
  if (stream_status == StreamStatus::StartUncertain || stream_status == StreamStatus::EndUncertain)
    printf("Warning: attempting END once for stream %u; the prior request outcome is unconfirmed.\n", v);
  BAIL_IF_ERR(err = ReleaseStream(v));
  cleanup_active[v] = true;
  BAIL_IF_ERR(err = RunBatch(cleanup_active, frames));

bail:
  return err;
}

NvCV_Status App::FinalizeStreamsAfterFailure(const std::vector<StreamStatus>& stream_status,
                                           std::vector<cv::Mat>& frames) {
  NvCV_Status err = NVCV_SUCCESS;
  NvCV_Status cleanup_err = NVCV_SUCCESS;
  for (uint32_t v = 0U; v < m_numVideoStreams; ++v) {
    if (!m_arrayOfAllStateObjects[v]) continue;
    cleanup_err = stream_status[v] == StreamStatus::Allocated ? FinalizeUnusedStream(v)
                                                             : FinalizeSubmittedStream(v, stream_status[v], frames);
    if (cleanup_err == NVCV_SUCCESS) {
      m_arrayOfAllStateObjects[v] = nullptr;
      if (stream_status[v] == StreamStatus::Allocated)
        printf("Unused stream %u released locally; no inference was attempted.\n", v);
      else
        printf("Stream %u cleanup completed locally; the SDK does not independently confirm remote closure.\n", v);
    } else {
      if (err == NVCV_SUCCESS) err = cleanup_err;
      printf("Warning: cleanup for stream %u failed: %s. Remote closure is unconfirmed "
             "and the local state remains outstanding.\n", v, NvCV_GetErrorStringFromCode(cleanup_err));
    }
  }
  cleanup_err = NvAR_SetObject(m_effect, NvAR_Parameter_InOut(State), nullptr, 0U);
  if (cleanup_err != NVCV_SUCCESS)
    printf("Warning: clearing cleanup state bindings failed: %s\n", NvCV_GetErrorStringFromCode(cleanup_err));
  BAIL_IF_FALSE(cleanup_err == NVCV_SUCCESS, err, err == NVCV_SUCCESS ? cleanup_err : err);

bail:
  return err;
}

void App::DrawOutputs(unsigned batch_index, unsigned video_idx, cv::Mat* frame) const {
  if (!frame) return;
  const bool tracking = FLAG_mode[video_idx] == 1U;
  const unsigned count = tracking ? m_batchOutputTrackingData[batch_index].num_boxes
                                  : m_batchRawBoxes[batch_index].num_boxes;
  for (unsigned index = 0U; index < count; ++index) {
    const cv::Scalar color = tracking
                                 ? ColorForTrackId(m_batchOutputTrackingData[batch_index].boxes[index].tracking_id)
                                 : cv::Scalar(0, 255, 0);
    const NvAR_Rect& box = tracking ? m_batchOutputTrackingData[batch_index].boxes[index].bbox
                                    : m_batchRawBoxes[batch_index].boxes[index];
    const cv::Rect rectangle = ClipRect(box, frame->cols, frame->rows);
    if (rectangle.empty()) continue;
    cv::rectangle(*frame, rectangle, color, 2);
    std::string label;
    if (tracking)
      label = "ID: " + std::to_string(m_batchOutputTrackingData[batch_index].boxes[index].tracking_id);
    else
      label = cv::format("%.3f", m_batchConfidence[m_batchConfidenceOffsets[batch_index] + index]);
    cv::putText(*frame, label, cv::Point(rectangle.x, std::max(12, rectangle.y - 8)), cv::FONT_HERSHEY_SIMPLEX, 0.5,
                color, 2);
  }
}

NvCV_Status App::Run() {
  NvCV_Status err = NVCV_SUCCESS;
  std::vector<cv::Mat> frames(m_numVideoStreams);
  std::vector<cv::Mat> next_frames(m_numVideoStreams);
  std::vector<bool> has_frame(m_numVideoStreams, false);
  std::vector<bool> has_next(m_numVideoStreams, false);
  std::vector<StreamStatus> stream_status(m_numVideoStreams, StreamStatus::Allocated);
  
  const auto fail_after_initialization = [&](NvCV_Status status, const char* operation) {
    printf("%s failed: %s\n", operation, NvCV_GetErrorStringFromCode(status));
    const NvCV_Status cleanup_err = RollbackStreamInitialization();
    if (cleanup_err != NVCV_SUCCESS)
      printf("Error rolling back stream initialization: %s\n", NvCV_GetErrorStringFromCode(cleanup_err));
    return status;
  };
  const auto fail_after_processing = [&](NvCV_Status status, const char* operation) {
    printf("%s failed: %s\n", operation, NvCV_GetErrorStringFromCode(status));
    const NvCV_Status cleanup_err = FinalizeStreamsAfterFailure(stream_status, frames);
    if (cleanup_err != NVCV_SUCCESS)
      printf("Warning: stream finalization failed: %s\n", NvCV_GetErrorStringFromCode(cleanup_err));
    return status;
  };

  // Read frame zero from every video before allocating any stream states.
  for (uint32_t v = 0; v < m_numVideoStreams; ++v) {
    has_frame[v] = m_videoCaptures[v].read(frames[v]) && !frames[v].empty();
    BAIL_IF_FALSE(has_frame[v], err, NVCV_ERR_READ);
  }
  
  //initialize and binds states, rollback if any fail.
  m_batchRawBoxes.resize(m_numVideoStreams);
  m_batchOutputTrackingData.resize(m_numVideoStreams);
  m_batchConfidence.resize(static_cast<size_t>(m_numVideoStreams) * m_maxBoxesPerFrame);
  for (uint32_t v = 0; v < m_numVideoStreams; ++v) {
    err = InitStream(v);
    if (err != NVCV_SUCCESS) return fail_after_initialization(err, "InitStream");
    err = BindStateParameters(v, v);
    if (err != NVCV_SUCCESS) return fail_after_initialization(err, "BindStateParameters");
  }

  // Submit one frame from every remaining stream in each batch.
  while (std::any_of(has_frame.begin(), has_frame.end(), [](bool active) { return active; })) {
    for (uint32_t v = 0; v < m_numVideoStreams; ++v) {
      if (!has_frame[v]) continue;
      has_next[v] = m_videoCaptures[v].read(next_frames[v]);
      // If current frame is final ReleaseStream marks END; the final image must still be submitted with this state.
      if (!has_next[v]) {
        err = ReleaseStream(v);
        if (err != NVCV_SUCCESS) return fail_after_processing(err, "ReleaseStream");
      }
    }

    bool inference_attempted = false;
    err = RunBatch(has_frame, frames, &inference_attempted);
    if (err != NVCV_SUCCESS) {
      if (inference_attempted) {
        for (uint32_t v = 0U; v < m_numVideoStreams; ++v) {
          if (!has_frame[v]) continue;
          if (!has_next[v])
            stream_status[v] = StreamStatus::EndUncertain;
          else if (stream_status[v] == StreamStatus::Allocated)
            stream_status[v] = StreamStatus::StartUncertain;
        }
      }
      return fail_after_processing(err, "RunBatch");
    }
    // Synchronization deletes END handles. Clear ownership before processing any outputs.
    for (uint32_t v = 0U; v < m_numVideoStreams; ++v) {
      if (!has_frame[v]) continue;
      stream_status[v] = has_next[v] ? StreamStatus::Active : StreamStatus::Finished;
      if (!has_next[v]) m_arrayOfAllStateObjects[v] = nullptr;
    }

    // extract outputs and write to video
    unsigned batch_index = 0U;
    for (unsigned video_idx = 0U; video_idx < m_numVideoStreams; ++video_idx) {
      if (!has_frame[video_idx]) continue;
      cv::Mat annotated = frames[video_idx].clone();
      DrawOutputs(batch_index, video_idx, &annotated);
      if (FLAG_mode[video_idx] == 1U) {
        const NvAR_TrackingBBoxes& tracked = m_batchOutputTrackingData[batch_index];
        if (!WriteTrackedBboxFrame(m_textOutputStreams[video_idx], m_textOutputFrameCounts[video_idx], tracked))
          return fail_after_processing(NVCV_ERR_WRITE, "WriteTrackedBboxFrame");
        for (unsigned i = 0U; i < tracked.num_boxes; ++i)
          m_textOutputTrackIds[video_idx].insert(tracked.boxes[i].tracking_id);
      } else {
        const NvAR_BBoxes& raw = m_batchRawBoxes[batch_index];
        const float* confidence = raw.num_boxes ? &m_batchConfidence[m_batchConfidenceOffsets[batch_index]] : nullptr;
        if (!WriteRawBboxFrame(m_textOutputStreams[video_idx], m_textOutputFrameCounts[video_idx], raw, confidence))
          return fail_after_processing(NVCV_ERR_WRITE, "WriteRawBboxFrame");
      }
      ++m_textOutputFrameCounts[video_idx];
      m_videoWriters[video_idx].write(annotated);
      if (has_next[video_idx]) {
        frames[video_idx] = std::move(next_frames[video_idx]);
      } else {
        frames[video_idx].release();
        has_frame[video_idx] = false;
        if (FLAG_verbose)
          printf("Finished video %u: %zu frames processed\n", video_idx, m_textOutputFrameCounts[video_idx]);
      }
      ++batch_index;
    }
  }

bail:
  return err;
}

NvCV_Status App::CloseOutputVideo() {
  for (auto& writer : m_videoWriters) {
    writer.release();
  }
  m_videoWriters.clear();
  return NVCV_SUCCESS;
}

NvCV_Status App::CloseOutputText() {
  NvCV_Status err = NVCV_SUCCESS;
  for (size_t i = 0U; i < m_textOutputStreams.size(); ++i) {
    auto& stream = m_textOutputStreams[i];
    if (stream.is_open()) {
      if (FLAG_mode[i] == 1U) {
        stream.seekp(0);
        stream << std::left << std::setw(kTrackCountHeaderWidth) << m_textOutputTrackIds[i].size() << std::right;
      }
      stream.close();
      if (stream.fail()) err = NVCV_ERR_WRITE;
    }
  }
  m_textOutputStreams.clear();
  m_textOutputTrackIds.clear();
  m_textOutputFrameCounts.clear();
  return err;
}

NvCV_Status App::CloseInputVideo() {
  for (auto& capture : m_videoCaptures) {
    capture.release();
  }
  m_videoCaptures.clear();
  return NVCV_SUCCESS;
}

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// Main                                                                                                               //
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int validateFlags() {
  // Validate required inputs
  if (FLAG_srcVideoFiles.empty()) {
    printf("ERROR: --src_videos is required\n");
    Usage();
    return 1;
  }

  if (FLAG_mode.empty()) FLAG_mode.assign(FLAG_srcVideoFiles.size(), 1U);
  if (FLAG_temporal.empty()) FLAG_temporal.assign(FLAG_srcVideoFiles.size(), 0U);
  if (FLAG_mode.size() != FLAG_srcVideoFiles.size() || FLAG_temporal.size() != FLAG_srcVideoFiles.size()) {
    printf("ERROR: --mode and --temporal must each list one value per video (%zu videos, %zu modes, %zu temporal values)\n",
           FLAG_srcVideoFiles.size(), FLAG_mode.size(), FLAG_temporal.size());
    return 1;
  }
  for (size_t video_idx = 0U; video_idx < FLAG_srcVideoFiles.size(); ++video_idx) {
    if (FLAG_mode[video_idx] > 1U) {
      printf("ERROR: --mode entry %zu must be 0 (raw) or 1 (tracking)\n", video_idx + 1U);
      return 1;
    }
    if (FLAG_temporal[video_idx] > 1U) {
      printf("ERROR: --temporal entry %zu must be 0 (disabled) or 1 (enabled)\n", video_idx + 1U);
      return 1;
    }
    if (FLAG_mode[video_idx] == 1U && FLAG_temporal[video_idx] == 1U) {
      printf("ERROR: --temporal entry %zu requires mode 0 (raw) for that video\n", video_idx + 1U);
      return 1;
    }
  }

  if (FLAG_outDir.empty()) {
    printf("ERROR: --out_dir requires a nonempty directory path\n");
    return 1;
  }
  return 0;
}

int main(int argc, char** argv) {
  int num_errs;
  NvCV_Status nv_err = NVCV_SUCCESS;
  App app;

  num_errs = ParseMyArgs(argc, argv);
  if (num_errs == kHelpRequested) return 0;
  if (num_errs) return num_errs;

  num_errs = validateFlags();
  if (num_errs) return num_errs;

  // Flattening source paths into one output directory requires distinct output names.
  {
    std::vector<std::string> output_paths;
    for (const std::string& source_video : FLAG_srcVideoFiles) {
      const std::string output_path = OutputPath(source_video, FLAG_outputFormat);
      if (std::find(output_paths.begin(), output_paths.end(), output_path) != output_paths.end()) {
        printf("ERROR: Source videos produce the same output filename: %s\n", output_path.c_str());
        return 1;
      }
      output_paths.push_back(output_path);
      if (cv::utils::fs::exists(output_path)) {
        for (const std::string& input_path : FLAG_srcVideoFiles) {
          if (cv::utils::fs::exists(input_path) &&
              cv::utils::fs::canonical(output_path) == cv::utils::fs::canonical(input_path)) {
            printf("ERROR: Output video would overwrite input video: %s\n", output_path.c_str());
            return 1;
          }
        }
      }
    }
  }

  nv_err = NvAR_ConfigureLogger(FLAG_logLevel, FLAG_log.c_str(), nullptr, nullptr);
  if (NVCV_SUCCESS != nv_err)
    printf("%s: while configuring logger to \"%s\"\n", NvCV_GetErrorStringFromCode(nv_err), FLAG_log.c_str());

  BAIL_IF_ERR(nv_err = app.OpenInputVideo());
  BAIL_IF_ERR(nv_err = app.Initialize());
  BAIL_IF_ERR(nv_err = app.OpenOutputVideo());
  BAIL_IF_ERR(nv_err = app.OpenOutputBboxTxtFile());
  BAIL_IF_ERR(nv_err = app.Run());
  BAIL_IF_ERR(nv_err = app.CloseOutputText());
  BAIL_IF_ERR(nv_err = app.CloseOutputVideo());
  BAIL_IF_ERR(nv_err = app.CloseInputVideo());

bail:
  if (nv_err != NVCV_SUCCESS) {
    printf("Error: %s\n", NvCV_GetErrorStringFromCode(nv_err));
    return static_cast<int>(nv_err);
  }

  return 0;
}
