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
#include <stdlib.h>
#include <string.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <deque>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include "nlohmann/json.hpp"
#include "nvAR.h"
#include "nvAR3DBodyPoseEstimation.h"
#include "nvARBodyDetection.h"
#include "nvAR_defs.h"
#include "nvCVOpenCV.h"
#include "opencv2/opencv.hpp"

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// Macros                                                                                                             //
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

#if CV_MAJOR_VERSION >= 4
#define CV_CAP_PROP_FRAME_WIDTH cv::CAP_PROP_FRAME_WIDTH
#define CV_CAP_PROP_FRAME_HEIGHT cv::CAP_PROP_FRAME_HEIGHT
#define CV_CAP_PROP_FPS cv::CAP_PROP_FPS
#endif

#ifdef _MSC_VER
#define strcasecmp _stricmp  // NOLINT(readability-identifier-naming)
#endif

#define BAIL_IF_ERR(err)                        \
  do {                                          \
    if (!CheckResult(err, __LINE__)) goto bail; \
  } while (0)

#define BAIL(err, code) \
  do {                  \
    err = code;         \
    goto bail;          \
  } while (0)

#define HELP_REQUESTED 411

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// Global variables                                                                                                   //
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

char* g_nvARSDKPath = nullptr;

// NOLINTBEGIN(readability-identifier-naming)
static bool FLAG_verbose = false;
static std::string FLAG_inFile;
static std::string FLAG_inputTrackingBboxes;
static std::string FLAG_outFile;
static std::string FLAG_outJson;
static std::string FLAG_modelPath;
static std::string FLAG_codec = "mp4v";
static std::string FLAG_log = "stderr";
static unsigned FLAG_logLevel = static_cast<unsigned>(NVCV_LOG_ERROR);
static unsigned FLAG_mode = 1u;           //!< 0 =  2D only, 1 =  2D + 3D (default)
static unsigned FLAG_drawKeypoints = 2u;  //!< 0 = 2D only, 1 = 3D only, 2 = both
static double FLAG_focalLength = 0.0;
static const cv::Scalar k2dColor(0, 255, 0);  //!< 2D keypoints in green
static const cv::Scalar k3dColor(0, 0, 255);  //!< 3D keypoints in red
// NOLINTEND(readability-identifier-naming)

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// Types                                                                                                              //
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

class BodyPose3DApp {
 public:
  BodyPose3DApp();
  ~BodyPose3DApp() { Stop(); }

  NvCV_Status SetInputVideo(const std::string& file);
  NvCV_Status SetInputTrackingBboxes(const std::string& file);
  NvCV_Status SetOutputVideo(const std::string& file);
  NvCV_Status SetOutputJson(const std::string& file);

  NvCV_Status Init();
  NvCV_Status Run();
  NvCV_Status Stop();

 private:
  void DrawOverlay(cv::Mat& dst, unsigned int num_people, unsigned int output_frame_id);

  // SDK handle + stream
  NvAR_FeatureHandle m_keypointHandle;

  // Non-null only in detection-driven mode (no --input_tracking_bboxes).
  NvAR_FeatureHandle m_bodyDetectionHandle;
  CUstream m_cudaStream;

  // Image buffers (CPU wrapper for cv::Mat, GPU input bound to SDK, scratch).
  NvCVImage m_InputImageCpu;
  NvCVImage m_InputImageGpu;
  NvCVImage m_tmpImage;

  // Input: per-frame tracking bboxes fed to the pose handle.
  std::vector<NvAR_TrackingBBox> m_inputBboxData;
  NvAR_TrackingBBoxes m_inputBboxes;

  // Detection scratch: required Output(BoundingBoxes) for the detection handle (paired Output(TrackingBoundingBoxes)
  // aliases m_inputBboxes).
  std::vector<NvAR_Rect> m_detectionBboxData;
  NvAR_BBoxes m_detectionBboxes;

  // Outputs bound to the SDK (2D mode: bboxes + 2D kp + conf;
  // 3D mode additionally: 3D kp + rest_pose + root_pose + joint_rotations).
  std::vector<NvAR_TrackingBBox> m_outputBboxData;
  NvAR_TrackingBBoxes m_outputBboxes;
  std::vector<NvAR_Point2f> m_keypoints;
  std::vector<float> m_keypointsConfidence;
  std::vector<NvAR_Point3f> m_keypoints3D;
  std::vector<NvAR_Point3f> m_restPose;
  std::vector<NvAR_Transform3f> m_rootPose;
  std::vector<NvAR_Quaternion> m_jointRotations;

  // Output(Ready) value, polled via GetU32 after each NvAR_Run. 1 when a committed output is ready.
  uint32_t m_ready;

  unsigned int m_maxBoxesPerFrame;
  unsigned int m_numKeyPoints;
  unsigned int m_sdkMode;  //!< NVAR_3DBODYPOSE_MODE_2D or NVAR_3DBODYPOSE_MODE_3D

  // I/O
  cv::VideoCapture m_vidIn;
  cv::VideoWriter m_vidOut;
  cv::Mat m_imgIn;
  cv::Mat m_imgOut;
  std::ofstream m_jsonOutputStream;

  std::string m_inVideoFile;
  std::string m_inBboxFile;
  std::string m_outVideoFile;
  std::string m_outJsonFile;

  unsigned int m_videoWidth;
  unsigned int m_videoHeight;
  double m_videoFps;
  float m_overlayFocalLength;

  unsigned int m_inputFrameCount;
  unsigned int m_outputFrameCount;

  // Pre-loaded tracking bboxes keyed by frame index.
  std::map<int, std::vector<NvAR_TrackingBBox>> m_inputBboxMap;

  // Source frames pending a committed output; drained by Output(Ready).
  std::deque<cv::Mat> m_frameCache;
};

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// Static function declarations                                                                                       //
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

//! Prints an SDK error and returns false on non-success.
//!
//! \param nv_err  NvCV_Status returned by an SDK call.
//! \param line    Source line number for the error message.
//! \return true on NVCV_SUCCESS, false otherwise.
static bool CheckResult(NvCV_Status nv_err, unsigned line);

//! Parses one `--flag=value` argument; sets *val to the string after '='.
static bool GetFlagArgVal(const char* flag, const char* arg, const char** val);
static bool GetFlagArgVal(const char* flag, const char* arg, std::string* val);
static bool GetFlagArgVal(const char* flag, const char* arg, bool* val);
static bool GetFlagArgVal(const char* flag, const char* arg, unsigned* val);
static bool GetFlagArgVal(const char* flag, const char* arg, double* val);

//! Packs the first four characters of a FourCC string into an int.
static int StringToFourcc(const std::string& str);

//! Loads a per-frame tracking bbox file provided by the user.
//!
//! Expected format: a leading integer `num_people` line followed by one
//! `frame_id track_id x y w h` record per line. Records are grouped into the
//! output map keyed by `frame_id`.
//!
//! \param path           Path to the text file.
//! \param frame_bboxes   Out: per-frame vector of tracking boxes.
//! \param num_people     Out: distinct track count declared at the top of the file.
//! \return true on success, false on any I/O or parse failure.
static bool LoadTrackingBboxFile(const std::string& path, std::map<int, std::vector<NvAR_TrackingBBox>>* frame_bboxes,
                                 int* num_people);

//! Returns a deterministic BGR color from a track id (palette lookup).
static cv::Scalar ColorForTrackId(unsigned int tracking_id);

//! Returns true when \p pt is inside \p box expanded by \p margin_frac on each side.
static bool IsInsideBBox(const NvAR_Point2f& pt, const NvAR_Rect& box, float margin_frac);

//! Draws the body-pose skeleton edges over \p dst.
//!
//! Connects the SDK's 77 keypoints with the standard topology. Skips edges
//! whose endpoints have non-positive confidence and (when \p bbox is non-null)
//! edges whose endpoints fall outside the expanded bbox.
//!
//! \param dst    Destination image.
//! \param kpts   Pointer to \c NUM_KEYPOINTS contiguous 2D keypoints.
//! \param conf   Pointer to \c NUM_KEYPOINTS confidences (parallel to \p kpts).
//! \param color  Edge color used for every drawn segment.
//! \param bbox   Optional clip-to-bbox guard (set when drawing 2D keypoints).
static void DrawKeypointSkeleton(const cv::Mat& dst, const NvAR_Point2f* kpts, const float* conf,
                                 const cv::Scalar& color, const NvAR_Rect* bbox);

//! Projects a 3D camera-space point to pixel space.
//!
//! \return true when \p point projects inside the \p width x \p height frame.
static bool ProjectJoint3D(const NvAR_Point3f& point, float focal_length, int width, int height,
                           NvAR_Point2f* projection);

//! Picks the focal length used by the app-side 3D projection overlay.
//!
//! Returns \p focal_length when positive; otherwise falls back to the frame's
//! diagonal length so the projection scale roughly matches the SDK's default.
static float ResolveOverlayFocalLength(double focal_length, int width, int height);

//! Serializes one committed output frame to JSON.
//!
//! Schema (one JSON object per output frame; written as a JSONL line):
//!   {
//!     "frame_id":      <int>,
//!     "detections": [
//!       {
//!         "tracking_id":          <uint>,
//!         "bbox":                 [x, y, w, h],
//!         "keypoints_2d":         [[x, y], ...],
//!         "keypoints_confidence": [c, ...],
//!         // 3D mode only:
//!         "keypoints_3d":         [[x, y, z], ...],
//!         "rest_pose":            [[x, y, z], ...],
//!         "joint_rotations":      [[x, y, z, w], ...],
//!         "root_pose":            {"rotation": [x, y, z, w], "translation": [x, y, z]}
//!       },
//!       ...
//!     ]
//!   }
static nlohmann::json BodyPoseFrameToJson(int frame_id, unsigned int num_people, int num_kp,
                                          const NvAR_TrackingBBox* boxes, const NvAR_Point2f* kp, const float* kp_conf,
                                          const NvAR_Point3f* kp3d, const NvAR_Point3f* rest_pose,
                                          const NvAR_Transform3f* root_pose, const NvAR_Quaternion* joint_rotations,
                                          bool include_3d);

//! Prints the CLI usage.
static void Usage();

//! Parses argv into FLAG_* globals; returns count of parse errors.
//!
//! Returns \c HELP_REQUESTED when \c --help is encountered so \c main() can
//! exit cleanly with status 0.
static int ParseMyArgs(int argc, char** argv);

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// Static function definitions                                                                                        //
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static bool CheckResult(const NvCV_Status nv_err, const unsigned line) {
  if (NVCV_SUCCESS == nv_err) return true;
  std::cout << "ERROR: " << NvCV_GetErrorStringFromCode(nv_err) << ", line " << line << std::endl;
  return false;
}

static bool GetFlagArgVal(const char* flag, const char* arg, const char** val) {
  if (*arg != '-') return false;
  while (*++arg == '-') continue;
  const char* s = strchr(arg, '=');
  if (s == nullptr) {
    if (strcmp(flag, arg) != 0) return false;
    *val = nullptr;
    return true;
  }
  unsigned n = static_cast<unsigned>(s - arg);
  if ((strlen(flag) != n) || (strncmp(flag, arg, n) != 0)) return false;
  *val = s + 1;
  return true;
}

static bool GetFlagArgVal(const char* flag, const char* arg, std::string* val) {
  const char* val_str = nullptr;
  if (!GetFlagArgVal(flag, arg, &val_str)) return false;
  val->assign(val_str ? val_str : "");
  return true;
}

static bool GetFlagArgVal(const char* flag, const char* arg, bool* val) {
  const char* val_str = nullptr;
  if (!GetFlagArgVal(flag, arg, &val_str)) return false;
  *val = (val_str == nullptr || strcasecmp(val_str, "true") == 0 || strcasecmp(val_str, "on") == 0 ||
          strcasecmp(val_str, "yes") == 0 || strcasecmp(val_str, "1") == 0);
  return true;
}

static bool GetFlagArgVal(const char* flag, const char* arg, unsigned* val) {
  const char* val_str = nullptr;
  if (!GetFlagArgVal(flag, arg, &val_str)) return false;
  *val = (val_str != nullptr) ? static_cast<unsigned>(strtoul(val_str, nullptr, 10)) : 0u;
  return true;
}

static bool GetFlagArgVal(const char* flag, const char* arg, double* val) {
  const char* val_str = nullptr;
  if (!GetFlagArgVal(flag, arg, &val_str)) return false;
  *val = (val_str != nullptr) ? strtod(val_str, nullptr) : 0.0;
  return true;
}

static int StringToFourcc(const std::string& str) {
  union CharInt {
    int i;
    char c[4];
  };
  CharInt x = {0};
  for (int n = (str.size() < 4) ? static_cast<int>(str.size()) : 4; n--;) x.c[n] = str[n];
  return x.i;
}

static bool LoadTrackingBboxFile(const std::string& path, std::map<int, std::vector<NvAR_TrackingBBox>>* frame_bboxes,
                                 int* num_people) {
  if (frame_bboxes == nullptr || num_people == nullptr) return false;

  std::ifstream input(path);
  if (!input.is_open()) return false;
  if (!(input >> *num_people) || *num_people <= 0) return false;

  int frame_id = 0;
  uint16_t tracking_id = 0;
  float x = 0.0f, y = 0.0f, w = 0.0f, h = 0.0f;
  while (input >> frame_id >> tracking_id >> x >> y >> w >> h) {
    // Sparse-track convention: rows with non-positive width or height (e.g. -1 -1 -1 -1)
    // mark "track absent on this frame" and must be skipped before binding to the SDK.
    if (w <= 0.0f || h <= 0.0f) continue;
    NvAR_TrackingBBox bbox{};
    bbox.bbox = {x, y, w, h};
    bbox.tracking_id = tracking_id;
    (*frame_bboxes)[frame_id].push_back(bbox);
  }
  return !frame_bboxes->empty();
}

static cv::Scalar ColorForTrackId(unsigned int tracking_id) {
  static const cv::Scalar kPalette[] = {
      cv::Scalar(0, 0, 255),   cv::Scalar(0, 255, 0),   cv::Scalar(255, 0, 0),   cv::Scalar(0, 255, 255),
      cv::Scalar(255, 0, 255), cv::Scalar(255, 255, 0), cv::Scalar(255, 128, 0), cv::Scalar(128, 0, 255),
      cv::Scalar(0, 128, 255), cv::Scalar(128, 255, 0),
  };
  return kPalette[tracking_id % (sizeof(kPalette) / sizeof(kPalette[0]))];
}

static bool IsInsideBBox(const NvAR_Point2f& pt, const NvAR_Rect& box, float margin_frac) {
  const float mx = box.width * margin_frac;
  const float my = box.height * margin_frac;
  return pt.x >= box.x - mx && pt.x <= box.x + box.width + mx && pt.y >= box.y - my && pt.y <= box.y + box.height + my;
}

static void DrawKeypointSkeleton(const cv::Mat& dst, const NvAR_Point2f* kpts, const float* conf,
                                 const cv::Scalar& color, const NvAR_Rect* bbox) {
  auto draw = [&](int a, int b) {
    if (conf[a] <= 0.f || conf[b] <= 0.f) return;
    if (bbox != nullptr && (!IsInsideBBox(kpts[a], *bbox, 0.25f) || !IsInsideBBox(kpts[b], *bbox, 0.25f))) return;
    cv::line(dst, cv::Point(lround(kpts[a].x), lround(kpts[a].y)), cv::Point(lround(kpts[b].x), lround(kpts[b].y)),
             color, 2);
  };
  for (int i = 0; i < 6; i++) draw(i, i + 1);
  draw(6, 7);
  draw(6, 8);
  draw(6, 9);
  draw(6, 10);
  draw(3, 11);
  for (int i = 11; i <= 13; i++) draw(i, i + 1);
  for (int f = 15; f <= 18; f++) draw((f == 15 ? 14 : f - 1), f);
  for (int f = 19; f <= 23; f++) draw((f == 19 ? 14 : f - 1), f);
  for (int f = 24; f <= 28; f++) draw((f == 24 ? 14 : f - 1), f);
  for (int f = 29; f <= 33; f++) draw((f == 29 ? 14 : f - 1), f);
  for (int f = 34; f <= 38; f++) draw((f == 34 ? 14 : f - 1), f);
  draw(3, 39);
  for (int i = 39; i <= 41; i++) draw(i, i + 1);
  for (int f = 43; f <= 46; f++) draw((f == 43 ? 42 : f - 1), f);
  for (int f = 47; f <= 51; f++) draw((f == 47 ? 42 : f - 1), f);
  for (int f = 52; f <= 56; f++) draw((f == 52 ? 42 : f - 1), f);
  for (int f = 57; f <= 61; f++) draw((f == 57 ? 42 : f - 1), f);
  for (int f = 62; f <= 66; f++) draw((f == 62 ? 42 : f - 1), f);
  draw(0, 67);
  for (int i = 67; i <= 70; i++) draw(i, i + 1);
  draw(0, 72);
  for (int i = 72; i <= 75; i++) draw(i, i + 1);
}

static bool ProjectJoint3D(const NvAR_Point3f& point, float focal_length, int width, int height,
                           NvAR_Point2f* projection) {
  if (projection == nullptr || !(point.z > 1.0e-6f) || !(focal_length > 0.0f) || width <= 0 || height <= 0) {
    return false;
  }
  const float cx = static_cast<float>(width) * 0.5f;
  const float cy = static_cast<float>(height) * 0.5f;
  projection->x = focal_length * (point.x / point.z) + cx;
  projection->y = focal_length * (point.y / point.z) + cy;
  return projection->x >= 0.0f && projection->x < static_cast<float>(width) && projection->y >= 0.0f &&
         projection->y < static_cast<float>(height);
}

static float ResolveOverlayFocalLength(double focal_length, int width, int height) {
  if (focal_length > 0.0) return static_cast<float>(focal_length);
  if (width > 0 && height > 0) {
    const float w = static_cast<float>(width);
    const float h = static_cast<float>(height);
    return std::sqrt(w * w + h * h);
  }
  return 800.0f;
}

static nlohmann::json BodyPoseFrameToJson(int frame_id, unsigned int num_people, int num_kp,
                                          const NvAR_TrackingBBox* boxes, const NvAR_Point2f* kp, const float* kp_conf,
                                          const NvAR_Point3f* kp3d, const NvAR_Point3f* rest_pose,
                                          const NvAR_Transform3f* root_pose, const NvAR_Quaternion* joint_rotations,
                                          bool include_3d) {
  nlohmann::json frame_json;
  frame_json["frame_id"] = frame_id;
  frame_json["detections"] = nlohmann::json::array();

  for (unsigned int i = 0; i < num_people; ++i) {
    const NvAR_TrackingBBox& tb = boxes[i];
    nlohmann::json det_json;
    det_json["tracking_id"] = tb.tracking_id;
    det_json["bbox"] = {tb.bbox.x, tb.bbox.y, tb.bbox.width, tb.bbox.height};

    if (kp != nullptr) {
      auto& kp_arr = det_json["keypoints_2d"] = nlohmann::json::array();
      auto& conf_arr = det_json["keypoints_confidence"] = nlohmann::json::array();
      const NvAR_Point2f* kpts = kp + i * num_kp;
      const float* conf = kp_conf + i * num_kp;
      for (int j = 0; j < num_kp; ++j) {
        kp_arr.push_back({kpts[j].x, kpts[j].y});
        conf_arr.push_back(conf[j]);
      }
    }

    if (include_3d && kp3d != nullptr) {
      auto& kp_arr = det_json["keypoints_3d"] = nlohmann::json::array();
      const NvAR_Point3f* kpts = kp3d + i * num_kp;
      for (int j = 0; j < num_kp; ++j) {
        kp_arr.push_back({kpts[j].x, kpts[j].y, kpts[j].z});
      }
    }

    if (include_3d && rest_pose != nullptr) {
      auto& rp_arr = det_json["rest_pose"] = nlohmann::json::array();
      const NvAR_Point3f* rp = rest_pose + i * num_kp;
      for (int j = 0; j < num_kp; ++j) {
        rp_arr.push_back({rp[j].x, rp[j].y, rp[j].z});
      }
    }

    if (include_3d && joint_rotations != nullptr) {
      auto& jr_arr = det_json["joint_rotations"] = nlohmann::json::array();
      const NvAR_Quaternion* jr = joint_rotations + i * num_kp;
      for (int j = 0; j < num_kp; ++j) {
        jr_arr.push_back({jr[j].x, jr[j].y, jr[j].z, jr[j].w});
      }
    }

    if (include_3d && root_pose != nullptr) {
      const NvAR_Transform3f& rp = root_pose[i];
      det_json["root_pose"]["rotation"] = {rp.rotation.x, rp.rotation.y, rp.rotation.z, rp.rotation.w};
      det_json["root_pose"]["translation"] = {rp.translation.x, rp.translation.y, rp.translation.z};
    }

    frame_json["detections"].push_back(det_json);
  }

  return frame_json;
}

static void Usage() {
  printf(
      "BodyPose3DApp <args...>\n"
      "where <args...> is one or more of\n"
      "  --codec=<fourcc>                  FourCC for output video (default mp4v)\n"
      "  --draw_keypoints=(0|1|2)          keypoint overlay: 0 = 2D only, 1 = 3D only, 2 = both (default)\n"
      "  --focal_length=<float>            override focal length in pixels (default 0 = auto from frame diagonal)\n"
      "  --help                            print this help\n"
      "  --in_file=<path>                  (required) input video file\n"
      "  --input_tracking_bboxes=<path>    (optional) per-frame tracked bbox file. If omitted,\n"
      "                                    BodyDetection SDK feature is used to produce tracked boxes.\n"
      "  --log=<path|stderr>               NvAR log destination (default stderr)\n"
      "  --log_level=<0|1|2|3>             NvAR log level FATAL|ERROR|WARNING|INFO (default 1)\n"
      "  --mode=(0|1)                      0 = 2D mode , 1 = 3D mode (default, paired 2D+3D)\n"
      "  --model_path=<path>               directory containing TRT models (defaults to env NVAR_MODEL_DIR)\n"
      "  --out_file=<path>                 output video file (default: bodyPose3DOutput.mp4)\n"
      "  --out_json=<path>                 output JSONL path (optional)\n"
      "  --verbose[=(true|false)]          verbose stdout (default false)\n");
}

static int ParseMyArgs(int argc, char** argv) {
  int errs = 0;
  for (--argc, ++argv; argc--; ++argv) {
    bool help = false;
    const char* arg = *argv;
    if (arg[0] != '-') continue;
    if ((arg[1] == '-') &&                                                          //
        (GetFlagArgVal("codec", arg, &FLAG_codec) ||                                //
         GetFlagArgVal("draw_keypoints", arg, &FLAG_drawKeypoints) ||               //
         GetFlagArgVal("focal_length", arg, &FLAG_focalLength) ||                   //
         GetFlagArgVal("in", arg, &FLAG_inFile) ||                                  //
         GetFlagArgVal("in_file", arg, &FLAG_inFile) ||                             //
         GetFlagArgVal("input_tracking_bboxes", arg, &FLAG_inputTrackingBboxes) ||  //
         GetFlagArgVal("log", arg, &FLAG_log) ||                                    //
         GetFlagArgVal("log_level", arg, &FLAG_logLevel) ||                         //
         GetFlagArgVal("mode", arg, &FLAG_mode) ||                                  //
         GetFlagArgVal("model_path", arg, &FLAG_modelPath) ||                       //
         GetFlagArgVal("out", arg, &FLAG_outFile) ||                                //
         GetFlagArgVal("out_file", arg, &FLAG_outFile) ||                           //
         GetFlagArgVal("out_json", arg, &FLAG_outJson) ||                           //
         GetFlagArgVal("verbose", arg, &FLAG_verbose))) {
      continue;
    } else if ((arg[1] == '-') && GetFlagArgVal("help", arg, &help)) {
      Usage();
      return HELP_REQUESTED;
    } else {
      fprintf(stderr, "Unrecognized argument: %s\n", arg);
      ++errs;
    }
  }
  return errs;
}

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// Member function definitions                                                                                        //
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

BodyPose3DApp::BodyPose3DApp()
    : m_keypointHandle(nullptr),
      m_bodyDetectionHandle(nullptr),
      m_cudaStream(nullptr),
      m_InputImageCpu({}),
      m_InputImageGpu({}),
      m_tmpImage({}),
      m_inputBboxes({}),
      m_detectionBboxes({}),
      m_outputBboxes({}),
      m_ready(0u),
      m_maxBoxesPerFrame(0u),
      m_numKeyPoints(0u),
      m_sdkMode(NVAR_3DBODYPOSE_MODE_3D),
      m_videoWidth(0u),
      m_videoHeight(0u),
      m_videoFps(0.0),
      m_overlayFocalLength(0.0f),
      m_inputFrameCount(0u),
      m_outputFrameCount(0u) {}

NvCV_Status BodyPose3DApp::SetInputVideo(const std::string& file) {
  NvCV_Status err = NVCV_SUCCESS;
  m_inVideoFile = file;

  if (!m_vidIn.open(file)) {
    std::cout << "ERROR: Unable to open video file: " << file << std::endl;
    BAIL(err, NVCV_ERR_READ);
  }
  m_videoWidth = static_cast<unsigned int>(m_vidIn.get(CV_CAP_PROP_FRAME_WIDTH));
  m_videoHeight = static_cast<unsigned int>(m_vidIn.get(CV_CAP_PROP_FRAME_HEIGHT));
  m_videoFps = m_vidIn.get(CV_CAP_PROP_FPS);
  if (m_videoWidth == 0u || m_videoHeight == 0u) BAIL(err, NVCV_ERR_PIXELFORMAT);
  if (m_videoFps <= 0.0) m_videoFps = 30.0;

  if (FLAG_verbose) {
    std::cout << "Video resolution: " << m_videoWidth << "x" << m_videoHeight << " @ " << m_videoFps << " fps"
              << std::endl;
  }

bail:
  return err;
}

NvCV_Status BodyPose3DApp::SetInputTrackingBboxes(const std::string& file) {
  m_inBboxFile = file;
  int num_people = 0;
  if (!LoadTrackingBboxFile(file, &m_inputBboxMap, &num_people)) {
    std::cout << "ERROR: Unable to load tracking bboxes file: " << file << std::endl;
    return NVCV_ERR_READ;
  }
  if (FLAG_verbose) {
    std::cout << "Loaded " << num_people << " tracks across " << m_inputBboxMap.size() << " frames from " << file
              << std::endl;
  }
  return NVCV_SUCCESS;
}

NvCV_Status BodyPose3DApp::SetOutputVideo(const std::string& file) {
  m_outVideoFile = file;
  return NVCV_SUCCESS;
}

NvCV_Status BodyPose3DApp::SetOutputJson(const std::string& file) {
  m_outJsonFile = file;
  m_jsonOutputStream.open(m_outJsonFile);
  if (!m_jsonOutputStream.good()) {
    std::cout << "ERROR: Could not open JSON output file: " << m_outJsonFile << std::endl;
    return NVCV_ERR_WRITE;
  }
  return NVCV_SUCCESS;
}

NvCV_Status BodyPose3DApp::Init() {
  NvCV_Status err = NVCV_SUCCESS;
  const int codec_fourcc = StringToFourcc(FLAG_codec);
  std::size_t kp_capacity = 0u;

  m_sdkMode = FLAG_mode;

  err = NvAR_CudaStreamCreate(&m_cudaStream);
  BAIL_IF_ERR(err);

  if (m_inBboxFile.empty()) {
    err = NvAR_Create(NvAR_Feature_BodyDetection, &m_bodyDetectionHandle);
    BAIL_IF_ERR(err);
  }

  err = NvAR_Create(NvAR_Feature_3DBodyPoseEstimation, &m_keypointHandle);
  BAIL_IF_ERR(err);

  err = NvAR_SetString(m_keypointHandle, NvAR_Parameter_Config(ModelDir), FLAG_modelPath.c_str());
  BAIL_IF_ERR(err);

  err = NvAR_SetCudaStream(m_keypointHandle, NvAR_Parameter_Config(CUDAStream), m_cudaStream);
  BAIL_IF_ERR(err);

  err = NvAR_SetU32(m_keypointHandle, NvAR_Parameter_Config(Mode), m_sdkMode);
  BAIL_IF_ERR(err);

  err = NvAR_Load(m_keypointHandle);
  BAIL_IF_ERR(err);

  err = NvAR_GetU32(m_keypointHandle, NvAR_Parameter_Config(NumKeyPoints), &m_numKeyPoints);
  BAIL_IF_ERR(err);

  err = NvAR_GetU32(m_keypointHandle, NvAR_Parameter_Config(MaxBoxesPerFrame), &m_maxBoxesPerFrame);
  BAIL_IF_ERR(err);

  kp_capacity = static_cast<std::size_t>(m_maxBoxesPerFrame) * static_cast<std::size_t>(m_numKeyPoints);

  err = NvCVImage_Alloc(&m_InputImageGpu, m_videoWidth, m_videoHeight, NVCV_BGR, NVCV_U8, NVCV_CHUNKY, NVCV_GPU, 1);
  BAIL_IF_ERR(err);

  err = NvAR_SetObject(m_keypointHandle, NvAR_Parameter_Input(Image), &m_InputImageGpu, sizeof(NvCVImage));
  BAIL_IF_ERR(err);

  // Allocate input + output buffers.
  m_inputBboxData.assign(m_maxBoxesPerFrame, NvAR_TrackingBBox{{0.f, 0.f, 0.f, 0.f}, 0u});
  m_inputBboxes.boxes = m_inputBboxData.data();
  m_inputBboxes.max_boxes = static_cast<uint8_t>(m_inputBboxData.size());
  m_inputBboxes.num_boxes = 0u;

  m_outputBboxData.assign(m_maxBoxesPerFrame, NvAR_TrackingBBox{{0.f, 0.f, 0.f, 0.f}, 0u});
  m_outputBboxes.boxes = m_outputBboxData.data();
  m_outputBboxes.max_boxes = static_cast<uint8_t>(m_outputBboxData.size());
  m_outputBboxes.num_boxes = 0u;

  m_keypoints.assign(kp_capacity, NvAR_Point2f{0.f, 0.f});
  m_keypointsConfidence.assign(kp_capacity, 0.f);
  m_keypoints3D.assign(kp_capacity, NvAR_Point3f{0.f, 0.f, 0.f});
  m_restPose.assign(kp_capacity, NvAR_Point3f{0.f, 0.f, 0.f});
  m_jointRotations.assign(kp_capacity, NvAR_Quaternion{0.f, 0.f, 0.f, 1.f});
  m_rootPose.assign(m_maxBoxesPerFrame, NvAR_Transform3f{{0.f, 0.f, 0.f, 1.f}, {0.f, 0.f, 0.f}});

  err = NvAR_SetObject(m_keypointHandle, NvAR_Parameter_Input(TrackingBoundingBoxes), &m_inputBboxes,
                       sizeof(NvAR_TrackingBBoxes));
  BAIL_IF_ERR(err);

  err = NvAR_SetObject(m_keypointHandle, NvAR_Parameter_Output(TrackingBoundingBoxes), &m_outputBboxes,
                       sizeof(NvAR_TrackingBBoxes));
  BAIL_IF_ERR(err);

  // Detection driven mode
  if (m_bodyDetectionHandle != nullptr) {
    err = NvAR_SetString(m_bodyDetectionHandle, NvAR_Parameter_Config(ModelDir), FLAG_modelPath.c_str());
    BAIL_IF_ERR(err);
    err = NvAR_SetCudaStream(m_bodyDetectionHandle, NvAR_Parameter_Config(CUDAStream), m_cudaStream);
    BAIL_IF_ERR(err);
    err = NvAR_SetU32(m_bodyDetectionHandle, NvAR_Parameter_Config(MaxBoxesPerFrame), m_maxBoxesPerFrame);
    BAIL_IF_ERR(err);
    err = NvAR_Load(m_bodyDetectionHandle);
    BAIL_IF_ERR(err);

    m_detectionBboxData.assign(m_maxBoxesPerFrame, NvAR_Rect{0.f, 0.f, 0.f, 0.f});
    m_detectionBboxes.boxes = m_detectionBboxData.data();
    m_detectionBboxes.max_boxes = static_cast<uint8_t>(m_detectionBboxData.size());
    m_detectionBboxes.num_boxes = 0u;

    err = NvAR_SetObject(m_bodyDetectionHandle, NvAR_Parameter_Input(Image), &m_InputImageGpu, sizeof(NvCVImage));
    BAIL_IF_ERR(err);
    err = NvAR_SetObject(m_bodyDetectionHandle, NvAR_Parameter_Output(BoundingBoxes), &m_detectionBboxes,
                         sizeof(NvAR_BBoxes));
    BAIL_IF_ERR(err);
    err = NvAR_SetObject(m_bodyDetectionHandle, NvAR_Parameter_Output(TrackingBoundingBoxes), &m_inputBboxes,
                         sizeof(NvAR_TrackingBBoxes));
    BAIL_IF_ERR(err);
  }

  err = NvAR_SetObject(m_keypointHandle, NvAR_Parameter_Output(KeyPoints), m_keypoints.data(), sizeof(NvAR_Point2f));
  BAIL_IF_ERR(err);

  err = NvAR_SetF32Array(m_keypointHandle, NvAR_Parameter_Output(KeyPointsConfidence), m_keypointsConfidence.data(),
                         static_cast<int32_t>(kp_capacity));
  BAIL_IF_ERR(err);

  if (m_sdkMode == NVAR_3DBODYPOSE_MODE_3D) {
    err = NvAR_SetObject(m_keypointHandle, NvAR_Parameter_Output(KeyPoints3D), m_keypoints3D.data(),
                         sizeof(NvAR_Point3f));
    BAIL_IF_ERR(err);

    err = NvAR_SetObject(m_keypointHandle, NvAR_Parameter_Output(RestPose), m_restPose.data(), sizeof(NvAR_Point3f));
    BAIL_IF_ERR(err);

    err =
        NvAR_SetObject(m_keypointHandle, NvAR_Parameter_Output(RootPose), m_rootPose.data(), sizeof(NvAR_Transform3f));
    BAIL_IF_ERR(err);

    err = NvAR_SetObject(m_keypointHandle, NvAR_Parameter_Output(JointRotations), m_jointRotations.data(),
                         sizeof(NvAR_Quaternion));
    BAIL_IF_ERR(err);
  }

  if (FLAG_focalLength > 0.0) {
    err = NvAR_SetF32(m_keypointHandle, NvAR_Parameter_Input(FocalLength), static_cast<float>(FLAG_focalLength));
    BAIL_IF_ERR(err);
  }
  m_overlayFocalLength =
      ResolveOverlayFocalLength(FLAG_focalLength, static_cast<int>(m_videoWidth), static_cast<int>(m_videoHeight));

  if (!m_outVideoFile.empty()) {
    if (!m_vidOut.open(m_outVideoFile, codec_fourcc, m_videoFps, cv::Size(m_videoWidth, m_videoHeight))) {
      std::cout << "ERROR: Unable to open output video file: " << m_outVideoFile << std::endl;
      BAIL(err, NVCV_ERR_WRITE);
    }
  }

bail:
  return err;
}

NvCV_Status BodyPose3DApp::Run() {
  NvCV_Status err = NVCV_SUCCESS;
  bool is_flushing = false;
  // Output(StreamFlushed): polled each iteration in 3D mode; SDK sets 1 when drain is complete.
  uint32_t stream_flushed = 0u;

  m_inputFrameCount = 0u;
  m_outputFrameCount = 0u;

  while (true) {
    bool got_video_frame = false;
    if (!is_flushing) {
      got_video_frame = m_vidIn.read(m_imgIn);
    }

    // Enter flush mode once the video has ended. Only 3D mode needs the SDK
    // Flush signal (to drain in-flight chunks). In 2D mode, the loop breaks on m_frameCache.empty() before NvAR_Run is
    // called again.
    if (!is_flushing && !got_video_frame) {
      is_flushing = true;
      if (m_sdkMode == NVAR_3DBODYPOSE_MODE_3D) {
        err = NvAR_SetU32(m_keypointHandle, NvAR_Parameter_Input(Flush), 1u);
        BAIL_IF_ERR(err);
      }
      if (FLAG_verbose) {
        std::cout << "End of video input. Draining " << m_frameCache.size() << " cached frames..." << std::endl;
      }
    }

    // Exit when the cache is fully drained after EOS. In 3D mode use
    // Output(StreamFlushed)=1 as an additional check.
    const bool sdk_drained = (m_sdkMode != NVAR_3DBODYPOSE_MODE_3D) || stream_flushed != 0u;
    if (is_flushing && m_frameCache.empty() && sdk_drained) break;

    if (!is_flushing) {
      // Cache the source frame so the matching committed output can be paired via FIFO when Output(Ready) fires.
      m_frameCache.push_back(m_imgIn.clone());

      // Transfer the source frame to GPU.
      (void)NVWrapperForCVMat(&m_imgIn, &m_InputImageCpu);
      err = NvCVImage_Transfer(&m_InputImageCpu, &m_InputImageGpu, 1.0f, m_cudaStream, &m_tmpImage);
      BAIL_IF_ERR(err);

      // Populate m_inputBboxes either from file or from detection handle.
      if (m_bodyDetectionHandle != nullptr) {
        NvCV_Status det_err = NvAR_Run(m_bodyDetectionHandle);
        if (det_err != NVCV_SUCCESS) BAIL(err, det_err);
        if (FLAG_verbose) {
          std::cout << "Detection frame " << m_inputFrameCount
                    << ": detections=" << static_cast<unsigned int>(m_detectionBboxes.num_boxes)
                    << " tracked=" << static_cast<unsigned int>(m_inputBboxes.num_boxes) << std::endl;
        }
      } else {
        auto it = m_inputBboxMap.find(static_cast<int>(m_inputFrameCount));
        if (it != m_inputBboxMap.end()) {
          const std::size_t n = std::min<std::size_t>(it->second.size(), m_inputBboxes.max_boxes);
          for (std::size_t i = 0; i < n; ++i) m_inputBboxData[i] = it->second[i];
          m_inputBboxes.num_boxes = static_cast<uint8_t>(n);
        } else {
          m_inputBboxes.num_boxes = 0u;
        }
      }

      m_inputFrameCount++;
    }

    // if NVCV_ERR_EOF, the SDK is fully drained and the app should break at end, not here.
    NvCV_Status run_err = NvAR_Run(m_keypointHandle);
    if (run_err != NVCV_SUCCESS && run_err != NVCV_ERR_EOF) BAIL(err, run_err);

    err = NvAR_CudaStreamSynchronize(m_cudaStream);
    BAIL_IF_ERR(err);

    // Drain one cached frame whenever the SDK reports a committed output. 3D
    // mode signals this via Output(Ready) (delayed pipeline) polled with GetU32.
    // 2D mode produces an output on every non-flush Run, so drain unconditionally there.
    if (m_sdkMode == NVAR_3DBODYPOSE_MODE_3D) {
      err = NvAR_GetU32(m_keypointHandle, NvAR_Parameter_Output(Ready), &m_ready);
      BAIL_IF_ERR(err);
      err = NvAR_GetU32(m_keypointHandle, NvAR_Parameter_Output(StreamFlushed), &stream_flushed);
      BAIL_IF_ERR(err);
    }
    const bool output_ready = (m_sdkMode == NVAR_3DBODYPOSE_MODE_3D) ? (m_ready != 0u) : true;
    if (output_ready && !m_frameCache.empty()) {
      m_imgOut = m_frameCache.front().clone();
      m_frameCache.pop_front();

      const unsigned int num_people = m_outputBboxes.num_boxes;
      DrawOverlay(m_imgOut, num_people, m_outputFrameCount);

      if (m_vidOut.isOpened()) m_vidOut.write(m_imgOut);

      if (m_jsonOutputStream.is_open()) {
        m_jsonOutputStream << BodyPoseFrameToJson(static_cast<int>(m_outputFrameCount), num_people,
                                                  static_cast<int>(m_numKeyPoints), m_outputBboxes.boxes,
                                                  m_keypoints.data(), m_keypointsConfidence.data(),
                                                  m_keypoints3D.data(), m_restPose.data(), m_rootPose.data(),
                                                  m_jointRotations.data(), m_sdkMode == NVAR_3DBODYPOSE_MODE_3D)
                           << '\n';
        if (!m_jsonOutputStream.good()) BAIL(err, NVCV_ERR_WRITE);
      }

      m_outputFrameCount++;
    }

    if (FLAG_verbose && m_inputFrameCount > 0u) {
      std::cout << "Processed " << m_inputFrameCount << " input frames..." << "committed " << m_outputFrameCount
                << " outputs..." << std::endl;
    }

    // SDK is fully drained -- exit after consuming the final output above.
    if (run_err == NVCV_ERR_EOF) break;
  }

  std::cout << "Processing complete!" << std::endl;
  std::cout << "Input frames: " << m_inputFrameCount << ", committed outputs: " << m_outputFrameCount << std::endl;
  if (!m_outVideoFile.empty()) std::cout << "Output video: " << m_outVideoFile << std::endl;
  if (!m_outJsonFile.empty()) std::cout << "Output JSON:  " << m_outJsonFile << std::endl;

bail:
  return err;
}

NvCV_Status BodyPose3DApp::Stop() {
  if (m_vidOut.isOpened()) m_vidOut.release();
  if (m_vidIn.isOpened()) m_vidIn.release();
  if (m_jsonOutputStream.is_open()) m_jsonOutputStream.close();

  NvCVImage_Dealloc(&m_InputImageGpu);
  NvCVImage_Dealloc(&m_tmpImage);

  if (m_keypointHandle != nullptr) {
    NvAR_Destroy(m_keypointHandle);
    m_keypointHandle = nullptr;
  }
  if (m_bodyDetectionHandle != nullptr) {
    NvAR_Destroy(m_bodyDetectionHandle);
    m_bodyDetectionHandle = nullptr;
  }
  if (m_cudaStream != nullptr) {
    NvAR_CudaStreamDestroy(m_cudaStream);
    m_cudaStream = nullptr;
  }

  return NVCV_SUCCESS;
}

void BodyPose3DApp::DrawOverlay(cv::Mat& dst, unsigned int num_people, unsigned int output_frame_id) {
  // 2D mode produces only 2D keypoints; force 3D-only flag to no-op.
  const bool draw_2d = (FLAG_drawKeypoints == 0u || FLAG_drawKeypoints == 2u);
  const bool draw_3d = (m_sdkMode == NVAR_3DBODYPOSE_MODE_3D) && (FLAG_drawKeypoints == 1u || FLAG_drawKeypoints == 2u);

  const int num_kp = static_cast<int>(m_numKeyPoints);

  cv::putText(dst, "Frame: " + std::to_string(output_frame_id), cv::Point(18, 32), cv::FONT_HERSHEY_SIMPLEX, 0.6,
              cv::Scalar(255, 255, 255), 2);

  for (unsigned int i = 0; i < num_people; ++i) {
    const NvAR_TrackingBBox& tb = m_outputBboxData[i];
    const NvAR_Rect& bb = tb.bbox;
    const cv::Scalar color = ColorForTrackId(tb.tracking_id);

    cv::rectangle(dst, cv::Point(lround(bb.x), lround(bb.y)),
                  cv::Point(lround(bb.x + bb.width), lround(bb.y + bb.height)), color, 2);
    cv::putText(dst, "ID: " + std::to_string(tb.tracking_id),
                cv::Point(lround(bb.x), std::max<long>(lround(bb.y) - 8, 12)), cv::FONT_HERSHEY_SIMPLEX, 0.5, color, 2);

    if (draw_2d) {
      const NvAR_Point2f* kpts = m_keypoints.data() + i * num_kp;
      const float* conf = m_keypointsConfidence.data() + i * num_kp;
      for (int j = 0; j < num_kp; ++j) {
        if (conf[j] <= 0.f) continue;
        if (!IsInsideBBox(kpts[j], bb, 0.25f)) continue;
        cv::circle(dst, cv::Point(lround(kpts[j].x), lround(kpts[j].y)), 4, k2dColor, -1);
      }
      DrawKeypointSkeleton(dst, kpts, conf, k2dColor, &bb);
    }

    if (draw_3d) {
      const NvAR_Point3f* kpts3d = m_keypoints3D.data() + i * num_kp;
      std::vector<NvAR_Point2f> projected(num_kp, NvAR_Point2f{0.f, 0.f});
      std::vector<float> proj_conf(num_kp, 0.f);
      for (int j = 0; j < num_kp; ++j) {
        if (ProjectJoint3D(kpts3d[j], m_overlayFocalLength, dst.cols, dst.rows, &projected[j])) {
          proj_conf[j] = 1.0f;
        }
      }
      for (int j = 0; j < num_kp; ++j) {
        if (proj_conf[j] <= 0.f) continue;
        cv::circle(dst, cv::Point(lround(projected[j].x), lround(projected[j].y)), 3, k3dColor, -1);
      }
      DrawKeypointSkeleton(dst, projected.data(), proj_conf.data(), k3dColor, nullptr);
    }
  }
}

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// Main                                                                                                               //
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

int main(int argc, char** argv) {
  NvCV_Status err = NVCV_SUCCESS;
  BodyPose3DApp app;

  const int parse_errs = ParseMyArgs(argc, argv);
  if (parse_errs == HELP_REQUESTED) return 0;
  if (parse_errs != 0) {
    Usage();
    return parse_errs;
  }

  if (FLAG_modelPath.empty()) {
    const char* env = std::getenv("NVAR_MODEL_DIR");
    if (env != nullptr) FLAG_modelPath = env;
  }

  if (FLAG_inFile.empty() || FLAG_modelPath.empty()) {
    std::cout << "ERROR: --in_file and --model_path are required" << std::endl;
    Usage();
    return 100;
  }
  if (FLAG_mode != 0u && FLAG_mode != 1u) {
    std::cout << "ERROR: --mode=" << FLAG_mode << " not supported; valid: 0 = 2D mode, 1 = 3D mode" << std::endl;
    return 101;
  }
  if (FLAG_drawKeypoints != 0u && FLAG_drawKeypoints != 1u && FLAG_drawKeypoints != 2u) {
    std::cout << "ERROR: --draw_keypoints=" << FLAG_drawKeypoints << " not supported; valid: 0|1|2" << std::endl;
    return 102;
  }

  if (FLAG_outFile.empty()) FLAG_outFile = "bodyPose3DOutput.mp4";

  err = NvAR_ConfigureLogger(FLAG_logLevel, FLAG_log.c_str(), nullptr, nullptr);
  if (err != NVCV_SUCCESS) {
    std::cout << "ERROR: NvAR_ConfigureLogger failed: " << NvCV_GetErrorStringFromCode(err) << std::endl;
    return static_cast<int>(err);
  }

  if (FLAG_verbose) {
    std::cout << "Input video:   " << FLAG_inFile << std::endl;
    if (!FLAG_inputTrackingBboxes.empty()) {
      std::cout << "Input bboxes:  " << FLAG_inputTrackingBboxes << " (file-driven)" << std::endl;
    } else {
      std::cout << "Input bboxes:  <in-app BodyDetection>" << std::endl;
    }
    std::cout << "Output video:  " << FLAG_outFile << std::endl;
    if (!FLAG_outJson.empty()) std::cout << "Output JSON:   " << FLAG_outJson << std::endl;
    std::cout << "Model path:    " << FLAG_modelPath << std::endl;
    std::cout << "Mode:          " << (FLAG_mode == 0u ? "2D mode" : "3D mode") << std::endl;
  }

  err = app.SetInputVideo(FLAG_inFile);
  BAIL_IF_ERR(err);
  if (!FLAG_inputTrackingBboxes.empty()) {
    err = app.SetInputTrackingBboxes(FLAG_inputTrackingBboxes);
    BAIL_IF_ERR(err);
  }
  err = app.SetOutputVideo(FLAG_outFile);
  BAIL_IF_ERR(err);
  if (!FLAG_outJson.empty()) {
    err = app.SetOutputJson(FLAG_outJson);
    BAIL_IF_ERR(err);
  }

  err = app.Init();
  BAIL_IF_ERR(err);
  err = app.Run();
  BAIL_IF_ERR(err);

bail: {
  const NvCV_Status stop_err = app.Stop();
  if (err == NVCV_SUCCESS) err = stop_err;
}
  if (err != NVCV_SUCCESS) {
    std::cout << "ERROR: " << NvCV_GetErrorStringFromCode(err) << std::endl;
  }
  return static_cast<int>(err);
}
