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

#include <stdarg.h>
#include <stdio.h>
#include <string.h>

#include <algorithm>
#include <cmath>
#include <ctime>
#include <fstream>
#include <map>
#include <memory>
#include <queue>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "nlohmann/json.hpp"
#include "nvAR.h"
#include "nvAR3DBodyPoseEstimation.h"
#include "nvCVOpenCV.h"
#include "opencv2/opencv.hpp"

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// Macros                                                                                                             //
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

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
#define BAIL(err, code) \
  do {                  \
    err = code;         \
    goto bail;          \
  } while (0)

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// Static constants                                                                                                   //
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

// The 3DBodyPoseEstimation feature always emits 77 keypoints
static constexpr int kNumKeypoints = 77;

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// Types                                                                                                              //
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

//! Pinhole-projection parameters for the 3D -> 2D debug overlay.
struct PinholeProjection {
  float f;   //!< Focal length (fx = fy), set to the frame height for inference.
  float cx;  //!< Principal point x.
  float cy;  //!< Principal point y.
};

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// Global variables                                                                                                   //
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

// clang-format off
bool        FLAG_enableContact = true;             // static-camera contact correction
float       FLAG_focalLength   = 0.f;               // 0 = use the frame height as the pinhole focal length
bool        FLAG_useTritonGRPC = false;
std::string FLAG_log           = "stderr";
unsigned    FLAG_logLevel      = NVCV_LOG_ERROR;
std::string FLAG_outputNameTag;                     // empty = default to the app launch timestamp (set in main)
std::string FLAG_outputPath;                        // override for the output clip base path; empty = derive from the input video
bool        FLAG_saveJson      = false;             // also dump every delayed output to a per-video JSON file
std::string FLAG_trackingBbox;                      // tracked-bbox annotation file (paired with --video)
std::string FLAG_tritonURL     = "localhost:8001";
bool        FLAG_verbose       = false;
std::string FLAG_video;                             // input video file (paired with --tracking_bbox)
// clang-format on

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// Static function declarations                                                                                       //
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static bool GetFlagArgVal(const char* flag, const char* arg, const char** val);
static bool GetFlagArgVal(const char* flag, const char* arg, std::string* val);
static bool GetFlagArgVal(const char* flag, const char* arg, bool* val);
static bool GetFlagArgVal(const char* flag, const char* arg, float* val);
static bool GetFlagArgVal(const char* flag, const char* arg, long* val);
static bool GetFlagArgVal(const char* flag, const char* arg, unsigned* val);
static std::string TimestampTag();
static void Usage();
static int ParseMyArgs(int argc, char** argv);
static bool ReadTrackedBboxFile(const std::string& path, std::map<int, std::vector<NvAR_TrackingBBox>>& frame_bboxes,
                                int& num_people);
static std::string StripExtension(const std::string& path);
static bool IsInsideBBox(const NvAR_Point2f& pt, const NvAR_Rect& box, float margin_frac);
static void DrawKeypointSkeleton(const cv::Mat& dst, const NvAR_Point2f* kpts, const float* conf,
                                 const cv::Scalar& color, const NvAR_Rect* bbox);
static void DrawDelayedOverlay(std::queue<cv::Mat>& pending_queue, const NvAR_TrackingBBoxes& tracked_boxes,
                               const std::vector<NvAR_Point2f>& keypoints,
                               const std::vector<float>& keypoints_confidence,
                               const std::vector<NvAR_Point3f>& keypoints_3d, const PinholeProjection& proj,
                               cv::VideoWriter& out_2d, cv::VideoWriter& out_3d_proj);
static NvCV_Status ProcessVideos();

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// Class definitions                                                                                                  //
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

class BodyPose3DApp {
 public:
  BodyPose3DApp() = default;
  ~BodyPose3DApp();

  //! Connect to the Triton server and create + bind the 3DBodyPoseEstimation feature instance.
  //! \return NVCV_SUCCESS on success, or the failing NvCV_Status otherwise.
  NvCV_Status Init();

  //! Configure 3D mode, load the feature, then size and register the (resolution-independent) delayed-output
  //! buffers and the caller-supplied tracked-box input. The input image and focal length are (re)registered per
  //! video in ProcessVideo(). Must be called once after Init() and before any ProcessVideo() call.
  //! \return NVCV_SUCCESS on success, or the failing NvCV_Status otherwise.
  NvCV_Status LoadAndAllocate();

  //! Run 3D body pose estimation over one video and write the 2D and 3D-reprojected overlay clips (and, when
  //! FLAG_saveJson is set, the per-frame JSONL). Streams every annotated frame, then flushes the pipeline to drain
  //! the delayed outputs.
  //! \param[in] video_path  Path to the input video file.
  //! \param[in] bbox_path   Path to the tracked-bbox annotation file for this video.
  //! \param[in] out_base    Output base path (extension stripped); the clip/JSONL suffixes are appended to it.
  //! \return NVCV_SUCCESS on success, or the failing NvCV_Status otherwise.
  NvCV_Status ProcessVideo(const char* video_path, const std::string& bbox_path, const std::string& out_base);

 private:
  //! Append one delayed result to the JSONL body as a single serialized frame object (one line).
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
  //! \param[in,out] os        Stream that accumulates one serialized frame object per line.
  //! \param[in]     frame_id  Input frame index this delayed result corresponds to.
  void AppendFrameJson(std::ostringstream& os, int frame_id) const;

  NvAR_TritonServer m_triton = nullptr;
  NvAR_FeatureHandle m_effect = nullptr;
  CUstream m_cudaStream = 0;

  unsigned m_maxBoxes = 0;

  NvCVImage m_input = {};

  std::vector<NvAR_TrackingBBox> m_inputTbData;
  NvAR_TrackingBBoxes m_inputTbs{};
  std::vector<NvAR_TrackingBBox> m_outputTbData;
  NvAR_TrackingBBoxes m_outputTbs{};

  std::vector<NvAR_Point2f> m_keypoints;
  std::vector<float> m_kpConf;
  std::vector<NvAR_Point3f> m_keypoints3D;
  std::vector<NvAR_Quaternion> m_jointRotations;
  std::vector<NvAR_Point3f> m_restPose;
  std::vector<NvAR_Transform3f> m_rootPose;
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

static bool GetFlagArgVal(const char* flag, const char* arg, float* val) {
  const char* val_str;
  bool success = GetFlagArgVal(flag, arg, &val_str);
  if (success) *val = strtof(val_str, NULL);
  return success;
}

static bool GetFlagArgVal(const char* flag, const char* arg, long* val) {
  const char* val_str;
  bool success = GetFlagArgVal(flag, arg, &val_str);
  if (success) *val = strtol(val_str, NULL, 10);
  return success;
}

static bool GetFlagArgVal(const char* flag, const char* arg, unsigned* val) {
  long long_val;
  bool success = GetFlagArgVal(flag, arg, &long_val);
  if (success) {
    *val = (unsigned)long_val;
  }
  return success;
}

// Local timestamp (YYYYMMDD_HHMMSS) used as the default output-name tag so repeated runs don't overwrite each other.
static std::string TimestampTag() {
  std::time_t now = std::time(nullptr);
  std::tm tm_buf{};
  localtime_r(&now, &tm_buf);
  char buf[32] = {0};
  std::strftime(buf, sizeof(buf), "%Y%m%d_%H%M%S", &tm_buf);
  return std::string(buf);
}

static void Usage() {
  printf(
      "BodyPose3DTritonClientApp [flags ...]\n"
      "  Runs the 3DBodyPoseEstimation feature on the Triton server on a single input video and its tracked-bbox\n"
      "  annotation file, supplied via --video and --tracking_bbox. To process multiple videos concurrently, run\n"
      "  multiple BodyPose3DTritonClientApp instances against the same server; the Triton backend handles\n"
      "  concurrent clients.\n"
      "  where flags is:\n"
      "  --enable_contact[=(true|false)]    enable static-camera contact correction and IK (default true); applied "
      "before Load\n"
      "  --focal_length=<f>                 pinhole focal length used for inference and 3D->2D reprojection (default 0 "
      "= frame diagonal)\n"
      "  --grpc[=(true|false)]              use gRPC for data transfer to the Triton server instead of CUDA shared "
      "memory\n"
      "  --log=<file>                       log SDK errors to a file, \"stderr\" or \"\" (default stderr)\n"
      "  --log_level=<N>                    the desired log level: {0, 1, 2, 3} = {FATAL, ERROR, WARNING, INFO} "
      "(default 1)\n"
      "  --output_name_tag=<string>         a string appended to each output file name (default: the app launch "
      "timestamp)\n"
      "  --output_path=<path>               base path for the output clips (default: same as the input video)\n"
      "  --save_json[=(true|false)]         also dump every delayed output (bbox, 2D/3D keypoints, confidence, "
      "rest pose, joint rotations, root pose) to <output>.jsonl\n"
      "  --tracking_bbox=<f>                tracked-bbox annotation file for the input video\n"
      "  --url=<URL>                        URL to the Triton server (default localhost:8001)\n"
      "  --verbose[=(true|false)]           produce verbose output\n"
      "  --video=<f>                        input video file\n");
}

static int ParseMyArgs(int argc, char** argv) {
  int errs = 0;
  for (--argc, ++argv; argc--; ++argv) {
    bool help;
    const char* arg = *argv;
    if (arg[0] == '-') {
      if (arg[1] == '-') {                                                 //
        if (GetFlagArgVal("enable_contact", arg, &FLAG_enableContact) ||   //
            GetFlagArgVal("focal_length", arg, &FLAG_focalLength) ||       //
            GetFlagArgVal("grpc", arg, &FLAG_useTritonGRPC) ||             //
            GetFlagArgVal("log", arg, &FLAG_log) ||                        //
            GetFlagArgVal("log_level", arg, &FLAG_logLevel) ||             //
            GetFlagArgVal("output_name_tag", arg, &FLAG_outputNameTag) ||  //
            GetFlagArgVal("output_path", arg, &FLAG_outputPath) ||         //
            GetFlagArgVal("save_json", arg, &FLAG_saveJson) ||             //
            GetFlagArgVal("tracking_bbox", arg, &FLAG_trackingBbox) ||     //
            GetFlagArgVal("url", arg, &FLAG_tritonURL) ||                  //
            GetFlagArgVal("verbose", arg, &FLAG_verbose) ||                //
            GetFlagArgVal("video", arg, &FLAG_video)) {
          continue;
        } else if (GetFlagArgVal("help", arg, &help)) {  // --help
          Usage();
          errs = 1;
        }
      } else {  // single dash
        for (++arg; *arg; ++arg) {
          if (*arg == 'v') {
            FLAG_verbose = true;
          } else {
            printf("Unknown flag ignored: \"-%c\"\n", *arg);
          }
        }
        continue;
      }
    } else {
      printf("Error: unexpected positional argument \"%s\"; pass inputs via --video and --tracking_bbox.\n", arg);
      errs = 1;
    }
  }
  return errs;
}

// Read a tracked-bbox annotation file.
// File format: line 1 = number of tracked bodies; subsequent lines = "frame_id tracking_id X Y W H". Every frame
// lists all tracked bodies; a body that is absent on a given frame is encoded as a sentinel row with non-positive
// width and height (e.g. "-1 -1 -1 -1"). Such rows are skipped so only present bodies are submitted to the backend
// (a degenerate bbox would be rejected by the SDK with NVCV_ERR_PARAMETER).
static bool ReadTrackedBboxFile(const std::string& path, std::map<int, std::vector<NvAR_TrackingBBox>>& frame_bboxes,
                                int& num_people) {
  std::ifstream fin(path);
  if (!fin.is_open()) return false;
  if (!(fin >> num_people) || num_people <= 0) return false;
  int fid, tracking_id;
  float x, y, w, h;
  while (fin >> fid >> tracking_id >> x >> y >> w >> h) {
    if (w <= 0.f || h <= 0.f) continue;  // absent-body sentinel (e.g. -1 -1 -1 -1)
    NvAR_TrackingBBox tb{};
    tb.bbox = {x, y, w, h};
    tb.tracking_id = static_cast<unsigned int>(tracking_id);
    frame_bboxes[fid].push_back(tb);
  }
  return !frame_bboxes.empty();
}

// Strip the file extension (everything after the last '.') from a path.
static std::string StripExtension(const std::string& path) {
  size_t period_loc = path.find_last_of('.');
  return period_loc == std::string::npos ? path : path.substr(0, period_loc);
}

// Draw one delayed result (consumed front-to-back from pending_queue) onto a 2D-keypoint overlay clip and a
// 3D-keypoint reprojection clip. Both 2D and 3D keypoints are delayed outputs, so the emitted result belongs to the
// oldest still-pending input frame. The tracked boxes are the backend's delayed Output(TrackingBoundingBoxes) for the
// same emitted frame. No-op when the queue is empty.
static bool IsInsideBBox(const NvAR_Point2f& pt, const NvAR_Rect& box, float margin_frac) {
  const float mx = box.width * margin_frac;
  const float my = box.height * margin_frac;
  return pt.x >= box.x - mx && pt.x <= box.x + box.width + mx && pt.y >= box.y - my && pt.y <= box.y + box.height + my;
}

static void DrawKeypointSkeleton(const cv::Mat& dst, const NvAR_Point2f* kpts, const float* conf,
                                 const cv::Scalar& color, const NvAR_Rect* bbox) {
  // Connect the 77 body/hand/foot keypoints. Skip a bone when either endpoint is invalid (non-positive confidence)
  // or, for 2D, falls outside the (margin-expanded) tracked box so stray joints do not draw across the frame.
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

static void DrawDelayedOverlay(std::queue<cv::Mat>& pending_queue, const NvAR_TrackingBBoxes& tracked_boxes,
                               const std::vector<NvAR_Point2f>& keypoints,
                               const std::vector<float>& keypoints_confidence,
                               const std::vector<NvAR_Point3f>& keypoints_3d, const PinholeProjection& proj,
                               cv::VideoWriter& out_2d, cv::VideoWriter& out_3d_proj) {
  if (pending_queue.empty()) return;

  // Per-person BGR palette: each person (by tracking_id) gets a distinct color across both clips.
  static const cv::Scalar kPersonColors[] = {
      cv::Scalar(0, 255, 0),    // green
      cv::Scalar(0, 128, 255),  // orange
      cv::Scalar(255, 255, 0),  // cyan
      cv::Scalar(255, 0, 255),  // magenta
      cv::Scalar(0, 0, 255),    // red
  };
  static const int kNumPersonColors = static_cast<int>(sizeof(kPersonColors) / sizeof(kPersonColors[0]));

  const cv::Mat& src_frame = pending_queue.front();
  // num_boxes is the library-provided body count (sourced from the backend's num_bodies output).
  const int n_people = static_cast<int>(tracked_boxes.num_boxes);

  cv::Mat vis_2d = src_frame.clone();
  cv::Mat vis_3d = src_frame.clone();
  for (int p = 0; p < n_people; ++p) {
    const NvAR_TrackingBBox& tbox = tracked_boxes.boxes[p];
    const cv::Scalar& col = kPersonColors[tbox.tracking_id % static_cast<unsigned>(kNumPersonColors)];
    const NvAR_Rect& r = tbox.bbox;
    const cv::Rect cvr(static_cast<int>(r.x), static_cast<int>(r.y), static_cast<int>(r.width),
                       static_cast<int>(r.height));
    cv::rectangle(vis_2d, cvr, col, 2);
    cv::rectangle(vis_3d, cvr, col, 2);

    // Tracking-id label, placed just above the box (clamped so it stays on-frame) on both clips.
    const std::string id_text = "ID: " + std::to_string(tbox.tracking_id);
    const cv::Point id_org(static_cast<int>(lround(r.x)), std::max<long>(lround(r.y) - 8, 12));
    cv::putText(vis_2d, id_text, id_org, cv::FONT_HERSHEY_SIMPLEX, 0.5, col, 2);
    cv::putText(vis_3d, id_text, id_org, cv::FONT_HERSHEY_SIMPLEX, 0.5, col, 2);

    // 2D keypoints (dots) + skeleton, gated by confidence and box containment.
    const size_t base = static_cast<size_t>(p) * static_cast<size_t>(kNumKeypoints);
    const NvAR_Point2f* kpts = keypoints.data() + base;
    const float* conf = keypoints_confidence.data() + base;
    for (int i = 0; i < kNumKeypoints; ++i) {
      if (conf[i] <= 0.f) continue;
      if (!IsInsideBBox(kpts[i], r, 0.25f)) continue;
      cv::circle(vis_2d, cv::Point(lround(kpts[i].x), lround(kpts[i].y)), 3, col, -1);
    }
    DrawKeypointSkeleton(vis_2d, kpts, conf, col, &r);

    // Reproject the in-camera 3D keypoints with the same fx = frame-height pinhole used for inference, then draw
    // dots + skeleton. A joint is valid only when it lies in front of the camera (z > 0).
    const NvAR_Point3f* kpts3d = keypoints_3d.data() + base;
    std::vector<NvAR_Point2f> projected(kNumKeypoints, NvAR_Point2f{0.f, 0.f});
    std::vector<float> proj_conf(kNumKeypoints, 0.f);
    for (int i = 0; i < kNumKeypoints; ++i) {
      const NvAR_Point3f& p3 = kpts3d[i];
      if (p3.z > 0.f) {
        projected[i].x = proj.f * p3.x / p3.z + proj.cx;
        projected[i].y = proj.f * p3.y / p3.z + proj.cy;
        proj_conf[i] = 1.f;
      }
    }
    for (int i = 0; i < kNumKeypoints; ++i) {
      if (proj_conf[i] <= 0.f) continue;
      cv::circle(vis_3d, cv::Point(lround(projected[i].x), lround(projected[i].y)), 3, col, -1);
    }
    DrawKeypointSkeleton(vis_3d, projected.data(), proj_conf.data(), col, nullptr);
  }

  if (out_2d.isOpened()) out_2d.write(vis_2d);
  if (out_3d_proj.isOpened()) out_3d_proj.write(vis_3d);
  pending_queue.pop();  // drop the front frame (releases its cv::Mat) once visualized
}

static NvCV_Status ProcessVideos() {
  NvCV_Status err = NVCV_SUCCESS;
  // Declared before the first BAIL so the goto-based cleanup never crosses an initialized declaration.
  std::unique_ptr<BodyPose3DApp> app;
  std::string base;
  if (FLAG_video.empty() || FLAG_trackingBbox.empty()) {
    printf("Error: --video and --tracking_bbox are required.\n");
    Usage();
    BAIL(err, NVCV_ERR_MISSINGINPUT);
  }

  app.reset(new BodyPose3DApp());
  BAIL_IF_ERR(err = app->Init());
  BAIL_IF_ERR(err = app->LoadAndAllocate());

  // Output clip base path: --output_path if set, otherwise derived from the input video's path (extension stripped).
  base = StripExtension(FLAG_outputPath.empty() ? FLAG_video : FLAG_outputPath);
  if (FLAG_verbose) printf("Processing %s (annotation %s).\n", FLAG_video.c_str(), FLAG_trackingBbox.c_str());
  err = app->ProcessVideo(FLAG_video.c_str(), FLAG_trackingBbox, base);
  if (err != NVCV_SUCCESS) {
    printf("Error processing %s: %s\n", FLAG_video.c_str(), NvCV_GetErrorStringFromCode(err));
  }
bail:
  return err;
}

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// Member function definitions                                                                                        //
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

BodyPose3DApp::~BodyPose3DApp() {
  NvCVImage_Dealloc(&m_input);
  if (m_effect) NvAR_Destroy(m_effect);
  if (m_cudaStream) NvAR_CudaStreamDestroy(m_cudaStream);
  if (m_triton) NvAR_DisconnectTritonServer(m_triton);
}

NvCV_Status BodyPose3DApp::Init() {
  NvCV_Status err = NvAR_ConnectTritonServer(FLAG_tritonURL.c_str(), &m_triton);
  if (err != NVCV_SUCCESS) {
    printf("Error connecting to the Triton server at %s.\n", FLAG_tritonURL.c_str());
    return err;
  }
  err = NvAR_CreateTriton(NvAR_Feature_3DBodyPoseEstimation, &m_effect);
  if (err != NVCV_SUCCESS) {
    printf("Error creating the 3DBodyPoseEstimation feature on the server at %s.\n", FLAG_tritonURL.c_str());
    return err;
  }
  err = NvAR_SetTritonServer(m_effect, m_triton);
  if (err != NVCV_SUCCESS) {
    printf("Error binding the 3DBodyPoseEstimation feature to the server at %s.\n", FLAG_tritonURL.c_str());
    return err;
  }
  if (FLAG_verbose) printf("Connected to Triton server at %s.\n", FLAG_tritonURL.c_str());
  return NVCV_SUCCESS;
}

NvCV_Status BodyPose3DApp::LoadAndAllocate() {
  NvCV_Status err = NVCV_SUCCESS;
  // Declared before the first BAIL so the goto-based cleanup never crosses an initialized declaration.
  size_t kp_elems = 0;
  unsigned num_kp = 0u;
  BAIL_IF_ERR(err = NvAR_SetU32(m_effect, NvAR_Parameter_Config(Mode), NVAR_3DBODYPOSE_MODE_3D));
  BAIL_IF_ERR(err = NvAR_SetU32(m_effect, NvAR_Parameter_Config(BatchSize), 1u));
  // Static-camera contact correction + IK; must be set before Load (read-only afterward).
  BAIL_IF_ERR(err = NvAR_SetU32(m_effect, NvAR_Parameter_Config(EnableContact), FLAG_enableContact ? 1u : 0u));
  BAIL_IF_ERR(err = NvAR_Load(m_effect));

  BAIL_IF_ERR(err = NvAR_GetU32(m_effect, NvAR_Parameter_Config(NumKeyPoints), &num_kp));
  if (num_kp != static_cast<unsigned>(kNumKeypoints)) {
    printf("Error: backend reports %u keypoints but this app requires exactly %d.\n", num_kp, kNumKeypoints);
    BAIL(err, NVCV_ERR_MISMATCH);
  }
  BAIL_IF_ERR(err = NvAR_GetU32(m_effect, NvAR_Parameter_Config(MaxBoxesPerFrame), &m_maxBoxes));
  BAIL_IF_FALSE(m_maxBoxes > 0u, err, NVCV_ERR_GENERAL);

  // Caller-supplied input tracked boxes (array[batch = 1]); filled per-frame from the annotation.
  m_inputTbData.assign(m_maxBoxes, NvAR_TrackingBBox{});
  m_inputTbs.boxes = m_inputTbData.data();
  m_inputTbs.max_boxes = static_cast<uint8_t>(std::min<unsigned>(m_maxBoxes, 255u));
  m_inputTbs.num_boxes = 0;
  BAIL_IF_ERR(err = NvAR_SetObject(m_effect, NvAR_Parameter_Input(TrackingBoundingBoxes), &m_inputTbs,
                                   sizeof(NvAR_TrackingBBoxes)));

  // Delayed tracked-box output: a frame-aligned mirror of the input supplied by the SDK.
  m_outputTbData.assign(m_maxBoxes, NvAR_TrackingBBox{});
  m_outputTbs.boxes = m_outputTbData.data();
  m_outputTbs.max_boxes = static_cast<uint8_t>(std::min<unsigned>(m_maxBoxes, 255u));
  m_outputTbs.num_boxes = 0;
  BAIL_IF_ERR(err = NvAR_SetObject(m_effect, NvAR_Parameter_Output(TrackingBoundingBoxes), &m_outputTbs,
                                   sizeof(NvAR_TrackingBBoxes)));

  // Output buffers are sized to the full capacity stride (m_maxBoxes * kNumKeypoints); root_pose is one per body.
  kp_elems = static_cast<size_t>(m_maxBoxes) * static_cast<size_t>(kNumKeypoints);
  m_keypoints.assign(kp_elems, {0.f, 0.f});
  m_kpConf.assign(kp_elems, 0.f);
  m_keypoints3D.assign(kp_elems, {0.f, 0.f, 0.f});
  m_jointRotations.assign(kp_elems, {0.f, 0.f, 0.f, 0.f});
  m_restPose.assign(kp_elems, {0.f, 0.f, 0.f});
  m_rootPose.assign(m_maxBoxes, NvAR_Transform3f{});

  BAIL_IF_ERR(err =
                  NvAR_SetObject(m_effect, NvAR_Parameter_Output(KeyPoints), m_keypoints.data(), sizeof(NvAR_Point2f)));
  BAIL_IF_ERR(
      err = NvAR_SetF32Array(m_effect, NvAR_Parameter_Output(KeyPointsConfidence), m_kpConf.data(), sizeof(float)));
  BAIL_IF_ERR(
      err = NvAR_SetObject(m_effect, NvAR_Parameter_Output(KeyPoints3D), m_keypoints3D.data(), sizeof(NvAR_Point3f)));
  BAIL_IF_ERR(err = NvAR_SetObject(m_effect, NvAR_Parameter_Output(JointRotations), m_jointRotations.data(),
                                   sizeof(NvAR_Quaternion)));
  BAIL_IF_ERR(err = NvAR_SetObject(m_effect, NvAR_Parameter_Output(RestPose), m_restPose.data(), sizeof(NvAR_Point3f)));
  BAIL_IF_ERR(
      err = NvAR_SetObject(m_effect, NvAR_Parameter_Output(RootPose), m_rootPose.data(), sizeof(NvAR_Transform3f)));
bail:
  return err;
}

NvCV_Status BodyPose3DApp::ProcessVideo(const char* video_path, const std::string& bbox_path,
                                        const std::string& out_base) {
  NvCV_Status err = NVCV_SUCCESS;
  NvAR_StateHandle state = nullptr;
  bool state_allocated = false;
  NvCVImage staging{};
  cv::VideoWriter out_2d, out_3d_proj;
  std::queue<cv::Mat> pending_queue;  // submitted frames consumed one-per-emitted (delayed) result
  std::queue<int> pending_idx_queue;  // input frame index for each pending frame, consumed in lockstep
  std::ostringstream json_body;       // accumulated JSONL: one serialized frame object per line (FLAG_saveJson only)

  std::map<int, std::vector<NvAR_TrackingBBox>> frame_bboxes;  // frame index to tracked body boxes
  int num_people = 0;

  cv::VideoCapture cap;
  int frame_w = 0;
  int frame_h = 0;
  double fps = 0.0;
  float focal = 0.f;
  PinholeProjection proj{};
  std::string out_2d_path;
  std::string out_3d_path;
  std::string json_path;
  const int fourcc = cv::VideoWriter::fourcc('m', 'p', '4', 'v');
  cv::Size frame_size;

  if (!ReadTrackedBboxFile(bbox_path, frame_bboxes, num_people)) {
    printf("Error: could not read tracked-bbox annotation file %s.\n", bbox_path.c_str());
    BAIL(err, NVCV_ERR_READ);
  }
  if (static_cast<unsigned>(num_people) > m_maxBoxes) {
    printf("Error: annotation has %d people but the backend capacity is %u.\n", num_people, m_maxBoxes);
    BAIL(err, NVCV_ERR_MISMATCH);
  }

  cap.open(video_path);
  if (!cap.isOpened()) {
    printf("Error: could not open video %s.\n", video_path);
    BAIL(err, NVCV_ERR_READ);
  }
  frame_w = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_WIDTH));
  frame_h = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_HEIGHT));
  fps = cap.get(cv::CAP_PROP_FPS);
  focal = FLAG_focalLength > 0.f ? FLAG_focalLength : static_cast<float>(frame_h);
  proj = PinholeProjection{focal, static_cast<float>(frame_w) * 0.5f, static_cast<float>(frame_h) * 0.5f};

  out_2d_path = out_base + "_" + FLAG_outputNameTag + "_2d_keypoints.mp4";
  out_3d_path = out_base + "_" + FLAG_outputNameTag + "_3d_projected.mp4";
  json_path = out_base + "_" + FLAG_outputNameTag + ".jsonl";
  frame_size = cv::Size(frame_w, frame_h);

  // (Re)allocate and register the input image for this video's resolution (CPU for gRPC, GPU for CUDA shmem).
  BAIL_IF_ERR(err = NvCVImage_Realloc(&m_input, frame_w, frame_h, NVCV_BGR, NVCV_U8, NVCV_CHUNKY,
                                      FLAG_useTritonGRPC ? NVCV_CPU : NVCV_GPU, 1));
  BAIL_IF_ERR(err = NvAR_SetObject(m_effect, NvAR_Parameter_Input(Image), &m_input, sizeof(NvCVImage)));
  BAIL_IF_ERR(err = NvAR_SetF32(m_effect, NvAR_Parameter_Input(FocalLength), focal));

  out_2d.open(out_2d_path, fourcc, fps, frame_size);
  out_3d_proj.open(out_3d_path, fourcc, fps, frame_size);
  if (!out_2d.isOpened() || !out_3d_proj.isOpened()) {
    printf("Error: could not open the output video writers for %s.\n", video_path);
    err = NVCV_ERR_WRITE;
    goto bail;
  }

  // One per-stream state object
  BAIL_IF_ERR(err = NvAR_AllocateState(m_effect, &state));
  state_allocated = true;

  {
    // Consume one delayed result: optionally record it to JSON, draw the overlay, and advance both queues in
    // lockstep. Called on every Ready run (streaming + flush); no-op when nothing is pending.
    auto emit_ready = [&]() {
      if (pending_queue.empty()) return;
      if (FLAG_saveJson) AppendFrameJson(json_body, pending_idx_queue.front());
      DrawDelayedOverlay(pending_queue, m_outputTbs, m_keypoints, m_kpConf, m_keypoints3D, proj, out_2d, out_3d_proj);
      pending_idx_queue.pop();
    };

    cv::Mat frame;
    int frame_idx = 0;
    while (cap.read(frame)) {
      if (frame.empty()) break;
      auto it = frame_bboxes.find(frame_idx);
      if (it == frame_bboxes.end()) {  // no annotation for this frame
        ++frame_idx;
        continue;
      }
      const auto& bboxes = it->second;
      const uint8_t n = static_cast<uint8_t>(std::min(bboxes.size(), static_cast<size_t>(m_inputTbs.max_boxes)));
      if (n == 0) {
        ++frame_idx;
        continue;
      }
      for (uint8_t i = 0; i < n; ++i) m_inputTbData[i] = bboxes[i];
      m_inputTbs.num_boxes = n;
      pending_queue.push(frame.clone());  // consumed when its delayed keypoints + boxes are emitted
      pending_idx_queue.push(frame_idx);

      NvCVImage fx_src;
      (void)NVWrapperForCVMat(&frame, &fx_src);
      BAIL_IF_ERR(err = NvCVImage_Transfer(&fx_src, &m_input, 1.0f, m_cudaStream, &staging));

      BAIL_IF_ERR(err = NvAR_SetObject(m_effect, NvAR_Parameter_InOut(State), &state, 1));
      BAIL_IF_ERR(err = NvAR_Run(m_effect));
      BAIL_IF_ERR(err = NvAR_SynchronizeTriton(m_effect));

      uint32_t ready = 0u;
      BAIL_IF_ERR(err = NvAR_GetU32(m_effect, NvAR_Parameter_Output(Ready), &ready));
      if (ready != 0u) {
        emit_ready();
      }
      ++frame_idx;
    }

    // Drain the buffered tail: feed empty (num_tracking_bboxes = 0) frames with Input(Flush) and poll
    // Output(StreamFlushed) every run until the backend signals the stream is fully drained. A delayed result
    // is only emitted (and a pending frame consumed) on runs where Output(Ready) == 1
    cv::Mat dummy_frame = cv::Mat::zeros(frame_h, frame_w, CV_8UC3);
    NvCVImage fx_dummy;
    (void)NVWrapperForCVMat(&dummy_frame, &fx_dummy);
    m_inputTbs.num_boxes = 0;
    uint32_t stream_flushed = 0u;
    while (stream_flushed == 0u) {
      BAIL_IF_ERR(err = NvCVImage_Transfer(&fx_dummy, &m_input, 1.0f, m_cudaStream, &staging));
      BAIL_IF_ERR(err = NvAR_SetObject(m_effect, NvAR_Parameter_InOut(State), &state, 1));
      BAIL_IF_ERR(err = NvAR_SetU32(m_effect, NvAR_Parameter_Input(Flush), 1u));
      BAIL_IF_ERR(err = NvAR_Run(m_effect));
      BAIL_IF_ERR(err = NvAR_SynchronizeTriton(m_effect));

      uint32_t ready = 0u;
      BAIL_IF_ERR(err = NvAR_GetU32(m_effect, NvAR_Parameter_Output(Ready), &ready));
      if (ready != 0u) {
        emit_ready();
      }

      BAIL_IF_ERR(err = NvAR_GetU32(m_effect, NvAR_Parameter_Output(StreamFlushed), &stream_flushed));
    }
  }

  out_2d.release();
  out_3d_proj.release();
  if (FLAG_verbose) printf("Wrote %s and %s.\n", out_2d_path.c_str(), out_3d_path.c_str());

  if (FLAG_saveJson) {
    std::ofstream jout(json_path);
    if (jout.is_open()) {
      jout << json_body.str();
      if (FLAG_verbose) printf("Wrote %s.\n", json_path.c_str());
    } else {
      printf("Warning: could not open JSON output file %s.\n", json_path.c_str());
    }
  }

  // Tear down the per-stream state (signals END to the backend) followed by a final dummy run..
  BAIL_IF_ERR(err = NvAR_DeallocateState(m_effect, state));
  state_allocated = false;
  BAIL_IF_ERR(err = NvAR_SetObject(m_effect, NvAR_Parameter_InOut(State), &state, 1));
  BAIL_IF_ERR(err = NvAR_Run(m_effect));
  BAIL_IF_ERR(err = NvAR_SynchronizeTriton(m_effect));

bail:
  if (out_2d.isOpened()) out_2d.release();
  if (out_3d_proj.isOpened()) out_3d_proj.release();
  if (state_allocated) NvAR_DeallocateState(m_effect, state);
  NvCVImage_Dealloc(&staging);
  return err;
}

void BodyPose3DApp::AppendFrameJson(std::ostringstream& os, int frame_id) const {
  using nlohmann::json;
  json frame;
  frame["frame_id"] = frame_id;
  json detections = json::array();
  const unsigned num = m_outputTbs.num_boxes;
  for (unsigned b = 0; b < num; ++b) {
    const NvAR_TrackingBBox& tb = m_outputTbs.boxes[b];
    const size_t base = static_cast<size_t>(b) * static_cast<size_t>(kNumKeypoints);

    json det;
    det["tracking_id"] = tb.tracking_id;
    det["bbox"] = {tb.bbox.x, tb.bbox.y, tb.bbox.width, tb.bbox.height};

    json keypoints_2d = json::array();
    json keypoints_confidence = json::array();
    json keypoints_3d = json::array();
    json rest_pose = json::array();
    json joint_rotations = json::array();
    for (int k = 0; k < kNumKeypoints; ++k) {
      const NvAR_Point2f& p2 = m_keypoints[base + k];
      keypoints_2d.push_back({p2.x, p2.y});
      keypoints_confidence.push_back(m_kpConf[base + k]);
      const NvAR_Point3f& p3 = m_keypoints3D[base + k];
      keypoints_3d.push_back({p3.x, p3.y, p3.z});
      const NvAR_Point3f& rp = m_restPose[base + k];
      rest_pose.push_back({rp.x, rp.y, rp.z});
      const NvAR_Quaternion& q = m_jointRotations[base + k];
      joint_rotations.push_back({q.x, q.y, q.z, q.w});
    }
    det["keypoints_2d"] = std::move(keypoints_2d);
    det["keypoints_confidence"] = std::move(keypoints_confidence);
    det["keypoints_3d"] = std::move(keypoints_3d);
    det["rest_pose"] = std::move(rest_pose);
    det["joint_rotations"] = std::move(joint_rotations);

    const NvAR_Transform3f& root = m_rootPose[b];
    det["root_pose"] = {{"rotation", {root.rotation.x, root.rotation.y, root.rotation.z, root.rotation.w}},
                        {"translation", {root.translation.x, root.translation.y, root.translation.z}}};

    detections.push_back(std::move(det));
  }
  frame["detections"] = std::move(detections);
  os << frame.dump() << "\n";
}

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// Main                                                                                                               //
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

int main(int argc, char** argv) {
  int num_errs = ParseMyArgs(argc, argv);
  if (num_errs) return num_errs;

  if (FLAG_outputNameTag.empty()) FLAG_outputNameTag = TimestampTag();

  NvCV_Status nv_errs = NvAR_ConfigureLogger(FLAG_logLevel, FLAG_log.c_str(), nullptr, nullptr);
  if (NVCV_SUCCESS != nv_errs)
    printf("%s: while configuring logger to \"%s\"\n", NvCV_GetErrorStringFromCode(nv_errs), FLAG_log.c_str());

  nv_errs = ProcessVideos();
  if (NVCV_SUCCESS != nv_errs) {
    printf("Error: %s\n", NvCV_GetErrorStringFromCode(nv_errs));
    num_errs = (int)nv_errs;
  }
  return num_errs;
}
