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
#include <cctype>
#include <cmath>
#include <cstdint>
#include <deque>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "bodyPoseGlbExporter.h"
#include "bodyPoseGlbMeshAsset.h"
#include "nlohmann/json.hpp"
#include "nvAR.h"
#include "nvAR3DBodyPoseEstimation.h"
#include "nvARBodyDetection.h"
#include "nvAR_defs.h"
#include "nvCVOpenCV.h"
#include "opencv2/opencv.hpp"
#include "unicodeUtf8Utils.h"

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
static std::string FLAG_outGlb;
static std::string FLAG_outJson;
static std::string FLAG_meshAsset;
static std::string FLAG_modelPath;
static std::string FLAG_cacheDir;
static std::string FLAG_codec = "mp4v";
static std::string FLAG_log = "stderr";
static bool FLAG_glbFreezeBindShape = false;
static bool FLAG_usePinnedMemory = false;
static unsigned FLAG_cacheMode = 0;
static unsigned FLAG_logLevel = static_cast<unsigned>(NVCV_LOG_ERROR);
static constexpr unsigned kOverlayBboxes = 1u << 0u;
static constexpr unsigned kOverlay2DKeypoints = 1u << 1u;
static constexpr unsigned kOverlay3DJoints = 1u << 2u;
static constexpr unsigned kOverlayDebugMesh = 1u << 3u;
static constexpr unsigned kOverlayAll = kOverlayBboxes | kOverlay2DKeypoints | kOverlay3DJoints | kOverlayDebugMesh;
static constexpr unsigned kDefaultViewMode = kOverlayBboxes | kOverlay2DKeypoints | kOverlay3DJoints;
static constexpr float kKeypoint2DRenderConfidenceThreshold = 0.3f;
static unsigned FLAG_mode = 1u;  //!< 0 = 2D only, 1 = 2D + 3D (default)
static unsigned FLAG_viewMode = kDefaultViewMode;
static double FLAG_focalLength = 0.0;
static const cv::Scalar k2dColor(0, 255, 0);  //!< 2D keypoints in green
static const cv::Scalar k3dColor(0, 0, 255);  //!< 3D keypoints in red
// NOLINTEND(readability-identifier-naming)

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// Types                                                                                                              //
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

//! Source frame retained until its delayed SDK output is committed.
struct PendingBodyPoseFrame {
  std::uint64_t source_frame_id = 0u;  //!< Original zero-based video frame ID.
  cv::Mat image;                       //!< Source image paired with the delayed output.
};

class BodyPose3DApp {
 public:
  BodyPose3DApp();
  ~BodyPose3DApp() { Stop(); }

  NvCV_Status SetInputVideo(const std::string& file);
  NvCV_Status SetInputTrackingBboxes(const std::string& file);
  NvCV_Status SetOutputVideo(const std::string& file);
  NvCV_Status SetOutputGlb(const std::string& file);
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

  // Image buffers (CPU wrapper for cv::Mat or pinned input bound to SDK, GPU input bound to SDK, scratch).
  NvCVImage m_InputImageCpu;
  NvCVImage m_InputImageGpu;
  NvCVImage m_tmpImage;

  // Per-frame tracking bboxes produced by the detection handle or loaded from a file, then fed to the pose handle.
  std::vector<NvAR_TrackingBBox> m_trackedBboxData;
  NvAR_TrackingBBoxes m_trackedBboxes;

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
  std::vector<NvAR_Point3f> m_meshVerticesCameraSpace;                    //!< Bound camera-space mesh vertex storage.
  std::vector<float> m_bindJointTransforms;                               //!< Bound bind transform storage.
  std::vector<float> m_poseJointTransforms;                               //!< Bound pose transform storage.
  std::vector<std::pair<std::uint32_t, std::uint32_t>> m_debugMeshEdges;  //!< Debug wireframe edges.
  std::vector<NvAR_Point2f> m_meshProjectedVertices;                      //!< Reusable projected vertex storage.
  std::vector<std::uint8_t> m_meshProjectionValid;                        //!< Per-vertex projection validity.

  // Output(Ready) value, polled via GetU32 after each NvAR_Run. 1 when a committed output is ready.
  uint32_t m_ready;

  unsigned int m_maxBoxesPerFrame;
  unsigned int m_numKeyPoints;
  std::uint32_t m_numMeshVertices;    //!< Number of vertices per body.
  std::uint32_t m_numMeshTriangles;   //!< Number of topology triangles.
  std::uint32_t m_numMeshJoints;      //!< Number of joints in the mesh skinning palette.
  std::uint32_t m_numMeshInfluences;  //!< Number of sparse influences per mesh vertex.
  unsigned int m_sdkMode;             //!< NVAR_3DBODYPOSE_MODE_2D or NVAR_3DBODYPOSE_MODE_3D

  // I/O
  TempFileRemover m_inVideoLink;  // Declared before m_vidIn so that the capture is closed before the link is removed
  cv::VideoCapture m_vidIn;
  cv::VideoWriter m_vidOut;
  std::vector<std::pair<std::string, std::string>> m_pendingRenames;  //!< {temporary ANSI name, requested UTF-8 name}
  cv::Mat m_imgIn;
  cv::Mat m_imgOut;
  std::ofstream m_jsonOutputStream;

  std::string m_inVideoFile;
  std::string m_inBboxFile;
  std::string m_outVideoFile;
  std::string m_outGlbFile;
  std::string m_outJsonFile;
  BodyPoseGlbExporter m_glbExporter;
  BodyPoseGlbExporterStats m_glbStats;

  unsigned int m_videoWidth;
  unsigned int m_videoHeight;
  double m_videoFps;
  float m_overlayFocalLength;

  unsigned int m_inputFrameCount;
  unsigned int m_outputFrameCount;

  // Pre-loaded tracking bboxes keyed by frame index.
  std::map<int, std::vector<NvAR_TrackingBBox>> m_inputBboxMap;

  // Source frames pending a committed output; drained by Output(Ready).
  std::deque<PendingBodyPoseFrame> m_frameCache;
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

//! Returns true when \p path ends in `.glb`, compared case-insensitively.
//! \param[in] path Path to inspect.
//! \return true when the path has a `.glb` suffix, otherwise false.
static bool HasGlbExtension(const std::string& path);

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
//! whose endpoints do not exceed the rendering confidence threshold and (when
//! \p bbox is non-null) edges whose endpoints fall outside the expanded bbox.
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

//! Checks whether `left * right` fits in `std::size_t`.
//!
//! \param left First factor.
//! \param right Second factor.
//! \param product Output product when multiplication succeeds.
//! \return true when the product is representable, false otherwise.
static bool CheckedMultiply(std::size_t left, std::size_t right, std::size_t* product);

//! Builds sorted unique undirected edges, enabling one OpenCV debug wireframe drawing call per body.
//!
//! \param triangle_indices Flattened triangle indices.
//! \param triangle_index_count Number of entries in \p triangle_indices.
//! \param num_vertices Number of vertices addressable by the topology.
//! \param edges Canonical unique output edges, replaced only on success.
//! \return NVCV_SUCCESS on success, or an NvCV error code for invalid topology.
static NvCV_Status BuildDebugMeshWireframeEdges(const std::uint32_t* triangle_indices, std::size_t triangle_index_count,
                                                std::size_t num_vertices,
                                                std::vector<std::pair<std::uint32_t, std::uint32_t>>* edges);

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

//! Validates resolved command-line flag combinations without modifying them.
//! \return Zero when the flags are valid, otherwise the corresponding CLI error code.
static int ValidateFlags();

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

static bool HasGlbExtension(const std::string& path) {
  if (path.size() < 4u) return false;
  std::string suffix = path.substr(path.size() - 4u);
  std::transform(suffix.begin(), suffix.end(), suffix.begin(),
                 [](unsigned char value) { return static_cast<char>(std::tolower(value)); });
  return suffix == ".glb";
}

static bool LoadTrackingBboxFile(const std::string& path, std::map<int, std::vector<NvAR_TrackingBBox>>* frame_bboxes,
                                 int* num_people) {
  if (frame_bboxes == nullptr || num_people == nullptr) return false;

#ifdef _WIN32
  std::ifstream input(Utf8ToWide(path.c_str()).c_str());  // path is UTF-8
#else
  std::ifstream input(path);
#endif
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
    if (conf[a] <= kKeypoint2DRenderConfidenceThreshold || conf[b] <= kKeypoint2DRenderConfidenceThreshold) return;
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
  if (projection == nullptr || !std::isfinite(point.x) || !std::isfinite(point.y) || !std::isfinite(point.z) ||
      !(point.z > 1.0e-6f) || !std::isfinite(focal_length) || !(focal_length > 0.0f) || width <= 0 || height <= 0) {
    return false;
  }
  const float cx = static_cast<float>(width) * 0.5f;
  const float cy = static_cast<float>(height) * 0.5f;
  projection->x = focal_length * (point.x / point.z) + cx;
  projection->y = focal_length * (point.y / point.z) + cy;
  return std::isfinite(projection->x) && std::isfinite(projection->y) && projection->x >= 0.0f &&
         projection->x < static_cast<float>(width) && projection->y >= 0.0f &&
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

static bool CheckedMultiply(std::size_t left, std::size_t right, std::size_t* product) {
  if (product == nullptr || (left != 0u && right > std::numeric_limits<std::size_t>::max() / left)) {
    return false;
  }
  *product = left * right;
  return true;
}

static NvCV_Status BuildDebugMeshWireframeEdges(const std::uint32_t* triangle_indices, std::size_t triangle_index_count,
                                                std::size_t num_vertices,
                                                std::vector<std::pair<std::uint32_t, std::uint32_t>>* edges) {
  if (triangle_indices == nullptr || edges == nullptr || num_vertices == 0u || triangle_index_count == 0u ||
      triangle_index_count % 3u != 0u) {
    return NVCV_ERR_PARAMETER;
  }

  std::vector<std::pair<std::uint32_t, std::uint32_t>> candidate;
  candidate.reserve(triangle_index_count);
  for (std::size_t triangle = 0u; triangle < triangle_index_count; triangle += 3u) {
    const std::uint32_t a = triangle_indices[triangle];
    const std::uint32_t b = triangle_indices[triangle + 1u];
    const std::uint32_t c = triangle_indices[triangle + 2u];
    if (a >= num_vertices || b >= num_vertices || c >= num_vertices) return NVCV_ERR_PARAMETER;
    const std::pair<std::uint32_t, std::uint32_t> triangle_edges[] = {
        {std::min(a, b), std::max(a, b)}, {std::min(b, c), std::max(b, c)}, {std::min(c, a), std::max(c, a)}};
    for (const auto& edge : triangle_edges) {
      if (edge.first != edge.second) candidate.push_back(edge);
    }
  }
  std::sort(candidate.begin(), candidate.end());
  candidate.erase(std::unique(candidate.begin(), candidate.end()), candidate.end());
  std::vector<std::pair<std::uint32_t, std::uint32_t>>(candidate).swap(*edges);
  return NVCV_SUCCESS;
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
      "  --cache_dir=<path>                model cache directory (default model_path/cache) [WoA only, e.g. RTX "
      "Spark]\n"
      "  --cache_mode=(0|1|2)              model cache mode: 0=Auto, 1=Disabled, 2=ForceRegenerate (default 0) [WoA "
      "only, e.g. RTX Spark]\n"
      "  --codec=<fourcc>                  FourCC for output video (default mp4v)\n"
      "  --focal_length=<float>            override focal length in pixels (default 0 = auto from frame diagonal)\n"
      "  --glb_freeze_bind_shape[=<bool>]  keep the first bind shape per continuous tracked-person lifetime\n"
      "  --help                            print this help\n"
      "  --in_file=<path>                  (required) input video file\n"
      "  --input_tracking_bboxes=<path>    (optional) per-frame tracked bbox file. If omitted,\n"
      "                                    BodyDetection SDK feature is used to produce tracked boxes.\n"
      "  --log=<path|stderr>               NvAR log destination (default stderr)\n"
      "  --log_level=<0|1|2|3>             NvAR log level FATAL|ERROR|WARNING|INFO (default 1)\n"
      "  --mesh_asset=<path>               optional canonical GLB source for immutable mesh metadata\n"
      "  --mode=(0|1)                      0 = 2D mode , 1 = 3D mode (default, paired 2D+3D)\n"
      "  --model_path=<path>               directory containing TRT models (defaults to env NVAR_MODEL_DIR)\n"
      "  --out_file=<path>                 output video file (default: bodyPose3DOutput.mp4)\n"
      "  --out_glb=<path>                  animated binary glTF output path (optional)\n"
      "  --out_json=<path>                 output JSONL path (optional)\n"
      "  --use_pinned_memory[=<bool>]      use NVCV_CPU_PINNED memory for input images (default false)\n"
      "  --view_mode=<uint>                overlay mask: 1=bboxes, 2=2D, 4=3D, 8=debug mesh wireframe "
      "(default 7)\n"
      "  --verbose[=(true|false)]          verbose stdout (default false)\n");
}

static int ParseMyArgs(int argc, char** argv) {
  int errs = 0;
  for (--argc, ++argv; argc--; ++argv) {
    bool help = false;
    const char* arg = *argv;
    if (arg[0] != '-') continue;
    if ((arg[1] == '-') &&                                                          //
        (GetFlagArgVal("cache_dir", arg, &FLAG_cacheDir) ||                         //
         GetFlagArgVal("cache_mode", arg, &FLAG_cacheMode) ||                       //
         GetFlagArgVal("codec", arg, &FLAG_codec) ||                                //
         GetFlagArgVal("focal_length", arg, &FLAG_focalLength) ||                   //
         GetFlagArgVal("glb_freeze_bind_shape", arg, &FLAG_glbFreezeBindShape) ||   //
         GetFlagArgVal("in", arg, &FLAG_inFile) ||                                  //
         GetFlagArgVal("in_file", arg, &FLAG_inFile) ||                             //
         GetFlagArgVal("input_tracking_bboxes", arg, &FLAG_inputTrackingBboxes) ||  //
         GetFlagArgVal("log", arg, &FLAG_log) ||                                    //
         GetFlagArgVal("log_level", arg, &FLAG_logLevel) ||                         //
         GetFlagArgVal("mesh_asset", arg, &FLAG_meshAsset) ||                       //
         GetFlagArgVal("mode", arg, &FLAG_mode) ||                                  //
         GetFlagArgVal("model_path", arg, &FLAG_modelPath) ||                       //
         GetFlagArgVal("out", arg, &FLAG_outFile) ||                                //
         GetFlagArgVal("out_file", arg, &FLAG_outFile) ||                           //
         GetFlagArgVal("out_glb", arg, &FLAG_outGlb) ||                             //
         GetFlagArgVal("out_json", arg, &FLAG_outJson) ||                           //
         GetFlagArgVal("use_pinned_memory", arg, &FLAG_usePinnedMemory) ||          //
         GetFlagArgVal("view_mode", arg, &FLAG_viewMode) ||                         //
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

static int ValidateFlags() {
  if (FLAG_inFile.empty() || FLAG_modelPath.empty()) {
    std::cout << "ERROR: --in_file and --model_path are required" << std::endl;
    return 100;
  }
  if (FLAG_mode != 0u && FLAG_mode != 1u) {
    std::cout << "ERROR: --mode=" << FLAG_mode << " not supported; valid: 0 = 2D mode, 1 = 3D mode" << std::endl;
    return 101;
  }
  if ((FLAG_viewMode & ~kOverlayAll) != 0u) {
    std::cout << "ERROR: --view_mode=" << FLAG_viewMode << " contains unsupported overlay bits" << std::endl;
    return 103;
  }
  if ((FLAG_viewMode & kOverlayDebugMesh) != 0u && FLAG_mode != 1u) {
    std::cout << "ERROR: debug mesh view mode requires --mode=1 quality 3D mode" << std::endl;
    return 104;
  }
  if (!FLAG_outGlb.empty() && !HasGlbExtension(FLAG_outGlb)) {
    std::cout << "ERROR: --out_glb must end in .glb" << std::endl;
    return 105;
  }
  if (!FLAG_outGlb.empty() && FLAG_mode != 1u) {
    std::cout << "ERROR: --out_glb requires --mode=1 quality 3D mode" << std::endl;
    return 106;
  }
  if (!FLAG_outGlb.empty() && (FLAG_viewMode & kOverlayDebugMesh) != 0u) {
    std::cout << "ERROR: --out_glb cannot be combined with debug mesh overlay bit 8" << std::endl;
    return 107;
  }
  if (!FLAG_meshAsset.empty() && FLAG_outGlb.empty() && (FLAG_viewMode & kOverlayDebugMesh) == 0u) {
    std::cout << "ERROR: --mesh_asset requires --out_glb or debug mesh overlay bit 8" << std::endl;
    return 108;
  }
  return 0;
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
      m_trackedBboxes({}),
      m_outputBboxes({}),
      m_ready(0u),
      m_maxBoxesPerFrame(0u),
      m_numKeyPoints(0u),
      m_numMeshVertices(0u),
      m_numMeshTriangles(0u),
      m_numMeshJoints(0u),
      m_numMeshInfluences(0u),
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

  // OpenCV takes ANSI names on Windows; use a name it can open if the UTF-8 name is not representable.
  const std::string native_file = Utf8ToAnsiPath(file.c_str(), &m_inVideoLink.name);
  if (native_file.empty() || !m_vidIn.open(native_file)) {
    std::cout << "ERROR: Unable to open video file: " << file << std::endl;
    BAIL(err, NVCV_ERR_READ);
  }
  m_videoWidth = static_cast<unsigned int>(m_vidIn.get(CV_CAP_PROP_FRAME_WIDTH));
  m_videoHeight = static_cast<unsigned int>(m_vidIn.get(CV_CAP_PROP_FRAME_HEIGHT));
  m_videoFps = m_vidIn.get(CV_CAP_PROP_FPS);
  if (m_videoWidth == 0u || m_videoHeight == 0u) BAIL(err, NVCV_ERR_PIXELFORMAT);
  if (!std::isfinite(m_videoFps) || m_videoFps <= 0.0) m_videoFps = 30.0;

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

NvCV_Status BodyPose3DApp::SetOutputGlb(const std::string& file) {
  m_outGlbFile = file;
  return NVCV_SUCCESS;
}

NvCV_Status BodyPose3DApp::SetOutputJson(const std::string& file) {
  m_outJsonFile = file;
#ifdef _WIN32
  m_jsonOutputStream.open(Utf8ToWide(m_outJsonFile.c_str()).c_str());  // m_outJsonFile is UTF-8
#else
  m_jsonOutputStream.open(m_outJsonFile);
#endif
  if (!m_jsonOutputStream.good()) {
    std::cout << "ERROR: Could not open JSON output file: " << m_outJsonFile << std::endl;
    return NVCV_ERR_WRITE;
  }
  return NVCV_SUCCESS;
}

NvCV_Status BodyPose3DApp::Init() {
  NvCV_Status err = NVCV_SUCCESS;
  const int codec_fourcc = StringToFourcc(FLAG_codec);
  const bool export_glb = !m_outGlbFile.empty();
  const bool needs_mesh = export_glb || (FLAG_viewMode & kOverlayDebugMesh) != 0u;
  std::size_t kp_capacity = 0u;
  std::size_t mesh_capacity = 0u;
  std::size_t mesh_transform_capacity = 0u;
  std::size_t expected_topology_count = 0u;
  std::size_t expected_influence_count = 0u;
  const std::uint32_t* triangle_indices = nullptr;
  const std::uint32_t* joint_parents = nullptr;
  const std::uint32_t* joint_indices = nullptr;
  const float* joint_weights = nullptr;
  std::int32_t triangle_index_count = 0;
  std::int32_t joint_parent_count = 0;
  std::int32_t joint_index_count = 0;
  std::int32_t joint_weight_count = 0;
  BodyPoseGlbExporterConfig glb_config;
  BodyPoseGlbExporterError glb_error = BodyPoseGlbExporterError::Success;
  BodyPoseGlbStaticAsset mesh_asset;
  BodyPoseGlbMeshAssetError mesh_asset_error = BodyPoseGlbMeshAssetError::Success;
  const bool use_mesh_asset = !FLAG_meshAsset.empty();
  NvCVImage* const input_image = FLAG_usePinnedMemory ? &m_InputImageCpu : &m_InputImageGpu;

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

  if (!FLAG_cacheDir.empty()) {
    err = NvAR_SetString(m_keypointHandle, NvAR_Parameter_Config(ModelCacheDir), FLAG_cacheDir.c_str());
    BAIL_IF_ERR(err);
  }

  err = NvAR_SetU32(m_keypointHandle, NvAR_Parameter_Config(ModelCacheMode), FLAG_cacheMode);
  BAIL_IF_ERR(err);

  err = NvAR_SetCudaStream(m_keypointHandle, NvAR_Parameter_Config(CUDAStream), m_cudaStream);
  BAIL_IF_ERR(err);

  err = NvAR_SetU32(m_keypointHandle, NvAR_Parameter_Config(Mode), m_sdkMode);
  BAIL_IF_ERR(err);

  if (needs_mesh) {
    if (use_mesh_asset) {
      mesh_asset_error = LoadBodyPoseGlbStaticAsset(FLAG_meshAsset, &mesh_asset);
      if (mesh_asset_error != BodyPoseGlbMeshAssetError::Success) {
        std::cout << "ERROR: Unable to load canonical mesh asset: " << BodyPoseGlbMeshAssetErrorString(mesh_asset_error)
                  << std::endl;
        BAIL(err, NVCV_ERR_PARAMETER);
      }
    }
    const std::uint32_t mesh_output_mode =
        export_glb ? NVAR_3DBODYPOSE_MESH_OUTPUT_FORMAT_BIND_POSE_VERTICES | NVAR_3DBODYPOSE_MESH_OUTPUT_CAMERA_SPACE
                   : NVAR_3DBODYPOSE_MESH_OUTPUT_FORMAT_POSED_VERTICES | NVAR_3DBODYPOSE_MESH_OUTPUT_CAMERA_SPACE;
    err = NvAR_SetU32(m_keypointHandle, NvAR_Parameter_Config(MeshOutputMode), mesh_output_mode);
    BAIL_IF_ERR(err);
    err = NvAR_GetU32(m_keypointHandle, NvAR_Parameter_Config(NumMeshVertices), &m_numMeshVertices);
    BAIL_IF_ERR(err);
    err = NvAR_GetU32(m_keypointHandle, NvAR_Parameter_Config(NumMeshTriangles), &m_numMeshTriangles);
    BAIL_IF_ERR(err);
    if (use_mesh_asset) {
      err = NvAR_GetU32(m_keypointHandle, NvAR_Parameter_Config(NumMeshSkinningJoints), &m_numMeshJoints);
      BAIL_IF_ERR(err);
      err = NvAR_GetU32(m_keypointHandle, NvAR_Parameter_Config(NumMeshSkinningInfluences), &m_numMeshInfluences);
      BAIL_IF_ERR(err);
      if (m_numMeshVertices != mesh_asset.mesh.vertex_count || m_numMeshTriangles != mesh_asset.mesh.triangle_count ||
          m_numMeshJoints != mesh_asset.mesh.joint_count ||
          m_numMeshInfluences != mesh_asset.mesh.influences_per_vertex) {
        std::cout << "ERROR: Canonical mesh asset dimensions do not match the loaded feature" << std::endl;
        BAIL(err, NVCV_ERR_PARAMETER);
      }
      triangle_indices = mesh_asset.mesh.triangle_indices.data();
      triangle_index_count = static_cast<std::int32_t>(mesh_asset.mesh.triangle_indices.size());
    } else {
      err = NvAR_GetU32Array(m_keypointHandle, NvAR_Parameter_Config(MeshTriangleIndices), &triangle_indices,
                             &triangle_index_count);
      BAIL_IF_ERR(err);
    }
    if (m_numMeshVertices == 0u || m_numMeshTriangles == 0u || triangle_indices == nullptr ||
        triangle_index_count <= 0 ||
        !CheckedMultiply(static_cast<std::size_t>(m_numMeshTriangles), 3u, &expected_topology_count) ||
        expected_topology_count != static_cast<std::size_t>(triangle_index_count)) {
      BAIL(err, NVCV_ERR_PARAMETER);
    }
    if ((FLAG_viewMode & kOverlayDebugMesh) != 0u) {
      err = BuildDebugMeshWireframeEdges(triangle_indices, static_cast<std::size_t>(triangle_index_count),
                                         static_cast<std::size_t>(m_numMeshVertices), &m_debugMeshEdges);
      BAIL_IF_ERR(err);
    }

    if (export_glb) {
      if (use_mesh_asset) {
        joint_parents = mesh_asset.mesh.joint_parents.data();
        joint_parent_count = static_cast<std::int32_t>(mesh_asset.mesh.joint_parents.size());
        joint_indices = mesh_asset.mesh.joint_indices.data();
        joint_index_count = static_cast<std::int32_t>(mesh_asset.mesh.joint_indices.size());
        joint_weights = mesh_asset.mesh.joint_weights.data();
        joint_weight_count = static_cast<std::int32_t>(mesh_asset.mesh.joint_weights.size());
      } else {
        err = NvAR_GetU32(m_keypointHandle, NvAR_Parameter_Config(NumMeshSkinningJoints), &m_numMeshJoints);
        BAIL_IF_ERR(err);
        err = NvAR_GetU32(m_keypointHandle, NvAR_Parameter_Config(NumMeshSkinningInfluences), &m_numMeshInfluences);
        BAIL_IF_ERR(err);
        err = NvAR_GetU32Array(m_keypointHandle, NvAR_Parameter_Config(MeshSkinningJointParents), &joint_parents,
                               &joint_parent_count);
        BAIL_IF_ERR(err);
        err = NvAR_GetU32Array(m_keypointHandle, NvAR_Parameter_Config(MeshSkinningJointIndices), &joint_indices,
                               &joint_index_count);
        BAIL_IF_ERR(err);
        err = NvAR_GetF32Array(m_keypointHandle, NvAR_Parameter_Config(MeshSkinningJointWeights), &joint_weights,
                               &joint_weight_count);
        BAIL_IF_ERR(err);
      }
      if (m_numMeshJoints == 0u || m_numMeshInfluences == 0u || joint_parents == nullptr || joint_indices == nullptr ||
          joint_weights == nullptr || joint_parent_count < 0 || joint_index_count < 0 || joint_weight_count < 0 ||
          static_cast<std::size_t>(joint_parent_count) != m_numMeshJoints ||
          !CheckedMultiply(static_cast<std::size_t>(m_numMeshVertices), static_cast<std::size_t>(m_numMeshInfluences),
                           &expected_influence_count) ||
          static_cast<std::size_t>(joint_index_count) != expected_influence_count ||
          static_cast<std::size_t>(joint_weight_count) != expected_influence_count) {
        BAIL(err, NVCV_ERR_PARAMETER);
      }
    }
  }

  err = NvAR_Load(m_keypointHandle);
  BAIL_IF_ERR(err);

  err = NvAR_GetU32(m_keypointHandle, NvAR_Parameter_Config(NumKeyPoints), &m_numKeyPoints);
  BAIL_IF_ERR(err);

  err = NvAR_GetU32(m_keypointHandle, NvAR_Parameter_Config(MaxBoxesPerFrame), &m_maxBoxesPerFrame);
  BAIL_IF_ERR(err);

  if (m_bodyDetectionHandle == nullptr) {
    for (const auto& frame : m_inputBboxMap) {
      if (frame.second.size() > m_maxBoxesPerFrame) {
        std::cout << "ERROR: External tracked boxes contain " << frame.second.size() << " boxes for frame "
                  << frame.first << ", but BodyPose supports at most " << m_maxBoxesPerFrame << " boxes per frame"
                  << std::endl;
        BAIL(err, NVCV_ERR_PARAMETER);
      }
    }
  }

  kp_capacity = static_cast<std::size_t>(m_maxBoxesPerFrame) * static_cast<std::size_t>(m_numKeyPoints);
  if (needs_mesh) {
    if (!CheckedMultiply(static_cast<std::size_t>(m_maxBoxesPerFrame), static_cast<std::size_t>(m_numMeshVertices),
                         &mesh_capacity)) {
      BAIL(err, NVCV_ERR_PARAMETER);
    }
    if (export_glb && (!CheckedMultiply(static_cast<std::size_t>(m_maxBoxesPerFrame),
                                        static_cast<std::size_t>(m_numMeshJoints), &mesh_transform_capacity) ||
                       !CheckedMultiply(mesh_transform_capacity, 16u, &mesh_transform_capacity) ||
                       mesh_transform_capacity > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max()))) {
      BAIL(err, NVCV_ERR_PARAMETER);
    }
  }

  if (FLAG_usePinnedMemory) {
    // m_imgIn wraps the pinned buffer so VideoCapture::read decodes directly into the SDK input.
    err = NvCVImage_Alloc(&m_InputImageCpu, m_videoWidth, m_videoHeight, NVCV_BGR, NVCV_U8, NVCV_CHUNKY,
                          NVCV_CPU_PINNED, 1);
    BAIL_IF_ERR(err);
    CVWrapperForNvCVImage(&m_InputImageCpu, &m_imgIn);
  } else {
    err = NvCVImage_Alloc(&m_InputImageGpu, m_videoWidth, m_videoHeight, NVCV_BGR, NVCV_U8, NVCV_CHUNKY, NVCV_GPU, 1);
    BAIL_IF_ERR(err);
  }

  err = NvAR_SetObject(m_keypointHandle, NvAR_Parameter_Input(Image), input_image, sizeof(NvCVImage));
  BAIL_IF_ERR(err);

  // Allocate input + output buffers.
  m_trackedBboxData.assign(m_maxBoxesPerFrame, NvAR_TrackingBBox{{0.f, 0.f, 0.f, 0.f}, 0u});
  m_trackedBboxes.boxes = m_trackedBboxData.data();
  m_trackedBboxes.max_boxes = static_cast<uint8_t>(m_trackedBboxData.size());
  m_trackedBboxes.num_boxes = 0u;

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
  if (needs_mesh) {
    m_meshVerticesCameraSpace.assign(mesh_capacity, NvAR_Point3f{0.f, 0.f, 0.f});
  }
  if ((FLAG_viewMode & kOverlayDebugMesh) != 0u) {
    m_meshProjectedVertices.assign(m_numMeshVertices, NvAR_Point2f{0.f, 0.f});
    m_meshProjectionValid.assign(m_numMeshVertices, 0u);
  }
  if (export_glb) {
    m_bindJointTransforms.assign(mesh_transform_capacity, 0.0f);
    m_poseJointTransforms.assign(mesh_transform_capacity, 0.0f);
  }

  err = NvAR_SetObject(m_keypointHandle, NvAR_Parameter_Input(TrackingBoundingBoxes), &m_trackedBboxes,
                       sizeof(NvAR_TrackingBBoxes));
  BAIL_IF_ERR(err);

  err = NvAR_SetObject(m_keypointHandle, NvAR_Parameter_Output(TrackingBoundingBoxes), &m_outputBboxes,
                       sizeof(NvAR_TrackingBBoxes));
  BAIL_IF_ERR(err);

  // Detection driven mode
  if (m_bodyDetectionHandle != nullptr) {
    err = NvAR_SetString(m_bodyDetectionHandle, NvAR_Parameter_Config(ModelDir), FLAG_modelPath.c_str());
    BAIL_IF_ERR(err);
    if (!FLAG_cacheDir.empty()) {
      err = NvAR_SetString(m_bodyDetectionHandle, NvAR_Parameter_Config(ModelCacheDir), FLAG_cacheDir.c_str());
      BAIL_IF_ERR(err);
    }
    err = NvAR_SetU32(m_bodyDetectionHandle, NvAR_Parameter_Config(ModelCacheMode), FLAG_cacheMode);
    BAIL_IF_ERR(err);
    err = NvAR_SetCudaStream(m_bodyDetectionHandle, NvAR_Parameter_Config(CUDAStream), m_cudaStream);
    BAIL_IF_ERR(err);
    err = NvAR_SetU32(m_bodyDetectionHandle, NvAR_Parameter_Config(Temporal), 0U);
    BAIL_IF_ERR(err);
    err = NvAR_SetU32(m_bodyDetectionHandle, NvAR_Parameter_Config(TrackingEnabled), 1U);
    BAIL_IF_ERR(err);
    err = NvAR_SetF64(m_bodyDetectionHandle, NvAR_Parameter_Config(FrameRate), m_videoFps);
    BAIL_IF_ERR(err);
    err = NvAR_Load(m_bodyDetectionHandle);
    BAIL_IF_ERR(err);

    err = NvAR_SetObject(m_bodyDetectionHandle, NvAR_Parameter_Input(Image), input_image, sizeof(NvCVImage));
    BAIL_IF_ERR(err);
    err = NvAR_SetObject(m_bodyDetectionHandle, NvAR_Parameter_Output(TrackingBoundingBoxes), &m_trackedBboxes,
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

    if (needs_mesh) {
      err = NvAR_SetObject(m_keypointHandle, NvAR_Parameter_Output(MeshVertices), m_meshVerticesCameraSpace.data(),
                           sizeof(NvAR_Point3f));
      BAIL_IF_ERR(err);
    }
    if (export_glb) {
      err = NvAR_SetF32Array(m_keypointHandle, NvAR_Parameter_Output(BindJointTransforms), m_bindJointTransforms.data(),
                             static_cast<std::int32_t>(mesh_transform_capacity));
      BAIL_IF_ERR(err);
      err = NvAR_SetF32Array(m_keypointHandle, NvAR_Parameter_Output(PoseJointTransforms), m_poseJointTransforms.data(),
                             static_cast<std::int32_t>(mesh_transform_capacity));
      BAIL_IF_ERR(err);
    }
  }

  if (FLAG_focalLength > 0.0) {
    err = NvAR_SetF32(m_keypointHandle, NvAR_Parameter_Input(FocalLength), static_cast<float>(FLAG_focalLength));
    BAIL_IF_ERR(err);
  }
  m_overlayFocalLength =
      ResolveOverlayFocalLength(FLAG_focalLength, static_cast<int>(m_videoWidth), static_cast<int>(m_videoHeight));

  if (export_glb) {
    glb_config.output_path = m_outGlbFile;
    glb_config.frames_per_second = m_videoFps;
    glb_config.image_width = m_videoWidth;
    glb_config.image_height = m_videoHeight;
    glb_config.focal_length_pixels = m_overlayFocalLength;
    glb_config.freeze_bind_shape = FLAG_glbFreezeBindShape;
    if (use_mesh_asset) {
      glb_config.mesh = mesh_asset.mesh;
    } else {
      glb_config.mesh.vertex_count = m_numMeshVertices;
      glb_config.mesh.triangle_count = m_numMeshTriangles;
      glb_config.mesh.joint_count = m_numMeshJoints;
      glb_config.mesh.influences_per_vertex = m_numMeshInfluences;
      glb_config.mesh.triangle_indices.assign(triangle_indices, triangle_indices + triangle_index_count);
      glb_config.mesh.joint_parents.assign(joint_parents, joint_parents + joint_parent_count);
      glb_config.mesh.joint_indices.assign(joint_indices, joint_indices + joint_index_count);
      glb_config.mesh.joint_weights.assign(joint_weights, joint_weights + joint_weight_count);
    }
    glb_error = m_glbExporter.Initialize(glb_config);
    if (glb_error != BodyPoseGlbExporterError::Success) {
      std::cout << "ERROR: Unable to initialize GLB export: " << BodyPoseGlbExporterErrorString(glb_error) << std::endl;
      BAIL(err, NVCV_ERR_PARAMETER);
    }
  }

  if (!m_outVideoFile.empty()) {
    // OpenCV takes ANSI names on Windows: a name that cannot be expressed in the system code page is written under an
    // ASCII temporary name, and renamed in Stop() once the video is closed.
    bool needs_rename = false;
    const std::string native_out = Utf8ToAnsiWritePath(m_outVideoFile.c_str(), &needs_rename);
    if (native_out.empty() ||
        !m_vidOut.open(native_out, codec_fourcc, m_videoFps, cv::Size(m_videoWidth, m_videoHeight))) {
      std::cout << "ERROR: Unable to open output video file: " << m_outVideoFile << std::endl;
      BAIL(err, NVCV_ERR_WRITE);
    }
    if (needs_rename) m_pendingRenames.emplace_back(native_out, m_outVideoFile);
  }

bail:
  return err;
}

NvCV_Status BodyPose3DApp::Run() {
  NvCV_Status err = NVCV_SUCCESS;
  bool is_flushing = false;
  BodyPoseGlbExporterError glb_error = BodyPoseGlbExporterError::Success;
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
      m_frameCache.push_back({m_inputFrameCount, m_imgIn.clone()});

      if (FLAG_usePinnedMemory) {
        if (m_imgIn.data != m_InputImageCpu.pixels) {
          std::cout << "ERROR: Decoded frame does not match the pinned input buffer" << std::endl;
          BAIL(err, NVCV_ERR_MISMATCH);
        }
      } else {
        // Transfer the source frame to GPU.
        (void)NVWrapperForCVMat(&m_imgIn, &m_InputImageCpu);
        err = NvCVImage_Transfer(&m_InputImageCpu, &m_InputImageGpu, 1.0f, m_cudaStream, &m_tmpImage);
        BAIL_IF_ERR(err);
      }

      // Populate m_trackedBboxes either from file or from detection handle.
      if (m_bodyDetectionHandle != nullptr) {
        NvCV_Status det_err = NvAR_Run(m_bodyDetectionHandle);
        if (det_err != NVCV_SUCCESS) BAIL(err, det_err);
        if (FLAG_verbose) {
          std::cout << "Detection frame " << m_inputFrameCount
                    << ": tracked=" << static_cast<unsigned int>(m_trackedBboxes.num_boxes) << std::endl;
        }
      } else {
        auto it = m_inputBboxMap.find(static_cast<int>(m_inputFrameCount));
        if (it != m_inputBboxMap.end()) {
          const std::size_t n = std::min<std::size_t>(it->second.size(), m_trackedBboxes.max_boxes);
          for (std::size_t i = 0; i < n; ++i) m_trackedBboxData[i] = it->second[i];
          m_trackedBboxes.num_boxes = static_cast<uint8_t>(n);
        } else {
          m_trackedBboxes.num_boxes = 0u;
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
    if (output_ready && m_frameCache.empty() && !m_outGlbFile.empty()) {
      std::cout << "ERROR: GLB export received a ready output without a pending source frame" << std::endl;
      BAIL(err, NVCV_ERR_GENERAL);
    }
    if (output_ready && !m_frameCache.empty()) {
      const std::uint64_t source_frame_id = m_frameCache.front().source_frame_id;
      m_imgOut = m_frameCache.front().image.clone();
      m_frameCache.pop_front();

      const unsigned int num_people = m_outputBboxes.num_boxes;
      if (!m_outGlbFile.empty()) {
        std::uint32_t num_bodies = 0u;
        err = NvAR_GetU32(m_keypointHandle, NvAR_Parameter_Output(NumBodies), &num_bodies);
        BAIL_IF_ERR(err);
        if (num_bodies != num_people || num_bodies > m_maxBoxesPerFrame) {
          std::cout << "ERROR: Mesh body count does not match the delayed tracking-box output" << std::endl;
          BAIL(err, NVCV_ERR_GENERAL);
        }
        BodyPoseGlbFrameData glb_frame;
        glb_frame.source_frame_id = source_frame_id;
        glb_frame.tracking_ids.reserve(num_bodies);
        for (std::size_t body = 0u; body < num_bodies; ++body) {
          glb_frame.tracking_ids.push_back(m_outputBboxes.boxes[body].tracking_id);
        }
        glb_frame.bind_vertices = reinterpret_cast<const float*>(m_meshVerticesCameraSpace.data());
        glb_frame.bind_vertex_float_count =
            static_cast<std::size_t>(num_bodies) * static_cast<std::size_t>(m_numMeshVertices) * 3u;
        glb_frame.bind_joint_transforms = m_bindJointTransforms.data();
        glb_frame.bind_transform_float_count =
            static_cast<std::size_t>(num_bodies) * static_cast<std::size_t>(m_numMeshJoints) * 16u;
        glb_frame.pose_joint_transforms = m_poseJointTransforms.data();
        glb_frame.pose_transform_float_count = glb_frame.bind_transform_float_count;
        static_assert(sizeof(NvAR_Point3f) == 3u * sizeof(float), "NvAR_Point3f must contain three packed floats");
        glb_error = m_glbExporter.AppendFrame(glb_frame);
        if (glb_error != BodyPoseGlbExporterError::Success) {
          std::cout << "ERROR: Unable to capture GLB frame: " << BodyPoseGlbExporterErrorString(glb_error) << std::endl;
          BAIL(err, NVCV_ERR_GENERAL);
        }
      }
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

  if (!m_outGlbFile.empty()) {
    glb_error = m_glbExporter.Finalize(&m_glbStats);
    if (glb_error != BodyPoseGlbExporterError::Success) {
      std::cout << "ERROR: Unable to finalize GLB export: " << BodyPoseGlbExporterErrorString(glb_error) << std::endl;
      BAIL(err, NVCV_ERR_WRITE);
    }
  }

  std::cout << "Processing complete!" << std::endl;
  std::cout << "Input frames: " << m_inputFrameCount << ", committed outputs: " << m_outputFrameCount << std::endl;
  if (!m_outVideoFile.empty()) std::cout << "Output video: " << m_outVideoFile << std::endl;
  if (!m_outJsonFile.empty()) std::cout << "Output JSON:  " << m_outJsonFile << std::endl;
  if (!m_outGlbFile.empty()) {
    std::cout << "Output GLB:   " << m_outGlbFile << std::endl;
    if (FLAG_verbose) {
      std::cout << "GLB export: " << m_glbStats.track_count << " tracks, " << m_glbStats.segment_count << " segments, "
                << m_glbStats.animated_body_frame_count << " animated body frames, " << m_glbStats.output_byte_count
                << " bytes, capture " << m_glbStats.capture_milliseconds << " ms, finalize "
                << m_glbStats.finalization_milliseconds << " ms" << std::endl;
    }
  }

bail:
  if (err != NVCV_SUCCESS) m_glbExporter.Abort();
  return err;
}

NvCV_Status BodyPose3DApp::Stop() {
  m_glbExporter.Abort();
  if (m_vidOut.isOpened()) m_vidOut.release();
  if (m_vidIn.isOpened()) m_vidIn.release();
  if (m_jsonOutputStream.is_open()) m_jsonOutputStream.close();

  // The video is closed now, so one written under a temporary name can get its requested name.
  NvCV_Status rename_err = NVCV_SUCCESS;
  for (const auto& names : m_pendingRenames) {
    if (!AnsiRenameToUtf8(names.first.c_str(), names.second.c_str())) {
      // Keep the written video under its temporary name rather than delete the only copy.
      std::cout << "ERROR: Unable to rename \"" << names.first << "\" to \"" << names.second
                << "\"; the output is left in \"" << names.first << "\"" << std::endl;
      rename_err = NVCV_ERR_WRITE;
    }
  }
  m_pendingRenames.clear();

  m_imgIn.release();
  NvCVImage_Dealloc(&m_InputImageCpu);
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

  return rename_err;
}

void BodyPose3DApp::DrawOverlay(cv::Mat& dst, unsigned int num_people, unsigned int output_frame_id) {
  const bool draw_bboxes = (FLAG_viewMode & kOverlayBboxes) != 0u;
  const bool draw_2d = (FLAG_viewMode & kOverlay2DKeypoints) != 0u;
  const bool draw_3d = m_sdkMode == NVAR_3DBODYPOSE_MODE_3D && (FLAG_viewMode & kOverlay3DJoints) != 0u;

  const int num_kp = static_cast<int>(m_numKeyPoints);

  // Draw the debug mesh first so skeletons and other overlays remain visible above the wireframe.
  if ((FLAG_viewMode & kOverlayDebugMesh) != 0u) {
    for (unsigned int body = 0u; body < num_people; ++body) {
      const std::size_t base = static_cast<std::size_t>(body) * static_cast<std::size_t>(m_numMeshVertices);
      const cv::Scalar color = ColorForTrackId(m_outputBboxData[body].tracking_id);
      for (std::size_t vertex = 0u; vertex < static_cast<std::size_t>(m_numMeshVertices); ++vertex) {
        m_meshProjectionValid[vertex] = ProjectJoint3D(m_meshVerticesCameraSpace[base + vertex], m_overlayFocalLength,
                                                       dst.cols, dst.rows, &m_meshProjectedVertices[vertex])
                                            ? 1u
                                            : 0u;
      }
      std::vector<cv::Point> line_points;
      line_points.reserve(m_debugMeshEdges.size() * 2u);
      for (const auto& edge : m_debugMeshEdges) {
        if (m_meshProjectionValid[edge.first] == 0u || m_meshProjectionValid[edge.second] == 0u) continue;
        const NvAR_Point2f& first = m_meshProjectedVertices[edge.first];
        const NvAR_Point2f& second = m_meshProjectedVertices[edge.second];
        line_points.emplace_back(lround(first.x), lround(first.y));
        line_points.emplace_back(lround(second.x), lround(second.y));
      }
      if (!line_points.empty()) {
        const std::size_t line_count = line_points.size() / 2u;
        std::vector<const cv::Point*> line_starts(line_count);
        std::vector<int> line_lengths(line_count, 2);
        for (std::size_t line = 0u; line < line_count; ++line) {
          line_starts[line] = line_points.data() + line * 2u;
        }
        cv::polylines(dst, line_starts.data(), line_lengths.data(), static_cast<int>(line_count), false, color, 1);
      }
    }
  }

  cv::putText(dst, "Frame: " + std::to_string(output_frame_id), cv::Point(18, 32), cv::FONT_HERSHEY_SIMPLEX, 0.6,
              cv::Scalar(255, 255, 255), 2);

  for (unsigned int i = 0; i < num_people; ++i) {
    const NvAR_TrackingBBox& tb = m_outputBboxData[i];
    const NvAR_Rect& bb = tb.bbox;
    const cv::Scalar color = ColorForTrackId(tb.tracking_id);

    if (draw_bboxes) {
      cv::rectangle(dst, cv::Point(lround(bb.x), lround(bb.y)),
                    cv::Point(lround(bb.x + bb.width), lround(bb.y + bb.height)), color, 2);
      cv::putText(dst, "ID: " + std::to_string(tb.tracking_id),
                  cv::Point(lround(bb.x), std::max<long>(lround(bb.y) - 8, 12)), cv::FONT_HERSHEY_SIMPLEX, 0.5, color,
                  2);
    }

    if (draw_2d) {
      const NvAR_Point2f* kpts = m_keypoints.data() + i * num_kp;
      const float* conf = m_keypointsConfidence.data() + i * num_kp;
      for (int j = 0; j < num_kp; ++j) {
        if (conf[j] <= kKeypoint2DRenderConfidenceThreshold) continue;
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

static int SamplesMain(int argc, char** argv) {
  NvCV_Status err = NVCV_SUCCESS;
  NvCV_Status stop_err;
  int return_code = 0;
  bool stop_required = false;
  BodyPose3DApp app;

  const int parse_errs = ParseMyArgs(argc, argv);
  if (parse_errs == HELP_REQUESTED) goto bail;
  if (parse_errs != 0) {
    Usage();
    return_code = parse_errs;
    goto bail;
  }

  if (FLAG_modelPath.empty()) {
    const char* env = std::getenv("NVAR_MODEL_DIR");
    if (env != nullptr) FLAG_modelPath = env;
  }

  return_code = ValidateFlags();
  if (return_code != 0) {
    if (return_code == 100) Usage();
    goto bail;
  }

  if (FLAG_outFile.empty()) FLAG_outFile = "bodyPose3DOutput.mp4";

  err = NvAR_ConfigureLogger(FLAG_logLevel, FLAG_log.c_str(), nullptr, nullptr);
  if (err != NVCV_SUCCESS) {
    std::cout << "ERROR: NvAR_ConfigureLogger failed: " << NvCV_GetErrorStringFromCode(err) << std::endl;
    return_code = static_cast<int>(err);
    goto bail;
  }

  if (FLAG_verbose) {
    std::cout << "Input video:   " << FLAG_inFile << std::endl;
    if (!FLAG_inputTrackingBboxes.empty()) {
      std::cout << "Input bboxes:  " << FLAG_inputTrackingBboxes << " (file-driven)" << std::endl;
    } else {
      std::cout << "Input bboxes:  <in-app BodyDetection>" << std::endl;
    }
    std::cout << "Output video:  " << FLAG_outFile << std::endl;
    if (!FLAG_outGlb.empty()) std::cout << "Output GLB:    " << FLAG_outGlb << std::endl;
    if (!FLAG_outGlb.empty()) {
      std::cout << "GLB bind shape: " << (FLAG_glbFreezeBindShape ? "first per track lifetime" : "per chunk")
                << std::endl;
    }
    if (!FLAG_outJson.empty()) std::cout << "Output JSON:   " << FLAG_outJson << std::endl;
    std::cout << "Model path:    " << FLAG_modelPath << std::endl;
    std::cout << "Mode:          " << (FLAG_mode == 0u ? "2D mode" : "3D mode") << std::endl;
    std::cout << "View mode:     " << FLAG_viewMode << std::endl;
  }

  stop_required = true;
  err = app.SetInputVideo(FLAG_inFile);
  BAIL_IF_ERR(err);
  if (!FLAG_inputTrackingBboxes.empty()) {
    err = app.SetInputTrackingBboxes(FLAG_inputTrackingBboxes);
    BAIL_IF_ERR(err);
  }
  err = app.SetOutputVideo(FLAG_outFile);
  BAIL_IF_ERR(err);
  if (!FLAG_outGlb.empty()) {
    err = app.SetOutputGlb(FLAG_outGlb);
    BAIL_IF_ERR(err);
  }
  if (!FLAG_outJson.empty()) {
    err = app.SetOutputJson(FLAG_outJson);
    BAIL_IF_ERR(err);
  }

  err = app.Init();
  BAIL_IF_ERR(err);
  err = app.Run();
  BAIL_IF_ERR(err);

bail:
  if (stop_required) {
    stop_err = app.Stop();
    if (err == NVCV_SUCCESS) err = stop_err;
  }
  if (stop_required && err != NVCV_SUCCESS) {
    std::cout << "ERROR: " << NvCV_GetErrorStringFromCode(err) << std::endl;
  }
  if (return_code == 0 && err != NVCV_SUCCESS) return_code = static_cast<int>(err);
  return return_code;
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
