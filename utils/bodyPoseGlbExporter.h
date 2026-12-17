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

#ifndef UTILS_BODYPOSEGLBEXPORTER_H_
#define UTILS_BODYPOSEGLBEXPORTER_H_

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "bodyPoseGlbMeshAsset.h"

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
/// Types                                                                                                            ///
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

//! Result code returned by GLB exporter operations.
enum class BodyPoseGlbExporterError : std::uint32_t {
  Success = 0u,               //!< Operation completed successfully.
  InvalidOutputPath = 1u,     //!< Output path is not a `.glb` path.
  InvalidConfiguration = 2u,  //!< Camera or timing configuration is invalid.
  InvalidMeshMetadata = 3u,   //!< Mesh topology or skin metadata is invalid.
  InvalidState = 4u,          //!< Operation is not valid in the current exporter state.
  NonMonotonicFrame = 5u,     //!< Source frame IDs are not strictly increasing.
  InvalidTimestamp = 6u,      //!< Frame IDs cannot be represented as strictly increasing float32 times.
  InvalidFrameData = 7u,      //!< Ready-frame extents or values are invalid.
  DuplicateTrackingId = 8u,   //!< A ready frame contains a repeated tracking ID.
  InvalidTransform = 9u,      //!< A bind or pose transform is invalid.
  InvalidAnimation = 10u,     //!< Generated animation samples are invalid.
  SizeOverflow = 11u,         //!< GLB layout or container size is not representable.
  FileIo = 12u,               //!< Temporary or final GLB file I/O failed.
  OutOfMemory = 13u,          //!< Memory allocation failed.
  InternalError = 14u,        //!< An unexpected exporter failure occurred.
};

//! Returns a user-facing description for an exporter result code.
//! \param[in]     error Exporter result code.
//! \return Static error description.
const char* BodyPoseGlbExporterErrorString(BodyPoseGlbExporterError error) noexcept;

//! Initialization parameters for one animated GLB file.
struct BodyPoseGlbExporterConfig {
  std::string output_path;           //!< UTF-8 final `.glb` output path.
  BodyPoseGlbMeshMetadata mesh;      //!< Mesh topology and skin metadata.
  double frames_per_second = 0.0;    //!< Resolved source-video frame rate.
  std::uint32_t image_width = 0u;    //!< Source image width in pixels.
  std::uint32_t image_height = 0u;   //!< Source image height in pixels.
  double focal_length_pixels = 0.0;  //!< Camera focal length in pixels.
  bool freeze_bind_shape = false;    //!< Keep the first bind shape for each continuous tracked-person lifetime.
};

//! One complete delayed SDK output frame supplied to the exporter.
struct BodyPoseGlbFrameData {
  std::uint64_t source_frame_id = 0u;            //!< Source frame paired with this ready output.
  std::vector<std::uint32_t> tracking_ids;       //!< Tracking IDs in SDK body-row order.
  const float* bind_vertices = nullptr;          //!< `[body][vertex][xyz]` camera-space bind vertices.
  std::size_t bind_vertex_float_count = 0u;      //!< Number of floats available through `bind_vertices`.
  const float* bind_joint_transforms = nullptr;  //!< `[body][joint][4][4]` row-major bind transforms.
  std::size_t bind_transform_float_count = 0u;   //!< Number of floats available through bind transforms.
  const float* pose_joint_transforms = nullptr;  //!< `[body][joint][4][4]` row-major pose transforms.
  std::size_t pose_transform_float_count = 0u;   //!< Number of floats available through pose transforms.
};

//! Export counters reported after successful finalization.
struct BodyPoseGlbExporterStats {
  std::uint64_t ready_frame_count = 0u;          //!< Number of appended ready output frames.
  std::uint64_t animated_body_frame_count = 0u;  //!< Number of body rows captured across ready frames.
  std::uint32_t track_count = 0u;                //!< Number of distinct tracking IDs.
  std::uint32_t segment_count = 0u;              //!< Number of fixed-bind track segments.
  std::uint64_t output_byte_count = 0u;          //!< Final GLB size in bytes.
  double capture_milliseconds = 0.0;             //!< Time spent validating and capturing ready outputs.
  double finalization_milliseconds = 0.0;        //!< Time spent assembling and writing the GLB.
};

//! Accumulates delayed 3D Body Pose outputs and writes a self-contained animated GLB 2.0 file.
class BodyPoseGlbExporter {
 public:
  BodyPoseGlbExporter();   //!< Creates an uninitialized exporter.
  ~BodyPoseGlbExporter();  //!< Discards any retained in-memory export state.

  BodyPoseGlbExporter(const BodyPoseGlbExporter&) = delete;             //!< Exporters cannot be copied.
  BodyPoseGlbExporter& operator=(const BodyPoseGlbExporter&) = delete;  //!< Exporters cannot be copy-assigned.

  //! Initializes an empty export and copies all static metadata.
  //! \param[in]     config Output, camera, topology, and skin configuration.
  //! \return Exporter result code.
  BodyPoseGlbExporterError Initialize(const BodyPoseGlbExporterConfig& config);

  //! Transactionally validates and captures one complete delayed ready output.
  //! \param[in]     frame Ready output and its paired source frame ID.
  //! \return Exporter result code.
  BodyPoseGlbExporterError AppendFrame(const BodyPoseGlbFrameData& frame);

  //! Validates animation timelines and writes the final GLB through an adjacent temporary file.
  //! \param[out]    stats Export counters and timings populated on success.
  //! \return Exporter result code.
  BodyPoseGlbExporterError Finalize(BodyPoseGlbExporterStats* stats);

  //! Abandons the current in-memory export state.
  void Abort() noexcept;

 private:
  struct Impl;
  std::unique_ptr<Impl> m_impl;
};

#endif  // UTILS_BODYPOSEGLBEXPORTER_H_
