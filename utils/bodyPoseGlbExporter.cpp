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

#include "bodyPoseGlbExporter.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <limits>
#include <map>
#include <new>
#include <set>
#include <sstream>
#include <utility>

#include "glm/glm.hpp"
#include "glm/gtc/matrix_inverse.hpp"
#include "glm/gtc/quaternion.hpp"
#include "nlohmann/json.hpp"

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
/// Constants                                                                                                        ///
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static constexpr std::size_t kGlbMatrixElementCount = 16u;              //!< Scalar count in a 4x4 matrix.
static constexpr std::size_t kGlbVector3ElementCount = 3u;              //!< Scalar count in a glTF VEC3.
static constexpr std::size_t kGlbQuaternionElementCount = 4u;           //!< Scalar count in a glTF quaternion.
static constexpr std::uint32_t kGltfComponentUnsignedByte = 5121u;      //!< glTF UNSIGNED_BYTE component enum.
static constexpr std::uint32_t kGltfComponentUnsignedInt = 5125u;       //!< glTF UNSIGNED_INT component enum.
static constexpr std::uint32_t kGltfComponentFloat = 5126u;             //!< glTF FLOAT component enum.
static constexpr std::uint32_t kGltfArrayBufferTarget = 34962u;         //!< glTF ARRAY_BUFFER target enum.
static constexpr std::uint32_t kGltfElementArrayBufferTarget = 34963u;  //!< glTF ELEMENT_ARRAY_BUFFER target enum.
static constexpr double kRigidRotationTolerance = 1.0e-3;  //!< Maximum rigid-rotation orthonormality error.
static constexpr double kRigidAffineTolerance = 1.0e-5;    //!< Maximum rigid-transform affine-row error.
static constexpr double kWeightSumTolerance = 1.0e-5;      //!< Maximum skin-weight sum error.

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
/// Types                                                                                                            ///
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

using GlbMatrix4d = glm::dmat4;
using GlbError = BodyPoseGlbExporterError;

//! Serialized glTF quaternion kept separate from `glm::dquat` to guarantee `(x, y, z, w)` storage order.
using GlbQuaternionXyzw = std::array<float, kGlbQuaternionElementCount>;

//! Per-joint compact animation storage for one fixed-bind segment.
struct GlbJointSamples {
  std::vector<float> translations;  //!< Joint-major VEC3 samples.
  std::vector<float> rotations;     //!< Joint-major VEC4 samples.
};

//! One fixed-bind continuous-visibility segment for a tracking ID.
struct GlbTrackSegment {
  std::uint32_t tracking_id = 0u;
  std::uint32_t ordinal = 0u;
  std::uint64_t first_source_frame_id = 0u;
  std::uint64_t last_source_frame_id = 0u;
  float start_time = 0.0f;
  float inactive_time = 0.0f;
  bool has_inactive_time = false;
  bool active = true;
  std::vector<float> bind_vertices;
  std::vector<float> bind_transforms;
  std::vector<float> pose_times;
  std::vector<GlbJointSamples> joint_samples;
};

//! Active segment bookkeeping for one tracking ID.
struct GlbTrackState {
  std::size_t active_segment = std::numeric_limits<std::size_t>::max();
  std::uint32_t next_ordinal = 0u;
};

//! Fully validated body-row data prepared before exporter state changes.
struct GlbValidatedBody {
  std::uint32_t tracking_id = 0u;
  std::vector<float> bind_vertices;
  std::vector<float> bind_transforms;
  std::vector<float> pose_transforms;
  std::vector<float> local_translations;
  std::vector<float> local_rotations;
};

//! Converted fixed-bind data used while laying out one segment.
struct GlbPreparedSegment {
  const GlbTrackSegment* source = nullptr;
  std::vector<float> positions;
  std::vector<float> normals;
  std::vector<float> inverse_bind_matrices;
  std::vector<float> bind_local_translations;
  std::vector<float> bind_local_rotations;
};

//! One streamed BIN buffer view.
struct GlbBufferViewPayload {
  std::size_t byte_offset = 0u;
  std::size_t byte_length = 0u;
  std::function<bool(std::ostream&)> writer;
};

//! Final BIN layout whose payloads stream directly from retained exporter data.
struct GlbBinaryLayout {
  std::vector<GlbPreparedSegment> prepared_segments;
  std::vector<GlbBufferViewPayload> views;
  std::size_t byte_length = 0u;
};

//! Mutable exporter state hidden behind the public PIMPL.
struct GlbExporterState {
  BodyPoseGlbExporterConfig config;
  std::map<std::uint32_t, GlbTrackState> tracks;
  std::vector<GlbTrackSegment> segments;
  BodyPoseGlbExporterStats stats;
  std::uint64_t first_source_frame_id = 0u;
  std::uint64_t last_source_frame_id = 0u;
  float last_serialized_time = 0.0f;
  bool has_ready_frame = false;
  bool initialized = false;
  bool finalized = false;
};

struct BodyPoseGlbExporter::Impl {
  GlbExporterState state;
};

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
/// Static declarations                                                                                              ///
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

//! Adds two sizes with overflow detection.
//! \param[in]     left  First addend.
//! \param[in]     right Second addend.
//! \param[out]    sum   Computed sum on success.
//! \return true when the sum is representable.
static bool CheckedAdd(std::size_t left, std::size_t right, std::size_t* sum);

//! Multiplies two sizes with overflow detection.
//! \param[in]     left    First factor.
//! \param[in]     right   Second factor.
//! \param[out]    product Computed product on success.
//! \return true when the product is representable.
static bool CheckedMultiply(std::size_t left, std::size_t right, std::size_t* product);

//! Rounds a byte count up to four-byte alignment.
//! \param[in]     value   Unaligned byte count.
//! \param[out]    aligned Aligned byte count on success.
//! \return true when alignment does not overflow.
static bool Align4(std::size_t value, std::size_t* aligned);

//! Checks a path for the required case-insensitive `.glb` suffix.
//! \param[in]     path Path to inspect.
//! \return true when the suffix is valid.
static bool HasGlbExtension(const std::string& path);

//! Checks that every value in an optional array is finite.
//! \param[in]     values Array to inspect, or null only when count is zero.
//! \param[in]     count  Number of float values.
//! \return true when the array contract and every value are valid.
static bool IsFiniteArray(const float* values, std::size_t count);

//! Validates one row-major rigid affine transform.
//! \param[in]     values Sixteen transform elements.
//! \return true when the transform is finite, affine, orthonormal, and proper.
static bool ValidateRigidTransform(const float* values);

//! Converts a row-major SDK matrix to a double-precision GLM matrix.
//! \param[in]     values Sixteen matrix elements.
//! \return Converted matrix.
static GlbMatrix4d ReadSdkMatrix(const float* values);

//! Converts an SDK camera-space matrix to glTF coordinates.
//! SDK camera space uses +Y down and +Z forward; glTF uses +Y up and cameras look along -Z, so Y and Z flip.
//! \param[in]     matrix SDK camera-space matrix.
//! \return Converted glTF-space matrix.
static GlbMatrix4d ConvertSdkMatrixToGltf(const GlbMatrix4d& matrix);

//! Converts a rotation matrix to a normalized glTF quaternion.
//! \param[in]     matrix Matrix whose upper-left 3x3 block is a rotation.
//! \return Quaternion in `(x,y,z,w)` order.
static GlbQuaternionXyzw RotationToQuaternion(const GlbMatrix4d& matrix);

//! Converts global SDK transforms to local glTF translation and rotation arrays.
//! \param[in]     transforms   Row-major global SDK transforms.
//! \param[in]     parents      Joint parent table.
//! \param[out]    translations Flattened local VEC3 values.
//! \param[out]    rotations    Flattened local VEC4 values.
//! \return true when decomposition succeeds.
static bool DecomposeLocalTransforms(const float* transforms, const std::vector<std::uint32_t>& parents,
                                     std::vector<float>* translations, std::vector<float>* rotations);

//! Converts global SDK matrices to local glTF translation and rotation arrays.
//! \param[in]     transforms   Global SDK transforms.
//! \param[in]     parents      Joint parent table.
//! \param[out]    translations Flattened local VEC3 values.
//! \param[out]    rotations    Flattened local VEC4 values.
//! \return true when decomposition succeeds.
static bool DecomposeLocalTransforms(const std::vector<GlbMatrix4d>& transforms,
                                     const std::vector<std::uint32_t>& parents, std::vector<float>* translations,
                                     std::vector<float>* rotations);

//! Validates immutable mesh topology and skin metadata.
//! \param[in]     mesh Metadata to validate.
//! \return Exporter result code.
static GlbError ValidateMetadata(const BodyPoseGlbMeshMetadata& mesh);

//! Validates and copies one complete ready frame without mutating exporter state.
//! \param[in]     state     Initialized exporter state.
//! \param[in]     frame     Ready frame to validate.
//! \param[in]     timestamp Serialized float32 frame time.
//! \param[out]    bodies    Validated body rows.
//! \return Exporter result code.
static GlbError ValidateFrame(const GlbExporterState& state, const BodyPoseGlbFrameData& frame, float timestamp,
                              std::vector<GlbValidatedBody>* bodies);

//! Compares validated bind payloads bit-for-bit.
//! \param[in]     segment Existing fixed-bind segment.
//! \param[in]     body    Current validated body row.
//! \return true when both bind payloads match.
static bool BindPayloadMatches(const GlbTrackSegment& segment, const GlbValidatedBody& body);

//! Rebases one pose from its current bind palette to an existing segment's fixed bind palette.
//! \param[in]     segment Existing fixed-bind segment.
//! \param[in]     parents Joint parent table.
//! \param[in,out] body    Current body row receiving rebased local animation samples.
//! \return true when every rebased transform can be decomposed.
static bool RebasePoseSamples(const GlbTrackSegment& segment, const std::vector<std::uint32_t>& parents,
                              GlbValidatedBody* body);

//! Appends one pose sample while preserving quaternion sign continuity.
//! \param[in]     body      Validated body row.
//! \param[in]     timestamp Serialized sample time.
//! \param[in,out] segment   Segment receiving the sample.
static void AppendPoseSamples(const GlbValidatedBody& body, float timestamp, GlbTrackSegment* segment);

//! Converts fixed segment data and generates normals and inverse binds.
//! \param[in]     mesh     Immutable mesh metadata.
//! \param[in]     segment  Segment to prepare.
//! \param[out]    prepared Converted fixed data.
//! \return Exporter result code.
static GlbError PrepareSegment(const BodyPoseGlbMeshMetadata& mesh, const GlbTrackSegment& segment,
                               GlbPreparedSegment* prepared);

//! Adds one aligned buffer view and its deferred payload writer.
//! \param[in]     byte_length Payload byte count.
//! \param[in]     target      Optional glTF buffer target.
//! \param[in]     writer      Deferred payload writer.
//! \param[in,out] document    glTF JSON document.
//! \param[in,out] layout      Computed BIN layout.
//! \param[out]    view_index  Added buffer-view index.
//! \return Exporter result code.
static GlbError AddBufferView(std::size_t byte_length, std::uint32_t target,
                              const std::function<bool(std::ostream&)>& writer, nlohmann::json* document,
                              GlbBinaryLayout* layout, std::size_t* view_index);

//! Adds one accessor to the glTF document.
//! \param[in]     view_index     Referenced buffer-view index.
//! \param[in]     byte_offset    Accessor offset within the view.
//! \param[in]     component_type glTF component type.
//! \param[in]     count          Accessor element count.
//! \param[in]     type           glTF accessor shape.
//! \param[in]     minimum        Optional minimum array or null JSON.
//! \param[in]     maximum        Optional maximum array or null JSON.
//! \param[in,out] document       glTF JSON document.
//! \return Added accessor index.
static std::size_t AddAccessor(std::size_t view_index, std::size_t byte_offset, std::uint32_t component_type,
                               std::size_t count, const char* type, const nlohmann::json& minimum,
                               const nlohmann::json& maximum, nlohmann::json* document);

//! Writes one little-endian uint32.
//! \param[in,out] output Destination stream.
//! \param[in]     value  Value to write.
//! \return true when the write succeeds.
static bool WriteU32(std::ostream& output, std::uint32_t value);

//! Writes one little-endian float32.
//! \param[in,out] output Destination stream.
//! \param[in]     value  Value to write.
//! \return true when the write succeeds.
static bool WriteFloat(std::ostream& output, float value);

//! Writes deterministic zero padding.
//! \param[in,out] output Destination stream.
//! \param[in]     count  Number of zero bytes.
//! \return true when every write succeeds.
static bool WriteZeros(std::ostream& output, std::size_t count);

//! Writes a float vector in little-endian order.
//! \param[in,out] output Destination stream.
//! \param[in]     values Values to write.
//! \return true when every write succeeds.
static bool WriteFloatVector(std::ostream& output, const std::vector<float>& values);

//! Builds the complete glTF JSON document and deferred BIN layout.
//! \param[in]     state    Final exporter state.
//! \param[out]    document Completed glTF JSON.
//! \param[out]    layout   Completed deferred BIN layout.
//! \return Exporter result code.
static GlbError BuildDocument(const GlbExporterState& state, nlohmann::json* document, GlbBinaryLayout* layout);

//! Streams a complete GLB through an adjacent temporary file.
//! \param[in]     state             Final exporter state.
//! \param[in]     document          Completed glTF JSON.
//! \param[in]     layout            Completed deferred BIN layout.
//! \param[out]    output_byte_count Final GLB byte count.
//! \return Exporter result code.
static GlbError WriteGlb(const GlbExporterState& state, const nlohmann::json& document, const GlbBinaryLayout& layout,
                         std::uint64_t* output_byte_count);

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
/// Static definitions                                                                                               ///
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static bool CheckedAdd(std::size_t left, std::size_t right, std::size_t* sum) {
  if (sum == nullptr || right > std::numeric_limits<std::size_t>::max() - left) return false;
  *sum = left + right;
  return true;
}

static bool CheckedMultiply(std::size_t left, std::size_t right, std::size_t* product) {
  if (product == nullptr || (left != 0u && right > std::numeric_limits<std::size_t>::max() / left)) return false;
  *product = left * right;
  return true;
}

static bool Align4(std::size_t value, std::size_t* aligned) {
  std::size_t adjusted = 0u;
  if (!CheckedAdd(value, 3u, &adjusted)) return false;
  *aligned = adjusted & ~std::size_t{3u};
  return true;
}

static bool HasGlbExtension(const std::string& path) {
  if (path.size() < 4u) return false;
  std::string suffix = path.substr(path.size() - 4u);
  std::transform(suffix.begin(), suffix.end(), suffix.begin(),
                 [](unsigned char value) { return static_cast<char>(std::tolower(value)); });
  return suffix == ".glb";
}

static bool IsFiniteArray(const float* values, std::size_t count) {
  if (count != 0u && values == nullptr) return false;
  for (std::size_t index = 0u; index < count; ++index) {
    if (!std::isfinite(values[index])) return false;
  }
  return true;
}

static bool ValidateRigidTransform(const float* values) {
  if (!IsFiniteArray(values, kGlbMatrixElementCount)) return false;
  const GlbMatrix4d matrix = ReadSdkMatrix(values);
  if (std::abs(matrix[0][3]) > kRigidAffineTolerance || std::abs(matrix[1][3]) > kRigidAffineTolerance ||
      std::abs(matrix[2][3]) > kRigidAffineTolerance || std::abs(matrix[3][3] - 1.0) > kRigidAffineTolerance) {
    return false;
  }

  const glm::dmat3 rotation(matrix);
  const glm::dmat3 gram = glm::transpose(rotation) * rotation;
  for (std::size_t column = 0u; column < 3u; ++column) {
    for (std::size_t row = 0u; row < 3u; ++row) {
      const double expected = row == column ? 1.0 : 0.0;
      if (std::abs(gram[column][row] - expected) > kRigidRotationTolerance) return false;
    }
  }

  const double determinant = glm::determinant(rotation);
  return determinant > 0.0 && std::abs(determinant - 1.0) <= kRigidRotationTolerance;
}

static GlbMatrix4d ReadSdkMatrix(const float* values) {
  GlbMatrix4d matrix(1.0);
  for (std::size_t row = 0u; row < 4u; ++row) {
    for (std::size_t column = 0u; column < 4u; ++column) {
      matrix[column][row] = values[row * 4u + column];
    }
  }
  return matrix;
}

static GlbMatrix4d ConvertSdkMatrixToGltf(const GlbMatrix4d& matrix) {
  GlbMatrix4d basis(1.0);
  basis[1][1] = -1.0;
  basis[2][2] = -1.0;
  return basis * matrix * basis;
}

static GlbQuaternionXyzw RotationToQuaternion(const GlbMatrix4d& matrix) {
  const glm::dquat quaternion = glm::normalize(glm::quat_cast(glm::dmat3(matrix)));
  return {static_cast<float>(quaternion.x), static_cast<float>(quaternion.y), static_cast<float>(quaternion.z),
          static_cast<float>(quaternion.w)};
}

static bool DecomposeLocalTransforms(const float* transforms, const std::vector<std::uint32_t>& parents,
                                     std::vector<float>* translations, std::vector<float>* rotations) {
  if (transforms == nullptr || translations == nullptr || rotations == nullptr || parents.empty()) return false;
  std::vector<GlbMatrix4d> global_transforms(parents.size());
  for (std::size_t joint = 0u; joint < parents.size(); ++joint) {
    global_transforms[joint] = ReadSdkMatrix(transforms + joint * kGlbMatrixElementCount);
  }
  return DecomposeLocalTransforms(global_transforms, parents, translations, rotations);
}

static bool DecomposeLocalTransforms(const std::vector<GlbMatrix4d>& transforms,
                                     const std::vector<std::uint32_t>& parents, std::vector<float>* translations,
                                     std::vector<float>* rotations) {
  if (transforms.size() != parents.size() || translations == nullptr || rotations == nullptr || parents.empty()) {
    return false;
  }
  translations->resize(parents.size() * kGlbVector3ElementCount);
  rotations->resize(parents.size() * kGlbQuaternionElementCount);
  std::vector<GlbMatrix4d> converted(parents.size());
  for (std::size_t joint = 0u; joint < parents.size(); ++joint) {
    converted[joint] = ConvertSdkMatrixToGltf(transforms[joint]);
    GlbMatrix4d local = converted[joint];
    if (joint != 0u) local = glm::affineInverse(converted[parents[joint]]) * converted[joint];
    (*translations)[joint * 3u] = static_cast<float>(local[3][0]);
    (*translations)[joint * 3u + 1u] = static_cast<float>(local[3][1]);
    (*translations)[joint * 3u + 2u] = static_cast<float>(local[3][2]);
    const GlbQuaternionXyzw quaternion = RotationToQuaternion(local);
    std::copy(quaternion.begin(), quaternion.end(), rotations->begin() + joint * 4u);
    if (!IsFiniteArray(translations->data() + joint * 3u, 3u) || !IsFiniteArray(rotations->data() + joint * 4u, 4u)) {
      return false;
    }
  }
  return true;
}

static GlbError ValidateMetadata(const BodyPoseGlbMeshMetadata& mesh) {
  std::size_t expected_triangle_indices = 0u;
  std::size_t expected_influences = 0u;
  if (mesh.vertex_count == 0u || mesh.triangle_count == 0u || mesh.joint_count == 0u ||
      mesh.influences_per_vertex != 12u || mesh.joint_count > 255u ||
      !CheckedMultiply(mesh.triangle_count, 3u, &expected_triangle_indices) ||
      mesh.triangle_indices.size() != expected_triangle_indices || mesh.joint_parents.size() != mesh.joint_count ||
      !CheckedMultiply(mesh.vertex_count, mesh.influences_per_vertex, &expected_influences) ||
      mesh.joint_indices.size() != expected_influences || mesh.joint_weights.size() != expected_influences) {
    return GlbError::InvalidMeshMetadata;
  }
  if (mesh.joint_parents[0] != 0u) {
    return GlbError::InvalidMeshMetadata;
  }
  for (std::size_t joint = 1u; joint < mesh.joint_parents.size(); ++joint) {
    if (mesh.joint_parents[joint] >= joint) {
      return GlbError::InvalidMeshMetadata;
    }
  }
  for (std::uint32_t index : mesh.triangle_indices) {
    if (index >= mesh.vertex_count) {
      return GlbError::InvalidMeshMetadata;
    }
  }
  for (std::size_t vertex = 0u; vertex < mesh.vertex_count; ++vertex) {
    double weight_sum = 0.0;
    std::vector<std::uint8_t> used(mesh.joint_count, 0u);
    for (std::size_t influence = 0u; influence < mesh.influences_per_vertex; ++influence) {
      const std::size_t index = vertex * mesh.influences_per_vertex + influence;
      const std::uint32_t joint = mesh.joint_indices[index];
      const float weight = mesh.joint_weights[index];
      if (joint >= mesh.joint_count || !std::isfinite(weight) || weight < 0.0f) {
        return GlbError::InvalidMeshMetadata;
      }
      if (weight > 0.0f) {
        if (used[joint] != 0u) {
          return GlbError::InvalidMeshMetadata;
        }
        used[joint] = 1u;
      }
      weight_sum += weight;
    }
    if (std::abs(weight_sum - 1.0) > kWeightSumTolerance) {
      return GlbError::InvalidMeshMetadata;
    }
  }
  return GlbError::Success;
}

static GlbError ValidateFrame(const GlbExporterState& state, const BodyPoseGlbFrameData& frame, float timestamp,
                              std::vector<GlbValidatedBody>* bodies) {
  const BodyPoseGlbMeshMetadata& mesh = state.config.mesh;
  const std::size_t body_count = frame.tracking_ids.size();
  std::size_t vertex_float_count = 0u;
  std::size_t transform_float_count = 0u;
  std::size_t per_body_vertex_floats = 0u;
  std::size_t per_body_transform_floats = 0u;
  if (!CheckedMultiply(mesh.vertex_count, 3u, &per_body_vertex_floats) ||
      !CheckedMultiply(mesh.joint_count, kGlbMatrixElementCount, &per_body_transform_floats) ||
      !CheckedMultiply(body_count, per_body_vertex_floats, &vertex_float_count) ||
      !CheckedMultiply(body_count, per_body_transform_floats, &transform_float_count) ||
      frame.bind_vertex_float_count != vertex_float_count ||
      frame.bind_transform_float_count != transform_float_count ||
      frame.pose_transform_float_count != transform_float_count ||
      !IsFiniteArray(frame.bind_vertices, vertex_float_count) ||
      !IsFiniteArray(frame.bind_joint_transforms, transform_float_count) ||
      !IsFiniteArray(frame.pose_joint_transforms, transform_float_count) || !std::isfinite(timestamp) ||
      timestamp < 0.0f) {
    return GlbError::InvalidFrameData;
  }

  std::set<std::uint32_t> unique_ids(frame.tracking_ids.begin(), frame.tracking_ids.end());
  if (unique_ids.size() != body_count) {
    return GlbError::DuplicateTrackingId;
  }

  bodies->clear();
  bodies->reserve(body_count);
  for (std::size_t body = 0u; body < body_count; ++body) {
    const float* bind_transforms = frame.bind_joint_transforms + body * per_body_transform_floats;
    const float* pose_transforms = frame.pose_joint_transforms + body * per_body_transform_floats;
    for (std::size_t joint = 0u; joint < mesh.joint_count; ++joint) {
      if (!ValidateRigidTransform(bind_transforms + joint * 16u) ||
          !ValidateRigidTransform(pose_transforms + joint * 16u)) {
        return GlbError::InvalidTransform;
      }
    }

    GlbValidatedBody validated;
    validated.tracking_id = frame.tracking_ids[body];
    const float* vertices = frame.bind_vertices + body * per_body_vertex_floats;
    validated.bind_vertices.assign(vertices, vertices + per_body_vertex_floats);
    validated.bind_transforms.assign(bind_transforms, bind_transforms + per_body_transform_floats);
    validated.pose_transforms.assign(pose_transforms, pose_transforms + per_body_transform_floats);
    if (!DecomposeLocalTransforms(pose_transforms, mesh.joint_parents, &validated.local_translations,
                                  &validated.local_rotations)) {
      return GlbError::InvalidTransform;
    }
    bodies->push_back(std::move(validated));
  }
  return GlbError::Success;
}

static bool BindPayloadMatches(const GlbTrackSegment& segment, const GlbValidatedBody& body) {
  return segment.bind_vertices.size() == body.bind_vertices.size() &&
         segment.bind_transforms.size() == body.bind_transforms.size() &&
         std::memcmp(segment.bind_vertices.data(), body.bind_vertices.data(),
                     body.bind_vertices.size() * sizeof(float)) == 0 &&
         std::memcmp(segment.bind_transforms.data(), body.bind_transforms.data(),
                     body.bind_transforms.size() * sizeof(float)) == 0;
}

static bool RebasePoseSamples(const GlbTrackSegment& segment, const std::vector<std::uint32_t>& parents,
                              GlbValidatedBody* body) {
  if (body == nullptr || segment.bind_transforms.size() != body->bind_transforms.size() ||
      body->pose_transforms.size() != body->bind_transforms.size() ||
      body->bind_transforms.size() != parents.size() * kGlbMatrixElementCount) {
    return false;
  }

  std::vector<GlbMatrix4d> rebased_pose(parents.size());
  for (std::size_t joint = 0u; joint < parents.size(); ++joint) {
    const std::size_t offset = joint * kGlbMatrixElementCount;
    const GlbMatrix4d current_pose = ReadSdkMatrix(body->pose_transforms.data() + offset);
    const GlbMatrix4d current_bind = ReadSdkMatrix(body->bind_transforms.data() + offset);
    const GlbMatrix4d first_bind = ReadSdkMatrix(segment.bind_transforms.data() + offset);
    rebased_pose[joint] = current_pose * glm::affineInverse(current_bind) * first_bind;
  }
  return DecomposeLocalTransforms(rebased_pose, parents, &body->local_translations, &body->local_rotations);
}

static void AppendPoseSamples(const GlbValidatedBody& body, float timestamp, GlbTrackSegment* segment) {
  segment->pose_times.push_back(timestamp);
  const std::size_t joint_count = segment->joint_samples.size();
  for (std::size_t joint = 0u; joint < joint_count; ++joint) {
    GlbJointSamples& samples = segment->joint_samples[joint];
    samples.translations.insert(samples.translations.end(), body.local_translations.begin() + joint * 3u,
                                body.local_translations.begin() + joint * 3u + 3u);
    GlbQuaternionXyzw quaternion{};
    std::copy(body.local_rotations.begin() + joint * 4u, body.local_rotations.begin() + joint * 4u + 4u,
              quaternion.begin());
    if (!samples.rotations.empty()) {
      const std::size_t previous = samples.rotations.size() - 4u;
      const float dot = samples.rotations[previous] * quaternion[0] + samples.rotations[previous + 1u] * quaternion[1] +
                        samples.rotations[previous + 2u] * quaternion[2] +
                        samples.rotations[previous + 3u] * quaternion[3];
      if (dot < 0.0f) {
        for (float& value : quaternion) value = -value;
      }
    }
    samples.rotations.insert(samples.rotations.end(), quaternion.begin(), quaternion.end());
  }
}

static GlbError PrepareSegment(const BodyPoseGlbMeshMetadata& mesh, const GlbTrackSegment& segment,
                               GlbPreparedSegment* prepared) {
  prepared->source = &segment;
  prepared->positions.resize(segment.bind_vertices.size());
  for (std::size_t vertex = 0u; vertex < mesh.vertex_count; ++vertex) {
    prepared->positions[vertex * 3u] = segment.bind_vertices[vertex * 3u];
    prepared->positions[vertex * 3u + 1u] = -segment.bind_vertices[vertex * 3u + 1u];
    prepared->positions[vertex * 3u + 2u] = -segment.bind_vertices[vertex * 3u + 2u];
  }

  if (!BuildBodyPoseGlbSmoothNormals(prepared->positions, mesh.triangle_indices, &prepared->normals)) {
    return GlbError::InvalidMeshMetadata;
  }

  const std::size_t joint_count = mesh.joint_count;
  std::vector<GlbMatrix4d> converted(joint_count);
  prepared->inverse_bind_matrices.resize(joint_count * 16u);
  prepared->bind_local_translations.resize(joint_count * 3u);
  prepared->bind_local_rotations.resize(joint_count * 4u);
  for (std::size_t joint = 0u; joint < joint_count; ++joint) {
    converted[joint] = ConvertSdkMatrixToGltf(ReadSdkMatrix(segment.bind_transforms.data() + joint * 16u));
    const GlbMatrix4d inverse_bind = glm::affineInverse(converted[joint]);
    for (std::size_t row = 0u; row < 4u; ++row) {
      for (std::size_t column = 0u; column < 4u; ++column) {
        prepared->inverse_bind_matrices[joint * 16u + column * 4u + row] =
            static_cast<float>(inverse_bind[column][row]);
      }
    }
    GlbMatrix4d local = converted[joint];
    if (joint != 0u) local = glm::affineInverse(converted[mesh.joint_parents[joint]]) * converted[joint];
    prepared->bind_local_translations[joint * 3u] = static_cast<float>(local[3][0]);
    prepared->bind_local_translations[joint * 3u + 1u] = static_cast<float>(local[3][1]);
    prepared->bind_local_translations[joint * 3u + 2u] = static_cast<float>(local[3][2]);
    const GlbQuaternionXyzw rotation = RotationToQuaternion(local);
    std::copy(rotation.begin(), rotation.end(), prepared->bind_local_rotations.begin() + joint * 4u);
  }

  if (!IsFiniteArray(prepared->positions.data(), prepared->positions.size()) ||
      !IsFiniteArray(prepared->normals.data(), prepared->normals.size()) ||
      !IsFiniteArray(prepared->inverse_bind_matrices.data(), prepared->inverse_bind_matrices.size())) {
    return GlbError::InvalidTransform;
  }
  return GlbError::Success;
}

static GlbError AddBufferView(std::size_t byte_length, std::uint32_t target,
                              const std::function<bool(std::ostream&)>& writer, nlohmann::json* document,
                              GlbBinaryLayout* layout, std::size_t* view_index) {
  std::size_t offset = 0u;
  std::size_t end = 0u;
  if (!Align4(layout->byte_length, &offset) || !CheckedAdd(offset, byte_length, &end) ||
      end > std::numeric_limits<std::uint32_t>::max()) {
    return GlbError::SizeOverflow;
  }
  nlohmann::json view = {{"buffer", 0u}, {"byteOffset", offset}, {"byteLength", byte_length}};
  if (target != 0u) view["target"] = target;
  *view_index = (*document)["bufferViews"].size();
  (*document)["bufferViews"].push_back(std::move(view));
  layout->views.push_back({offset, byte_length, writer});
  layout->byte_length = end;
  return GlbError::Success;
}

static std::size_t AddAccessor(std::size_t view_index, std::size_t byte_offset, std::uint32_t component_type,
                               std::size_t count, const char* type, const nlohmann::json& minimum,
                               const nlohmann::json& maximum, nlohmann::json* document) {
  nlohmann::json accessor = {
      {"bufferView", view_index}, {"componentType", component_type}, {"count", count}, {"type", type}};
  if (byte_offset != 0u) accessor["byteOffset"] = byte_offset;
  if (!minimum.is_null()) accessor["min"] = minimum;
  if (!maximum.is_null()) accessor["max"] = maximum;
  const std::size_t accessor_index = (*document)["accessors"].size();
  (*document)["accessors"].push_back(std::move(accessor));
  return accessor_index;
}

static bool WriteU32(std::ostream& output, std::uint32_t value) {
  const char bytes[4] = {static_cast<char>(value & 0xffu), static_cast<char>((value >> 8u) & 0xffu),
                         static_cast<char>((value >> 16u) & 0xffu), static_cast<char>((value >> 24u) & 0xffu)};
  output.write(bytes, sizeof(bytes));
  return output.good();
}

static bool WriteFloat(std::ostream& output, float value) {
  std::uint32_t bits = 0u;
  static_assert(sizeof(bits) == sizeof(value), "float32 is required by glTF");
  std::memcpy(&bits, &value, sizeof(bits));
  return WriteU32(output, bits);
}

static bool WriteZeros(std::ostream& output, std::size_t count) {
  static constexpr char kZeros[16] = {};
  while (count != 0u) {
    const std::size_t chunk = std::min(count, sizeof(kZeros));
    output.write(kZeros, static_cast<std::streamsize>(chunk));
    if (!output.good()) return false;
    count -= chunk;
  }
  return true;
}

static bool WriteFloatVector(std::ostream& output, const std::vector<float>& values) {
  for (float value : values) {
    if (!WriteFloat(output, value)) return false;
  }
  return true;
}

static GlbError BuildDocument(const GlbExporterState& state, nlohmann::json* document, GlbBinaryLayout* layout) {
  const BodyPoseGlbMeshMetadata& mesh = state.config.mesh;
  GlbError result = GlbError::Success;
  *document = {{"asset", {{"generator", "NVIDIA BodyPose3DApp"}, {"version", "2.0"}}},
               {"scene", 0u},
               {"scenes", nlohmann::json::array()},
               {"nodes", nlohmann::json::array()},
               {"cameras", nlohmann::json::array()}};
  (*document)["cameras"].push_back(
      {{"type", "perspective"},
       {"perspective",
        {{"yfov",
          2.0 * std::atan(static_cast<double>(state.config.image_height) / (2.0 * state.config.focal_length_pixels))},
         {"aspectRatio", static_cast<double>(state.config.image_width) / state.config.image_height},
         {"znear", 0.01}}}});
  (*document)["nodes"].push_back({{"name", "camera"}, {"camera", 0u}});
  nlohmann::json scene_nodes = nlohmann::json::array({0u});

  if (state.segments.empty()) {
    (*document)["scenes"].push_back({{"nodes", scene_nodes}});
    return GlbError::Success;
  }

  (*document)["bufferViews"] = nlohmann::json::array();
  (*document)["accessors"] = nlohmann::json::array();
  (*document)["materials"] =
      nlohmann::json::array({{{"name", "BodyPose neutral"},
                              {"doubleSided", true},
                              {"pbrMetallicRoughness",
                               {{"baseColorFactor", nlohmann::json::array({0.65, 0.65, 0.65, 1.0})},
                                {"metallicFactor", 0.0},
                                {"roughnessFactor", 0.8}}}}});
  (*document)["meshes"] = nlohmann::json::array();
  (*document)["skins"] = nlohmann::json::array();
  (*document)["animations"] = nlohmann::json::array();

  std::vector<std::size_t> order(state.segments.size());
  for (std::size_t index = 0u; index < order.size(); ++index) order[index] = index;
  std::sort(order.begin(), order.end(), [&state](std::size_t left, std::size_t right) {
    const GlbTrackSegment& a = state.segments[left];
    const GlbTrackSegment& b = state.segments[right];
    return std::make_pair(a.tracking_id, a.ordinal) < std::make_pair(b.tracking_id, b.ordinal);
  });

  layout->prepared_segments.resize(order.size());
  for (std::size_t index = 0u; index < order.size(); ++index) {
    result = PrepareSegment(mesh, state.segments[order[index]], &layout->prepared_segments[index]);
    if (result != GlbError::Success) return result;
  }

  std::size_t index_view = 0u;
  result = AddBufferView(
      mesh.triangle_indices.size() * sizeof(std::uint32_t), kGltfElementArrayBufferTarget,
      [&mesh](std::ostream& output) {
        for (std::uint32_t index : mesh.triangle_indices) {
          if (!WriteU32(output, index)) return false;
        }
        return true;
      },
      document, layout, &index_view);
  if (result != GlbError::Success) return result;
  const std::size_t index_accessor = AddAccessor(index_view, 0u, kGltfComponentUnsignedInt,
                                                 mesh.triangle_indices.size(), "SCALAR", nullptr, nullptr, document);

  std::array<std::size_t, 3u> joint_accessors{};
  std::array<std::size_t, 3u> weight_accessors{};
  for (std::size_t set = 0u; set < 3u; ++set) {
    std::size_t joint_view = 0u;
    result = AddBufferView(
        static_cast<std::size_t>(mesh.vertex_count) * 4u, kGltfArrayBufferTarget,
        [&mesh, set](std::ostream& output) {
          for (std::size_t vertex = 0u; vertex < mesh.vertex_count; ++vertex) {
            for (std::size_t lane = 0u; lane < 4u; ++lane) {
              const std::size_t influence = set * 4u + lane;
              const std::size_t index = vertex * mesh.influences_per_vertex + influence;
              const std::uint8_t joint =
                  mesh.joint_weights[index] == 0.0f ? 0u : static_cast<std::uint8_t>(mesh.joint_indices[index]);
              output.put(static_cast<char>(joint));
            }
          }
          return output.good();
        },
        document, layout, &joint_view);
    if (result != GlbError::Success) return result;
    joint_accessors[set] =
        AddAccessor(joint_view, 0u, kGltfComponentUnsignedByte, mesh.vertex_count, "VEC4", nullptr, nullptr, document);

    std::size_t weight_view = 0u;
    result = AddBufferView(
        static_cast<std::size_t>(mesh.vertex_count) * 4u * sizeof(float), kGltfArrayBufferTarget,
        [&mesh, set](std::ostream& output) {
          for (std::size_t vertex = 0u; vertex < mesh.vertex_count; ++vertex) {
            for (std::size_t lane = 0u; lane < 4u; ++lane) {
              const std::size_t index = vertex * mesh.influences_per_vertex + set * 4u + lane;
              if (!WriteFloat(output, mesh.joint_weights[index])) return false;
            }
          }
          return true;
        },
        document, layout, &weight_view);
    if (result != GlbError::Success) return result;
    weight_accessors[set] =
        AddAccessor(weight_view, 0u, kGltfComponentFloat, mesh.vertex_count, "VEC4", nullptr, nullptr, document);
  }

  nlohmann::json animation = {
      {"name", "BodyPose animation"}, {"samplers", nlohmann::json::array()}, {"channels", nlohmann::json::array()}};
  for (std::size_t ordered_index = 0u; ordered_index < layout->prepared_segments.size(); ++ordered_index) {
    const GlbPreparedSegment& fixed = layout->prepared_segments[ordered_index];
    const GlbPreparedSegment* fixed_ptr = &fixed;
    const GlbTrackSegment& segment = *fixed.source;
    const std::string segment_name =
        "track_" + std::to_string(segment.tracking_id) + "_segment_" + std::to_string(segment.ordinal);

    std::array<float, 3u> minimum = {std::numeric_limits<float>::max(), std::numeric_limits<float>::max(),
                                     std::numeric_limits<float>::max()};
    std::array<float, 3u> maximum = {std::numeric_limits<float>::lowest(), std::numeric_limits<float>::lowest(),
                                     std::numeric_limits<float>::lowest()};
    for (std::size_t vertex = 0u; vertex < mesh.vertex_count; ++vertex) {
      for (std::size_t axis = 0u; axis < 3u; ++axis) {
        minimum[axis] = std::min(minimum[axis], fixed.positions[vertex * 3u + axis]);
        maximum[axis] = std::max(maximum[axis], fixed.positions[vertex * 3u + axis]);
      }
    }

    std::size_t position_view = 0u;
    result = AddBufferView(
        fixed.positions.size() * sizeof(float), kGltfArrayBufferTarget,
        [fixed_ptr](std::ostream& output) { return WriteFloatVector(output, fixed_ptr->positions); }, document, layout,
        &position_view);
    if (result != GlbError::Success) return result;
    const std::size_t position_accessor =
        AddAccessor(position_view, 0u, kGltfComponentFloat, mesh.vertex_count, "VEC3", minimum, maximum, document);

    std::size_t normal_view = 0u;
    result = AddBufferView(
        fixed.normals.size() * sizeof(float), kGltfArrayBufferTarget,
        [fixed_ptr](std::ostream& output) { return WriteFloatVector(output, fixed_ptr->normals); }, document, layout,
        &normal_view);
    if (result != GlbError::Success) return result;
    const std::size_t normal_accessor =
        AddAccessor(normal_view, 0u, kGltfComponentFloat, mesh.vertex_count, "VEC3", nullptr, nullptr, document);

    std::size_t inverse_bind_view = 0u;
    result = AddBufferView(
        fixed.inverse_bind_matrices.size() * sizeof(float), 0u,
        [fixed_ptr](std::ostream& output) { return WriteFloatVector(output, fixed_ptr->inverse_bind_matrices); },
        document, layout, &inverse_bind_view);
    if (result != GlbError::Success) return result;
    const std::size_t inverse_bind_accessor =
        AddAccessor(inverse_bind_view, 0u, kGltfComponentFloat, mesh.joint_count, "MAT4", nullptr, nullptr, document);

    const std::size_t segment_root_node = (*document)["nodes"].size();
    (*document)["nodes"].push_back({{"name", segment_name},
                                    {"scale", nlohmann::json::array({1.0, 1.0, 1.0})},
                                    {"extras",
                                     {{"tracking_id", segment.tracking_id},
                                      {"first_source_frame_id", segment.first_source_frame_id},
                                      {"last_source_frame_id", segment.last_source_frame_id}}}});
    const std::size_t joint_base = (*document)["nodes"].size();
    std::vector<std::size_t> joint_nodes(mesh.joint_count);
    for (std::size_t joint = 0u; joint < mesh.joint_count; ++joint) {
      joint_nodes[joint] = (*document)["nodes"].size();
      const float* translation = fixed.bind_local_translations.data() + joint * 3u;
      const float* rotation = fixed.bind_local_rotations.data() + joint * 4u;
      (*document)["nodes"].push_back(
          {{"name", segment_name + "_joint_" + std::to_string(joint)},
           {"translation", nlohmann::json::array({translation[0], translation[1], translation[2]})},
           {"rotation", nlohmann::json::array({rotation[0], rotation[1], rotation[2], rotation[3]})},
           {"scale", nlohmann::json::array({1.0, 1.0, 1.0})}});
    }
    (void)joint_base;
    (*document)["nodes"][segment_root_node]["children"] = nlohmann::json::array({joint_nodes[0]});
    for (std::size_t joint = 1u; joint < mesh.joint_count; ++joint) {
      const std::size_t parent_node = joint_nodes[mesh.joint_parents[joint]];
      if (!(*document)["nodes"][parent_node].contains("children")) {
        (*document)["nodes"][parent_node]["children"] = nlohmann::json::array();
      }
      (*document)["nodes"][parent_node]["children"].push_back(joint_nodes[joint]);
    }

    const std::size_t mesh_index = (*document)["meshes"].size();
    nlohmann::json attributes = {{"POSITION", position_accessor}, {"NORMAL", normal_accessor}};
    for (std::size_t set = 0u; set < 3u; ++set) {
      attributes["JOINTS_" + std::to_string(set)] = joint_accessors[set];
      attributes["WEIGHTS_" + std::to_string(set)] = weight_accessors[set];
    }
    (*document)["meshes"].push_back(
        {{"name", segment_name + "_mesh"},
         {"primitives",
          nlohmann::json::array(
              {{{"attributes", attributes}, {"indices", index_accessor}, {"material", 0u}, {"mode", 4u}}})}});
    const std::size_t skin_index = (*document)["skins"].size();
    (*document)["skins"].push_back({{"name", segment_name + "_skin"},
                                    {"inverseBindMatrices", inverse_bind_accessor},
                                    {"joints", joint_nodes},
                                    {"skeleton", joint_nodes[0]}});
    const std::size_t mesh_node = (*document)["nodes"].size();
    (*document)["nodes"].push_back({{"name", segment_name + "_mesh"}, {"mesh", mesh_index}, {"skin", skin_index}});
    scene_nodes.push_back(segment_root_node);
    scene_nodes.push_back(mesh_node);

    std::size_t time_view = 0u;
    result = AddBufferView(
        segment.pose_times.size() * sizeof(float), 0u,
        [&segment](std::ostream& output) { return WriteFloatVector(output, segment.pose_times); }, document, layout,
        &time_view);
    if (result != GlbError::Success) return result;
    const std::size_t time_accessor = AddAccessor(time_view, 0u, kGltfComponentFloat, segment.pose_times.size(),
                                                  "SCALAR", nlohmann::json::array({segment.pose_times.front()}),
                                                  nlohmann::json::array({segment.pose_times.back()}), document);

    for (std::size_t joint = 0u; joint < mesh.joint_count; ++joint) {
      const GlbJointSamples& samples = segment.joint_samples[joint];
      std::size_t translation_view = 0u;
      result = AddBufferView(
          samples.translations.size() * sizeof(float), 0u,
          [&samples](std::ostream& output) { return WriteFloatVector(output, samples.translations); }, document, layout,
          &translation_view);
      if (result != GlbError::Success) return result;
      const std::size_t translation_accessor = AddAccessor(
          translation_view, 0u, kGltfComponentFloat, segment.pose_times.size(), "VEC3", nullptr, nullptr, document);
      const std::size_t translation_sampler = animation["samplers"].size();
      animation["samplers"].push_back(
          {{"input", time_accessor}, {"output", translation_accessor}, {"interpolation", "LINEAR"}});
      animation["channels"].push_back(
          {{"sampler", translation_sampler}, {"target", {{"node", joint_nodes[joint]}, {"path", "translation"}}}});

      std::size_t rotation_view = 0u;
      result = AddBufferView(
          samples.rotations.size() * sizeof(float), 0u,
          [&samples](std::ostream& output) { return WriteFloatVector(output, samples.rotations); }, document, layout,
          &rotation_view);
      if (result != GlbError::Success) return result;
      const std::size_t rotation_accessor = AddAccessor(rotation_view, 0u, kGltfComponentFloat,
                                                        segment.pose_times.size(), "VEC4", nullptr, nullptr, document);
      const std::size_t rotation_sampler = animation["samplers"].size();
      animation["samplers"].push_back(
          {{"input", time_accessor}, {"output", rotation_accessor}, {"interpolation", "LINEAR"}});
      animation["channels"].push_back(
          {{"sampler", rotation_sampler}, {"target", {{"node", joint_nodes[joint]}, {"path", "rotation"}}}});
    }

    std::vector<float> visibility_times;
    std::vector<float> visibility_scales;
    auto append_scale = [&visibility_times, &visibility_scales](float time, float scale) {
      if (!visibility_times.empty() && visibility_times.back() == time) {
        visibility_scales[visibility_scales.size() - 3u] = scale;
        visibility_scales[visibility_scales.size() - 2u] = scale;
        visibility_scales[visibility_scales.size() - 1u] = scale;
        return;
      }
      visibility_times.push_back(time);
      visibility_scales.insert(visibility_scales.end(), {scale, scale, scale});
    };
    if (segment.start_time > 0.0f) append_scale(0.0f, 0.0f);
    append_scale(segment.start_time, 1.0f);
    if (segment.has_inactive_time) append_scale(segment.inactive_time, 0.0f);
    append_scale(state.last_serialized_time, segment.active ? 1.0f : 0.0f);
    for (std::size_t index = 1u; index < visibility_times.size(); ++index) {
      if (!(visibility_times[index] > visibility_times[index - 1u])) {
        return GlbError::InvalidAnimation;
      }
    }

    std::size_t scale_time_view = 0u;
    result = AddBufferView(
        visibility_times.size() * sizeof(float), 0u,
        [visibility_times](std::ostream& output) { return WriteFloatVector(output, visibility_times); }, document,
        layout, &scale_time_view);
    if (result != GlbError::Success) return result;
    const std::size_t scale_time_accessor = AddAccessor(
        scale_time_view, 0u, kGltfComponentFloat, visibility_times.size(), "SCALAR",
        nlohmann::json::array({visibility_times.front()}), nlohmann::json::array({visibility_times.back()}), document);
    std::size_t scale_view = 0u;
    result = AddBufferView(
        visibility_scales.size() * sizeof(float), 0u,
        [visibility_scales](std::ostream& output) { return WriteFloatVector(output, visibility_scales); }, document,
        layout, &scale_view);
    if (result != GlbError::Success) return result;
    const std::size_t scale_accessor =
        AddAccessor(scale_view, 0u, kGltfComponentFloat, visibility_times.size(), "VEC3", nullptr, nullptr, document);
    const std::size_t scale_sampler = animation["samplers"].size();
    animation["samplers"].push_back(
        {{"input", scale_time_accessor}, {"output", scale_accessor}, {"interpolation", "STEP"}});
    animation["channels"].push_back(
        {{"sampler", scale_sampler}, {"target", {{"node", segment_root_node}, {"path", "scale"}}}});
  }

  std::size_t aligned_length = 0u;
  if (!Align4(layout->byte_length, &aligned_length) || aligned_length > std::numeric_limits<std::uint32_t>::max()) {
    return GlbError::SizeOverflow;
  }
  layout->byte_length = aligned_length;
  (*document)["buffers"] = nlohmann::json::array({{{"byteLength", layout->byte_length}}});
  (*document)["animations"].push_back(std::move(animation));
  (*document)["scenes"].push_back({{"nodes", scene_nodes}});
  return GlbError::Success;
}

static GlbError WriteGlb(const GlbExporterState& state, const nlohmann::json& document, const GlbBinaryLayout& layout,
                         std::uint64_t* output_byte_count) {
  const std::size_t binary_byte_count = state.segments.empty() ? 0u : layout.byte_length;
  const BodyPoseGlbMeshAssetError result = WriteBodyPoseGlbContainer(
      state.config.output_path, document.dump(), binary_byte_count,
      [&layout](std::ostream& output) {
        std::size_t cursor = 0u;
        for (const GlbBufferViewPayload& view : layout.views) {
          if (view.byte_offset < cursor || !WriteZeros(output, view.byte_offset - cursor) || !view.writer(output)) {
            return false;
          }
          cursor = view.byte_offset + view.byte_length;
        }
        return cursor <= layout.byte_length && WriteZeros(output, layout.byte_length - cursor);
      },
      output_byte_count);
  switch (result) {
    case BodyPoseGlbMeshAssetError::Success:
      return GlbError::Success;
    case BodyPoseGlbMeshAssetError::SizeOverflow:
      return GlbError::SizeOverflow;
    case BodyPoseGlbMeshAssetError::FileIo:
      return GlbError::FileIo;
    case BodyPoseGlbMeshAssetError::OutOfMemory:
      return GlbError::OutOfMemory;
    default:
      return GlbError::InternalError;
  }
}

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
/// Function definitions                                                                                             ///
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

const char* BodyPoseGlbExporterErrorString(BodyPoseGlbExporterError error) noexcept {
  switch (error) {
    case BodyPoseGlbExporterError::Success:
      return "success";
    case BodyPoseGlbExporterError::InvalidOutputPath:
      return "output path must end in .glb";
    case BodyPoseGlbExporterError::InvalidConfiguration:
      return "invalid camera or timing configuration";
    case BodyPoseGlbExporterError::InvalidMeshMetadata:
      return "invalid mesh topology or skin metadata";
    case BodyPoseGlbExporterError::InvalidState:
      return "operation is invalid in the current exporter state";
    case BodyPoseGlbExporterError::NonMonotonicFrame:
      return "source frame IDs must be strictly increasing";
    case BodyPoseGlbExporterError::InvalidTimestamp:
      return "frame timestamps are not representable as increasing float32 values";
    case BodyPoseGlbExporterError::InvalidFrameData:
      return "invalid ready-frame extents or values";
    case BodyPoseGlbExporterError::DuplicateTrackingId:
      return "ready frame contains a duplicate tracking ID";
    case BodyPoseGlbExporterError::InvalidTransform:
      return "invalid bind or pose transform";
    case BodyPoseGlbExporterError::InvalidAnimation:
      return "invalid animation timeline";
    case BodyPoseGlbExporterError::SizeOverflow:
      return "GLB size exceeds a representable limit";
    case BodyPoseGlbExporterError::FileIo:
      return "GLB file I/O failed";
    case BodyPoseGlbExporterError::OutOfMemory:
      return "memory allocation failed";
    case BodyPoseGlbExporterError::InternalError:
      return "unexpected exporter failure";
  }
  return "unknown exporter failure";
}

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
/// Member definitions                                                                                               ///
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

BodyPoseGlbExporter::BodyPoseGlbExporter() : m_impl(new Impl) {}

BodyPoseGlbExporter::~BodyPoseGlbExporter() { Abort(); }

BodyPoseGlbExporterError BodyPoseGlbExporter::Initialize(const BodyPoseGlbExporterConfig& config) {
  try {
    Abort();
    m_impl->state = {};
    if (!HasGlbExtension(config.output_path)) return GlbError::InvalidOutputPath;
    if (!std::isfinite(config.frames_per_second) || config.frames_per_second <= 0.0 || config.image_width == 0u ||
        config.image_height == 0u || !std::isfinite(config.focal_length_pixels) || config.focal_length_pixels <= 0.0) {
      return GlbError::InvalidConfiguration;
    }
    const GlbError metadata_result = ValidateMetadata(config.mesh);
    if (metadata_result != GlbError::Success) return metadata_result;
    m_impl->state.config = config;
    m_impl->state.initialized = true;
    return GlbError::Success;
  } catch (const std::bad_alloc&) {
    return GlbError::OutOfMemory;
  } catch (...) {
    return GlbError::InternalError;
  }
}

BodyPoseGlbExporterError BodyPoseGlbExporter::AppendFrame(const BodyPoseGlbFrameData& frame) {
  const auto begin = std::chrono::steady_clock::now();
  try {
    GlbExporterState& state = m_impl->state;
    if (!state.initialized || state.finalized) return GlbError::InvalidState;
    if (state.has_ready_frame && frame.source_frame_id <= state.last_source_frame_id) {
      return GlbError::NonMonotonicFrame;
    }

    const std::uint64_t first_frame = state.has_ready_frame ? state.first_source_frame_id : frame.source_frame_id;
    const double timestamp_double =
        static_cast<double>(frame.source_frame_id - first_frame) / state.config.frames_per_second;
    const float timestamp = static_cast<float>(timestamp_double);
    if (!std::isfinite(timestamp) || timestamp < 0.0f ||
        (state.has_ready_frame && !(timestamp > state.last_serialized_time))) {
      return GlbError::InvalidTimestamp;
    }

    std::vector<GlbValidatedBody> bodies;
    const GlbError frame_result = ValidateFrame(state, frame, timestamp, &bodies);
    if (frame_result != GlbError::Success) return frame_result;

    if (state.config.freeze_bind_shape) {
      for (GlbValidatedBody& body : bodies) {
        const auto track_entry = state.tracks.find(body.tracking_id);
        if (track_entry == state.tracks.end() ||
            track_entry->second.active_segment == std::numeric_limits<std::size_t>::max()) {
          continue;
        }
        const GlbTrackSegment& segment = state.segments[track_entry->second.active_segment];
        if (!BindPayloadMatches(segment, body) && !RebasePoseSamples(segment, state.config.mesh.joint_parents, &body)) {
          return GlbError::InvalidTransform;
        }
      }
    }

    std::set<std::uint32_t> present_ids;
    for (const GlbValidatedBody& body : bodies) present_ids.insert(body.tracking_id);
    for (auto& entry : state.tracks) {
      GlbTrackState& track = entry.second;
      if (track.active_segment != std::numeric_limits<std::size_t>::max() && present_ids.count(entry.first) == 0u) {
        GlbTrackSegment& segment = state.segments[track.active_segment];
        segment.active = false;
        segment.has_inactive_time = true;
        segment.inactive_time = timestamp;
        track.active_segment = std::numeric_limits<std::size_t>::max();
      }
    }

    for (const GlbValidatedBody& body : bodies) {
      GlbTrackState& track = state.tracks[body.tracking_id];
      bool start_segment = track.active_segment == std::numeric_limits<std::size_t>::max();
      if (!start_segment && !state.config.freeze_bind_shape &&
          !BindPayloadMatches(state.segments[track.active_segment], body)) {
        GlbTrackSegment& previous = state.segments[track.active_segment];
        previous.active = false;
        previous.has_inactive_time = true;
        previous.inactive_time = timestamp;
        start_segment = true;
      }
      if (start_segment) {
        GlbTrackSegment segment;
        segment.tracking_id = body.tracking_id;
        segment.ordinal = track.next_ordinal++;
        segment.first_source_frame_id = frame.source_frame_id;
        segment.last_source_frame_id = frame.source_frame_id;
        segment.start_time = timestamp;
        segment.bind_vertices = body.bind_vertices;
        segment.bind_transforms = body.bind_transforms;
        segment.joint_samples.resize(state.config.mesh.joint_count);
        state.segments.push_back(std::move(segment));
        track.active_segment = state.segments.size() - 1u;
      }
      GlbTrackSegment& segment = state.segments[track.active_segment];
      segment.last_source_frame_id = frame.source_frame_id;
      AppendPoseSamples(body, timestamp, &segment);
    }

    if (!state.has_ready_frame) state.first_source_frame_id = frame.source_frame_id;
    state.last_source_frame_id = frame.source_frame_id;
    state.last_serialized_time = timestamp;
    state.has_ready_frame = true;
    ++state.stats.ready_frame_count;
    state.stats.animated_body_frame_count += bodies.size();
    const auto end = std::chrono::steady_clock::now();
    state.stats.capture_milliseconds += std::chrono::duration<double, std::milli>(end - begin).count();
    return GlbError::Success;
  } catch (const std::bad_alloc&) {
    m_impl->state.initialized = false;
    return GlbError::OutOfMemory;
  } catch (...) {
    m_impl->state.initialized = false;
    return GlbError::InternalError;
  }
}

BodyPoseGlbExporterError BodyPoseGlbExporter::Finalize(BodyPoseGlbExporterStats* stats) {
  const auto begin = std::chrono::steady_clock::now();
  try {
    GlbExporterState& state = m_impl->state;
    if (!state.initialized || state.finalized) return GlbError::InvalidState;
    for (const GlbTrackSegment& segment : state.segments) {
      for (std::size_t index = 0u; index < segment.pose_times.size(); ++index) {
        if (!std::isfinite(segment.pose_times[index]) || segment.pose_times[index] < 0.0f ||
            (index != 0u && !(segment.pose_times[index] > segment.pose_times[index - 1u]))) {
          return GlbError::InvalidAnimation;
        }
      }
    }

    nlohmann::json document;
    GlbBinaryLayout layout;
    GlbError result = BuildDocument(state, &document, &layout);
    if (result == GlbError::Success) {
      result = WriteGlb(state, document, layout, &state.stats.output_byte_count);
    }
    if (result != GlbError::Success) {
      Abort();
      return result;
    }
    state.stats.track_count = static_cast<std::uint32_t>(state.tracks.size());
    state.stats.segment_count = static_cast<std::uint32_t>(state.segments.size());
    const auto end = std::chrono::steady_clock::now();
    state.stats.finalization_milliseconds = std::chrono::duration<double, std::milli>(end - begin).count();
    state.finalized = true;
    if (stats != nullptr) *stats = state.stats;
    return GlbError::Success;
  } catch (const std::bad_alloc&) {
    Abort();
    return GlbError::OutOfMemory;
  } catch (...) {
    Abort();
    return GlbError::InternalError;
  }
}

void BodyPoseGlbExporter::Abort() noexcept {
  if (m_impl != nullptr) m_impl->state.initialized = false;
}
