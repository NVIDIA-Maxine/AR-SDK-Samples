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

#ifndef UTILS_BODYPOSEGLBMESHASSET_H_
#define UTILS_BODYPOSEGLBMESHASSET_H_

#include <cstdint>
#include <functional>
#include <ostream>
#include <string>
#include <vector>

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
/// Types                                                                                                            ///
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

//! Immutable mesh and skin metadata copied from the public 3D Body Pose API or canonical asset.
struct BodyPoseGlbMeshMetadata {
  std::uint32_t vertex_count = 0u;              //!< Number of vertices in one mesh.
  std::uint32_t triangle_count = 0u;            //!< Number of mesh triangles.
  std::uint32_t joint_count = 0u;               //!< Number of joints in the skin palette.
  std::uint32_t influences_per_vertex = 0u;     //!< Fixed sparse influence count for one vertex.
  std::vector<std::uint32_t> triangle_indices;  //!< Three vertex indices per triangle.
  std::vector<std::uint32_t> joint_parents;     //!< Parent palette slot for every skin joint.
  std::vector<std::uint32_t> joint_indices;     //!< Sparse joint indices, vertex-major.
  std::vector<float> joint_weights;             //!< Sparse joint weights, vertex-major.
};

//! Provenance hashes embedded in the canonical SOMA mesh asset.
struct BodyPoseGlbStaticAssetProvenance {
  std::string aggregate_sha256;           //!< Aggregate generated mesh-data hash.
  std::string topology_sha256;            //!< Triangle-topology hash.
  std::string skinning_parent_sha256;     //!< Skinning-parent table hash.
  std::string skinning_index_sha256;      //!< Sparse skinning-index table hash.
  std::string skinning_weight_sha256;     //!< Sparse skinning-weight table hash.
  std::string texture_coordinate_sha256;  //!< Texture-coordinate table hash.
  std::string triangle_uv_index_sha256;   //!< Triangle UV-index table hash.
  std::string joint_orient_sha256;        //!< T-pose-basis joint-orientation table hash.
};

//! Complete immutable contents of the canonical 3D Body Pose mesh asset.
struct BodyPoseGlbStaticAsset {
  BodyPoseGlbMeshMetadata mesh;                      //!< Topology and exact sparse skinning metadata.
  std::vector<float> texture_coordinates;            //!< `[texture_coordinate_count, 2]` authored UV values.
  std::vector<std::uint32_t> triangle_uv_indices;    //!< `[triangle_count, 3]` authored UV indices.
  std::vector<float> t_pose_basis_joint_orient;      //!< `[joint_count, 3, 3]` row-major orientation matrices.
  std::vector<float> generic_bind_vertices;          //!< `[vertex_count, 3]` root-local generic bind surface.
  std::vector<float> generic_bind_joint_transforms;  //!< `[joint_count, 4, 4]` row-major global bind transforms.
  std::string revision;                              //!< Pinned SOMA mesh-data revision.
  std::string payload_sha256;                        //!< Canonical raw-payload hash read from or written to GLB.
  BodyPoseGlbStaticAssetProvenance provenance;       //!< Source-table provenance hashes.
};

//! Result code returned by canonical mesh-asset operations.
enum class BodyPoseGlbMeshAssetError : std::uint32_t {
  Success = 0u,            //!< Operation completed successfully.
  InvalidArgument = 1u,    //!< A required path or output pointer is invalid.
  InvalidContainer = 2u,   //!< GLB framing, chunk layout, or JSON is invalid.
  IncompatibleAsset = 3u,  //!< Revision, provenance, or standard glTF structure is incompatible.
  InvalidMetadata = 4u,    //!< A required metadata accessor or value is invalid.
  IntegrityFailure = 5u,   //!< Canonical raw-payload integrity validation failed.
  SizeOverflow = 6u,       //!< A required byte or element extent is not representable.
  FileIo = 7u,             //!< File read, write, or replacement failed.
  OutOfMemory = 8u,        //!< Memory allocation failed.
  InternalError = 9u,      //!< An unexpected asset operation failure occurred.
};

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
/// Function declarations                                                                                           ///
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

//! Returns a user-facing description for a canonical mesh-asset result code.
//! \param[in]     error Asset result code.
//! \return Static error description.
const char* BodyPoseGlbMeshAssetErrorString(BodyPoseGlbMeshAssetError error) noexcept;

//! Writes one deterministic canonical SOMA mesh GLB through an adjacent temporary file.
//! \param[in]     path  UTF-8 final `.glb` output path.
//! \param[in]     asset Complete canonical asset values.
//! \return Asset result code.
BodyPoseGlbMeshAssetError WriteBodyPoseGlbStaticAsset(const std::string& path, const BodyPoseGlbStaticAsset& asset);

//! Transactionally loads and validates one canonical SOMA mesh GLB.
//! \param[in]     path  UTF-8 canonical `.glb` input path.
//! \param[out]    asset Loaded asset, replaced only after complete validation.
//! \return Asset result code.
BodyPoseGlbMeshAssetError LoadBodyPoseGlbStaticAsset(const std::string& path, BodyPoseGlbStaticAsset* asset);

//! Writes one deterministic GLB 2.0 container through an adjacent temporary file.
//! \param[in]     path              UTF-8 final `.glb` output path.
//! \param[in]     json              Unpadded JSON document text.
//! \param[in]     binary_byte_count Padded BIN payload size, or zero for a JSON-only container.
//! \param[in]     write_binary      Callback that writes the BIN payload when present.
//! \param[out]    output_byte_count Complete GLB size on success, or null.
//! \return Asset result code.
BodyPoseGlbMeshAssetError WriteBodyPoseGlbContainer(const std::string& path, const std::string& json,
                                                    std::size_t binary_byte_count,
                                                    const std::function<bool(std::ostream&)>& write_binary,
                                                    std::uint64_t* output_byte_count);

//! Generates smooth normals for an indexed triangle mesh.
//! \param[in]     positions        Flattened `[vertex, xyz]` positions.
//! \param[in]     triangle_indices Flattened triangle indices.
//! \param[out]    normals          Flattened `[vertex, xyz]` unit normals.
//! \return true when all extents and generated values are valid.
bool BuildBodyPoseGlbSmoothNormals(const std::vector<float>& positions,
                                   const std::vector<std::uint32_t>& triangle_indices, std::vector<float>* normals);

#endif  // UTILS_BODYPOSEGLBMESHASSET_H_
