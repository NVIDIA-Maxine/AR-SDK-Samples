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

#include "bodyPoseGlbMeshAsset.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <limits>
#include <memory>
#include <set>
#include <sstream>
#include <streambuf>
#include <utility>

#include "glm/gtc/matrix_inverse.hpp"
#include "glm/mat4x4.hpp"
#include "glm/vec3.hpp"
#include "nlohmann/json.hpp"

#if defined(_WIN32)
#include <fcntl.h>
#include <io.h>
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
/// Constants                                                                                                        ///
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static constexpr std::uint32_t kGlbMagic = 0x46546c67u;                 //!< Little-endian ASCII `glTF` signature.
static constexpr std::uint32_t kGlbVersion = 2u;                        //!< Binary glTF container version.
static constexpr std::uint32_t kGlbJsonChunkType = 0x4e4f534au;         //!< Little-endian ASCII `JSON` chunk type.
static constexpr std::uint32_t kGlbBinChunkType = 0x004e4942u;          //!< Little-endian ASCII `BIN` chunk type.
static constexpr std::uint32_t kGltfComponentUnsignedByte = 5121u;      //!< glTF unsigned-byte component type.
static constexpr std::uint32_t kGltfComponentUnsignedInt = 5125u;       //!< glTF unsigned-int component type.
static constexpr std::uint32_t kGltfComponentFloat = 5126u;             //!< glTF float component type.
static constexpr std::uint32_t kGltfArrayBufferTarget = 34962u;         //!< glTF vertex-buffer target.
static constexpr std::uint32_t kGltfElementArrayBufferTarget = 34963u;  //!< glTF index-buffer target.
static constexpr std::size_t kVertexCount = 4505u;                      //!< Canonical SOMA vertex count.
static constexpr std::size_t kTriangleCount = 9006u;                    //!< Canonical SOMA triangle count.
static constexpr std::size_t kJointCount = 78u;                         //!< Canonical SOMA skin joint count.
static constexpr std::size_t kInfluenceCount = 12u;                     //!< Authored sparse influences per vertex.
static constexpr std::size_t kTextureCoordinateCount = 5310u;           //!< Authored texture-coordinate count.
static constexpr std::size_t kMatrix4ElementCount = 16u;                //!< Elements in one 4x4 matrix.
static constexpr std::size_t kMatrix3ElementCount = 9u;                 //!< Elements in one 3x3 matrix.
static constexpr double kRigidRotationTolerance = 1.0e-3;               //!< Rigid rotation validation tolerance.
static constexpr double kRigidAffineTolerance = 1.0e-5;                 //!< Affine row validation tolerance.
static constexpr double kWeightSumTolerance = 1.0e-5;                   //!< Sparse weight-row validation tolerance.
static constexpr char kMetadataName[] = "NVIDIA_body_pose_mesh_metadata";
static constexpr char kRevision[] = "soma-0.1.0-mesh-data-v1";
static constexpr char kCoordinateSpace[] = "sdk_authored_bind_model_space_meters";
static constexpr char kMatrixLayout[] = "row_major";
static constexpr char kPayloadDomain[] = "soma-0.1.0-mesh-payload-v1";
static constexpr char kPayloadSha256[] = "58ee4b912fac9dab286fdcd0402f6200aa50531d7ec2c10edf7605d994b10ac9";
static constexpr char kAggregateSha256[] = "79f2671ec9daf6235b10d44a7e1beb65bc4795737bf1a61ff125db59e441037d";
static constexpr char kTopologySha256[] = "47b8d6f05097cc717b375744c130f0d330287bad222541cfca59fcbe9e1c2b91";
static constexpr char kSkinningParentSha256[] = "f1526e81332080f219188843e7261d564387072e297155347fdeaf4c2d94a3de";
static constexpr char kSkinningIndexSha256[] = "3568af3b205904657bcddfce4125a5ccbc4c123cc23ac8ae5e14f6114bb9fd6a";
static constexpr char kSkinningWeightSha256[] = "bc93ff39a7ededd3e62184e0158afab79b4cf0ea7f27318d92f3b39d8cf9ef5a";
static constexpr char kTextureCoordinateSha256[] = "3b16e94d0aa3f854dc1ad764919283c99acadd78835caebcbc9f8dc8a9c6559e";
static constexpr char kTriangleUvIndexSha256[] = "c77e7ba86e23361b5ee897882c200f0fc55cdf67aafd75bf4444ee3ae78bd807";
static constexpr char kJointOrientSha256[] = "7a48eacedd7c4eaacddc41f1dd45c7b4f38e826056cac23536ea4e610717f2f5";

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
/// Types                                                                                                            ///
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

using GlbAssetError = BodyPoseGlbMeshAssetError;
using GlbMatrix4d = glm::dmat4;

//! Closes an owned C file when serialization exits normally or through an exception.
struct GlbFileCloser {
  //! Close an owned file.
  //! \param[in] file File to close, or null.
  void operator()(std::FILE* file) const noexcept;
};

//! Adapts an exclusively created C file to the stream interface used by GLB payload writers.
class GlbFileStreamBuffer final : public std::streambuf {
 public:
  //! Wraps a non-null file without taking ownership.
  //! \param[in] file Destination file.
  explicit GlbFileStreamBuffer(std::FILE* file) noexcept;

  //! Returns the number of bytes written through this buffer.
  std::uint64_t bytesWritten() const noexcept;

 protected:
  std::streamsize xsputn(const char* values, std::streamsize count) override;
  int_type overflow(int_type value) override;
  int sync() override;

 private:
  std::FILE* m_file = nullptr;
  std::uint64_t m_bytesWritten = 0u;
};

//! Incremental SHA-256 state used for canonical payload verification.
struct Sha256State {
  std::array<std::uint32_t, 8u> hash = {
      {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au, 0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u}};
  std::array<std::uint8_t, 64u> block = {};
  std::uint64_t total_bytes = 0u;
  std::size_t block_bytes = 0u;
};

//! GLB data and parsed JSON used by the narrow canonical reader.
struct GlbParsedDocument {
  std::vector<std::uint8_t> bytes;
  nlohmann::json json;
  std::size_t bin_offset = 0u;
  std::size_t bin_length = 0u;
};

//! Byte interval occupied by one required raw metadata accessor.
struct GlbAccessorRange {
  std::size_t begin = 0u;
  std::size_t end = 0u;
};

//! Binary payload builder for deterministic static GLB assembly.
struct GlbStaticBuilder {
  nlohmann::json document;
  std::vector<std::uint8_t> binary;
};

//! One top-four influence retained for portable glTF skinning.
struct GlbInfluence {
  std::uint32_t joint = 0u;
  float weight = 0.0f;
};

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
/// Static declarations                                                                                              ///
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

//! Adds two sizes with overflow detection.
static bool CheckedAdd(std::size_t left, std::size_t right, std::size_t* result);

//! Multiplies two sizes with overflow detection.
static bool CheckedMultiply(std::size_t left, std::size_t right, std::size_t* result);

//! Reads one little-endian uint32 from a bounded byte array.
static bool ReadU32(const std::vector<std::uint8_t>& bytes, std::size_t offset, std::uint32_t* value);

//! Appends one little-endian uint32 to a byte array.
static void AppendU32(std::uint32_t value, std::vector<std::uint8_t>* bytes);

//! Appends one little-endian float32 to a byte array.
static void AppendFloat(float value, std::vector<std::uint8_t>* bytes);

//! Returns a unique adjacent temporary output path.
static std::string MakeTemporaryPath(const std::string& output_path);

//! Removes one UTF-8 filesystem path.
static bool RemoveFile(const std::string& path);

#if defined(_WIN32)
//! Converts a UTF-8 filesystem path to UTF-16 for Windows filesystem APIs.
static bool Utf8ToWidePath(const std::string& path, std::wstring* wide_path);
#endif

//! Atomically replaces the final path with a completed adjacent temporary file.
static bool ReplaceOutputFile(const std::string& temporary_path, const std::string& output_path);

//! Opens one UTF-8 path for binary reading.
static std::FILE* OpenFileForRead(const std::string& path);

//! Exclusively creates an exporter-owned temporary file, retrying name collisions.
static bool CreateTemporaryOutputFile(const std::string& output_path, std::string* temporary_path, std::FILE** output);

//! Rotates a 32-bit integer right.
static std::uint32_t RotateRight(std::uint32_t value, std::uint32_t count);

//! Compresses one complete SHA-256 block.
static void TransformSha256(const std::uint8_t* block, Sha256State* state);

//! Adds bytes to an incremental SHA-256 calculation.
static void UpdateSha256(const void* values, std::size_t byte_count, Sha256State* state);

//! Finalizes a SHA-256 calculation as lower-case hexadecimal.
static std::string FinalizeSha256(Sha256State state);

//! Adds uint32 values to SHA-256 in canonical little-endian form.
static void UpdateSha256U32(const std::vector<std::uint32_t>& values, Sha256State* state);

//! Adds float32 values to SHA-256 in canonical little-endian form.
static void UpdateSha256F32(const std::vector<float>& values, Sha256State* state);

//! Computes the canonical raw-payload hash.
static std::string ComputePayloadSha256(const BodyPoseGlbStaticAsset& asset);

//! Checks that all float values are finite.
static bool IsFiniteArray(const std::vector<float>& values);

//! Converts a row-major SDK transform to a GLM matrix.
static GlbMatrix4d ReadSdkMatrix(const float* values);

//! Validates one row-major rigid affine transform.
static bool IsRigidTransform(const float* values);

//! Validates all canonical static metadata and its pinned provenance.
static GlbAssetError ValidateStaticAsset(const BodyPoseGlbStaticAsset& asset, bool require_payload_hash);

//! Generates smooth bind-pose normals in authored model space.
static bool BuildSmoothNormals(const BodyPoseGlbStaticAsset& asset, std::vector<float>* normals);

//! Builds the deterministic portable top-four skinning table.
static bool BuildTopFourSkin(const BodyPoseGlbStaticAsset& asset, std::vector<std::uint8_t>* joints,
                             std::vector<float>* weights);

//! Aligns the binary payload and appends a buffer view.
static std::size_t AddBufferView(std::uint32_t target, GlbStaticBuilder* builder);

//! Completes the current buffer view after payload values have been appended.
static void FinishBufferView(std::size_t view_index, GlbStaticBuilder* builder);

//! Adds one accessor for a complete buffer view.
static std::size_t AddAccessor(std::size_t view_index, std::uint32_t component_type, std::size_t count,
                               const char* type, const nlohmann::json* minimum, const nlohmann::json* maximum,
                               GlbStaticBuilder* builder);

//! Builds the canonical GLB JSON and BIN payloads.
static GlbAssetError BuildStaticDocument(const BodyPoseGlbStaticAsset& asset, GlbStaticBuilder* builder);

//! Parses and validates the canonical two-chunk GLB container.
static GlbAssetError ParseContainer(const std::string& path, GlbParsedDocument* document);

//! Resolves and validates one dense, unstrided metadata accessor.
static GlbAssetError ResolveAccessor(const GlbParsedDocument& document, std::size_t accessor_index,
                                     std::uint32_t component_type, std::size_t count, const char* type,
                                     GlbAccessorRange* range);

//! Reads uint32 values from one validated accessor.
static void ReadU32Accessor(const GlbParsedDocument& document, const GlbAccessorRange& range, std::size_t count,
                            std::vector<std::uint32_t>* values);

//! Reads float32 values from one validated accessor.
static void ReadF32Accessor(const GlbParsedDocument& document, const GlbAccessorRange& range, std::size_t count,
                            std::vector<float>* values);

//! Rejects partial overlap among required metadata accessors.
static bool HasInvalidOverlap(const std::vector<GlbAccessorRange>& ranges);

//! Validates the portable standard glTF mesh and skin structure.
static bool ValidateStandardScene(const nlohmann::json& document);

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
/// Static definitions                                                                                               ///
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

void GlbFileCloser::operator()(std::FILE* file) const noexcept {
  if (file != nullptr) std::fclose(file);
}

GlbFileStreamBuffer::GlbFileStreamBuffer(std::FILE* file) noexcept : m_file(file) {}

std::uint64_t GlbFileStreamBuffer::bytesWritten() const noexcept { return m_bytesWritten; }

std::streamsize GlbFileStreamBuffer::xsputn(const char* values, std::streamsize count) {
  if (m_file == nullptr || values == nullptr || count <= 0) return 0;
  const std::size_t requested = static_cast<std::size_t>(count);
  const std::size_t written = std::fwrite(values, 1u, requested, m_file);
  m_bytesWritten += written;
  return static_cast<std::streamsize>(written);
}

GlbFileStreamBuffer::int_type GlbFileStreamBuffer::overflow(int_type value) {
  if (traits_type::eq_int_type(value, traits_type::eof())) return traits_type::not_eof(value);
  const char byte = traits_type::to_char_type(value);
  if (m_file == nullptr || std::fwrite(&byte, 1u, 1u, m_file) != 1u) return traits_type::eof();
  ++m_bytesWritten;
  return value;
}

int GlbFileStreamBuffer::sync() { return m_file != nullptr && std::fflush(m_file) == 0 ? 0 : -1; }

static bool CheckedAdd(std::size_t left, std::size_t right, std::size_t* result) {
  if (result == nullptr || left > std::numeric_limits<std::size_t>::max() - right) return false;
  *result = left + right;
  return true;
}

static bool CheckedMultiply(std::size_t left, std::size_t right, std::size_t* result) {
  if (result == nullptr || (left != 0u && right > std::numeric_limits<std::size_t>::max() / left)) return false;
  *result = left * right;
  return true;
}

static bool ReadU32(const std::vector<std::uint8_t>& bytes, std::size_t offset, std::uint32_t* value) {
  if (value == nullptr || offset > bytes.size() || bytes.size() - offset < 4u) return false;
  *value = static_cast<std::uint32_t>(bytes[offset]) | (static_cast<std::uint32_t>(bytes[offset + 1u]) << 8u) |
           (static_cast<std::uint32_t>(bytes[offset + 2u]) << 16u) |
           (static_cast<std::uint32_t>(bytes[offset + 3u]) << 24u);
  return true;
}

static void AppendU32(std::uint32_t value, std::vector<std::uint8_t>* bytes) {
  bytes->push_back(static_cast<std::uint8_t>(value));
  bytes->push_back(static_cast<std::uint8_t>(value >> 8u));
  bytes->push_back(static_cast<std::uint8_t>(value >> 16u));
  bytes->push_back(static_cast<std::uint8_t>(value >> 24u));
}

static void AppendFloat(float value, std::vector<std::uint8_t>* bytes) {
  std::uint32_t bits = 0u;
  std::memcpy(&bits, &value, sizeof(bits));
  AppendU32(bits, bytes);
}

static std::string MakeTemporaryPath(const std::string& output_path) {
  static std::atomic<std::uint64_t> sequence{0u};
#if defined(_WIN32)
  const std::uint64_t process_id = GetCurrentProcessId();
#else
  const std::uint64_t process_id = static_cast<std::uint64_t>(getpid());
#endif
  return output_path + ".tmp." + std::to_string(process_id) + "." +
         std::to_string(sequence.fetch_add(1u, std::memory_order_relaxed));
}

static bool RemoveFile(const std::string& path) {
#if defined(_WIN32)
  std::wstring wide_path;
  if (!Utf8ToWidePath(path, &wide_path)) return false;
  if (DeleteFileW(wide_path.c_str()) != FALSE) return true;
  return GetLastError() == ERROR_FILE_NOT_FOUND;
#else
  if (std::remove(path.c_str()) == 0) return true;
  return errno == ENOENT;
#endif
}

#if defined(_WIN32)
static bool Utf8ToWidePath(const std::string& path, std::wstring* wide_path) {
  if (wide_path == nullptr) return false;
  const int length = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, path.c_str(), -1, nullptr, 0);
  if (length <= 0) return false;
  std::wstring converted(static_cast<std::size_t>(length), L'\0');
  if (MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, path.c_str(), -1, &converted[0], length) != length) {
    return false;
  }
  converted.resize(static_cast<std::size_t>(length - 1));
  *wide_path = std::move(converted);
  return true;
}
#endif

static bool ReplaceOutputFile(const std::string& temporary_path, const std::string& output_path) {
#if defined(_WIN32)
  std::wstring wide_temporary_path;
  std::wstring wide_output_path;
  return Utf8ToWidePath(temporary_path, &wide_temporary_path) && Utf8ToWidePath(output_path, &wide_output_path) &&
         MoveFileExW(wide_temporary_path.c_str(), wide_output_path.c_str(), MOVEFILE_REPLACE_EXISTING) != FALSE;
#else
  return std::rename(temporary_path.c_str(), output_path.c_str()) == 0;
#endif
}

static std::FILE* OpenFileForRead(const std::string& path) {
#if defined(_WIN32)
  std::wstring wide_path;
  return Utf8ToWidePath(path, &wide_path) ? _wfopen(wide_path.c_str(), L"rb") : nullptr;
#else
  return std::fopen(path.c_str(), "rb");
#endif
}

static bool CreateTemporaryOutputFile(const std::string& output_path, std::string* temporary_path, std::FILE** output) {
  static constexpr std::size_t kMaximumAttempts = 64u;
  if (temporary_path == nullptr || output == nullptr) return false;
  *temporary_path = {};
  *output = nullptr;
  for (std::size_t attempt = 0u; attempt < kMaximumAttempts; ++attempt) {
    const std::string candidate = MakeTemporaryPath(output_path);
#if defined(_WIN32)
    std::wstring wide_candidate;
    if (!Utf8ToWidePath(candidate, &wide_candidate)) return false;
    HANDLE handle =
        CreateFileW(wide_candidate.c_str(), GENERIC_WRITE, 0u, nullptr, CREATE_NEW, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (handle == INVALID_HANDLE_VALUE) {
      const DWORD error = GetLastError();
      if (error == ERROR_FILE_EXISTS || error == ERROR_ALREADY_EXISTS) continue;
      return false;
    }
    const int descriptor = _open_osfhandle(reinterpret_cast<intptr_t>(handle), _O_BINARY | _O_WRONLY);
    if (descriptor == -1) {
      CloseHandle(handle);
      RemoveFile(candidate);
      return false;
    }
    std::FILE* file = _fdopen(descriptor, "wb");
    if (file == nullptr) {
      _close(descriptor);
      RemoveFile(candidate);
      return false;
    }
#else
    int flags = O_WRONLY | O_CREAT | O_EXCL;
#if defined(O_CLOEXEC)
    flags |= O_CLOEXEC;
#endif
#if defined(O_NOFOLLOW)
    flags |= O_NOFOLLOW;
#endif
    const mode_t mode = S_IRUSR | S_IWUSR | S_IRGRP | S_IWGRP | S_IROTH | S_IWOTH;
    const int descriptor = open(candidate.c_str(), flags, mode);
    if (descriptor == -1) {
      if (errno == EEXIST) continue;
      return false;
    }
    std::FILE* file = fdopen(descriptor, "wb");
    if (file == nullptr) {
      close(descriptor);
      RemoveFile(candidate);
      return false;
    }
#endif
    *temporary_path = candidate;
    *output = file;
    return true;
  }
  return false;
}

static std::uint32_t RotateRight(std::uint32_t value, std::uint32_t count) {
  return (value >> count) | (value << (32u - count));
}

static void TransformSha256(const std::uint8_t* block, Sha256State* state) {
  static constexpr std::array<std::uint32_t, 64u> kRoundConstants = {{
      0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
      0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
      0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
      0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
      0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
      0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
      0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
      0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u,
  }};
  std::array<std::uint32_t, 64u> words = {};
  for (std::size_t index = 0u; index < 16u; ++index) {
    words[index] = (static_cast<std::uint32_t>(block[index * 4u]) << 24u) |
                   (static_cast<std::uint32_t>(block[index * 4u + 1u]) << 16u) |
                   (static_cast<std::uint32_t>(block[index * 4u + 2u]) << 8u) |
                   static_cast<std::uint32_t>(block[index * 4u + 3u]);
  }
  for (std::size_t index = 16u; index < words.size(); ++index) {
    const std::uint32_t s0 =
        RotateRight(words[index - 15u], 7u) ^ RotateRight(words[index - 15u], 18u) ^ (words[index - 15u] >> 3u);
    const std::uint32_t s1 =
        RotateRight(words[index - 2u], 17u) ^ RotateRight(words[index - 2u], 19u) ^ (words[index - 2u] >> 10u);
    words[index] = words[index - 16u] + s0 + words[index - 7u] + s1;
  }
  std::uint32_t a = state->hash[0u];
  std::uint32_t b = state->hash[1u];
  std::uint32_t c = state->hash[2u];
  std::uint32_t d = state->hash[3u];
  std::uint32_t e = state->hash[4u];
  std::uint32_t f = state->hash[5u];
  std::uint32_t g = state->hash[6u];
  std::uint32_t h = state->hash[7u];
  for (std::size_t index = 0u; index < words.size(); ++index) {
    const std::uint32_t sum1 = RotateRight(e, 6u) ^ RotateRight(e, 11u) ^ RotateRight(e, 25u);
    const std::uint32_t choice = (e & f) ^ ((~e) & g);
    const std::uint32_t temporary1 = h + sum1 + choice + kRoundConstants[index] + words[index];
    const std::uint32_t sum0 = RotateRight(a, 2u) ^ RotateRight(a, 13u) ^ RotateRight(a, 22u);
    const std::uint32_t majority = (a & b) ^ (a & c) ^ (b & c);
    const std::uint32_t temporary2 = sum0 + majority;
    h = g;
    g = f;
    f = e;
    e = d + temporary1;
    d = c;
    c = b;
    b = a;
    a = temporary1 + temporary2;
  }
  state->hash[0u] += a;
  state->hash[1u] += b;
  state->hash[2u] += c;
  state->hash[3u] += d;
  state->hash[4u] += e;
  state->hash[5u] += f;
  state->hash[6u] += g;
  state->hash[7u] += h;
}

static void UpdateSha256(const void* values, std::size_t byte_count, Sha256State* state) {
  const auto* bytes = static_cast<const std::uint8_t*>(values);
  state->total_bytes += byte_count;
  while (byte_count != 0u) {
    const std::size_t copied = std::min(byte_count, state->block.size() - state->block_bytes);
    std::copy(bytes, bytes + copied, state->block.begin() + static_cast<std::ptrdiff_t>(state->block_bytes));
    bytes += copied;
    byte_count -= copied;
    state->block_bytes += copied;
    if (state->block_bytes == state->block.size()) {
      TransformSha256(state->block.data(), state);
      state->block_bytes = 0u;
    }
  }
}

static std::string FinalizeSha256(Sha256State state) {
  const std::uint64_t bit_count = state.total_bytes * 8u;
  const std::uint8_t marker = 0x80u;
  UpdateSha256(&marker, 1u, &state);
  const std::uint8_t zero = 0u;
  while (state.block_bytes != 56u) UpdateSha256(&zero, 1u, &state);
  std::array<std::uint8_t, 8u> length = {};
  for (std::size_t index = 0u; index < length.size(); ++index) {
    length[7u - index] = static_cast<std::uint8_t>(bit_count >> (index * 8u));
  }
  UpdateSha256(length.data(), length.size(), &state);
  std::ostringstream stream;
  stream << std::hex << std::setfill('0');
  for (std::uint32_t word : state.hash) stream << std::setw(8) << word;
  return stream.str();
}

static void UpdateSha256U32(const std::vector<std::uint32_t>& values, Sha256State* state) {
  std::array<std::uint8_t, 4u> bytes = {};
  for (std::uint32_t value : values) {
    bytes[0u] = static_cast<std::uint8_t>(value);
    bytes[1u] = static_cast<std::uint8_t>(value >> 8u);
    bytes[2u] = static_cast<std::uint8_t>(value >> 16u);
    bytes[3u] = static_cast<std::uint8_t>(value >> 24u);
    UpdateSha256(bytes.data(), bytes.size(), state);
  }
}

static void UpdateSha256F32(const std::vector<float>& values, Sha256State* state) {
  std::vector<std::uint32_t> bits(values.size(), 0u);
  for (std::size_t index = 0u; index < values.size(); ++index) {
    std::memcpy(&bits[index], &values[index], sizeof(bits[index]));
  }
  UpdateSha256U32(bits, state);
}

static std::string ComputePayloadSha256(const BodyPoseGlbStaticAsset& asset) {
  Sha256State state;
  UpdateSha256(kPayloadDomain, sizeof(kPayloadDomain), &state);
  UpdateSha256F32(asset.generic_bind_vertices, &state);
  UpdateSha256F32(asset.generic_bind_joint_transforms, &state);
  UpdateSha256U32(asset.mesh.triangle_indices, &state);
  UpdateSha256U32(asset.mesh.joint_parents, &state);
  UpdateSha256U32(asset.mesh.joint_indices, &state);
  UpdateSha256F32(asset.mesh.joint_weights, &state);
  UpdateSha256F32(asset.texture_coordinates, &state);
  UpdateSha256U32(asset.triangle_uv_indices, &state);
  UpdateSha256F32(asset.t_pose_basis_joint_orient, &state);
  return FinalizeSha256(state);
}

static bool IsFiniteArray(const std::vector<float>& values) {
  for (float value : values) {
    if (!std::isfinite(value)) return false;
  }
  return true;
}

static GlbMatrix4d ReadSdkMatrix(const float* values) {
  GlbMatrix4d matrix(1.0);
  for (std::size_t row = 0u; row < 4u; ++row) {
    for (std::size_t column = 0u; column < 4u; ++column) {
      matrix[column][row] = static_cast<double>(values[row * 4u + column]);
    }
  }
  return matrix;
}

static bool IsRigidTransform(const float* values) {
  for (std::size_t index = 0u; index < kMatrix4ElementCount; ++index) {
    if (!std::isfinite(values[index])) return false;
  }
  const GlbMatrix4d matrix = ReadSdkMatrix(values);
  for (std::size_t column = 0u; column < 3u; ++column) {
    const glm::dvec3 axis(matrix[column][0], matrix[column][1], matrix[column][2]);
    if (std::abs(glm::dot(axis, axis) - 1.0) > kRigidRotationTolerance) return false;
    for (std::size_t other = column + 1u; other < 3u; ++other) {
      const glm::dvec3 other_axis(matrix[other][0], matrix[other][1], matrix[other][2]);
      if (std::abs(glm::dot(axis, other_axis)) > kRigidRotationTolerance) return false;
    }
  }
  const double determinant = glm::determinant(glm::dmat3(matrix));
  return std::abs(determinant - 1.0) <= kRigidRotationTolerance && std::abs(matrix[0][3]) <= kRigidAffineTolerance &&
         std::abs(matrix[1][3]) <= kRigidAffineTolerance && std::abs(matrix[2][3]) <= kRigidAffineTolerance &&
         std::abs(matrix[3][3] - 1.0) <= kRigidAffineTolerance;
}

static GlbAssetError ValidateStaticAsset(const BodyPoseGlbStaticAsset& asset, bool require_payload_hash) {
  const BodyPoseGlbMeshMetadata& mesh = asset.mesh;
  if (mesh.vertex_count != kVertexCount || mesh.triangle_count != kTriangleCount || mesh.joint_count != kJointCount ||
      mesh.influences_per_vertex != kInfluenceCount || mesh.triangle_indices.size() != kTriangleCount * 3u ||
      mesh.joint_parents.size() != kJointCount || mesh.joint_indices.size() != kVertexCount * kInfluenceCount ||
      mesh.joint_weights.size() != kVertexCount * kInfluenceCount ||
      asset.texture_coordinates.size() != kTextureCoordinateCount * 2u ||
      asset.triangle_uv_indices.size() != kTriangleCount * 3u ||
      asset.t_pose_basis_joint_orient.size() != kJointCount * kMatrix3ElementCount ||
      asset.generic_bind_vertices.size() != kVertexCount * 3u ||
      asset.generic_bind_joint_transforms.size() != kJointCount * kMatrix4ElementCount) {
    return GlbAssetError::InvalidMetadata;
  }
  if (asset.revision != kRevision || asset.provenance.aggregate_sha256 != kAggregateSha256 ||
      asset.provenance.topology_sha256 != kTopologySha256 ||
      asset.provenance.skinning_parent_sha256 != kSkinningParentSha256 ||
      asset.provenance.skinning_index_sha256 != kSkinningIndexSha256 ||
      asset.provenance.skinning_weight_sha256 != kSkinningWeightSha256 ||
      asset.provenance.texture_coordinate_sha256 != kTextureCoordinateSha256 ||
      asset.provenance.triangle_uv_index_sha256 != kTriangleUvIndexSha256 ||
      asset.provenance.joint_orient_sha256 != kJointOrientSha256) {
    return GlbAssetError::IncompatibleAsset;
  }
  if (!IsFiniteArray(asset.generic_bind_vertices) || !IsFiniteArray(asset.generic_bind_joint_transforms) ||
      !IsFiniteArray(mesh.joint_weights) || !IsFiniteArray(asset.texture_coordinates) ||
      !IsFiniteArray(asset.t_pose_basis_joint_orient)) {
    return GlbAssetError::InvalidMetadata;
  }
  if (mesh.joint_parents[0u] != 0u) return GlbAssetError::InvalidMetadata;
  for (std::size_t joint = 1u; joint < mesh.joint_parents.size(); ++joint) {
    if (mesh.joint_parents[joint] >= joint) return GlbAssetError::InvalidMetadata;
  }
  for (std::uint32_t index : mesh.triangle_indices) {
    if (index >= mesh.vertex_count) return GlbAssetError::InvalidMetadata;
  }
  for (std::uint32_t index : asset.triangle_uv_indices) {
    if (index >= kTextureCoordinateCount) return GlbAssetError::InvalidMetadata;
  }
  for (std::size_t joint = 0u; joint < mesh.joint_count; ++joint) {
    if (!IsRigidTransform(asset.generic_bind_joint_transforms.data() + joint * kMatrix4ElementCount)) {
      return GlbAssetError::InvalidMetadata;
    }
  }
  for (std::size_t vertex = 0u; vertex < mesh.vertex_count; ++vertex) {
    double weight_sum = 0.0;
    std::vector<std::uint8_t> used(mesh.joint_count, 0u);
    for (std::size_t influence = 0u; influence < mesh.influences_per_vertex; ++influence) {
      const std::size_t index = vertex * mesh.influences_per_vertex + influence;
      const std::uint32_t joint = mesh.joint_indices[index];
      const float weight = mesh.joint_weights[index];
      if (joint >= mesh.joint_count || weight < 0.0f) return GlbAssetError::InvalidMetadata;
      if (weight > 0.0f) {
        if (used[joint] != 0u) return GlbAssetError::InvalidMetadata;
        used[joint] = 1u;
      }
      weight_sum += weight;
    }
    if (std::abs(weight_sum - 1.0) > kWeightSumTolerance) return GlbAssetError::InvalidMetadata;
  }
  const std::string payload_hash = ComputePayloadSha256(asset);
  if (payload_hash != kPayloadSha256 || (require_payload_hash && asset.payload_sha256 != kPayloadSha256)) {
    return GlbAssetError::IntegrityFailure;
  }
  return GlbAssetError::Success;
}

static bool BuildSmoothNormals(const BodyPoseGlbStaticAsset& asset, std::vector<float>* normals) {
  return BuildBodyPoseGlbSmoothNormals(asset.generic_bind_vertices, asset.mesh.triangle_indices, normals);
}

static bool BuildTopFourSkin(const BodyPoseGlbStaticAsset& asset, std::vector<std::uint8_t>* joints,
                             std::vector<float>* weights) {
  if (joints == nullptr || weights == nullptr) return false;
  joints->assign(asset.mesh.vertex_count * 4u, 0u);
  weights->assign(asset.mesh.vertex_count * 4u, 0.0f);
  for (std::size_t vertex = 0u; vertex < asset.mesh.vertex_count; ++vertex) {
    std::array<GlbInfluence, kInfluenceCount> influences = {};
    for (std::size_t index = 0u; index < influences.size(); ++index) {
      const std::size_t source = vertex * asset.mesh.influences_per_vertex + index;
      influences[index] = {asset.mesh.joint_indices[source], asset.mesh.joint_weights[source]};
    }
    std::sort(influences.begin(), influences.end(), [](const GlbInfluence& left, const GlbInfluence& right) {
      if (left.weight != right.weight) return left.weight > right.weight;
      return left.joint < right.joint;
    });
    double sum = 0.0;
    for (std::size_t index = 0u; index < 4u; ++index) sum += static_cast<double>(influences[index].weight);
    if (!std::isfinite(sum) || sum == 0.0) return false;
    for (std::size_t index = 0u; index < 4u; ++index) {
      (*joints)[vertex * 4u + index] = static_cast<std::uint8_t>(influences[index].joint);
      (*weights)[vertex * 4u + index] = static_cast<float>(static_cast<double>(influences[index].weight) / sum);
    }
  }
  return true;
}

static std::size_t AddBufferView(std::uint32_t target, GlbStaticBuilder* builder) {
  while ((builder->binary.size() & 3u) != 0u) builder->binary.push_back(0u);
  const std::size_t view_index = builder->document["bufferViews"].size();
  nlohmann::json view = {{"buffer", 0u}, {"byteOffset", builder->binary.size()}, {"byteLength", 0u}};
  if (target != 0u) view["target"] = target;
  builder->document["bufferViews"].push_back(std::move(view));
  return view_index;
}

static void FinishBufferView(std::size_t view_index, GlbStaticBuilder* builder) {
  const std::size_t offset = builder->document["bufferViews"][view_index]["byteOffset"].get<std::size_t>();
  builder->document["bufferViews"][view_index]["byteLength"] = builder->binary.size() - offset;
}

static std::size_t AddAccessor(std::size_t view_index, std::uint32_t component_type, std::size_t count,
                               const char* type, const nlohmann::json* minimum, const nlohmann::json* maximum,
                               GlbStaticBuilder* builder) {
  nlohmann::json accessor = {{"bufferView", view_index},
                             {"byteOffset", 0u},
                             {"componentType", component_type},
                             {"count", count},
                             {"type", type}};
  if (minimum != nullptr) accessor["min"] = *minimum;
  if (maximum != nullptr) accessor["max"] = *maximum;
  const std::size_t accessor_index = builder->document["accessors"].size();
  builder->document["accessors"].push_back(std::move(accessor));
  return accessor_index;
}

static GlbAssetError BuildStaticDocument(const BodyPoseGlbStaticAsset& asset, GlbStaticBuilder* builder) {
  std::vector<float> normals;
  std::vector<std::uint8_t> top_joints;
  std::vector<float> top_weights;
  if (!BuildSmoothNormals(asset, &normals) || !BuildTopFourSkin(asset, &top_joints, &top_weights)) {
    return GlbAssetError::InvalidMetadata;
  }
  builder->document = {{"asset", {{"generator", "NVIDIA BodyPoseMeshGlbAssetGenerator"}, {"version", "2.0"}}},
                       {"scene", 0u},
                       {"scenes", nlohmann::json::array()},
                       {"nodes", nlohmann::json::array()},
                       {"bufferViews", nlohmann::json::array()},
                       {"accessors", nlohmann::json::array()},
                       {"materials", nlohmann::json::array()},
                       {"meshes", nlohmann::json::array()},
                       {"skins", nlohmann::json::array()}};
  builder->binary.clear();

  auto append_floats = [builder](const std::vector<float>& values, std::uint32_t target, std::size_t count,
                                 const char* type, const nlohmann::json* minimum,
                                 const nlohmann::json* maximum) -> std::size_t {
    const std::size_t view = AddBufferView(target, builder);
    for (float value : values) AppendFloat(value, &builder->binary);
    FinishBufferView(view, builder);
    return AddAccessor(view, kGltfComponentFloat, count, type, minimum, maximum, builder);
  };
  auto append_u32 = [builder](const std::vector<std::uint32_t>& values, std::uint32_t target, std::size_t count,
                              const char* type) -> std::size_t {
    const std::size_t view = AddBufferView(target, builder);
    for (std::uint32_t value : values) AppendU32(value, &builder->binary);
    FinishBufferView(view, builder);
    return AddAccessor(view, kGltfComponentUnsignedInt, count, type, nullptr, nullptr, builder);
  };

  nlohmann::json minimum = {std::numeric_limits<float>::max(), std::numeric_limits<float>::max(),
                            std::numeric_limits<float>::max()};
  nlohmann::json maximum = {std::numeric_limits<float>::lowest(), std::numeric_limits<float>::lowest(),
                            std::numeric_limits<float>::lowest()};
  for (std::size_t vertex = 0u; vertex < asset.mesh.vertex_count; ++vertex) {
    for (std::size_t axis = 0u; axis < 3u; ++axis) {
      minimum[axis] = std::min(minimum[axis].get<float>(), asset.generic_bind_vertices[vertex * 3u + axis]);
      maximum[axis] = std::max(maximum[axis].get<float>(), asset.generic_bind_vertices[vertex * 3u + axis]);
    }
  }
  const std::size_t bind_vertices_accessor = append_floats(asset.generic_bind_vertices, kGltfArrayBufferTarget,
                                                           asset.mesh.vertex_count, "VEC3", &minimum, &maximum);
  const std::size_t bind_transforms_accessor = append_floats(
      asset.generic_bind_joint_transforms, 0u, asset.generic_bind_joint_transforms.size(), "SCALAR", nullptr, nullptr);
  const std::size_t triangle_indices_accessor = append_u32(asset.mesh.triangle_indices, kGltfElementArrayBufferTarget,
                                                           asset.mesh.triangle_indices.size(), "SCALAR");
  const std::size_t joint_parents_accessor =
      append_u32(asset.mesh.joint_parents, 0u, asset.mesh.joint_parents.size(), "SCALAR");
  const std::size_t joint_indices_accessor =
      append_u32(asset.mesh.joint_indices, 0u, asset.mesh.joint_indices.size(), "SCALAR");
  const std::size_t joint_weights_accessor =
      append_floats(asset.mesh.joint_weights, 0u, asset.mesh.joint_weights.size(), "SCALAR", nullptr, nullptr);
  const std::size_t texture_coordinates_accessor =
      append_floats(asset.texture_coordinates, 0u, kTextureCoordinateCount, "VEC2", nullptr, nullptr);
  const std::size_t triangle_uv_indices_accessor =
      append_u32(asset.triangle_uv_indices, 0u, asset.triangle_uv_indices.size(), "SCALAR");
  const std::size_t joint_orient_accessor = append_floats(
      asset.t_pose_basis_joint_orient, 0u, asset.t_pose_basis_joint_orient.size(), "SCALAR", nullptr, nullptr);
  const std::size_t normal_accessor =
      append_floats(normals, kGltfArrayBufferTarget, asset.mesh.vertex_count, "VEC3", nullptr, nullptr);

  const std::size_t top_joint_view = AddBufferView(kGltfArrayBufferTarget, builder);
  builder->binary.insert(builder->binary.end(), top_joints.begin(), top_joints.end());
  FinishBufferView(top_joint_view, builder);
  const std::size_t top_joint_accessor = AddAccessor(top_joint_view, kGltfComponentUnsignedByte,
                                                     asset.mesh.vertex_count, "VEC4", nullptr, nullptr, builder);
  const std::size_t top_weight_accessor =
      append_floats(top_weights, kGltfArrayBufferTarget, asset.mesh.vertex_count, "VEC4", nullptr, nullptr);

  std::vector<float> inverse_bind_matrices(asset.mesh.joint_count * kMatrix4ElementCount, 0.0f);
  std::vector<GlbMatrix4d> globals(asset.mesh.joint_count);
  for (std::size_t joint = 0u; joint < asset.mesh.joint_count; ++joint) {
    globals[joint] = ReadSdkMatrix(asset.generic_bind_joint_transforms.data() + joint * kMatrix4ElementCount);
    const GlbMatrix4d inverse_bind = glm::affineInverse(globals[joint]);
    for (std::size_t column = 0u; column < 4u; ++column) {
      for (std::size_t row = 0u; row < 4u; ++row) {
        inverse_bind_matrices[joint * kMatrix4ElementCount + column * 4u + row] =
            static_cast<float>(inverse_bind[column][row]);
      }
    }
  }
  const std::size_t inverse_bind_accessor =
      append_floats(inverse_bind_matrices, 0u, asset.mesh.joint_count, "MAT4", nullptr, nullptr);

  std::vector<std::size_t> joint_nodes(asset.mesh.joint_count, 0u);
  for (std::size_t joint = 0u; joint < asset.mesh.joint_count; ++joint) {
    GlbMatrix4d local = globals[joint];
    if (joint != 0u) local = glm::affineInverse(globals[asset.mesh.joint_parents[joint]]) * globals[joint];
    nlohmann::json matrix = nlohmann::json::array();
    for (std::size_t column = 0u; column < 4u; ++column) {
      for (std::size_t row = 0u; row < 4u; ++row) matrix.push_back(static_cast<float>(local[column][row]));
    }
    joint_nodes[joint] = builder->document["nodes"].size();
    builder->document["nodes"].push_back({{"name", "joint_" + std::to_string(joint)}, {"matrix", matrix}});
  }
  for (std::size_t joint = 1u; joint < asset.mesh.joint_count; ++joint) {
    nlohmann::json& parent = builder->document["nodes"][joint_nodes[asset.mesh.joint_parents[joint]]];
    if (!parent.contains("children")) parent["children"] = nlohmann::json::array();
    parent["children"].push_back(joint_nodes[joint]);
  }

  builder->document["materials"].push_back(
      {{"name", "SOMA neutral"},
       {"doubleSided", true},
       {"pbrMetallicRoughness",
        {{"baseColorFactor", {0.65, 0.65, 0.65, 1.0}}, {"metallicFactor", 0.0}, {"roughnessFactor", 0.8}}}});
  builder->document["meshes"].push_back({{"name", "SOMA 0.0.1 generic bind mesh"},
                                         {"primitives", nlohmann::json::array({{{"attributes",
                                                                                 {{"POSITION", bind_vertices_accessor},
                                                                                  {"NORMAL", normal_accessor},
                                                                                  {"JOINTS_0", top_joint_accessor},
                                                                                  {"WEIGHTS_0", top_weight_accessor}}},
                                                                                {"indices", triangle_indices_accessor},
                                                                                {"material", 0u},
                                                                                {"mode", 4u}}})}});
  builder->document["skins"].push_back({{"name", "SOMA 0.0.1 skin"},
                                        {"inverseBindMatrices", inverse_bind_accessor},
                                        {"joints", joint_nodes},
                                        {"skeleton", joint_nodes[0u]}});
  const std::size_t mesh_node = builder->document["nodes"].size();
  builder->document["nodes"].push_back({{"name", "SOMA 0.0.1 generic bind mesh"}, {"mesh", 0u}, {"skin", 0u}});
  builder->document["scenes"].push_back({{"nodes", nlohmann::json::array({joint_nodes[0u], mesh_node})}});

  builder->document["extras"][kMetadataName] = {
      {"revision", asset.revision},
      {"coordinate_space", kCoordinateSpace},
      {"matrix_layout", kMatrixLayout},
      {"vertex_count", asset.mesh.vertex_count},
      {"triangle_count", asset.mesh.triangle_count},
      {"joint_count", asset.mesh.joint_count},
      {"influences_per_vertex", asset.mesh.influences_per_vertex},
      {"texture_coordinate_count", kTextureCoordinateCount},
      {"bind_vertices_accessor", bind_vertices_accessor},
      {"bind_joint_transforms_accessor", bind_transforms_accessor},
      {"triangle_indices_accessor", triangle_indices_accessor},
      {"joint_parents_accessor", joint_parents_accessor},
      {"joint_indices_accessor", joint_indices_accessor},
      {"joint_weights_accessor", joint_weights_accessor},
      {"texture_coordinates_accessor", texture_coordinates_accessor},
      {"triangle_uv_indices_accessor", triangle_uv_indices_accessor},
      {"t_pose_basis_joint_orient_accessor", joint_orient_accessor},
      {"aggregate_sha256", asset.provenance.aggregate_sha256},
      {"topology_sha256", asset.provenance.topology_sha256},
      {"skinning_parent_sha256", asset.provenance.skinning_parent_sha256},
      {"skinning_index_sha256", asset.provenance.skinning_index_sha256},
      {"skinning_weight_sha256", asset.provenance.skinning_weight_sha256},
      {"texture_coordinate_sha256", asset.provenance.texture_coordinate_sha256},
      {"triangle_uv_index_sha256", asset.provenance.triangle_uv_index_sha256},
      {"joint_orient_sha256", asset.provenance.joint_orient_sha256},
      {"payload_sha256", kPayloadSha256},
  };
  while ((builder->binary.size() & 3u) != 0u) builder->binary.push_back(0u);
  builder->document["buffers"] = nlohmann::json::array({{{"byteLength", builder->binary.size()}}});
  return GlbAssetError::Success;
}

static GlbAssetError ParseContainer(const std::string& path, GlbParsedDocument* document) {
  if (document == nullptr) return GlbAssetError::InvalidArgument;
  std::unique_ptr<std::FILE, GlbFileCloser> input(OpenFileForRead(path));
  if (input == nullptr || std::fseek(input.get(), 0, SEEK_END) != 0) return GlbAssetError::FileIo;
  const long file_size = std::ftell(input.get());
  if (file_size < 0 || std::fseek(input.get(), 0, SEEK_SET) != 0) return GlbAssetError::FileIo;
  GlbParsedDocument parsed;
  parsed.bytes.resize(static_cast<std::size_t>(file_size));
  if (!parsed.bytes.empty() &&
      std::fread(parsed.bytes.data(), 1u, parsed.bytes.size(), input.get()) != parsed.bytes.size()) {
    return GlbAssetError::FileIo;
  }
  std::uint32_t magic = 0u;
  std::uint32_t version = 0u;
  std::uint32_t total_length = 0u;
  std::uint32_t json_length = 0u;
  std::uint32_t json_type = 0u;
  if (!ReadU32(parsed.bytes, 0u, &magic) || !ReadU32(parsed.bytes, 4u, &version) ||
      !ReadU32(parsed.bytes, 8u, &total_length) || !ReadU32(parsed.bytes, 12u, &json_length) ||
      !ReadU32(parsed.bytes, 16u, &json_type) || magic != kGlbMagic || version != kGlbVersion ||
      total_length != parsed.bytes.size() || json_type != kGlbJsonChunkType || (json_length & 3u) != 0u ||
      json_length > parsed.bytes.size() - 20u) {
    return GlbAssetError::InvalidContainer;
  }
  const std::size_t bin_header = 20u + json_length;
  std::uint32_t bin_length = 0u;
  std::uint32_t bin_type = 0u;
  if (bin_header > parsed.bytes.size() || parsed.bytes.size() - bin_header < 8u ||
      !ReadU32(parsed.bytes, bin_header, &bin_length) || !ReadU32(parsed.bytes, bin_header + 4u, &bin_type) ||
      bin_type != kGlbBinChunkType || (bin_length & 3u) != 0u || bin_header + 8u + bin_length != parsed.bytes.size()) {
    return GlbAssetError::InvalidContainer;
  }
  try {
    parsed.json = nlohmann::json::parse(parsed.bytes.begin() + 20,
                                        parsed.bytes.begin() + static_cast<std::ptrdiff_t>(20u + json_length));
  } catch (const nlohmann::json::exception&) {
    return GlbAssetError::InvalidContainer;
  }
  parsed.bin_offset = bin_header + 8u;
  parsed.bin_length = bin_length;
  *document = std::move(parsed);
  return GlbAssetError::Success;
}

static GlbAssetError ResolveAccessor(const GlbParsedDocument& document, std::size_t accessor_index,
                                     std::uint32_t component_type, std::size_t count, const char* type,
                                     GlbAccessorRange* range) {
  if (range == nullptr || !document.json.contains("accessors") || !document.json["accessors"].is_array() ||
      accessor_index >= document.json["accessors"].size() || !document.json.contains("bufferViews") ||
      !document.json["bufferViews"].is_array()) {
    return GlbAssetError::InvalidMetadata;
  }
  const nlohmann::json& accessor = document.json["accessors"][accessor_index];
  if (!accessor.is_object() || accessor.contains("sparse") || accessor.value("componentType", 0u) != component_type ||
      accessor.value("count", std::numeric_limits<std::size_t>::max()) != count ||
      accessor.value("type", std::string{}) != type || accessor.value("normalized", false)) {
    return GlbAssetError::InvalidMetadata;
  }
  const std::size_t view_index = accessor.value("bufferView", std::numeric_limits<std::size_t>::max());
  if (view_index >= document.json["bufferViews"].size()) return GlbAssetError::InvalidMetadata;
  const nlohmann::json& view = document.json["bufferViews"][view_index];
  if (!view.is_object() || view.value("buffer", 1u) != 0u || view.contains("byteStride")) {
    return GlbAssetError::InvalidMetadata;
  }
  const std::size_t component_size = component_type == kGltfComponentUnsignedByte ? 1u : 4u;
  const std::string accessor_type = type;
  const std::size_t width = accessor_type == "SCALAR" ? 1u
                            : accessor_type == "VEC2" ? 2u
                            : accessor_type == "VEC3" ? 3u
                            : accessor_type == "VEC4" ? 4u
                            : accessor_type == "MAT4" ? 16u
                                                      : 0u;
  std::size_t required_bytes = 0u;
  if (width == 0u || !CheckedMultiply(count, width, &required_bytes) ||
      !CheckedMultiply(required_bytes, component_size, &required_bytes)) {
    return GlbAssetError::SizeOverflow;
  }
  const std::size_t view_offset = view.value("byteOffset", 0u);
  const std::size_t view_length = view.value("byteLength", std::numeric_limits<std::size_t>::max());
  const std::size_t accessor_offset = accessor.value("byteOffset", 0u);
  std::size_t accessor_end = 0u;
  std::size_t begin = 0u;
  if (view_offset > document.bin_length || view_length > document.bin_length - view_offset ||
      accessor_offset > view_length || !CheckedAdd(accessor_offset, required_bytes, &accessor_end) ||
      accessor_end > view_length || !CheckedAdd(view_offset, accessor_offset, &begin) ||
      !CheckedAdd(begin, required_bytes, &accessor_end)) {
    return GlbAssetError::InvalidMetadata;
  }
  range->begin = begin;
  range->end = accessor_end;
  return GlbAssetError::Success;
}

static void ReadU32Accessor(const GlbParsedDocument& document, const GlbAccessorRange& range, std::size_t count,
                            std::vector<std::uint32_t>* values) {
  values->assign(count, 0u);
  for (std::size_t index = 0u; index < count; ++index) {
    ReadU32(document.bytes, document.bin_offset + range.begin + index * 4u, &(*values)[index]);
  }
}

static void ReadF32Accessor(const GlbParsedDocument& document, const GlbAccessorRange& range, std::size_t count,
                            std::vector<float>* values) {
  std::vector<std::uint32_t> bits;
  ReadU32Accessor(document, range, count, &bits);
  values->assign(count, 0.0f);
  for (std::size_t index = 0u; index < count; ++index) {
    std::memcpy(&(*values)[index], &bits[index], sizeof(bits[index]));
  }
}

static bool HasInvalidOverlap(const std::vector<GlbAccessorRange>& ranges) {
  for (std::size_t left = 0u; left < ranges.size(); ++left) {
    for (std::size_t right = left + 1u; right < ranges.size(); ++right) {
      const bool overlaps = ranges[left].begin < ranges[right].end && ranges[right].begin < ranges[left].end;
      const bool identical = ranges[left].begin == ranges[right].begin && ranges[left].end == ranges[right].end;
      if (overlaps && !identical) return true;
    }
  }
  return false;
}

static bool ValidateStandardScene(const nlohmann::json& document) {
  if (!document.contains("asset") || !document["asset"].is_object() ||
      document["asset"].value("version", std::string{}) != "2.0" || !document.contains("buffers") ||
      !document["buffers"].is_array() || document["buffers"].size() != 1u || !document.contains("meshes") ||
      !document["meshes"].is_array() || document["meshes"].size() != 1u || !document.contains("skins") ||
      !document["skins"].is_array() || document["skins"].size() != 1u || !document.contains("nodes") ||
      !document["nodes"].is_array() || document["nodes"].size() != kJointCount + 1u || !document.contains("scenes") ||
      !document["scenes"].is_array() || document["scenes"].size() != 1u || document.contains("animations") ||
      document.contains("cameras") || document.contains("images") || document.contains("textures")) {
    return false;
  }
  const nlohmann::json& mesh = document["meshes"][0u];
  const nlohmann::json& skin = document["skins"][0u];
  if (!mesh.is_object() || !mesh.contains("primitives") || !skin.is_object() || !skin.contains("joints")) return false;
  const nlohmann::json& primitives = mesh["primitives"];
  if (!primitives.is_array() || primitives.size() != 1u || !primitives[0u].is_object() ||
      !primitives[0u].contains("attributes")) {
    return false;
  }
  const nlohmann::json& attributes = primitives[0u]["attributes"];
  const nlohmann::json& joints = skin["joints"];
  return attributes.is_object() && attributes.size() == 4u && attributes.contains("POSITION") &&
         attributes.contains("NORMAL") && attributes.contains("JOINTS_0") && attributes.contains("WEIGHTS_0") &&
         !attributes.contains("TEXCOORD_0") && !attributes.contains("JOINTS_1") && !attributes.contains("WEIGHTS_1") &&
         joints.is_array() && joints.size() == kJointCount;
}

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
/// Function definitions                                                                                             ///
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

const char* BodyPoseGlbMeshAssetErrorString(BodyPoseGlbMeshAssetError error) noexcept {
  switch (error) {
    case GlbAssetError::Success:
      return "success";
    case GlbAssetError::InvalidArgument:
      return "invalid asset path or output argument";
    case GlbAssetError::InvalidContainer:
      return "invalid GLB container";
    case GlbAssetError::IncompatibleAsset:
      return "incompatible canonical mesh asset";
    case GlbAssetError::InvalidMetadata:
      return "invalid canonical mesh metadata";
    case GlbAssetError::IntegrityFailure:
      return "canonical mesh payload integrity check failed";
    case GlbAssetError::SizeOverflow:
      return "canonical mesh asset size is not representable";
    case GlbAssetError::FileIo:
      return "canonical mesh asset file I/O failed";
    case GlbAssetError::OutOfMemory:
      return "memory allocation failed";
    case GlbAssetError::InternalError:
      return "unexpected canonical mesh asset failure";
  }
  return "unknown canonical mesh asset failure";
}

BodyPoseGlbMeshAssetError WriteBodyPoseGlbStaticAsset(const std::string& path, const BodyPoseGlbStaticAsset& asset) {
  try {
    if (path.size() < 4u || path.substr(path.size() - 4u) != ".glb") return GlbAssetError::InvalidArgument;
    const GlbAssetError validation = ValidateStaticAsset(asset, false);
    if (validation != GlbAssetError::Success) return validation;
    GlbStaticBuilder builder;
    const GlbAssetError build_result = BuildStaticDocument(asset, &builder);
    if (build_result != GlbAssetError::Success) return build_result;
    return WriteBodyPoseGlbContainer(
        path, builder.document.dump(), builder.binary.size(),
        [&builder](std::ostream& output) {
          output.write(reinterpret_cast<const char*>(builder.binary.data()),
                       static_cast<std::streamsize>(builder.binary.size()));
          return output.good();
        },
        nullptr);
  } catch (const std::bad_alloc&) {
    return GlbAssetError::OutOfMemory;
  } catch (...) {
    return GlbAssetError::InternalError;
  }
}

BodyPoseGlbMeshAssetError WriteBodyPoseGlbContainer(const std::string& path, const std::string& json,
                                                    std::size_t binary_byte_count,
                                                    const std::function<bool(std::ostream&)>& write_binary,
                                                    std::uint64_t* output_byte_count) {
  try {
    if (path.empty() || json.empty() || (binary_byte_count != 0u && !write_binary)) {
      return GlbAssetError::InvalidArgument;
    }
    std::string json_bytes = json;
    while ((json_bytes.size() & 3u) != 0u) json_bytes.push_back(' ');
    std::size_t total_length = 0u;
    if (!CheckedAdd(20u, json_bytes.size(), &total_length) ||
        (binary_byte_count != 0u && (!CheckedAdd(total_length, 8u, &total_length) ||
                                     !CheckedAdd(total_length, binary_byte_count, &total_length))) ||
        total_length > std::numeric_limits<std::uint32_t>::max() ||
        binary_byte_count > std::numeric_limits<std::uint32_t>::max()) {
      return GlbAssetError::SizeOverflow;
    }
    std::string temporary_path;
    std::FILE* output_file = nullptr;
    if (!CreateTemporaryOutputFile(path, &temporary_path, &output_file)) return GlbAssetError::FileIo;
    std::unique_ptr<std::FILE, GlbFileCloser> owned_output(output_file);
    GlbFileStreamBuffer output_buffer(output_file);
    std::ostream output(&output_buffer);
    auto discard_temporary_output = [&]() {
      owned_output.reset();
      RemoveFile(temporary_path);
    };
    try {
      std::vector<std::uint8_t> header;
      AppendU32(kGlbMagic, &header);
      AppendU32(kGlbVersion, &header);
      AppendU32(static_cast<std::uint32_t>(total_length), &header);
      AppendU32(static_cast<std::uint32_t>(json_bytes.size()), &header);
      AppendU32(kGlbJsonChunkType, &header);
      output.write(reinterpret_cast<const char*>(header.data()), static_cast<std::streamsize>(header.size()));
      output.write(json_bytes.data(), static_cast<std::streamsize>(json_bytes.size()));
      if (output.good() && binary_byte_count != 0u) {
        std::vector<std::uint8_t> bin_header;
        AppendU32(static_cast<std::uint32_t>(binary_byte_count), &bin_header);
        AppendU32(kGlbBinChunkType, &bin_header);
        output.write(reinterpret_cast<const char*>(bin_header.data()), static_cast<std::streamsize>(bin_header.size()));
        const std::uint64_t binary_begin = output_buffer.bytesWritten();
        if (output.good() && !write_binary(output)) output.setstate(std::ios::failbit);
        const std::uint64_t binary_end = output_buffer.bytesWritten();
        if (!output.good() || binary_end < binary_begin || binary_end - binary_begin != binary_byte_count) {
          output.setstate(std::ios::failbit);
        }
      }
      output.flush();
    } catch (...) {
      discard_temporary_output();
      throw;
    }
    if (!output.good()) {
      discard_temporary_output();
      return GlbAssetError::FileIo;
    }
    if (std::fclose(owned_output.release()) != 0) {
      RemoveFile(temporary_path);
      return GlbAssetError::FileIo;
    }
    if (!ReplaceOutputFile(temporary_path, path)) {
      RemoveFile(temporary_path);
      return GlbAssetError::FileIo;
    }
    if (output_byte_count != nullptr) *output_byte_count = total_length;
    return GlbAssetError::Success;
  } catch (const std::bad_alloc&) {
    return GlbAssetError::OutOfMemory;
  } catch (...) {
    return GlbAssetError::InternalError;
  }
}

bool BuildBodyPoseGlbSmoothNormals(const std::vector<float>& positions,
                                   const std::vector<std::uint32_t>& triangle_indices, std::vector<float>* normals) {
  if (normals == nullptr || positions.empty() || positions.size() % 3u != 0u || triangle_indices.empty() ||
      triangle_indices.size() % 3u != 0u || !IsFiniteArray(positions)) {
    return false;
  }
  const std::size_t vertex_count = positions.size() / 3u;
  normals->assign(positions.size(), 0.0f);
  for (std::size_t triangle = 0u; triangle < triangle_indices.size() / 3u; ++triangle) {
    const std::uint32_t ia = triangle_indices[triangle * 3u];
    const std::uint32_t ib = triangle_indices[triangle * 3u + 1u];
    const std::uint32_t ic = triangle_indices[triangle * 3u + 2u];
    if (ia >= vertex_count || ib >= vertex_count || ic >= vertex_count) return false;
    const float* a = positions.data() + ia * 3u;
    const float* b = positions.data() + ib * 3u;
    const float* c = positions.data() + ic * 3u;
    const glm::dvec3 normal = glm::cross(glm::dvec3(b[0], b[1], b[2]) - glm::dvec3(a[0], a[1], a[2]),
                                         glm::dvec3(c[0], c[1], c[2]) - glm::dvec3(a[0], a[1], a[2]));
    if (glm::dot(normal, normal) <= std::numeric_limits<double>::epsilon()) continue;
    for (std::uint32_t index : {ia, ib, ic}) {
      (*normals)[index * 3u] += static_cast<float>(normal.x);
      (*normals)[index * 3u + 1u] += static_cast<float>(normal.y);
      (*normals)[index * 3u + 2u] += static_cast<float>(normal.z);
    }
  }
  for (std::size_t vertex = 0u; vertex < vertex_count; ++vertex) {
    float* normal = normals->data() + vertex * 3u;
    const glm::dvec3 accumulated(normal[0], normal[1], normal[2]);
    if (glm::dot(accumulated, accumulated) <= std::numeric_limits<double>::epsilon()) {
      normal[0] = 0.0f;
      normal[1] = 1.0f;
      normal[2] = 0.0f;
    } else {
      const glm::dvec3 normalized = glm::normalize(accumulated);
      normal[0] = static_cast<float>(normalized.x);
      normal[1] = static_cast<float>(normalized.y);
      normal[2] = static_cast<float>(normalized.z);
    }
  }
  return IsFiniteArray(*normals);
}

BodyPoseGlbMeshAssetError LoadBodyPoseGlbStaticAsset(const std::string& path, BodyPoseGlbStaticAsset* asset) {
  try {
    if (asset == nullptr || path.empty()) return GlbAssetError::InvalidArgument;
    GlbParsedDocument document;
    GlbAssetError result = ParseContainer(path, &document);
    if (result != GlbAssetError::Success) return result;
    if (!ValidateStandardScene(document.json) || !document.json.contains("extras") ||
        !document.json["extras"].is_object() || !document.json["extras"].contains(kMetadataName) ||
        !document.json["extras"][kMetadataName].is_object()) {
      return GlbAssetError::IncompatibleAsset;
    }
    const nlohmann::json& metadata = document.json["extras"][kMetadataName];
    BodyPoseGlbStaticAsset loaded;
    loaded.revision = metadata.value("revision", std::string{});
    loaded.payload_sha256 = metadata.value("payload_sha256", std::string{});
    loaded.provenance.aggregate_sha256 = metadata.value("aggregate_sha256", std::string{});
    loaded.provenance.topology_sha256 = metadata.value("topology_sha256", std::string{});
    loaded.provenance.skinning_parent_sha256 = metadata.value("skinning_parent_sha256", std::string{});
    loaded.provenance.skinning_index_sha256 = metadata.value("skinning_index_sha256", std::string{});
    loaded.provenance.skinning_weight_sha256 = metadata.value("skinning_weight_sha256", std::string{});
    loaded.provenance.texture_coordinate_sha256 = metadata.value("texture_coordinate_sha256", std::string{});
    loaded.provenance.triangle_uv_index_sha256 = metadata.value("triangle_uv_index_sha256", std::string{});
    loaded.provenance.joint_orient_sha256 = metadata.value("joint_orient_sha256", std::string{});
    if (metadata.value("coordinate_space", std::string{}) != kCoordinateSpace ||
        metadata.value("matrix_layout", std::string{}) != kMatrixLayout ||
        metadata.value("vertex_count", 0u) != kVertexCount || metadata.value("triangle_count", 0u) != kTriangleCount ||
        metadata.value("joint_count", 0u) != kJointCount ||
        metadata.value("influences_per_vertex", 0u) != kInfluenceCount ||
        metadata.value("texture_coordinate_count", 0u) != kTextureCoordinateCount) {
      return GlbAssetError::IncompatibleAsset;
    }
    loaded.mesh.vertex_count = kVertexCount;
    loaded.mesh.triangle_count = kTriangleCount;
    loaded.mesh.joint_count = kJointCount;
    loaded.mesh.influences_per_vertex = kInfluenceCount;

    struct RequiredAccessor {
      const char* key;
      std::uint32_t component_type;
      std::size_t count;
      const char* type;
    };
    const std::array<RequiredAccessor, 9u> required = {
        {{"bind_vertices_accessor", kGltfComponentFloat, kVertexCount, "VEC3"},
         {"bind_joint_transforms_accessor", kGltfComponentFloat, kJointCount * kMatrix4ElementCount, "SCALAR"},
         {"triangle_indices_accessor", kGltfComponentUnsignedInt, kTriangleCount * 3u, "SCALAR"},
         {"joint_parents_accessor", kGltfComponentUnsignedInt, kJointCount, "SCALAR"},
         {"joint_indices_accessor", kGltfComponentUnsignedInt, kVertexCount * kInfluenceCount, "SCALAR"},
         {"joint_weights_accessor", kGltfComponentFloat, kVertexCount * kInfluenceCount, "SCALAR"},
         {"texture_coordinates_accessor", kGltfComponentFloat, kTextureCoordinateCount, "VEC2"},
         {"triangle_uv_indices_accessor", kGltfComponentUnsignedInt, kTriangleCount * 3u, "SCALAR"},
         {"t_pose_basis_joint_orient_accessor", kGltfComponentFloat, kJointCount * kMatrix3ElementCount, "SCALAR"}}};
    std::array<GlbAccessorRange, required.size()> ranges = {};
    for (std::size_t index = 0u; index < required.size(); ++index) {
      if (!metadata.contains(required[index].key) || !metadata[required[index].key].is_number_unsigned()) {
        return GlbAssetError::InvalidMetadata;
      }
      result =
          ResolveAccessor(document, metadata[required[index].key].get<std::size_t>(), required[index].component_type,
                          required[index].count, required[index].type, &ranges[index]);
      if (result != GlbAssetError::Success) return result;
    }
    if (HasInvalidOverlap(std::vector<GlbAccessorRange>(ranges.begin(), ranges.end()))) {
      return GlbAssetError::InvalidMetadata;
    }
    ReadF32Accessor(document, ranges[0u], kVertexCount * 3u, &loaded.generic_bind_vertices);
    ReadF32Accessor(document, ranges[1u], kJointCount * kMatrix4ElementCount, &loaded.generic_bind_joint_transforms);
    ReadU32Accessor(document, ranges[2u], kTriangleCount * 3u, &loaded.mesh.triangle_indices);
    ReadU32Accessor(document, ranges[3u], kJointCount, &loaded.mesh.joint_parents);
    ReadU32Accessor(document, ranges[4u], kVertexCount * kInfluenceCount, &loaded.mesh.joint_indices);
    ReadF32Accessor(document, ranges[5u], kVertexCount * kInfluenceCount, &loaded.mesh.joint_weights);
    ReadF32Accessor(document, ranges[6u], kTextureCoordinateCount * 2u, &loaded.texture_coordinates);
    ReadU32Accessor(document, ranges[7u], kTriangleCount * 3u, &loaded.triangle_uv_indices);
    ReadF32Accessor(document, ranges[8u], kJointCount * kMatrix3ElementCount, &loaded.t_pose_basis_joint_orient);
    result = ValidateStaticAsset(loaded, true);
    if (result != GlbAssetError::Success) return result;
    *asset = std::move(loaded);
    return GlbAssetError::Success;
  } catch (const nlohmann::json::exception&) {
    return GlbAssetError::InvalidMetadata;
  } catch (const std::bad_alloc&) {
    return GlbAssetError::OutOfMemory;
  } catch (...) {
    return GlbAssetError::InternalError;
  }
}
