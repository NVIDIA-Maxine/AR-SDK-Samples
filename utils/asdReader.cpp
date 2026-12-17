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

#include "asdReader.h"

#include <cmath>
#include <cstdint>
#include <fstream>
#include <limits>
#include <string>
#include <utility>

#include "nlohmann/json.hpp"
#include "nvARLipSync.h"

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>

// The UTF-8 file name as std::ifstream takes it: UTF-16 on Windows, so any character works, not just those of the
// ANSI code page. Empty if the name is not valid UTF-8, in which case the file cannot be opened.
static std::wstring FilePath(const std::string& utf8) {
  if (utf8.empty()) return std::wstring();
  const int n = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, utf8.c_str(), -1, nullptr, 0);
  if (n <= 1) return std::wstring();
  std::wstring wide(static_cast<size_t>(n - 1), L'\0');
  MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, utf8.c_str(), -1, &wide[0], n);
  return wide;
}
#else
static const std::string& FilePath(const std::string& utf8) { return utf8; }
#endif

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// Macros                                                                                                             //
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

// clang-format off
#define BAIL_IF_ERR(err)              do { if (0 != (err)) { goto bail; } } while (0)
#define BAIL_IF_FALSE(x, err, code)   do { if (!(x)) { err = code; goto bail; } } while (0)
#define BAIL(err, code)               do { err = code; goto bail; } while (0)
// clang-format on

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
/// Public definitions                                                                                               ///
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

NvCV_Status ReadActiveSpeakerDetectionAsLipSyncRegions(const std::string& jsonl_file_path, size_t expected_frame_count,
                                                       std::vector<std::vector<NvAR_LipSyncRegion>>* lip_sync_regions,
                                                       std::string* error_message) {
  NvCV_Status err = NVCV_SUCCESS;
  size_t line_number = 0;

  if (error_message != nullptr) error_message->clear();

  std::vector<std::vector<NvAR_LipSyncRegion>> frames_regions;
  std::ifstream file(FilePath(jsonl_file_path).c_str());
  BAIL_IF_FALSE(file.is_open(), err, NVCV_ERR_FILE);

  {
    std::string line;
    while (std::getline(file, line)) {
      ++line_number;
      BAIL_IF_FALSE(!line.empty(), err, NVCV_ERR_PARSE);

      nlohmann::json frame_json;
      bool parse_ok = true;
      try {
        frame_json = nlohmann::json::parse(line);
      } catch (const nlohmann::json::parse_error&) {
        parse_ok = false;
      }
      BAIL_IF_FALSE(parse_ok, err, NVCV_ERR_PARSE);

      BAIL_IF_FALSE(frame_json.is_object(), err, NVCV_ERR_PARSE);

      BAIL_IF_FALSE(frame_json.contains("frame_idx") && frame_json["frame_idx"].is_number_integer(), err,
                    NVCV_ERR_PARSE);
      int64_t frame_idx = frame_json["frame_idx"].get<int64_t>();
      BAIL_IF_FALSE(frame_idx >= 0, err, NVCV_ERR_PARSE);
      BAIL_IF_FALSE(frame_idx < static_cast<int64_t>(expected_frame_count), err, NVCV_ERR_PARSE);
      BAIL_IF_FALSE(frame_idx == static_cast<int64_t>(frames_regions.size()), err, NVCV_ERR_PARSE);

      BAIL_IF_FALSE(frame_json.contains("detections") && frame_json["detections"].is_array(), err, NVCV_ERR_PARSE);
      const nlohmann::json& detections = frame_json["detections"];
      BAIL_IF_FALSE(detections.size() <= std::numeric_limits<uint8_t>::max(), err, NVCV_ERR_PARSE);

      std::vector<NvAR_LipSyncRegion> frame_regions;
      frame_regions.reserve(detections.size());
      for (const nlohmann::json& detection : detections) {
        BAIL_IF_FALSE(detection.is_object(), err, NVCV_ERR_PARSE);
        BAIL_IF_FALSE(detection.contains("bbox") && detection["bbox"].is_object(), err, NVCV_ERR_PARSE);
        const nlohmann::json& bbox_json = detection["bbox"];

        BAIL_IF_FALSE(bbox_json.contains("x") && bbox_json["x"].is_number(), err, NVCV_ERR_PARSE);
        BAIL_IF_FALSE(bbox_json.contains("y") && bbox_json["y"].is_number(), err, NVCV_ERR_PARSE);
        BAIL_IF_FALSE(bbox_json.contains("w") && bbox_json["w"].is_number(), err, NVCV_ERR_PARSE);
        BAIL_IF_FALSE(bbox_json.contains("h") && bbox_json["h"].is_number(), err, NVCV_ERR_PARSE);

        NvAR_LipSyncRegion region = {};
        region.bbox.x = bbox_json["x"].get<float>();
        region.bbox.y = bbox_json["y"].get<float>();
        region.bbox.width = bbox_json["w"].get<float>();
        region.bbox.height = bbox_json["h"].get<float>();
        BAIL_IF_FALSE(std::isfinite(region.bbox.x) && std::isfinite(region.bbox.y) &&
                          std::isfinite(region.bbox.width) && std::isfinite(region.bbox.height),
                      err, NVCV_ERR_PARSE);
        BAIL_IF_FALSE(region.bbox.width > 0.0f && region.bbox.height > 0.0f, err, NVCV_ERR_PARSE);

        BAIL_IF_FALSE(detection.contains("track_id") && detection["track_id"].is_number_integer(), err, NVCV_ERR_PARSE);
        region.tracking_id = detection["track_id"].get<uint16_t>();

        BAIL_IF_FALSE(detection.contains("audio_id") && detection["audio_id"].is_number_integer(), err, NVCV_ERR_PARSE);
        region.audio_id = detection["audio_id"].get<int16_t>();

        BAIL_IF_FALSE(detection.contains("is_speaking") && detection["is_speaking"].is_boolean(), err, NVCV_ERR_PARSE);
        region.is_speaking = detection["is_speaking"].get<bool>() ? 1 : 0;
        region.region_type = 1;  // FACE region type
        frame_regions.push_back(region);
      }
      frames_regions.push_back(std::move(frame_regions));
    }
  }

  BAIL_IF_FALSE(frames_regions.size() == expected_frame_count, err, NVCV_ERR_PARSE);

  if (lip_sync_regions != nullptr) *lip_sync_regions = std::move(frames_regions);

bail:
  if (err != NVCV_SUCCESS && error_message != nullptr && error_message->empty()) {
    if (line_number > 0) {
      *error_message = "Failed to parse ActiveSpeakerDetection JSONL file \"" + jsonl_file_path + "\" at line " +
                       std::to_string(line_number) + ".";
    } else {
      *error_message = "Failed to read ActiveSpeakerDetection JSONL file \"" + jsonl_file_path + "\".";
    }
  }
  return err;
}
