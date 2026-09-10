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

#ifndef ASD_READER_H_
#define ASD_READER_H_

#include <cstddef>
#include <string>
#include <vector>

#include "nvCVStatus.h"

struct NvAR_LipSyncRegion;

//! Read ActiveSpeakerDetectionApp JSONL output as LipSync regions.
//!
//! \param[in]  file_path            Path to the ActiveSpeakerDetectionApp JSONL file.
//! \param[in]  expected_frame_count Number of frames expected from the corresponding input video.
//! \param[out] lip_sync_regions     Per-frame LipSync regions populated from the detections.
//! \param[out] error_message        Optional detailed error message when reading fails.
//! \return NVCV_SUCCESS on success, otherwise an NvCV error status.
NvCV_Status ReadActiveSpeakerDetectionAsLipSyncRegions(const std::string& jsonl_file_path, size_t expected_frame_count,
                                                       std::vector<std::vector<NvAR_LipSyncRegion>>* lip_sync_regions,
                                                       std::string* error_message);

#endif  // ASD_READER_H_
