# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT
#
# Permission is hereby granted, free of charge, to any person obtaining a
# copy of this software and associated documentation files (the "Software"),
# to deal in the Software without restriction, including without limitation
# the rights to use, copy, modify, merge, publish, distribute, sublicense,
# and/or sell copies of the Software, and to permit persons to whom the
# Software is furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL
# THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
# FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
# DEALINGS IN THE SOFTWARE.

#########################################
# ActiveSpeakerDetectionTritonClientApp #
#########################################

set(REQUIRED_FEATURES nvARActiveSpeakerDetection:1.2.0.1)
foreach(REQUIRED_FEATURE_AND_VERSION IN LISTS REQUIRED_FEATURES)
  verify_app_feature_dependency(${REQUIRED_FEATURE_AND_VERSION} RESULT)
  if(NOT RESULT)
    message(${SAMPLES_DEPS_ERROR_LEVEL} "Skipping ActiveSpeakerDetectionTritonClientApp.")
    return()
  endif()
endforeach()

set(RUN_FILES
  run_activespeakerdetectiontritonclientapp_offline.sh
  setup_env.sh)

set(SPEAKERDETECTIONTRITONCLIENTAPP_SRCS
  ActiveSpeakerDetectionTritonClientApp.cpp
  ${ARSDKSampleApps_utils_DIR}/batchUtilities.cpp
  ${ARSDKSampleApps_utils_DIR}/batchUtilities.h
  ${ARSDKSampleApps_utils_DIR}/diarizationReader.cpp
  ${ARSDKSampleApps_utils_DIR}/waveReadWrite.cpp
  ${ARSDKSampleApps_utils_DIR}/waveReadWrite.h
  ${ARSDKSampleApps_utils_DIR}/wave.h
)
add_executable(ActiveSpeakerDetectionTritonClientApp README.md ${SPEAKERDETECTIONTRITONCLIENTAPP_SRCS})

if(TARGET OpenCV)
  set(OPENCV OpenCV)
elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "ARM64|arm64|aarch64")
  set(OPENCV opencv4120)
else()
  set(OPENCV opencv346)
endif()

target_link_libraries(ActiveSpeakerDetectionTritonClientApp PRIVATE
  ${OPENCV}
  ${CMAKE_DL_LIBS}
  nvARPose
  NVCVImage
)

target_include_directories(ActiveSpeakerDetectionTritonClientApp PRIVATE
  ${ARSDKSampleApps_utils_DIR}
  ${OpenCV_INCLUDE_DIRS}
  ${CMAKE_CURRENT_SOURCE_DIR}/../../external/nlohmann/json/single_include
)

target_link_libraries(ActiveSpeakerDetectionTritonClientApp PRIVATE nvARActiveSpeakerDetection)

set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -fpermissive")

get_target_property(NVAR_DYNAMIC_LIBRARY_DIR nvARPose DYNAMIC_LIBRARY_DIR)
get_target_property(NVAR_MODEL_DIR nvARPose MODEL_DIR)

# Configure run-files
foreach(RUN_FILE IN LISTS RUN_FILES)
  # Note: Separate configure_file from file copy for older CMake version to support file permissions
  configure_file(${RUN_FILE}.in ${CMAKE_CURRENT_BINARY_DIR}/tmp/${RUN_FILE} @ONLY)
  file(COPY ${CMAKE_CURRENT_BINARY_DIR}/tmp/${RUN_FILE} DESTINATION ${CMAKE_CURRENT_BINARY_DIR}/run_files FILE_PERMISSIONS OWNER_EXECUTE OWNER_READ OWNER_WRITE)
  file(REMOVE_RECURSE ${CMAKE_CURRENT_BINARY_DIR}/tmp/)
  add_custom_command(TARGET ActiveSpeakerDetectionTritonClientApp POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
    ${CMAKE_CURRENT_BINARY_DIR}/run_files/${RUN_FILE}
    $<TARGET_FILE_DIR:ActiveSpeakerDetectionTritonClientApp>)
endforeach()

set(ActiveSpeakerDetectionTritonClientApp_RESOURCE_FILES
  ${ARSDKSampleApps_RESOURCES_DIR}/activeSpeakerDetectionSampleVideo.mp4
  ${ARSDKSampleApps_RESOURCES_DIR}/activeSpeakerDetectionSampleAudio0.wav
  ${ARSDKSampleApps_RESOURCES_DIR}/activeSpeakerDetectionSampleAudio1.wav
  ${ARSDKSampleApps_RESOURCES_DIR}/activeSpeakerDetectionSampleAudioMixed.wav
  ${ARSDKSampleApps_RESOURCES_DIR}/activeSpeakerDetectionSampleDiarization.json
)
verify_sample_resources_not_git_lfs_pointers(ActiveSpeakerDetectionTritonClientApp ${ActiveSpeakerDetectionTritonClientApp_RESOURCE_FILES})

# Add resources and README.md file
add_custom_command(TARGET ActiveSpeakerDetectionTritonClientApp POST_BUILD
  COMMAND ${CMAKE_COMMAND} -E copy_if_different
  ${CMAKE_CURRENT_SOURCE_DIR}/README.md
  ${ActiveSpeakerDetectionTritonClientApp_RESOURCE_FILES}
  $<TARGET_FILE_DIR:ActiveSpeakerDetectionTritonClientApp>
)
