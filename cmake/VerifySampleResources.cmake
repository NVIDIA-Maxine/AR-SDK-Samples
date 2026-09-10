# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

function(verify_sample_resources_not_git_lfs_pointers APP_NAME)
  foreach(RESOURCE_PATH ${ARGN})
    if(NOT EXISTS "${RESOURCE_PATH}")
      message(FATAL_ERROR
        "Sample asset ${RESOURCE_PATH} used by ${APP_NAME} was not found.\n"
        "Install Git LFS, then run the following commands from ${PROJECT_SOURCE_DIR}:\n"
        "  git lfs install\n"
        "  git lfs pull")
    endif()

    file(READ "${RESOURCE_PATH}" RESOURCE_HEADER LIMIT 1024)
    string(FIND "${RESOURCE_HEADER}" "version https://git-lfs.github.com/spec/v1" GIT_LFS_POINTER_OFFSET)
    if(NOT GIT_LFS_POINTER_OFFSET EQUAL -1)
      message(FATAL_ERROR
        "Sample asset ${RESOURCE_PATH} used by ${APP_NAME} is still a Git LFS pointer file.\n"
        "Install Git LFS, then run the following commands from ${PROJECT_SOURCE_DIR}:\n"
        "  git lfs install\n"
        "  git lfs pull")
    endif()
  endforeach()
endfunction()
