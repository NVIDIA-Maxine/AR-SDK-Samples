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

#######################
# Interface to OpenCV #
#######################
if(NOT TARGET OpenCV AND NOT TARGET opencv346 AND NOT TARGET opencv4120)
  if(MSVC)
    # Prebuilt OpenCV is vendored per target architecture as opencv/<arch>/{include,lib,bin}.
    # The target name carries the OpenCV version, which differs between architectures.
    if(CMAKE_SYSTEM_PROCESSOR MATCHES "ARM64|arm64|aarch64")
      set(OpenCV_ARCH arm64)
      set(OpenCV_TARGET opencv4120)
      set(OpenCV_WORLD_LIB opencv_world4120)
    else()
      set(OpenCV_ARCH x64)
      set(OpenCV_TARGET opencv346)
      set(OpenCV_WORLD_LIB opencv_world346)
    endif()

    set(OpenCV_ARCH_DIR ${CMAKE_CURRENT_SOURCE_DIR}/opencv/${OpenCV_ARCH})
    set(OpenCV_INCLUDE_DIRS ${OpenCV_ARCH_DIR}/include ${OpenCV_ARCH_DIR}/include/opencv2)
    set(OpenCV_LIBRARY_DIR ${OpenCV_ARCH_DIR}/lib)
    set(OpenCV_BINARY_DIR ${OpenCV_ARCH_DIR}/bin)

    if(NOT EXISTS ${OpenCV_LIBRARY_DIR}/${OpenCV_WORLD_LIB}.lib)
      message(FATAL_ERROR "No ${OpenCV_ARCH} OpenCV found at ${OpenCV_LIBRARY_DIR}/${OpenCV_WORLD_LIB}.lib")
    endif()

    add_library(${OpenCV_TARGET} INTERFACE)
    target_include_directories(${OpenCV_TARGET} INTERFACE ${OpenCV_INCLUDE_DIRS})
    target_link_libraries(${OpenCV_TARGET} INTERFACE
      $<$<CONFIG:Debug>:${OpenCV_LIBRARY_DIR}/${OpenCV_WORLD_LIB}d.lib>
      $<$<NOT:$<CONFIG:Debug>>:${OpenCV_LIBRARY_DIR}/${OpenCV_WORLD_LIB}.lib>
    )
    set_target_properties(${OpenCV_TARGET} PROPERTIES
      DYNAMIC_LIBRARY_DIR "${OpenCV_BINARY_DIR}")

    add_library(OpenCV INTERFACE)
    target_link_libraries(OpenCV INTERFACE ${OpenCV_TARGET})
    set_target_properties(OpenCV PROPERTIES
      DYNAMIC_LIBRARY_DIR "${OpenCV_BINARY_DIR}")

    message(STATUS "OpenCV (${OpenCV_ARCH}): ${OpenCV_ARCH_DIR}")
  else()
    find_package(OpenCV REQUIRED
      PATHS /usr/local /usr
      PATH_SUFFIXES share/OpenCV share/opencv4)
    add_library(OpenCV INTERFACE)
    target_link_libraries(OpenCV INTERFACE ${OpenCV_LIBRARIES})

    message("OpenCV_INCLUDE_DIRS ${OpenCV_INCLUDE_DIRS}")
    message("OpenCV_LIBRARIES ${OpenCV_LIBRARIES}")
    message("OpenCV_LIBS ${OpenCV_LIBS}")
  endif()

endif()

if(NOT TARGET TensorRT)
  if(NOT MSVC)
    find_package(TensorRT 10.9 REQUIRED)
    add_library(TensorRT INTERFACE)
    target_include_directories(TensorRT INTERFACE ${TensorRT_INCLUDE_DIRS})
    target_link_libraries(TensorRT INTERFACE ${TensorRT_LIBRARIES})

    message("TensorRT_INCLUDE_DIRS ${TensorRT_INCLUDE_DIRS}")
    message("TensorRT_LIBRARIES ${TensorRT_LIBRARIES}")
  endif()
endif()

####################
# Interface to GLM #
####################
if(NOT TARGET GLM)
  find_path(GLM_INCLUDE_DIR glm/glm.hpp
    PATH_SUFFIXES include
    PATHS
    glm
    /usr/local/include/glm
  )
  add_library(GLM INTERFACE)
  target_include_directories(GLM INTERFACE ${GLM_INCLUDE_DIR})
endif()

#####################
# Interface to GLFW #
#####################
if(NOT WIN32 AND NOT TARGET glfw)
  set(GLFW_STAGED_ROOT ${CMAKE_BINARY_DIR}/extras/GLFW)
  find_path(GLFW_STAGED_INCLUDE_DIR GLFW/glfw3.h
    PATHS ${GLFW_STAGED_ROOT}/include
    NO_DEFAULT_PATH)
  find_library(GLFW_STAGED_LIBRARY
    NAMES glfw
    PATHS ${GLFW_STAGED_ROOT}/lib64 ${GLFW_STAGED_ROOT}/lib
    NO_DEFAULT_PATH)

  if(GLFW_STAGED_INCLUDE_DIR AND GLFW_STAGED_LIBRARY)
    message(STATUS "GLFW include: ${GLFW_STAGED_INCLUDE_DIR}")
    message(STATUS "GLFW library: ${GLFW_STAGED_LIBRARY}")
    add_library(glfw INTERFACE)
    target_include_directories(glfw INTERFACE ${GLFW_STAGED_INCLUDE_DIR})
    target_link_libraries(glfw INTERFACE ${GLFW_STAGED_LIBRARY})
  else()
    find_package(glfw3 QUIET CONFIG)
    if(TARGET glfw)
      get_target_property(GLFW_TARGET_IMPORTED glfw IMPORTED)
      if(GLFW_TARGET_IMPORTED)
        set_property(TARGET glfw PROPERTY IMPORTED_GLOBAL TRUE)
      endif()
    elseif(TARGET glfw3)
      get_target_property(GLFW3_TARGET_IMPORTED glfw3 IMPORTED)
      if(GLFW3_TARGET_IMPORTED)
        set_property(TARGET glfw3 PROPERTY IMPORTED_GLOBAL TRUE)
      endif()
      add_library(glfw INTERFACE)
      target_link_libraries(glfw INTERFACE glfw3)
    endif()

    if(NOT TARGET glfw)
      find_path(GLFW_INCLUDE_DIR GLFW/glfw3.h)
      find_library(GLFW_LIBRARY NAMES glfw glfw3)
      if(NOT GLFW_INCLUDE_DIR OR NOT GLFW_LIBRARY)
        message(FATAL_ERROR
          "GLFW development files were not found. Install libglfw3-dev on Ubuntu, glfw-devel on RHEL, "
          "or run build_samples.sh to stage GLFW under ${GLFW_STAGED_ROOT}.")
      endif()

      message(STATUS "GLFW include: ${GLFW_INCLUDE_DIR}")
      message(STATUS "GLFW library: ${GLFW_LIBRARY}")
      add_library(glfw INTERFACE)
      target_include_directories(glfw INTERFACE ${GLFW_INCLUDE_DIR})
      target_link_libraries(glfw INTERFACE ${GLFW_LIBRARY})
    endif()
  endif()
endif()
