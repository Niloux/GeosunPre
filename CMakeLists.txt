cmake_minimum_required(VERSION 3.24)
# Match ampere_plus engines: SASS for Ampere/Ada/Blackwell, compute_80 PTX for other GPUs >= 8.0.
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES "80;86-real;89-real;120-real" CACHE STRING "Target CUDA architectures")
endif()
project(GeosunPre VERSION 2.0.0 LANGUAGES C CXX CUDA)
option(GEOSUN_DELIVERY_MODE "Build desensitized delivery binaries" OFF)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_RUNTIME_LIBRARY Shared)
if(MSVC)
  set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>DLL")
  if(GEOSUN_DELIVERY_MODE)
    # Strip absolute developer source/build paths from __FILE__ macros (including Ceres CHECKs).
    file(TO_NATIVE_PATH "${CMAKE_BINARY_DIR}/_deps/ceres-src" GEOSUN_CERES_SRC_NATIVE)
    file(TO_NATIVE_PATH "${CMAKE_BINARY_DIR}" GEOSUN_BINARY_NATIVE)
    file(TO_NATIVE_PATH "${CMAKE_SOURCE_DIR}" GEOSUN_SOURCE_NATIVE)
    add_compile_options(
      $<$<COMPILE_LANGUAGE:C,CXX>:/experimental:deterministic>
      $<$<COMPILE_LANGUAGE:C,CXX>:/pathmap:${GEOSUN_CERES_SRC_NATIVE}=c>
      $<$<COMPILE_LANGUAGE:C,CXX>:/pathmap:${GEOSUN_BINARY_NATIVE}=b>
      $<$<COMPILE_LANGUAGE:C,CXX>:/pathmap:${GEOSUN_SOURCE_NATIVE}=s>)
  endif()
endif()
include(dependencies/dependencies.cmake)
find_package(CUDAToolkit REQUIRED)
# Keep changing build metadata out of the application's compile definitions.
file(GLOB_RECURSE GEOSUN_BUILD_INPUTS CONFIGURE_DEPENDS
  "${CMAKE_SOURCE_DIR}/src/*" "${CMAKE_SOURCE_DIR}/cmake/*"
  "${CMAKE_SOURCE_DIR}/dependencies/*.cmake")
list(APPEND GEOSUN_BUILD_INPUTS "${CMAKE_SOURCE_DIR}/CMakeLists.txt"
  "${CMAKE_SOURCE_DIR}/CMakePresets.json" "${CMAKE_BINARY_DIR}/CMakeCache.txt")
execute_process(COMMAND git symbolic-ref -q HEAD WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
  OUTPUT_VARIABLE GEOSUN_GIT_REF OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
foreach(git_path HEAD index packed-refs ${GEOSUN_GIT_REF})
  execute_process(COMMAND git rev-parse --git-path "${git_path}"
    WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}" OUTPUT_VARIABLE git_file
    OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET RESULT_VARIABLE git_result)
  if(git_result EQUAL 0)
    get_filename_component(git_file "${git_file}" ABSOLUTE BASE_DIR "${CMAKE_SOURCE_DIR}")
    if(EXISTS "${git_file}")
      list(APPEND GEOSUN_BUILD_INPUTS "${git_file}")
    endif()
  endif()
endforeach()
set(GEOSUN_BUILD_INFO "${CMAKE_BINARY_DIR}/generated/build_info.cpp")
add_custom_command(OUTPUT "${GEOSUN_BUILD_INFO}"
  COMMAND "${CMAKE_COMMAND}" "-DSOURCE_ROOT=${CMAKE_SOURCE_DIR}"
    "-DOUTPUT=${GEOSUN_BUILD_INFO}" "-DVERSION=${PROJECT_VERSION}"
    "-DDELIVERY=${GEOSUN_DELIVERY_MODE}"
    -P "${CMAKE_SOURCE_DIR}/cmake/build-info.cmake"
  DEPENDS ${GEOSUN_BUILD_INPUTS} VERBATIM)
# configs/default.json is the only copy of the default settings; editing it reconfigures.
include(cmake/embed-obfuscated.cmake)
set(GEOSUN_DEFAULTS "${CMAKE_SOURCE_DIR}/configs/default.json")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${GEOSUN_DEFAULTS}")
geosun_embed_json("${GEOSUN_DEFAULTS}" "${CMAKE_BINARY_DIR}/generated/default_settings.cpp"
  DefaultSettingsJson ${GEOSUN_DELIVERY_MODE})
function(geosun_configure_warnings target)
  if(MSVC)
    target_compile_options(${target} PRIVATE
      $<$<COMPILE_LANGUAGE:CXX>:/utf-8>
      $<$<COMPILE_LANGUAGE:CXX>:/W4>
      $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CONFIG:Release>>:/arch:AVX2>
      $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/utf-8>
      $<$<COMPILE_LANGUAGE:CUDA>:-diag-suppress=221>)
  else()
    target_compile_options(${target} PRIVATE
      $<$<COMPILE_LANGUAGE:CXX>:-Wall>
      $<$<COMPILE_LANGUAGE:CXX>:-Wextra>)
  endif()
endfunction()

# Layer 0: core runtime, image I/O, CUDA kernels, TensorRT inference, build metadata.
add_library(geosunpre_base STATIC
  src/core/runtime.cpp src/core/hardware_profile.cpp src/core/image.cpp src/core/image_ops.cpp
  src/gpu/device_cuda.cpp src/gpu/diffuse_recolor_cuda.cu src/gpu/inference_trt.cpp
  src/gpu/keypoints_cuda.cu src/gpu/nvjpeg_codec.cpp src/gpu/nvjpeg_codec_cuda.cu
  src/gpu/photometric_norm_cuda.cu src/gpu/preprocessing_cuda.cu src/gpu/sky_refine_cuda.cu
  src/gpu/supervision_cuda.cu
  "${GEOSUN_BUILD_INFO}"
  "${CMAKE_BINARY_DIR}/generated/default_settings.cpp")
target_include_directories(geosunpre_base PUBLIC src ${tensorrt_SOURCE_DIR}/include)
target_include_directories(geosunpre_base SYSTEM PUBLIC ${CMAKE_BINARY_DIR}
  "${GEOSUN_JPEG_INSTALL}/include"
  ${libpng_SOURCE_DIR} ${libpng_BINARY_DIR}
  ${zlib_SOURCE_DIR} ${zlib_BINARY_DIR})
target_link_libraries(geosunpre_base PUBLIC Eigen3::Eigen nlohmann_json::nlohmann_json
  jpeg-static png_static zlibstatic CUDA::cudart CUDA::nvjpeg
  $<$<PLATFORM_ID:Windows>:psapi> $<$<PLATFORM_ID:Linux>:dl>)
if(WIN32)
  target_compile_definitions(geosunpre_base PUBLIC NOMINMAX WIN32_LEAN_AND_MEAN)
endif()
if(GEOSUN_DELIVERY_MODE)
  target_compile_definitions(geosunpre_base PUBLIC GEOSUN_DELIVERY_MODE=1)
endif()

# Layer 1: camera model, poses, rolling shutter math, P3P / essential pose solvers.
add_library(geosunpre_model STATIC
  src/geometry/camera.cpp src/geometry/model.cpp src/geometry/solvers.cpp)
target_link_libraries(geosunpre_model PUBLIC geosunpre_base)

# Layer 2: scene, binary cache, LAS/PLY, COLMAP binary I/O, valid-domain crop, supervision maps.
add_library(geosunpre_io STATIC
  src/io/scene.cpp src/io/cache.cpp src/io/las.cpp src/io/colmap.cpp src/io/crop.cpp
  src/io/supervision_map.cpp)
target_link_libraries(geosunpre_io PUBLIC geosunpre_model PRIVATE zstd_static)

# Layer 3: frontend, SfM, alignment, monocular/photometric/static-masks/supervision, export.
add_library(geosunpre_stages STATIC
  src/frontend/frontend.cpp
  src/geometry/dynamic_las_filter.cpp
  src/geometry/las_warp.cpp
  src/geometry/monocular.cpp
  src/geometry/photometric.cpp src/geometry/photometric_tracks.cpp
  src/geometry/photometric_solver.cpp src/geometry/photometric_diffuse.cpp
  src/geometry/static_masks.cpp src/geometry/static_masks_sky.cpp
  src/geometry/static_masks_detectors.cpp
  src/geometry/supervision.cpp
  src/sfm/verification.cpp src/sfm/guided.cpp src/sfm/rig.cpp src/sfm/global_sfm.cpp
  src/sfm/reconstruction.cpp
  src/sfm/optimization.cpp src/sfm/gpu_ba.cpp src/sfm/gpu_ba_cuda.cu src/sfm/structure.cpp
  src/sfm/rig_rescue.cpp src/sfm/shutter.cpp
  src/alignment/alignment.cpp
  src/export/bundle_export.cpp)
target_link_libraries(geosunpre_stages PUBLIC geosunpre_io Ceres::ceres nanoflann::nanoflann
  CUDA::cublas CUDA::cusolver CUDA::cusparse)

# Layer 4: CLI pipeline orchestration.
add_library(geosunpre_app STATIC
  src/app/pipeline.cpp)
target_link_libraries(geosunpre_app PUBLIC geosunpre_stages)

foreach(geosun_layer geosunpre_base geosunpre_model geosunpre_io geosunpre_stages geosunpre_app)
  geosun_configure_warnings(${geosun_layer})
endforeach()

set(GEOSUN_PRE_SOURCES src/app/main.cpp)
if(WIN32)
  set(GEOSUN_RC_FILETYPE "VFT_APP")
  if(GEOSUN_DELIVERY_MODE)
    set(GEOSUN_RC_DESCRIPTION "Geosun Preprocess Engine")
    set(GEOSUN_RC_INTERNAL_NAME "gs_pre")
    set(GEOSUN_RC_FILENAME "gs_pre.exe")
    set(GEOSUN_RC_PRODUCT "Geosun 3DGS SDK")
  else()
    set(GEOSUN_RC_DESCRIPTION "GeosunPre")
    set(GEOSUN_RC_INTERNAL_NAME "geosunpre")
    set(GEOSUN_RC_FILENAME "geosunpre.exe")
    set(GEOSUN_RC_PRODUCT "GeosunPre")
  endif()
  set(GEOSUN_PRE_RC "${CMAKE_BINARY_DIR}/generated/geosunpre_version.rc")
  configure_file("${CMAKE_SOURCE_DIR}/cmake/version.rc.in" "${GEOSUN_PRE_RC}" @ONLY)
  list(APPEND GEOSUN_PRE_SOURCES "${GEOSUN_PRE_RC}")
endif()

add_executable(geosunpre ${GEOSUN_PRE_SOURCES})
target_link_libraries(geosunpre PRIVATE geosunpre_app)
geosun_configure_warnings(geosunpre)
if(MSVC AND GEOSUN_DELIVERY_MODE)
  target_link_options(geosunpre PRIVATE /DEBUG:NONE)
endif()
set_target_properties(geosunpre PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
if(GEOSUN_DELIVERY_MODE)
  set_target_properties(geosunpre PROPERTIES OUTPUT_NAME "gs_pre")
endif()

if(WIN32)
  set(GEOSUN_RC_FILETYPE "VFT_DLL")
  set(GEOSUN_RC_DESCRIPTION "Geosun 3DGS SDK")
  set(GEOSUN_RC_INTERNAL_NAME "geosun_sdk")
  set(GEOSUN_RC_FILENAME "geosun_sdk.dll")
  set(GEOSUN_RC_PRODUCT "Geosun 3DGS SDK")
  set(GEOSUN_SDK_RC "${CMAKE_BINARY_DIR}/generated/geosun_sdk_version.rc")
  configure_file("${CMAKE_SOURCE_DIR}/cmake/version.rc.in" "${GEOSUN_SDK_RC}" @ONLY)

  add_library(geosun_sdk SHARED sdk/src/geosun_sdk.cpp "${GEOSUN_SDK_RC}")
  target_include_directories(geosun_sdk
    PUBLIC "${CMAKE_SOURCE_DIR}/sdk/include"
    PRIVATE "${CMAKE_SOURCE_DIR}/src")
  target_link_libraries(geosun_sdk PRIVATE nlohmann_json::nlohmann_json)
  target_compile_definitions(geosun_sdk PRIVATE GEOSUN_SDK_EXPORTS NOMINMAX WIN32_LEAN_AND_MEAN
    GEOSUN_SDK_VERSION="${PROJECT_VERSION}")
  if(GEOSUN_DELIVERY_MODE)
    target_compile_definitions(geosun_sdk PRIVATE GEOSUN_DELIVERY_MODE=1)
  endif()
  if(MSVC)
    target_compile_options(geosun_sdk PRIVATE /utf-8 /W4)
    if(GEOSUN_DELIVERY_MODE)
      target_link_options(geosun_sdk PRIVATE /DEBUG:NONE)
    endif()
  endif()
  set_target_properties(geosun_sdk PROPERTIES
    MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>"
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/sdk/bin"
    ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/sdk/lib")

  add_subdirectory(sdk/examples/cpp_host)
  set_target_properties(geosun_sdk_example PROPERTIES
    MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>"
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/sdk/bin")
endif()

enable_testing()
add_executable(geosunpre_tests
  tests/test_main.cpp
  tests/test_core_io.cpp
  tests/test_geometry_supervision.cpp
  tests/test_sfm_alignment.cpp
  tests/test_gpu_ba_and_regressions.cpp)
target_include_directories(geosunpre_tests PRIVATE "${CMAKE_SOURCE_DIR}/tests")
target_link_libraries(geosunpre_tests PRIVATE geosunpre_app)
geosun_configure_warnings(geosunpre_tests)
if(MSVC)
  target_compile_options(geosunpre_tests PRIVATE /bigobj)
endif()
set_target_properties(geosunpre_tests PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
add_test(NAME geosunpre_unit_tests COMMAND geosunpre_tests WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}")

if(WIN32)
  add_executable(geosun_sdk_mock_worker sdk/tests/mock_worker.cpp)
  target_include_directories(geosun_sdk_mock_worker PRIVATE "${CMAKE_SOURCE_DIR}/src")
  target_link_libraries(geosun_sdk_mock_worker PRIVATE nlohmann_json::nlohmann_json)
  if(MSVC)
    target_compile_options(geosun_sdk_mock_worker PRIVATE /utf-8 /W4)
  endif()
  set_target_properties(geosun_sdk_mock_worker PROPERTIES
    MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>"
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/sdk/bin")

  add_executable(geosun_sdk_tests sdk/tests/sdk_tests.cpp)
  add_dependencies(geosun_sdk_tests geosun_sdk_mock_worker)
  target_link_libraries(geosun_sdk_tests PRIVATE geosun_sdk)
  target_compile_definitions(geosun_sdk_tests PRIVATE GEOSUN_SDK_VERSION="${PROJECT_VERSION}")
  if(GEOSUN_DELIVERY_MODE)
    target_compile_definitions(geosun_sdk_tests PRIVATE GEOSUN_DELIVERY_MODE=1)
  endif()
  if(MSVC)
    target_compile_options(geosun_sdk_tests PRIVATE /utf-8 /W4)
  endif()
  set_target_properties(geosun_sdk_tests PROPERTIES
    MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>"
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/sdk/bin")
  add_test(NAME geosun_sdk_unit_tests COMMAND geosun_sdk_tests WORKING_DIRECTORY "${CMAKE_BINARY_DIR}/sdk/bin")
endif()

install(TARGETS geosunpre RUNTIME DESTINATION .)
install(DIRECTORY docs DESTINATION .)
install(FILES README.md DESTINATION .)
