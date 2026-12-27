include(FetchContent)
set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
set(BUILD_TESTING OFF CACHE BOOL "" FORCE)
set(BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(BUILD_BENCHMARKS OFF CACHE BOOL "" FORCE)
set(BUILD_DOC OFF CACHE BOOL "" FORCE)
set(EIGEN_BUILD_DOC OFF CACHE BOOL "" FORCE)
FetchContent_Declare(eigen URL https://gitlab.com/libeigen/eigen/-/archive/3.4.0/eigen-3.4.0.tar.gz
  URL_HASH SHA512=BA75ECB760E32ACF4CEAF27115468E65D4F77C44F8D519B5A13E7940AF2C03A304AD433368CB6D55431F307C5C39E2666AB41D34442DB3CF441638E51F5C3B6A)
FetchContent_MakeAvailable(eigen)
set(Eigen3_DIR "${eigen_BINARY_DIR}" CACHE PATH "" FORCE)
set(MINIGLOG ON CACHE BOOL "" FORCE)
set(MINIGLOG_MAX_LOG_LEVEL -1 CACHE STRING "" FORCE)
set(GFLAGS OFF CACHE BOOL "" FORCE)
set(SUITESPARSE OFF CACHE BOOL "" FORCE)
set(LAPACK OFF CACHE BOOL "" FORCE)
set(EIGENSPARSE ON CACHE BOOL "" FORCE)
set(EIGENMETIS OFF CACHE BOOL "" FORCE)
set(USE_CUDA ON CACHE BOOL "" FORCE)
set(SCHUR_SPECIALIZATIONS ON CACHE BOOL "" FORCE)
set(PROVIDE_UNINSTALL_TARGET OFF CACHE BOOL "" FORCE)
FetchContent_Declare(ceres URL https://codeload.github.com/ceres-solver/ceres-solver/tar.gz/refs/tags/2.2.0
  URL_HASH SHA512=D4CEFE5851E25BD3C7B76352092D8D549EB371AF2E35A325736554C54FE58A3523658697C3E2D65AF660FE6895AE3D96FE31BD1875870474FC4B6FED3BBDFAE9)
FetchContent_MakeAvailable(ceres)
include("${CMAKE_CURRENT_LIST_DIR}/ceres-schur.cmake")
if(MSVC)
  target_compile_options(ceres PRIVATE
    /utf-8
    $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CONFIG:Release>>:/arch:AVX2>)
endif()
FetchContent_Declare(json URL https://codeload.github.com/nlohmann/json/tar.gz/refs/tags/v3.12.0
  URL_HASH SHA512=6CC1E86261F8FAC21CC17A33DA3B6B3C3CD5C116755651642AF3C9E99BB3538FD42C1BD50397A77C8FB6821BC62D90E6B91BCDDE77A78F58F2416C62FC53B97D)
FetchContent_Declare(nanoflann URL https://codeload.github.com/jlblancoc/nanoflann/tar.gz/refs/tags/v1.7.1
  URL_HASH SHA512=258B2145F2972F6E6CBFA524DFADA15F6D66FD53AB81CD55924F159C6C05EB55C56426039BDED0357EA707C34DF3CA04FA4875A42BAEECB5E6B5F4A57FEAC808)
set(NANOFLANN_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(NANOFLANN_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(MASTER_PROJECT_HAS_TARGET_UNINSTALL ON CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(json nanoflann)

set(ZLIB_COMPAT ON CACHE BOOL "" FORCE)
set(ZLIB_ENABLE_TESTS OFF CACHE BOOL "" FORCE)
set(ZLIBNG_ENABLE_TESTS OFF CACHE BOOL "" FORCE)
set(WITH_GTEST OFF CACHE BOOL "" FORCE)
set(WITH_BENCHMARKS OFF CACHE BOOL "" FORCE)
set(WITH_BENCHMARK_APPS OFF CACHE BOOL "" FORCE)
set(SKIP_INSTALL_ALL ON CACHE BOOL "" FORCE)
FetchContent_Declare(zlib URL https://codeload.github.com/zlib-ng/zlib-ng/tar.gz/refs/tags/2.2.4
  URL_HASH SHA512=F49A89497988DB55A2F2375F79443E7E2C57470DBD94B35AE38A39D988EB42F8ECC295A1BD68845FC273B59EA508D0E74B142585D85B7E869DD3C01CC6923D8D)
FetchContent_MakeAvailable(zlib)
get_target_property(_geosun_zlib_aliased zlibstatic ALIASED_TARGET)
if(_geosun_zlib_aliased)
  set(_geosun_zlib_target "${_geosun_zlib_aliased}")
else()
  set(_geosun_zlib_target zlibstatic)
endif()
target_include_directories(${_geosun_zlib_target} PUBLIC "${zlib_SOURCE_DIR}" "${zlib_BINARY_DIR}")
if(NOT TARGET ZLIB::ZLIB)
  add_library(ZLIB::ZLIB ALIAS ${_geosun_zlib_target})
endif()

set(PNG_SHARED OFF CACHE BOOL "" FORCE)
set(PNG_STATIC ON CACHE BOOL "" FORCE)
set(PNG_TESTS OFF CACHE BOOL "" FORCE)
set(PNG_TOOLS OFF CACHE BOOL "" FORCE)
set(PNG_BUILD_ZLIB ON CACHE BOOL "" FORCE)
set(ZLIB_FOUND TRUE CACHE BOOL "" FORCE)
set(ZLIB_INCLUDE_DIRS "${zlib_SOURCE_DIR};${zlib_BINARY_DIR}" CACHE STRING "" FORCE)
set(ZLIB_LIBRARIES zlibstatic CACHE STRING "" FORCE)
FetchContent_Declare(libpng URL https://codeload.github.com/pnggroup/libpng/tar.gz/refs/tags/v1.6.44
  URL_HASH SHA512=C023BC7DCF3D0EA045A63204F2266B2C53B601B99D7C5F5A7B547BC9A48B205A277F699EEFA47F136483F495175B226527097CD447D6B0FBCEB029EB43638F63)
FetchContent_MakeAvailable(libpng)
target_include_directories(png_static PUBLIC "${zlib_SOURCE_DIR}" "${zlib_BINARY_DIR}")

FetchContent_Declare(zstd URL https://codeload.github.com/facebook/zstd/tar.gz/refs/tags/v1.5.7
  URL_HASH SHA512=26E441267305F6E58080460F96AB98645219A90D290A533410B1B0B1D2F870721C95F8384E342EE647C5E968385A5B7E30C2D04340C37F59B3E6D86762C3260C)
FetchContent_MakeAvailable(zstd)
file(GLOB _geosun_zstd_sources CONFIGURE_DEPENDS
  "${zstd_SOURCE_DIR}/lib/common/*.c"
  "${zstd_SOURCE_DIR}/lib/compress/*.c"
  "${zstd_SOURCE_DIR}/lib/decompress/*.c")
add_library(zstd_static STATIC ${_geosun_zstd_sources})
target_include_directories(zstd_static
  PUBLIC "${zstd_SOURCE_DIR}/lib"
  PRIVATE "${zstd_SOURCE_DIR}/lib/common")
target_compile_definitions(zstd_static PRIVATE
  XXH_NAMESPACE=ZSTD_
  ZSTD_DISABLE_ASM
  ZSTD_LEGACY_SUPPORT=0)
if(MSVC)
  target_compile_options(zstd_static PRIVATE /W0 $<$<CONFIG:Release>:/arch:AVX2>)
endif()

include(ExternalProject)
file(GLOB _geosun_nasm_hints
  "$ENV{LOCALAPPDATA}/vcpkg/downloads/tools/nasm/*"
  "C:/Program Files/NASM"
  "C:/nasm")
find_program(GEOSUN_NASM nasm
  HINTS ${_geosun_nasm_hints}
  PATHS "$ENV{LOCALAPPDATA}/vcpkg/downloads/tools/nasm/nasm-2.16.03")
if(GEOSUN_NASM)
  set(GEOSUN_JPEG_SIMD ON)
else()
  set(GEOSUN_JPEG_SIMD OFF)
endif()
message(STATUS "libjpeg-turbo SIMD: ${GEOSUN_JPEG_SIMD} (nasm=${GEOSUN_NASM})")
set(GEOSUN_JPEG_INSTALL "${CMAKE_BINARY_DIR}/_deps/libjpeg_turbo-install")
if(MSVC)
  set(GEOSUN_JPEG_LIB "${GEOSUN_JPEG_INSTALL}/lib/jpeg-static.lib")
else()
  set(GEOSUN_JPEG_LIB "${GEOSUN_JPEG_INSTALL}/lib/libjpeg.a")
endif()
if(CMAKE_BUILD_TYPE)
  set(GEOSUN_JPEG_BUILD_TYPE "${CMAKE_BUILD_TYPE}")
else()
  set(GEOSUN_JPEG_BUILD_TYPE "Release")
endif()
file(MAKE_DIRECTORY "${GEOSUN_JPEG_INSTALL}/include")
set(GEOSUN_JPEG_CMAKE_ARGS
  "-DCMAKE_BUILD_TYPE=${GEOSUN_JPEG_BUILD_TYPE}"
  "-DCMAKE_C_COMPILER=${CMAKE_C_COMPILER}"
  "-DCMAKE_MAKE_PROGRAM=${CMAKE_MAKE_PROGRAM}"
  "-DCMAKE_INSTALL_PREFIX=${GEOSUN_JPEG_INSTALL}"
  "-DCMAKE_INSTALL_LIBDIR=lib"
  "-DENABLE_SHARED=OFF"
  "-DENABLE_STATIC=ON"
  "-DWITH_TURBOJPEG=OFF"
  "-DWITH_JAVA=OFF"
  "-DWITH_SIMD=${GEOSUN_JPEG_SIMD}"
  "-DWITH_CRT_DLL=ON")
if(GEOSUN_NASM)
  list(APPEND GEOSUN_JPEG_CMAKE_ARGS "-DCMAKE_ASM_NASM_COMPILER=${GEOSUN_NASM}")
endif()
ExternalProject_Add(libjpeg_turbo_ext
  URL https://codeload.github.com/libjpeg-turbo/libjpeg-turbo/tar.gz/refs/tags/3.0.4
  URL_HASH SHA512=F43E1B6B9D048E29E381796C71E1C34A04C0F1C52C1F462DB9F9930CFC75D69A50861BE2570A6A4ADC26A4183B6601300FD9D5553C06BC042F0D32FC1E408ED9
  PREFIX "${CMAKE_BINARY_DIR}/_deps/libjpeg_turbo-ext"
  CMAKE_ARGS ${GEOSUN_JPEG_CMAKE_ARGS}
  BUILD_BYPRODUCTS "${GEOSUN_JPEG_LIB}")
add_library(jpeg-static STATIC IMPORTED GLOBAL)
add_dependencies(jpeg-static libjpeg_turbo_ext)
set_target_properties(jpeg-static PROPERTIES
  IMPORTED_LOCATION "${GEOSUN_JPEG_LIB}"
  INTERFACE_INCLUDE_DIRECTORIES "${GEOSUN_JPEG_INSTALL}/include")
# Only the public C++ ABI headers are used. The runtime DLL is loaded when
# inference starts; input preparation and export do not load a GPU model.
set(tensorrt_SOURCE_DIR "${CMAKE_BINARY_DIR}/_deps/tensorrt-headers-10.13")
file(MAKE_DIRECTORY "${tensorrt_SOURCE_DIR}/include")
set(tensorrt_headers
  NvInferImpl.h=73cbf708a2f8a57967cb86e97fc38eed096df11c47b6d76090cbd8fcc21993ea
  NvInferLegacyDims.h=3e10fe5b85545f2e956e6935271badf0b1c72553b698000a61d46d69c5d53030
  NvInferPluginBase.h=774e457b2e80f27502ea1aed8132949f6e0788251b5374948e1bfdc9de9fb0ee
  NvInferRuntime.h=c6ef78bbd8d12c8affa22961d136951e87e7b4c2a405fe44aef40b35264e3686
  NvInferRuntimeBase.h=cf979038f28817ebee3b2899322aadda4566dafcd8a060c18bf2bdff511dfc8a
  NvInferRuntimeCommon.h=9461c9d07403c5dd1f8a6dea17fa5c3fe5cef7c4290c6768370a1d8139d4ac5d
  NvInferRuntimePlugin.h=d337b34b7b7efc1c65ba3405a6551389063669cb0c51704f91578b5f817999fc
  NvInferVersion.h=1a79848e8ad9a56930f08a630c01fc7dc2e6a0fdde6904dceeb1b47825f9bced)
foreach(entry IN LISTS tensorrt_headers)
  string(REPLACE "=" ";" parts "${entry}")
  list(GET parts 0 header)
  list(GET parts 1 expected)
  set(path "${tensorrt_SOURCE_DIR}/include/${header}")
  if(EXISTS "${path}")
    file(SHA256 "${path}" actual)
    if(NOT actual STREQUAL expected)
      message(FATAL_ERROR "TensorRT header checksum mismatch: ${path}. Remove it and reconfigure.")
    endif()
  else()
    file(DOWNLOAD "https://raw.githubusercontent.com/NVIDIA/TensorRT/b8db91e15be2cae4465ac17fab19e0f969e45407/include/${header}"
      "${path}.pending" EXPECTED_HASH "SHA256=${expected}" TIMEOUT 60 INACTIVITY_TIMEOUT 30 TLS_VERIFY ON)
    file(RENAME "${path}.pending" "${path}")
  endif()
endforeach()
