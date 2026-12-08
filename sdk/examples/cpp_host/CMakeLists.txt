cmake_minimum_required(VERSION 3.20)
project(geosun_sdk_example LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

add_executable(geosun_sdk_example main.cpp)

if(TARGET geosun_sdk)
  target_link_libraries(geosun_sdk_example PRIVATE geosun_sdk)
else()
  get_filename_component(GEOSUN_SDK_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../.." ABSOLUTE)
  add_library(geosun_sdk SHARED IMPORTED)
  set_target_properties(geosun_sdk PROPERTIES
    IMPORTED_IMPLIB "${GEOSUN_SDK_ROOT}/lib/geosun_sdk.lib"
    IMPORTED_LOCATION "${GEOSUN_SDK_ROOT}/bin/geosun_sdk.dll"
    INTERFACE_INCLUDE_DIRECTORIES "${GEOSUN_SDK_ROOT}/include"
  )
  target_link_libraries(geosun_sdk_example PRIVATE geosun_sdk)
  add_custom_command(TARGET geosun_sdk_example POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
      "${GEOSUN_SDK_ROOT}/bin/geosun_sdk.dll"
      "$<TARGET_FILE_DIR:geosun_sdk_example>/geosun_sdk.dll"
  )
endif()

if(MSVC)
  target_compile_options(geosun_sdk_example PRIVATE /utf-8 /W4)
endif()
