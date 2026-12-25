cmake_minimum_required(VERSION 3.20)
project(dexter_metal LANGUAGES CXX OBJCXX)

# Zero third-party dependencies: system Apple frameworks only.
if(NOT APPLE)
  message(FATAL_ERROR "dexter-metal requires macOS / Apple frameworks")
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_OBJCXX_STANDARD 20)
set(CMAKE_OBJCXX_STANDARD_REQUIRED ON)
set(CMAKE_OBJCXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()
# Task contract: -O2 for all code.
set(CMAKE_CXX_FLAGS_RELEASE "-O2 -DNDEBUG")
set(CMAKE_OBJCXX_FLAGS_RELEASE "-O2 -DNDEBUG")
set(CMAKE_C_FLAGS_RELEASE "-O2 -DNDEBUG")

# MetalPerformancePrimitives is a headers-only framework in the SDK (Metal 4.1 MPP).
execute_process(
  COMMAND xcrun --show-sdk-path
  OUTPUT_VARIABLE DEXTER_SDK_PATH
  OUTPUT_STRIP_TRAILING_WHITESPACE
  ERROR_QUIET)
set(DEXTER_MPP_INCLUDE_DIR "")
if(DEXTER_SDK_PATH)
  set(DEXTER_MPP_INCLUDE_DIR
      "${DEXTER_SDK_PATH}/System/Library/Frameworks/MetalPerformancePrimitives.framework/Versions/A/Headers")
endif()

# System frameworks only (linked via find_library -> absolute /System/Library paths).
set(DEXTER_FRAMEWORK_NAMES
  Foundation
  Metal
  ImageIO
  CoreGraphics
  CoreServices
  CoreFoundation
  Accelerate
  UniformTypeIdentifiers
  QuartzCore
  CoreVideo)
set(DEXTER_FRAMEWORKS "")
foreach(fw ${DEXTER_FRAMEWORK_NAMES})
  find_library(DEXTER_FW_${fw} ${fw})
  if(DEXTER_FW_${fw})
    list(APPEND DEXTER_FRAMEWORKS ${DEXTER_FW_${fw}})
  else()
    message(STATUS "dexter: system framework ${fw} not found (skipped)")
  endif()
endforeach()

# Source discovery: tolerate .mm/.cpp variants and partially-integrated trees.
# Required planned files:
#   core (preproc + engines): src/tokenizer.cpp src/layout.cpp src/preprocess.cpp
#       src/weights.cpp src/vision_engine.mm src/text_engine.mm (+ Track1 helpers)
#   server-only: src/main.cpp src/ws_server.cpp src/msgpack.cpp
set(DEXTER_CORE_SOURCES "")
set(DEXTER_CORE_MISSING "")

foreach(f src/tokenizer.cpp src/layout.cpp src/preprocess.cpp src/weights.cpp
          src/jpeg_decode.cpp src/json.cpp)
  if(EXISTS "${CMAKE_SOURCE_DIR}/${f}")
    list(APPEND DEXTER_CORE_SOURCES "${f}")
  else()
    list(APPEND DEXTER_CORE_MISSING "${f}")
  endif()
endforeach()

foreach(mod vision_engine text_engine)
  if(EXISTS "${CMAKE_SOURCE_DIR}/src/${mod}.mm")
    list(APPEND DEXTER_CORE_SOURCES "src/${mod}.mm")
  elseif(EXISTS "${CMAKE_SOURCE_DIR}/src/${mod}.cpp")
    list(APPEND DEXTER_CORE_SOURCES "src/${mod}.cpp")
  else()
    list(APPEND DEXTER_CORE_MISSING "src/${mod}.{mm,cpp}")
  endif()
endforeach()

# Track 3 embeds shaders/text_backbone.metal into build/text_backbone_metal.inc.
set(DEXTER_TEXT_SHADER_INC "${CMAKE_BINARY_DIR}/text_backbone_metal.inc")
add_custom_command(
  OUTPUT "${DEXTER_TEXT_SHADER_INC}"
  COMMAND python3 "${CMAKE_SOURCE_DIR}/scripts/embed_shader.py"
          "${CMAKE_SOURCE_DIR}/shaders/text_backbone.metal" "${DEXTER_TEXT_SHADER_INC}"
  DEPENDS "${CMAKE_SOURCE_DIR}/shaders/text_backbone.metal"
          "${CMAKE_SOURCE_DIR}/scripts/embed_shader.py"
  COMMENT "Embedding text_backbone.metal")
add_custom_target(dexter_text_shader_inc DEPENDS "${DEXTER_TEXT_SHADER_INC}")

if(DEXTER_CORE_MISSING)
  message(STATUS "dexter: core sources not present yet: ${DEXTER_CORE_MISSING}")
else()
  message(STATUS "dexter: core sources: ${DEXTER_CORE_SOURCES}")
endif()

find_package(Threads REQUIRED)

function(dexter_configure_target target)
  target_include_directories(${target} PRIVATE
    "${CMAKE_SOURCE_DIR}/include"
    "${CMAKE_SOURCE_DIR}"
    "${CMAKE_SOURCE_DIR}/third_party"
    "${CMAKE_BINARY_DIR}"
    ${DEXTER_MPP_INCLUDE_DIR})
  target_compile_options(${target} PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-O2 -ffp-contract=off -Wno-deprecated-declarations>
    $<$<COMPILE_LANGUAGE:OBJCXX>:-O2 -fobjc-arc -ffp-contract=off -Wno-deprecated-declarations>
    -fno-omit-frame-pointer)
  target_compile_definitions(${target} PRIVATE
    DEXTER_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
    DEXTER_SHADER_DIR="${CMAKE_SOURCE_DIR}/shaders")
  target_link_libraries(${target} PRIVATE ${DEXTER_FRAMEWORKS} Threads::Threads)
  add_dependencies(${target} dexter_text_shader_inc)
  set_target_properties(${target} PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
    BUILD_RPATH "")
endfunction()

# ---- dexter-server (binary) ----
set(DEXTER_SERVER_ONLY "")
set(DEXTER_SERVER_MISSING "")
foreach(f src/main.cpp src/ws_server.cpp src/msgpack.cpp)
  if(EXISTS "${CMAKE_SOURCE_DIR}/${f}")
    list(APPEND DEXTER_SERVER_ONLY "${f}")
  else()
    list(APPEND DEXTER_SERVER_MISSING "${f}")
  endif()
endforeach()
# Track 3 additive single-CB pipeline orchestration (optional, server-only).
if(EXISTS "${CMAKE_SOURCE_DIR}/src/pipeline_runner.mm")
  list(APPEND DEXTER_SERVER_ONLY src/pipeline_runner.mm)
endif()

if(NOT DEXTER_CORE_MISSING AND NOT DEXTER_SERVER_MISSING)
  add_executable(dexter-server
    ${DEXTER_SERVER_ONLY}
    ${DEXTER_CORE_SOURCES})
  dexter_configure_target(dexter-server)
else()
  message(STATUS "dexter: skipping dexter-server (missing: ${DEXTER_CORE_MISSING} ${DEXTER_SERVER_MISSING})")
endif()

# ---- dexter_parity (fixture harness; core minus main/ws, msgpack optional) ----
if(EXISTS "${CMAKE_SOURCE_DIR}/tests/parity_main.cpp" AND NOT DEXTER_CORE_MISSING)
  set(DEXTER_PARITY_SOURCES tests/parity_main.cpp ${DEXTER_CORE_SOURCES})
  if(EXISTS "${CMAKE_SOURCE_DIR}/src/msgpack.cpp")
    list(APPEND DEXTER_PARITY_SOURCES src/msgpack.cpp)
  endif()
  add_executable(dexter_parity ${DEXTER_PARITY_SOURCES})
  dexter_configure_target(dexter_parity)
else()
  message(STATUS "dexter: skipping dexter_parity (missing: ${DEXTER_CORE_MISSING})")
endif()

# ---- unit/test binaries: src/test_<name>.cpp + available core sources ----
foreach(tname preproc vision text)
  if(EXISTS "${CMAKE_SOURCE_DIR}/src/test_${tname}.cpp")
    # Link every available core source (harmless extras) so tests can use any helper.
    add_executable(test_${tname} src/test_${tname}.cpp ${DEXTER_CORE_SOURCES})
    dexter_configure_target(test_${tname})
  else()
    message(STATUS "dexter: skipping test_${tname} (src/test_${tname}.cpp not present)")
  endif()
endforeach()
