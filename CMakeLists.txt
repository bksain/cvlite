cmake_minimum_required(VERSION 3.14)
project(cvlite LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

option(CVLITE_BUILD_TESTS "Build verification tests against a real OpenCV (needs OpenCV_DIR)" OFF)
option(CVLITE_X86_FMA "x86-64: compile with -mavx2 -mfma (std::fma = 1 instruction, 256-bit integer SIMD; needs a Haswell+/Zen CPU)" ON)
set(CVLITE_NAMESPACE "cv" CACHE STRING "C++ namespace of the library (default 'cv' = drop-in replacement)")
# FP contraction must match how the reference OpenCV was compiled (see README "ARM"):
#   off : x86 builds (OpenCV x86 binaries come from GCC/MSVC; cvlite models their FMA sites explicitly)
#   on  : ARM/Android builds compiled with clang (NDK default), fusing a*b+c within one expression
set(CVLITE_FP_CONTRACT "off" CACHE STRING "Floating-point contraction mode: off | on")

file(GLOB CVLITE_SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/src/*.cpp)

function(cvlite_configure_target tgt ns)
  target_include_directories(${tgt} PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_compile_definitions(${tgt} PUBLIC CVLITE_NAMESPACE=${ns})
  if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    # Bit-exactness: never let the compiler fuse a*b+c on its own (see private.hpp).
    target_compile_options(${tgt} PRIVATE -ffp-contract=${CVLITE_FP_CONTRACT} -fno-fast-math -Wall -Wno-unused-function)
    if(CVLITE_X86_FMA AND CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64|amd64")
      target_compile_options(${tgt} PRIVATE -mavx2 -mfma)
    endif()
  elseif(MSVC)
    target_compile_options(${tgt} PRIVATE /fp:precise)
  endif()
  find_package(Threads)
  if(Threads_FOUND)
    target_link_libraries(${tgt} PUBLIC Threads::Threads)
  endif()
endfunction()

add_library(cvlite STATIC ${CVLITE_SOURCES})
cvlite_configure_target(cvlite ${CVLITE_NAMESPACE})

if(CVLITE_BUILD_TESTS)
  find_package(OpenCV REQUIRED COMPONENTS core imgproc imgcodecs video calib3d)
  # Same sources compiled into namespace `cvl` so they can be linked next to OpenCV.
  add_library(cvlite_testns STATIC ${CVLITE_SOURCES})
  cvlite_configure_target(cvlite_testns cvl)

  set(CVLITE_TEST_DATA_DIR "" CACHE PATH "Directory with test images (OpenCV samples/data)")
  file(GLOB CVLITE_TEST_SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_*.cpp)
  add_executable(cvlite_verify ${CVLITE_TEST_SOURCES} ${CMAKE_CURRENT_SOURCE_DIR}/tests/main.cpp)
  target_link_libraries(cvlite_verify PRIVATE cvlite_testns ${OpenCV_LIBS})
  target_include_directories(cvlite_verify PRIVATE ${OpenCV_INCLUDE_DIRS} ${CMAKE_CURRENT_SOURCE_DIR}/tests)
  target_compile_definitions(cvlite_verify PRIVATE CVLITE_TEST_DATA_DIR="${CVLITE_TEST_DATA_DIR}")
  if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(cvlite_verify PRIVATE -ffp-contract=off)
  endif()

  # Speed comparison against OpenCV (see tests/bench.cpp and tests/bench_report.py)
  add_executable(cvlite_bench ${CMAKE_CURRENT_SOURCE_DIR}/tests/bench.cpp)
  target_link_libraries(cvlite_bench PRIVATE cvlite_testns ${OpenCV_LIBS})
  target_include_directories(cvlite_bench PRIVATE ${OpenCV_INCLUDE_DIRS})
  target_compile_definitions(cvlite_bench PRIVATE CVLITE_TEST_DATA_DIR="${CVLITE_TEST_DATA_DIR}")
endif()

# Example showing drop-in usage through the compat include path (opencv2/opencv.hpp -> cvlite)
add_executable(cvlite_example ${CMAKE_CURRENT_SOURCE_DIR}/examples/example_dropin.cpp)
target_include_directories(cvlite_example PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/compat)
target_link_libraries(cvlite_example PRIVATE cvlite)
