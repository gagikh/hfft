# HFFT Project CMake Configuration
# =================================
# Radix-16 half-precision FFT for NVIDIA Hopper (TMA + mbarrier pipeline + wgmma). The build
# uses CUDA_ARCH / PRODUCTION_CODE options,
# Release / Debug flags, Qt5 (Core, Test) for the command line and the tests, OpenCV for
# cv::cuda::Stream and CV_Assert, cuFFT as the GPU baseline and, in double precision (Z2Z), as the
# reference, Doxygen for the docs. No MKL (the FFT
# reference is cuFFT Z2Z on the GPU, or a short double-precision FFT in the CPU-only tests).
#
# Key Features:
# - CUDA architecture targeting (90a-real for the H100: wgmma and setmaxnreg)
# - The wgmma kernels in their own library without relocatable device code (setmaxnreg)
# - Build configuration options (PRODUCTION_CODE, USE_NVTX, HFFT_SETMAXNREG)
# - Doxygen documentation generation
# - Test framework integration (tst/)
#
# Author: HFFT Project
# Date: 2026

cmake_minimum_required(VERSION 3.17)

# CMP0146 (CMake >= 3.27): the FindCUDA module is removed under NEW. OpenCV's config calls
# find_package(CUDA) when OpenCV is built with CUDA; keep it available.
set(CMAKE_POLICY_DEFAULT_CMP0146 OLD)
if(POLICY CMP0146)
    cmake_policy(SET CMP0146 OLD)
endif()

# CUDA Architecture Configuration
# Available options:
# 89: RTX 4090
# 90: Hopper H100, H200
# A list is allowed: "89;90a" builds one binary for the 4090 and the H100. "-real" (e.g.
# "90a-real") ships machine code only, no PTX: use it for binaries that leave this machine
# (the H100 cluster). 90a (not 90) is Hopper with its architecture-specific features (wgmma,
# setmaxnreg); a 90a binary runs on H100 / H200 only. Without 90a the kernels compile to stubs
# and hfft4096_t::available() says why.
set(CUDA_ARCH "89" CACHE STRING "CUDA architectures, e.g. 89 (RTX 4090), 90a-real (H100), \"89;90a-real\"")

message(STATUS "Build mode ${CMAKE_BUILD_TYPE}")
message(STATUS "Build arch ${CUDA_ARCH}")

set(CMAKE_VERBOSE_MAKEFILE ON)
set(CMAKE_RULE_MESSAGES ON)
set(CMAKE_OBJECT_PATH_MAX 1024)
set(CMAKE_EXPORT_COMPILE_COMMANDS true)

set(CMAKE_CUDA_ARCHITECTURES ${CUDA_ARCH})
# for print_build_config(): "89;90a-real" -> "89+90a-real" (a ';' would split the definition)
string(REPLACE ";" "+" HFFT_CUDA_ARCH_TEXT "${CUDA_ARCH}")

set(CMAKE_RUNTIME_OUTPUT_DIRECTORY_DEBUG   ${CMAKE_CURRENT_SOURCE_DIR}/bin)
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY_RELEASE ${CMAKE_CURRENT_SOURCE_DIR}/bin)
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY         ${CMAKE_CURRENT_SOURCE_DIR}/bin)
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY         ${CMAKE_CURRENT_SOURCE_DIR}/lib/${CMAKE_BUILD_TYPE})
set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY         ${CMAKE_CURRENT_SOURCE_DIR}/lib/${CMAKE_BUILD_TYPE})

set(CMAKE_CXX_STANDARD 17 CACHE STRING "Host compiler C++ version")
set(CMAKE_CUDA_STANDARD 17 CACHE STRING "CUDA compiler C++ version")

message(STATUS "CUDA standard " ${CMAKE_CUDA_STANDARD})

set(CMAKE_CUDA_SEPARABLE_COMPILATION ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_CUDA_RESOLVE_DEVICE_SYMBOLS ON)

# Option for production builds (skip lineinfo for maximum performance)
option(PRODUCTION_CODE "Build for production (no debug symbols)" OFF)
option(USE_NVTX "Enable NVIDIA Tools Extension (NVTX) for profiling" OFF)
# OFF: the kernels without their register handover (setmaxnreg), for tests
option(HFFT_SETMAXNREG "wgmma kernels: producer / consumer register handover (setmaxnreg)" ON)

# Production builds: force the options that must not differ from the benchmarked configuration
macro(hfft_production_force var value reason)
    if(${value})
        if(NOT ${var})
            message(STATUS "PRODUCTION_CODE: forcing ${var}=${value} (${reason})")
        endif()
    elseif(${var})
        message(STATUS "PRODUCTION_CODE: forcing ${var}=${value} (${reason})")
    endif()
    set(${var} ${value})
endmacro()

if(PRODUCTION_CODE)
    if(NOT CMAKE_CONFIGURATION_TYPES AND NOT CMAKE_BUILD_TYPE STREQUAL "Release")
        message(FATAL_ERROR "PRODUCTION_CODE=ON requires CMAKE_BUILD_TYPE=Release (got '${CMAKE_BUILD_TYPE}')")
    endif()
    hfft_production_force(USE_NVTX OFF "profiling markers on every launch")
    hfft_production_force(HFFT_SETMAXNREG ON "benchmarked configuration")
endif()

# Display build configuration information
message(STATUS "")
message(STATUS "=== HFFT Build Configuration ===")
message(STATUS "Build Type: ${CMAKE_BUILD_TYPE}")
message(STATUS "Production Code: ${PRODUCTION_CODE}")
message(STATUS "  USE_NVTX: ${USE_NVTX}")
message(STATUS "  HFFT_SETMAXNREG: ${HFFT_SETMAXNREG}")
if(WIN32)
    message(STATUS "  Platform: Windows (MSVC)")
else()
    message(STATUS "  Platform: Linux (GCC/Clang)")
endif()
message(STATUS "=================================")
message(STATUS "")

project(hfft LANGUAGES CXX CUDA)

if(WIN32)
    add_compile_definitions(NOMINMAX)
endif()

include(CheckLanguage)
check_language(CUDA)
check_language(CXX)

# Same stream semantics in every build type
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} --default-stream=per-thread")
if(CMAKE_BUILD_TYPE STREQUAL "Release")
    set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} \
        -O3 \
        --ftz=true \
        -Xptxas=-O3 \
        -Xptxas=-v \
        -Xptxas=-warn-lmem-usage \
        -Xptxas=-warn-spills")
    if(WIN32)
        set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -Xcompiler=/O2")
    else()
        set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -Xcompiler=-O3")
    endif()
    if(NOT PRODUCTION_CODE)
        set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -lineinfo")
    endif()
elseif(CMAKE_BUILD_TYPE STREQUAL "Debug")
    set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} \
        -G \
        -g \
        -lineinfo \
        -Xptxas=-v")
    if(WIN32)
        set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -Xcompiler=/Od")
    else()
        set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -Xcompiler=-g -Xcompiler=-O0")
    endif()
endif()

find_package(Threads)

set(CMAKE_AUTOMOC ON)
# Qt: Core (QCoreApplication, QCommandLineParser, QDebug), Test (QtTest). No Widgets / Gui:
# everything runs headless (compute nodes without a display)
set(QT_COMPONENTS
        Core
        Test)
find_package(Qt5 COMPONENTS ${QT_COMPONENTS} REQUIRED)
set(OpenCV_CUDA ON)
set(OpenCV_STATIC ON)

# only the module the code includes (cv::cuda::Stream, CV_Assert, cv::Mat for test data)
find_package(OpenCV REQUIRED COMPONENTS core)
# OpenCV's static CUDA modules carry "-LIBPATH:<CUDA lib dir>" as a raw link item; with spaces in the
# path nvcc -dlink splits it. Replace it by an INTERFACE link directory.
foreach(imported IN LISTS OpenCV_LIBS)
    if(NOT TARGET ${imported})
        continue()
    endif()
    get_target_property(imported_libs ${imported} INTERFACE_LINK_LIBRARIES)
    if(imported_libs)
        set(libpaths ${imported_libs})
        list(FILTER libpaths INCLUDE REGEX "-LIBPATH:")
        if(libpaths)
            list(FILTER imported_libs EXCLUDE REGEX "-LIBPATH:")
            set_target_properties(${imported} PROPERTIES INTERFACE_LINK_LIBRARIES "${imported_libs}")
            foreach(item IN LISTS libpaths)
                string(REGEX REPLACE "^.*-LIBPATH:([^>]*)>?$" "\\1" dir "${item}")
                set_property(TARGET ${imported} APPEND PROPERTY INTERFACE_LINK_DIRECTORIES "${dir}")
            endforeach()
        endif()
    endif()
endforeach()

include_directories(${Qt5Core_INCLUDE_DIRS})
include_directories(${OpenCV_INCLUDE_DIRS})
include_directories(${CUDA_INCLUDE_DIRS})
# CUDA 13 moved Thrust / CUB / libcu++ into include/cccl: nvcc adds it by itself, the host compiler
# does not. A C++ compile option, not an include directory, so that Qt's moc ignores it.
foreach(cuda_include_dir ${CUDA_INCLUDE_DIRS} ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
    if(EXISTS "${cuda_include_dir}/cccl")
        if(MSVC)
            add_compile_options("$<$<COMPILE_LANGUAGE:CXX>:/I${cuda_include_dir}/cccl>")
        else()
            add_compile_options("$<$<COMPILE_LANGUAGE:CXX>:-isystem${cuda_include_dir}/cccl>")
        endif()
    endif()
endforeach()
include_directories(${CMAKE_CURRENT_SOURCE_DIR}/include)
include_directories(${CMAKE_CURRENT_SOURCE_DIR}/src)

message(STATUS "Using OCV libs " ${OpenCV_LIBS})

set(TARGET_LIBRARIES
	${OpenCV_LIBS}
	cufft          # the baseline (CUDA_C_16F plans) and the reference (Z2Z, double)
	cudart_static
)
# NVML (power / clock readings during benchmarks): libnvidia-ml on Linux, nvml.lib on Windows
if(UNIX)
	list(APPEND TARGET_LIBRARIES nvidia-ml)
else()
	list(APPEND TARGET_LIBRARIES nvml)
endif()

set(SRC_INCLUDE_DIR src)
file(GLOB CPP_SOURCES CONFIGURE_DEPENDS # new files in src/ re-run CMake
       "${SRC_INCLUDE_DIR}/*.cpp"
       "${SRC_INCLUDE_DIR}/*.cu"
)
file(GLOB CPP_HEADERS CONFIGURE_DEPENDS
       "${SRC_INCLUDE_DIR}/*.h"
       "${SRC_INCLUDE_DIR}/*.hpp"
       "${SRC_INCLUDE_DIR}/*.cuh"
       "${CMAKE_CURRENT_SOURCE_DIR}/include/*.hpp"
       "${CMAKE_CURRENT_SOURCE_DIR}/include/*.h"
       "${CMAKE_CURRENT_SOURCE_DIR}/include/*.cuh"
)
# The wgmma kernels: every src/*_wgmma.cu goes into hfft_wgmma (below), without relocatable code
file(GLOB WGMMA_SOURCES CONFIGURE_DEPENDS "${SRC_INCLUDE_DIR}/*_wgmma.cu")
if(WGMMA_SOURCES)
    list(REMOVE_ITEM CPP_SOURCES ${WGMMA_SOURCES})
endif()

set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")

# Settings shared by the library and every test/tool executable (see tst/CMakeLists.txt)
function(hfft_apply_common_settings target)
    target_compile_options(${target} PRIVATE
            $<$<AND:$<CONFIG:Debug>,$<COMPILE_LANGUAGE:CUDA>>:-lineinfo -Xptxas -v>
            $<$<AND:$<CONFIG:Release>,$<COMPILE_LANGUAGE:CUDA>>:-Xptxas -v>
    )
    set_property(TARGET ${target} PROPERTY
      MSVC_DEBUG_INFORMATION_FORMAT "$<$<CONFIG:Debug,Release>:ProgramDatabase>")
endfunction()

set(TARGET_NAME hfft)
# INTERFACE until src/ has sources: the skeleton configures (and the tests link) before the first
# kernel exists; with sources it is a STATIC library
if(CPP_SOURCES)
    add_library(${TARGET_NAME} STATIC ${CPP_SOURCES} ${CPP_HEADERS})
    hfft_apply_common_settings(${TARGET_NAME})
    target_link_libraries(${TARGET_NAME} ${TARGET_LIBRARIES})
    set(HFFT_SCOPE PUBLIC)
else()
    message(STATUS "src/ has no sources yet: hfft is an interface library")
    add_library(${TARGET_NAME} INTERFACE)
    set(HFFT_SCOPE INTERFACE)
endif()

# Configuration macros, PUBLIC (every target that links hfft sees the same values)
target_compile_definitions(${TARGET_NAME} ${HFFT_SCOPE}
    $<$<BOOL:${USE_NVTX}>:USE_NVTX=1>
    $<$<NOT:$<BOOL:${USE_NVTX}>>:USE_NVTX=0>
    $<$<BOOL:${PRODUCTION_CODE}>:PRODUCTION_CODE=1>
    $<$<NOT:$<BOOL:${PRODUCTION_CODE}>>:PRODUCTION_CODE=0>
    # print_build_config() (include/common.hpp): stringified there, so no quotes here
    HFFT_BUILD_CONFIG=$<CONFIG>
    HFFT_CUDA_ARCH=${HFFT_CUDA_ARCH_TEXT}
)

# The wgmma kernels (src/*_wgmma.cu) as their own library WITHOUT relocatable device code: with
# -rdc=true ptxas ignores setmaxnreg ("C7504 Potential Performance Loss: 'setmaxnreg' ignored to
# maintain compatibility across compilation units"), so the producer warpgroup would keep its
# registers and the consumers stay capped.
if(WGMMA_SOURCES)
    add_library(hfft_wgmma STATIC ${WGMMA_SOURCES})
    set_target_properties(hfft_wgmma PROPERTIES CUDA_SEPARABLE_COMPILATION OFF CUDA_RESOLVE_DEVICE_SYMBOLS OFF)
    target_compile_definitions(hfft_wgmma PRIVATE
        $<IF:$<BOOL:${HFFT_SETMAXNREG}>,HFFT_SETMAXNREG=1,HFFT_SETMAXNREG=0>)
    hfft_apply_common_settings(hfft_wgmma)
    target_compile_definitions(hfft_wgmma PRIVATE $<TARGET_PROPERTY:${TARGET_NAME},INTERFACE_COMPILE_DEFINITIONS>)
    target_link_libraries(hfft_wgmma ${TARGET_LIBRARIES})
    # the same signature as the first target_link_libraries of hfft: plain for the STATIC library
    # keyword INTERFACE while hfft is an interface library
    if(CPP_SOURCES)
        target_link_libraries(${TARGET_NAME} hfft_wgmma)
    else()
        target_link_libraries(${TARGET_NAME} INTERFACE hfft_wgmma)
    endif()
endif()

# Documentation generation
find_package(Doxygen)
if(DOXYGEN_FOUND)
    set(DOXYGEN_IN ${CMAKE_CURRENT_SOURCE_DIR}/Doxyfile)
    add_custom_target(docs
        COMMAND ${DOXYGEN_EXECUTABLE} ${DOXYGEN_IN}
        WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
        COMMENT "Generating API documentation with Doxygen"
        VERBATIM
    )
    message(STATUS "Doxygen found: ${DOXYGEN_EXECUTABLE}")
else()
    message(STATUS "Doxygen not found - documentation target not available")
endif()

message(LOG "${TARGET_LIBRARIES}")
list(APPEND TARGET_LIBRARIES
    hfft
    Qt5::Core
)

enable_testing()
add_subdirectory(tst)
