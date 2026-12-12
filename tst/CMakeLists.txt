# Test Framework CMake Configuration
# ==================================
# Builds the test utilities library (when it has sources) and one executable per *.cpp / *.cu in
# this folder.
#
# Everything shared with the library comes from the root CMakeLists.txt:
#   - configuration macros (USE_NVTX, ...):              PUBLIC on `hfft`
#   - CUDA/MSVC compile settings:                       hfft_apply_common_settings(<target>)
#   - link libraries:                                   ${TARGET_LIBRARIES} (includes hfft, Qt)
#   - CUDA architectures:                               global CMAKE_CUDA_ARCHITECTURES / CUDA flags
#
# CTest labels:  ctest -L cpu   (no GPU needed)      ctest -L gpu
#
# Author: HFFT Project
# Date: 2026

# ---------------------------------------------------------------------------------------------
# Test utilities library (test_utils.cpp, results.cpp, ... once they exist)
# ---------------------------------------------------------------------------------------------
set(TEST_UTILS_NAMES test_utils.cpp results.cpp)
set(TEST_UTILS_SOURCES)
foreach(f ${TEST_UTILS_NAMES})
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/${f}")
        list(APPEND TEST_UTILS_SOURCES ${f})
    endif()
endforeach()

if(TEST_UTILS_SOURCES)
    add_library(test_utils STATIC ${TEST_UTILS_SOURCES})
    hfft_apply_common_settings(test_utils)
    set(TEST_UTILS_SCOPE PUBLIC)
else()
    add_library(test_utils INTERFACE)   # until test_utils.cpp exists
    set(TEST_UTILS_SCOPE INTERFACE)
endif()
target_link_libraries(test_utils ${TEST_UTILS_SCOPE} ${TARGET_LIBRARIES} Qt5::Test)
target_include_directories(test_utils ${TEST_UTILS_SCOPE}
    ${CMAKE_CURRENT_SOURCE_DIR}/../include
    ${CMAKE_CURRENT_SOURCE_DIR}
)

# ---------------------------------------------------------------------------------------------
# One executable per source file: test_<name>
# ---------------------------------------------------------------------------------------------
file(GLOB ALL_SOURCES CONFIGURE_DEPENDS "*.cpp" "*.cu")
foreach(f ${TEST_UTILS_NAMES})
    list(REMOVE_ITEM ALL_SOURCES "${CMAKE_CURRENT_SOURCE_DIR}/${f}")
endforeach()
message(STATUS "Test sources: ${ALL_SOURCES}")

# executables that are tools, not tests (built, but not registered with CTest)
set(NOT_A_TEST benchmark diagnostics)

foreach (FILE_NAME ${ALL_SOURCES})
    get_filename_component(TEST_NAME "${FILE_NAME}" NAME_WE)
    set(TARGET_NAME test_${TEST_NAME})

    add_executable(${TARGET_NAME} ${FILE_NAME})
    set_target_properties(${TARGET_NAME} PROPERTIES
        AUTOGEN_BUILD_DIR ${CMAKE_CURRENT_BINARY_DIR}/autogen/${TARGET_NAME}_autogen
    )
    hfft_apply_common_settings(${TARGET_NAME})
    target_link_libraries(${TARGET_NAME} test_utils)
    if(HFFT_VKFFT AND TEST_NAME STREQUAL "unit_tests")
        # VkFFT's CUDA backend: the header compiles its kernels at run time with NVRTC
        target_include_directories(${TARGET_NAME} PRIVATE ${VKFFT_DIR}/vkFFT)
        if(VKFFT_CUDA_ROOT)
            set(vkfft_cuda_root ${VKFFT_CUDA_ROOT})
        else()
            get_filename_component(vkfft_cuda_root "${CUDAToolkit_BIN_DIR}" DIRECTORY)
        endif()
        target_compile_definitions(${TARGET_NAME} PRIVATE HFFT_VKFFT=1 VKFFT_BACKEND=1
                                   CUDA_TOOLKIT_ROOT_DIR="${vkfft_cuda_root}")
        target_link_libraries(${TARGET_NAME} CUDA::cuda_driver CUDA::nvrtc)
    endif()

    if(HFFT_CUFFTDX AND TEST_NAME STREQUAL "unit_tests")
        # cuFFTDx: header only; its kernels live in dx/cufftdx_runner.cu (nvcc, C++17)
        if(NOT EXISTS "${MATHDX_INCLUDE}/cufftdx.hpp")
            message(FATAL_ERROR "HFFT_CUFFTDX: no cufftdx.hpp in MATHDX_INCLUDE='${MATHDX_INCLUDE}'")
        endif()
        target_sources(${TARGET_NAME} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/dx/cufftdx_runner.cu)
        set_source_files_properties(${CMAKE_CURRENT_SOURCE_DIR}/dx/cufftdx_runner.cu PROPERTIES
            COMPILE_OPTIONS "-std=c++17;-DCUFFTDX_DISABLE_CUTLASS_DEPENDENCY;-DCUFFTDX_IGNORE_DEPRECATED_COMPILER")
        target_include_directories(${TARGET_NAME} PRIVATE ${MATHDX_INCLUDE})
        target_compile_definitions(${TARGET_NAME} PRIVATE HFFT_CUFFTDX=1)
    endif()

    if (NOT TEST_NAME IN_LIST NOT_A_TEST)
        add_test(
            NAME ${TARGET_NAME}
            COMMAND ${TARGET_NAME}
            WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
        )
        set_tests_properties(${TARGET_NAME} PROPERTIES LABELS "gpu")
    endif()
endforeach()
