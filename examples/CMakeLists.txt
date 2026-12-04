# examples/: hfft_example, a stand-alone program that uses only the library and cuFFT
add_executable(hfft_example hfft_example.cpp)
hfft_apply_common_settings(hfft_example)
target_link_libraries(hfft_example ${HFFT_CLIENT_LIBRARIES})
