cmake_minimum_required(VERSION 3.22)
project(ScribAudio LANGUAGES C CXX)

get_filename_component(SCRIB_ROOT "${CMAKE_CURRENT_LIST_DIR}/../../../../.." ABSOLUTE)
set(AUDIOCPP_BUILD_C_API ON CACHE BOOL "" FORCE)
set(AUDIOCPP_MODEL_SET custom CACHE STRING "" FORCE)
set(AUDIOCPP_MODELS gigaam_asr CACHE STRING "" FORCE)
set(AUDIOCPP_DEPLOYMENT_BUILD ON CACHE BOOL "" FORCE)
set(ENGINE_ENABLE_NATIVE_CPU OFF CACHE BOOL "" FORCE)
set(ENGINE_ENABLE_OPENMP OFF CACHE BOOL "" FORCE)
set(ENGINE_ENABLE_LLAMAFILE OFF CACHE BOOL "" FORCE)
set(GGML_OPENMP OFF CACHE BOOL "" FORCE)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

if (ANDROID_ABI MATCHES "^x86")
    foreach(feature AVX AVX2 AVX512 AVX512_VBMI AVX512_VNNI FMA F16C)
        set(GGML_${feature} OFF CACHE BOOL "" FORCE)
    endforeach()
endif()

# Separate configure/cache and a private static ggml: transcribe.cpp uses a different ABI.
add_subdirectory("${SCRIB_ROOT}/audio.cpp" audio EXCLUDE_FROM_ALL)
set_property(TARGET audiocpp PROPERTY VERSION)
set_property(TARGET audiocpp PROPERTY SOVERSION)
set_target_properties(audiocpp PROPERTIES
    OUTPUT_NAME scrib_audiocpp
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib")
if (ANDROID)
    target_link_libraries(audiocpp PRIVATE log)
endif()
