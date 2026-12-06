cmake_minimum_required(VERSION 3.22)
project(ScribNativeTest LANGUAGES C CXX)
find_package(JNI REQUIRED)
get_filename_component(SCRIB_ROOT "${CMAKE_CURRENT_LIST_DIR}/../../../.." ABSOLUTE)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(TRANSCRIBE_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(TRANSCRIBE_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(TRANSCRIBE_BUILD_TOOLS OFF CACHE BOOL "" FORCE)
set(TRANSCRIBE_USE_SYSTEM_BLAS OFF CACHE BOOL "" FORCE)
set(TRANSCRIBE_USE_OPENMP OFF CACHE BOOL "" FORCE)
set(GGML_NATIVE OFF CACHE BOOL "" FORCE)
add_subdirectory("${SCRIB_ROOT}/transcribe.cpp" transcribe EXCLUDE_FROM_ALL)
target_include_directories(transcribe PUBLIC "${SCRIB_ROOT}/transcribe.cpp/include")

include(ExternalProject)
set(AUDIO_BUILD "${CMAKE_CURRENT_BINARY_DIR}/audio")
ExternalProject_Add(scrib_audio_build
    SOURCE_DIR "${SCRIB_ROOT}/app/src/main/jni/audio"
    BINARY_DIR "${AUDIO_BUILD}"
    CMAKE_ARGS "-DCMAKE_BUILD_TYPE=Release" "-DCMAKE_MAKE_PROGRAM=${CMAKE_MAKE_PROGRAM}"
    BUILD_COMMAND ${CMAKE_COMMAND} --build <BINARY_DIR> --target audiocpp
    BUILD_BYPRODUCTS "${AUDIO_BUILD}/lib/libscrib_audiocpp.so"
    BUILD_ALWAYS TRUE
    INSTALL_COMMAND "")
add_library(scrib_audiocpp SHARED IMPORTED)
set_target_properties(scrib_audiocpp PROPERTIES
    IMPORTED_LOCATION "${AUDIO_BUILD}/lib/libscrib_audiocpp.so")
add_dependencies(scrib_audiocpp scrib_audio_build)

add_library(scrib_transcribe SHARED
    "${SCRIB_ROOT}/app/src/main/jni/transcribe/transcribe_jni.cpp"
    "${SCRIB_ROOT}/app/src/main/jni/transcribe/silero_vad.cpp")
target_compile_features(scrib_transcribe PRIVATE cxx_std_17)
target_include_directories(scrib_transcribe PRIVATE
    ${JNI_INCLUDE_DIRS}
    "${CMAKE_CURRENT_LIST_DIR}/include"
    "${SCRIB_ROOT}/transcribe.cpp/include"
    "${SCRIB_ROOT}/transcribe.cpp/src"
    "${SCRIB_ROOT}/transcribe.cpp/ggml/include"
    "${SCRIB_ROOT}/audio.cpp/include")
target_link_libraries(scrib_transcribe PRIVATE transcribe ggml ggml-base scrib_audiocpp ${CMAKE_DL_LIBS})
