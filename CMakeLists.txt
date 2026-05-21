cmake_minimum_required(VERSION 3.18)
project(pi_lpr_gate LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(OpenCV REQUIRED)
find_package(Boost REQUIRED COMPONENTS system thread)
find_package(CURL REQUIRED)

set(ONNXRUNTIME_ROOT "" CACHE PATH "Path to ONNX Runtime installation")
find_path(ONNXRUNTIME_INCLUDE_DIR
    NAMES onnxruntime_cxx_api.h
    PATHS
        ${ONNXRUNTIME_ROOT}
        /opt/onnxruntime
        /usr/local
        /usr
    PATH_SUFFIXES
        include
        include/onnxruntime
        include/onnxruntime/core/session
)
find_library(ONNXRUNTIME_LIBRARY
    NAMES onnxruntime
    PATHS
        ${ONNXRUNTIME_ROOT}
        /opt/onnxruntime
        /usr/local
        /usr
    PATH_SUFFIXES
        lib
        lib64
)

if(NOT ONNXRUNTIME_INCLUDE_DIR OR NOT ONNXRUNTIME_LIBRARY)
    message(FATAL_ERROR "ONNX Runtime not found. Install it under /opt/onnxruntime or pass -DONNXRUNTIME_ROOT=/path/to/onnxruntime")
endif()

get_filename_component(ONNXRUNTIME_LIB_DIR "${ONNXRUNTIME_LIBRARY}" DIRECTORY)

add_executable(pi-lpr
    src/main.cpp
)

target_include_directories(pi-lpr PRIVATE
    ${OpenCV_INCLUDE_DIRS}
    ${ONNXRUNTIME_INCLUDE_DIR}
)

target_compile_options(pi-lpr PRIVATE
    -Wall
    -Wextra
    -Wpedantic
)

target_link_libraries(pi-lpr PRIVATE
    ${OpenCV_LIBS}
    Boost::system
    Boost::thread
    CURL::libcurl
    ${ONNXRUNTIME_LIBRARY}
    pthread
)

set_target_properties(pi-lpr PROPERTIES
    BUILD_RPATH "${ONNXRUNTIME_LIB_DIR}"
    INSTALL_RPATH "${ONNXRUNTIME_LIB_DIR}"
)

install(TARGETS pi-lpr RUNTIME DESTINATION bin)
