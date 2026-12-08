cmake_minimum_required(VERSION 3.16)
project(edgeinfer_baseline LANGUAGES CXX)

find_package(Armadillo REQUIRED)
find_package(glog REQUIRED)
find_package(OpenCV REQUIRED COMPONENTS core imgcodecs imgproc)

set(UPSTREAM_ROOT "${CMAKE_CURRENT_LIST_DIR}/../.." CACHE PATH "KuiperInfer source root")
find_library(KUIPER_LIBRARY NAMES kuiper PATHS "${UPSTREAM_ROOT}/lib" NO_DEFAULT_PATH)
if(NOT KUIPER_LIBRARY)
    message(FATAL_ERROR "Build the upstream kuiper target before configuring this probe")
endif()

add_executable(edgeinfer_resnet_probe resnet_probe.cpp)
target_compile_features(edgeinfer_resnet_probe PRIVATE cxx_std_17)
option(EDGEINFER_RUNTIME_PROFILE "Allow writing runtime profiles with an EdgeInfer library" OFF)
if(EDGEINFER_RUNTIME_PROFILE)
    target_compile_definitions(edgeinfer_resnet_probe PRIVATE EDGEINFER_RUNTIME_PROFILE)
endif()
target_include_directories(edgeinfer_resnet_probe PRIVATE
    "${UPSTREAM_ROOT}/include"
    ${ARMADILLO_INCLUDE_DIRS}
    ${OpenCV_INCLUDE_DIRS})
target_link_libraries(edgeinfer_resnet_probe PRIVATE
    "${KUIPER_LIBRARY}"
    ${ARMADILLO_LIBRARIES}
    glog::glog
    ${OpenCV_LIBS})
