cmake_minimum_required(VERSION 3.16)
set(CMAKE_ASC_ARCHITECTURES "dav-3510")
find_package(ASC REQUIRED)
project(first_kernel_demo LANGUAGES ASC CXX)

set(CANN_ROOT_HINTS
    "${ASCEND_HOME_PATH}" "$ENV{ASCEND_HOME_PATH}"
    "${ASCEND_TOOLKIT_HOME}" "$ENV{ASCEND_TOOLKIT_HOME}"
    "${ASCEND_CANN_PACKAGE_PATH}"
)
find_path(CANN_ACL_INCLUDE_DIR
    NAMES acl/acl.h
    HINTS ${CANN_ROOT_HINTS}
    PATH_SUFFIXES include runtime/include "${CMAKE_SYSTEM_PROCESSOR}-linux/include" aarch-linux/include
    NO_DEFAULT_PATH
    DOC "CANN include directory containing acl/acl.h"
)
if(NOT EXISTS "${CANN_ACL_INCLUDE_DIR}/acl/acl.h")
    message(FATAL_ERROR
        "Could not find acl/acl.h. Source the CANN set_env.sh, or set "
        "-DCANN_ACL_INCLUDE_DIR to the directory containing acl/."
    )
endif()
message(STATUS "CANN ACL include directory: ${CANN_ACL_INCLUDE_DIR}")

find_library(CANN_ACL_LIBRARY
    NAMES ascendcl acl_rt
    HINTS ${CANN_ROOT_HINTS}
    PATH_SUFFIXES lib64 "${CMAKE_SYSTEM_PROCESSOR}-linux/lib64" aarch-linux/lib64
    NO_DEFAULT_PATH
)
if(NOT CANN_ACL_LIBRARY)
    message(FATAL_ERROR "Could not find the CANN ACL runtime library. Source the CANN set_env.sh.")
endif()
get_filename_component(CANN_RUNTIME_LIBRARY_DIR "${CANN_ACL_LIBRARY}" DIRECTORY)
message(STATUS "CANN ACL runtime library: ${CANN_ACL_LIBRARY}")

set_source_files_properties(kernel/first_kernel.cpp PROPERTIES LANGUAGE ASC)
add_library(first_kernel_device STATIC kernel/first_kernel.cpp)
target_include_directories(first_kernel_device PRIVATE "${CANN_ACL_INCLUDE_DIR}")

add_executable(first_kernel_demo host/main.cpp)
target_include_directories(first_kernel_demo PRIVATE "${CANN_ACL_INCLUDE_DIR}")
target_link_directories(first_kernel_demo PRIVATE "${CANN_RUNTIME_LIBRARY_DIR}")
# The Host C++ linker needs the runtime libraries BiSheng normally adds.
target_link_libraries(first_kernel_demo PRIVATE
    first_kernel_device
    ascendc_runtime
    "${CANN_ACL_LIBRARY}"
    runtime
    profapi
    ascend_dump
    mmpa
    c_sec
    error_manager
    unified_dlog
)
set_target_properties(first_kernel_demo PROPERTIES LINKER_LANGUAGE CXX)

set_source_files_properties(kernel/first_matmul.cpp PROPERTIES LANGUAGE ASC)
add_library(first_matmul_device STATIC EXCLUDE_FROM_ALL kernel/first_matmul.cpp)
target_include_directories(first_matmul_device PRIVATE "${CANN_ACL_INCLUDE_DIR}")

add_executable(first_matmul_demo EXCLUDE_FROM_ALL host/matmul_main.cpp)
target_compile_features(first_matmul_demo PRIVATE cxx_std_17)
target_include_directories(first_matmul_demo PRIVATE "${CANN_ACL_INCLUDE_DIR}")
target_link_directories(first_matmul_demo PRIVATE "${CANN_RUNTIME_LIBRARY_DIR}")
target_link_libraries(first_matmul_demo PRIVATE
    first_matmul_device
    tiling_api
    register
    platform
    ascendc_runtime
    "${CANN_ACL_LIBRARY}"
    runtime
    profapi
    ascend_dump
    mmpa
    c_sec
    error_manager
    unified_dlog
    m
    dl
)
set_target_properties(first_matmul_demo PROPERTIES LINKER_LANGUAGE CXX)

# Prefer the dedicated ACL runtime for the Dispatch Host calls.
find_library(CANN_DISPATCH_ACL_LIBRARY NAMES acl_rt
    PATHS "${CANN_RUNTIME_LIBRARY_DIR}" NO_DEFAULT_PATH)
if(NOT CANN_DISPATCH_ACL_LIBRARY)
    set(CANN_DISPATCH_ACL_LIBRARY "${CANN_ACL_LIBRARY}")
endif()

set_source_files_properties(kernel/dispatch_send.cpp kernel/dispatch_recv.cpp PROPERTIES LANGUAGE ASC)
add_library(dispatch_device STATIC EXCLUDE_FROM_ALL kernel/dispatch_send.cpp kernel/dispatch_recv.cpp)
target_include_directories(dispatch_device PRIVATE "${CANN_ACL_INCLUDE_DIR}")

add_executable(dispatch_demo EXCLUDE_FROM_ALL host/dispatch_main.cpp)
target_compile_features(dispatch_demo PRIVATE cxx_std_17)
target_include_directories(dispatch_demo PRIVATE "${CANN_ACL_INCLUDE_DIR}")
target_link_directories(dispatch_demo PRIVATE "${CANN_RUNTIME_LIBRARY_DIR}")
target_link_libraries(dispatch_demo PRIVATE
    dispatch_device
    ascendc_runtime
    "${CANN_DISPATCH_ACL_LIBRARY}"
    runtime
    profapi
    ascend_dump
    mmpa
    c_sec
    error_manager
    unified_dlog
)
set_target_properties(dispatch_demo PROPERTIES LINKER_LANGUAGE CXX)
