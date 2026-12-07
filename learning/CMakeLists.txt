cmake_minimum_required(VERSION 3.16)
set(CMAKE_ASC_ARCHITECTURES "dav-3510")
find_package(ASC REQUIRED)
project(first_kernel_demo LANGUAGES ASC CXX)

find_path(CANN_ACL_INCLUDE_DIR
    NAMES acl/acl.h
    HINTS "${ASCEND_HOME_PATH}" "$ENV{ASCEND_HOME_PATH}"
          "${ASCEND_TOOLKIT_HOME}" "$ENV{ASCEND_TOOLKIT_HOME}"
          "${ASCEND_CANN_PACKAGE_PATH}"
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

set_source_files_properties(kernel/first_kernel.cpp PROPERTIES LANGUAGE ASC)

add_executable(first_kernel_demo
    host/main.cpp
    kernel/first_kernel.cpp
)

target_include_directories(first_kernel_demo PRIVATE "${CANN_ACL_INCLUDE_DIR}")
set_target_properties(first_kernel_demo PROPERTIES LINKER_LANGUAGE ASC)
