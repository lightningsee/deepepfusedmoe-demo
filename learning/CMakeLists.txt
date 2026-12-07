cmake_minimum_required(VERSION 3.16)
set(CMAKE_ASC_ARCHITECTURES "dav-3510")
find_package(ASC REQUIRED)
project(first_kernel_demo LANGUAGES ASC CXX)

set_source_files_properties(kernel/first_kernel.cpp PROPERTIES LANGUAGE ASC)

add_executable(first_kernel_demo
    host/main.cpp
    kernel/first_kernel.cpp
)

set_target_properties(first_kernel_demo PROPERTIES LINKER_LANGUAGE ASC)