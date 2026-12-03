cmake_minimum_required(VERSION 3.16)
set(CMAKE_ASC_ARCHITECTURES "dav-3510")
find_package(ASC REQUIRED)
project(deepep_1c2v_demo LANGUAGES ASC CXX)

add_executable(deepep_1c2v_demo main.asc)
target_link_libraries(deepep_1c2v_demo PRIVATE tiling_api register platform m dl)
