cmake_minimum_required(VERSION 3.16)
project(WIRE)

find_package(PCL 1.10 REQUIRED)

find_package(Threads REQUIRED)

# 寻找OpenMP
find_package(OpenMP)

# 寻找VTK库
find_package(VTK REQUIRED)

# 添加源文件，指定 src 目录
set(SOURCES src/main.cpp src/wire_detection.cpp)

# 生成可执行文件
add_executable(wire ${SOURCES})

# 包含头文件目录
include_directories(${PCL_INCLUDE_DIRS} include)

# 包含和链接 PCL 库
include_directories(${PCL_INCLUDE_DIRS})
link_directories(${PCL_LIBRARY_DIRS})
add_definitions(${PCL_DEFINITIONS})
target_link_libraries(wire ${PCL_LIBRARIES} Threads::Threads)

# 添加OpenMP支持
if(OpenMP_CXX_FOUND)
    target_link_libraries(wire OpenMP::OpenMP_CXX)
endif()
