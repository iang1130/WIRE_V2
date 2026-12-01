cmake_minimum_required(VERSION 3.16)
project(WIRE_UI)

set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# 依赖：PCL(1.12) + VTK(7.1) + Qt5
find_package(PCL 1.12 REQUIRED)
find_package(VTK 7.1 REQUIRED)
find_package(Qt5 COMPONENTS Widgets OpenGL REQUIRED)
find_package(Threads REQUIRED)
find_package(OpenMP)

# 自动处理 Q_OBJECT 的 moc
set(CMAKE_AUTOMOC ON)

add_executable(wire_ui
    main.cpp
    ../src/wire_detection.cpp
)

# 头文件路径：PCL、VTK、src（wire_detection.h）
include_directories(${PCL_INCLUDE_DIRS})
include_directories(${VTK_INCLUDE_DIRS})
include_directories(${CMAKE_CURRENT_SOURCE_DIR}/../src)

link_directories(${PCL_LIBRARY_DIRS})
add_definitions(${PCL_DEFINITIONS})

target_link_libraries(wire_ui
    ${PCL_LIBRARIES}
    ${VTK_LIBRARIES}
    Qt5::Widgets
    Qt5::OpenGL
    Threads::Threads
)

if(OpenMP_CXX_FOUND)
    target_link_libraries(wire_ui OpenMP::OpenMP_CXX)
endif()
