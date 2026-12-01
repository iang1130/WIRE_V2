cmake_minimum_required(VERSION 3.16)
project(wire_ui_sim)

find_package(PCL 1.12 REQUIRED COMPONENTS common io filters segmentation search kdtree features sample_consensus)
find_package(Threads REQUIRED)

include_directories(${PCL_INCLUDE_DIRS} ../src)
add_definitions(${PCL_DEFINITIONS})

add_executable(ui_sim_test ui_sim_test.cpp ../src/wire_detection.cpp)
target_link_libraries(ui_sim_test ${PCL_LIBRARIES} Threads::Threads)
