#include "wire_detection.h"
#include <pcl/visualization/pcl_visualizer.h>       // PCL 可视化器
#include <pcl/filters/voxel_grid.h>    // Voxel Grid 过滤器
#include <pcl/io/ply_io.h>                          // PLY 文件输入输出
#include <pcl/io/pcd_io.h>                          // PCD 文件输入输出
#include <iostream>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <string>

// 辅助函数：将点云转换为向量格式用于打印
std::vector<std::vector<std::vector<double>>> cloudsToVector(const std::vector<pcl::PointCloud<pcl::PointXYZ>::Ptr>& clouds) {
  std::vector<std::vector<std::vector<double>>> pathPoints;

  for (const auto& cloud_ptr : clouds) {
      if (!cloud_ptr) {
          continue; // 跳过无效的指针
      }

      std::vector<std::vector<double>> cloudPoints;
      for (const auto& point : cloud_ptr->points) {
          std::vector<double> pointData;
          pointData.push_back(static_cast<double>(point.x));
          pointData.push_back(static_cast<double>(point.y));
          pointData.push_back(static_cast<double>(point.z));
          cloudPoints.push_back(pointData);
      }

      pathPoints.push_back(cloudPoints);
  }

  return pathPoints;
}

// 辅助函数：可视化点云
void showPointClouds(const std::vector<pcl::PointCloud<pcl::PointXYZ>::Ptr>& clouds) {
  
      // 创建点云对象
    pcl::PointCloud<pcl::PointXYZ>::Ptr downsampledCloud(
    new pcl::PointCloud<pcl::PointXYZ>);

    pcl::VoxelGrid<pcl::PointXYZ> voxelGrid;
    voxelGrid.setInputCloud(clouds[0]);
    voxelGrid.setLeafSize(2, 2, 2);
    voxelGrid.filter(*downsampledCloud);

    *clouds[0] = *downsampledCloud;

    // 创建可视化对象
  pcl::visualization::PCLVisualizer viewer("Point Cloud Visualization");

  // 设置背景颜色
  viewer.setBackgroundColor(0.15, 0.15, 0.15);

  for (int i = 0; i < clouds.size(); i++) {

    // 创建点云对象
    std::string cloud_name = "cloud_" + std::to_string(i);

    // 创建随机颜色处理器
    pcl::visualization::PointCloudColorHandlerRandom<pcl::PointXYZ>
        color_handler(clouds[i]);

    int size_cloud = 2;
    if (i >= 1)
      size_cloud = 7;
    if (i >= 3)
      size_cloud = 10;
    // 将点云添加到可视化对象中，并设置颜色为随机
    viewer.addPointCloud<pcl::PointXYZ>(clouds[i], color_handler, cloud_name);
    viewer.setPointCloudRenderingProperties(
        pcl::visualization::PCL_VISUALIZER_POINT_SIZE, size_cloud, cloud_name);
  }

  // 启动可视化窗口，直到用户关闭窗口
  while (!viewer.wasStopped()) {
    viewer.spinOnce();
  }
}

int main(int argc, char* argv[]) {
    // 检查参数数量
    const bool nonstandard = argc == 5 && std::string(argv[4]) == "--nonstandard";
    const bool catalog = argc == 5 && std::string(argv[4]) == "--catalog";
    if (argc != 2 && argc != 4 && !nonstandard && !catalog) {
        std::cerr << "Usage: " << argv[0] << " <PLY_file_path> [wire_width_mm wire_length_mm [--nonstandard|--catalog]]" << std::endl;
        return -1;
    }
    WireDetection::Input input;
    input.nonstandard_section = !catalog;
    std::cout << "Section mode: " << (catalog ? "catalog" : "nonstandard") << std::endl;
    if (argc >= 4) {
        auto dimension = [](const char* value) {
            char* end = nullptr;
            const float parsed = std::strtof(value, &end);
            return end != value && *end == 0 && std::isfinite(parsed) && parsed > 0 ? parsed : 0.f;
        };
        input.wire_width = dimension(argv[2]);
        input.wire_length = dimension(argv[3]);
        if (!input.wire_width || !input.wire_length) {
            std::cerr << "Expected two positive, finite dimensions in mm." << std::endl;
            return -1;
        }
    }
    std::cout << "Input section (mm): " << input.wire_width << " x " << input.wire_length << std::endl;

    // 输入
    // 创建点云对象指针
    pcl::PointCloud<pcl::PointXYZ>::Ptr inputCloud(new pcl::PointCloud<pcl::PointXYZ>);

    // 读取 PLY 文件
    if (pcl::io::loadPLYFile<pcl::PointXYZ>(argv[1], *inputCloud) == -1) { // 加载 PLY 文件
        std::cerr << "Failed to load PLY file!" << std::endl;
        return -1;
    }

    // 创建输入参数
    input.cloud = inputCloud;
    
    // 可以在这里设置自定义参数
    // input.voxel_size = 2.0f;
    // input.plane_distance = 10.0f;
    
    // 创建输出结果
    WireDetection::Output output;
    
    // 调用核心函数
    WireDetection::Code status = WireDetection::CalculatePath(input, output);

    if (status != WireDetection::Code::Success) {
        std::cerr << "CalculatePath failed (error_code=" << output.error_code
                  << "): " << output.errorString << std::endl;
        return 1;
    }

    // // 控制台打印出路径
    // std::vector<std::vector<std::vector<double>>> resultVector = cloudsToVector(output.paths);
    // for (int i = 0; i < resultVector.size(); i++) {
    //     std::cout << "第 " << i + 1 << " 条路径共有路径点数目： " << resultVector[i].size() << std::endl;
    //     for (int j = 0; j < resultVector[i].size(); j++) {
    //         std::cout << resultVector[i][j][0] << " " << resultVector[i][j][1] << " " << resultVector[i][j][2] << std::endl;
    //     }
    // }

    // 输出处理时间
    std::cout << "Processing time: " << output.processing_time << " ms" << std::endl;
    std::cout << "Number of detected paths: " << output.path_count << std::endl;
    std::cout << "L1 / C1 / L2: " << output.LCL_cloud[0]->size() << " / "
              << output.LCL_cloud[1]->size() << " / " << output.LCL_cloud[2]->size() << std::endl;

    // 可视化n条路径
    std::vector<pcl::PointCloud<pcl::PointXYZ>::Ptr> show_cloud;
    show_cloud.push_back(inputCloud);
    for (int i = 0; i < output.paths.size(); i++) {
        show_cloud.push_back(output.paths[i]);
        if (!output.paths[i]->empty())
            pcl::io::savePCDFile("out/mian_paths_" + std::to_string(i) + ".pcd", *output.paths[i]);
    }
    // showPointClouds(show_cloud);

    // // 保存wires
    // for (int i = 0; i < output.wires.size(); i++) {
    //     pcl::io::savePCDFile("out/mian_wire_" + std::to_string(i) + ".pcd", *output.wires[i]);
    // }

    // 保存wire_cloud
    if (!output.wire_cloud->empty())
        pcl::io::savePCDFile("out/mian_wire_cloud.pcd", *output.wire_cloud);

    // 保存LCL_cloud
    for (int i = 0; i < output.LCL_cloud.size(); i++) {
        if (!output.LCL_cloud[i]->empty())
            pcl::io::savePCDFile("out/mian_LCL_cloud_" + std::to_string(i) + ".pcd", *output.LCL_cloud[i]);
    }

    // 保存point_path
    if (output.point_path && !output.point_path->empty())
        pcl::io::savePCDFile("out/mian_point_path.pcd", *output.point_path);
    std::cout << "point_path size: " << (output.point_path ? output.point_path->size() : 0) << std::endl;

    return 0;
}
