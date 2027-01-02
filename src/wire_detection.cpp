#include "wire_detection.h"

// PCL 相关头文件
#include <pcl/io/pcd_io.h>             // PCD 文件输入输出
#include <pcl/io/ply_io.h>             // PLY 文件输入输出
#include <pcl/filters/voxel_grid.h>    // Voxel Grid 过滤器
#include <pcl/segmentation/extract_clusters.h> // 聚类分割
#include <pcl/segmentation/sac_segmentation.h>
#ifdef WIRE_DETECTION_ENABLE_POINT_PICKER
#include <pcl/visualization/pcl_visualizer.h>
#include <atomic>
#include <set>
#endif
#include <pcl/filters/extract_indices.h>
#include <pcl/filters/statistical_outlier_removal.h> // 统计滤波去噪
#include <pcl/kdtree/kdtree_flann.h>
#include <pcl/common/distances.h>
#include <pcl/common/common.h>
#include <pcl/common/point_tests.h>
#include <pcl/octree/octree_pointcloud.h>  // 必加头文件（所有版本都有）

// 其他必要头文件
#include <iostream>
#include <fstream>
#include <cstdlib>
#include <boost/filesystem.hpp>
#include <regex>
#include <vector>
#include <cmath>
#include <limits>
#include <algorithm>
#include <unordered_map>
#include <unordered_set>
#include <stdexcept>
#include <thread>
#include <memory>
#include <mutex>
#include <chrono>

// Eigen 相关头文件
#include <Eigen/Eigenvalues>
#include <Eigen/Dense>
#include <unsupported/Eigen/Splines>

namespace WireDetection {

// 辅助函数声明（仅在当前文件可见）
namespace {

// 降采样
void voxelDownsample(pcl::PointCloud<pcl::PointXYZ>::Ptr inputCloud, float leafSize);

// 随机+体素+统计滤波组合去噪
void randomVoxelStatisticalFilter(pcl::PointCloud<pcl::PointXYZ>::Ptr cloud, float ratio, float voxel_leaf, int mean_k, float std_dev_mul);

// 统计滤波去噪
void statisticalOutlierFilter(pcl::PointCloud<pcl::PointXYZ>::Ptr inputCloud, int mean_k, float std_dev_mul);

// 体素滤波去噪（基于体素内点数统计）
void voxelOutlierFilter(pcl::PointCloud<pcl::PointXYZ>::Ptr inputCloud, float leaf_size, float std_dev_mul);

// 均值滤波
void cloudMeanFilter(pcl::PointCloud<pcl::PointXYZ>::Ptr inputCloud, int halfWindow);
void cloudKnnMeanFilter(pcl::PointCloud<pcl::PointXYZ>::Ptr inputCloud, int k);

// 聚类分割
int EuclideanCluster(pcl::PointCloud<pcl::PointXYZ>::Ptr clouds, double tolerance,
                   int min, int max,
                   std::vector<pcl::PointCloud<pcl::PointXYZ>::Ptr>& result);

// 聚类连接：将路径点云聚类后按最近点桥接连成一条完整路径
// 桥接前用最近 check_k 个点（默认3）的聚集程度校验边界可靠性，max_dist 为两两最大距离阈值
void connectClusters(pcl::PointCloud<pcl::PointXYZ>::Ptr cloud,
                     float cluster_tolerance,
                     int min_cluster_size,
                     float insert_dis,
                     int check_k,
                     float check_max_dist);

// 拟合平面
int seg_plane(pcl::PointCloud<pcl::PointXYZ>::Ptr cloud, double distance,
             pcl::ModelCoefficients::Ptr& coefficients,
             pcl::PointIndices::Ptr& inliers);

// 复制非索引点云
void copy_not(pcl::PointCloud<pcl::PointXYZ>::Ptr cloud,
              pcl::PointIndices::Ptr inliers,
              pcl::PointCloud<pcl::PointXYZ>::Ptr out_cloud);

// 根据平面系数去除平面附近的点
void removePointsNearPlane(pcl::PointCloud<pcl::PointXYZ>::Ptr cloud,
                          pcl::ModelCoefficients::Ptr coefficients,
                          double distance_threshold,
                          pcl::PointCloud<pcl::PointXYZ>::Ptr out_cloud);

// 拟合平面并去除平面下方（Z负方向）距离大于阈值的点
void removePointsBelowPlane(pcl::PointCloud<pcl::PointXYZ>::Ptr cloud,
                           double distance_threshold,
                           double plane_fit_threshold = 10.0);

// 计算包围盒
int computOBB_eigen(pcl::PointCloud<pcl::PointXYZ>::Ptr cloud,
                   std::vector<pcl::PointXYZ>& result);

// 纵向切片
int PlaneCutCloud(pcl::PointCloud<pcl::PointXYZ>::Ptr cloud,
          pcl::PointXYZ plane_normal,
          pcl::PointXYZ cloud_center,
          pcl::PointXYZ length,
          double distance_1,
          double distance_2,
          std::vector<pcl::PointCloud<pcl::PointXYZ>::Ptr>& result);

// 寻找原始路径
int findOriPath(std::vector<pcl::PointCloud<pcl::PointXYZ>::Ptr> clouds,
           float wire_width, 
           float wire_length, 
           float same_side_min_ratio,
           float cluster_tolerance,
           int min_cluster_size,
           int max_cluster_size,
           float cluster_tolerance_denoise,
           int min_cluster_size_denoise,
           int max_cluster_size_denoise,
           pcl::PointCloud<pcl::PointXYZ>::Ptr& result,
           std::vector<pcl::PointCloud<pcl::PointXYZ>::Ptr>& result_Wire,
           bool measuredSection = false);

// 判断是否为原始路径
bool isOriPath(
    pcl::PointCloud<pcl::PointXYZ>& cloud, 
    float wire_width, 
    float wire_length, 
    float min_distance, 
    float max_distance, 
    float min_distance_toline, 
    float max_distance_toline,
    float same_side_min_ratio,  // 同一侧点最小比例
    pcl::PointXYZ& out_center_point
);

// 计算两个向量之间的夹角（以度为单位）
double angleBetweenVectors(pcl::PointXYZ vec1, pcl::PointXYZ vec2);

// 根据最长轴方向分割端部点云（各 20%），并区分大端、小端和大大端（大端侧10%）
int splitEndClouds(
    pcl::PointCloud<pcl::PointXYZ>::Ptr input_cloud,
    std::vector<pcl::PointXYZ>& obb_result,
    Eigen::Vector3f end_wire_direction,
    bool save_pcd,
    pcl::PointCloud<pcl::PointXYZ>::Ptr& large_end_cloud,
    pcl::PointCloud<pcl::PointXYZ>::Ptr& small_end_cloud,
    pcl::PointCloud<pcl::PointXYZ>::Ptr& largest_end_cloud
);

// 处理最大端点云：切片后对每片聚类取最大簇质心，输出质心点云
// hw_main/hw_other：输出前逐轴滑动均值滤波半窗口（0=不滤波），分别用于 OBB[4] 主导轴和剩余轴
int processLargestEndCloud(
    pcl::PointCloud<pcl::PointXYZ>::Ptr largest_end_cloud,
    std::vector<pcl::PointXYZ>& planeOBB,
    float cut_distance,
    float in_cut_plane_distance,
    int hw_main,
    int hw_other,
    bool save_pcd,
    pcl::PointCloud<pcl::PointXYZ>::Ptr& centroid_cloud
);


/**
 * @brief 计算两个点在指定法向量平面上的投影点距离
 * @param point_1 第一个点 (pcl::PointXYZ)
 * @param point_2 第二个点 (pcl::PointXYZ)
 * @param normal 平面的法向量 (pcl::PointXYZ，注意不能为零向量)
 * @return 投影点之间的欧式距离 (double)
 * @throw std::invalid_argument 法向量为零向量时抛出异常
 */
double PointDistanceNormal(pcl::PointXYZ point_1,
                          pcl::PointXYZ point_2,
                          pcl::PointXYZ normal);

// 路径排序
void sortPath(pcl::PointCloud<pcl::PointXYZ>::Ptr cloud, std::vector<double> dir);

// 平面分割点云
int planeSegCloud(pcl::PointCloud<pcl::PointXYZ>::Ptr cloud, 
              pcl::PointXYZ point, 
              pcl::PointXYZ vector_1, 
              pcl::PointXYZ vector_2,
              float distance_threshold,
              std::vector<pcl::PointCloud<pcl::PointXYZ>::Ptr>& result);

// 寻找折点（每路径至多 2 个，也可能 1 个或没有）
// radius_mm：检测半径/mm，按点间距10换算半窗口 r；折点不能靠近端点（距端点至少 r 个点）；
//            两个折点索引间隔必须超过 r 个点（靠近时保留曲率大者）
// max_bend_dist：折点(公垂线中点)距折角点距离超过该值则删除该折点
// angle_min/angle_max：折角(度)不在该范围内则删除该折点
// smooth_half_window：满足筛选条件的折角前后分段均值滤波半窗口（0=不滤波，边界动态窗口）
// 折点强度 = 折角（度）= 线包内侧角；折点位置 = 两侧主方向直线公垂线段的中点
// 同时保存弯曲度调试点云 out/12_bend_curvature_<idx>.pcd（强度=局部残差）
int findZigZag(
    pcl::PointCloud<pcl::PointXYZ>::Ptr cloud,
    double radius_mm,
    double max_bend_dist,
    float angle_min,
    float angle_max,
    int smooth_half_window,
    bool save_pcd,
    int idx,
    pcl::PointCloud<pcl::PointXYZI>::Ptr& result);

// 折点平面修正：对 paths 所有点云合并拟合一个平面（距离阈值 plane_threshold），
// 将所有折点投影到平面上，按强度修正：修正点 = 原折点 + strength * (投影垂足 - 原折点)
// （strength=0 保留原折点，strength=1 落到垂足），仅投影距离 < max_dist 时修正
// （zig_clouds 原地更新）。save_pcd 时保存修正前 12_zigzag_path_<i>.pcd 与
// 修正后 12_zigzag_path_<i>_corrected.pcd
void correctZigzagByPlane(
    const std::vector<pcl::PointCloud<pcl::PointXYZ>::Ptr>& paths,
    std::vector<pcl::PointCloud<pcl::PointXYZI>::Ptr>& zig_clouds,
    float plane_threshold,
    float max_dist,
    float strength,
    bool save_pcd);

// 等弧长插值
bool insert_cloud_same_dis(pcl::PointCloud<pcl::PointXYZ>::Ptr cloud, int degree, double point_distance);

// 改进的等弧长插值
bool insert_cloud_same_dis_improved(pcl::PointCloud<pcl::PointXYZ>::Ptr cloud, int degree, double point_distance);

void sortNearestCloud(pcl::PointCloud<pcl::PointXYZ>::Ptr cloud);

// 判断路径在XY平面投影的旋转方向，按需倒序输出
void adjustPathDirection(pcl::PointCloud<pcl::PointXYZ>::Ptr cloud, bool is_clockwise);

// 将线包路径拆分为 直线段L1、闭合段C1、直线段L2（保持原路径顺序）
void splitLCLCloud(pcl::PointCloud<pcl::PointXYZ>::Ptr wire_cloud,
                   const std::vector<pcl::PointCloud<pcl::PointXYZ>::Ptr>& paths,
                   float insert_dis,
                   int node_offset,
                   bool save_pcd,
                   std::vector<pcl::PointCloud<pcl::PointXYZ>::Ptr>& LCL_cloud,
                   const pcl::PointCloud<pcl::PointXYZ>* labelPath = nullptr);

// 折角修正：将每个折点附近 k 个最近路径点沿折点连线线性拉向折点
// corrected = p + param * (bend - p)，param=0 原位，param=1 折点，0.5 中点
void zigzagCorrectCloud(pcl::PointCloud<pcl::PointXYZ>::Ptr merged_cloud,
                        const std::vector<pcl::PointCloud<pcl::PointXYZI>::Ptr>& zig_clouds,
                        int correct_k,
                        float correct_param);

// 互斥锁：保护结果点云的写入操作，避免多线程竞争
std::mutex result_mutex;

// 辅助函数实现

// void voxelDownsample(pcl::PointCloud<pcl::PointXYZ>::Ptr inputCloud, float leafSize) {
//     // 创建点云对象
//     pcl::PointCloud<pcl::PointXYZ>::Ptr downsampledCloud(
//     new pcl::PointCloud<pcl::PointXYZ>);

//     pcl::VoxelGrid<pcl::PointXYZ> voxelGrid;
//     voxelGrid.setInputCloud(inputCloud);
//     voxelGrid.setLeafSize(leafSize, leafSize, leafSize);
//     voxelGrid.filter(*downsampledCloud);

//     // 降采用效果
//     std::cout << "降采样前后点云大小：" << inputCloud->size() << " -> " << downsampledCloud->size() << std::endl;


//     *inputCloud = *downsampledCloud;
// }

void voxelDownsample(pcl::PointCloud<pcl::PointXYZ>::Ptr inputCloud, float leafSize)
{
    // 空点云直接返回
    if (inputCloud->empty()) {
        std::cout << "[Warning] Point cloud is empty, skip downsampling" << std::endl;
        return;
    }

    // ========== 步骤1：计算点云包围盒 ==========
    pcl::PointXYZ min_pt, max_pt;
    pcl::getMinMax3D(*inputCloud, min_pt, max_pt);

    float range_x = max_pt.x - min_pt.x;
    float range_y = max_pt.y - min_pt.y;
    float range_z = max_pt.z - min_pt.z;

    // ========== 步骤2：计算体素数量，判断是否溢出 ==========
    // 32位int最大值（PCL硬限制）
    const int MAX_INT = 2147483647;
    // 预留安全系数，避免临界值
    const float SAFE_FACTOR = 0.8f;
    float max_safe_voxels = MAX_INT * SAFE_FACTOR;

    // 单轴体素数量
    float vx = range_x / leafSize;
    float vy = range_y / leafSize;
    float vz = range_z / leafSize;
    // 总三维体素数
    float total_voxels = vx * vy * vz;

    pcl::PointCloud<pcl::PointXYZ>::Ptr result(new pcl::PointCloud<pcl::PointXYZ>);

    // ========== 情况1：无溢出，直接原生体素降采样 ==========
    if (total_voxels < max_safe_voxels)
    {
        pcl::VoxelGrid<pcl::PointXYZ> vg;
        vg.setInputCloud(inputCloud);
        vg.setLeafSize(leafSize, leafSize, leafSize);
        vg.filter(*result);
    }
    // ========== 情况2：溢出，自动分块降采样（核心） ==========
    else
    {
        // std::cout << "[提示] 体素索引溢出，自动分块处理..." << std::endl;

        // 选择最长轴进行分块（最优分块策略）
        int split_axis = 0; // 0=X,1=Y,2=Z
        float max_range = range_x;
        if (range_y > max_range) { max_range = range_y; split_axis = 1; }
        if (range_z > max_range) { max_range = range_z; split_axis = 2; }

        // 计算需要分多少块：让每块体素数 < 安全值
        int num_blocks = std::ceil(std::cbrt(total_voxels / max_safe_voxels)) * 6;
        // 最小分2块，保证安全
        num_blocks = std::max(num_blocks, 2);
        // std::cout << "[分块] 沿 " << (split_axis==0?"X":split_axis==1?"Y":"Z") << "轴分为 " << num_blocks << " 块" << std::endl;

        // 每块的大小
        float block_step = max_range / num_blocks;

        // 遍历所有分块
        for (int i = 0; i < num_blocks; ++i)
        {
            // 定义当前块的裁剪范围
            float min_crop[3] = {min_pt.x, min_pt.y, min_pt.z};
            float max_crop[3] = {max_pt.x, max_pt.y, max_pt.z};

            // 仅对分块轴设置范围，其他轴保持全范围
            if (split_axis == 0) {
                min_crop[0] = min_pt.x + i * block_step;
                max_crop[0] = min_pt.x + (i+1) * block_step;
            } else if (split_axis == 1) {
                min_crop[1] = min_pt.y + i * block_step;
                max_crop[1] = min_pt.y + (i+1) * block_step;
            } else {
                min_crop[2] = min_pt.z + i * block_step;
                max_crop[2] = min_pt.z + (i+1) * block_step;
            }

            // 遍历点云，提取当前分块点云
            pcl::PointCloud<pcl::PointXYZ>::Ptr block_cloud(new pcl::PointCloud<pcl::PointXYZ>);
            for (const auto& pt : inputCloud->points)
            {
                bool in_block = true;
                if (split_axis == 0) {
                    in_block = (pt.x >= min_crop[0] && pt.x < max_crop[0]);
                } else if (split_axis == 1) {
                    in_block = (pt.y >= min_crop[1] && pt.y < max_crop[1]);
                } else {
                    in_block = (pt.z >= min_crop[2] && pt.z < max_crop[2]);
                }
                if (in_block)
                {
                    block_cloud->push_back(pt);
                }
            }

            if (block_cloud->empty()) continue;

            // 对当前块执行体素降采样（无溢出）
            pcl::VoxelGrid<pcl::PointXYZ> vg;
            vg.setInputCloud(block_cloud);
            vg.setLeafSize(leafSize, leafSize, leafSize);
            pcl::PointCloud<pcl::PointXYZ>::Ptr block_down(new pcl::PointCloud<pcl::PointXYZ>);
            vg.filter(*block_down);

            // 合并降采样后的块
            *result += *block_down;
        }
    }

    // ========== 输出结果 + 覆盖原始点云 ==========
    // std::cout << "[分块体素降采样完成] " << inputCloud->size() << " -> " << result->size() << std::endl;
    inputCloud->swap(*result);
}


// 随机+体素+统计滤波组合去噪
void randomVoxelStatisticalFilter(pcl::PointCloud<pcl::PointXYZ>::Ptr cloud, float ratio, float voxel_leaf, int mean_k, float std_dev_mul) {
    if (!cloud || cloud->empty()) return;
    
    voxelDownsample(cloud, voxel_leaf);

    // 随机降采样到指定比例
        {
            if (cloud->size() > 0) {
                pcl::PointCloud<pcl::PointXYZ>::Ptr downsampled(new pcl::PointCloud<pcl::PointXYZ>);
                downsampled->reserve(static_cast<size_t>(cloud->size() * ratio));
                for (size_t i = 0; i < cloud->size(); i++) {
                    if (static_cast<double>(rand()) / RAND_MAX < ratio) {
                        downsampled->push_back(cloud->at(i));
                    }
                }
                // std::cout << "随机降采样前后点云数量：" << input.cloud->size() << " -> " << downsampled->size() << std::endl;
                cloud->swap(*downsampled);
            }
        }

    // 统计滤波去噪
    statisticalOutlierFilter(cloud, mean_k, std_dev_mul);
}

// 统计滤波去噪实现（OpenMP 并行优化）
void statisticalOutlierFilter(pcl::PointCloud<pcl::PointXYZ>::Ptr inputCloud, int mean_k, float std_dev_mul) {
    if (!inputCloud || inputCloud->empty()) return;

        // 创建点云对象
    pcl::PointCloud<pcl::PointXYZ>::Ptr filteredCloud(
    new pcl::PointCloud<pcl::PointXYZ>);

    // 创建统计滤波对象
    pcl::StatisticalOutlierRemoval<pcl::PointXYZ> sor;
    sor.setInputCloud(inputCloud);
    sor.setMeanK(mean_k);  // 设置用于统计分析的最近邻点数量
    sor.setStddevMulThresh(std_dev_mul);  // 设置标准差倍数阈值
    sor.filter(*filteredCloud);  // 执行滤波

    // 将滤波结果替换原输入点云

    inputCloud->swap(*filteredCloud);
}

// 体素滤波去噪（基于体素内点数统计，O(n)）
void voxelOutlierFilter(pcl::PointCloud<pcl::PointXYZ>::Ptr inputCloud, float leaf_size, float std_dev_mul) {
    if (!inputCloud || inputCloud->empty()) return;

    // 第一步：收集所有体素哈希 -> 点计数
    std::unordered_map<uint64_t, int> voxel_counts;
    voxel_counts.reserve(inputCloud->size() / 2);

    for (const auto& pt : inputCloud->points) {
        uint64_t hash = (static_cast<uint64_t>(std::floor(pt.x / leaf_size)) << 40) |
                        (static_cast<uint64_t>(std::floor(pt.y / leaf_size)) << 20) |
                        static_cast<uint64_t>(std::floor(pt.z / leaf_size));
        voxel_counts[hash]++;
    }

    // 第二步：统计体素计数的均值和标准差
    int voxel_count = static_cast<int>(voxel_counts.size());
    double sum = 0.0;
    for (const auto& kv : voxel_counts) sum += kv.second;
    double mean = sum / voxel_count;

    double sum_sq = 0.0;
    for (const auto& kv : voxel_counts) {
        double diff = kv.second - mean;
        sum_sq += diff * diff;
    }
    double std_dev = std::sqrt(sum_sq / voxel_count);
    double threshold = mean + std_dev_mul * std_dev;

    // 第三步：构建低密度体素集合
    std::unordered_set<uint64_t> low_density_voxels;
    low_density_voxels.reserve(voxel_counts.size() / 4);
    for (const auto& kv : voxel_counts) {
        if (static_cast<double>(kv.second) < threshold) {
            low_density_voxels.insert(kv.first);
        }
    }

    // 第四步：过滤保留高密度体素中的点
    pcl::PointCloud<pcl::PointXYZ>::Ptr filteredCloud(new pcl::PointCloud<pcl::PointXYZ>);
    filteredCloud->reserve(inputCloud->size());
    for (const auto& pt : inputCloud->points) {
        uint64_t hash = (static_cast<uint64_t>(std::floor(pt.x / leaf_size)) << 40) |
                        (static_cast<uint64_t>(std::floor(pt.y / leaf_size)) << 20) |
                        static_cast<uint64_t>(std::floor(pt.z / leaf_size));
        if (low_density_voxels.find(hash) == low_density_voxels.end()) {
            filteredCloud->push_back(pt);
        }
    }

    *inputCloud = *filteredCloud;
}

void cloudMeanFilter(pcl::PointCloud<pcl::PointXYZ>::Ptr inputCloud, int halfWindow) {
    // 检查输入有效性
    if (!inputCloud || inputCloud->empty() || halfWindow <= 0) {
        return;
    }
    
    // 创建滤波后的点云
    pcl::PointCloud<pcl::PointXYZ>::Ptr filteredCloud(
        new pcl::PointCloud<pcl::PointXYZ>);
    filteredCloud->reserve(inputCloud->size());
    
    const int windowSize = 2 * halfWindow + 1;
    const int totalPoints = inputCloud->size();
    
    // 处理所有点，包括边界
    for (int i = 0; i < totalPoints; i++) {
        pcl::PointXYZ sumPoint(0, 0, 0); // 初始化为0
        int count = 0;
        
        // 计算实际窗口范围
        int start = std::max(0, i - halfWindow);
        int end = std::min(totalPoints - 1, i + halfWindow);
        
        // 累加窗口内的点
        for (int j = start; j <= end; j++) {
            const auto& pt = inputCloud->points[j];
            sumPoint.x += pt.x;
            sumPoint.y += pt.y;
            sumPoint.z += pt.z;
            count++;
        }
        
        // 计算平均值
        if (count > 0) {
            pcl::PointXYZ avgPoint;
            avgPoint.x = sumPoint.x / count;
            avgPoint.y = sumPoint.y / count;
            avgPoint.z = sumPoint.z / count;
            filteredCloud->push_back(avgPoint);
        }
    }
    
    // 替换原始点云
    *inputCloud = *filteredCloud;
}

void cloudKnnMeanFilter(pcl::PointCloud<pcl::PointXYZ>::Ptr inputCloud, int k) {
    if (!inputCloud || inputCloud->empty() || k <= 0) {
        return;
    }

    pcl::PointCloud<pcl::PointXYZ>::Ptr filteredCloud(new pcl::PointCloud<pcl::PointXYZ>);
    filteredCloud->reserve(inputCloud->size());

    pcl::KdTreeFLANN<pcl::PointXYZ>::Ptr kdtree(new pcl::KdTreeFLANN<pcl::PointXYZ>);
    kdtree->setInputCloud(inputCloud);

    for (size_t i = 0; i < inputCloud->size(); i++) {
        std::vector<int> indices;
        std::vector<float> distances;

        if (kdtree->nearestKSearch(inputCloud->points[i], k + 1, indices, distances) > 0) {
            Eigen::Vector3f sum(0, 0, 0);
            for (size_t j = 0; j < indices.size(); j++) {
                sum(0) += inputCloud->points[indices[j]].x;
                sum(1) += inputCloud->points[indices[j]].y;
                sum(2) += inputCloud->points[indices[j]].z;
            }
            sum /= indices.size();

            pcl::PointXYZ pt;
            pt.x = sum(0);
            pt.y = sum(1);
            pt.z = sum(2);
            filteredCloud->push_back(pt);
        }
    }

    *inputCloud = *filteredCloud;
}

int EuclideanCluster(pcl::PointCloud<pcl::PointXYZ>::Ptr cloud, double tolerance,
                    int min, int max,
                    std::vector<pcl::PointCloud<pcl::PointXYZ>::Ptr>& result) {

  try {
    // 创建聚类分割对象
    pcl::EuclideanClusterExtraction<pcl::PointXYZ> ec;
    ec.setClusterTolerance(tolerance); // 设置聚类的容差
    ec.setMinClusterSize(min);         // 设置聚类的最小点数
    ec.setMaxClusterSize(max);         // 设置聚类的最大点数
    ec.setInputCloud(cloud);

    // 执行聚类分割
    std::vector<pcl::PointIndices> cluster_indices;
    ec.extract(cluster_indices);

    // 输出聚类结果
    for (std::vector<pcl::PointIndices>::const_iterator it =
             cluster_indices.begin();
         it != cluster_indices.end(); ++it) {
      pcl::PointCloud<pcl::PointXYZ>::Ptr cloud_cluster(
          new pcl::PointCloud<pcl::PointXYZ>);
      for (std::vector<int>::const_iterator pit = it->indices.begin();
           pit != it->indices.end(); pit++)
        cloud_cluster->points.push_back(cloud->points[*pit]);
      cloud_cluster->width = cloud_cluster->points.size();
      cloud_cluster->height = 1;
      cloud_cluster->is_dense = true;
      result.push_back(cloud_cluster);
    }

    return 0; // 成功
  } catch (const std::exception& e) {
    std::cerr << "EuclideanCluster error: " << e.what() << std::endl;
    return -1; // 失败
  }
}

// 聚类连接：将路径点云按距离聚类，把第一个聚类作为基点云，
// 依次寻找距离基点云最近的聚类，桥接前用最近 check_k 个点的聚集程度校验边界可靠性，
// 可靠则在两个聚类最近点对之间按 insert_dis 间距线性插值桥接，否则不桥接，
// 最后将该聚类并入基点云，直到所有聚类连接完成
void connectClusters(pcl::PointCloud<pcl::PointXYZ>::Ptr cloud,
                     float cluster_tolerance,
                     int min_cluster_size,
                     float insert_dis,
                     int check_k,
                     float check_max_dist) {
    if (!cloud || cloud->empty() || insert_dis <= 0.0f) {
        return;
    }

    // 聚类分割
    std::vector<pcl::PointCloud<pcl::PointXYZ>::Ptr> clusters;
    int clu_status = EuclideanCluster(cloud, cluster_tolerance, min_cluster_size,
                                      std::numeric_limits<int>::max(), clusters);
    if (clu_status != 0 || clusters.size() <= 1) {
        return; // 聚类失败或只有一个聚类，无需连接
    }

    // 第一个聚类作为基点云
    pcl::PointCloud<pcl::PointXYZ>::Ptr base = clusters[0];

    std::vector<bool> used(clusters.size(), false);
    used[0] = true;

    while (true) {
        // 寻找距离基点云最近的未连接聚类，并记录最近点对
        int nearest_idx = -1;
        int base_pt_idx = -1;
        int cand_pt_idx = -1;
        double nearest_dist = std::numeric_limits<double>::max();

        for (size_t j = 1; j < clusters.size(); j++) {
            if (used[j]) continue;
            for (size_t a = 0; a < base->size(); a++) {
                for (size_t b = 0; b < clusters[j]->size(); b++) {
                    double d = pcl::euclideanDistance(base->at(a), clusters[j]->at(b));
                    if (d < nearest_dist) {
                        nearest_dist = d;
                        nearest_idx = (int)j;
                        base_pt_idx = (int)a;
                        cand_pt_idx = (int)b;
                    }
                }
            }
        }

        if (nearest_idx < 0) {
            break; // 全部聚类连接完成
        }

        // 异常检查：以基点 p1 为查询点，在候选聚类内找最近的 check_k 个点，
        // 校验它们彼此是否聚集（两两最大距离 < check_max_dist），避免边界异常点导致桥接点异常
        const pcl::PointXYZ p1 = base->at(base_pt_idx);
        const pcl::PointXYZ p2 = clusters[nearest_idx]->at(cand_pt_idx);

        bool bridge_ok = true;
        if (check_k > 0) {
            const int nn_k = std::min(check_k, static_cast<int>(clusters[nearest_idx]->size()));
            if (nn_k < check_k) {
                bridge_ok = false; // 聚类点数不足 check_k 个，无法校验，视为异常
            } else {
                // 找候选聚类中离 p1 最近的 check_k 个点
                std::vector<std::pair<float, int>> cands;
                cands.reserve(clusters[nearest_idx]->size());
                for (size_t b = 0; b < clusters[nearest_idx]->size(); b++) {
                    cands.emplace_back(pcl::euclideanDistance(p1, clusters[nearest_idx]->at(b)), (int)b);
                }
                std::sort(cands.begin(), cands.end(),
                          [](const std::pair<float, int>& x, const std::pair<float, int>& y) {
                              return x.first < y.first;
                          });
                // 校验这些点彼此的最大距离 < check_max_dist
                double max_pair_dist = 0.0;
                for (int a = 0; a < nn_k; a++) {
                    for (int b = a + 1; b < nn_k; b++) {
                        double d = pcl::euclideanDistance(clusters[nearest_idx]->at(cands[a].second),
                                                          clusters[nearest_idx]->at(cands[b].second));
                        if (d > max_pair_dist) max_pair_dist = d;
                    }
                }
                if (max_pair_dist >= check_max_dist) {
                    bridge_ok = false; // 最近点彼此分散，边界点对异常
                }
            }
        }

        if (bridge_ok) {
            // 边界点对可靠：在两个最近点之间按 insert_dis 间距线性插值桥接
            double seg_len = pcl::euclideanDistance(p1, p2);
            int steps = static_cast<int>(std::floor(seg_len / insert_dis));
            for (int s = 1; s <= steps; s++) {
                double t = (s * insert_dis) / seg_len;
                pcl::PointXYZ ip;
                ip.x = p1.x + (p2.x - p1.x) * t;
                ip.y = p1.y + (p2.y - p1.y) * t;
                ip.z = p1.z + (p2.z - p1.z) * t;
                base->push_back(ip);
            }
        }

        // 将该聚类并入基点云，继续处理下一个最近聚类
        *base += *clusters[nearest_idx];
        used[nearest_idx] = true;
    }

    // 用连接后的点云替换原点云
    *cloud = *base;
}

int seg_plane(pcl::PointCloud<pcl::PointXYZ>::Ptr cloud, double distance,
             pcl::ModelCoefficients::Ptr& coefficients,
             pcl::PointIndices::Ptr& inliers) {
  try {
    // 创建分割对象
    pcl::SACSegmentation<pcl::PointXYZ> seg;
    seg.setOptimizeCoefficients(true);
    seg.setModelType(pcl::SACMODEL_PLANE);
    seg.setMethodType(pcl::SAC_RANSAC);
    seg.setDistanceThreshold(distance);

    // 设置输入点云
    seg.setInputCloud(cloud);

    // 创建结果对象
    coefficients.reset(new pcl::ModelCoefficients);
    inliers.reset(new pcl::PointIndices);

    // 执行分割
    seg.segment(*inliers, *coefficients);

    if (inliers->indices.empty()) {
        std::cout << "Failed to fit a plane." << std::endl;
        return -1; // 拟合失败
    }

    return 0; // 成功
  } catch (const std::exception& e) {
    std::cerr << "seg_plane error: " << e.what() << std::endl;
    return -1; // 失败
  }
}

void copy_not(pcl::PointCloud<pcl::PointXYZ>::Ptr cloud,
              pcl::PointIndices::Ptr inliers,
              pcl::PointCloud<pcl::PointXYZ>::Ptr out_cloud) {

  // 创建滤波器对象
  pcl::ExtractIndices<pcl::PointXYZ> extract;

  // 设置输入点云
  extract.setInputCloud(cloud);

  // 设置要排除的点的索引
  extract.setIndices(inliers);

  // 设置为提取除了索引之外的点
  extract.setNegative(true);

  // 执行滤波
  extract.filter(*out_cloud);

  return;
}

void removePointsNearPlane(pcl::PointCloud<pcl::PointXYZ>::Ptr cloud,
                          pcl::ModelCoefficients::Ptr coefficients,
                          double distance_threshold,
                          pcl::PointCloud<pcl::PointXYZ>::Ptr out_cloud) {
  if (!cloud || cloud->empty() || !coefficients || coefficients->values.size() < 4) {
    *out_cloud = *cloud;
    return;
  }
  
  // 获取平面方程 ax + by + cz + d = 0 的参数
  float a = coefficients->values[0];
  float b = coefficients->values[1];
  float c = coefficients->values[2];
  float d = coefficients->values[3];
  
  // 计算平面法向量的模
  float norm = std::sqrt(a * a + b * b + c * c);
  if (norm < 1e-6f) {
    *out_cloud = *cloud;
    return;
  }
  
  // 调整法向量方向，确保z分量为正
  if (c < 0) {
    a = -a;
    b = -b;
    c = -c;
    d = -d;
  }
  
  // 预计算归一化参数，避免每次除法
  float inv_norm = 1.0f / norm;
  float a_norm = a * inv_norm;
  float b_norm = b * inv_norm;
  float c_norm = c * inv_norm;
  float d_norm = d * inv_norm;
  
  int total_points = cloud->size();
  int near_plane_count = 0;
  int far_above_count = 0;
  int far_below_count = 0;
  
  // OpenMP 线程写相邻索引。vector<bool> 位压缩会使这些写操作共享同一机器字。
  std::vector<unsigned char> keep_points(total_points, 0);
  
  // OpenMP 并行遍历：使用 reduction 统计计数
  #pragma omp parallel for reduction(+:near_plane_count,far_above_count,far_below_count)
  for (int i = 0; i < total_points; i++) {
    const auto& pt = cloud->points[i];
    
    // 计算有符号距离 = (a*x + b*y + c*z + d) / norm
    float signed_distance = a_norm * pt.x + b_norm * pt.y + c_norm * pt.z + d_norm;
    float distance = std::abs(signed_distance);
    
    if (distance <= distance_threshold) {
      near_plane_count++;
    } else {
      if (signed_distance > 0) {
        far_above_count++;
      } else {
        far_below_count++;
      }
      keep_points[i] = true;  // 标记需要保留
    }
  }
  
  // 判断条件1：75%的点都距离平面小于阈值，正常执行
  float near_ratio = static_cast<float>(near_plane_count) / total_points;
  
  // 判断条件2：不在平面上的点有85%分布在平面的上侧
  int far_total = far_above_count + far_below_count;
  bool condition2 = false;
  if (far_total > 0) {
    float far_above_ratio = static_cast<float>(far_above_count) / far_total;
    condition2 = (far_above_ratio >= 0.85f);
  }
  
  // 根据判断条件决定返回什么
  if (near_ratio >= 0.75f || condition2) {
    // 根据标记收集需要保留的点
    out_cloud->clear();
    out_cloud->points.reserve(far_total);
    
    for (int i = 0; i < total_points; i++) {
      if (keep_points[i]) {
        out_cloud->points.push_back(cloud->points[i]);
      }
    }
    
    out_cloud->width = out_cloud->points.size();
    out_cloud->height = 1;
    out_cloud->is_dense = cloud->is_dense;
  } else {
    // 条件不满足，返回原始点云
    *out_cloud = *cloud;
  }
}

int computOBB_eigen(pcl::PointCloud<pcl::PointXYZ>::Ptr cloud,
                   std::vector<pcl::PointXYZ>& result) {
  try {
    // 将点云数据转换为 Eigen 格式
    std::vector<Eigen::Vector3f> points;
    for (const auto &point : cloud->points) {
      points.emplace_back(point.x, point.y, point.z);
    }

    // 计算 OBB
    Eigen::Vector3f min_point, max_point, center;
    Eigen::Matrix3f eigenvectors;
    Eigen::Vector3f eigenvalues;

    // 确保点云不为空
    if (points.empty()) {
      throw std::runtime_error("computOBB_eigen计算中点云为空！");
    }

    // 计算质心
    Eigen::Vector3f centroid = Eigen::Vector3f::Zero();
    for (const auto &p : points) {
      centroid += p;
    }
    centroid /= points.size();
    center = centroid;

    // 计算协方差矩阵
    Eigen::Matrix3f covariance = Eigen::Matrix3f::Zero();
    for (const auto &p : points) {
      Eigen::Vector3f diff = p - centroid;
      covariance += diff * diff.transpose();
    }
    covariance /= points.size();

    // 计算特征值和特征向量
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix3f> solver(covariance);
    if (solver.info() != Eigen::Success) {
      throw std::runtime_error("computOBB_eigen特征值计算失败！");
    }

    eigenvectors = solver.eigenvectors();
    eigenvalues = solver.eigenvalues();

    // 计算 OBB 的最小和最大点
    min_point = max_point = points[0];
    for (const auto &p : points) {
      Eigen::Vector3f local = eigenvectors.transpose() * (p - centroid);
      for (int i = 0; i < 3; ++i) {
        min_point[i] = std::min(min_point[i], local[i]);
        max_point[i] = std::max(max_point[i], local[i]);
      }
    }

    // 恢复到全局坐标系
    min_point = eigenvectors * min_point + centroid;
    max_point = eigenvectors * max_point + centroid;

    pcl::PointXYZ center_(center(0), center(1), center(2));
    pcl::PointXYZ min_point_OBB(min_point(0), min_point(1), min_point(2));
    pcl::PointXYZ max_point_OBB(max_point(0), max_point(1), max_point(2));
    pcl::PointXYZ x_axis(eigenvectors(0, 2), eigenvectors(1, 2),
                         eigenvectors(2, 2));
    pcl::PointXYZ y_axis(eigenvectors(0, 1), eigenvectors(1, 1),
                         eigenvectors(2, 1));
    pcl::PointXYZ z_axis(eigenvectors(0, 0), eigenvectors(1, 0),
                         eigenvectors(2, 0));

    // 清空结果向量
    result.clear();
    result.push_back(min_point_OBB);
    result.push_back(max_point_OBB);
    result.push_back(center_);
    result.push_back(center_);  //质心 【3】
    result.push_back(x_axis);  //最长轴 【4】
    result.push_back(y_axis);
    result.push_back(z_axis);  //最短轴 【6】
    result.push_back(x_axis);

    // 打印x_axis y_axis z_axis
    std::cout << "OBB x_axis: " << x_axis << std::endl;
    std::cout << "OBB y_axis: " << y_axis << std::endl;
    std::cout << "OBB z_axis: " << z_axis << std::endl;

    // 计算包围盒
    Eigen::Vector4f min_point_, max_point_;
    pcl::getMinMax3D(*cloud, min_point_, max_point_);

    // 计算各轴长度
    float length_x = max_point_[0] - min_point_[0];
    float length_y = max_point_[1] - min_point_[1];
    float length_z = max_point_[2] - min_point_[2];
    pcl::PointXYZ _value(length_x, length_y, length_z);

    result.push_back(_value); // 8

    return 0; // 成功
  } catch (const std::exception &e) {
    std::cerr << "computOBB_eigen error: " << e.what() << std::endl;
    return -1; // 失败
  }
}

int PlaneCutCloud(pcl::PointCloud<pcl::PointXYZ>::Ptr cloud,
                       pcl::PointXYZ plane_normal,
                       pcl::PointXYZ cloud_center,
                       pcl::PointXYZ length,
                       double distance_1,
                       double distance_2,
                       std::vector<pcl::PointCloud<pcl::PointXYZ>::Ptr>& result)
{
    try {
        // 输入验证
        if (!cloud || cloud->points.empty() || distance_2 <= 0 || distance_1 <= 0) {
            return -1; // 输入无效
        }

        // 提取平面法向量并归一化
        Eigen::Vector3f normal(plane_normal.x, plane_normal.y, plane_normal.z);
        const float norm = normal.norm();
        if (norm < 1e-6) {
            return -1; // 法向量无效
        }
        
        const Eigen::Vector3f unit_normal = normal / norm;

        // 提取点云中心点
        Eigen::Vector3f center(cloud_center.x, cloud_center.y, cloud_center.z);

        // 计算点云沿法向量方向的总长度
        float total_length = std::max(std::max(length.x, length.y), length.z);
        if (total_length <= 0) {
            return -1; // 长度无效
        }

        // 确定需要生成的平面数量
        int num_planes = static_cast<int>(std::ceil(total_length / distance_1)) + 1;
        float half_length = total_length / 2.0f;

        // 预计算平面位置（用vector替代map，O(1)访问）
        std::vector<float> plane_positions(num_planes);
        std::vector<Eigen::Vector4f> planes(num_planes);
        float center_position = center.dot(unit_normal);
        
        for (int i = 0; i < num_planes; ++i) {
            float offset = -half_length + i * distance_1;
            plane_positions[i] = center_position + offset;
            
            Eigen::Vector3f plane_point = center + offset * unit_normal;
            float d = -unit_normal.dot(plane_point);
            planes[i] = Eigen::Vector4f(unit_normal[0], unit_normal[1], unit_normal[2], d);
        }

        float min_position = plane_positions.front();
        float max_position = plane_positions.back();

        // 为每个平面创建点云容器
        std::vector<pcl::PointCloud<pcl::PointXYZ>::Ptr> sliced_clouds(num_planes);
        for (int i = 0; i < num_planes; ++i) {
            sliced_clouds[i] = std::make_shared<pcl::PointCloud<pcl::PointXYZ>>();
        }

        // 预计算逆步长，避免除法
        float inv_distance_1 = 1.0f / distance_1;
        
        // 对每个点进行分类和投影
        for (const auto &point : cloud->points) {
            Eigen::Vector3f pt(point.x, point.y, point.z);
            float point_position = pt.dot(unit_normal);
            
            // 如果点超出平面范围，跳过
            if (point_position < min_position - distance_2 || point_position > max_position + distance_2) {
                continue;
            }
            
            // 计算点相对于第一个平面的偏移，直接找到最近平面
            float offset_from_first = point_position - min_position;
            int index = static_cast<int>(std::round(offset_from_first * inv_distance_1));
            
            // 安全clamp
            if (index < 0) index = 0;
            if (index >= num_planes) index = num_planes - 1;
            
            // 计算点到平面的距离
            float dist = std::abs(point_position - plane_positions[index]);
            
            // 如果距离在阈值内，进行投影
            if (dist <= distance_2) {
                const Eigen::Vector4f& plane = planes[index];
                float signed_dist = plane[0] * pt[0] + plane[1] * pt[1] + plane[2] * pt[2] + plane[3];
                Eigen::Vector3f projected_pt = pt - signed_dist * unit_normal;
                
                pcl::PointXYZ projected_point;
                projected_point.x = projected_pt[0];
                projected_point.y = projected_pt[1];
                projected_point.z = projected_pt[2];
                sliced_clouds[index]->points.push_back(projected_point);
            }
        }

        // 移除空白点云
        for (int i = 0; i < num_planes; ++i) {
            if (sliced_clouds[i] && !sliced_clouds[i]->points.empty()) {
                sliced_clouds[i]->width = sliced_clouds[i]->points.size();
                sliced_clouds[i]->height = 1;
                sliced_clouds[i]->is_dense = true;
                result.push_back(sliced_clouds[i]);
            }
        }

        return 0; // 成功
    } catch (const std::exception &e) {
        std::cerr << "PlaneCutCloud error: " << e.what() << std::endl;
        return -1; // 失败
    }
}

// 拟合垂直于Z轴的平面（接近平行于XY平面），并按 distance_threshold 的符号过滤：
//   plane_fit_threshold <= 0：不进行过滤，直接返回
//   distance_threshold > 0：去除平面下方距离大于阈值的点
//   distance_threshold < 0：去除平面上方距离大于 |阈值| 的点
//   distance_threshold = 0：保留平面上方及平面上的点
void removePointsBelowPlane(pcl::PointCloud<pcl::PointXYZ>::Ptr cloud,
                           double distance_threshold,
                           double plane_fit_threshold) {
    if (!cloud || cloud->points.empty()) {
        return;
    }

    // plane_fit_threshold 为 0（或负数）时不进行过滤
    if (plane_fit_threshold <= 0) {
        return;
    }

    // 1. 用SACMODEL_PERPENDICULAR_PLANE拟合垂直于Z轴的平面
    pcl::ModelCoefficients::Ptr coefficients(new pcl::ModelCoefficients);
    pcl::PointIndices::Ptr inliers(new pcl::PointIndices);
    
    pcl::SACSegmentation<pcl::PointXYZ> seg;
    seg.setOptimizeCoefficients(true);
    seg.setModelType(pcl::SACMODEL_PERPENDICULAR_PLANE);
    seg.setMethodType(pcl::SAC_RANSAC);
    seg.setMaxIterations(2000);
    seg.setDistanceThreshold(plane_fit_threshold);
    
    // 设置垂直于Z轴，允许30度的角度差
    Eigen::Vector3f axis(0.0f, 0.0f, 1.0f); // Z轴
    seg.setAxis(axis);
    float max_angle_rad = 15.0 * M_PI / 180.0; // 15度
    seg.setEpsAngle(max_angle_rad);
    
    seg.setInputCloud(cloud);
    seg.segment(*inliers, *coefficients);

    if (inliers->indices.empty()) {
        // 拟合失败，使用平均Z值作为备选方案
        double z_sum = 0.0;
        for (const auto& pt : cloud->points) {
            z_sum += pt.z;
        }
        double z_mean = z_sum / cloud->points.size();
        coefficients->values.resize(4);
        coefficients->values[0] = 0.0;
        coefficients->values[1] = 0.0;
        coefficients->values[2] = 1.0;
        coefficients->values[3] = -z_mean;
    }

    // 获取平面方程 ax + by + cz + d = 0
    float a = coefficients->values[0];
    float b = coefficients->values[1];
    float c = coefficients->values[2];
    float d = coefficients->values[3];

    // 归一化平面法向量
    float norm = std::sqrt(a * a + b * b + c * c);
    if (norm < 1e-6f) return;
    
    a /= norm;
    b /= norm;
    c /= norm;
    d /= norm;

    // 调整法向量方向：确保法向量的z分量为正（向上）
    if (c < 0) {
        a = -a;
        b = -b;
        c = -c;
        d = -d;
    }

    // 2. 遍历点云，按阈值符号去除平面下方或上方的远点
    pcl::PointCloud<pcl::PointXYZ>::Ptr filtered_cloud(new pcl::PointCloud<pcl::PointXYZ>);

    for (const auto& pt : cloud->points) {
        // 计算点到平面的有符号距离
        // 正值：在平面上方（法向量方向）
        // 负值：在平面下方
        float signed_dist = a * pt.x + b * pt.y + c * pt.z + d;

        if (distance_threshold >= 0) {
            // 阈值非负：去除平面下方距离大于阈值的点
            // 保留平面上方及平面下方阈值范围内的点
            if (signed_dist >= -distance_threshold) {
                filtered_cloud->push_back(pt);
            }
        } else {
            // 阈值为负：去除平面上方距离大于 |阈值| 的点
            // 保留平面下方及平面上方阈值范围内的点
            if (signed_dist <= -distance_threshold) {
                filtered_cloud->push_back(pt);
            }
        }
    }

    // 更新点云
    *cloud = *filtered_cloud;
}


double PointDistanceNormal(pcl::PointXYZ point_1,
                          pcl::PointXYZ point_2,
                          pcl::PointXYZ normal) {
    // 1. 提取法向量分量并转换为double（避免float精度问题）
    double nx = static_cast<double>(normal.x);
    double ny = static_cast<double>(normal.y);
    double nz = static_cast<double>(normal.z);

    // 2. 检查法向量是否为零向量（避免除以零）
    const double eps = 1e-12; // 浮点精度阈值
    double norm_sq = nx * nx + ny * ny + nz * nz;
    if (norm_sq < eps) {
        throw std::invalid_argument("PointDistanceNormal: Normal vector is zero vector!");
    }

    // 3. 计算两点构成的向量 v = point_2 - point_1
    double vx = static_cast<double>(point_2.x - point_1.x);
    double vy = static_cast<double>(point_2.y - point_1.y);
    double vz = static_cast<double>(point_2.z - point_1.z);

    // 4. 计算向量v与法向量normal的点积
    double dot_product = vx * nx + vy * ny + vz * nz;

    // 5. 计算v在法向量方向上的投影分量
    double proj_x = (dot_product / norm_sq) * nx;
    double proj_y = (dot_product / norm_sq) * ny;
    double proj_z = (dot_product / norm_sq) * nz;

    // 6. 计算v在平面切向的投影向量（移除法向分量）
    double proj_vx = vx - proj_x;
    double proj_vy = vy - proj_y;
    double proj_vz = vz - proj_z;

    // 7. 计算投影向量的模长（即投影点距离）
    double distance = std::sqrt(proj_vx * proj_vx + proj_vy * proj_vy + proj_vz * proj_vz);

    return distance;
}

double angleBetweenVectors(pcl::PointXYZ vec1, pcl::PointXYZ vec2) {
    // 计算向量的点积
    double dot_product = vec1.x * vec2.x + vec1.y * vec2.y + vec1.z * vec2.z;
    
    // 计算向量的模长
    double norm1 = std::sqrt(vec1.x * vec1.x + vec1.y * vec1.y + vec1.z * vec1.z);
    double norm2 = std::sqrt(vec2.x * vec2.x + vec2.y * vec2.y + vec2.z * vec2.z);
    
    // 检查模长是否为零
    if (norm1 < 1e-12 || norm2 < 1e-12) {
        return 0.0; // 零向量与任何向量的夹角为0度
    }
    
    // 计算夹角的余弦值
    double cos_theta = dot_product / (norm1 * norm2);
    
    // 确保余弦值在 [-1, 1] 范围内（避免浮点精度问题）
    cos_theta = std::max(-1.0, std::min(1.0, cos_theta));
    
    // 计算弧度并转换为度
    double angle_rad = std::acos(cos_theta);
    double angle_deg = angle_rad * 180.0 / M_PI;
    
    return angle_deg;
}

bool isOriPath(
    pcl::PointCloud<pcl::PointXYZ>& cloud, 
    float wire_width, 
    float wire_length, 
    float min_distance, 
    float max_distance, 
    float min_distance_toline, 
    float max_distance_toline,
    float same_side_min_ratio,  // 同一侧点最小比例
    pcl::PointXYZ& out_center_point
) {
    float same_side_max_ratio = 1 - same_side_min_ratio;
    // 检查点云是否包含足够的点
    if (cloud.size() < 2) {
        std::cerr << "Error: Point cloud contains fewer than 2 points." << std::endl;
        return false;
    }

    // 1. 找出最远的两个点
    double max_dist = 0.0;
    pcl::PointXYZ p1, p2;
    for (size_t i = 0; i < cloud.size(); ++i) {
        for (size_t j = i + 1; j < cloud.size(); ++j) {
            double dx = cloud[i].x - cloud[j].x;
            double dy = cloud[i].y - cloud[j].y;
            double dz = cloud[i].z - cloud[j].z;
            double dist = std::sqrt(dx*dx + dy*dy + dz*dz);
            if (dist > max_dist) {
                max_dist = dist;
                p1 = cloud[i];
                p2 = cloud[j];
            }
        }
    }

    // 2. 计算中心点
    out_center_point.x = (p1.x + p2.x) / 2.0f;
    out_center_point.y = (p1.y + p2.y) / 2.0f;
    out_center_point.z = (p1.z + p2.z) / 2.0f;

    // 3. 检查最远点距离阈值
    if (max_dist < min_distance || max_dist > max_distance) {
        return false;
    }

    // 4. 计算直线方向向量
    Eigen::Vector3f line_dir(p2.x-p1.x, p2.y-p1.y, p2.z-p1.z);
    line_dir.normalize();

    // 5. 计算最远点到直线的距离
    double max_line_dist = 0.0;
    for (const auto& point : cloud) {
        // 跳过端点
        double dx1 = point.x - p1.x;
        double dy1 = point.y - p1.y;
        double dz1 = point.z - p1.z;
        double dx2 = point.x - p2.x;
        double dy2 = point.y - p2.y;
        double dz2 = point.z - p2.z;
        if ((dx1*dx1 + dy1*dy1 + dz1*dz1 < 1e-12) || 
            (dx2*dx2 + dy2*dy2 + dz2*dz2 < 1e-12)) continue;
        
        Eigen::Vector3f point_vec(point.x-p1.x, point.y-p1.y, point.z-p1.z);
        Eigen::Vector3f cross = point_vec.cross(line_dir);
        double dist = cross.norm();
        if (dist > max_line_dist) max_line_dist = dist;
    }

    // 6. 检查线距离阈值
    if (max_line_dist < min_distance_toline || max_line_dist > max_distance_toline) {
        // 进入缺失判断
        if(max_line_dist < min_distance_toline && max_line_dist > wire_width * 1.5){
            double decreaseD = std::sqrt(max_line_dist * max_line_dist - wire_width * wire_width);
            out_center_point.z = out_center_point.z - 0.4 * (wire_length - decreaseD);
        }else{
            return false;
        }
    }

    // 7. 判断点是否大部分在直线同一侧
    int same_side = 0;
    int total_points = 0;
    Eigen::Vector3f reference_cross;
    bool has_reference = false;

    for (const auto& point : cloud) {
        // 跳过端点
        double dx1 = point.x - p1.x;
        double dy1 = point.y - p1.y;
        double dz1 = point.z - p1.z;
        double dx2 = point.x - p2.x;
        double dy2 = point.y - p2.y;
        double dz2 = point.z - p2.z;
        if ((dx1*dx1 + dy1*dy1 + dz1*dz1 < 1e-12) || 
            (dx2*dx2 + dy2*dy2 + dz2*dz2 < 1e-12)) continue;
        
        Eigen::Vector3f point_vec(point.x-p1.x, point.y-p1.y, point.z-p1.z);
        Eigen::Vector3f cross = point_vec.cross(line_dir);
        
        // 设置第一个有效点的叉乘结果为参考方向
        if (!has_reference) {
            if (cross.norm() > 1e-6) {
                reference_cross = cross;
                has_reference = true;
                total_points++;
            }
            continue;
        }
        
        // 计算点积判断方向是否相同
        double dot_product = cross.dot(reference_cross);
        if (dot_product > 0) {
            same_side++;
        }
        total_points++;
    }

    // 计算同一侧点的比例
    double same_ratio = (double)same_side / std::max(1, total_points);
    if (same_ratio < same_side_min_ratio && same_ratio > same_side_max_ratio) {
        return false;
    }

    // // 计算是否在其他两截面空间内是否缺失
    // pcl::PointXYZ normal1{1, 1, 0}; 
    // pcl::PointXYZ normal2{1, -1, 0}; 
    // double dist1 = PointDistanceNormal(p1, p2, normal1);
    // double dist2 = PointDistanceNormal(p1, p2, normal2);
    // double min_dist = (dist1 < dist2) ? dist1 : dist2;
    // std::cout<<"未降低: "<<min_dist<<"  "<<max_dist<<std::endl;
    // if(min_dist > max_dist){
    //     return true;
    // }
    // std::cout<<"准备降低: "<<min_dist<<std::endl;

    // if(min_dist < wire_width * 1.5){
    //     double decreaseD = std::sqrt(min_dist * min_dist - wire_width * wire_width);
    //     out_center_point.z = out_center_point.z - 0.4 * (wire_length - decreaseD);
    //     std::cout<<"降低了："<<0.4 * (wire_length - decreaseD)<<std::endl;
    // }

    // 清空输入点云并只保留两个最远点
    cloud.clear();
    cloud.push_back(p1);
    cloud.push_back(p2);
    cloud.width = cloud.points.size();
    cloud.height = 1;
    cloud.is_dense = true;
    
    return true;
}

int findOriPath(std::vector<pcl::PointCloud<pcl::PointXYZ>::Ptr> clouds,
           float wire_width, 
           float wire_length, 
           float same_side_min_ratio,
           float cluster_tolerance,
           int min_cluster_size,
           int max_cluster_size,
           float cluster_tolerance_denoise,
           int min_cluster_size_denoise,
           int max_cluster_size_denoise,
           pcl::PointCloud<pcl::PointXYZ>::Ptr& result,
           std::vector<pcl::PointCloud<pcl::PointXYZ>::Ptr>& result_Wire,
           bool measuredSection){

    try {
        
        result_Wire.clear();
        if (clouds.empty()) return -1;

        float hypotenuse_distance = std::sqrt(wire_width * wire_width + wire_length * wire_length);
        float min_distance = 20.0f;    // 点云最远点最小距离(默认值)
        float max_distance = 45.0f;    // 点云最远点最大距离(默认值)
        float min_distance_toline = 2.0f;  // 点到直线最小距离(默认值)
        float max_distance_toline = 20.0f; // 点到直线最大距离(默认值)
        min_distance = hypotenuse_distance * 0.65;    // 点云最远点最小距离(修改值)
        // 实测的是直段正截面。斜臂与切片相交时会拉长，过早舍弃这些
        // 候选会让后续平滑进一步截短自由端。仅调整找路径时的候选上限。
        max_distance = hypotenuse_distance * (measuredSection ? 1.50 : 1.40);
        min_distance_toline = hypotenuse_distance * 0.066;  // 点到直线最小距离(修改值)
        max_distance_toline = hypotenuse_distance * 0.65; // 点到直线最大距离(修改值)

        // std::cout<<"点云最远点最小距离:"<<std::endl;
        // std::cout<<wire_width<<std::endl;
        // std::cout<<wire_length<<std::endl;
        // std::cout<<hypotenuse_distance<<std::endl;
        // std::cout<<min_distance<<std::endl;
        // std::cout<<max_distance<<std::endl;
        // std::cout<<min_distance_toline<<std::endl;
        // std::cout<<max_distance_toline<<std::endl;


        // 初始化结果点云
        if (!result) {
            result.reset(new pcl::PointCloud<pcl::PointXYZ>);
        } else {
            result->clear();
        }

        // 获取系统CPU核心数，确定线程池大小
        unsigned int num_threads = std::thread::hardware_concurrency();
        // 如果无法获取核心数，默认使用8个线程
        if (num_threads == 0) {
            num_threads = 8;
        }
        // 确保线程数不超过切片数量
        num_threads = std::min<unsigned int>(num_threads, static_cast<unsigned int>(clouds.size()));

        // 每个线程的结果先写入自己独立的槽位（无锁），最后按线程序号（=切片顺序）拼接，
        // 保证多次运行结果确定一致（原来互斥锁按完成顺序追加，结果顺序随线程调度变化）
        std::vector<pcl::PointCloud<pcl::PointXYZ>::Ptr> per_thread_results(num_threads);
        std::vector<std::vector<pcl::PointCloud<pcl::PointXYZ>::Ptr>> per_thread_wires(num_threads);
        for (unsigned int t = 0; t < num_threads; ++t) {
            per_thread_results[t].reset(new pcl::PointCloud<pcl::PointXYZ>);
            per_thread_wires[t].reserve(clouds.size());
        }

        
        // 定义线程处理函数：处理一批索引的点云数据（t 为线程/槽位号）
        auto process_cloud_batch = [&](int t, int start_idx, int end_idx) {
            // 每个线程内的临时结果：减少锁的竞争次数
            pcl::PointCloud<pcl::PointXYZ>::Ptr temp_result(new pcl::PointCloud<pcl::PointXYZ>);
            std::vector<pcl::PointCloud<pcl::PointXYZ>::Ptr> temp_result_Wire;
            
            for (int i = start_idx; i < end_idx && i < clouds.size(); ++i) {
                // 原逻辑：聚类分割
                std::vector<pcl::PointCloud<pcl::PointXYZ>::Ptr> eucCloud;
                int euclid_status = EuclideanCluster(clouds[i], cluster_tolerance, min_cluster_size, max_cluster_size, eucCloud);
                if (euclid_status != 0) {
                    continue; // 聚类失败，跳过当前切片
                }

                int min_euc_size = (eucCloud.size() < 5) ? eucCloud.size() : 5;

                for(int j = 0; j < min_euc_size; j++){
                    pcl::PointXYZ center_point; 
                    if(isOriPath(*eucCloud[j], wire_width, wire_length, min_distance, max_distance, min_distance_toline, max_distance_toline,
                               same_side_min_ratio, center_point)){
                        temp_result->push_back(center_point); // 先写入临时结果
                        
                        // 将center_point插入到eucCloud[j]的起始位置
                        pcl::PointCloud<pcl::PointXYZ>::Ptr mergedCloud(new pcl::PointCloud<pcl::PointXYZ>);
                        *mergedCloud = *eucCloud[j];
                        mergedCloud->points.insert(mergedCloud->points.begin(), center_point);
                        
                        // 设置点云属性
                        mergedCloud->width = mergedCloud->points.size();
                        mergedCloud->height = 1;
                        mergedCloud->is_dense = eucCloud[j]->is_dense;
                        
                        // 保存到线程内的临时结果中
                        temp_result_Wire.push_back(mergedCloud);
                    }
                }
            }

            // 写入本线程独立的槽位（无锁；最终按线程序号拼接，顺序=切片顺序）
            *per_thread_results[t] += *temp_result;
            for(auto& cloud : temp_result_Wire){
                per_thread_wires[t].push_back(cloud);
            }
        };

        // 存储所有线程对象
        std::vector<std::thread> threads;
        threads.reserve(num_threads); // 预分配内存，提升效率

        // 计算每个线程需要处理的切片数量
        int slice_per_thread = clouds.size() / num_threads;
        int remainder = clouds.size() % num_threads;

        // 启动多线程：将切片数据均匀分配给各个线程
        int current_start = 0;
        for (unsigned int i = 0; i < num_threads; ++i) {
            int current_end = current_start + slice_per_thread;
            // 将剩余的切片分配给前remainder个线程
            if (i < remainder) {
                current_end += 1;
            }
            // 创建线程并分配任务
            threads.emplace_back(process_cloud_batch, static_cast<int>(i), current_start, current_end);
            // 更新下一个线程的起始索引
            current_start = current_end;
        }

        // 等待所有线程执行完毕
        for(auto& t : threads){
            if(t.joinable()){
                t.join();
            }
        }

        // 按线程序号（=切片顺序）拼接结果，保证多次运行结果一致
        for (unsigned int t = 0; t < num_threads; ++t) {
            *result += *per_thread_results[t];
            for (auto& cloud : per_thread_wires[t]) {
                result_Wire.push_back(cloud);
            }
        }

        // 聚类分割去噪
        std::vector<pcl::PointCloud<pcl::PointXYZ>::Ptr> pathCloudClu;
        int path_euclid_status = EuclideanCluster(result, cluster_tolerance_denoise, min_cluster_size_denoise, max_cluster_size_denoise, pathCloudClu);
        if (path_euclid_status != 0) {
            return -1; // 路径聚类失败
        }

        // 合并去噪结果
        pcl::PointCloud<pcl::PointXYZ>::Ptr denoised_result(new pcl::PointCloud<pcl::PointXYZ>);
        for(int i = 0; i < pathCloudClu.size(); i++){
            *denoised_result += *pathCloudClu[i];
        }
        *result = *denoised_result;

        return 0; // 成功
    } catch (const std::exception &e) {
        std::cerr << "findOriPath error: " << e.what() << std::endl;
        return -1; // 失败
    }
}

// CalculatePath 内部使用。使用实测直线和扫描支持度约束缺口，不依赖工件的绝对坐标。
namespace geometry {

using Vec = Eigen::Vector3f;
using Point = pcl::PointXYZ;
using Cloud = pcl::PointCloud<Point>;

inline Point xyz(const Vec& v) { return Point(v.x(), v.y(), v.z()); }

struct Rail {
    Vec center, slope;  // 用 OBB 长轴投影 s 参数化，s 每增加 1 mm，位置变化 slope
    float first, last;
    Vec at(float s) const { return center + s * slope; }
};

// 中间半段不含端部斜臂。先按横向和高度的中位数剔除夹具簇，再拟合三维直线。
// 需要两侧都有观测且有足够的轴向跨度，避免在短小、局部扫描上外推。
inline bool fitRail(const Cloud& path, const Vec& axis, float mid, float span,
                    float diagonal, Rail& rail, float halfWindow = 0.25f) {
    std::vector<Vec> offsets;
    for (const auto& p : path) {
        const Vec v = p.getVector3fMap();
        const float s = axis.dot(v) - mid;
        if (std::abs(s) <= halfWindow * span) offsets.push_back(v - s * axis);
    }
    if (offsets.size() < 8) return false;
    Vec median;
    for (int i = 0; i < 3; ++i) {
        auto it = offsets.begin() + offsets.size() / 2;
        std::nth_element(offsets.begin(), it, offsets.end(),
                         [i](const Vec& a, const Vec& b) { return a[i] < b[i]; });
        median[i] = (*it)[i];
    }
    Vec sum = Vec::Zero(), cross = Vec::Zero();
    float sum_s = 0, sum_ss = 0;
    size_t count = 0;
    rail.first = span;
    rail.last = -span;
    for (const auto& p : path) {
        const Vec v = p.getVector3fMap();
        const float s = axis.dot(v) - mid;
        const Vec residual = v - s * axis - median;
        if (std::abs(s) > halfWindow * span || residual.norm() > 0.55f * diagonal) continue;
        rail.first = std::min(rail.first, s);
        rail.last = std::max(rail.last, s);
        sum_s += s;
        sum_ss += s * s;
        sum += residual;
        cross += residual * s;
        ++count;
    }
    if (count < 8 || count * 2 < offsets.size() ||
        rail.first > -0.1f * span || rail.last < 0.1f * span) return false;
    const float variance = sum_ss - sum_s * sum_s / count;
    if (variance <= 0) return false;
    const Vec tilt = (cross - sum * (sum_s / count)) / variance;
    if (tilt.norm() > 0.15f) return false;
    rail.center = median + (sum - tilt * sum_s) / count;
    rail.slope = axis + tilt;
    return true;
}

// 当指定方向几乎垂直于 OBB 长轴时，点积的正负易受轻微扰动影响。
// 仅在一端有明显的双臂空隙、另一端在同一横向范围内连续收拢时采用扫描判据。
inline Vec resolveEndDirection(const Input& input, const Cloud& scan,
                               const Vec& axis, const Vec& across, bool& openScan) {
    const Vec& hint = input.endWireDirection;
    openScan = false;
    if (scan.empty()) return hint;
    const bool explicitEnd = std::abs(axis.dot(hint)) >= 0.25f * hint.norm();
    const float d = std::hypot(input.wire_length, input.wire_width);
    float lo = std::numeric_limits<float>::max(), hi = -lo;
    for (const Point& p : scan) {
        const float t = axis.dot(p.getVector3fMap());
        lo = std::min(lo, t);
        hi = std::max(hi, t);
    }
    if (hi - lo < 10*d) return hint;
    const float depth = 0.1f*(hi-lo);
    std::vector<float> ends[2];
    for (const Point& p : scan) {
        const Vec v = p.getVector3fMap();
        const float t = axis.dot(v);
        if (t <= lo+depth) ends[0].push_back(across.dot(v));
        if (t >= hi-depth) ends[1].push_back(across.dot(v));
    }
    struct Band { float low, high, gapStart, gap; };
    Band band[2];
    for (int i = 0; i < 2; ++i) {
        auto& y = ends[i];
        if (y.size() < 40) return hint;
        std::sort(y.begin(), y.end());
        const size_t a = y.size()/20, b = y.size()-1-a;
        band[i] = {y[a], y[b], 0, 0};
        for (size_t j = a; j < b; ++j) {
            const float gap = y[j+1]-y[j];
            if (gap > band[i].gap) {
                band[i].gap = gap;
                band[i].gapStart = y[j];
            }
        }
    }
    for (int i = 0; i < 2; ++i) {
        const Band& cap = band[i];
        const Band& open = band[1-i];
        // 外侧横杆可显著增大端部总宽；比较两臂之间的空隙和收口覆盖范围。
        if (open.gap > 4*d && cap.gap < 0.6f*d &&
            cap.high-cap.low > d && cap.high-cap.low < 0.7f*open.gap &&
            cap.low > open.gapStart && cap.high < open.gapStart+open.gap) {
            const Vec direction = axis * (i ? 1.f : -1.f);
            // 明确给出的收口方向优先。即使方向本来就正确，也要识别敞开端。
            openScan = !explicitEnd || direction.dot(hint) > 0;
            return explicitEnd ? hint : direction;
        }
    }
    return hint;
}

// v 非空，q 为 [0,1] 分位数。对截面边界少量飞点不使用极值。
static float quantile(std::vector<float> v, float q) {
    std::sort(v.begin(), v.end());
    const float k = q * (v.size()-1);
    const size_t j = static_cast<size_t>(k);
    return v[j] + (k-j)*(v[std::min(j+1, v.size()-1)]-v[j]);
}

// 收口下方的独立压块也能切出连续的矩形截面。只有主簇本身已覆盖全长、
// 在收口两侧均有扫描时才排除低位短簇，避免把断开的真斜臂当作夹具。
static bool filterEndFixtures(const std::vector<Cloud::Ptr>& groups, Cloud& scan,
                              Vec axis, const Vec& across, const Vec& end, float d) {
    if (groups.size() < 2 || d <= 0 || end.squaredNorm() < 1e-8f ||
        std::abs(axis.dot(end)) < 0.75f*end.norm()) return false;
    if (axis.dot(end) < 0) axis = -axis;
    Vec up = axis.cross(across);
    if (std::abs(up.z()) < 0.7f) return false;
    if (up.z() < 0) up = -up;
    const auto& body = *std::max_element(groups.begin(), groups.end(),
        [](const Cloud::Ptr& a, const Cloud::Ptr& b) { return a->size() < b->size(); });
    auto extent = [&](const Cloud& points) {
        float lo = std::numeric_limits<float>::max(), hi = -lo;
        for (const auto& p : points) {
            float s = axis.dot(p.getVector3fMap());
            lo = std::min(lo,s); hi = std::max(hi,s);
        }
        return std::make_pair(lo,hi);
    };
    const auto all = extent(scan), main = extent(*body);
    const float span = all.second-all.first, edge = all.second-0.15f*span;
    if (span < 20*d || main.second-main.first < 0.9f*span) return false;
    std::vector<float> x, z, tip;
    for (const auto& p : *body) {
        const Vec v = p.getVector3fMap();
        if (axis.dot(v) < edge) continue;
        x.push_back(across.dot(v));
        z.push_back(up.dot(v));
        if (axis.dot(v) > main.second-0.05f*span) tip.push_back(x.back());
    }
    if (tip.size() < 12 || x.size() < 40) return false;
    const float center = quantile(tip,0.5f), height = quantile(z,0.5f);
    if (quantile(x,0.1f) > center-d || quantile(x,0.9f) < center+d) return false;
    pcl::KdTreeFLANN<Point> tree;
    std::vector<int> ids(1);
    std::vector<float> distances(1);
    std::vector<Cloud::Ptr> drop;
    for (const auto& g : groups) {
        if (g == body || g->empty() || extent(*g).first < edge) continue;
        z.clear();
        for (const auto& p : *g) z.push_back(up.dot(p.getVector3fMap()));
        if (height-quantile(z,0.5f) < 1.2f*d) continue;
        if (!tree.getInputCloud()) tree.setInputCloud(body);
        const bool separated = std::all_of(g->begin(),g->end(),[&](const Point& p) {
            return tree.nearestKSearch(p,1,ids,distances) == 1 && distances[0] > d*d;
        });
        if (separated) drop.push_back(g);
    }
    if (drop.empty()) return false;
    scan.clear();
    for (const auto& g : groups)
        if (std::find(drop.begin(), drop.end(), g) == drop.end()) scan += *g;
    std::cout << "Section: excluded end fixtures=" << drop.size() << std::endl;
    return true;
}

struct SectionScale {
    float span = 0, measured = 0, upper = 0;
    bool compact = false;
};

// 两条直线各取 25 个薄片。只估计与姿态无关的对角尺度，不把投影宽度
// 当成线包宽度。缺面使个别截面偏小，混入压块常使截面偏大。
static SectionScale measureSection(const Cloud& scan, const Vec& axis, const Vec& across,
                                   float d, float envelope, bool openScan) {
    const Vec normal = axis.cross(across);
    float lo = std::numeric_limits<float>::max(), hi = -lo, left = lo, right = hi;
    for (const auto& p : scan) {
        const Vec v = p.getVector3fMap();
        lo = std::min(lo, axis.dot(v)); hi = std::max(hi, axis.dot(v));
        left = std::min(left, across.dot(v)); right = std::max(right, across.dot(v));
    }
    SectionScale result;
    result.span = hi-lo;
    if (result.span < 12*d || right-left < 4*d) return result;
    const float step = result.span / 50;
    std::vector<Eigen::Vector2f> bins[2][25];
    for (const auto& p : scan) {
        const Vec v = p.getVector3fMap();
        const float s = axis.dot(v) - (lo+hi)/2;
        const int j = static_cast<int>(std::round(s/step));
        if (std::abs(j) > 12 || std::abs(s-j*step) > std::min(3.f, 0.45f*step)) continue;
        const float t = across.dot(v);
        bins[t > (left+right)/2][j+12].emplace_back(t, normal.dot(v));
    }
    std::vector<float> widths;
    for (auto& side : bins) {
        const size_t before = widths.size();
        for (auto& bin : side) {
            if (bin.size() < 10 || bin.size() > 400) continue;
            Eigen::Vector2f a = bin.front(), b = a;
            for (const auto& v : bin) { a = a.cwiseMin(v); b = b.cwiseMax(v); }
            if ((b-a).maxCoeff() > 1.8f*envelope || (b-a).minCoeff() < 0.13f*envelope) continue;
            float dist2 = 0;
            for (size_t i = 1; i < bin.size(); ++i)
                for (size_t j = 0; j < i; ++j)
                    dist2 = std::max(dist2, (bin[i]-bin[j]).squaredNorm());
            const float dist = std::sqrt(dist2);
            if (dist > 0.45f*envelope && dist < 1.6f*envelope) widths.push_back(dist);
        }
        if (widths.size()-before < 4) return result;
    }
    if (widths.size() < 14) return result;
    result.measured = quantile(widths, openScan ? 0.25f : 0.35f);
    result.upper = quantile(widths, 0.80f);
    const float m = result.measured;
    const float aspect = result.span / (right-left);
    // 小线包的弯臂相对主干更长，单纯纵切常被切成大斜面。
    result.compact = m < 20 && result.span < 32*m && aspect > 1.45f && aspect < 2.7f;
    return result;
}

// 与路径末端的中心配准不同，初次测量还没有路径，也没有可信的宽高比。
// 在直段法平面搜索旋转矩形，剔除单面、孤立点、短边缺失或明显倾斜的截面。
using UV = Eigen::Vector2f;
struct MeasuredSlice {
    float width = 0, length = 0, residual = 0;
    int side = 0, station = 0;
    UV corner = UV::Zero(), shortDir = UV::Zero(), longDir = UV::Zero();
    std::vector<UV> points;
};

static bool fitStraightSlice(const std::vector<UV>& raw, MeasuredSlice& out, bool noisy = false,
                             bool saveExample = true) {
    if (raw.size() < 24) return false;
    // 相同网格只占一票。坐标已相对该测站中心平移。
    std::unordered_map<int,std::pair<UV,int>> cells;
    for (const UV& p : raw) {
        auto& cell = cells[int(std::floor(p.x()*2))*4096+int(std::floor(p.y()*2))];
        if (!cell.second++) cell.first = p;
        else cell.first += p;
    }
    if (cells.size() < 20 || cells.size() > 640) return false;
    std::vector<float> density;
    for (const auto& c : cells) density.push_back(float(c.second.second));
    const int minimum = raw.size() > (noisy ? 2 : 3)*cells.size() ?
        std::max(2,int(quantile(density,0.85f)*0.15f)) : 1;
    std::vector<UV> grid, pts;
    for (const auto& c : cells)
        if (c.second.second >= minimum) grid.push_back(c.second.first/float(c.second.second));
    for (const UV& p : grid) {
        int nearCount = 0;
        for (const UV& q : grid)
            if ((p-q).squaredNorm() < 4 && ++nearCount >= 3) { pts.push_back(p); break; }
    }
    const int n = int(pts.size());
    if (n < 20) return false;
    // 扫描角度独立于手填尺寸。长边和短边可互换，故只需搜索一个直角。
    std::vector<float> x(n), y(n);
    float best = std::numeric_limits<float>::max(), angle = 0;
    UV lo, hi;
    auto search = [&](float deg) {
        const float a = deg*float(M_PI)/180, c = std::cos(a), s = std::sin(a);
        for (int i = 0; i < n; ++i) {
            x[i] = c*pts[i].x()+s*pts[i].y();
            y[i] = c*pts[i].y()-s*pts[i].x();
        }
        auto xs = x, ys = y;
        std::sort(xs.begin(),xs.end()); std::sort(ys.begin(),ys.end());
        const int trim = n/50;
        const UV low(xs[trim],ys[trim]), high(xs[n-1-trim],ys[n-1-trim]);
        if ((high-low).minCoeff() < 3) return;
        float loss = 0;
        for (int i = 0; i < n; ++i) {
            const float dx = std::min(std::abs(x[i]-low.x()),std::abs(x[i]-high.x()));
            const float dy = std::min(std::abs(y[i]-low.y()),std::abs(y[i]-high.y()));
            loss += std::min(1.5f,std::min(dx,dy));
        }
        if (loss < best) { best = loss; angle = deg; lo = low; hi = high; }
    };
    for (int i = 0; i < 90; i += 2) search(float(i));
    if (best == std::numeric_limits<float>::max()) return false;
    const float coarse = angle;
    for (int i = -7; i <= 7; ++i) search(coarse+i*0.25f);
    const float a = angle*float(M_PI)/180;
    const UV u(std::cos(a),std::sin(a)), v(-u.y(),u.x());
    const UV span = hi-lo;
    const float tol = noisy ? std::min(2.25f,std::max(0.45f,0.06f*span.norm())) :
                              std::min(1.25f,std::max(0.45f,0.035f*span.norm()));
    if (best/n > (noisy ? 0.78f : 0.65f)*tol) return false;
    for (auto& p : pts) p = UV(p.dot(u),p.dot(v));
    UV origin, sign, size;
    for (int k = 0; k < 2; ++k) {
        // 该轴上的起点由另一条边的独立支持决定。沿边分成五段，
        // 防止单一斜面、拐角圆弧或两个离散点团伪装成第二条直边。
        std::vector<float> faces[2];
        bool reliable[2] = {};
        for (int end = 0; end < 2; ++end) {
            bool occupied[5] = {};
            float sx = 0, sy = 0, sxx = 0, sxy = 0;
            for (const auto& p : pts) {
                const float t = p[1-k]-lo[1-k], frac = t/span[1-k];
                if (frac < 0.08f || frac > 0.92f || std::abs(p[k]-(end?hi[k]:lo[k])) > tol) continue;
                faces[end].push_back(p[k]);
                occupied[int(5*frac)] = true;
                sx += t; sy += p[k]; sxx += t*t; sxy += t*p[k];
            }
            const float count = float(faces[end].size());
            reliable[end] = count >= 5 && std::count(occupied,occupied+5,true) >= 4 &&
                std::abs(count*sxy-sx*sy) < (noisy ? 0.22f : 0.15f)*(count*sxx-sx*sx);
        }
        if (!reliable[0] && !reliable[1]) return false;
        const int start = reliable[1] && (!reliable[0] || faces[1].size() > faces[0].size());
        origin[k] = quantile(faces[start],0.5f);
        sign[k] = start ? -1 : 1;
        if (reliable[1-start]) size[k] = sign[k]*(quantile(faces[1-start],0.5f)-origin[k]);
        else {
            std::vector<float> reach;
            for (const auto& p : pts) reach.push_back(sign[k]*(p[k]-origin[k]));
            // 端点只占少量网格，先在片内去除孤立点，再由多片共识剔除局部毛刺。
            size[k] = quantile(reach,0.999f);
        }
    }
    const int shortAxis = size[1] < size[0];
    out.width = size[shortAxis]; out.length = size[1-shortAxis];
    out.residual = best/n;
    out.corner = origin.x()*u+origin.y()*v;
    out.shortDir = sign[shortAxis]*(shortAxis ? v : u);
    out.longDir = sign[1-shortAxis]*(shortAxis ? u : v);
    if (!saveExample) return true;
    for (const auto& p : raw) {
        const UV q = (UV(p.dot(u),p.dot(v))-origin).cwiseProduct(sign);
        if (q.minCoeff() >= -2*tol && (q-size).maxCoeff() <= 2*tol)
            out.points.emplace_back(q[shortAxis],q[1-shortAxis]);
    }
    return true;
}

struct SectionFit {
    float width = 0, length = 0;
    int slices = 0;
    bool precise = false;
    std::vector<UV> example;
};

static SectionFit fitStraightSection(const Cloud& raw, const Cloud& body,
                                     const Vec& axis, const Vec& across,
                                     const SectionScale* scale = nullptr) {
    if (body.empty()) return {};
    float lo = std::numeric_limits<float>::max(), hi = -lo, left = lo, right = hi;
    for (const Point& p : body) {
        const Vec v = p.getVector3fMap();
        lo = std::min(lo,axis.dot(v)); hi = std::max(hi,axis.dot(v));
        left = std::min(left,across.dot(v)); right = std::max(right,across.dot(v));
    }
    // 反光、缺边时加密到 49 个互不重叠的测站，用独立的双侧对角尺度复核。
    const int radius = scale ? 24 : 12;
    const float step = (hi-lo)/(scale ? 100 : 50), mid = (hi+lo)*0.5f, split = (left+right)*0.5f;
    if (step < 2 || right-left < 20) return {};
    const Vec normal = axis.cross(across);
    struct Bin {
        std::vector<float> x, y;
        UV center = UV::Zero();
        std::vector<UV> raw;
    };
    Bin bins[2][49];
    // 先用已去噪的工件定位两支；测量用原始高密扫描，避免体素化缩短边缘。
    auto binFor = [&](const Vec& v, float half) -> Bin* {
        const float t = axis.dot(v)-mid;
        if (std::abs(t) > (radius+0.5f)*step) return nullptr;
        const int j = int(std::round(t/step));
        if (std::abs(j) > radius || std::abs(t-j*step) > half) return nullptr;
        return &bins[across.dot(v)>split][j+radius];
    };
    for (const auto& p : body) {
        const Vec v = p.getVector3fMap();
        if (Bin* b = binFor(v,0.45f*step)) {
            b->x.push_back(across.dot(v)); b->y.push_back(normal.dot(v));
        }
    }
    std::vector<float> spans;
    for (auto& side : bins)
        for (auto& b : side) if (b.x.size() >= 6) {
            b.center = UV(quantile(b.x,0.5f),quantile(b.y,0.5f));
            spans.push_back(std::hypot(quantile(b.x,0.97f)-quantile(b.x,0.03f),
                                       quantile(b.y,0.97f)-quantile(b.y,0.03f)));
        }
    if (spans.empty()) return {};
    float reach = std::min({200.f,0.35f*(right-left),5*step,1.07f*quantile(spans,0.35f)});
    if (scale) reach = std::min({reach,0.93f*scale->upper,1.1f*scale->measured});
    for (const auto& p : raw) {
        if (!pcl::isFinite(p)) continue;
        const Vec v = p.getVector3fMap();
        Bin* b = binFor(v,std::min(5.f,0.42f*step));
        if (!b || b->x.size() < 6) continue;
        const UV q = UV(across.dot(v),normal.dot(v))-b->center;
        if (q.squaredNorm() < reach*reach) b->raw.push_back(q);
    }
    std::vector<MeasuredSlice> fits;
    std::vector<float> widths, lengths;
    int candidates[2] = {};
    for (int side = 0; side < 2; ++side) for (int j = 0; j <= 2*radius; ++j) {
        MeasuredSlice f;
        if (!fitStraightSlice(bins[side][j].raw,f,scale != nullptr)) continue;
        if (scale) {
            const float d = std::hypot(f.width,f.length);
            // 加密复核依赖短长边方向可辨。排除几乎等边的转角和只余窄条的切片。
            // 与整体尺度矛盾但边缘清晰的观测仍须记入本侧，不能当作缺面。
            if (d < 0.82f*scale->measured || d > 1.18f*scale->upper ||
                f.width < std::max(3.f,0.24f*f.length) || f.width > 0.8f*f.length ||
                f.residual > 0.05f*d) {
                if (f.residual < 0.25f) ++candidates[side];
                continue;
            }
        }
        ++candidates[side];
        f.side = side; f.station = j;
        widths.push_back(f.width); lengths.push_back(f.length);
        fits.push_back(std::move(f));
    }
    if (fits.size() < 8) return {};
    // 上半分位减少短面缺扫影响。两边及轴向不同位置必须支持同一对尺寸。
    const float w = quantile(widths,scale ? 0.60f : 0.5f), h = quantile(lengths,0.5f);
    const float dw = scale ? std::max(2.5f,0.20f*w) : std::max(0.75f,0.16f*w);
    const float dh = std::max(1.f,0.085f*h);
    widths.clear(); lengths.clear();
    std::vector<float> residuals;
    int count[2] = {}, first[2] = {49,49}, last[2] = {};
    SectionFit result;
    float best = std::numeric_limits<float>::max();
    for (auto& f : fits) {
        const float x = std::abs(f.width-w)/dw, y = std::abs(f.length-h)/dh;
        if (x > 1 || y > 1) continue;
        widths.push_back(f.width); lengths.push_back(f.length);
        residuals.push_back(f.residual);
        ++count[f.side];
        first[f.side] = std::min(first[f.side],f.station);
        last[f.side] = std::max(last[f.side],f.station);
        const float score = x+y+f.residual;
        if (score < best) { best = score; result.example = std::move(f.points); }
    }
    if (widths.size() < 8 || widths.size()*5 < fits.size()*3) return {};
    for (int side = 0; side < 2; ++side) {
        if (count[side] >= 3 && last[side]-first[side] >= (scale ? 10 : 5)) continue;
        // 只在另一条直线确实缺面时允许单侧测量。多片相互矛盾不能视为缺面。
        const int other = 1-side;
        if (!scale || candidates[side] > count[side]+3 || count[other] < 10 ||
            last[other]-first[other] < 10 || quantile(residuals,0.5f) > 0.7f) return {};
    }
    result.width = quantile(widths,0.55f);
    result.length = quantile(lengths,0.55f);
    result.slices = int(widths.size());
    // 圆角和包带可能让可见外包与已标定的工艺截面不一致。只有清晰、
    // 高度重复的双边才在自动模式下优先于已有标定。
    auto spread = [](const std::vector<float>& v) { return quantile(v,0.75f)-quantile(v,0.25f); };
    result.precise = !scale && quantile(residuals,0.5f) < 0.25f && spread(widths) < 0.65f && spread(lengths) < 0.65f;
    return result;
}

static bool sectionInRange(float entered, float nominal) {
    return std::abs(entered-nominal) <= std::min(5.f,0.4f*nominal)+1e-4f;
}

// 单张扫描常只见一个面，不能直接把投影的两个边长当作实际宽、长。
// 先根据两条直线的截面及工件尺度识别规格，再用手量范围限制是否采用。
// 规格交界处证据不充分时保留输入，避免按离输入最近的规格猜测。
static bool selectSection(Input& params, const SectionScale& sample) {
    const float m = sample.measured;
    if (!(m > 0)) return false;
    const float spanRatio = sample.span / m;
    float w, h;
    if (sample.compact && m >= 15 && m < 19.5f) {
        w = 8; h = 15;
    } else if (m >= 20 && m < 26 && spanRatio >= 24 && spanRatio < 40) {
        w = 8; h = 20;
    } else if (m >= 19 && m <= 33 && spanRatio >= 40 && sample.upper >= 24) {
        // 只扫到局部侧面时低分位会偏小，要求仍有一批较完整的截面。
        w = 10; h = 28;
    } else if (m >= 0.85f*std::hypot(12.f,40.f) && m <= 1.12f*std::hypot(12.f,40.f)) {
        w = 12; h = 40;
    } else {
        return false;
    }
    if (!sectionInRange(params.wire_width,w) || !sectionInRange(params.wire_length,h)) return false;
    params.wire_width = w;
    params.wire_length = h;
    return true;
}

static bool useMeasurement(Input& params, const SectionFit& fit) {
    if (!fit.slices || !(fit.width > 0 && fit.length >= fit.width) ||
        !std::isfinite(fit.width+fit.length)) return false;
    const float w = std::round(10*fit.width)*0.1f, h = std::round(10*fit.length)*0.1f;
    // 非标件的手填值是参考。误填测试边界不能作为放弃可靠测量的开关。
    if (!params.nonstandard_section &&
        (!sectionInRange(params.wire_width,w) || !sectionInRange(params.wire_length,h))) return false;
    params.wire_width = w;
    params.wire_length = h;
    return true;
}

static SectionScale calibrateSection(Input& params, const Cloud& scan, const Vec& axis,
                                     const Vec& across, bool openScan, bool keepDimensions) {
    const float d = std::hypot(params.wire_width, params.wire_length);
    const bool nearLarge = std::abs(params.wire_width-12.f) <= 1.f &&
                           std::abs(params.wire_length-40.f) <= 2.f;
    const float largeDiagonal = std::hypot(12.f,40.f);
    const float envelope = nearLarge ? largeDiagonal : (d >= 14 && d <= 33 ? 28.f : d);
    const auto result = measureSection(scan, axis, across, d, envelope, openScan);
    const float m = result.measured;
    if (!(m > 0) || keepDimensions) return result;
    const Input defaults;
    if (result.compact || (result.span < 40*m && m < 26 && m > 0.68f*d && m < 1.4f*d)) {
        // 宽高同向变化时对角线比单边稳定；按体素精度消除亚毫米抖动。
        const float unit = 2.f * std::max(0.5f, std::min(1.f, params.voxel_size));
        const float observed = unit * std::round(m/unit);
        const float ratio = std::max(0.25f, std::min(0.60f, params.wire_width/d));
        params.wire_width = ratio * observed;
        params.wire_length = std::sqrt(observed*observed - params.wire_width*params.wire_width);
    } else if (nearLarge && m >= 0.85f*largeDiagonal && m <= 1.12f*largeDiagonal) {
        // 12×40 工件常在 28D 的长件检查边界。只有输入接近该规格且
        // 两侧截面支持时，才统一校验、分支拟合和切片所使用的尺度。
        params.wire_width = 12.f;
        params.wire_length = 40.f;
    } else if (std::abs(params.wire_width-defaults.wire_width) <= 1.f &&
               std::abs(params.wire_length-defaults.wire_length) <= 2.f &&
               m >= 0.68f*std::hypot(defaults.wire_width,defaults.wire_length) && m < 1.3f*d) {
        // 已标定的大件规格保留原有的形状校验尺度，避免手量波动触发另一套阈值。
        params.wire_width = defaults.wire_width;
        params.wire_length = defaults.wire_length;
    }
    return result;
}

// 若一侧在收口外还有尾线，横切片质心会被尾线拉离斜臂。用两臂最后一段
// 外推短距离，仅裁掉越过臂外侧的点，不能用外推点填充扫描缺口。
static void trimCap(Cloud& cap, const std::vector<Cloud::Ptr>& branches,
                    const Vec& axis, const Vec& across, float d) {
    if (cap.size() < 4) return;
    Cloud kept = cap;
    for (const auto& branch : branches) {
        const auto& path = *branch;
        if (path.size() < 6) continue;
        const int step = axis.dot(path.back().getVector3fMap()-path.front().getVector3fMap()) > 0 ? -1 : 1;
        const int index = step > 0 ? 0 : int(path.size())-1;
        const Vec last = path[index].getVector3fMap();
        const Vec slope = last - path[index+4*step].getVector3fMap();
        const float ds = axis.dot(slope);
        if (ds < d || std::abs(across.dot(slope)) < 0.4f*ds) continue;
        const float rate = across.dot(slope)/ds;
        Cloud inside;
        for (const auto& p : kept) {
            const Vec delta = p.getVector3fMap()-last;
            const float t = std::max(0.f, std::min(3*d, axis.dot(delta)));
            if ((across.dot(delta)-rate*t)*(rate>0 ? 1.f : -1.f) >= -0.38f*d) inside.push_back(p);
        }
        if (inside.size() >= 3) kept.swap(inside);
    }
    cap.swap(kept);
}


// 短件转弯时轴向切片与线束近乎相切。将 OBB 平面归一化后改用扇区切片，
// 径向坐标仍用真实毫米，在每个截面内按连续性跟踪线束，保留自由端的方向。
inline bool compactBranches(const Cloud& scan, const Vec& axis, const Vec& across,
                            float diagonal, std::vector<Cloud::Ptr>& paths) {
    if (paths.size() < 2 || !paths[0] || !paths[1] || paths[0]->empty() ||
        paths[1]->empty() || scan.empty() || !(diagonal > 0)) return false;
    float s0 = std::numeric_limits<float>::max(), s1 = -s0, y0 = s0, y1 = -s0;
    for (const Point& p : scan) {
        const Vec v = p.getVector3fMap();
        if (!v.allFinite()) continue;
        s0 = std::min(s0, axis.dot(v));   s1 = std::max(s1, axis.dot(v));
        y0 = std::min(y0, across.dot(v)); y1 = std::max(y1, across.dot(v));
    }
    const float span = s1-s0, width = y1-y0;
    if (!(span > width && width > 4*diagonal)) return false;
    const float mid = (s1+s0)/2, cy = (y1+y0)/2, ratio = span/width;
    const Vec origin = mid*axis + cy*across, normal = axis.cross(across);
    auto lateral = [&](const Cloud& path) {
        std::vector<float> y;
        for (const Point& p : path) y.push_back(across.dot(p.getVector3fMap())-cy);
        return quantile(y, 0.5f);
    };
    const float first = lateral(*paths[0]), second = lateral(*paths[1]);
    if (first*second >= 0) return false;

    // 小端留出端子区域，大端留出单独处理的封口。每个扇区约覆盖 3~9 mm。
    constexpr int count = 87;
    constexpr float start = 0.41f, step = (3.14159265f-0.26f-start)/(count-1);
    struct Sample { float r, z; };
    std::vector<Sample> bins[2][count];
    for (const Point& p : scan) {
        const Vec v = p.getVector3fMap()-origin;
        if (!v.allFinite()) continue;
        const float x = -axis.dot(v), y = across.dot(v);
        const float angle = std::atan2(std::abs(y)*ratio, x);
        const int k = int(std::round((angle-start)/step));
        if (k >= 0 && k < count)
            bins[y*first < 0][k].push_back({std::hypot(x,y), normal.dot(v)});
    }

    Cloud::Ptr result[2];
    Rail rails[2];
    for (int side = 0; side < 2; ++side) {
        const float sign = (side ? second : first) > 0 ? 1.f : -1.f;
        std::vector<Vec> centers;
        for (int k = 0; k < count; ++k) {
            const auto& bin = bins[side][k];
            if (bin.size() < 6 || bin.size() > 2000) continue;
            const float phi = start + k*step;
            const Vec ray = (-std::cos(phi)*axis + sign*std::sin(phi)/ratio*across).normalized();
            std::vector<char> used(bin.size(), 0);
            float best = std::numeric_limits<float>::max();
            Vec selected;
            for (size_t i = 0; i < bin.size(); ++i) {
                if (used[i]) continue;
                std::vector<size_t> group(1, i);
                used[i] = 1;
                for (size_t j = 0; j < group.size(); ++j) {
                    const Sample a = bin[group[j]];
                    for (size_t h = 0; h < bin.size(); ++h) {
                        if (used[h]) continue;
                        const float dr = a.r-bin[h].r, dz = a.z-bin[h].z;
                        if (dr*dr + dz*dz > 0.09f*diagonal*diagonal) continue;
                        used[h] = 1;
                        group.push_back(h);
                    }
                }
                if (group.size() < 6 || group.size() < 0.15f*bin.size()) continue;
                std::vector<float> r, z;
                for (size_t j : group) r.push_back(bin[j].r);
                const float inner = quantile(r, 0.96f) - 0.88f*diagonal;
                r.clear();
                for (size_t j : group) if (bin[j].r >= inner) {
                    r.push_back(bin[j].r);
                    z.push_back(bin[j].z);
                }
                if (r.size() < 4) continue;
                const Vec center = origin + ray*(0.5f*(quantile(r,0.05f)+quantile(r,0.95f)))
                                          + normal*(0.5f*(quantile(z,0.06f)+quantile(z,0.94f)));
                const float gap = centers.empty() ? 0.f : (center-centers.back()).norm();
                if (gap > 1.4f*diagonal) continue;
                const float cost = gap - 0.25f*diagonal*float(group.size())/bin.size();
                if (cost < best) { best = cost; selected = center; }
            }
            if (best < std::numeric_limits<float>::max()) centers.push_back(selected);
        }
        if (centers.size() < 0.8f*count || axis.dot(centers.front()) > mid-0.35f*span ||
            axis.dot(centers.back()) < mid+0.35f*span) return false;
        result[side].reset(new Cloud);
        for (size_t j = 0; j < centers.size(); ++j) {
            Vec v = centers[j];
            if (j && j+1 < centers.size()) v = (centers[j-1]+2*v+centers[j+1])/4;
            if (!result[side]->empty()) {
                const Vec delta = v-result[side]->back().getVector3fMap();
                if (axis.dot(delta) <= 0 || delta.norm() > 1.4f*diagonal) return false;
            }
            result[side]->push_back(xyz(v));
        }
        if (!fitRail(*result[side],axis,mid,span,diagonal,rails[side])) return false;
    }
    if (std::abs(across.dot(rails[0].center-rails[1].center)) < 0.6f*width ||
        (rails[0].slope-rails[1].slope).norm() > 0.2f) return false;
    paths[0] = result[0];
    paths[1] = result[1];
    return true;
}


// 在近似等弧长的有序路径上检查收口两臂。默认扫描可见面朝 +Z。
static float correctArmHeight(Cloud& path, const Cloud::ConstPtr& scan, const Vec& axis, float diagonal, bool shortBends) {
    const int n = static_cast<int>(path.size());
    const float D = diagonal;
    if (!scan || scan->empty() || n < 7 || !(D > 0) || !std::isfinite(D)) return 0.f;
    auto at = [&](int i) -> Vec { return path[i].getVector3fMap(); };
    std::vector<float> arc(n), width(n), top(n), vertical(n), bias(n);
    int tip = 0;
    for (int i = 1; i < n; ++i) {
        arc[i] = arc[i-1] + (at(i) - at(i-1)).norm();
        if (!std::isfinite(arc[i])) return 0.f;
        if (axis.dot(at(i)) > axis.dot(at(tip))) tip = i;
    }
    if (tip < 3 || tip >= n-3) return 0.f;
    pcl::KdTreeFLANN<Point> tree;
    tree.setInputCloud(scan);
    std::vector<int> ids;
    std::vector<float> dist, xs, ys, widths, heights;
    float support = 0.f;
    for (int i = 1; i < n-1; ++i) {
        const float s = std::abs(arc[i] - arc[tip]);
        if (s < 1.4f*D || s > 8.5f*D) continue;  // 避开最陡的收口和夹具区
        const Vec t = (at(i+1) - at(i-1)).normalized();
        const Vec u = Vec::UnitZ().cross(t).normalized(), v = t.cross(u);
        if (!(v.z() >= 0.8f)) continue;
        tree.radiusSearch(path[i], D, ids, dist);
        xs.clear(); ys.clear();
        for (int id : ids) {
            const Vec p = (*scan)[id].getVector3fMap() - at(i);
            if (std::abs(p.dot(t)) > D/6 || std::abs(p.dot(u)) > (shortBends ? 0.9f : 0.47f)*D) continue;
            xs.push_back(p.dot(u));
            ys.push_back(p.dot(v));
        }
        if (xs.size() < 12) continue;
        const float left = quantile(xs, 0.01f), right = quantile(xs, 0.99f);
        const float w = right-left, hi = quantile(ys, 0.97f), h = hi-quantile(ys, 0.01f);
        // 短件臂与纵切面斜交，尾线和视角使高度可能向任一方向偏。
        // 仅使用宽度、厚度及横向中心与本臂相符的完整截面。
        if (shortBends) {
            if (w < 0.4f*D || w > 1.18f*D || std::abs(left+right) > 0.45f*D ||
                h < 0.32f*D || h > D || std::abs(hi-h/2) > 0.46f*D) continue;
            vertical[i] = v.z();
            bias[i] = h/2-hi;
            continue;
        }
        if (w < 0.28f*D || w > 0.8f*D || std::abs(left+right) > 0.34f*D ||
            hi < -0.05f*D || hi > 0.65f*D || h > 1.1f*D) continue;
        width[i] = w;
        top[i] = hi;
        vertical[i] = v.z();
        // 仅用侧壁可见的截面估计本件高度。点密时仍须跨过足够弧长。
        if (h >= 0.57f*D && h <= 1.025f*D) {
            heights.push_back(h);
            widths.push_back(w);
            support += std::min(0.5f*D, (arc[i+1]-arc[i-1])*0.5f);
        }
    }
    if (shortBends) {
        // 只响应连续同向的偏差；尖端、孤立噪点和邻近无观测区保持原位。
        float peak = 0;
        for (int i = 2; i < n-2; ++i) {
            if (!vertical[i] || std::abs(bias[i]) < 0.06f*D ||
                std::max(bias[i]*bias[i-1],bias[i]*bias[i+1]) < 0.015f*D*D) continue;
            const float trend = (bias[i-1]+2*bias[i]+bias[i+1])/4;
            const float dz = std::max(-0.23f*D, std::min(0.23f*D, 0.8f*trend/vertical[i]));
            path[i].z -= dz;
            peak = std::max(peak,std::abs(dz));
        }
        return peak;
    }
    if (heights.size() < 4 || support < 1.5f*D) return 0.f;
    const float H = quantile(heights, 0.35f);
    const bool rounded = H < 1.45f*quantile(widths, 0.5f);
    bool strong[2] = {};
    int begin = 1;
    for (int i = 1; i < n-1; ++i) {
        if (width[i] > 0) {
            const float half = rounded ? std::min(H/2, 0.56f*width[i]) : H/2;
            bias[i] = std::max(0.f, std::min(0.31f*D, half-top[i]));
        }
        if (bias[i] <= 0.11f*D) begin = i+1;
        else if (i-begin >= 2 && arc[i]-arc[begin] >= 0.9f*D) strong[i > tip] = true;
    }
    std::vector<float> correction(n);
    for (int i = 1; i < n-1; ++i) {
        if (!strong[i > tip] || vertical[i] == 0) continue;
        // 按弧长平滑补偿量，无效截面按零参与，防止向无观测的尖端延伸。
        float sum = 0.f, weight = 0.f;
        for (int j = 1; j < n-1; ++j) {
            const float w = std::max(0.f, 1.5f*D-std::abs(arc[j]-arc[i]))*(arc[j+1]-arc[j-1]);
            sum += w*bias[j];
            weight += w;
        }
        if (!(weight > 0)) continue;
        const float dz = std::min(0.31f*D, std::max(0.f, sum/weight-D/60) / vertical[i]);
        if (!std::isfinite(dz) || !std::isfinite(path[i].z-dz)) continue;
        correction[i] = dz;
    }
    // 与原路径相比限制附加坡度，避免稀疏区边缘出现台阶。
    for (int i = 1; i < n; ++i)
        correction[i] = std::min(correction[i],correction[i-1]+0.2f*(arc[i]-arc[i-1]));
    for (int i = n-2; i > 0; --i)
        correction[i] = std::min(correction[i],correction[i+1]+0.2f*(arc[i+1]-arc[i]));
    float maxShift = 0.f;
    for (int i = 1; i < n-1; ++i) {
        path[i].z -= correction[i];
        maxShift = std::max(maxShift, correction[i]);
    }
    return maxShift;
}


// 急弯两侧按样条弧长取点，跨弯的弦长偶尔不足半步。固定外侧两点，
// 仅沿原折线重排内部两点。连续短步或折返时保留原状交给后续校验。
static void balanceShortSteps(Cloud& path, float step) {
    auto at = [&](int i) -> Vec { return path[i].getVector3fMap(); };
    for (int i=1; i+2<int(path.size()); ++i) {
        const Vec b = at(i+1)-at(i);
        const float mid = b.norm();
        if (!(mid > 0 && mid < 0.5f*step)) continue;
        const Vec a = at(i)-at(i-1), c = at(i+2)-at(i+1);
        const float left = a.norm(), right = c.norm(), ds = (left+mid+right)/3;
        if (!(ds >= 0.65f*step && ds <= left && ds <= right &&
              std::max(left,right)-ds <= 0.35f*step)) continue;
        const Vec p = at(i-1)+a*(ds/left), q = at(i+2)-c*(ds/right);
        if ((q-p).norm() < 0.5f*step || (q-p).dot(b) <= 0) continue;
        path[i] = xyz(p);
        path[i+1] = xyz(q);
    }
}

// 平滑容易将急弯切成弦。沿弧顶切向分箱，在同一横坐标比较实测内外边界
// 的中点与原折线。全程在工件局部坐标下计算，允许偏差峰落在任一侧臂。
static float refineCap(Cloud& path, const Cloud& scan, const Vec& axis, float D, float step,
                       bool redistribute = false) {
    const int n = static_cast<int>(path.size());
    if (n < 9 || scan.empty() || !(D > 0 && step > 0) || !axis.allFinite()) return 0;
    auto at = [&](int i) -> Vec { return path[i].getVector3fMap(); };
    int tip = 0;
    std::vector<float> arc(n);
    for (int i = 1; i < n; ++i) {
        arc[i] = arc[i-1]+(at(i)-at(i-1)).norm();
        if (!(arc[i] > arc[i-1])) return 0;
        if (axis.dot(at(i)-at(tip)) > 0) tip = i;
    }
    if (tip < 4 || tip+4 >= n) return 0;
    Vec tangent = at(tip+1)-at(tip-1);
    tangent -= axis*tangent.dot(axis);
    if (tangent.norm() < step) return 0;
    tangent.normalize();
    const Vec normal = axis.cross(tangent), origin = at(tip);
    auto transverse = [&](int i) { return tangent.dot(at(i)-origin)/D; };
    int l = tip, r = tip;
    while (l > 1 && transverse(l) > -2 && arc[tip]-arc[l] < 3*D &&
           transverse(l-1) < transverse(l)) --l;
    while (r+2 < n && transverse(r) < 2 && arc[r]-arc[tip] < 3*D &&
           transverse(r+1) > transverse(r)) ++r;
    if (transverse(l) > -1 || transverse(r) < 1) return 0;

    // 每箱宽 D/4。狭窄反光条、轴向断层和过宽的多层回波均不作为弧顶证据。
    struct Slice {
        std::vector<float> x;
        float outer = 0, center = 0, delta = 0;
        bool valid = false, full = false;
    };
    constexpr int mid = 8;
    Slice bins[2*mid+1];
    for (const auto& p : scan) {
        const Vec v = (p.getVector3fMap()-origin)/D;
        const float x = axis.dot(v), y = tangent.dot(v);
        if (!(x > -2 && x < 1.8f && std::abs(y) < 2.125f && std::abs(normal.dot(v)) < 0.62f)) continue;
        bins[mid+int(std::round(4*y))].x.push_back(x);
    }
    for (int j = 0; j <= 2*mid; ++j) {
        Slice& b = bins[j];
        const float y = 0.25f*(j-mid);
        if (b.x.size() < 12 || y < transverse(l) || y > transverse(r)) continue;
        std::sort(b.x.begin(),b.x.end());
        // 稀疏切片至少去掉两侧各一个极值，避免分位插值仍混入单个反光点。
        const float cut = std::max(1.f,0.03f*(b.x.size()-1));
        const size_t k0 = static_cast<size_t>(cut), k1 = b.x.size()-1-k0;
        const float low = b.x[k0]+(cut-k0)*(b.x[k0+1]-b.x[k0]);
        const float high = b.x[k1]+(cut-k0)*(b.x[k1-1]-b.x[k1]);
        if (high-low < 0.55f || high-low > 1.65f) continue;
        float gap = 0;
        for (size_t k = k0+1; k <= k1; ++k) gap = std::max(gap,b.x[k]-b.x[k-1]);
        if (gap > 0.28f) continue;
        b.valid = true;
        b.full = high-low < 1.39f && gap < 0.235f;
        b.outer = high;
        b.center = (low+high)/2;
        int i = l+1;
        while (i < r && transverse(i) < y) ++i;
        const float t = (y-transverse(i-1))/(transverse(i)-transverse(i-1));
        const float baseline = axis.dot(at(i-1)-origin+t*(at(i)-at(i-1)))/D;
        b.delta = std::min(0.82f,std::max(0.f,b.center-baseline));
    }
    // 至少三片连续、外缘和中心均有余量；单点突出不触发。只沿该组连续切片回溯。
    int peak = -1;
    float best = 0.13f;
    for (int j = mid-5; j <= mid+5; ++j) {
        const auto& a = bins[j-1]; const auto& b = bins[j]; const auto& c = bins[j+1];
        if (!a.full || !b.full || !c.full || a.outer+b.outer+c.outer <= 3*0.65f) continue;
        if (!((a.center > 0.10f || c.center > 0.10f) && b.center > 0.10f)) continue;
        const float center = (a.center+b.center+c.center)/3;
        if (center > best && center < 0.82f) { best = center; peak = j; }
    }
    if (peak < 0) return 0;
    int left = peak, right = peak;
    while (left && bins[left-1].valid) --left;
    while (right < 2*mid && bins[right+1].valid) ++right;
    Cloud curve = path;
    int apex = tip;
    float peakMove = 0;
    for (int i = l; i <= r; ++i) {
        const float y = transverse(i);
        float sum = 0, weight = 0;
        for (int j = left; j <= right; ++j) {
            const float w = std::max(0.f,1-std::abs(y-0.25f*(j-mid))/0.52f);
            sum += w*bins[j].delta;
            weight += w;
        }
        // 缺片按零权补足核宽，向两侧衰减，不在空白区外推。
        const float fade = std::max(0.f,std::min(1.f,(2.4f-std::abs(y))/0.8f));
        const float move = D*fade*sum/std::max(2.f,weight);
        curve[i].getVector3fMap() += axis*move;
        peakMove = std::max(peakMove,move);
        if (axis.dot(curve[i].getVector3fMap()-curve[apex].getVector3fMap()) > 0) apex = i;
    }
    const float advance = axis.dot(curve[apex].getVector3fMap()-origin);
    if (!(advance > 0.08f*D && advance <= 0.82f*D)) return 0;
    // 原始点云中，扭转的侧壁也可能投影到横切箱中。仅单臂大幅
    // 鼓出、弧顶几乎不动时，不能据此改变整个收口的走向。
    if (redistribute && advance <= 0.25f*D && peakMove > 1.7f*advance) return 0;

    // 固定新弧顶和点数，只消化超长的局部步距，不让全路径重采样改变工艺分段。
    Cloud result = curve;
    for (int dir : {-1,1}) {
        if (redistribute) {
            // 弧顶偏向一侧时，向外移动会同时拉长几步。将新增弧长分摊到
            // 同侧短弧，保留弧顶及两端。若步距或行进方向不满足则整段回退。
            int end = apex;
            float length = 0;
            while (end+dir > 0 && end+dir < n-1 && std::abs(arc[end]-arc[tip]) < 4*D) {
                length += pcl::euclideanDistance(curve[end],curve[end+dir]);
                end += dir;
            }
            const int count = std::abs(end-apex);
            if (count < 2 || length > 1.24f*step*count ||
                (dir < 0 ? end >= l : end <= r)) return 0;
            int j = apex;
            float offset = 0;
            for (int k=1; k<=count; ++k) {
                const int i = apex+k*dir;
                const float pos = length*k/count;
                if (i != end) {
                    while (j != end) {
                        const Vec a = curve[j].getVector3fMap();
                        const Vec edge = curve[j+dir].getVector3fMap()-a;
                        const float ds = edge.norm();
                        if (!(ds > 0)) return 0;
                        if (offset+ds >= pos) {
                            result[i] = xyz(a+edge*((pos-offset)/ds));
                            break;
                        }
                        offset += ds;
                        j += dir;
                    }
                    if (j == end) return 0;
                }
                const Vec edge = result[i].getVector3fMap()-result[i-dir].getVector3fMap();
                if (!(edge.norm() >= 0.5f*step && edge.norm() <= 1.25f*step &&
                      edge.dot(at(i)-at(i-dir)) > 0)) return 0;
            }
            continue;
        }
        float carry = 0;
        for (int i = apex+dir; i >= 0 && i < n; i += dir) {
            if ((i < l || i > r) && carry == 0 && (i-dir < l || i-dir > r)) break;
            const Vec v = curve[i-dir].getVector3fMap()-curve[i].getVector3fMap();
            const float len = v.norm();
            carry = std::max(0.f,carry+len-1.20f*step);
            if (carry > 0) {
                if (carry >= len || std::abs(arc[i]-arc[tip]) > 4*D || i == 0 || i == n-1) return 0;
                result[i].getVector3fMap() += (carry/len)*v;
            }
            const float dist = (result[i].getVector3fMap()-result[i-dir].getVector3fMap()).norm();
            if (!(dist >= 0.5f*step && dist <= 1.25f*step)) return 0;
        }
    }
    path.swap(result);
    return advance;
}



// 直线与斜臂相接的转角。用实测横截面的两侧边界检查平滑后的内缩。
// 全程只修正水平法向，保留高度、自由端、收口弧顶和原有点序。
static float centerShoulders(Cloud& path, const Cloud::ConstPtr& scan, const Vec& axis, float D, float step) {
    const int n = static_cast<int>(path.size());
    if (n < 9 || !scan || scan->empty() || !(D > 0 && step > 0)) return 0;
    auto at = [&](int i) -> Vec { return path[i].getVector3fMap(); };
    std::vector<float> s(n);
    int tip = 0;
    float area = 0;
    for (int i = 1; i < n; ++i) {
        const Vec edge = at(i)-at(i-1);
        s[i] = s[i-1]+edge.norm();
        if (!std::isfinite(s[i]) || s[i] <= s[i-1]) return 0;
        area += (at(i-1)-at(0)).cross(edge).z();
        if (axis.dot(at(i)-at(tip)) > 0) tip = i;
    }
    if (std::abs(area) < D*D || tip < 3 || tip+3 >= n) return 0;
    const float sign = area > 0 ? 1.f : -1.f;
    auto sample = [&](float pos) -> Vec {
        if (pos <= 0) return at(0);
        if (pos >= s.back()) return at(n-1);
        const int j = int(std::lower_bound(s.begin(),s.end(),pos)-s.begin());
        return at(j-1)+(at(j)-at(j-1))*((pos-s[j-1])/(s[j]-s[j-1]));
    };

    // 按弧长观察转向，防止步距或遍历方向变化改变内外侧判断。
    std::vector<float> center(n), delta(n);
    std::vector<Vec> normal(n, Vec::Zero());
    std::vector<int> bends;
    for (int i = 1; i+1 < n; ++i) {
        if (std::min(s[i],s.back()-s[i]) < 0.62f*D || std::abs(s[i]-s[tip]) < 4*D) continue;
        const Vec a = at(i)-sample(s[i]-1.25f*D), b = sample(s[i]+1.25f*D)-at(i);
        const float turn = std::atan2(sign*a.cross(b).z(), a.x()*b.x()+a.y()*b.y());
        if (turn >= 14.f*float(M_PI)/180 && turn < 0.5f*float(M_PI)) bends.push_back(i);
    }
    if (bends.empty()) return 0;

    pcl::KdTreeFLANN<Point> tree;
    tree.setInputCloud(scan);
    std::vector<int> ids;
    std::vector<float> dist, x, z;
    for (int i = 1; i+1 < n; ++i) {
        if (std::min(s[i],s.back()-s[i]) < 0.62f*D || std::abs(s[i]-s[tip]) < 4*D) continue;
        if (std::none_of(bends.begin(),bends.end(),[&](int j){return std::abs(s[i]-s[j]) < 3.9f*D;})) continue;
        const Vec t = (at(i+1)-at(i-1)).normalized();
        const Vec u = t.cross(Vec::UnitZ()).normalized(), v = u.cross(t);
        if (!(v.z() >= 0.68f)) continue;
        tree.radiusSearch(path[i], 1.15f*D, ids, dist);
        x.clear(); z.clear();
        for (int id : ids) {
            const Vec p = ((*scan)[id].getVector3fMap()-at(i))/D;
            if (std::abs(p.dot(t)) >= 0.26f || std::abs(p.dot(u)) >= 0.82f ||
                std::abs(p.dot(v)) >= 0.73f) continue;
            x.push_back(sign*p.dot(u));
            z.push_back(p.dot(v));
        }
        if (x.size() < 12) continue;
        std::sort(x.begin(),x.end());
        float gap = 0;
        for (size_t j = 1; j < x.size(); ++j) gap = std::max(gap,x[j]-x[j-1]);
        if (gap >= 0.23f) continue;
        const float lo = quantile(x,0.02f), hi = quantile(x,0.98f);
        const float width = hi-lo, height = quantile(z,0.98f)-quantile(z,0.02f);
        // 单条反光带、夹具多层回波、严重遮挡和偏差过大的截面均不参与。
        if (width <= 0.30f || width >= 0.88f || height <= 0.13f || height >= 0.93f ||
            lo+hi <= 0 || lo+hi >= 0.85f) continue;
        normal[i] = sign*u;
        center[i] = (lo+hi)*0.5f;
    }

    // 必须在实际转角上看到明显内缩，且相邻截面也有同向证据。
    // 每段单独处理，未通过截面检查的点既不移动，也不跨过它传播位移。
    for (int first = 1; first < n-1; ) {
        if (center[first] == 0) { ++first; continue; }
        int end = first;
        std::vector<int> seeds;
        while (end < n-1 && center[end] > 0) {
            if (center[end] > 0.11f && std::binary_search(bends.begin(),bends.end(),end)) {
                // 小步距的截面会重叠，选择有一定间距的截面复核。
                for (int dir : {-1,1}) {
                    int j = end+dir;
                    while (j > 0 && j+1 < n && center[j] > 0 && std::abs(s[j]-s[end]) < 0.4f*D) j += dir;
                    if (center[j] > 0.055f && std::abs(s[j]-s[end]) <= 1.15f*D) {
                        seeds.push_back(end);
                        break;
                    }
                }
            }
            ++end;
        }
        for (int i = first; !seeds.empty() && i < end; ++i) {
            float distanceToBend = 2.5f;
            for (int j : seeds) distanceToBend = std::min(distanceToBend,std::abs(s[i]-s[j])/D);
            if (distanceToBend >= 2.5f) continue;
            float sum = 0, weight = 0;
            for (int j = first; j < end; ++j) {
                const float w = std::max(0.f,1-std::abs(s[i]-s[j])/(1.38f*D));
                sum += w*center[j];
                weight += w;
            }
            const float fade = std::min(1.f,(2.5f-distanceToBend)/1.28f);
            delta[i] = std::min({0.26f,center[i],0.84f*fade*sum/weight})*D;
        }
        first = end;
    }
    // 从两侧限制附加坡度，随后仅平滑修正量，避免再次把急弯切成弦。
    auto slope = [&](int i) {
        if (center[i] > 0 || i == 0 || i+1 == n) return 0.18f;
        const Vec a = at(i)-at(i-1), b = at(i+1)-at(i);
        const float angle = std::atan2(sign*a.cross(b).z(),a.x()*b.x()+a.y()*b.y());
        return std::max(0.06f,std::min(0.18f,angle+0.03f));
    };
    for (int i = 1; i < n; ++i)
        delta[i] = std::min(delta[i],delta[i-1]+slope(i-1)*(s[i]-s[i-1]));
    for (int i = n-2; i >= 0; --i)
        delta[i] = std::min(delta[i],delta[i+1]+slope(i+1)*(s[i+1]-s[i]));
    float peak = 0;
    Cloud result = path;
    for (int i = 1; i < n-1; ++i) {
        if (delta[i] <= 0) continue;
        const float shift = std::min(center[i]*D,(delta[i-1]+4*delta[i]+delta[i+1])/6);
        result[i].getVector3fMap() += shift*normal[i];
        peak = std::max(peak,shift);
    }
    if (peak == 0) return 0;
    for (int i = 1; i < n; ++i) {
        if (delta[i] == 0 && delta[i-1] == 0) continue;
        const Vec edge = result[i].getVector3fMap()-result[i-1].getVector3fMap();
        if (!(edge.norm() >= 0.5f*step && edge.norm() <= 1.25f*step &&
              edge.dot(at(i)-at(i-1)) > 0)) return 0;
    }
    path.swap(result);
    return peak;
}

// 宽而平的收口可能是过滤后跨两臂的弦。只在过滤点云有明显连续缺口、
// 且原始扫描仍能确认外缘和两侧弯臂时恢复。负值表示缺口无法可靠闭合。
static float recoverSparseCap(Cloud& path, const Cloud& scan, const Cloud& raw,
                              const Vec& axis, float D, float step) {
    const int n = int(path.size());
    if (n < 15 || scan.empty() || !(D > 0 && step > 0)) return 0;
    auto at = [&](int i) -> Vec { return path[i].getVector3fMap(); };
    int tip = 0;
    for (int i = 1; i < n; ++i) if (axis.dot(at(i)-at(tip)) > 0) tip = i;
    if (tip < 4 || tip+4 >= n) return 0;
    const Vec origin = at(tip);
    Vec tangent = at(tip+1)-at(tip-1);
    tangent -= axis*tangent.dot(axis);
    if (tangent.norm() < step) return 0;
    tangent.normalize();
    const Vec normal = axis.cross(tangent);
    int l = tip, r = tip;
    while (l > 0 && axis.dot(at(l-1)-origin) > -0.18f*D) --l;
    while (r+1 < n && axis.dot(at(r+1)-origin) > -0.18f*D) ++r;
    if (tangent.dot(at(r)-at(l)) < 1.32f*D) return 0;

    // 横向每 D/4 一片，只有沿弦连续约一个截面没有有效扫描时才查原始回波。
    constexpr int m = 5;
    int hits[2*m+1] = {};
    auto bin = [&](const Vec& v) { return m+int(std::round(4*tangent.dot(v))); };
    for (const auto& p : scan) {
        const Vec v = (p.getVector3fMap()-origin)/D;
        if (std::abs(normal.dot(v)) >= 0.66f || std::abs(tangent.dot(v)) >= 1.375f) continue;
        if (axis.dot(v) > -0.6f && axis.dot(v) < 0.7f) ++hits[bin(v)];
    }
    int gap = 0, run = 0;
    float center = 0;
    for (int j = 0; j <= 2*m; ++j) {
        run = hits[j] < 8 ? run+1 : 0;
        if (run > gap) { gap = run; center = (j-m-0.5f*(run-1))*0.25f; }
    }
    // 平顶两端之外自然没有点，不能把这部分空白当作弦内的缺口。
    if (gap < 4 || center < tangent.dot(at(l)-origin)/D ||
        center > tangent.dot(at(r)-origin)/D) return 0;
    std::vector<float> outer[2*m+1], peaks;
    int nearHits[2*m+1] = {};
    Cloud local;
    for (const auto& p : raw) {
        if (!pcl::isFinite(p)) continue;
        const Vec v = (p.getVector3fMap()-origin)/D;
        const float x = axis.dot(v), y = tangent.dot(v);
        if (std::abs(y) >= 2.125f || std::abs(normal.dot(v)) >= 0.66f ||
            x < -1 || x >= 2.28f) continue;
        local.push_back(p);
        if (std::abs(y) < 1.375f) {
            const int index = bin(v);
            if (x > 1.5f) outer[index].push_back(x);
            if (x > -0.6f && x < 0.7f) ++nearHits[index];
        }
    }
    int support = 0;
    run = 0;
    for (int j = 0; j <= 2*m; ++j) {
        if (std::abs((j-m)*0.25f-center) >= 0.8f || outer[j].size() < 12) {
            run = 0;
            continue;
        }
        peaks.push_back(quantile(outer[j],0.5f));
        support = std::max(support,++run);
    }
    if (support < 3 || gap > 10) {
        // 外缘不足时不推长。原始轮廓两侧仍清晰、仅有短缺口时沿用
        // 原路径及后续形状检查，不能因滤波后断片直接拒绝。
        int blank = 0, longest = 0, left = 0, right = 0;
        for (int j = 0; j <= 2*m; ++j) {
            blank = nearHits[j] < 8 ? blank+1 : 0;
            longest = std::max(longest,blank);
            if (nearHits[j] >= 8) {
                if ((j-m)*0.25f < center) ++left;
                else ++right;
            }
        }
        return longest <= 5 && std::min(left,right) >= 2 ? 0.f : -1.f;
    }
    // 避开远端反光，用外缘的中位位置留出截面与弯曲半径余量。
    const float lift = std::min(1.15f,quantile(peaks,0.5f)-0.72f);
    const int radius = int(std::floor(4*D/step));
    l = tip-radius; r = tip+radius;
    if (radius < 4 || l <= 0 || r+1 >= n) return -1;
    Cloud curve = path;
    std::vector<float> arc(n);
    for (int i = l; i <= r; ++i) {
        const float y = std::abs(tangent.dot(at(i)-origin)/D-center);
        if (i > l && i < r && y < 2)
            curve[i].getVector3fMap() += axis*(D*lift*0.5f*(1+std::cos(0.5f*float(M_PI)*y)));
        if (i > l) arc[i] = arc[i-1]+(curve[i].getVector3fMap()-curve[i-1].getVector3fMap()).norm();
    }
    // 等弧长重采样仅限收口附近，保持点数、首尾和工艺段索引。每个向外
    // 推出的截面都必须邻近真实原始回波，不能用插值结果自证。
    Cloud result = path;
    float advance = 0;
    for (int i = l+1, j = l+1; i < r; ++i) {
        const float s = arc[r]*(i-l)/(r-l);
        while (j < r && arc[j] < s) ++j;
        if (!(arc[j] > arc[j-1])) return -1;
        const Vec p = curve[j-1].getVector3fMap() + ((s-arc[j-1])/(arc[j]-arc[j-1]))*
                      (curve[j].getVector3fMap()-curve[j-1].getVector3fMap());
        const float h = axis.dot(p-origin);
        if (h > 0.05f*D) {
            int count = 0;
            for (const auto& q : local)
                if ((q.getVector3fMap()-p).squaredNorm() < 0.49f*D*D && ++count >= 3) break;
            if (count < 3) return -1;
        }
        result[i] = xyz(p);
        advance = std::max(advance,h);
    }
    for (int i = l+1; i <= r; ++i) {
        const float ds = (result[i].getVector3fMap()-result[i-1].getVector3fMap()).norm();
        if (!(ds >= 0.5f*step && ds <= 1.25f*step)) return -1;
    }
    if (advance < 0.55f*D) return -1;
    path.swap(result);
    return advance;
}


// 在路径法平面上配准可见矩形边。坐标以截面对角线为单位，避免参数随规格变化。
// 只计算观测能约束的自由度，截断的侧面下沿不参与定位。
struct ProfileFit {
    Vec side = Vec::Zero(), top = Vec::Zero();
    Vec diagonalCenter = Vec::Zero();
    float edge = 0, roof = 0, width = 0, height = 0;
    bool paired = false, single = false, hasDiagonal = false;
};

static ProfileFit fitProfile(const std::vector<Eigen::Vector2f>& points, const Vec& u,
                             const Vec& v, float w, float h) {
    ProfileFit fit;
    const int n = int(points.size());
    if (n < 12) return fit;
    std::vector<float> x(n), y(n), xs(n), ys(n);
    const int trim = n/40;
    float best = 0.028f;
    // 遍历截面绕路径切向的扭角。对每个方向估计两个外支撑面，
    // 最小化到可见边的截断残差，要求顶面和侧面各有独立支撑。
    for (int deg = -76; deg <= 76; deg += 2) {
        const float a = deg*float(M_PI)/180, c = std::cos(a), s = std::sin(a);
        for (int j = 0; j < n; ++j) {
            x[j] = c*points[j].x()+s*points[j].y();
            y[j] = c*points[j].y()-s*points[j].x();
        }
        xs = x; ys = y;
        std::sort(xs.begin(),xs.end());
        std::sort(ys.begin(),ys.end());
        const float lo = xs[trim], hi = xs[n-1-trim], roof = ys[n-1-trim];
        const float width = hi-lo, height = roof-ys[trim];
        if (width < 0.64f*w || width > 1.74f*w || height < 0.36f*h || height > 1.13f*h)
            continue;
        std::vector<float> left, right, top;
        float topLo = hi, topHi = lo, leftSpan = 0, rightSpan = 0, loss = 0;
        int far1 = 0;
        for (int j = 0; j < n; ++j) {
            const float dl = std::abs(x[j]-lo), dr = std::abs(x[j]-hi), dt = std::abs(y[j]-roof);
            const float d = std::min(dt,std::min(dl,dr));
            loss += std::min(0.075f,d);
            if (d > 0.055f) ++far1;
            if (d > 0.04f) continue;
            if (d == dt) {
                top.push_back(y[j]);
                topLo = std::min(topLo,x[j]);
                topHi = std::max(topHi,x[j]);
            } else if (dl < dr) {
                left.push_back(x[j]);
                leftSpan = std::max(leftSpan,roof-y[j]);
            } else {
                right.push_back(x[j]);
                rightSpan = std::max(rightSpan,roof-y[j]);
            }
        }
        const bool lower = leftSpan > rightSpan;
        const float sign = lower ? -1.f : 1.f;
        const auto& main = lower ? left : right;
        if (far1*9 > n || main.size() < 6 || top.size() < 5 || topHi-topLo < 0.45f*w ||
            std::max(leftSpan,rightSpan) < 0.34f*h) continue;
        const bool paired = std::min(left.size(),right.size()) >= 4 &&
                            std::min(leftSpan,rightSpan) > 0.14f*h;
        if (!paired && sign*s < -0.22f) continue;
        loss = loss/n + 0.012f*std::abs(width/w-1);
        if (loss >= best) continue;
        best = loss;
        fit.side = sign*(c*u+s*v);
        fit.top = c*v-s*u;
        fit.edge = sign*quantile(main,0.5f);
        fit.roof = quantile(top,0.5f);
        fit.width = paired ? quantile(right,0.5f)-quantile(left,0.5f) : width;
        fit.height = height;
        fit.paired = paired;
        // 可见的两边接近完整时，用两面中位位置和各自对端的截尾分位数
        // 求中心。对端缺扫时仍需借助其余切片的尺寸，不把短面当成整边。
        const float otherSide = lower ? -hi : lo;
        fit.hasDiagonal = !paired && fit.width >= 0.8f*w && fit.width <= 1.2f*w &&
                          fit.height >= 0.86f*h && fit.height <= 1.08f*h;
        fit.diagonalCenter = 0.5f*((fit.edge+otherSide)*fit.side+(fit.roof+ys[trim])*fit.top);
    }
    if (fit.height > 0) return fit;

    // 单面退化。只沿面法向定位，不把残留扫描的重心当作线包中心。
    Eigen::Vector2f mean = Eigen::Vector2f::Zero();
    for (const auto& p : points) mean += p;
    mean /= float(n);
    float xx = 0, xy = 0, yy = 0;
    for (const auto& p : points) {
        const auto d = p-mean;
        xx += d.x()*d.x(); xy += d.x()*d.y(); yy += d.y()*d.y();
    }
    const float a = 0.5f*std::atan2(2*xy,xx-yy), c = std::cos(a), s = std::sin(a);
    for (int j = 0; j < n; ++j) {
        x[j] = c*points[j].x()+s*points[j].y();
        y[j] = c*points[j].y()-s*points[j].x();
    }
    const float span = quantile(x,0.98f)-quantile(x,0.02f);
    const float level = quantile(y,0.5f);
    if (c < 0.48f || quantile(y,0.97f)-quantile(y,0.03f) > 0.28f*w) return fit;
    if (span > 0.66f*h && span < 1.12f*h && std::abs(level) < 0.85f*w) {
        fit.side = c*v-s*u;
        fit.edge = level;
    } else if (c > 0.93f && span >= 0.78f*w && span < std::min(1.52f*w,0.56f*h)
               && level > 0.14f*h && level < 0.72f*h && std::abs(mean.x()) < 0.4f*w) {
        fit.top = c*v-s*u;
        fit.roof = level;
    } else return fit;
    fit.single = true;
    return fit;
}

// 分支和合并路径各自平滑，可能在同一自由端累计吃掉多个步距。
// 只恢复本支平滑前已经找到的端点。对侧用于识别失衡，不生成镜像点。
static bool restoreSmoothedTip(Cloud& path, const Cloud& tips, const Cloud& raw,
                               const Vec& axis, float width, float diagonal, bool dense = false) {
    if (path.size() < 8 || tips.empty() || !(width > 0 && diagonal > 0)) return false;
    const bool front = axis.dot(path.front().getVector3fMap()-path.back().getVector3fMap()) > 0;
    const Vec start = (front ? path.front() : path.back()).getVector3fMap();
    const Vec other = (front ? path.back() : path.front()).getVector3fMap();
    // 失衡量接近一个截面对角线时，扫描噪声会令整段恢复反复开关。
    // 半个对角线内不动。复核时已经裁过端部，分两倍距离逐渐恢复。
    const float gap = axis.dot(start-other)/diagonal;
    if (gap <= 0.5f) return false;
    const float weight = std::min({1.f, 2.f*gap-1.f, dense ? 0.5f*gap : 1.f});
    const Vec tangent = path[front ? 3 : path.size()-4].getVector3fMap()-start;
    for (const auto& tip : tips) {
        const Vec p = tip.getVector3fMap(), delta = start-p;
        const float length = delta.norm();
        if (length < diagonal || length > 2.25f*diagonal ||
            std::abs(axis.dot(p-other)) > (dense ? 1.8f : 0.5f)*diagonal ||
            delta.dot(tangent) <= 0.95f*length*tangent.norm()) continue;
        // 中等回缩要求更严格的切向连续性和端点一致性。下方仍对整段
        // 扫描取证，不能只验证要补回的一小段。
        if (gap <= (dense ? 2.f : 1.f) &&
            (length < 1.4f*diagonal || length > 2.f*diagonal ||
             weight*length < 0.25f*diagonal || std::abs(axis.dot(p-other)) > 0.5f*diagonal ||
             delta.dot(tangent) <= 0.98f*length*tangent.norm())) continue;
        const Vec dir = delta/length;
        if (std::abs(dir.z()) > 0.85f) continue;
        const Vec lateral = dir.cross(Vec::UnitZ()).normalized();
        const Vec normal = dir.cross(lateral);
        // 五个独立站位均须有横跨截面的连续原始扫描，排除单根反光线或局部夹具。
        std::vector<float> stations[5];
        for (const Point& pt : raw) {
            if (!pcl::isFinite(pt)) continue;
            const Vec q = pt.getVector3fMap()-p;
            const float t = dir.dot(q)/length;
            if (t < 0 || t >= 1 || std::abs(normal.dot(q)) > 0.6f*diagonal) continue;
            const float x = lateral.dot(q);
            if (std::abs(x) < 0.75f*width) stations[std::min(4,int(5*t))].push_back(x);
        }
        bool supported = true;
        for (const auto& s : stations) {
            if (s.size() < 12 || quantile(s,0.1f) > -0.12f*width ||
                quantile(s,0.9f) < 0.12f*width) { supported = false; break; }
        }
        if (!supported) continue;
        const Point end = weight < 1.f ? xyz(start-weight*delta) : tip;
        if (front) path.insert(path.begin(),end);
        else path.push_back(end);
        return true;
    }
    return false;
}

// 三片中两片明显偏低，或完整扫描中出现逐片增大的持续偏低。
// 后者只允许小于一个截面对角线的调整，单片凸起、横向压板不能单独触发。
static bool sustainedTipDrop(float a, float b, float c, bool complete, float move, float D) {
    const float threshold = 0.18f*D;
    if ((a > threshold) + (b > threshold) + (c > threshold) >= 2) return true;
    return complete && move <= D && a > 0.5f*threshold && c > threshold &&
           b-a > 0.02f*D && c-b > 0.02f*D && c-b <= 0.10f*D;
}

// 复核上升较陡、提前结束或突然转平的自由端。对侧只限定搜索范围，
// 替换位置必须由本支原始点云连续截面给出，未通过则保留原路径。
static float registerSteepTip(Cloud& path, const Cloud& raw, const Vec& axis, float D, float step) {
    const int n = int(path.size());
    if (n < 36 || !(D > 0 && step > 0) || raw.empty()) return 0;
    for (bool front : {false,true}) {
        auto at = [&](int i) -> Vec { return path[front ? i : n-1-i].getVector3fMap(); };
        const Vec other = at(n-1);
        auto s = [&](int i) { return axis.dot(at(i)-other); };
        const float gap = s(0), anchor = 1.75f*D;
        int k = 1;
        while (k < n/3 && s(k) < 2.45f*D && s(k) > s(k-1)+0.5f) ++k;
        if (gap > anchor || k >= n/3 || s(k) < 2.45f*D) continue;
        auto point = [&](float x) -> Vec {
            int i = 1;
            while (i < k && s(i) < x) ++i;
            return at(i-1)+(at(i)-at(i-1))*((x-s(i-1))/(s(i)-s(i-1)));
        };
        const Vec c = point(anchor), t = (c-point(2.45f*D)).normalized();
        const float fwd = -axis.dot(t);
        if (!(t.z() > 0.46f && fwd > 0.52f && fwd < 0.85f)) continue;
        const bool early = gap > 0.75f*D;
        if (!early && !(gap < 0.25f*D && (at(0)-at(3)).normalized().z()+0.27f < t.z())) continue;
        const Vec u = t.cross(Vec::UnitZ()).normalized(), v = u.cross(t);
        const float reach = std::min({2.12f*D,1.52f*D/fwd,1.58f*D+(anchor-gap)/fwd});
        std::vector<Vec> local;
        for (const auto& p : raw) {
            const Vec r = p.getVector3fMap()-c;
            if (r.squaredNorm() > 9*D*D) continue;
            const Vec q(t.dot(r),u.dot(r),v.dot(r));
            if (std::abs(q.y()) < 0.46f*D && std::abs(q.z()) < 0.65f*D) local.push_back(q);
        }
        // 十个间隔，逐截面核对顶边宽度和高度连续性。最后五片均须有
        // 独立侧壁高度、横向四个分区的顶面支持，拒绝孤立亮点及水平托板。
        Vec delta[11], curve[11];
        int count = 0, strong = 0;
        float offset = 0;
        for (int j = 0; j <= 10; ++j) {
            const float x = reach*j/10;
            std::vector<float> high, z, rim;
            for (const Vec& q : local) if (std::abs(q.x()-x) < 0.15f*D) {
                z.push_back(q.z());
                if (q.z() > 0.14f*D) high.push_back(q.z());
            }
            if (z.size() < 65 || high.size() < 10) break;
            const float roof = quantile(high,0.93f);
            for (const Vec& q : local)
                if (std::abs(q.x()-x) < 0.15f*D && q.z() > roof-0.11f*D) rim.push_back(q.y());
            if (rim.size() < 8) break;
            const float a = quantile(rim,0.08f), b = quantile(rim,0.92f);
            if (roof < 0.20f*D || roof > 0.60f*D || b-a < 0.20f*D || b-a > 0.58f*D) break;
            if (!j) offset = 0.5f*(a+b);
            const float dx = 0.5f*(a+b) - offset*(1-j*0.1f);
            delta[j] = dx*u + (roof-0.46f*D)*v;
            if (j && (std::abs(v.dot(delta[j]-delta[j-1])) > 0.105f*D ||
                      std::abs(u.dot(delta[j]-delta[j-1])) > 0.16f*D)) break;
            int bins[4] = {};
            for (float y : rim) if (y >= a && y < b) ++bins[std::min(3,int(4*(y-a)/(b-a)))];
            const bool clear = rim.size() >= 35 && roof-quantile(z,0.08f) > 0.30f*D &&
                               *std::min_element(bins,bins+4) >= 3;
            strong = clear ? strong+1 : 0;
            ++count;
        }
        if (count < 9 || strong < 5) continue;
        curve[0] = c;
        for (int j = 1; j < count; ++j) {
            const Vec d = j+1 < count ? Vec((delta[j-1]+delta[j]+delta[j+1])/3) :
                                       Vec((delta[j-1]+delta[j])/2);
            curve[j] = c+t*(reach*j/10)+d*std::min(1.f,0.25f*j);
        }
        const Vec diff = curve[count-1]-at(0);
        if (diff.norm() > 1.85f*D || (early && diff.dot(t) < step)) continue;
        if (!early) {
            float drop[3] = {};
            for (int j = count-3; j < count; ++j) {
                const float x = axis.dot(curve[j]-other);
                if (x >= gap && x < anchor) drop[j-(count-3)] = curve[j].z()-point(x).z();
            }
            if (!sustainedTipDrop(drop[0],drop[1],drop[2],count==11,diff.norm(),D)) continue;
        }
        // 从内侧保留点开始，沿实测折线等弧长重采样，仅替换此端。
        int first = 1;
        while (first < k && s(first) < anchor) ++first;
        float arc[11] = {(c-at(first)).norm()};
        for (int j = 1; j < count; ++j) arc[j] = arc[j-1]+(curve[j]-curve[j-1]).norm();
        const int total = int(std::round(arc[count-1]/step));
        if (total < 3 || total > n/3) continue;
        Cloud extra;
        Vec last = at(first), prev = (last-at(first+1)).normalized();
        for (int j = 1, i = 1; j <= total; ++j) {
            const float x = arc[count-1]*j/total;
            while (i+1 < count && arc[i] < x) ++i;
            Vec q;
            if (x < arc[0]) q = at(first)+(c-at(first))*(x/arc[0]);
            else q = curve[i-1]+(curve[i]-curve[i-1])*((x-arc[i-1])/(arc[i]-arc[i-1]));
            const Vec move = q-last;
            if (!(move.norm() >= 0.75f*step && move.norm() <= 1.25f*step &&
                  move.dot(prev) > 0.88f*move.norm() && move.dot(axis) < 0)) break;
            extra.push_back(xyz(q));
            last = q; prev = move.normalized();
        }
        if (int(extra.size()) != total) continue;
        if (front) std::reverse(path.begin(),path.end());
        path.resize(n-first);
        path += extra;
        if (front) std::reverse(path.begin(),path.end());
        return diff.norm();
    }
    return 0;
}

// 在两支各自的轴向坐标上拟合中心。遮挡区不能靠单片修正，需用前后多片
// 共同约束。局部直线保留工件的缓慢弯曲，两个转角之外不作直线外推。
static void alignStraightRuns(const Cloud& path, const Vec& axis, int tip, float D, float step,
                              const std::vector<ProfileFit>& fits, const std::vector<bool>& valid,
                              const std::vector<Vec>& delta, std::vector<Vec>& shift) {
    const int n = int(path.size());
    if (n < 24 || tip < 8 || tip+8 >= n || !(D > 0 && step > 0)) return;
    auto pt = [&](int i) -> Vec { return path[i].getVector3fMap(); };
    const Vec origin = pt(tip);
    const float span = std::min(axis.dot(origin-pt(0)),axis.dot(origin-pt(n-1)));
    if (span < 16*D) return;
    const float radius = std::max(4.f*D,0.14f*span);
    const int window = std::max(2,int(std::round(D/step)));
    struct Observation { float s, confidence; Vec offset; };
    auto s = [&](int i) { return axis.dot(pt(i)-origin)+0.5f*span; };
    for (int side : {0,1}) {
        const int first = side ? tip : 0, last = side ? n-1 : tip;
        int middle = first;
        for (int i=first; i<=last; ++i)
            if (std::abs(s(i)) < std::abs(s(middle))) middle = i;
        auto limit = [&](int dir) {
            int i=middle;
            while (i-window >= first && i+window <= last) {
                const Vec chord = pt(i+window)-pt(i-window);
                if (std::abs(axis.dot(chord)) < 0.97f*chord.norm() || std::abs(s(i)) > 0.42f*span)
                    break;
                i += dir;
            }
            return i;
        };
        const int a = limit(-1), b = limit(1);
        if (a+8 >= b || std::abs(s(b)-s(a)) < 0.28f*span) continue;
        std::vector<Observation> obs;
        const Vec base = pt(middle);
        auto lateral = [&](const Vec& v) -> Vec { return v-axis*axis.dot(v); };
        for (int i=a+1; i<b; ++i) {
            if (!valid[i]) continue;
            // 远离初值的截面还要有同向邻片。避免孤立斜面改变回归端点的斜率。
            if (delta[i].norm() > 0.37f) {
                int support = 0;
                for (int j=std::max(a+1,i-window); j<=std::min(b-1,i+window); ++j)
                    if (valid[j] && (delta[j]-delta[i]).norm() < 0.15f) ++support;
                if (support < 3) continue;
            }
            // 单面只能给出法向约束，可信度低于同时看见两边的截面。
            const float w = fits[i].single ? 0.4f : 1.f;
            Vec d = delta[i];
            if (fits[i].hasDiagonal && (d-fits[i].diagonalCenter).norm() < 0.12f)
                d = fits[i].diagonalCenter;
            obs.push_back({s(i),w,lateral(pt(i)-base+D*d)});
        }
        if (obs.size() < 7 || std::abs(obs.front().s-obs.back().s) < 0.24f*span) continue;
        const float mid = (obs.front().s+obs.back().s)*0.5f;
        const float half = std::abs(obs.front().s-obs.back().s)*0.5f;
        // 局部加权回归，先用远端观测约束斜率，再按残差和轴向距离降权。
        auto predict = [&](float pos) -> Vec {
            Vec p=Vec::Zero(), slope=Vec::Zero();
            for (int pass=0; pass<4; ++pass) {
                float w=0, wx=0, wxx=0;
                Vec sum=Vec::Zero(), cross=Vec::Zero();
                for (const auto& o : obs) {
                    const float x = (o.s-pos)/radius;
                    float q = o.confidence;
                    if (pass) {
                        const float err = (o.offset-p-x*slope).norm()/(0.065f*D);
                        q /= (1.f+err*err)*(1.f+x*x+x*x*x*x);
                    }
                    w += q; wx += q*x; wxx += q*x*x;
                    sum += q*o.offset; cross += q*x*o.offset;
                }
                const float variance = wxx-wx*wx/w;
                if (variance < 0.001f*w) break;
                slope = (cross-sum*(wx/w))/variance;
                p = (sum-wx*slope)/w;
            }
            return p;
        };
        std::vector<float> residuals;
        for (const auto& o : obs) residuals.push_back((o.offset-predict(o.s)).norm());
        if (quantile(residuals,0.6f) > 0.10f*D) continue;
        const Vec out = axis.cross(Vec::UnitZ()).normalized();
        const Vec outward = (base-origin).dot(out) > 0 ? out : -out;
        const int margin = std::max(2,int(std::ceil(1.25f*D/step)));
        const int l = std::max(first+1,a-margin), r = std::min(last-1,b+margin);
        std::vector<Vec> curve(r-l+1);
        for (int i=l; i<=r; ++i) curve[i-l] = pt(i)+shift[i];
        for (int i=a; i<=b; ++i) {
            const float pos = s(i);
            const float support = std::min(1.f,(half+radius-std::abs(pos-mid))/(0.5f*radius));
            if (support <= 0) continue;
            const Vec move = predict(pos)-lateral(pt(i)-base);
            if (!move.allFinite()) continue;
            const float taper = std::min(1.f, (1+std::min(i-a,b-i))*step/(1.35f*D));
            const float gain = taper*taper*(3-2*taper);
            Vec correction = move-shift[i];
            const float norm = correction.norm();
            if (norm > 0.72f*D) correction *= (0.72f*D)/norm;
            // 线包转弯应收向内侧。若夹具把肩部拉出直线之外，先消去
            // 多余的外凸，转弯本身的内收和爬升仍按原始弧度过渡。
            const float excess = std::min(0.f,correction.dot(outward));
            curve[i-l] += support*(gain*correction+(1-gain)*excess*outward);
        }
        // 仅在接缝消除尖折，留住直段缓弯及外部斜臂。按弧长重新均分，
        // 固定两端、原点数和顺序，避免只改坐标导致局部步距不匀。
        for (int pass=0; pass<2; ++pass) {
            const auto old = curve;
            for (int i=l+1; i<r; ++i) {
                const int distance = std::min(std::abs(i-a),std::abs(i-b));
                if (distance >= margin) continue;
                const int j = i-l;
                curve[j] += (0.25f*(1.f-float(distance)/margin))*(old[j+1]+old[j-1]-2*old[j]);
            }
        }
        std::vector<float> arc(curve.size());
        for (size_t j=1; j<curve.size(); ++j) arc[j] = arc[j-1]+(curve[j]-curve[j-1]).norm();
        if (!(arc.back() > 0)) continue;
        for (int i=l+1,j=1; i<r; ++i) {
            const float pos = arc.back()*float(i-l)/(r-l);
            while (j<r-l && arc[j]<pos) ++j;
            const float t = (pos-arc[j-1])/(arc[j]-arc[j-1]);
            shift[i] = curve[j-1]+t*(curve[j]-curve[j-1])-pt(i);
        }
    }
}

// 投影后网格等权，避免密集反光和重复扫描线主导配准。坐标以截面对角线为单位。
static std::vector<Eigen::Vector2f> profileSlice(const Point& center, const Vec& t,
        const Vec& u, const Vec& v, float D, const Cloud& scan, pcl::KdTreeFLANN<Point>& tree,
        std::vector<int>& ids, std::vector<float>& dist, float radius, size_t maxCells = 180) {
    tree.radiusSearch(center,radius*D,ids,dist);
    std::unordered_map<int,std::pair<Eigen::Vector2f,int>> cells;
    for (int id : ids) {
        const Vec p = (scan[id].getVector3fMap()-center.getVector3fMap())/D;
        if (std::abs(t.dot(p)) > 0.17f) continue;
        const Eigen::Vector2f q(u.dot(p),v.dot(p));
        const int key = int(std::floor(q.x()*40))*100+int(std::floor(q.y()*40));
        auto& cell = cells[key];
        if (!cell.second++) cell.first = q;
        else cell.first += q;
    }
    if (cells.size() < 12 || cells.size() > maxCells) return {};
    std::vector<Eigen::Vector2f> points;
    points.reserve(cells.size());
    for (const auto& item : cells) points.push_back(item.second.first/float(item.second.second));
    return points;
}

// 弯折处有包带圆角，薄片内截面会扭转。按可见顶面及一侧或两侧壁拟合，
// 不要求出现完整底面。拒绝平面反光带、分层夹具及与同件截面尺度不符的候选。
static float bendSection(const std::vector<Eigen::Vector2f>& points, float w, float h,
                         float mid, float& lateral, float& vertical) {
    const int n = int(points.size());
    std::vector<float> x(n), y(n), sorted(n);
    Eigen::Vector2f mean = Eigen::Vector2f::Zero();
    for (const auto& p : points) mean += p;
    mean /= n;
    float xx=0, xy=0, yy=0;
    for (const auto& p : points) {
        const auto r = p-mean;
        xx += r.x()*r.x(); xy += r.x()*r.y(); yy += r.y()*r.y();
    }
    // 单斜面即使在两个投影方向都有足够跨度，也不能同时充当顶面和侧面。
    if (xx+yy-std::hypot(xx-yy,2*xy) < 2*n*0.06f*0.06f*w*w) return 1.f;
    float best = 0.065f;
    for (int deg=-52; deg<=52; deg+=2) {
        const float angle = deg*float(M_PI)/180, c=std::cos(angle), s=std::sin(angle);
        for (int j=0; j<n; ++j) {
            x[j] = c*points[j].x()+s*points[j].y();
            y[j] = c*points[j].y()-s*points[j].x();
        }
        sorted=x;
        std::sort(sorted.begin(),sorted.end());
        const float lo=sorted[n*3/100], hi=sorted[n-1-n*3/100];
        if (hi-lo < 0.77f*w || hi-lo > 1.5f*w) continue;
        sorted=y;
        std::sort(sorted.begin(),sorted.end());
        const float roof=sorted[n-1-n*8/100], depth=roof-sorted[n*3/100];
        if (depth < 0.24f*h || depth > 1.13f*h) continue;
        int wall=0, top=0;
        float loss=0, left=hi, right=lo;
        for (int j=0;j<n;++j) {
            const float a = std::min(std::abs(x[j]-lo),std::abs(x[j]-hi));
            const float b = std::abs(y[j]-roof);
            loss += std::min(0.11f,std::min(a,b));
            if (std::min(a,b) > 0.052f) continue;
            if (a < b) ++wall;
            else {
                ++top;
                left=std::min(left,x[j]);
                right=std::max(right,x[j]);
            }
        }
        if (wall < 6 || top < 5 || right-left < 0.41f*w) continue;
        loss = loss/n+0.034f*std::abs((hi-lo)/w-1);
        if (loss >= best) continue;
        const float center = (lo+hi)*0.5f, level=roof-0.5f*h;
        const float dx = c*center-s*level, dz=s*center+c*level;
        if (dx*mid <= 0 || std::abs(mid-dx) > 0.14f || std::abs(dz) > 0.22f) continue;
        best = loss;
        // 缺少下半边时只采用水平轮廓，不沿不可见的长边外推高度。
        const bool full = depth >= 0.76f*h;
        lateral = full ? (dx+mid)*0.5f : mid;
        vertical = full ? dz : 0.f;
    }
    return best;
}

// 直段配准后，在转角本身重新切片。只有多片实测轮廓共同指向外侧才修正内缩。
// 反向遍历时面积和切向同时翻转，外法向保持不变。
static float refineVisibleBends(Cloud& path, const Cloud& scan, pcl::KdTreeFLANN<Point>& tree,
                                const Vec& axis, float width, float height, float step) {
    const int n = int(path.size());
    const float D = std::hypot(width,height);
    if (n < 20 || scan.empty() || !(step > 0 && height > 1.5f*width && width > 0.18f*D)) return 0;
    auto at = [&](int i) -> Vec { return path[i].getVector3fMap(); };
    std::vector<float> arc(n);
    int tip = 0;
    float area = 0;
    for (int i=1; i<n; ++i) {
        const Vec edge = at(i)-at(i-1);
        arc[i] = arc[i-1]+edge.norm();
        if (!(arc[i] > arc[i-1])) return 0;
        area += (at(i-1)-at(0)).cross(edge).z();
        if (axis.dot(at(i)-at(tip)) > 0) tip=i;
    }
    if (std::abs(area) < D*D || tip < 6 || tip+6 >= n) return 0;
    const float sign = area > 0 ? 1.f : -1.f;
    const int window = std::max(2,int(std::round(1.5f*D/step)));
    std::vector<int> bends;
    for (int i=window; i+window<n; ++i) {
        if (std::abs(arc[i]-arc[tip]) < 4*D) continue;
        const Vec a = at(i)-at(i-window), b = at(i+window)-at(i);
        const float angle = std::atan2(sign*a.cross(b).z(),a.x()*b.x()+a.y()*b.y());
        if (angle > 0.22f && angle < 1.4f) bends.push_back(i);
    }
    if (bends.empty()) return 0;
    std::vector<int> ids;
    std::vector<float> dist, residual(n), loss(n,1.f);
    std::vector<Vec> target(n,Vec::Zero()), shift(n,Vec::Zero());
    for (int i=2; i+2<n; ++i) {
        if (std::abs(arc[i]-arc[tip]) < 3.8f*D ||
            std::none_of(bends.begin(),bends.end(),[&](int j){return std::abs(arc[i]-arc[j]) < 3*D;}))
            continue;
        const Vec t = (at(i+1)-at(i-1)).normalized();
        if (std::abs(t.z()) > 0.6f || std::abs(t.dot(axis)) > 0.996f) continue;
        const Vec u = t.cross(Vec::UnitZ()).normalized(), v = u.cross(t);
        const auto points = profileSlice(path[i],t,u,v,D,scan,tree,ids,dist,1.f,225);
        if (points.size() < 18) continue;
        std::vector<float> x;
        for (const auto& p : points) x.push_back(sign*p.x());
        std::sort(x.begin(),x.end());
        float gap = 0;
        for (size_t j=1; j<x.size(); ++j) gap = std::max(gap,x[j]-x[j-1]);
        const float lo=quantile(x,0.02f), hi=quantile(x,0.98f), mid=0.5f*(lo+hi);
        if (gap > 0.16f || hi-lo < 0.76f*width/D || hi-lo > 1.f || mid < 0.014f || mid > 0.45f)
            continue;
        float dx=0, dz=0;
        loss[i] = bendSection(points,width/D,height/D,sign*mid,dx,dz);
        if (loss[i] >= 0.065f) continue;
        dx *= sign;
        residual[i] = dx;
        target[i] = D*(sign*dx*u+dz*v);
    }
    // 弱观测只能补充两个清晰截面之间的一个测站，实测位置须与两邻片一致。
    // 空白区域和未拟合出双面的测站始终保留原路径。
    for (int i=2;i+2<n;++i) {
        if (residual[i] == 0 || loss[i] < 0.05f) continue;
        if (loss[i-1] >= 0.05f || loss[i+1] >= 0.05f ||
            std::abs(residual[i]-0.5f*(residual[i-1]+residual[i+1])) > 0.065f) {
            residual[i]=0;
        }
    }
    // 孤立切片和大幅跳变不传播。保留两端未修正点，以二阶差分约束局部曲线。
    float peak = 0;
    for (int a=2; a+2<n;) {
        if (residual[a] == 0) { ++a; continue; }
        int b=a;
        while (residual[b+1] > 0 && std::abs(residual[b+1]-residual[b]) < 0.18f) ++b;
        int strong=0;
        for (int i=a;i<=b;++i) if (loss[i] < 0.05f && residual[i] > 0.095f) ++strong;
        if (b-a >= 2 && arc[b]-arc[a] >= 0.65f*D && strong >= 2 &&
            *std::max_element(residual.begin()+a,residual.begin()+b+1) > 0.12f) {
            for (int i=a;i<=b;++i) shift[i]=target[i];
            // 交替正反迭代，兼顾实测中心、位移平滑和原有弧度。避免把局部内缩修成尖折。
            constexpr float weight=1.f, curvature=0.75f;
            for (int pass=0;pass<16;++pass) {
                for (int j=a;j<=b;++j) {
                    const int i = pass%2 ? b-j+a : j;
                    const Vec smooth = 4*(shift[i-1]+shift[i+1])-shift[i-2]-shift[i+2];
                    const Vec curve = 4*((at(i-1)-at(i))+(at(i+1)-at(i)))-(at(i-2)-at(i))-(at(i+2)-at(i));
                    const Vec d = (target[i]+weight*(smooth+curvature*curve))/(1+6*weight);
                    shift[i]=d*std::min(1.f,0.36f*D/std::max(0.001f,d.norm()));
                }
            }
        }
        a=b+1;
    }
    for (int i=1; i<n; ++i) {
        if (shift[i].isZero() && shift[i-1].isZero()) continue;
        const Vec edge = at(i)-at(i-1);
        const Vec moved = edge+shift[i]-shift[i-1];
        if (!(moved.norm() >= 0.7f*step && moved.norm() <= 1.25f*step && moved.dot(edge) > 0)) return 0;
        peak = std::max(peak,shift[i].norm());
    }
    if (peak > 0) for (int i=2; i+2<n; ++i) path[i].getVector3fMap() += shift[i];
    return peak;
}

// 斜臂有时只扫到顶面和少量侧壁。用实测短边核对顶面宽度，用长边
// 估计中心高度。只采用有侧壁支持且连续多片一致的区间，不跨缺口。
static float centerArmRoofs(Cloud& path, const Cloud& scan, pcl::KdTreeFLANN<Point>& tree,
                            const Vec& axis, float width, float height, float step) {
    const float D = std::hypot(width,height);
    const int n = int(path.size());
    if (n < 15 || scan.empty() || !(step > 0 && height > 1.5f*width && width > 0.18f*D)) return 0;
    auto at = [&](int i) -> Vec { return path[i].getVector3fMap(); };
    std::vector<float> arc(n), dist;
    int tip = 0;
    for (int i=1; i<n; ++i) {
        arc[i] = arc[i-1]+(at(i)-at(i-1)).norm();
        if (axis.dot(at(i)-at(tip)) > 0) tip=i;
    }
    std::vector<int> ids;
    std::vector<Vec> target(n,Vec::Zero()), shift(n,Vec::Zero());
    std::vector<bool> wall(n);
    for (int i=2; i+2<n; ++i) {
        const float s = std::abs(arc[i]-arc[tip]);
        if (s < 2*D || s > 12*D) continue;
        const Vec t = (at(i+2)-at(i-2)).normalized();
        if (std::abs(t.z()) > 0.6f || std::abs(t.dot(axis)) > 0.94f) continue;
        const Vec u = t.cross(Vec::UnitZ()).normalized(), v = u.cross(t);
        tree.radiusSearch(path[i],D,ids,dist);
        std::vector<float> x,z,rim;
        for (int id : ids) {
            const Vec d = scan[id].getVector3fMap()-at(i);
            if (std::abs(t.dot(d)) > 0.14f*D || std::abs(u.dot(d)) > 0.65f*D ||
                std::abs(v.dot(d)) > 0.9f*D) continue;
            x.push_back(u.dot(d));
            z.push_back(v.dot(d));
        }
        if (z.size() < 30) continue;
        // 反光常在真实顶面上多出一小簇高点，限制上分位数的影响。
        const float top = std::min(quantile(z,0.97f),quantile(z,0.85f)+0.03f*D);
        const float dz = top-0.5f*height;
        if (std::abs(dz) < 0.08f*D || std::abs(dz) > 0.42f*D) continue;
        for (size_t j=0; j<x.size(); ++j)
            if (std::abs(z[j]-top) <= 0.09f*D) rim.push_back(x[j]);
        if (rim.size() < 20) continue;
        const float lo = quantile(rim,0.03f), hi = quantile(rim,0.97f), dx = (lo+hi)/2;
        if (hi-lo < 0.78f*width || hi-lo > 1.25f*width || std::abs(dx) > 0.6f*width) continue;
        int bins[5] = {}, side = 0;
        for (float p : rim) if (p >= lo && p < hi) ++bins[std::min(4,int(5*(p-lo)/(hi-lo)))];
        if (*std::min_element(bins,bins+5) < 2) continue;
        for (size_t j=0; j<x.size(); ++j)
            if (top-z[j] > 0.22f*height && top-z[j] < 1.08f*height &&
                std::min(std::abs(x[j]-lo),std::abs(x[j]-hi)) < 0.24f*width) ++side;
        wall[i] = side >= 5;
        target[i] = dx*u+dz*v;
    }
    for (int a=2; a+2<n;) {
        if (target[a].isZero()) { ++a; continue; }
        int b=a;
        while (!target[b+1].isZero() && (target[b+1]-target[b]).norm() < 0.15f*D) ++b;
        int strong = 0;
        for (int i=a; i<=b; ++i) if (std::abs(target[i].z()) > 0.14f*D) ++strong;
        if (strong >= 4 && arc[b]-arc[a] >= D &&
            std::count(wall.begin()+a,wall.begin()+b+1,true) >= 2) {
            for (int i=a; i<=b; ++i) {
                const Vec d = (target[std::max(a,i-1)]+2*target[i]+target[std::min(i+1,b)])/4;
                const float bound = std::min(0.22f*D,0.2f*step*std::min(i-a+1,b-i+1));
                shift[i] = d*std::min(1.f,bound/std::max(0.001f,d.norm()));
            }
        }
        a=b+1;
    }
    float peak=0;
    for (int i=1; i<n; ++i) {
        if (shift[i].isZero() && shift[i-1].isZero()) continue;
        const Vec e = at(i)-at(i-1), moved = e+shift[i]-shift[i-1];
        if (!(moved.dot(e)>0 && moved.norm() >= 0.7f*step && moved.norm() <= 1.25f*step)) return 0;
        peak = std::max(peak,shift[i].norm());
    }
    if (peak > 0) for (int i=2; i+2<n; ++i) path[i].getVector3fMap() += shift[i];
    return peak;
}

static float registerProfiles(Cloud& path, const Cloud::ConstPtr& scan, const Vec& axis,
                              float width, float height, float step, bool alignRuns = false,
                              pcl::KdTreeFLANN<Point>* sharedTree = nullptr) {
    const int n = int(path.size());
    const float D = std::hypot(width,height), w = width/D, h = height/D;
    if (!scan || scan->empty() || n < 15 || !(step > 0 && h > 1.5f*w && w > 0.18f)) return 0;
    auto at = [&](int i) -> Vec { return path[i].getVector3fMap(); };
    int tip = 0;
    std::vector<float> arc(n);
    for (int i = 1; i < n; ++i) {
        if (axis.dot(at(i)-at(tip)) > 0) tip = i;
        arc[i] = arc[i-1]+(at(i)-at(i-1)).norm();
    }
    pcl::KdTreeFLANN<Point> localTree;
    auto& tree = sharedTree ? *sharedTree : localTree;
    tree.setInputCloud(scan);
    std::vector<int> ids;
    std::vector<float> dist, widths, heights;
    std::vector<ProfileFit> fits(n);
    for (int i = 2; i+2 < n; ++i) {
        if (std::abs(arc[i]-arc[tip]) < 1.45f*D) continue;
        const Vec a = at(i)-at(i-1), b = at(i+1)-at(i);
        if (!(a.dot(b) > 0.91f*a.norm()*b.norm())) continue;
        const Vec t = (a+b).normalized();
        if (std::abs(t.z()) > 0.62f) continue;
        const Vec u = t.cross(Vec::UnitZ()).normalized(), v = u.cross(t);
        const auto points = profileSlice(path[i],t,u,v,D,*scan,tree,ids,dist,0.84f);
        if (points.empty()) continue;
        auto& f = fits[i];
        f = fitProfile(points,u,v,w,h);
        if (f.height > 0.76f*h && f.height < 1.09f*h && f.width > 0.8f*w && f.width < 1.65f*w) {
            widths.push_back(f.width);
            heights.push_back(f.height);
        }
    }
    // 以多个清晰截面估计包带后的外形，限制与手测规格的偏差。
    const float W = widths.size() < 6 ? w :
        std::max(0.9f*w,std::min(1.55f*w,quantile(widths,0.55f)));
    const float H = heights.size() < 6 ? h :
        std::max(0.86f*h,std::min(1.02f*h,quantile(heights,0.53f)));
    std::vector<Vec> delta(n,Vec::Zero()), shift(n,Vec::Zero());
    std::vector<bool> valid(n), aboveFace(n);
    for (int i = 2; i+2 < n; ++i) {
        const auto& f = fits[i];
        if (!f.single && (f.height <= 0 || f.width < 0.67f*W || f.width > 1.32f*W)) continue;
        const float dx = f.edge-0.5f*(f.paired ? f.width : W);
        const float dy = f.roof-0.5f*H;
        const Vec d = dx*f.side+dy*f.top;
        // 下部缺扫时，初值可能已经高于整片可见斜面。只在直线上的长面
        // 允许更远的匹配，要求额外的邻片支持，实际移动仍受同一限幅约束。
        if (d.norm() > 0.34f || std::abs(d.z()) > 0.31f) {
            if (!f.single || f.side.z() < 0.55f || f.side.z() > 0.96f || f.edge >= 0 ||
                d.norm() > 0.53f || std::abs((at(i+1)-at(i-1)).normalized().dot(axis)) < 0.98f)
                continue;
            aboveFace[i] = true;
        }
        delta[i] = d;
        valid[i] = true;
    }
    // 只平滑修正量。至少三个连续截面方向一致，孤立候选和无扫描位置不移动。
    for (int i = 2; i+2 < n; ++i) {
        if (!valid[i] || delta[i].norm() < 0.022f) continue;
        int count = 1;
        Vec sum = delta[i];
        float weight = 1;
        const int required = aboveFace[i] ? 5 : 3;
        // 即使位于连续测区边缘，也允许从有支撑的一侧凑齐所需截面。
        const float reach = std::max(1.35f,(required-0.9f)*step/D);
        for (int dir : {-1,1}) {
            for (int j = i+dir; j >= 0 && j < n && valid[j]; j += dir) {
                const float ds = std::abs(arc[j]-arc[i])/D;
                if (ds > reach || (delta[i]-delta[j]).norm() > 0.11f ||
                    delta[i].dot(delta[j]) <= 0) break;
                const float a = 1/(1+ds*ds);
                sum += a*delta[j]; weight += a; ++count;
            }
        }
        if (count < required) continue;
        Vec d = sum/weight;
        const Vec t = (at(i+1)-at(i-1)).normalized();
        d -= t*t.dot(d);
        if (fits[i].single) {
            const Vec normal = fits[i].side+fits[i].top;
            d = normal*normal.dot(d);
        }
        // 直段轻微偏差可能来自包带厚度估计，缩小增益以免过调。
        const bool rail = std::abs(t.dot(axis)) > 0.983f;
        const float norm = d.norm();
        if (norm < 0.028f) continue;
        const float gain = rail ? std::max(0.4f,std::min(0.85f,10*norm-0.12f)) : 0.85f;
        shift[i] = D*std::min(gain,0.21f/norm)*d;
    }
    // 分别限制相邻位移的方向差和幅值差，避免等幅反向偏差造成尖折。
    // 两项的平方和给出向量差上界，不改变单面配准的法向。
    for (int i = 1; i < n; ++i) {
        Vec& a = shift[i-1];
        Vec& b = shift[i];
        if (a.isZero() || b.isZero()) continue;
        const float angular = (a.normalized()-b.normalized()).norm();
        if (angular > 0) {
            const float bound = 0.09f*step/angular;
            if (a.norm() > bound) a *= bound/a.norm();
            if (b.norm() > bound) b *= bound/b.norm();
        }
    }
    for (int dir : {1,-1}) {
        for (int i = dir > 0 ? 1 : n-2; i > 0 && i+1 < n; i += dir) {
            const float bound = shift[i-dir].norm()+0.12f*step;
            if (shift[i].norm() > bound) shift[i] *= bound/shift[i].norm();
        }
    }
    if (alignRuns) {
        // 初始直段可能落到斜面上方。局部配准不接受的大位移只作为直段
        // 回归的候选，须由相邻测站共同确认，不能直接写回单个轨迹点。
        for (int i = 2; i+2 < n; ++i) {
            const auto& f = fits[i];
            if (valid[i] || std::abs(axis.dot((at(i+1)-at(i-1)).normalized())) < 0.97f)
                continue;
            if (f.single) {
                if (f.side.z() < 0.55f || f.side.z() > 0.96f || f.edge >= 0) continue;
                delta[i] = (f.edge-0.5f*W)*f.side;
            } else {
                if (!f.hasDiagonal) continue;
                delta[i] = f.diagonalCenter;
            }
            valid[i] = delta[i].norm() < 0.82f;
        }
        alignStraightRuns(path,axis,tip,D,step,fits,valid,delta,shift);
    }
    float peak = 0;
    for (int i = 1; i < n; ++i) {
        if ((shift[i]-shift[i-1]).squaredNorm() == 0) continue;
        const float ds = (at(i)-at(i-1)+shift[i]-shift[i-1]).norm();
        if (ds < 0.5f*step || ds > 1.25f*step) return 0;
        peak = std::max(peak,shift[i].norm());
    }
    if (peak > 0) {
        for (int i = 1; i+1 < n; ++i) path[i].getVector3fMap() += shift[i];
        std::cout << "Section: registered " << W*D << " x " << H*D << ", max shift=" << peak << std::endl;
    }
    return peak;
}

// 扇区切片只见到顶面和部分侧面时，分位数中点会偏向可见面。
// 在已排序的短件路径上用原始点重切，利用已测宽长及两条可见边恢复中心。
static float registerCompactProfiles(Cloud& path, const Cloud::ConstPtr& scan, const Vec& axis,
                                     float width, float length, float step) {
    const int n = int(path.size());
    const float D = std::hypot(width,length);
    if (!scan || scan->empty() || n < 15 || !(step > 0 && width > 0 && length > 1.25f*width)) return 0;
    auto at = [&](int i) -> Vec { return path[i].getVector3fMap(); };
    std::vector<float> arc(n);
    int tip = 0;
    for (int i=1; i<n; ++i) {
        arc[i] = arc[i-1]+(at(i)-at(i-1)).norm();
        if (axis.dot(at(i)-at(tip)) > 0) tip = i;
    }

    pcl::KdTreeFLANN<Point> tree;
    tree.setInputCloud(scan);
    std::vector<int> ids;
    std::vector<float> dist;
    std::vector<Vec> delta(n,Vec::Zero()), shift(n,Vec::Zero());
    std::vector<bool> valid(n);
    for (int i=2; i+2<n; ++i) {
        if (std::abs(arc[i]-arc[tip]) < 2*D) continue;
        const Vec a = at(i)-at(i-1), b = at(i+1)-at(i);
        if (!(a.dot(b) > 0.9f*a.norm()*b.norm())) continue;
        const Vec t = (a+b).normalized();
        if (std::abs(t.z()) > 0.6f) continue;
        const Vec u = t.cross(Vec::UnitZ()).normalized(), v = u.cross(t);
        // 步距接近 D 时，额外观察两侧各一片，降低恰好切中夹具边缘的影响。
        const float offset = std::min(step/3,0.34f*D);
        tree.radiusSearch(path[i],1.1f*D,ids,dist);
        std::vector<UV> raw[3];
        for (int id : ids) {
            const Vec p = (*scan)[id].getVector3fMap()-at(i);
            const float s = t.dot(p);
            const UV q(u.dot(p),v.dot(p));
            if (q.squaredNorm() > 0.9f*D*D) continue;
            for (int k=-1; k<=1; ++k)
                if (std::abs(s-k*offset) < 0.16f*D) raw[k+1].push_back(q);
        }
        std::vector<float> xs, ys;
        for (auto& slice : raw) {
            MeasuredSlice f;
            if (!fitStraightSlice(slice,f,true,false) || std::abs(f.width-width) > 0.25f*width ||
                std::abs(f.length-length) > 0.18f*length || f.residual > 0.036f*D) continue;
            const UV c = f.corner + 0.5f*(width*f.shortDir+length*f.longDir);
            if (c.norm() > 0.46f*D) continue;
            xs.push_back(c.x());
            ys.push_back(c.y());
        }
        if (xs.empty()) continue;
        delta[i] = u*quantile(xs,0.5f)+v*quantile(ys,0.5f);
        valid[i] = true;
    }

    // 每处至少三站吻合。只在同一支上对两端估计相近的小缺口插值，
    // 插值点不参与其他位置的确认，避免修正沿着大段遮挡传播。
    int prev = -1;
    for (int i=2; i+2<n; ++i) {
        if (!valid[i]) continue;
        int count = 0;
        for (int j=i-2; j<=i+2; ++j)
            if (valid[j] && std::abs(arc[i]-arc[j]) <= 2.5f*D &&
                (delta[i]-delta[j]).norm() < 0.20f*D) ++count;
        if (count < 3) continue;
        shift[i] = delta[i];
        // 大于两个对角线的间隔只允许在同一条直段上过渡。
        if (prev >= 0 && (i<tip || prev>tip) && arc[i]-arc[prev] <= 5*D &&
            (arc[i]-arc[prev] <= 2*D || std::abs(axis.dot(at(i)-at(prev))) > 0.95f*(arc[i]-arc[prev])) &&
            (delta[i]-delta[prev]).norm() < 0.22f*D) {
            for (int j=prev+1; j<i; ++j) {
                const float f = (arc[j]-arc[prev])/(arc[i]-arc[prev]);
                shift[j] = (1-f)*delta[prev]+f*delta[i];
            }
        }
        prev = i;
    }
    // 在直段平滑已测中心，肩部只平滑位移，避免直接平均坐标切掉转角。
    for (int pass=0; pass<3; ++pass) {
        const auto old = shift;
        for (int i=1; i+1<n; ++i) {
            if (std::abs(arc[i]-arc[tip]) < D) continue;
            shift[i] = 0.25f*(old[i-1]+2*old[i]+old[i+1]);
            const Vec bend = at(i-1)+at(i+1)-2*at(i);
            if (old[i].norm() > 0.04f*D && bend.norm() < 0.09f*step)
                shift[i] += 0.25f*bend;
        }
    }
    float peak = 0;
    for (int i=1; i<n; ++i) {
        if (shift[i].isZero() && shift[i-1].isZero()) continue;
        const Vec before = at(i)-at(i-1), after = before+shift[i]-shift[i-1];
        if (!(before.dot(after)>0 && after.norm() >= 0.7f*step && after.norm() <= 1.25f*step)) return 0;
        peak = std::max(peak,shift[i].norm());
    }
    if (peak < 0.03f*D || peak > 0.46f*D) return 0;
    for (int i=1; i+1<n; ++i) path[i].getVector3fMap() += shift[i];
    return peak;
}

// 短件缺少固定的四折点时，另行核对真实端部覆盖，防止平滑将跨臂长弦伪装成收口。
static bool supportedBends(const Cloud& path, const Cloud::ConstPtr& scan, const Vec& axis, float d) {
    if (path.size() < 4 || !scan || scan->empty()) return false;
    float lo = std::numeric_limits<float>::max(), hi = -lo;
    for (const auto& p : path) {
        if (!pcl::isFinite(p)) return false;
        const float x = axis.dot(p.getVector3fMap());
        lo = std::min(lo,x); hi = std::max(hi,x);
    }
    if (hi-lo < 8*d) return false;
    pcl::KdTreeFLANN<Point> tree;
    tree.setInputCloud(scan);
    std::vector<int> ids(3);
    std::vector<float> dist(3);
    float gap = 0;
    for (size_t i = 0; i < path.size(); ++i) {
        if (tree.nearestKSearch(path[i], 3, ids, dist) != 3) return false;
        const float s = (axis.dot(path[i].getVector3fMap())-lo)/(hi-lo);
        // 开口侧转角也可能切弦，两个端区都要有足够近的实测点。
        if ((s < 0.3f || s > 0.7f) && dist[2] > 0.81f*d*d) return false;
        gap = i && dist[2] > d*d ? gap + (path[i].getVector3fMap()-path[i-1].getVector3fMap()).norm() : 0.f;
        if (gap > (s > 0.7f ? d : 4*d)) return false;
    }
    return true;
}


struct Support {
    float p90, worst;
    float cost() const { return p90 + 0.5f * worst; }
};

// 斜臂提前结束时，自由端沿长轴退后，同时离两条直线的中面更远。
// 允许两端自然错位，仅当两种投影同时指向本支缩短时才标记。
inline bool recessedTip(const Vec& tip, const Vec& other, const Vec& axis,
                        const Rail (&rails)[2], float diagonal) {
    const float axial = axis.dot(tip - other);
    if (axial <= 0.5f*diagonal) return false;
    const Vec across = (rails[0].center - rails[1].center).normalized();
    const Vec center = 0.5f*(rails[0].center + rails[1].center);
    const float lateral = std::abs(across.dot(tip-center)) - std::abs(across.dot(other-center));
    return lateral > diagonal && std::hypot(axial, lateral) > 1.5f*diagonal;
}

class ShapeGuard {
    const Input& input;
    Cloud::ConstPtr scan;
    Vec axis;
    float mid, span, diagonal;
    Rail rails[2];
    pcl::KdTreeFLANN<Point> tree;
    bool indexed = false, fitted = false;
    const bool dense;
    std::vector<Vec> anchors;
    pcl::PointCloud<pcl::PointXYZI> recoveredBends[2];

    float position(const Point& p) const { return axis.dot(p.getVector3fMap()) - mid; }

    // 每处要求至少三个扫描点，单个反光点不足以支撑一个桥接方案。
    Support support(const Vec& a, const Vec& bend, const Vec& b) {
        if (!indexed) {
            tree.setInputCloud(scan);
            indexed = true;
        }
        std::vector<int> indices(3);
        std::vector<float> squared(3), distances;
        auto sample = [&](const Vec& start, const Vec& end) {
            const int n = static_cast<int>(std::ceil((end - start).norm() / input.cut_distance));
            for (int i = 1; i <= n; ++i) {
                const Point p = xyz(start + (end - start) * (float(i) / n));
                distances.push_back(tree.nearestKSearch(p, 3, indices, squared) == 3
                                    ? std::sqrt(squared[2]) : std::numeric_limits<float>::infinity());
            }
        };
        sample(a, bend);
        sample(bend, b);
        if (distances.empty()) return {0, 0};
        std::sort(distances.begin(), distances.end());
        return {distances[9 * distances.size() / 10], distances.back()};
    }

    // 只补区间内部。显式保留转折锚点，避免后续均值窗口跨整段缺口削角。
    void fill(const Vec& a, const Vec& b, Cloud& extra) const {
        const float step = std::max(input.cut_distance, std::min(input.connect_insert_dis, diagonal / 2));
        const int n = static_cast<int>(std::ceil((a - b).norm() / step));
        for (int i = 1; i < n; ++i) extra.push_back(xyz(a + (b - a) * (float(i) / n)));
    }

    // 一侧轮廓缺边时，尺寸筛选可能滤掉整条直线。在与另一侧平行的候选
    // 直线周围按轴向区间投票，每个区间最多一票，密集的夹具不会支配结果。
    bool fitSparseSide(const Cloud& path, int side) {
        const Rail& guide = rails[1-side];
        Vec best = Vec::Zero();
        int bestScore = 0;
        constexpr int bins = 24;
        std::vector<Vec> projected;
        for (const auto& p : *scan) {
            const float s = position(p);
            if (std::abs(s) < 0.25f*span)
                projected.push_back(p.getVector3fMap() - s * (guide.slope-axis));
        }
        for (const auto& p : path) {
            const float s = position(p);
            if (std::abs(s) > 0.36f*span) continue;
            const Vec candidate = p.getVector3fMap() - s*guide.slope;
            if ((candidate - guide.center).norm() < 3*diagonal) continue;
            int votes[bins] = {}, score = 0;
            for (const Vec& v : projected) {
                const float t = axis.dot(v) - mid;
                if ((v - t*axis - candidate).squaredNorm() > 0.36f*diagonal*diagonal) continue;
                const int k = static_cast<int>((2*t/span + 0.5f)*bins);
                if (k >= 0 && k < bins && ++votes[k] == 4) ++score;
            }
            if (score > bestScore) {
                bestScore = score;
                best = candidate;
            }
        }
        if (bestScore < bins/2) return false;
        Cloud centers;
        for (int i = 0; i < bins; ++i) {
            const float t = (float(i + 0.5f)/bins - 0.5f) * 0.5f*span;
            Vec sum = Vec::Zero();
            int count = 0;
            for (const Vec& v : projected) {
                const float s = axis.dot(v) - mid;
                if (std::abs(s-t) > 0.25f*span/bins ||
                    (v-s*axis-best).squaredNorm() > 0.36f*diagonal*diagonal) continue;
                sum += v-s*axis;
                ++count;
            }
            if (count >= 4) centers.push_back(xyz(sum/count + t*guide.slope));
        }
        return fitRail(centers, axis, mid, span, diagonal, rails[side]);
    }

    // 聚类可能丢掉整条点间距较大的斜臂。只在单侧主干靠投票找回、
    // 两个开口和对侧收口仍有截面时，回到统计滤波前的实测点重新切片。
    Cloud sparseEvidence;
    bool resliceSparseArms(Cloud (&paths)[2], int sparseSide) {
        if (!input.cloud || input.cloud->empty()) return false;
        const float D = diagonal, start = 0.22f*span;
        const float step = std::max({2.f*input.cut_distance, 0.3f*D, 0.002f*span});
        const int count = static_cast<int>(std::ceil((0.5f*span-start)/step));
        const float half = 0.5f*(rails[0].center-rails[1].center).norm();
        if (half < 5*D || count < 10) return false;
        int close[2] = {}, open[2] = {}, cap = 0;
        for (int side : {0,1}) {
            const Vec inward = (rails[1-side].center-rails[side].center).normalized();
            for (const auto& p : paths[side]) {
                const float s = position(p);
                if (inward.dot(p.getVector3fMap()-rails[side].at(s)) < 1.5f*D) continue;
                if (s < -0.35f*span) ++open[side];
                if (s >  0.35f*span) ++close[side];
            }
        }
        if (open[0] < 4 || open[1] < 4 || close[1-sparseSide] < 4 || close[sparseSide] >= 4)
            return false;
        const Vec across = (rails[1].center-rails[0].center).normalized();
        Vec up = across.cross(axis).normalized();
        if (up.z() < 0) up = -up;
        for (const auto& p : *scan) {
            const float s = position(p);
            if (s < 0.4f*span) continue;
            const Vec v = p.getVector3fMap()-0.5f*(rails[0].at(s)+rails[1].at(s));
            if (std::abs(across.dot(v)) < D && up.dot(v) > D) ++cap;
        }
        if (cap < 12) return false;

        Cloud candidate[2], evidence;
        for (int side : {0,1}) {
            const Rail& rail = rails[side];
            const Vec inward = side ? -across : across;
            std::vector<Cloud> bins[2];
            for (auto& b : bins) b.resize(count);
            for (const auto& p : *input.cloud) {
                if (!pcl::isFinite(p)) continue;
                const float s = position(p), t = std::abs(s);
                if (t < start || t >= 0.5f*span) continue;
                const Vec v = p.getVector3fMap() - rail.at(s);
                const float x = inward.dot(v), z = up.dot(v);
                if (x < 0.3f*D || x > half-1.5f*D || z < 0.45f*D || z > 0.8f*D+1.75f*x)
                    continue;
                bins[s > 0][std::min(count-1, int((t-start)/step))].push_back(p);
            }
            for (int sign : {-1,1}) {
                // 从端部向直线查找连续实测截面。中间断开或反向跳变时，
                // 即使内侧有更多的夹具点，也不把它们接到斜臂上。
                Cloud arm;
                float outer = 0, last = 0, radius = 0;
                for (int i = count-1; i >= 0; --i) {
                    const Cloud& slice = bins[sign > 0][i];
                    if (slice.size() < 4) continue;
                    Vec lo, hi;
                    for (int j = 0; j < 3; ++j) {
                        std::vector<float> coords;
                        for (const auto& p : slice) coords.push_back(p.data[j]);
                        lo[j] = quantile(coords, 0.1f);
                        hi[j] = quantile(coords, 0.9f);
                    }
                    if ((hi-lo).norm() > 1.75f*D) continue;
                    const Vec center = 0.5f*(lo+hi);
                    const float t = sign*(axis.dot(center)-mid);
                    const float r = (center-rail.at(sign*t)).norm();
                    if (arm.empty()) {
                        if (inward.dot(center-rail.at(sign*t)) < half-3*D) return false;
                        outer = t;
                    } else if (last-t > 1.1f*D || r-radius > 0.55f*D ||
                               (center-arm.back().getVector3fMap()).norm() > D+3*(last-t)) {
                        break;
                    }
                    arm.push_back(xyz(center));
                    for (const auto& p : slice)
                        if ((p.getVector3fMap()-center).norm() < D) evidence.push_back(p);
                    last = t;
                    radius = r;
                }
                if (arm.size() < 10 || outer-last < 4*D || radius > 1.5f*D) return false;
                candidate[side] += arm;
                for (const auto& p : paths[side]) {
                    const float t = sign*position(p);
                    if ((t >= 0 && t < last-step/2 && (p.getVector3fMap()-rail.at(sign*t)).norm() < 0.4f*D) ||
                        (sign < 0 && t > outer+step/2)) candidate[side].push_back(p);
                }
            }
        }
        // 只把原始扫描回波加入支持树，截面中心和后续插值都不能充当证据。
        Cloud::Ptr augmented(new Cloud(*scan));
        *augmented += evidence;
        scan = augmented;
        indexed = false;
        sparseEvidence.swap(evidence);
        for (int side : {0,1}) paths[side].swap(candidate[side]);
        return true;
    }

    // 对重算得到的外臂，按截面偏离主直线的距离与轴向位置估计起弯点。
    // 用跨多个切片的点对估计斜率，然后用中位截距抵抗反光和夹具假截面。
    bool estimateBend(const Cloud& path, int side, int sign, pcl::PointXYZI& bend) {
        const Rail& rail = rails[side];
        const Vec inward = (rails[1-side].center - rail.center).normalized();
        struct Sample { float t, r; Vec delta; };
        std::vector<Sample> samples;
        std::vector<Sample> farther;
        for (const Point& p : path) {
            const float t = sign * position(p);
            if (t < 0.20f*span) continue;
            const Vec v = p.getVector3fMap() - rail.at(sign*t);
            const float r = v.norm();
            if (r < 0.8f*diagonal || r > 4.5f*diagonal || v.dot(inward) <= 0.35f*r) continue;
            (r <= 3.5f*diagonal ? samples : farther).push_back({t, r, v});
        }
        // 若转角正好被压爪盖住，扩大到稍远处的连续斜臂。
        if (samples.size() < 8) samples.insert(samples.end(), farther.begin(), farther.end());
        if (samples.size() < 4) return false;
        auto median = [](std::vector<float>& x) {
            auto it = x.begin() + x.size()/2;
            std::nth_element(x.begin(), it, x.end());
            return *it;
        };
        std::vector<float> slopes, intercepts;
        for (const Sample& a : samples) for (const Sample& b : samples) {
            if (a.r-b.r < 0.8f*diagonal || a.t-b.t < 3*input.cut_distance) continue;
            const float ratio = (a.t-b.t)/(a.r-b.r);
            const float angle = 90.f + std::atan(ratio)*57.29578f;
            if (angle >= input.zigzag_angle_min && angle <= input.zigzag_angle_max)
                slopes.push_back(ratio);
        }
        if (slopes.size() < 3) return false;
        const float slope = median(slopes);
        for (const auto& a : samples) intercepts.push_back(a.t-slope*a.r);
        const float turn = median(intercepts);
        if (turn < 0.18f*span || turn > 0.44f*span) return false;
        Vec arm = Vec::Zero();
        int inliers = 0;
        for (const auto& a : samples) {
            if (std::abs(a.t-slope*a.r-turn) > 0.5f*diagonal) continue;
            arm += a.delta/a.r;
            ++inliers;
        }
        if (inliers < 4 || 2*inliers < static_cast<int>(samples.size()) || arm.norm() < 0.9f*inliers)
            return false;
        const Vec anchor = rail.at(sign*turn);
        const Vec toward = sign*slope*rail.slope + arm.normalized();
        const float angle = 180.f - std::acos(std::min(1.f, std::max(-1.f,
            sign*rail.slope.normalized().dot(toward.normalized()))))*57.29578f;
        if (angle < input.zigzag_angle_min || angle > input.zigzag_angle_max) return false;
        // 允许压爪遮住转角本身。要求两侧各有点云，不能跨越整个斜臂。
        const Support a = support(rail.at(sign*(turn - 3*diagonal)), anchor, anchor);
        const Support b = support(anchor, anchor, anchor + 2*diagonal*toward);
        if (std::max(a.worst, b.worst) > 1.6f*diagonal ||
            std::min(a.p90, b.p90) > 1.35f*diagonal) return false;
        bend.getVector3fMap() = anchor;
        bend.intensity = angle;
        return true;
    }

    // 最后一次加密重算时，压爪可能使一侧纵切片全丢，或将起弯点推到夹具上。
    // 收口横切片仍连续时，找回本侧斜臂。对侧折点仅限制搜索区间，不能代替扫描支持。
    bool recoverCapArm(Cloud& branch, int side, const pcl::PointXYZI& opposite,
                       Cloud& cap, pcl::PointXYZI& bend) {
        const Rail& rail = rails[side];
        const Rail& other = rails[1-side];
        const Vec outward = (rail.center-other.center).normalized();
        const Vec normal = axis.cross(outward).normalized();
        auto lateral = [&](const Point& p) {
            const float t = position(p);
            return outward.dot(p.getVector3fMap()-0.5f*(rail.at(t)+other.at(t)));
        };
        const float D = diagonal;
        Vec tip = Vec::Zero();
        Cloud core, band;
        for (const Point& p : cap) {
            const float x = lateral(p);
            if (std::abs(x-0.9f*D) <= 0.2f*D && position(p) >= 0.38f*span) {
                band.push_back(p);
                tip += p.getVector3fMap();
            }
            if (x < 0.9f*D && x > -1.5f*D) core.push_back(p);
        }
        if (band.size() < 3 || core.size() < 6) return false;
        tip /= float(band.size());
        for (const Point& p : band)
            if ((p.getVector3fMap()-tip).norm() > 0.65f*D) return false;
        const float t = axis.dot(tip)-mid;
        const Vec delta = tip-rail.at(t);
        const float offset = delta.norm();
        if (offset < 2*D || outward.dot(delta) > -1.5f*D) return false;

        // 斜臂向横切片逐渐转平。用实测高差构造二次曲线的中点，限制离弦偏移。
        const float rise = std::max(-D,std::min(D,normal.dot(delta)));
        const float prior = axis.dot(opposite.getVector3fMap())-mid;
        float best = std::numeric_limits<float>::max(), turn = 0;
        Vec middle = Vec::Zero();
        for (int i = -8; i <= 8; ++i) {
            const float s = prior+0.125f*i*D;
            if (s < 0.20f*span || s > 0.44f*span) continue;
            const float angle = 90.f+std::atan((t-s)/offset)*57.29578f;
            if (angle < input.zigzag_angle_min || angle > input.zigzag_angle_max) continue;
            const Vec base = rail.at(s);
            const Vec trial = 0.5f*(base+tip)+0.25f*rise*normal;
            const Support evidence = support(base,trial,tip);
            if (evidence.p90 > 0.5f*D || evidence.worst > D) continue;
            const float cost = evidence.cost()+0.10f*std::abs(s-prior);
            if (cost >= best) continue;
            best = cost;
            turn = s;
            bend.getVector3fMap() = base;
            bend.intensity = angle;
            middle = trial;
        }
        if (!turn || support(rail.at(0.20f*span),rail.at(turn),rail.at(turn)).worst > 1.6f*D)
            return false;
        Cloud kept;
        for (const Point& p : branch) if (position(p) < turn) kept.push_back(p);
        kept.push_back(xyz(middle));
        kept.push_back(xyz(tip));
        branch.swap(kept);
        cap.swap(core);
        std::cout << "Shape check: recovered cap arm=" << side << " slices=" << band.size() << std::endl;
        return true;
    }

    // 由两端独立观测出的折点限定直线区间，保留端部实测点。
    bool rebuild(Cloud& path, int side, const pcl::PointXYZI* recovered) {
        pcl::PointXYZI start, end;
        if (!estimateBend(path, side, -1, start)) return false;
        if (recovered) end = *recovered;
        else if (!estimateBend(path, side, 1, end)) return false;
        const float low = axis.dot(start.getVector3fMap()) - mid;
        const float high = axis.dot(end.getVector3fMap()) - mid;
        const Rail& rail = rails[side];
        Cloud replacement;
        for (const auto& p : path) {
            const float t = position(p);
            if (t < low - input.cut_distance || t > high + input.cut_distance) {
                replacement.push_back(p);
            } else if (t > low + input.cut_distance && t < high - input.cut_distance &&
                       (p.getVector3fMap()-rail.at(t)).norm() < 0.4f*diagonal) {
                replacement.push_back(p);
            }
        }
        replacement.push_back(xyz(start.getVector3fMap()));
        replacement.push_back(xyz(end.getVector3fMap()));
        std::sort(replacement.begin(), replacement.end(), [&](const Point& a, const Point& b) {
            return position(a) < position(b);
        });
        // 分割面靠近端部时，另一支的少数截面可能混入本侧。同一切片附近
        // 不允许向另一支跳跃，沿已确认的直线向两个端点检查。
        Cloud connected;
        for (int sign : {-1, 1}) {
            Vec prev = rail.at(0);
            float last = 0;
            for (size_t i = 0; i < replacement.size(); ++i) {
                const auto& p = replacement[sign > 0 ? i : replacement.size()-1-i];
                const float t = sign*position(p);
                if (t < 0 || (sign < 0 && t == 0)) continue;
                if ((p.getVector3fMap()-prev).norm() > diagonal + 3.f*(t-last)) {
                    ++rejected;
                    continue;
                }
                connected.push_back(p);
                prev = p.getVector3fMap();
                last = t;
            }
            if (sign < 0) std::reverse(connected.begin(), connected.end());
        }
        if (connected.size() < 4) return false;
        path.clear();
        for (const auto& p : connected) {
            if (!path.empty() && position(p)-position(path.back()) > diagonal) {
                const Vec a = path.back().getVector3fMap();
                fill(a, p.getVector3fMap(), path);
            }
            path.push_back(p);
        }
        for (const auto& bend : {start, end}) {
            anchors.push_back(bend.getVector3fMap());
            recoveredBends[side].push_back(bend);
        }
        return true;
    }

    // 一个区间的内端还在主直线上，外端已进入向内收拢的斜臂。
    // 同时使用长轴-横向、长轴-高度两种投影的位移，搜索不同折弯角对应的起弯位置。
    bool bridge(const Point& inner, const Point& outer, int side, Cloud& extra) {
        const Rail& rail = rails[side];
        const float s = position(inner), t = position(outer);
        const float gap = std::abs(t - s);
        if (gap < 2.5f * diagonal || std::abs(t) < 0.25f * span || s * t < 0) return true;
        const Vec a = inner.getVector3fMap(), b = outer.getVector3fMap();
        const Vec deviation = b - rail.at(t);
        const float offset = deviation.norm();
        if ((a - rail.at(s)).norm() > 0.55f * diagonal || offset < 0.7f * diagonal ||
            deviation.dot(rails[1 - side].at(t) - rail.at(t)) <= 0) return true;

        const Support chord = support(a, a, b);
        if (chord.p90 <= 0.5f * diagonal) return true;
        Support best = chord;
        Vec corner = a;
        // 轴向回退量 / 横高合位移约为折弯外角的余切，覆盖约 27°~63°。
        for (int i = 5; i <= 20; ++i) {
            const float retreat = offset * (0.1f * i);
            if (gap - retreat < diagonal) break;
            const Vec trial = rail.at(t - std::copysign(retreat, t - s));
            const Support candidate = support(a, trial, b);
            if (candidate.cost() < best.cost()) {
                best = candidate;
                corner = trial;
            }
        }
        if (best.p90 > 0.5f * diagonal || best.worst > diagonal ||
            best.cost() > 0.8f * chord.cost()) {
            // 原弦也远离扫描时，不允许把无依据的跨角插值当作正常路径输出。
            return chord.p90 <= 0.7f * diagonal;
        }
        fill(a, corner, extra);
        extra.push_back(xyz(corner));
        fill(corner, b, extra);
        anchors.push_back(corner);
        return true;
    }

    // 小端两支明显不齐时，只找回被小簇过滤丢掉的实测截面，不对称复制另一支。
    void recoverTip(const Cloud& path, float other_start,
                    const std::vector<Cloud::Ptr>& sections, Cloud& extra) {
        const float start = position(path.front());
        if (start - other_start < 2 * diagonal || start > -0.3f * span ||
            input.remove_plane_fit_threshold > 0) return;
        const Vec tip = path.front().getVector3fMap();
        Vec tangent = Vec::Zero();
        for (const auto& p : path) {
            const float ds = position(p) - start;
            if (ds > 1.5f * diagonal) break;
            if (ds >= 0.5f * diagonal) tangent += tip - p.getVector3fMap();
        }
        if (tangent.norm() < diagonal) return;
        tangent.normalize();
        const Vec across = (rails[0].center - rails[1].center).normalized();
        const Vec center = (rails[0].center + rails[1].center) * 0.5f;
        const float sign = across.dot(tip - center) > 0 ? 1.f : -1.f;
        std::vector<Vec> candidates;
        for (const auto& wire : sections) {
            const Point& p = wire->front();
            const Vec q = p.getVector3fMap();
            if (position(p) < other_start || position(p) > start - input.cut_distance ||
                sign * across.dot(q - center) < input.plane_seg_distance_threshold ||
                tangent.dot((q - tip).normalized()) < 0.866f) continue;
            candidates.push_back(q);
        }
        // 两个不同切片必须沿延长方向形成短簇，且整段都有扫描支撑。
        float farthest = 0;
        Vec end = tip;
        for (const Vec& q : candidates) {
            const float extension = axis.dot(tip - q);
            if (extension <= farthest || extension < diagonal) continue;
            for (const Vec& r : candidates) {
                const Vec diff = q - r;
                if (-axis.dot(diff) < input.cut_distance * 0.8f || diff.norm() > diagonal * 1.2f ||
                    diff.normalized().dot((q - tip).normalized()) < 0.866f) continue;
                const Support test = support(tip, tip, q);
                if (test.p90 < 0.5f * diagonal && test.worst < 0.75f * diagonal) {
                    farthest = extension;
                    end = q;
                }
                break;
            }
        }
        if (farthest > 0) {
            fill(tip, end, extra);
            extra.push_back(xyz(end));
            ++tips;
        }
    }

public:
    int tips = 0, rejected = 0;
    size_t corners() const { return anchors.size(); }
    bool hasRails() const { return fitted; }
    const Cloud& sparsePoints() const { return sparseEvidence; }
    const pcl::PointCloud<pcl::PointXYZI>& bends(int side) const { return recoveredBends[side]; }

    // 与 splitEndClouds 的小端 5% 保留区一致。密集截面有时一直延伸至
    // 引出线，只把越过边界的尾段截回，两侧均不向外延长。
    void trimTips(Cloud& path, const Cloud::ConstPtr& previous = {},
                  const std::vector<Cloud::Ptr>& branches = {}) {
        if (path.size() < 4) return;
        auto clip = [&]() {
            if (path.size() < 4) return;
            float limit = -0.45f*span;
            // 如果一支已明显较短，限制合并后的第二轮均值滤波继续吃掉它的
            // 末端。只向本支合并前已观测的端点回退，保留一个步距的平滑量。
            bool restored = false;
            if (dense && branches.size() == 2 &&
                (position(path.front())-position(path.back()) > diagonal ||
                 (fitted && recessedTip(path.front().getVector3fMap(), path.back().getVector3fMap(),
                                        axis, rails, diagonal)))) {
                const Vec start = path.front().getVector3fMap();
                const Vec dir = (path[3].getVector3fMap()-start).normalized();
                for (const auto& branch : branches) {
                    if (!branch || branch->empty()) continue;
                    const auto& p = position(branch->front()) < position(branch->back())
                                        ? branch->front() : branch->back();
                    const Vec delta = start-p.getVector3fMap();
                    if (delta.norm() > input.insert_dis && delta.norm() < 3*input.insert_dis &&
                        delta.normalized().dot(dir) > 0.95f) {
                        // 两次均值滤波可能把短支再吃掉两步。仅在两端已严重
                        // 失衡且回退段有实测支撑时，保留原分支的完整端点。
                        if (position(path.front())-position(path.back()) > 2*diagonal &&
                            position(p) >= limit && position(p)-position(path.back()) < 2*diagonal &&
                            support(p.getVector3fMap(),start,start).worst < 0.5f*diagonal) {
                            path.front() = p;
                            restored = true;
                        } else path.front() = xyz(p.getVector3fMap()+input.insert_dis*delta.normalized());
                        break;
                    }
                }
            }
            // 两次提取的同向端部都落在同一斜臂上时，限制因末片点数
            // 刚好过阈值而多走的距离。初次结果若已丢掉整支，则不参与。
            if (!restored && previous && previous->size() >= 4) {
                const Vec start = path.front().getVector3fMap();
                const Vec dir = (path[3].getVector3fMap()-start).normalized();
                for (int k : {0, 1}) {
                    const size_t i = k ? previous->size()-1 : 0;
                    const Vec delta = (*previous)[i].getVector3fMap()-start;
                    const Vec other = (*previous)[k ? i-3 : 3].getVector3fMap() - (*previous)[i].getVector3fMap();
                    if (delta.norm() < 1.5f*diagonal && delta.dot(dir) > 0 &&
                        delta.cross(dir).norm() < 0.4f*diagonal && dir.dot(other.normalized()) > 0.95f)
                        limit = std::max(limit, std::min(position((*previous)[i]),
                            position(path.front())+input.insert_dis*std::abs(dir.dot(axis))));
                }
            }
            size_t first = 0;
            while (first < path.size() && position(path[first]) < limit) ++first;
            if (!first || first >= path.size()/2) return;
            const Vec a = path[first-1].getVector3fMap(), b = path[first].getVector3fMap();
            const float t = (limit-position(path[first-1]))/(position(path[first])-position(path[first-1]));
            const Vec edge = a + (b-a)*t;
            path.erase(path.begin(), path.begin()+first-1);
            path.front() = xyz(edge);
            if ((b-edge).norm() < 0.25f*input.insert_dis) path.erase(path.begin()+1);
        };
        clip();
        std::reverse(path.begin(), path.end());
        clip();
        std::reverse(path.begin(), path.end());
    }

    ShapeGuard(const Input& params, Cloud::ConstPtr cloud, const Vec& direction, bool retry = false)
        : input(params), scan(cloud), axis(direction.normalized()),
          diagonal(std::hypot(params.wire_width, params.wire_length)), dense(retry) {}

    // 开口两侧在局部挨得很近，分割面漂移后可能把对侧的几个切片
    // 分到本侧。在平滑前检查相邻切片，避免异常跳跃被均值滤波掩盖。
    bool continuousTips(const std::vector<Cloud::Ptr>& paths) const {
        for (const auto& branch : paths) {
            Cloud points = *branch;
            std::sort(points.begin(), points.end(), [&](const Point& a, const Point& b) {
                return position(a) < position(b);
            });
            for (size_t i = 1; i < points.size(); ++i) {
                if (position(points[i]) - position(points.front()) > 3*diagonal) break;
                const Vec delta = points[i].getVector3fMap()-points[i-1].getVector3fMap();
                if (delta.norm() > diagonal + 3*std::abs(axis.dot(delta))) return false;
            }
        }
        return true;
    }

    bool apply(std::vector<Cloud::Ptr>& paths, const std::vector<Cloud::Ptr>& sections,
               const Cloud* candidates = nullptr, Cloud* cap = nullptr) {
        float lo = std::numeric_limits<float>::max(), hi = -lo;
        for (const auto& p : *scan) {
            const float s = axis.dot(p.getVector3fMap());
            lo = std::min(lo, s);
            hi = std::max(hi, s);
        }
        mid = (lo + hi) * 0.5f;
        span = hi - lo;
        auto fit = [&](int side) {
            const Cloud& path = *paths[side];
            return fitRail(path, axis, mid, span, diagonal, rails[side]) ||
                   (dense && fitRail(path, axis, mid, span, diagonal, rails[side], 0.30f));
        };
        if (span < 10*diagonal) return true;
        bool found[2] = {fit(0), fit(1)};
        int sparseSide = -1;
        if (dense && found[0] != found[1]) {
            const int side = found[0] ? 1 : 0;
            found[side] = fitSparseSide(*paths[side], side);
            if (found[side]) sparseSide = side;
        }
        if (!found[0] || !found[1] ||
            (rails[0].slope - rails[1].slope).norm() > 0.1f ||
            (rails[0].center - rails[1].center).norm() < 3 * diagonal) return true;
        fitted = true;

        // 压块会拖偏原始包围盒。用实际双直线间的中面重分端部截面，
        // 从原候选集取回被旧分割面排除的点，仍保留中间的隔离带。
        if (candidates && dense && (!cap || sparseSide < 0)) {
            Cloud split[2];
            for (const auto& p : *candidates) {
                const float t = position(p);
                const Vec a = rails[0].at(t), b = rails[1].at(t);
                const float side = (p.getVector3fMap()-0.5f*(a+b)).dot((a-b).normalized());
                if (std::abs(side) >= input.plane_seg_distance_threshold)
                    split[side < 0].push_back(p);
            }
            if (split[0].size() < 4 || split[1].size() < 4) return false;
            for (int i : {0,1}) paths[i]->swap(split[i]);
        }

        // 仅在实测内点夹住的直线区排除偏离轨道的截面，保留两端的真实斜臂。
        Cloud ordered[2];
        for (int side = 0; side < 2; ++side) {
            const Rail& rail = rails[side];
            auto& path = *paths[side];
            const Vec outward = (rail.center - rails[1 - side].center).normalized();
            for (const Point& p : path) {
                const float s = position(p);
                const Vec residual = p.getVector3fMap() - rail.at(s);
                bool reject = s > rail.first && s < rail.last && residual.norm() > 0.75f * diagonal;
                if (dense) {
                    // 重算保留小簇，夹具底座也可能形成连续的假截面。弯臂向内
                    // 收拢，沿高度单独跳变数倍截面尺寸的点不应参与拟合。
                    const float inward = -outward.dot(residual);
                    if ((std::abs(s) < 0.26f * span && residual.norm() > 0.48f * diagonal) ||
                        inward < -0.7f * diagonal ||
                        residual.norm() > 1.5f * diagonal + 2.2f * std::max(0.f, inward))
                        reject = true;
                }
                // 纵向和端部横向切片可能重复检测同一位置。向外突出的候选
                // 只有在同位置还存在更贴近直线的实测截面时才去掉。
                if (outward.dot(residual) > 0.4f * diagonal) {
                    for (const auto& q : path) {
                        if (std::abs(position(q) - s) < input.cut_distance &&
                            (q.getVector3fMap() - rail.at(position(q))).norm() < 0.25f * diagonal)
                            reject = true;
                    }
                }
                if (reject) ++rejected;
                else ordered[side].push_back(p);
            }
            if (ordered[side].size() < 4) return false;
            path = ordered[side];
            std::sort(ordered[side].begin(), ordered[side].end(),
                      [&](const Point& a, const Point& b) { return position(a) < position(b); });
        }
        const bool restored = sparseSide >= 0 && resliceSparseArms(ordered, sparseSide);
        if (restored) {
            for (int side : {0,1}) {
                std::sort(ordered[side].begin(), ordered[side].end(),
                          [&](const Point& a, const Point& b) { return position(a) < position(b); });
                *paths[side] = ordered[side];
            }
        }
        int repaired = -1;
        pcl::PointXYZI capBend[2];
        if (cap && sparseSide < 0) {
            const bool a = estimateBend(ordered[0],0,1,capBend[0]);
            const bool b = estimateBend(ordered[1],1,1,capBend[1]);
            if (a != b) repaired = a ? 1 : 0;
            if (a && b) {
                const float gap = axis.dot(capBend[0].getVector3fMap()-capBend[1].getVector3fMap());
                if (std::abs(gap) > diagonal) repaired = gap > 0 ? 0 : 1;
            }
            if (repaired >= 0 && !recoverCapArm(*paths[repaired],repaired,capBend[1-repaired],
                                               *cap,capBend[repaired])) return false;
        }
        for (int side = 0; side < 2; ++side) {
            const Cloud& path = ordered[side];
            Cloud extra;
            const bool rebuilt = dense && rebuild(*paths[side],side,repaired == side ? &capBend[side] : nullptr);
            if ((restored || repaired >= 0) && !rebuilt) return false;
            for (size_t i = 1; !rebuilt && i < path.size(); ++i) {
                const bool forward = position(path[i - 1]) + position(path[i]) > 0;
                if (!bridge(path[forward ? i - 1 : i], path[forward ? i : i - 1], side, extra))
                    return false;
            }
            recoverTip(path, position(ordered[1 - side].front()), sections, extra);
            if (!extra.empty()) *paths[side] += extra;
        }
        return true;
    }

    // 边界稀疏时 connectClusters 会跳过桥接，但均值滤波仍会跨缺口混入斜臂。
    // 仅对已有双直线模型、两端均接近同一直线、且扫描支持的剩余缺口补采。
    void stabilize(Cloud& path, int side) {
        if (!fitted) return;
        const Rail& rail = rails[side];
        Cloud extra;
        for (size_t i = 1; i < path.size(); ++i) {
            const float s = position(path[i - 1]), t = position(path[i]);
            if (std::abs(t - s) < 3 * diagonal || std::max(std::abs(s), std::abs(t)) < span * 0.25f)
                continue;
            const Vec a = path[i - 1].getVector3fMap(), b = path[i].getVector3fMap();
            if ((a - rail.at(s)).norm() > 0.6f * diagonal ||
                (b - rail.at(t)).norm() > 0.6f * diagonal) continue;
            const Support evidence = support(a, a, b);
            if (evidence.p90 < diagonal * 0.5f && evidence.worst < diagonal) fill(a, b, extra);
        }
        if (!extra.empty()) {
            const bool ascending = position(path.front()) < position(path.back());
            path += extra;
            std::sort(path.begin(), path.end(), [&](const Point& a, const Point& b) {
                return ascending ? position(a) < position(b) : position(a) > position(b);
            });
        }
    }

    // 成环排序可能跳过断开的点簇，平滑也可能再次切角。确认最终路径仍通过
    // 每个已验证的转角，并且中部不存在离开两条实测直线的异常绕行。
    bool validate(const Cloud& result) const {
        if (result.size() < 4) return false;
        bool reachesLow[2] = {}, reachesHigh[2] = {};
        for (const auto& p : result) {
            if (!p.getVector3fMap().allFinite()) return false;
            if (!fitted) continue;
            const float s = position(p);
            if (std::abs(s) > span * 0.2f) continue;
            bool onRail = false;
            for (int side = 0; side < 2; ++side) {
                if ((p.getVector3fMap() - rails[side].at(s)).norm() > diagonal) continue;
                onRail = true;
                if (s <= -0.1f * span) reachesLow[side] = true;
                if (s >= 0.1f * span) reachesHigh[side] = true;
            }
            if (!onRail) return false;
        }
        if (fitted && !(reachesLow[0] && reachesHigh[0] && reachesLow[1] && reachesHigh[1]))
            return false;
        for (const Vec& corner : anchors) {
            const float limit = std::hypot(0.7f * diagonal, 0.5f * input.insert_dis);
            if (std::none_of(result.begin(), result.end(), [&](const Point& p) {
                    return (p.getVector3fMap() - corner).norm() <= limit;
                })) return false;
        }
        return true;
    }
};

// 只检查开口折线的非相邻线段，不连接两个自由端。按左界排序，
// 包围区间有重叠时再检查相交，包括交点落在采样点上和重走同一段。
using OutlinePoint = Eigen::Vector2f;
static bool crossesItself(const std::vector<OutlinePoint>& path) {
    auto left = [&](size_t i) { return std::min(path[i].x(), path[i+1].x()); };
    auto side = [](const OutlinePoint& a, const OutlinePoint& b, const OutlinePoint& c) {
        return (b.x()-a.x())*(c.y()-a.y()) - (b.y()-a.y())*(c.x()-a.x());
    };
    std::vector<size_t> edges;
    for (size_t i = 0; i+1 < path.size(); ++i) edges.push_back(i);
    std::sort(edges.begin(), edges.end(), [&](size_t i, size_t j) { return left(i) < left(j); });
    for (size_t k = 0; k < edges.size(); ++k) {
        const size_t i = edges[k];
        const auto &a = path[i], &b = path[i+1];
        for (size_t l = k+1; l < edges.size(); ++l) {
            const size_t j = edges[l];
            if (left(j) > std::max(a.x(), b.x())) break;
            if (i+1 == j || j+1 == i) continue;
            const auto &c = path[j], &d = path[j+1];
            if (std::max(a.y(),b.y()) < std::min(c.y(),d.y()) ||
                std::max(c.y(),d.y()) < std::min(a.y(),b.y())) continue;
            if (side(a,b,c)*side(a,b,d) <= 0 && side(c,d,a)*side(c,d,b) <= 0) return true;
        }
    }
    return false;
}

// 图纸的有序轮廓：小端斜臂 → 直线 → 两侧收拢至大端弧顶 → 直线 → 小端斜臂。
// 只从最终路径建立坐标系。沿用已定向的长轴，不能根据首尾位置重选收口端。
// 返回首个不符合项。与手填截面、长件分类、是否找到折点和 39 点均无关。
static const char* outlineError(const Cloud& path, const Vec& axis, bool openScan) {
    if (path.empty()) return "路径为空";
    const Vec origin = path.front().getVector3fMap();
    auto pos = [&](const Point& p) { return axis.dot(p.getVector3fMap()-origin); };
    float lo = 0, hi = 0;
    size_t peak = 0;
    for (size_t i = 0; i < path.size(); ++i) {
        const float s = pos(path[i]);
        if (!std::isfinite(s)) return "路径投影无效";
        lo = std::min(lo, s);
        if (s > hi) { hi = s; peak = i; }
    }
    const float span = hi-lo, mid = (lo+hi)/2;
    if (span <= 0 || std::max(0.f, pos(path.back())) > lo+0.2f*span)
        return "两个自由端未同时落在小端，请核对收口方向";

    // 分别拟合去程和回程中间 30% 的直线。用两直线的平均方向和中心连线
    // 定义俯视面，允许整体倾斜及端部的正常三维起伏。
    Vec centers[2], slopes[2];
    for (int side : {0,1}) {
        Vec sum = Vec::Zero(), cross = Vec::Zero();
        float n = 0, sx = 0, sxx = 0;
        for (size_t i = side ? peak : 0; i < (side ? path.size() : peak); ++i) {
            const float x = pos(path[i])-mid;
            if (std::abs(x) > 0.15f*span) continue;
            const Vec v = path[i].getVector3fMap()-origin;
            sum += v; cross += x*v;
            sx += x; sxx += x*x; ++n;
        }
        if (n < 3 || sxx-sx*sx/n < n*0.0025f*span*span) return "中部缺少两条连续直线";
        slopes[side] = (cross-sum*(sx/n))/(sxx-sx*sx/n);
        centers[side] = (sum-slopes[side]*sx)/n;
    }
    const Vec forward = (slopes[0]+slopes[1]).normalized();
    const Vec delta = centers[0]-centers[1];
    const Vec lateral = delta-forward.dot(delta)*forward;
    const float width = lateral.norm();
    if (!(width > 0 && span >= 1.5f*width)) return "双直线间距与纵向跨度不符";
    if ((slopes[0]-slopes[1]).norm()*span > 0.20f*width) return "两条主干直线不平行";

    // 下列距离均以两直线间距为单位。去程在 +0.5，回程在 -0.5，
    // 所以反向输出也用同一套判据。
    const Vec center = origin + 0.5f*(centers[0]+centers[1]);
    const Vec across = lateral/width;
    std::vector<OutlinePoint> xy;
    xy.reserve(path.size());
    peak = 0;
    for (const auto& p : path) {
        const Vec v = (p.getVector3fMap()-center)/width;
        xy.emplace_back(v.dot(forward), v.dot(across));
        if (!xy.back().allFinite()) return "路径投影无效";
        if (xy.back().x() > xy[peak].x()) peak = xy.size()-1;
    }
    const float first = xy.front().y(), last = -xy.back().y();
    if (std::abs(xy.front().x()-xy.back().x()) > 0.22f ||
        std::min(first,last) < -0.05f || first+last < 0.05f)
        return "小端错位、相交或开口消失";
    // 局部扫描允许两支同时截在直线上，不能放过单支缺臂。
    const bool partial = openScan && std::min(first,last) > 0.41f;
    if (std::max(first,last) > 0.41f && !partial)
        return "小端缺少向内弯折的斜臂";
    if (crossesItself(xy)) return "投影轨迹自交";
    if (std::abs(xy[peak].y()) > 0.12f) return "收口弧顶偏离两直线中线";

    float retreat = 0, capReverse = 0, tipReverse = 0;
    for (size_t i = 0; i < xy.size(); ++i) {
        const auto& p = xy[i];
        if (std::abs(p.y()) > 0.60f) return "路径绕到双直线外侧";
        if (std::abs(p.x()) < 0.16f*span/width &&
            std::abs(p.y()-(i < peak ? 0.5f : -0.5f)) > 0.06f)
            return "中段偏离本侧直线";
        if (!i) continue;
        const auto& prev = xy[i-1];
        const float dx = p.x()-prev.x(), dy = p.y()-prev.y();
        retreat += std::max(0.f, i <= peak ? -dx : dx);
        if (p.x()+prev.x() < 0) tipReverse += std::max(0.f, -dy);
        else capReverse += std::max(0.f, dy);
    }
    if (retreat > 0.06f) return "路径沿长轴明显折返";
    if (capReverse > 0.10f || tipReverse > 0.12f) return "端部斜臂明显回绕";

    // 从每个自由端走向弧顶，插值求过指定横向位置时的纵坐标。
    // 斜臂应同时沿两个方向前进，仅查弧顶位置会放过直角或台阶形路径。
    float depth[2];
    for (int side : {0,1}) {
        const float sign = side ? -1.f : 1.f;
        const size_t start = side ? xy.size()-1 : 0;
        auto crossing = [&](float level, bool opening) {
            for (size_t i = start; i != peak;) {
                const auto& a = xy[i];
                i = side ? i-1 : i+1;
                const auto& b = xy[i];
                if ((a.x()+b.x() < 0) != opening) continue;
                const float u = sign*a.y(), v = sign*b.y();
                if (opening ? (u < level && v >= level) : (u > level && v <= level))
                    return a.x()+(b.x()-a.x())*((level-u)/(v-u));
            }
            return std::numeric_limits<float>::quiet_NaN();
        };
        if (!partial) {
            const float run = crossing(0.45f,true)-xy[start].x();
            const float rise = 0.45f-sign*xy[start].y();
            if (!(run >= 0.25f*rise && run <= 2.5f*rise)) return "小端斜臂走向异常";
        }
        const float run = crossing(0.20f,false)-crossing(0.40f,false);
        if (!(run >= 0.05f && run <= 0.50f)) return "收口斜臂走向异常";
        depth[side] = xy[peak].x()-crossing(0.25f,false);
        if (!(depth[side] >= 0.10f && depth[side] <= 0.65f)) return "收口斜臂到弧顶的距离异常";
    }
    if (std::abs(depth[0]-depth[1]) > 0.18f) return "两侧斜臂未正常收拢至弧顶";
    return nullptr;
}

// 长线包的整体检查独立于初始截面拟合。即使截面大面积丢失、fitRail 未建立，
// 也要验证有序结果中的两条直线、折弯、收口和两个自由端。
inline bool checkLongPath(const Input& input, const Output& output, const Vec& axis,
                          const Cloud::ConstPtr& scan, bool dense) {
    if (!output.point_path || output.point_path->size() != 39 || output.paths.size() != 2 ||
        !output.wire_cloud || output.wire_cloud->size() < 4 || output.zigzag_points.size() != 2 ||
        !scan || scan->size() < 3)
        return false;
    const float d = std::hypot(input.wire_width, input.wire_length);
    const Cloud& path = *output.wire_cloud;
    auto s = [&](const Point& p) { return axis.dot(p.getVector3fMap()); };
    float lo = s(path.front()), hi = lo;
    for (const auto& p : path) {
        lo = std::min(lo, s(p));
        hi = std::max(hi, s(p));
    }
    const float span = hi - lo, mid = 0.5f * (lo + hi);
    if (span < 20*d || std::max(s(path.front()), s(path.back())) > lo + 2*d) return false;
    Rail rails[2];
    for (int i = 0; i < 2; ++i) {
        if (!output.paths[i] || !output.zigzag_points[i] ||
            !fitRail(*output.paths[i], axis, mid, span, d, rails[i], 0.2f)) return false;
    }
    if ((rails[0].slope - rails[1].slope).norm() > 0.1f ||
        (rails[0].center - rails[1].center).norm() < 3*d) return false;
    // 仅要求重算复核，不按另一端镜像生成路径。
    if (!dense && (recessedTip(path.front().getVector3fMap(), path.back().getVector3fMap(), axis, rails, d) ||
                   recessedTip(path.back().getVector3fMap(), path.front().getVector3fMap(), axis, rails, d)))
        return false;
    // 折点应落在本侧直线的延长线上，每支各有一个靠近小端、一个靠近收口。
    for (int i = 0; i < 2; ++i) {
        const auto& bends = *output.zigzag_points[i];
        if (bends.size() != 2) return false;
        float first = hi, last = lo;
        for (const auto& bend : bends) {
            const Vec v = bend.getVector3fMap();
            const float t = axis.dot(v);
            if (!v.allFinite() || (v - rails[i].at(t-mid)).norm() > (dense ? 1.0f : 0.65f)*d)
                return false;
            first = std::min(first, t);
            last = std::max(last, t);
        }
        if (first > mid - 0.15f*span || last < mid + 0.15f*span ||
            first < lo + 1.5f*d || last > hi - 2*d) return false;
    }
    // 中部直线允许有短时整带缺扫。端部弯曲不能靠无观测的长弦补齐。
    pcl::KdTreeFLANN<Point> tree;
    tree.setInputCloud(scan);
    std::vector<int> indices(3);
    std::vector<float> dist(3);
    float missing = 0.f, reversal = 0.f, shoulderGap = 0.f;
    bool descending = false;
    float last = s(path.front());
    for (const auto& p : path) {
        if (!p.getVector3fMap().allFinite()) return false;
        reversal += std::max(0.f, descending ? s(p)-last : last-s(p));
        if (reversal > d) return false;
        if (s(p) >= hi) descending = true;
        last = s(p);
        const float t = s(p) - mid;
        if (tree.nearestKSearch(p, 3, indices, dist) != 3) return false;
        // 直段可以跨越短缺口，肩部的长弦却会提前切角。连续多个测站
        // 找不到半个截面对角线内的表面时，用加密扫描重新找两侧折点。
        if (!dense && input.nonstandard_section) {
            const bool shoulder = std::abs(t) > 0.21f*span && std::abs(t) < 0.40f*span;
            shoulderGap = shoulder && dist[2] > 0.25f*d*d ? shoulderGap+input.insert_dis : 0.f;
            if (shoulderGap >= std::max(2*input.insert_dis,0.65f*d)) return false;
        }
        missing = dist[2] > 0.81f*d*d ? missing + input.insert_dis : 0.f;
        if (missing > 8*d) return false;
        if (std::abs(t) < 0.21f*span) {
            if (std::min((p.getVector3fMap() - rails[0].at(t)).norm(),
                         (p.getVector3fMap() - rails[1].at(t)).norm()) > 0.55f*d) return false;
        } else if (std::abs(t) > 0.38f*span && dist[2] > 2.25f*d*d) return false;
        if (!dense && std::abs(t) < 0.38f*span && dist[2] > 0.81f*d*d) return false;
    }
    const auto& assigned = *output.point_path;
    // 39 点由多个样条段生成。即使数量正确，也必须贴合合并折线且单调前进。
    float previous = -1;
    for (const auto& p : assigned) {
        if (!p.getVector3fMap().allFinite()) return false;
        float best = std::numeric_limits<float>::max(), position = -1;
        for (size_t i = 1; i < path.size(); ++i) {
            const Vec edge = path[i].getVector3fMap()-path[i-1].getVector3fMap();
            const Vec delta = p.getVector3fMap()-path[i-1].getVector3fMap();
            if (edge.squaredNorm() < 1e-8f) return false;
            const float t = std::max(0.f, std::min(1.f, delta.dot(edge)/edge.squaredNorm()));
            const float distance = (delta-t*edge).squaredNorm();
            if (distance < best) {
                best = distance;
                position = float(i-1)+t;
            }
        }
        if (position <= previous || best > 0.01f*input.insert_dis*input.insert_dis) return false;
        previous = position;
    }
    return true;
}

} // namespace geometry

// 小端整段消失时，常规聚类和中心点去噪可能已丢弃一条稀疏斜臂。
// 回到聚类前，仅在缺失的轴向范围用两倍厚度重切，仍要求截面形状和连续性。
static bool resliceShortEnd(const Input& input, const std::vector<pcl::PointXYZ>& obb,
                            const geometry::Cloud::Ptr& scan,
                            std::vector<geometry::Cloud::Ptr>& paths,
                            std::vector<geometry::Cloud::Ptr>& sections, bool& recovered) {
    using geometry::Cloud;
    const auto axis = obb[4].getVector3fMap();
    auto project = [&](const pcl::PointXYZ& p) { return axis.dot(p.getVector3fMap()); };
    const float diagonal = std::hypot(input.wire_width, input.wire_length);
    float start[2], high = std::numeric_limits<float>::lowest();
    for (int side = 0; side < 2; ++side) {
        start[side] = std::numeric_limits<float>::max();
        for (const auto& p : *paths[side]) {
            start[side] = std::min(start[side], project(p));
            high = std::max(high, project(p));
        }
    }
    const float low = std::min(start[0], start[1]);
    const float span = high - low;
    if (span < 10 * diagonal || std::abs(start[0] - start[1]) < std::max(4 * diagonal, 0.12f * span))
        return true;

    Cloud::Ptr region(new Cloud), centers(new Cloud);
    for (const auto& p : *scan) {
        const float s = project(p);
        if (s >= low - 0.1f * span && s < std::max(start[0], start[1])) region->push_back(p);
    }
    std::vector<Cloud::Ptr> slices, wires, candidates;
    if (PlaneCutCloud(region, obb[4], obb[3], obb[8], 2 * input.cut_distance,
                      2 * input.in_cut_plane_distance, slices) != 0 || slices.empty()) return false;
    if (findOriPath(slices, input.wire_width * 1.1f, input.wire_length * 1.1f,
                    input.same_side_min_ratio, input.cluster_tolerance_find_ori,
                    input.min_cluster_size_find_ori, input.max_cluster_size_find_ori,
                    1.5f * diagonal, 4, std::numeric_limits<int>::max(), centers, wires) != 0)
        return false;
    removePointsBelowPlane(centers, input.remove_plane_distance, input.remove_plane_fit_threshold);
    if (planeSegCloud(centers, obb[3], obb[4], obb[6], input.plane_seg_distance_threshold, candidates) != 0)
        return false;
    for (int side = 0; side < 2; ++side) {
        const float limit = start[side] - input.cut_distance;
        for (const auto& p : *candidates[side]) {
            if (project(p) >= limit) continue;
            paths[side]->push_back(p);
            start[side] = std::min(start[side], project(p));
        }
    }
    if (std::abs(start[0] - start[1]) > 3 * diagonal) return false;
    sections.insert(sections.end(), wires.begin(), wires.end());
    recovered = true;
    return true;
}

void sortPath(pcl::PointCloud<pcl::PointXYZ>::Ptr cloud, std::vector<double> dir) {
  if (cloud->empty()) return;
  if (dir.size() != 3) {
    return; // 方向向量维度错误，可添加错误处理
  }

  std::sort(cloud->points.begin(), cloud->points.end(),
      [&dir](const pcl::PointXYZ& p1, const pcl::PointXYZ& p2) {
          double proj1 = p1.x * dir[0] + p1.y * dir[1] + p1.z * dir[2];
          double proj2 = p2.x * dir[0] + p2.y * dir[1] + p2.z * dir[2];
          return proj1 < proj2;
      });
}

// 将点云按平面分割为两部分
int planeSegCloud(pcl::PointCloud<pcl::PointXYZ>::Ptr cloud, 
              pcl::PointXYZ point, 
              pcl::PointXYZ vector_1, 
              pcl::PointXYZ vector_2,
              float distance_threshold,
              std::vector<pcl::PointCloud<pcl::PointXYZ>::Ptr>& result) {
    try {
        result.clear();
        
        // 创建输出点云
        pcl::PointCloud<pcl::PointXYZ>::Ptr cloud_positive (new pcl::PointCloud<pcl::PointXYZ>);
        pcl::PointCloud<pcl::PointXYZ>::Ptr cloud_negative (new pcl::PointCloud<pcl::PointXYZ>);
        
        // 计算平面法向量（通过两个向量叉乘）
        Eigen::Vector3f normal(
            vector_1.y * vector_2.z - vector_1.z * vector_2.y,
            vector_1.z * vector_2.x - vector_1.x * vector_2.z,
            vector_1.x * vector_2.y - vector_1.y * vector_2.x
        );
        
        // 归一化法向量
        normal.normalize();
        
        // 平面上的已知点
        Eigen::Vector3f plane_point(point.x, point.y, point.z);
        
        // 遍历点云并根据点到平面的距离分割
        for (const auto& p : cloud->points) {
            Eigen::Vector3f point_vector(p.x, p.y, p.z);
            
            // 计算点到平面的有符号距离（点法式方程）
            float distance = normal.dot(point_vector - plane_point);

            if(std::abs(distance) < distance_threshold)
                continue;
            
            // 根据距离符号分割点云
            if (distance >= 0) {
                cloud_positive->points.push_back(p);
            } else {
                cloud_negative->points.push_back(p);
            }
        }
        
        // 设置点云属性
        cloud_positive->width = cloud_positive->points.size();
        cloud_positive->height = 1;
        cloud_positive->is_dense = cloud->is_dense;
        
        cloud_negative->width = cloud_negative->points.size();
        cloud_negative->height = 1;
        cloud_negative->is_dense = cloud->is_dense;
        
        // 返回分割结果
        result.push_back(cloud_positive);
        result.push_back(cloud_negative);
        
        return 0; // 成功
    } catch (const std::exception &e) {
        std::cerr << "planeSegCloud error: " << e.what() << std::endl;
        return -1; // 失败
    }
}

// PCA 拟合直线：返回点集质心与主方向（最大特征值对应特征向量）
bool fitLinePCA(const std::vector<pcl::PointXYZ>& pts,
                Eigen::Vector3f& centroid, Eigen::Vector3f& direction) {
    if (pts.size() < 3) return false;

    Eigen::Vector3f c(0, 0, 0);
    for (const auto& p : pts) c += p.getVector3fMap();
    c /= static_cast<float>(pts.size());

    Eigen::Matrix3f cov = Eigen::Matrix3f::Zero();
    for (const auto& p : pts) {
        Eigen::Vector3f diff = p.getVector3fMap() - c;
        cov += diff * diff.transpose();
    }
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix3f> solver(cov);
    direction = solver.eigenvectors().col(2); // 最大特征值对应主方向
    if (direction.norm() < 1e-9f) return false;
    direction.normalize();
    centroid = c;
    return true;
}

// 求两条直线（分别过 p1、p2，方向为 d1、d2）公垂线段的中点
// 即两条直线上最近点对连线的中点；平行时用退化处理
bool commonPerpendicularMidpoint(const Eigen::Vector3f& p1, const Eigen::Vector3f& d1,
                                 const Eigen::Vector3f& p2, const Eigen::Vector3f& d2,
                                 Eigen::Vector3f& midpoint) {
    const Eigen::Vector3f w0 = p1 - p2;
    const float a = d1.dot(d1);
    const float b = d1.dot(d2);
    const float c = d2.dot(d2);
    const float d = d1.dot(w0);
    const float e = d2.dot(w0);
    const float D = a * c - b * b;

    Eigen::Vector3f foot1, foot2;
    if (std::abs(D) < 1e-9f) {
        // 两直线平行/共线：取 p2 在 L1 上的垂足与 p2 的中点作为退化解
        foot1 = p1 + (d / a) * d1;
        foot2 = p2;
    } else {
        const float s = (b * e - c * d) / D; // L1 上的参数
        const float t = (a * e - b * d) / D; // L2 上的参数
        foot1 = p1 + s * d1;
        foot2 = p2 + t * d2;
    }
    midpoint = (foot1 + foot2) * 0.5f;
    return true;
}

// 寻找折点：每路径至多 2 个（折弯程度最大的两个），可能 1 个或没有
// 规则：
//   - 折点不能靠近端点：候选索引限定在 [radius, size-radius)（距端点至少 r 个点）
//   - 两个折点不能靠太近：索引间隔必须超过 r 个点（靠近时保留曲率大的）
// 折点强度 = 折角（度）= 线包内侧角 = 180° - 转向角（由两侧主方向直线夹角估算）
// 折点位置 = 两侧主方向直线公垂线段的中点
int findZigZag(
    pcl::PointCloud<pcl::PointXYZ>::Ptr cloud,
    double radius_mm,      // 检测半径/mm（按点间距10换算半窗口 r）
    double max_bend_dist,  // 折点(公垂线中点)距折角点最大距离，超则删除该折点
    float angle_min,       // 折角下限（度），超出范围删除
    float angle_max,       // 折角上限（度），超出范围删除
    int smooth_half_window, // 折角前后分段均值滤波半窗口（0=不滤波，边界动态窗口）
    bool save_pcd,         // 是否保存弯曲度调试点云
    int idx,               // 保存序号（路径 0/1）
    pcl::PointCloud<pcl::PointXYZI>::Ptr& result) 
{
    try {
        // 初始化结果点云
        if (!result) {
            result.reset(new pcl::PointCloud<pcl::PointXYZI>);
        } else {
            result->clear();
        }
        result->width = result->size();
        result->height = 1;
        result->is_dense = true;

        // 输入有效性检查：点数不足时认为没有折点
        if (!cloud || cloud->empty()) {
            return 0;
        }

        // 半径(mm) → 半窗口(点数)：点间距固定 10mm（对应主流程插值 insert_dis=10）
        const double point_spacing = 10.0;
        const int radius = std::max(1, static_cast<int>(std::round(radius_mm / point_spacing)));
        const int min_neighbors = 2 * radius + 1;
        const int w = std::max(1, radius / 2);  // 局部极大值检测窗口

        if (cloud->size() < min_neighbors) {
            return 0; // 点数不足，无折点
        }

        // 1. 计算每个点到局部邻域拟合直线的残差距离（折弯程度）
        std::vector<float> distances(cloud->size(), 0.0f);
        for (int i = radius; i < static_cast<int>(cloud->size()) - radius; ++i) {
            // 提取局部邻域 [i-radius, i+radius]
            std::vector<Eigen::Vector3f> points;
            points.reserve(min_neighbors);
            for (int j = i - radius; j <= i + radius; ++j) {
                points.push_back(cloud->at(j).getVector3fMap());
            }

            // 计算质心
            Eigen::Vector3f centroid(0, 0, 0);
            for (const auto& p : points) centroid += p;
            centroid /= static_cast<float>(points.size());

            // 构建协方差矩阵
            Eigen::Matrix3f covariance = Eigen::Matrix3f::Zero();
            for (const auto& p : points) {
                Eigen::Vector3f diff = p - centroid;
                covariance += diff * diff.transpose();
            }

            // 特征分解，取主方向（最大特征值对应特征向量）
            Eigen::SelfAdjointEigenSolver<Eigen::Matrix3f> solver(covariance);
            Eigen::Vector3f direction = solver.eigenvectors().col(2);
            direction.normalize();

            // 计算当前点到拟合直线的距离
            Eigen::Vector3f point_vector = cloud->at(i).getVector3fMap() - centroid;
            distances[i] = (point_vector - direction * point_vector.dot(direction)).norm();
        }

        // 1.1 保存弯曲度点云（强度=残差距离，序号 idx），供调试查看每个点的弯曲程度
        if (save_pcd) {
            pcl::PointCloud<pcl::PointXYZI> curvature_cloud;
            curvature_cloud.resize(cloud->size());
            for (size_t i = 0; i < cloud->size(); ++i) {
                curvature_cloud[i].x = cloud->at(i).x;
                curvature_cloud[i].y = cloud->at(i).y;
                curvature_cloud[i].z = cloud->at(i).z;
                curvature_cloud[i].intensity = distances[i];
            }
            curvature_cloud.width = curvature_cloud.size();
            curvature_cloud.height = 1;
            curvature_cloud.is_dense = true;
            if (!curvature_cloud.empty()) {
                pcl::io::savePCDFile("out/12_bend_curvature_" + std::to_string(idx) + ".pcd", curvature_cloud);
            }
        }

        // 2. 检测局部极大值（折点候选）
        std::vector<int> candidate_indices;
        // 折点不能靠近端点：候选索引限定在 [radius, size-radius)（由 r 控制）
        for (int i = radius; i < static_cast<int>(cloud->size()) - radius; ++i) {
            if (distances[i] == 0) continue;  // 跳过无效点

            bool is_local_max = true;
            // 检查左右邻域窗口 [i-w, i+w]
            for (int j = i - w; j <= i + w; ++j) {
                if (j == i) continue;
                if (distances[j] > distances[i]) {
                    is_local_max = false;
                    break;
                }
            }
            if (is_local_max) {
                candidate_indices.push_back(i);
            }
        }

        // 3. 按折弯程度（残差距离=曲率）降序排序，曲率大的优先
        std::sort(candidate_indices.begin(), candidate_indices.end(),
            [&](int a, int b) { return distances[a] > distances[b]; });

        // 只让通过角度和距离校验的折点占用名额。高曲率的夹具噪点若被筛掉，
        // 继续检查下一候选，避免漏掉真实的第二个转角。
        const int max_bends = 2;
        std::vector<int> valid_bend_indices; // 通过筛选的折角点索引（用于折角前后分段滤波）
        pcl::PointCloud<pcl::PointXYZI>::Ptr prefilter_points(new pcl::PointCloud<pcl::PointXYZI>); // 筛选前折点（调试用）
        for (int idx0 : candidate_indices) {
            if (static_cast<int>(result->size()) >= max_bends) break;
            if (std::any_of(valid_bend_indices.begin(), valid_bend_indices.end(),
                            [&](int sel) { return std::abs(idx0 - sel) <= radius; })) continue;

            // 4. 取折点两侧（紧贴折角，仅排除折角前后各 2 个点，即排除 [idx0-2, idx0+2]：
            //    左侧 [idx0-half-2, idx0-3]，右侧 [idx0+3, idx0+half+2]）的直线段点集
            std::vector<pcl::PointXYZ> left_pts, right_pts;
            const int max_expand = 2; // 点数不足时最多向外扩张 2 次
            for (int ext = 0; ext <= max_expand && (left_pts.size() < 3u || right_pts.size() < 3u); ++ext) {
                const int half = radius * (1 + ext);
                if (left_pts.size() < 3u) {
                    left_pts.clear();
                    for (int j = idx0 - half - 2; j <= idx0 - 3; ++j) {
                        if (j >= 0 && j < static_cast<int>(cloud->size())) left_pts.push_back(cloud->at(j));
                    }
                }
                if (right_pts.size() < 3u) {
                    right_pts.clear();
                    for (int j = idx0 + 3; j <= idx0 + half + 2; ++j) {
                        if (j >= 0 && j < static_cast<int>(cloud->size())) right_pts.push_back(cloud->at(j));
                    }
                }
            }
            if (left_pts.size() < 3u || right_pts.size() < 3u) {
                continue; // 两侧点不足，跳过该候选
            }

            // 5. 分别对两侧点集拟合主方向直线
            Eigen::Vector3f c1, d1, c2, d2;
            if (!fitLinePCA(left_pts, c1, d1)) continue;
            if (!fitLinePCA(right_pts, c2, d2)) continue;

            // 定向：与路径行进方向一致（由各自点集首尾点确定），用于计算折角
            if (d1.dot(left_pts.back().getVector3fMap() - left_pts.front().getVector3fMap()) < 0) d1 = -d1;
            if (d2.dot(right_pts.back().getVector3fMap() - right_pts.front().getVector3fMap()) < 0) d2 = -d2;

            // 6. 转向角（度）= 两侧主方向直线的夹角（路径转向角）
            const float turn_angle_deg = static_cast<float>(angleBetweenVectors(
                pcl::PointXYZ(d1.x(), d1.y(), d1.z()),
                pcl::PointXYZ(d2.x(), d2.y(), d2.z())));
            // 折角（强度）= 线包内侧角 = 180° - 转向角
            const float angle_deg = 180.0f - turn_angle_deg;

            // 7. 折点位置 = 两侧直线公垂线段的中点
            Eigen::Vector3f midpoint;
            if (!commonPerpendicularMidpoint(c1, d1, c2, d2, midpoint)) continue;

            
            // 7.0 收集筛选前的折点（供调试对比阈值过滤效果；最终输出仍走下面两个阈值判断）
            pcl::PointXYZI pre_bend;
            pre_bend.x = midpoint.x();
            pre_bend.y = midpoint.y();
            pre_bend.z = midpoint.z();
            pre_bend.intensity = angle_deg;
            prefilter_points->push_back(pre_bend);

            // 7.1 筛选：公垂线中点距折角点距离超过 max_bend_dist 则删除该折点
            const float bend_dist = (midpoint - cloud->at(idx0).getVector3fMap()).norm();
            if (bend_dist > max_bend_dist) continue;
            // 7.2 筛选：折角不在 [angle_min, angle_max] 范围内则删除该折点
            if (angle_deg < angle_min || angle_deg > angle_max) continue;

            pcl::PointXYZI bend_point;
            bend_point.x = midpoint.x();
            bend_point.y = midpoint.y();
            bend_point.z = midpoint.z();
            bend_point.intensity = angle_deg; // 强度 = 折角
            result->push_back(bend_point);
            valid_bend_indices.push_back(idx0);
        }

        // 保存筛选前的折点点云（12 号族，序号 idx；输出结果仍走上面两个阈值判断）
        if (save_pcd && !prefilter_points->empty()) {
            prefilter_points->width = prefilter_points->size();
            prefilter_points->height = 1;
            prefilter_points->is_dense = true;
            pcl::io::savePCDFile("out/12_bend_points_prefilter_" + std::to_string(idx) + ".pcd", *prefilter_points);
        }

        result->width = result->size();
        result->height = 1;
        result->is_dense = true;

        // 8. 折角前后分段均值滤波：排除满足筛选条件的折角点前后各 r 窗口的点，
        //    对剩余点按连续段分别做滑动均值（半窗口 smooth_half_window，边界动态窗口），
        //    折角前后的点不混在一起滤波，折角邻域保持原样不模糊折角
        if (smooth_half_window > 0 && !valid_bend_indices.empty()) {
            const int n = static_cast<int>(cloud->size());
            std::vector<char> excluded(n, 0);
            for (int bi : valid_bend_indices) {
                for (int k = std::max(0, bi - radius); k <= std::min(n - 1, bi + radius); ++k) {
                    excluded[k] = 1;
                }
            }
            // 逐连续段滤波
            auto smooth_run = [&](int start, int end) {
                if (end - start < 1) return;
                std::vector<pcl::PointXYZ> out(end - start);
                for (int i = start; i < end; ++i) {
                    int lo = std::max(start, i - smooth_half_window);
                    int hi = std::min(end - 1, i + smooth_half_window);
                    float sx = 0, sy = 0, sz = 0;
                    int cnt = 0;
                    for (int j = lo; j <= hi; ++j) {
                        sx += cloud->at(j).x;
                        sy += cloud->at(j).y;
                        sz += cloud->at(j).z;
                        ++cnt;
                    }
                    out[i - start] = pcl::PointXYZ(sx / cnt, sy / cnt, sz / cnt);
                }
                for (int i = start; i < end; ++i) cloud->at(i) = out[i - start];
            };
            int seg_start = -1;
            for (int i = 0; i < n; ++i) {
                if (!excluded[i]) {
                    if (seg_start < 0) seg_start = i;
                } else {
                    if (seg_start >= 0) { smooth_run(seg_start, i); seg_start = -1; }
                }
            }
            if (seg_start >= 0) smooth_run(seg_start, n);
        }

        return 0; // 成功（可能 0 / 1 / 2 个折点）
    } catch (const std::exception &e) {
        std::cerr << "findZigZag error: " << e.what() << std::endl;
        if (result) result->clear();
        return -1; // 失败
    }
}

// 折点平面修正：对 paths 所有点云合并拟合一个平面（距离阈值 plane_threshold），
// 将所有折点投影到平面上，按强度修正：修正点 = 原折点 + strength * (投影垂足 - 原折点)
// （strength=0 保留原折点，strength=1 落到垂足），仅投影距离 < max_dist 时修正
// （zig_clouds 原地更新）。save_pcd 时保存修正前 12_zigzag_path_<i>.pcd 与
// 修正后 12_zigzag_path_<i>_corrected.pcd
void correctZigzagByPlane(
    const std::vector<pcl::PointCloud<pcl::PointXYZ>::Ptr>& paths,
    std::vector<pcl::PointCloud<pcl::PointXYZI>::Ptr>& zig_clouds,
    float plane_threshold,
    float max_dist,
    float strength,
    bool save_pcd) {
    if (paths.empty() || zig_clouds.empty()) {
        return;
    }

    // 合并所有路径点云用于拟合平面
    pcl::PointCloud<pcl::PointXYZ>::Ptr plane_fit_cloud(new pcl::PointCloud<pcl::PointXYZ>);
    for (const auto& path : paths) {
        if (path) *plane_fit_cloud += *path;
    }
    if (plane_fit_cloud->empty()) {
        return;
    }

    // 保存修正前折点（空点云跳过，避免 PCDWriter 抛异常）
    if (save_pcd) {
        for (int i = 0; i < zig_clouds.size(); i++) {
            if (!zig_clouds[i]->empty())
                pcl::io::savePCDFile("out/12_zigzag_path_" + std::to_string(i) + ".pcd", *zig_clouds[i]);
        }
    }

    // RANSAC 拟合平面
    pcl::ModelCoefficients::Ptr coeffs(new pcl::ModelCoefficients);
    pcl::PointIndices::Ptr inliers(new pcl::PointIndices);
    pcl::SACSegmentation<pcl::PointXYZ> seg;
    seg.setOptimizeCoefficients(true);
    seg.setModelType(pcl::SACMODEL_PLANE);
    seg.setMethodType(pcl::SAC_RANSAC);
    seg.setDistanceThreshold(plane_threshold);
    seg.setInputCloud(plane_fit_cloud);
    seg.segment(*inliers, *coeffs);

    bool plane_ok = inliers->indices.size() >= 3 && coeffs->values.size() >= 4;
    float a = 0.0f, b = 0.0f, c = 0.0f, d = 0.0f, norm = 0.0f;

    // 提取 RANSAC 内点（既用于保存调试点云，也用于 PCA 精修平面）
    pcl::PointCloud<pcl::PointXYZ>::Ptr inlier_cloud(new pcl::PointCloud<pcl::PointXYZ>);
    if (plane_ok) {
        pcl::ExtractIndices<pcl::PointXYZ> extract;
        extract.setInputCloud(plane_fit_cloud);
        extract.setIndices(inliers);
        extract.setNegative(false);
        extract.filter(*inlier_cloud);
        if (inlier_cloud->size() < 3) plane_ok = false;
    }


    // RANSAC 平面作为初始值
    if (plane_ok) {
        a = coeffs->values[0];
        b = coeffs->values[1];
        c = coeffs->values[2];
        d = coeffs->values[3];
        norm = std::sqrt(a * a + b * b + c * c);
        if (norm < 1e-6f) plane_ok = false; // 法向量无效
    }

    // PCA 精修平面方程位置：内点质心 + 协方差最小特征值对应的特征向量作为法向，
    // 平面改为过质心、法向为该法向的平面，供后续投影判断使用
    if (plane_ok) {
        Eigen::Vector3f centroid(0, 0, 0);
        for (const auto& p : inlier_cloud->points) {
            centroid += p.getVector3fMap();
        }
        centroid /= static_cast<float>(inlier_cloud->size());

        Eigen::Matrix3f cov = Eigen::Matrix3f::Zero();
        for (const auto& p : inlier_cloud->points) {
            Eigen::Vector3f diff = p.getVector3fMap() - centroid;
            cov += diff * diff.transpose();
        }
        Eigen::SelfAdjointEigenSolver<Eigen::Matrix3f> solver(cov);
        Eigen::Vector3f normal = solver.eigenvectors().col(0); // 最小特征值对应平面法向
        normal.normalize();
        if (normal.norm() > 1e-6f) {
            a = normal.x(); b = normal.y(); c = normal.z();
            d = -normal.dot(centroid); // 过质心
            norm = normal.norm();
        }
    }

    // 保存平面内点（12 号族调试点云，一条平面一个文件）
    if (save_pcd && plane_ok && !inlier_cloud->empty()) {
        pcl::io::savePCDFile("out/12_zigzag_plane_inliers.pcd", *inlier_cloud);
    }

    if (plane_ok && strength > 0.0f) {
        // 按强度修正所有折点：修正点 = 原折点 + strength * (投影垂足 - 原折点)
        // strength=0 保留原折点，strength=1 落到投影垂足；仅投影距离 < max_dist 时修正
        for (auto& zig : zig_clouds) {
            if (!zig) continue;
            for (auto& bend : zig->points) {
                const float signed_dist = (a * bend.x + b * bend.y + c * bend.z + d) / norm;
                const float px = bend.x - a / norm * signed_dist;
                const float py = bend.y - b / norm * signed_dist;
                const float pz = bend.z - c / norm * signed_dist;
                const float dist = std::sqrt((px - bend.x) * (px - bend.x) +
                                             (py - bend.y) * (py - bend.y) +
                                             (pz - bend.z) * (pz - bend.z));
                if (dist < max_dist) {
                    bend.x = bend.x + strength * (px - bend.x);
                    bend.y = bend.y + strength * (py - bend.y);
                    bend.z = bend.z + strength * (pz - bend.z);
                }
            }
        }
    }

    // 保存修正后折点（空点云跳过，避免 PCDWriter 抛异常）
    if (save_pcd) {
        for (int i = 0; i < zig_clouds.size(); i++) {
            if (!zig_clouds[i]->empty())
                pcl::io::savePCDFile("out/12_zigzag_path_" + std::to_string(i) + "_corrected.pcd", *zig_clouds[i]);
        }
    }
}

// 样条插值--等弧长
bool insert_cloud_same_dis(pcl::PointCloud<pcl::PointXYZ>::Ptr cloud, int degree, double point_distance){
    // 短支均值滤波可能让多个测站共用同一窗口。重合点的弦长参数相同，
    // 会使样条插值矩阵奇异，甚至给下一轮留下数万点的虚假长路径。
    const int n = cloud->size();
    if (n < 4 || !(point_distance > 0) || !std::isfinite(point_distance)) return false;
    double chordLength = 0;
    for (int i = 1; i < n; ++i) {
        const double ds = pcl::euclideanDistance((*cloud)[i], (*cloud)[i-1]);
        if (!(ds > 0) || !std::isfinite(ds)) return false;
        chordLength += ds;
    }

    // 构建样条控制点矩阵
    Eigen::MatrixXd points(3, n);
    for (int i = 0; i < n; ++i) {
        points.col(i) << cloud->at(i).x, cloud->at(i).y, cloud->at(i).z;
    }

    // 创建三次样条曲线
    typedef Eigen::Spline<double, 3> Spline3D;
    Spline3D spline = Eigen::SplineFitting<Spline3D>::Interpolate(points, 3);

    // 第一步：计算总弧长和累积弧长映射表
    const int num_samples = 1000;  // 采样点数（影响精度）
    std::vector<double> t_values(num_samples + 1);
    std::vector<double> arc_lengths(num_samples + 1, 0.0);
    
    Eigen::Vector3d prev_pt = spline(0.0);
    for (int i = 1; i <= num_samples; ++i) {
        const double t = static_cast<double>(i) / num_samples;
        const Eigen::Vector3d current_pt = spline(t);
        const double segment_length = (current_pt - prev_pt).norm();
        
        arc_lengths[i] = arc_lengths[i-1] + segment_length;
        t_values[i] = t;
        prev_pt = current_pt;
    }
    const double total_length = arc_lengths.back();
    if (!(total_length > 0 && total_length <= 2*chordLength) ||
        total_length / point_distance >= std::numeric_limits<int>::max()) return false;

    // 第二步：计算需要生成的等弧长点数
    const int num_points = std::max(1, static_cast<int>(total_length / point_distance));
    
    // 第三步：生成等弧长点
    pcl::PointCloud<pcl::PointXYZ>::Ptr new_cloud(new pcl::PointCloud<pcl::PointXYZ>);
    new_cloud->push_back(cloud->at(0));  // 保留起点

    for (int i = 1; i < num_points; ++i) {
        const double target_length = (total_length * i) / num_points;
        
        // 二分查找确定对应t值
        auto it = std::lower_bound(arc_lengths.begin(), arc_lengths.end(), target_length);
        const int idx = std::distance(arc_lengths.begin(), it) - 1;
        
        const double t0 = t_values[idx];
        const double t1 = t_values[idx+1];
        const double s0 = arc_lengths[idx];
        const double s1 = arc_lengths[idx+1];
        
        // 线性插值计算精确t
        const double t = t0 + (target_length - s0) * (t1 - t0) / (s1 - s0);
        
        const Eigen::Vector3d pt = spline(t);
        new_cloud->push_back(pcl::PointXYZ(pt.x(), pt.y(), pt.z()));
    }
    new_cloud->push_back(cloud->at(n-1));  // 保留终点

    // 替换原始点云
    cloud->swap(*new_cloud);
    return true;
}

bool insert_cloud_same_dis_improved(
    pcl::PointCloud<pcl::PointXYZ>::Ptr cloud, 
    int degree,
    double point_distance) {
        
    if (!(point_distance > 0) || !std::isfinite(point_distance)) return false;
    double gap_threshold = 3.0 * point_distance;
    
    // 1. 检测空缺区域
    std::vector<bool> is_gap(cloud->size(), false);
    for (size_t i = 1; i < cloud->size(); ++i) {
        double dist = std::sqrt(
            std::pow(cloud->points[i].x - cloud->points[i-1].x, 2) +
            std::pow(cloud->points[i].y - cloud->points[i-1].y, 2) +
            std::pow(cloud->points[i].z - cloud->points[i-1].z, 2));
        
        if (!std::isfinite(dist) || dist / point_distance >= std::numeric_limits<int>::max()) return false;
        if (dist > gap_threshold) {
            is_gap[i-1] = true;
            is_gap[i] = true;
        }
    }
    
    // 2. 对空缺区域进行有序插值
    pcl::PointCloud<pcl::PointXYZ>::Ptr new_cloud(new pcl::PointCloud<pcl::PointXYZ>);
    new_cloud->reserve(cloud->size() * 2);  // 预分配空间
    
    for (size_t i = 0; i < cloud->size(); ++i) {
        new_cloud->push_back(cloud->points[i]);  // 先添加当前点
        
        // 检查是否需要在当前点后插入插值点
        if (i < cloud->size() - 1 && is_gap[i]) {
            const pcl::PointXYZ& p_prev = cloud->points[i];
            const pcl::PointXYZ& p_next = cloud->points[i+1];
            
            // 计算需要插入的点数
            double gap_dist = std::sqrt(
                std::pow(p_next.x - p_prev.x, 2) +
                std::pow(p_next.y - p_prev.y, 2) +
                std::pow(p_next.z - p_prev.z, 2));
            int insert_points = std::max(1, static_cast<int>(gap_dist / point_distance));
            
            // 在两点之间插入插值点（保持顺序）
            for (int j = 1; j < insert_points; ++j) {
                double t = static_cast<double>(j) / insert_points;
                pcl::PointXYZ p;
                p.x = p_prev.x + t * (p_next.x - p_prev.x);
                p.y = p_prev.y + t * (p_next.y - p_prev.y);
                p.z = p_prev.z + t * (p_next.z - p_prev.z);
                new_cloud->push_back(p);  // 插入到两点之间
            }
        }
    }
    
    // 3. 对处理后的点云进行全局样条插值和等弧长采样
    if (!insert_cloud_same_dis(new_cloud, 3, point_distance)) return false;
    cloud->swap(*new_cloud);
    return true;
}

#ifdef WIRE_DETECTION_ENABLE_POINT_PICKER
int selectPointsFromTwoClouds(const std::vector<pcl::PointCloud<pcl::PointXYZ>::Ptr>& input_clouds,
                              std::vector<pcl::PointCloud<pcl::PointXYZ>::Ptr>& result) {
    try {
        // 检查输入有效性
        if (input_clouds.size() != 2) {
            throw std::invalid_argument("输入必须包含两个点云");
        }

        // 清空结果向量
        result.clear();

    // 创建带颜色的点云用于可视化
    pcl::PointCloud<pcl::PointXYZRGB>::Ptr colored1(new pcl::PointCloud<pcl::PointXYZRGB>);
    pcl::PointCloud<pcl::PointXYZRGB>::Ptr colored2(new pcl::PointCloud<pcl::PointXYZRGB>);
    pcl::copyPointCloud(*input_clouds[0], *colored1);
    pcl::copyPointCloud(*input_clouds[1], *colored2);

    // 为两个点云设置不同颜色（蓝色和绿色）
    for (auto& p : *colored1) { p.r = 0; p.g = 0; p.b = 255; } // 蓝色
    for (auto& p : *colored2) { p.r = 0; p.g = 255; p.b = 0; } // 绿色

    // 存储两个点云的选中索引
    std::set<int> selected1, selected2;
    // 选中点的可视化点云
    pcl::PointCloud<pcl::PointXYZRGB>::Ptr selected_vis(new pcl::PointCloud<pcl::PointXYZRGB>);

    // 创建可视化器
    pcl::visualization::PCLVisualizer::Ptr viewer(new pcl::visualization::PCLVisualizer("点云选择器"));
    viewer->setBackgroundColor(0.1, 0.1, 0.1);
    
    // 分别添加两个点云，而不是合并
    viewer->addPointCloud<pcl::PointXYZRGB>(colored1, "cloud1");
    viewer->addPointCloud<pcl::PointXYZRGB>(colored2, "cloud2");
    viewer->addPointCloud<pcl::PointXYZRGB>(selected_vis, "selected");
    
    viewer->setPointCloudRenderingProperties(pcl::visualization::PCL_VISUALIZER_POINT_SIZE, 8, "cloud1");
    viewer->setPointCloudRenderingProperties(pcl::visualization::PCL_VISUALIZER_POINT_SIZE, 8, "cloud2");
    viewer->setPointCloudRenderingProperties(pcl::visualization::PCL_VISUALIZER_POINT_SIZE, 8, "selected");
    viewer->setPointCloudRenderingProperties(pcl::visualization::PCL_VISUALIZER_COLOR, 1, 0, 0, "selected");

    // 交互状态变量
    bool shift_pressed = false;
    std::atomic<bool> exit_flag(false);

    // 点选回调函数 - 使用坐标匹配方法确定点属于哪个点云
    viewer->registerPointPickingCallback([&](const pcl::visualization::PointPickingEvent& event) {
        if (!shift_pressed) return;
        
        float x, y, z;
        event.getPoint(x, y, z);
        
        // 查找最接近的点（使用欧几里得距离）
        auto findClosestPoint = [](const pcl::PointCloud<pcl::PointXYZRGB>::Ptr& cloud, float x, float y, float z) -> int {
            int closest_idx = -1;
            float min_dist = std::numeric_limits<float>::max();
            
            for (size_t i = 0; i < cloud->size(); ++i) {
                const auto& p = cloud->points[i];
                float dist = std::sqrt(
                    (p.x - x) * (p.x - x) + 
                    (p.y - y) * (p.y - y) + 
                    (p.z - z) * (p.z - z)
                );
                
                if (dist < min_dist) {
                    min_dist = dist;
                    closest_idx = i;
                }
            }
            
            return closest_idx;
        };
        
        // 在两个点云中查找最接近的点
        int idx1 = findClosestPoint(colored1, x, y, z);
        int idx2 = findClosestPoint(colored2, x, y, z);
        
        // 确定哪个点云的点更接近
        if (idx1 >= 0 && idx2 >= 0) {
            const auto& p1 = colored1->points[idx1];
            const auto& p2 = colored2->points[idx2];
            
            float dist1 = std::sqrt(
                (p1.x - x) * (p1.x - x) + 
                (p1.y - y) * (p1.y - y) + 
                (p1.z - z) * (p1.z - z)
            );
            
            float dist2 = std::sqrt(
                (p2.x - x) * (p2.x - x) + 
                (p2.y - y) * (p2.y - y) + 
                (p2.z - z) * (p2.z - z)
            );
            
            if (dist1 < dist2) {
                // 点属于第一个点云
                if (selected1.count(idx1)) {
                    selected1.erase(idx1);
                    std::cout << "Deselected point from cloud1, index: " << idx1 << std::endl;
                } else {
                    selected1.insert(idx1);
                    std::cout << "Selected point from cloud1, index: " << idx1 << std::endl;
                }
            } else {
                // 点属于第二个点云
                if (selected2.count(idx2)) {
                    selected2.erase(idx2);
                    std::cout << "Deselected point from cloud2, index: " << idx2 << std::endl;
                } else {
                    selected2.insert(idx2);
                    std::cout << "Selected point from cloud2, index: " << idx2 << std::endl;
                }
            }
        } else if (idx1 >= 0) {
            // 点属于第一个点云
            if (selected1.count(idx1)) {
                selected1.erase(idx1);
                std::cout << "Deselected point from cloud1, index: " << idx1 << std::endl;
            } else {
                selected1.insert(idx1);
                std::cout << "Selected point from cloud1, index: " << idx1 << std::endl;
            }
        } else if (idx2 >= 0) {
            // 点属于第二个点云
            if (selected2.count(idx2)) {
                selected2.erase(idx2);
                std::cout << "Deselected point from cloud2, index: " << idx2 << std::endl;
            } else {
                selected2.insert(idx2);
                std::cout << "Selected point from cloud2, index: " << idx2 << std::endl;
            }
        }
        
        // 更新选中点的可视化
        selected_vis->clear();
        for (int i : selected1) {
            selected_vis->push_back(colored1->points[i]);
        }
        for (int i : selected2) {
            selected_vis->push_back(colored2->points[i]);
        }
        viewer->updatePointCloud(selected_vis, "selected");
    });

    // 键盘事件回调
    viewer->registerKeyboardCallback([&](const pcl::visualization::KeyboardEvent& event) {
        if ((event.getKeySym() == "Shift_L" || event.getKeySym() == "Shift_R")) {
            shift_pressed = event.keyDown();
            std::cout << "Shift " << (shift_pressed ? "pressed" : "released") << std::endl;
        }
        if (event.getKeySym() == "q" && event.keyDown()) {
            exit_flag = true;
            std::cout << "Exit requested" << std::endl;
        }
    });

    // 添加辅助信息
    viewer->addCoordinateSystem(1.0);
    viewer->addText("Blue: Path1 | Green: Path2 | Red: Selected", 10, 10, 16, 1, 1, 1, "info");
    viewer->addText("Shift+LeftClick: Select/Cancel | Q: Quit", 10, 30, 16, 1, 1, 1, "help");

    std::cout << "Point cloud selection started. Use Shift+Click to select points." << std::endl;
    
    // 主循环
    while (!viewer->wasStopped() && !exit_flag) {
        viewer->spinOnce(100);
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
        if (exit_flag) {
            viewer->close();
        }
    }

    // 构建返回结果
    pcl::PointCloud<pcl::PointXYZ>::Ptr result1(new pcl::PointCloud<pcl::PointXYZ>);
    pcl::PointCloud<pcl::PointXYZ>::Ptr result2(new pcl::PointCloud<pcl::PointXYZ>);
    
    for (int i : selected1) {
        result1->push_back(input_clouds[0]->points[i]);
    }
    for (int i : selected2) {
        result2->push_back(input_clouds[1]->points[i]);
    }

    std::cout << "Selection completed. Selected " << selected1.size() 
              << " points from cloud1 and " << selected2.size() 
              << " points from cloud2." << std::endl;
              
    // 添加到结果向量
    result.push_back(result1);
    result.push_back(result2);
    
    // 验证结果是否符合要求：每个点云各有两个点
    if (result1->size() == 2 && result2->size() == 2) {
        std::cout << "Success: selected 2 points from each cloud!" << std::endl;
        return 0; // 成功
    } else {
        std::cerr << "Warning: incomplete point selection, each cloud needs 2 points." << std::endl;
        std::cerr << "Current selection: cloud1-" << result1->size() << " points, cloud2-" << result2->size() << " points." << std::endl;
        return -1; // 失败
    }
    } catch (const std::exception &e) {
        std::cerr << "selectPointsFromTwoClouds error: " << e.what() << std::endl;
        return -1; // 失败
    }
}
#endif

int splitEndClouds(
    pcl::PointCloud<pcl::PointXYZ>::Ptr input_cloud,
    std::vector<pcl::PointXYZ>& obb_result,
    Eigen::Vector3f end_wire_direction,
    bool save_pcd,
    pcl::PointCloud<pcl::PointXYZ>::Ptr& large_end_cloud,
    pcl::PointCloud<pcl::PointXYZ>::Ptr& small_end_cloud,
    pcl::PointCloud<pcl::PointXYZ>::Ptr& largest_end_cloud) {

    try {
        // 将最长轴方向调整为与 end_wire_direction 夹角小于 90 度
        Eigen::Vector3f axis_dir(obb_result[4].x, obb_result[4].y, obb_result[4].z);
        if (axis_dir.dot(end_wire_direction) < 0) {
            axis_dir = -axis_dir;
            obb_result[4].x = axis_dir(0);
            obb_result[4].y = axis_dir(1);
            obb_result[4].z = axis_dir(2);
        }

        // 计算所有点在轴上的投影值
        Eigen::Vector3f center(obb_result[3].x, obb_result[3].y, obb_result[3].z);
        float min_proj = std::numeric_limits<float>::max();
        float max_proj = -std::numeric_limits<float>::max();
        std::vector<float> proj_values(input_cloud->size());
        for (size_t i = 0; i < input_cloud->size(); i++) {
            Eigen::Vector3f pt(input_cloud->at(i).x, input_cloud->at(i).y, input_cloud->at(i).z);
            float proj = (pt - center).dot(axis_dir);
            proj_values[i] = proj;
            min_proj = std::min(min_proj, proj);
            max_proj = std::max(max_proj, proj);
        }

        // 划分端部区域（各 15%，小端从 10% 开始）
        float range = max_proj - min_proj;
        float small_end_start = min_proj + 0.05f * range;
        float end1_threshold = min_proj + 0.15f * range;
        float end2_threshold = max_proj - 0.15f * range;

        // 大端侧 10% 的阈值（大大端）
        float largest_end_threshold = max_proj - 0.1f * range;

        pcl::PointCloud<pcl::PointXYZ>::Ptr end_cloud_neg(
            new pcl::PointCloud<pcl::PointXYZ>);
        pcl::PointCloud<pcl::PointXYZ>::Ptr end_cloud_pos(
            new pcl::PointCloud<pcl::PointXYZ>);
        pcl::PointCloud<pcl::PointXYZ>::Ptr largest_end_pos(
            new pcl::PointCloud<pcl::PointXYZ>);

        for (size_t i = 0; i < input_cloud->size(); i++) {
            if (proj_values[i] > small_end_start && proj_values[i] <= end1_threshold) {
                end_cloud_neg->push_back(input_cloud->at(i));
            } else if (proj_values[i] >= end2_threshold) {
                end_cloud_pos->push_back(input_cloud->at(i));
                // 同时提取大端侧 10% 作为大大端
                if (proj_values[i] >= largest_end_threshold) {
                    largest_end_pos->push_back(input_cloud->at(i));
                }
            }
        }

        end_cloud_neg->width = end_cloud_neg->size();
        end_cloud_neg->height = 1;
        end_cloud_neg->is_dense = true;
        end_cloud_pos->width = end_cloud_pos->size();
        end_cloud_pos->height = 1;
        end_cloud_pos->is_dense = true;
        largest_end_pos->width = largest_end_pos->size();
        largest_end_pos->height = 1;
        largest_end_pos->is_dense = true;

        // 大端/小端判定：按 endWireDirection 投影符号（不再按点数多少）。
        // 轴已在上方翻转为与 endWireDirection 夹角 <90°，因此：
        //   正投影侧（+axis 方向）= endWireDirection 指向的一端 = 大端
        //   负投影侧（-axis 方向）= 反方向一端                     = 小端
        // 大大端 = 大端侧最外侧 10%（largest_end_pos）
        large_end_cloud = end_cloud_pos;
        small_end_cloud = end_cloud_neg;
        largest_end_cloud = largest_end_pos;

        if (save_pcd) {
            if (!large_end_cloud->empty())   pcl::io::savePCDFile("out/03_large_end.pcd", *large_end_cloud);
            if (!small_end_cloud->empty())   pcl::io::savePCDFile("out/04_small_end.pcd", *small_end_cloud);
            if (!largest_end_cloud->empty()) pcl::io::savePCDFile("out/05_largest_end.pcd", *largest_end_cloud);
        }

        return 0;
    } catch (const std::exception &e) {
        std::cerr << "splitEndClouds error: " << e.what() << std::endl;
        return -1;
    }
}

int processLargestEndCloud(
    pcl::PointCloud<pcl::PointXYZ>::Ptr largest_end_cloud,
    std::vector<pcl::PointXYZ>& planeOBB,
    float cut_distance,
    float in_cut_plane_distance,
    int hw_main,
    int hw_other,
    bool save_pcd,
    pcl::PointCloud<pcl::PointXYZ>::Ptr& centroid_cloud) {

    try {
        centroid_cloud->clear();

        std::vector<pcl::PointCloud<pcl::PointXYZ>::Ptr> segClouds;
        int cut_status = PlaneCutCloud(
            largest_end_cloud,
            planeOBB[5],
            planeOBB[3],
            planeOBB[8],
            cut_distance,
            in_cut_plane_distance,
            segClouds);
        if (cut_status != 0) {
            return -1;
        }

        // 保存所有切片（调试用，序号位于 05 与 06 之间，PlaneCutCloud 只输出非空切片）
        if (save_pcd) {
            for (size_t i = 0; i < segClouds.size(); i++) {
                if (!segClouds[i]->empty())
                    pcl::io::savePCDFile("out/06_segClouds/segClouds_" + std::to_string(i) + ".pcd", *segClouds[i]);
            }
        }

        // 按宽度裁剪首尾：各舍弃 25mm（切片间距为 cut_distance，即舍弃 25/cut_distance 片）
        const size_t skip = static_cast<size_t>(std::ceil(25.0 / cut_distance));
        size_t start_idx = skip;
        size_t end_idx = segClouds.size() > skip ? segClouds.size() - skip : segClouds.size();

        for (size_t i = start_idx; i < end_idx; i++) {
            if (segClouds[i]->size() < 3) continue;

            std::vector<pcl::PointCloud<pcl::PointXYZ>::Ptr> clusters;
            int clu_status = EuclideanCluster(
                segClouds[i], 30.0f, 3, std::numeric_limits<int>::max(), clusters);
            if (clu_status != 0 || clusters.empty()) continue;

            pcl::PointCloud<pcl::PointXYZ>::Ptr largest_cluster = clusters[0];
            for (size_t j = 1; j < clusters.size(); j++) {
                if (clusters[j]->size() > largest_cluster->size()) {
                    largest_cluster = clusters[j];
                }
            }

            // 计算质心
            Eigen::Vector3f centroid(0, 0, 0);
            for (size_t k = 0; k < largest_cluster->size(); k++) {
                Eigen::Vector3f p(largest_cluster->at(k).x, largest_cluster->at(k).y, largest_cluster->at(k).z);
                centroid += p;
            }
            centroid /= largest_cluster->size();

            // 计算体积中心（包围盒中心）
            pcl::PointXYZ min_pt, max_pt;
            pcl::getMinMax3D(*largest_cluster, min_pt, max_pt);
            Eigen::Vector3f volume_center(
                (min_pt.x + max_pt.x) * 0.5f,
                (min_pt.y + max_pt.y) * 0.5f,
                (min_pt.z + max_pt.z) * 0.5f);

            // 取质心和体积中心的均值
            Eigen::Vector3f mean_center = centroid * 0.75f + volume_center * 0.25f;
            pcl::PointXYZ pt;
            pt.x = mean_center(0);
            pt.y = mean_center(1);
            pt.z = mean_center(2);
            centroid_cloud->push_back(pt);
        }

        centroid_cloud->width = centroid_cloud->size();
        centroid_cloud->height = 1;
        centroid_cloud->is_dense = true;

        // 保存滤波前的原始质心点云
        if (save_pcd && !centroid_cloud->empty()) {
            pcl::io::savePCDFile("out/06_largest_end_centroid.pcd", *centroid_cloud);
        }

        // 输出前逐轴滑动窗口均值滤波，各轴半窗口不同（0=不滤波）：
        //   planeOBB[5]（切片法向/次长轴）主导轴 → 不滤波
        //   planeOBB[4]（最长轴）主导轴          → 半窗口 hw_main（默认2）
        //   剩余轴                               → 半窗口 hw_other（默认1）
        if (centroid_cloud->size() >= 2) {
            const size_t m = centroid_cloud->size();
            auto dominant = [](float x, float y, float z) -> int {
                float ax = std::abs(x), ay = std::abs(y), az = std::abs(z);
                if (ax >= ay && ax >= az) return 0; // X
                if (ay >= ax && ay >= az) return 1; // Y
                return 2;                           // Z
            };
            const int axis5 = dominant(planeOBB[5].x, planeOBB[5].y, planeOBB[5].z);
            const int axis4 = dominant(planeOBB[4].x, planeOBB[4].y, planeOBB[4].z);
            int hw[3] = {0, 0, 0};
            hw[axis5] = 0;                       // OBB[5] 方向不滤波
            hw[axis4] = hw_main;                 // OBB[4] 方向半窗口（0=不滤波）
            for (int a = 0; a < 3; ++a) {
                if (a != axis5 && a != axis4) hw[a] = hw_other; // 剩余轴半窗口（0=不滤波）
            }

            // 逐轴滑动窗口均值滤波（窗口长度 = 2*hw+1，边界截断取实际窗口内均值）
            for (int a = 0; a < 3; ++a) {
                const int w = hw[a];
                if (w <= 0) continue; // 该轴不滤波
                std::vector<float> vals(m);
                for (size_t i = 0; i < m; ++i) {
                    const pcl::PointXYZ& p = centroid_cloud->points[i];
                    vals[i] = (a == 0) ? p.x : (a == 1) ? p.y : p.z;
                }
                std::vector<float> smoothed(m);
                for (size_t i = 0; i < m; ++i) {
                    size_t start = (i >= static_cast<size_t>(w)) ? i - w : 0;
                    size_t end   = std::min(m - 1, i + static_cast<size_t>(w));
                    float sum = 0.0f;
                    for (size_t j = start; j <= end; ++j) sum += vals[j];
                    smoothed[i] = sum / static_cast<float>(end - start + 1);
                }
                for (size_t i = 0; i < m; ++i) {
                    if (a == 0)      centroid_cloud->points[i].x = smoothed[i];
                    else if (a == 1) centroid_cloud->points[i].y = smoothed[i];
                    else             centroid_cloud->points[i].z = smoothed[i];
                }
            }
        }

        // 保存滤波后的质心点云（逐轴滑动窗口均值滤波结果）
        if (save_pcd && !centroid_cloud->empty()) {
            pcl::io::savePCDFile("out/06_largest_end_centroid_filtered.pcd", *centroid_cloud);
        }

        return 0;
    } catch (const std::exception &e) {
        std::cerr << "processLargestEndCloud error: " << e.what() << std::endl;
        return -1;
    }
}


void sortNearestCloud(pcl::PointCloud<pcl::PointXYZ>::Ptr cloud) {
    if (cloud->empty()) return;

    // 1. 计算点云中心并找到最近的起始点（无修改）
    Eigen::Vector3f centroid(0, 0, 0);
    for (size_t i = 0; i < cloud->size(); i++) {
        centroid(0) += cloud->points[i].x;
        centroid(1) += cloud->points[i].y;
        centroid(2) += cloud->points[i].z;
    }
    centroid /= cloud->size();
    pcl::PointXYZ center(centroid[0], centroid[1], centroid[2]);

    int start_idx = 0;
    float min_dist = std::numeric_limits<float>::max();
    for (int i = 0; i < cloud->size(); ++i) {
        float d = pcl::euclideanDistance(center, cloud->points[i]);
        if (d < min_dist) {
            min_dist = d;
            start_idx = i;
        }
    }
    pcl::PointXYZ start_point = cloud->points[start_idx];

    // 2. 初始化路径和剩余点（无修改）
    std::vector<pcl::PointXYZ> left_path, right_path;
    left_path.push_back(start_point);
    right_path.push_back(start_point);
    
    pcl::PointCloud<pcl::PointXYZ>::Ptr remaining(new pcl::PointCloud<pcl::PointXYZ>);
    for (int i = 0; i < cloud->size(); ++i) {
        if (i != start_idx) {
            remaining->push_back(cloud->points[i]);
        }
    }

    // 定义距离阈值
    const float DISTANCE_THRESHOLD = 220.0f;

    // 3. 向两端扩展路径（核心修改部分）
    while (!remaining->empty()) {
        // 计算左端最近点（新增：距离阈值判断）
        float min_left = std::numeric_limits<float>::max();
        int idx_left = -1;
        for (int i = 0; i < remaining->size(); ++i) {
            float d = pcl::euclideanDistance(left_path.back(), remaining->points[i]);
            // 仅记录距离<15的最近点
            if (d < min_left && d < DISTANCE_THRESHOLD) {
                min_left = d;
                idx_left = i;
            }
        }

        // 计算右端最近点（新增：距离阈值判断）
        float min_right = std::numeric_limits<float>::max();
        int idx_right = -1;
        for (int i = 0; i < remaining->size(); ++i) {
            float d = pcl::euclideanDistance(right_path.back(), remaining->points[i]);
            // 仅记录距离<15的最近点
            if (d < min_right && d < DISTANCE_THRESHOLD) {
                min_right = d;
                idx_right = i;
            }
        }

        // 选择更近的点加入对应路径（新增：无效方向处理）
        bool left_valid = (idx_left != -1);  // 左方向有有效点（距离<15）
        bool right_valid = (idx_right != -1); // 右方向有有效点（距离<15）

        if (!left_valid && !right_valid) {
            break;  // 两端都无法再延伸，删除剩余点不会使任何候选更近
        } else if (left_valid && !right_valid) {
            // 仅左方向有效，加入左路径
            left_path.push_back(remaining->points[idx_left]);
            remaining->erase(remaining->begin() + idx_left);
        } else if (!left_valid && right_valid) {
            // 仅右方向有效，加入右路径
            right_path.push_back(remaining->points[idx_right]);
            remaining->erase(remaining->begin() + idx_right);
        } else {
            // 两个方向都有效，选更近的（且都<15）
            if (min_left <= min_right) {
                left_path.push_back(remaining->points[idx_left]);
                remaining->erase(remaining->begin() + idx_left);
            } else {
                right_path.push_back(remaining->points[idx_right]);
                remaining->erase(remaining->begin() + idx_right);
            }
        }
    }

    // 4. 合并路径（无修改）
    pcl::PointCloud<pcl::PointXYZ>::Ptr sorted_cloud(new pcl::PointCloud<pcl::PointXYZ>);
    sorted_cloud->reserve(cloud->size());
    
    // 反转左路径（排除起始点）
    for (int i = left_path.size() - 1; i > 0; --i) {
        sorted_cloud->push_back(left_path[i]);
    }
    
    // 添加右路径（包含起始点）
    for (const auto& p : right_path) {
        sorted_cloud->push_back(p);
    }

    // 5. 替换原始点云（无修改）
    cloud->swap(*sorted_cloud);
}

// 折角修正：将折点附近的路径点沿折点连线线性拉向折点
// 对每个折点：取距离最近的 k 个路径点，按下式修正：corrected = p + param * (bend - p)
//   param=0 -> 保持原位；param=1 -> 落到折点；param=0.5 -> 中点
void zigzagCorrectCloud(pcl::PointCloud<pcl::PointXYZ>::Ptr merged_cloud,
                        const std::vector<pcl::PointCloud<pcl::PointXYZI>::Ptr>& zig_clouds,
                        int correct_k,
                        float correct_param) {
    if (!merged_cloud || merged_cloud->empty() || zig_clouds.empty()) {
        return;
    }
    if (correct_param <= 0.0f || correct_k <= 0) {
        return; // 修正参数 <= 0 或修正点数 <= 0 时不修正
    }

    // 建 KdTree 以便对每个折点快速查找最近的 k 个路径点
    pcl::KdTreeFLANN<pcl::PointXYZ>::Ptr kdtree(new pcl::KdTreeFLANN<pcl::PointXYZ>);
    kdtree->setInputCloud(merged_cloud);

    for (const auto& zig : zig_clouds) {
        if (!zig || zig->empty()) continue;
        for (const auto& bend : zig->points) {
            pcl::PointXYZ bend_pt(bend.x, bend.y, bend.z);

            std::vector<int> indices;
            std::vector<float> distances;
            const int found = kdtree->nearestKSearch(bend_pt, correct_k, indices, distances);

            for (int i = 0; i < found; ++i) {
                pcl::PointXYZ& p = merged_cloud->points[indices[i]];
                p.x = p.x + correct_param * (bend.x - p.x);
                p.y = p.y + correct_param * (bend.y - p.y);
                p.z = p.z + correct_param * (bend.z - p.z);
            }
        }
    }
}

/**
 * @brief 判断路径在XY平面投影的旋转方向，并按需倒序输出
 *
 * 使用鞋带公式计算闭合回路在XY平面投影的有向面积：
 *   有向面积 > 0  => 标准数学视角下为逆时针（右手定则，旋转轴指向 +Z）
 *   有向面积 < 0  => 标准数学视角下为顺时针（右手定则，旋转轴指向 -Z）
 *
 * 方向约定（与 wire_detection.h 中 is_clockwise 注释一致）：
 *   is_clockwise = 1 => 顺时针，旋转轴 +Z（对应标准逆时针，有向面积 > 0）
 *   is_clockwise = 0 => 逆时针，旋转轴 -Z（对应标准顺时针，有向面积 < 0）
 * 若路径当前方向与参数不一致，则倒序输出。
 *
 * @param cloud 有序路径点云（可近似闭合回路）
 * @param is_clockwise 期望的方向：true=顺时针(+Z)，false=逆时针(-Z)
 */
void adjustPathDirection(pcl::PointCloud<pcl::PointXYZ>::Ptr cloud, bool is_clockwise) {
    if (!cloud || cloud->size() < 3) {
        return;
    }

    // 鞋带公式：计算XY平面投影的有向面积的2倍（只关心符号）
    double signed_area_2 = 0.0;
    const size_t n = cloud->size();
    for (size_t i = 0; i < n; ++i) {
        const size_t j = (i + 1) % n; // 首尾相接形成闭合回路
        const pcl::PointXYZ& p1 = cloud->points[i];
        const pcl::PointXYZ& p2 = cloud->points[j];
        signed_area_2 += static_cast<double>(p1.x) * p2.y - static_cast<double>(p2.x) * p1.y;
    }

    // 有向面积 > 0 为标准逆时针（旋转轴+Z），< 0 为标准顺时针（旋转轴-Z）
    const bool is_ccw = (signed_area_2 > 0.0);

    // 注释约定：1=顺时针(+Z轴) 需要标准逆时针输出；0=逆时针(-Z轴) 需要标准顺时针输出
    // 实际方向与期望不一致时倒序
    if (is_clockwise && !is_ccw) {
        std::reverse(cloud->points.begin(), cloud->points.end());
    } else if (!is_clockwise && is_ccw) {
        std::reverse(cloud->points.begin(), cloud->points.end());
    }
}

/**
 * @brief 将线包路径 wire_cloud 拆分为 直线段L1、闭合段C1、直线段L2
 *
 * 思路：先用距离判断对每个点打标签（L1 / C1 / L2），再按两个遍历方向搜索分界节点，
 * 最小化分类代价，最后将有序的 wire_cloud 直接从节点处切成三段，
 * 保证三段无重叠且大致符合距离判断结果。
 *
 * 打标签规则：到 paths[0] 最近距离 < insert_dis 记为 L1；到 paths[1] 最近距离
 * < insert_dis 记为 L2；否则记为 C1。
 * 两个分界点 (split1, split2) 将标签序列划分为以下三段（反向时 L1/L2 对调）：
 *   [0..split1]   期望全为 L1
 *   (split1, split2) 期望全为 C1
 *   [split2..n-1] 期望全为 L2
 * 代价 = 三段内标签与期望不符的点数总和，取代价最小的一组分界点。
 *
 * @param wire_cloud 待拆分的线包路径点云（有序）
 * @param paths      两条直线段路径（paths[0]->L1, paths[1]->L2）
 * @param insert_dis 距离阈值（插值距离阈值）
 * @param node_offset 分界点偏移量：正数时向直线段内侧偏移（L1 末尾、L2 开头各
 *                   node_offset 个点划归到 C1），负数时向闭合段偏移
 * @param LCL_cloud  输出 [L1, C1, L2]
 */
void splitLCLCloud(pcl::PointCloud<pcl::PointXYZ>::Ptr wire_cloud,
                   const std::vector<pcl::PointCloud<pcl::PointXYZ>::Ptr>& paths,
                   float insert_dis,
                   int node_offset,
                   bool save_pcd,
                   std::vector<pcl::PointCloud<pcl::PointXYZ>::Ptr>& LCL_cloud,
                   const pcl::PointCloud<pcl::PointXYZ>* labelPath) {

    insert_dis = insert_dis * insert_dis;
    // 清空并初始化输出
    LCL_cloud.clear();
    pcl::PointCloud<pcl::PointXYZ>::Ptr L1(new pcl::PointCloud<pcl::PointXYZ>);
    pcl::PointCloud<pcl::PointXYZ>::Ptr C1(new pcl::PointCloud<pcl::PointXYZ>);
    pcl::PointCloud<pcl::PointXYZ>::Ptr L2(new pcl::PointCloud<pcl::PointXYZ>);

    if (!wire_cloud || wire_cloud->size() < 2 || paths.size() < 2 || insert_dis <= 0.0f) {
        LCL_cloud.push_back(L1);
        LCL_cloud.push_back(C1);
        LCL_cloud.push_back(L2);
        return;
    }

    // 为两条直线段路径建立 KdTree
    pcl::KdTreeFLANN<pcl::PointXYZ>::Ptr kdtree_L1(new pcl::KdTreeFLANN<pcl::PointXYZ>);
    pcl::KdTreeFLANN<pcl::PointXYZ>::Ptr kdtree_L2(new pcl::KdTreeFLANN<pcl::PointXYZ>);
    kdtree_L1->setInputCloud(paths[0]);
    kdtree_L2->setInputCloud(paths[1]);

    std::vector<int> indices(1);
    std::vector<float> distances(1);

    // 1. 为每个点打标签：0=L1, 1=C1, 2=L2
    const size_t n = wire_cloud->size();
    std::vector<int> labels(n, 1);
    for (size_t i = 0; i < n; ++i) {
        // 距离标签沿用修正前的点序，防止弧顶或转角与分支间距改变导致 C1 边界跳变。
        const auto& pt = labelPath && labelPath->size() == n ? (*labelPath)[i] : (*wire_cloud)[i];
        if (kdtree_L1->nearestKSearch(pt, 1, indices, distances) > 0 && distances[0] < insert_dis) {
            labels[i] = 0; // L1
        } else if (kdtree_L2->nearestKSearch(pt, 1, indices, distances) > 0 && distances[0] < insert_dis) {
            labels[i] = 2; // L2
        } else {
            labels[i] = 1; // C1
        }
    }

    // 保存第一步的初步分类结果（按标签分成 L1/C1/L2 三个点云）
    if (save_pcd) {
        pcl::PointCloud<pcl::PointXYZ>::Ptr label_L1(new pcl::PointCloud<pcl::PointXYZ>);
        pcl::PointCloud<pcl::PointXYZ>::Ptr label_C1(new pcl::PointCloud<pcl::PointXYZ>);
        pcl::PointCloud<pcl::PointXYZ>::Ptr label_L2(new pcl::PointCloud<pcl::PointXYZ>);
        for (size_t i = 0; i < n; ++i) {
            if (labels[i] == 0) {
                label_L1->push_back(wire_cloud->points[i]);
            } else if (labels[i] == 1) {
                label_C1->push_back(wire_cloud->points[i]);
            } else {
                label_L2->push_back(wire_cloud->points[i]);
            }
        }
        for (auto& cloud : {label_L1, label_C1, label_L2}) {
            cloud->width = cloud->size();
            cloud->height = 1;
            cloud->is_dense = true;
        }
        if (!label_L1->empty()) pcl::io::savePCDFile("out/18_splitLCL_label_L1.pcd", *label_L1);
        if (!label_C1->empty()) pcl::io::savePCDFile("out/18_splitLCL_label_C1.pcd", *label_C1);
        if (!label_L2->empty()) pcl::io::savePCDFile("out/18_splitLCL_label_L2.pcd", *label_L2);
    }

    // 2. 同时比较 0→1→2 和 2→1→0。即使收口处一个标签 1 都没有，
    // 也能由整条路径判断方向，不依赖局部 C1 前驱标签投票。
    // a、b 是前两段的右开边界。固定 b 时，三段正确匹配数为
    // (前 a 个 A 数 - 前 a 个 C1 数) + 前 b 个 C1 数 + 从 b 开始的 B 数。
    // 从左向右维护括号内的最优前缀，两个方向合计 O(n) 时间、O(1) 额外空间。
    bool reversed_order = false;
    int best_matches = -1, split1 = 0, split2 = static_cast<int>(n) - 1;
    for (const int first : {0, 2}) {
        const int last = 2 - first;
        int suffix = static_cast<int>(std::count(labels.begin(), labels.end(), last));
        int leading = 0, middle = 0, best_prefix = -1, best_a = 1;
        for (int b = 1; b < static_cast<int>(n); ++b) {
            const int label = labels[b - 1];
            leading += label == first;
            middle += label == 1;
            suffix -= label == last;
            if (b == 1 || leading - middle > best_prefix) {
                best_prefix = leading - middle;
                best_a = b;
            }
            const int matches = best_prefix + middle + suffix;
            if (matches > best_matches) {
                best_matches = matches;
                reversed_order = first == 2;
                split1 = best_a - 1;
                split2 = b;
            }
        }
    }

    // 正偏移将两端的点划入 C1。偏移若会导致空段或单点段，交给调用方报错。
    const long long left = static_cast<long long>(split1) - node_offset;
    const long long right = static_cast<long long>(split2) + node_offset;
    if (left < 1 || right > static_cast<long long>(n) - 2 || right - left < 3) return;
    split1 = static_cast<int>(left);
    split2 = static_cast<int>(right);

    // 4. 按节点切分（保持 wire_cloud 原始顺序，无重叠），并按方向映射到 L1/C1/L2
    if (!reversed_order) {
        // 正向：弧 A=[0..split1] 是 L1，弧 C=[split2..n-1] 是 L2
        for (int i = 0; i <= split1; ++i)          L1->push_back(wire_cloud->points[i]);
        for (int i = split1 + 1; i < split2; ++i)  C1->push_back(wire_cloud->points[i]);
        for (int i = split2; i < static_cast<int>(n); ++i) L2->push_back(wire_cloud->points[i]);
    } else {
        // 反向：弧 A=[0..split1] 是 L2，弧 C=[split2..n-1] 是 L1
        for (int i = 0; i <= split1; ++i)          L2->push_back(wire_cloud->points[i]);
        for (int i = split1 + 1; i < split2; ++i)  C1->push_back(wire_cloud->points[i]);
        for (int i = split2; i < static_cast<int>(n); ++i) L1->push_back(wire_cloud->points[i]);
    }

    // 设置点云属性
    for (auto& cloud : {L1, C1, L2}) {
        cloud->width = cloud->size();
        cloud->height = 1;
        cloud->is_dense = true;
    }

    LCL_cloud.push_back(L1);
    LCL_cloud.push_back(C1);
    LCL_cloud.push_back(L2);
}

} // namespace

// =====================================================================
// 点分配路径：由 wire_cloud + 折点 + C1 首尾点生成 39 点（或空）的 point_path
// =====================================================================
// 固定 N 点重采样：段内点数>=4 用三次样条等弧长重采样（同 insert_cloud_same_dis），
// 否则按折线线性均匀插值；输出包含段首尾点
void resampleSegmentUniform(
    const pcl::PointCloud<pcl::PointXYZ>::Ptr& cloud,
    int start, int end, int N,
    std::vector<pcl::PointXYZ>& out) {
    out.clear();
    const int n = end - start + 1;
    if (n <= 0 || N <= 0) return;

    // 提取段内点
    std::vector<Eigen::Vector3d> pts(n);
    for (int i = 0; i < n; ++i)
        pts[i] << cloud->at(start + i).x, cloud->at(start + i).y, cloud->at(start + i).z;

    if (n == 1) { // 单点：重复 N 份
        for (int i = 0; i < N; ++i) out.push_back(cloud->at(start));
        return;
    }

    if (n >= 4) {
        // 三次样条拟合 + 等弧长重采样
        Eigen::MatrixXd points(3, n);
        for (int i = 0; i < n; ++i) points.col(i) = pts[i];
        typedef Eigen::Spline<double, 3> Spline3D;
        Spline3D spline = Eigen::SplineFitting<Spline3D>::Interpolate(points, 3);

        const int S = 500; // 弧长积分采样数
        std::vector<double> tvals(S + 1), slens(S + 1, 0.0);
        Eigen::Vector3d prev = spline(0.0);
        for (int i = 1; i <= S; ++i) {
            double t = static_cast<double>(i) / S;
            Eigen::Vector3d cur = spline(t);
            slens[i] = slens[i - 1] + (cur - prev).norm();
            tvals[i] = t;
            prev = cur;
        }
        const double total = slens[S];
        for (int i = 0; i < N; ++i) {
            const double target = total * i / (N - 1);
            auto it = std::lower_bound(slens.begin(), slens.end(), target);
            int idx = std::max(0, static_cast<int>(std::distance(slens.begin(), it)) - 1);
            if (idx >= S) idx = S - 1;
            const double t = tvals[idx] + (target - slens[idx]) * (tvals[idx + 1] - tvals[idx])
                             / (slens[idx + 1] - slens[idx]);
            const Eigen::Vector3d p = spline(t);
            out.push_back(pcl::PointXYZ(p.x(), p.y(), p.z()));
        }
        return;
    }

    // 折线线性均匀插值
    std::vector<double> cum(n, 0.0);
    for (int i = 1; i < n; ++i) cum[i] = cum[i - 1] + (pts[i] - pts[i - 1]).norm();
    const double total = cum[n - 1];
    if (total <= 0.0) { // 全部重合：重复首点
        for (int i = 0; i < N; ++i) out.push_back(pcl::PointXYZ(pts[0].x(), pts[0].y(), pts[0].z()));
        return;
    }
    for (int i = 0; i < N; ++i) {
        const double target = total * i / (N - 1);
        if (target <= 0.0) {
            out.push_back(pcl::PointXYZ(pts[0].x(), pts[0].y(), pts[0].z()));
            continue;
        }
        if (target >= total) {
            out.push_back(pcl::PointXYZ(pts[n - 1].x(), pts[n - 1].y(), pts[n - 1].z()));
            continue;
        }
        int j = 0;
        while (j < n - 1 && cum[j + 1] < target) ++j;
        const double seg = cum[j + 1] - cum[j];
        const double u = seg > 0.0 ? (target - cum[j]) / seg : 0.0;
        const Eigen::Vector3d p = pts[j] * (1.0 - u) + pts[j + 1] * u;
        out.push_back(pcl::PointXYZ(p.x(), p.y(), p.z()));
    }
}

// 仅在 compactBranches 成功后调用。短件从已定向的终路径取角，避免长件 80 mm
// 窗口漏掉靠近自由端的转角；用原折线的弧长作坐标，短段不重复端点。
static bool compactPointPath(const Input& input, Output& out, const geometry::Vec& axis,
                             const geometry::Vec& across, float diagonal,
                             const geometry::Cloud* beforeShoulders = nullptr) {
    using namespace geometry;
    if (!out.wire_cloud || out.LCL_cloud.size() != 3 || !(diagonal > 0)) return false;
    for (const auto& part : out.LCL_cloud) if (!part || part->size() < 2) return false;
    const Cloud& path = *out.wire_cloud;
    const int n = static_cast<int>(path.size());
    if (n < 12 || (beforeShoulders && beforeShoulders->size() != path.size())) return false;
    auto at = [&](int i) -> Vec { return path[i].getVector3fMap(); };
    // 相邻转角的评分常只差不到一度。用居中前的折线确定点号，
    // 实际角度、矩形检查和 39 点的弧长分配仍用最终路径。
    const Cloud& guide = beforeShoulders ? *beforeShoulders : path;
    auto ref = [&](int i) -> Vec { return guide[i].getVector3fMap(); };
    // splitLCLCloud 保留分支编号，顺逆时针只改变首支和末支的先后。
    const int first = (at(0)-out.LCL_cloud[0]->front().getVector3fMap()).squaredNorm() < 1e-6f ? 0 : 2;
    const int c = int(out.LCL_cloud[first]->size());
    const int d = c + int(out.LCL_cloud[1]->size()) - 1;
    if (d + 1 + int(out.LCL_cloud[2-first]->size()) != n) return false;
    std::vector<float> arc(n), stations(n);
    float lo = axis.dot(ref(0)), hi = lo;
    for (int i = 1; i < n; ++i) {
        arc[i] = arc[i-1] + (at(i)-at(i-1)).norm();
        stations[i] = beforeShoulders ? stations[i-1] + (ref(i)-ref(i-1)).norm() : arc[i];
        if (!std::isfinite(arc[i]) || !(arc[i] > arc[i-1])) return false;
        lo = std::min(lo,axis.dot(ref(i))); hi = std::max(hi,axis.dot(ref(i)));
    }
    if (hi-lo < 8*diagonal) return false;

    // 两支分别在开口侧、收口侧各取一个主弯，C1 内的尖端不参与竞争。
    int corner[4] = {-1,-1,-1,-1};
    float score[4] = {180,180,180,180}, inner[4] = {}, sign[4] = {};
    const Vec normal = axis.cross(across);
    const float window = 2.5f*diagonal;
    auto angle = [](const Vec& a, const Vec& b) {
        return std::acos(std::max(-1.f,std::min(1.f,-a.dot(b))))*180.f/float(M_PI);
    };
    for (int i = 1; i+1 < n; ++i) {
        if (i >= c && i <= d) continue;
        const float s = (axis.dot(ref(i))-lo)/(hi-lo);
        if (s > 0.35f && s < 0.65f) continue;
        const int k = i < c ? (s < 0.5f ? 0 : 1) : (s < 0.5f ? 3 : 2);
        int l = i-1, r = i+1;
        while (l > 0 && stations[i]-stations[l] < window) --l;
        while (r+1 < n && stations[r]-stations[i] < window) ++r;
        if (std::min(stations[i]-stations[l],stations[r]-stations[i]) < 0.5f*window) continue;
        // 自由端转角离端子很近，局部缺扫时相邻候选角度可能只差约一度。
        // 在导引路径两端各多看一个步距来选点号。角度验收仍用原窗口。
        const int extra = (k == 0 || k == 3) ? 1 : 0;
        const Vec incoming = ref(i)-ref(std::max(0,l-extra));
        const Vec outgoing = ref(std::min(n-1,r+extra))-ref(i);
        const float candidate = angle(incoming.normalized(),outgoing.normalized());
        if (candidate < score[k]) {
            const Vec a = (at(i)-at(l)).normalized(), b = (at(r)-at(i)).normalized();
            score[k] = candidate; inner[k] = angle(a,b); corner[k] = i; sign[k] = a.cross(b).dot(normal);
        }
    }
    const int a = corner[0], b = corner[1], e = corner[2], f = corner[3];
    if (!(0 < a && a+3 < b && b < c && c < d && d < e && e+3 < f && f < n-1)) return false;
    const float tol = std::sin(input.rect_angle_tol*float(M_PI)/180.f);
    for (int k = 0; k < 4; ++k) {
        if (inner[k] < input.zigzag_angle_min || inner[k] > input.zigzag_angle_max ||
            sign[k]*sign[0] <= 0) return false;
        const Vec u = at(corner[(k+3)%4])-at(corner[k]);
        const Vec v = at(corner[(k+1)%4])-at(corner[k]);
        if (u.norm() < 3*diagonal || std::abs(u.normalized().dot(v.normalized())) > tol) return false;
    }
    if ((at(b)-at(a)).normalized().dot((at(e)-at(f)).normalized()) < 0.95f) return false;

    Cloud::Ptr points(new Cloud);
    // 左右各 6+3+6 点，C1 含首尾 9 点。b→c 不取 c，d→e 不取 d，
    // 因而相邻两个原始点之间也能得到有序、不重复的 6 个工艺点。
    auto sample = [&](int l, int r, int count, int start, int end) {
        for (int j = start; j <= end; ++j) {
            if (!j || j == count) { points->push_back(path[j ? r : l]); continue; }
            const float s = arc[l]+(arc[r]-arc[l])*j/count;
            const int i = int(std::lower_bound(arc.begin()+l+1,arc.begin()+r+1,s)-arc.begin());
            const float t = (s-arc[i-1])/(arc[i]-arc[i-1]);
            points->push_back(xyz(at(i-1)+t*(at(i)-at(i-1))));
        }
    };
    sample(0,a,5,0,5);   sample(a+1,b-1,2,0,2);  sample(b,c,6,0,5);
    sample(c,d,8,0,8);
    sample(d,e,6,1,6);   sample(e+1,f-1,2,0,2);  sample(f,n-1,5,0,5);
    for (size_t i = 1; i < points->size(); ++i)
        if (!(((*points)[i].getVector3fMap()-(*points)[i-1].getVector3fMap()).norm() > 0.01f)) return false;

    using Bends = pcl::PointCloud<pcl::PointXYZI>;
    std::vector<Bends::Ptr> bends{Bends::Ptr(new Bends),Bends::Ptr(new Bends)};
    for (int k = 0; k < 4; ++k) {
        pcl::PointXYZI bend;
        bend.getVector3fMap() = at(corner[k]);
        bend.intensity = inner[k];
        bends[k < 2 ? first/2 : 1-first/2]->push_back(bend);
    }
    out.zigzag_points.swap(bends);
    out.point_path = points;
    return true;
}


int computePointPath(
    const pcl::PointCloud<pcl::PointXYZ>::Ptr& wire_cloud,
    const std::vector<pcl::PointCloud<pcl::PointXYZI>::Ptr>& zigzag_points,
    const pcl::PointCloud<pcl::PointXYZ>::Ptr& c1_cloud, // LCL_cloud[1]
    float rect_angle_tol,                                 // 矩形判定：内角与90°偏差容差（度）
    pcl::PointCloud<pcl::PointXYZ>::Ptr& point_path,      // 输出：39 点或空
    const geometry::Cloud::ConstPtr& beforeBends) {
    try {
        // 输出初始化为空
        if (!point_path) point_path.reset(new pcl::PointCloud<pcl::PointXYZ>);
        else point_path->clear();
        point_path->width = point_path->size();
        point_path->height = 1;
        point_path->is_dense = true;

        // 前置守卫：输入不满足条件时输出空点云
        if (!wire_cloud || wire_cloud->empty()) return 0;
        if (!c1_cloud || c1_cloud->empty()) return 0;
        int n_zig = 0;
        for (const auto& z : zigzag_points) if (z) n_zig += z->size();
        if (n_zig != 4) return 0;

        // 收集 4 个折点
        std::vector<pcl::PointXYZ> corners;
        for (const auto& z : zigzag_points)
            for (const auto& p : z->points)
                corners.push_back(pcl::PointXYZ(p.x, p.y, p.z));

        // 矩形判定：4 点按质心角向排序成四边形，检查凸性（叉积同号）与 4 内角
        Eigen::Vector3f centroid(0, 0, 0);
        for (const auto& p : corners) centroid += Eigen::Vector3f(p.x, p.y, p.z);
        centroid /= 4.0f;
        std::sort(corners.begin(), corners.end(), [&centroid](const pcl::PointXYZ& a, const pcl::PointXYZ& b) {
            return std::atan2(a.y - centroid.y(), a.x - centroid.x())
                 < std::atan2(b.y - centroid.y(), b.x - centroid.x());
        });
        std::vector<float> angles(4, 0.0f);
        for (int i = 0; i < 4; ++i) {
            const pcl::PointXYZ& p0 = corners[(i + 3) % 4];
            const pcl::PointXYZ& p1 = corners[i];
            const pcl::PointXYZ& p2 = corners[(i + 1) % 4];
            Eigen::Vector2f v1(p1.x - p0.x, p1.y - p0.y); // 入边方向
            Eigen::Vector2f v2(p2.x - p1.x, p2.y - p1.y); // 出边方向
            if (v1.norm() < 1e-6f || v2.norm() < 1e-6f) return 0; // 重合点
            // 内角 = v1 反向与 v2 的夹角
            float cos_a = (-v1).dot(v2) / (v1.norm() * v2.norm());
            cos_a = std::max(-1.0f, std::min(1.0f, cos_a));
            angles[i] = std::acos(cos_a) * 180.0f / static_cast<float>(M_PI);
            // 凸性：入边与出边叉积方向一致（XY 平面投影）
            if (i > 0) {
                const pcl::PointXYZ& pp0 = corners[i - 1];
                Eigen::Vector2f e1(p1.x - pp0.x, p1.y - pp0.y);
                if (e1.x() * v2.y() - e1.y() * v2.x() <= 0.0f) return 0; // 非凸
            }
        }
        for (int i = 0; i < 4; ++i)
            if (std::abs(angles[i] - 90.0f) > rect_angle_tol) return 0; // 非矩形

        // 6 个关键序号：4 折点 + C1 首点 + C1 末点 在 wire_cloud 中的最近点
        pcl::KdTreeFLANN<pcl::PointXYZ> kdtree;
        // 折角仅作同序局部移动。用移动前的折点序号锁定分段，防止法向修正
        // 使最近点跳过一个步距，连带移动直段中点。所有坐标仍从新轨迹采样。
        kdtree.setInputCloud(beforeBends ? beforeBends : wire_cloud);
        std::vector<int> idx6;
        std::vector<int> ki(1);
        std::vector<float> kd(1);
        for (const auto& p : corners) {
            if (kdtree.nearestKSearch(p, 1, ki, kd) > 0) idx6.push_back(ki[0]);
        }
        if (beforeBends) kdtree.setInputCloud(wire_cloud);
        pcl::PointXYZ q1(c1_cloud->at(0).x, c1_cloud->at(0).y, c1_cloud->at(0).z);
        if (kdtree.nearestKSearch(q1, 1, ki, kd) > 0) idx6.push_back(ki[0]);
        pcl::PointXYZ q2(c1_cloud->at(c1_cloud->size() - 1).x,
                         c1_cloud->at(c1_cloud->size() - 1).y,
                         c1_cloud->at(c1_cloud->size() - 1).z);
        if (kdtree.nearestKSearch(q2, 1, ki, kd) > 0) idx6.push_back(ki[0]);
        if (idx6.size() != 6) return 0;

        // 升序排列并去重（重复序号向后平移，保证严格递增）
        std::sort(idx6.begin(), idx6.end());
        const int n = static_cast<int>(wire_cloud->size());
        for (int i = 1; i < 6; ++i) {
            if (idx6[i] <= idx6[i - 1]) {
                idx6[i] = idx6[i - 1] + 1;
                if (idx6[i] >= n) return 0;
            }
        }
        const int a = idx6[0], b = idx6[1], c = idx6[2], d = idx6[3], e = idx6[4], f = idx6[5];
        if (!(a < b && b < c && c < d && d < e && e < f && f < n)) return 0;

        // 组装 39 点
        pcl::PointCloud<pcl::PointXYZ>::Ptr res(new pcl::PointCloud<pcl::PointXYZ>);
        auto pushIdx = [&](int i) {
            res->push_back(wire_cloud->at(i));
        };
        auto pushSeg = [&](int s, int e_, int N) {
            std::vector<pcl::PointXYZ> seg;
            resampleSegmentUniform(wire_cloud, s, e_, N, seg);
            // 急弯处三次样条可能切出原有折线。只在偏离超过局部步距
            // 的 8% 时将该采样约束回本段，保持首尾及直线点不变。
            for (auto& p : seg) {
                float best = std::numeric_limits<float>::max(), limit = 0;
                Eigen::Vector3f nearest = p.getVector3fMap();
                for (int j = s; j < e_; ++j) {
                    const Eigen::Vector3f a = wire_cloud->at(j).getVector3fMap();
                    const Eigen::Vector3f v = wire_cloud->at(j+1).getVector3fMap()-a;
                    const float l2 = v.squaredNorm();
                    if (l2 <= 1e-8f) continue;
                    const float t = std::max(0.f,std::min(1.f,(p.getVector3fMap()-a).dot(v)/l2));
                    const Eigen::Vector3f q = a+t*v;
                    const float dist = (p.getVector3fMap()-q).squaredNorm();
                    if (dist < best) { best=dist; nearest=q; limit=0.0064f*l2; }
                }
                if (best > limit) p.getVector3fMap() = nearest;
                res->push_back(p);
            }
        };
        auto pushMid3 = [&](int lo, int hi) { // 段 lo..hi 取 lo、中点、hi 三点
            if (hi <= lo) { pushIdx(lo); pushIdx(lo); pushIdx(lo); }
            else          { pushIdx(lo); pushIdx((lo + hi) / 2); pushIdx(hi); }
        };

        pushSeg(0, a, 6);        // 第 0-5 点：wire_cloud[0..a] 重插值
        pushMid3(a + 1, b - 1);  // 第 6-8 点：a+1、中点、b-1
        pushSeg(b, c - 1, 6);    // 第 9-14 点：wire_cloud[b..c-1] 重插值
        pushSeg(c, d, 9);        // 第 15-23 点：wire_cloud[c..d] 重插值
        pushSeg(d + 1, e, 6);    // 第 24-29 点：wire_cloud[d+1..e] 重插值
        pushMid3(e + 1, f - 1);  // 第 30-32 点：e+1、中点、f-1
        pushSeg(f, n - 1, 6);    // 第 33-38 点：wire_cloud[f..末尾] 重插值

        if (res->size() != 39) { // 异常：清空返回错误
            point_path->clear();
            point_path->width = 0; point_path->height = 1; point_path->is_dense = true;
            return -1;
        }
        point_path = res;
        point_path->width = 39;
        point_path->height = 1;
        point_path->is_dense = true;
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "computePointPath error: " << e.what() << std::endl;
        return -1;
    }
}

// =====================================================================
// 错误检查：CalculatePath 失败后生成/分析 out 过程点云，返回诊断字符串（内部使用，不对外暴露）
// =====================================================================
static std::string CheckError(const Input& input) {
    if (!input.savePCD) return "\n如需检查过程点云，可开启 savePCD 后重新运行。";
    std::string diag = "\n【诊断】可检查 out/ 内的过程点云。";
    // 根据 out/ 文件夹中的过程点云输出详细检测逻辑
    diag += "\n结果自查：";

    // 解析 PCD 的 POINTS 字段（各检查块共用）
    auto count_points = [](const char* f) -> long {
        std::ifstream ifs(f);
        std::string line;
        while (std::getline(ifs, line)) {
            if (line.compare(0, 7, "POINTS ") == 0)
                return std::atol(line.c_str() + 7);
        }
        return -1;
    };

    // 检查生成点云到了哪一步：按写入顺序扫描关键文件族，定位最后生成的一步，推断失败阶段
    {
        struct Stage { const char* file; const char* desc; };
        const Stage stages[] = {
            {"out/01_voxelOutlierFilter.pcd",             "预处理/去噪（01）"},
            {"out/02_out_all.pcd",                        "聚类合并（02）"},
            {"out/03_large_end.pcd",                      "端部分割（03）"},
            {"out/06_segClouds/segClouds_0.pcd",          "大大端切片（06）"},
            {"out/07_largest_end_centroid_cloud.pcd",     "收口路径生成（07）"},
            {"out/08_segPlaneClouds/segPlaneClouds_0.pcd","主点云切片（08）"},
            {"out/09_ori_path_1.pcd",                     "找路径（09）"},
            {"out/10_ori_path_2.pcd",                     "平面过滤（10）"},
            {"out/11_path_seg_0.pcd",                     "路径分割（11）"},
            {"out/12_zigzag_path_0_corrected.pcd",        "折点检测修正（12）"},
            {"out/13_ori_wires/ori_wire_0.pcd",           "截面簇保存（13）"},
            {"out/14_distance_real_path_0.pcd",           "高度修正线宽计算（14）"},
            {"out/15_path_0.pcd",                         "高度修正完成（15）"},
            {"out/16_merged_cloud_raw.pcd",               "合并成环开始（16）"},
            {"out/16_merged_cloud_zigzag.pcd",            "折角修正完成（16）"},
            {"out/17_merged_cloud.pcd",                   "闭环生成（17）"},
            {"out/18_splitLCL_label_L1.pcd",              "LCL标签分类（18）"},
            {"out/19_LCL_cloud_0.pcd",                    "LCL分段完成（19）"},
        };
        const int n_stages = static_cast<int>(sizeof(stages) / sizeof(stages[0]));
        int last = -1; // 最后存在的文件族下标（不中断扫描：个别族可能因空点云保护而跳过）
        for (int i = 0; i < n_stages; ++i) {
            std::ifstream ifs(stages[i].file);
            if (ifs.good()) last = i;
        }
        if (last >= 0) {
            diag += "过程点云已生成至第 " + std::to_string(last + 1) + " 步：" + stages[last].desc;
            if (last + 1 < n_stages)
                diag += "，失败可能发生在后续阶段（" + std::string(stages[last + 1].desc) + " 之前）";
            else
                diag += "，全部阶段文件已生成";
            diag += "。";
        } else {
            diag += "out/ 文件夹中无过程点云（可能在最早阶段即失败）。";
        }
    }
    
    
    // 检查 18_系列文件：L1/C1/L2 标签点云都应存在，且 C1 与 L2 点数接近
    // （差值不超过两者多数的 20%）→ 提示调整 node_offset
    {
        const char* files18[3] = {"out/18_splitLCL_label_L1.pcd",
                                  "out/18_splitLCL_label_C1.pcd",
                                  "out/18_splitLCL_label_L2.pcd"};
        bool all_exist = true;
        for (const char* f : files18) {
            std::ifstream ifs(f);
            if (!ifs.good()) { all_exist = false; break; }
        }
        if (all_exist) {
            const long n_c1 = count_points(files18[1]);
            const long n_l2 = count_points(files18[2]);
            if (n_c1 > 0 && n_l2 > 0) {
                const long larger = std::max(n_c1, n_l2);
                if (std::abs(n_c1 - n_l2) <= larger * 0.2) {
                    diag += "18_系列文件正常，建议调整node_offset值尝试，向0附近调整。";
                }
            }
        }
    }

    // 检查 11_系列文件：两条原始路径点云都应存在，且点数差值不超过大数的 15%
    // （差值过大说明其中一条路径点缺失严重 → 扫描姿态/截面尺寸/干扰问题）
    {
        const char* files11[2] = {"out/11_path_seg_0.pcd",
                                  "out/11_path_seg_1.pcd"};
        bool all_exist = true;
        for (const char* f : files11) {
            std::ifstream ifs(f);
            if (!ifs.good()) { all_exist = false; break; }
        }
        if (!all_exist) {
            diag += "原始带包检测缺失过多，建议调整扫描姿态，至少扫描到带包截面两条边，检查带包截面尺寸是否填写正确，检查判别阈值，检查噪声干扰和带包点云缺失情况。";
        } else {
            const long n0 = count_points(files11[0]);
            const long n1 = count_points(files11[1]);
            if (n0 > 0 && n1 > 0) {
                const long larger = std::max(n0, n1);
                if (std::abs(n0 - n1) > larger * 0.15) {
                    diag += "原始带包检测缺失过多，建议调整扫描姿态，至少扫描到带包截面两条边，检查带包截面尺寸是否填写正确，检查判别阈值，检查噪声干扰和带包点云缺失情况。";
                }
            }
        }
    }

    return diag;
}

// 最后一轮仍失败时，由 CalculatePath 统一附加诊断信息。
static Code failWithError(const Input&, Output& output,
                          const std::string& msg, int code) {
    output.errorString = msg;
    output.error_code = code;
    return Code::ComputeError;
}


// 保留 out 中的输入、手工标注等文件，只更新本程序命名的过程和结果点云。
static void prepareOutput(bool firstPass) {
    namespace fs = boost::filesystem;
    auto clean = [](const char* dir, const std::regex& names) {
        if (fs::is_symlink(dir)) throw std::runtime_error(std::string("输出目录是符号链接：") + dir);
        fs::create_directory(dir);
        for (const auto& file : fs::directory_iterator(dir)) {
            if (std::regex_match(file.path().filename().string(), names) &&
                !fs::is_directory(file.symlink_status())) fs::remove(file.path());
        }
    };
    static const std::regex outputs(
        R"((01_voxelOutlierFilter|02_out_all|03_large_end|04_small_end|05_largest_end|)"
        R"(06_largest_end_centroid(_filtered)?|07_largest_end_centroid_cloud|09_ori_path_1|10_ori_path_2|)"
        R"(11_reslice_scan|11_path_seg_(connected_|shape_|corrected_inserted_)?[01]|12_bend_(curvature|points_prefilter)_[01]|)"
        R"(12_zigzag_(plane_inliers|path_[01](_corrected)?)|14_distance_real_path_[01]|15_path_[01]|)"
        R"(16_merged_cloud_(raw|smooth|zigzag)|17_merged_cloud|18_splitLCL_label_(C1|L1|L2)|19_LCL_cloud_[012]|)"
        R"(mian_(paths_[01]|wire_cloud|LCL_cloud_[012]|point_path))\.pcd)");
    clean("out", outputs);
    if (firstPass) clean("out", std::regex(R"(section_fit\.csv)"));
    clean("out/06_segClouds", std::regex(R"(segClouds_\d+\.pcd)"));
    clean("out/08_segPlaneClouds", std::regex(R"(segPlaneClouds_\d+\.pcd)"));
    clean("out/13_ori_wires", std::regex(R"(ori_wire_\d+\.pcd)"));
}

// 各轮共用总超时。密集重算只用于第一轮未能恢复的长线包。
static Code calculatePass(Input input, Output& output, bool dense, bool& longPart,
                          std::chrono::high_resolution_clock::time_point t0, bool moreSamples = false) {
    try {
        const geometry::Cloud::ConstPtr previous = dense ? output.wire_cloud : nullptr;
        // 固定随机种子：保证同一进程内多次调用（如 UI 连续点击运行）结果确定一致
        std::srand(0);

        
        // 开始计时
        std::cout<<"START."<<std::endl;
        auto start = std::chrono::high_resolution_clock::now();
        // 总起始时间（保持不被下方局部计时覆盖），用于节点检查式超时
        const float timeout_ms = input.timeout_ms; // 超时阈值（ms），由 Input 参数控制
        // 节点检查式超时：每个阶段节点检查总耗时，超时则中止并返回错误
        auto check_timeout = [&](const char* stage) -> bool {
            auto now = std::chrono::high_resolution_clock::now();
            if (timeout_ms > 0 && std::chrono::duration_cast<std::chrono::milliseconds>(now - t0).count() >= timeout_ms) {
                output.error_code = 200; // 200=处理超时
                output.errorString = "处理超时（>" + std::to_string((int)timeout_ms) + "ms），中止于" + std::string(stage) + "阶段。";
                return true;
            }
            return false;
        };

        // 清空output结构体内数据（防止复用同一 Output 对象时残留上次结果）
        output.paths.clear();
        output.wires.clear();
        output.wire_cloud.reset();
        output.LCL_cloud.clear();
        output.zigzag_points.clear();
        output.point_path.reset();
        output.errorString.clear();
        output.error_code = 0;
        output.processing_time = 0.0f;
        output.path_count = 0;
        // 检查输入有效性
        if (!input.cloud || input.cloud->empty() ||
            !(input.wire_width > 0 && input.wire_length > 0 && input.cut_distance > 0 &&
              input.insert_dis > 0 && input.voxel_size > 0) ||
            !std::isfinite(input.wire_width + input.wire_length + input.cut_distance +
                           input.insert_dis + input.voxel_size)) {
            output.error_code = 100; // 输入无效
            output.errorString = "点云为空，或截面尺寸、切片间距、插值间距、体素大小不是有限正数。";
            return Code::InvalidInput;
        }
        
        if (input.savePCD) prepareOutput(!dense);


        // 保留固定随机序列。无效扫描点不应进入体素、PCA 或近邻搜索。
        pcl::PointCloud<pcl::PointXYZ>::Ptr cloud(new pcl::PointCloud<pcl::PointXYZ>);
        const double ratio = moreSamples ? 0.70 : 0.35;
        cloud->reserve(static_cast<size_t>(input.cloud->size() * ratio));
        for (const auto& p : *input.cloud) {
            if (static_cast<double>(rand()) / RAND_MAX < ratio && pcl::isFinite(p))
                cloud->push_back(p);
        }
        if (cloud->size() < 3) {
            output.error_code = 100;
            output.errorString = "降采样后有效点不足，无法拟合平面。";
            return Code::InvalidInput;
        }
        auto cloud_copy = cloud->makeShared();

        // 降采样
        voxelDownsample(cloud, input.voxel_size * 3);
        
        // 平面分割
        pcl::ModelCoefficients::Ptr coefficients;
        pcl::PointIndices::Ptr inliers;
        int seg_status = seg_plane(cloud, input.plane_distance, coefficients, inliers);
        output.error_code = 101; // 进行中：平面分割
        if (seg_status != 0) {
            return failWithError(input, output, "平面分割失败：seg_plane 未找到台面平面；可以稍微增加plane_distance值", 1); // 平面分割失败
        }

        // 创建输出点云
        pcl::PointCloud<pcl::PointXYZ>::Ptr wire_cloud(new pcl::PointCloud<pcl::PointXYZ>);
        
        // 去除平面附近的点
        removePointsNearPlane(cloud_copy, coefficients, input.plane_distance, wire_cloud);
        cloud_copy.reset();

        // 运行到此处耗时
        auto end = std::chrono::high_resolution_clock::now();
        // std::cout << "平面分割耗时：" << std::chrono::duration_cast<std::chrono::milliseconds>(end - start).count() << " 毫秒" << std::endl;
        
        // 随机+体素+统计滤波组合去噪
        if(input.is_statistical_filter){
            output.error_code = 102; // 进行中：统计滤波
            // 运行到此处耗时
            start = std::chrono::high_resolution_clock::now();
            std::cout << "Start voxel statistical filter denoising..." << std::endl;
            if (dense) {
                // 跳过第二次随机删点，降低局部稀疏截面被打散的概率。
                voxelDownsample(wire_cloud, 2.f * input.voxel_size);
                statisticalOutlierFilter(wire_cloud, input.statistical_mean_k, input.statistical_std_dev_mul);
            } else {
                randomVoxelStatisticalFilter(wire_cloud, 0.2f, 0.25f, input.statistical_mean_k, input.statistical_std_dev_mul);
            }
            
            // 保存中间结果（空点云跳过，避免 PCDWriter 抛异常）
            if(input.savePCD && !wire_cloud->empty())
                pcl::io::savePCDFile("out/01_voxelOutlierFilter.pcd", *wire_cloud);
        }

        if (check_timeout("去噪")) return Code::ComputeError;


        voxelDownsample(wire_cloud, input.voxel_size);

        // 运行到此处耗时
        // end = std::chrono::high_resolution_clock::now();
        // std::cout << "体素滤波去噪耗时：" << std::chrono::duration_cast<std::chrono::milliseconds>(end - start).count() << " 毫秒" << std::endl;

        
        // 聚类分割
        std::vector<pcl::PointCloud<pcl::PointXYZ>::Ptr> planeCloudClu;
        int euclid_status = EuclideanCluster(wire_cloud, input.cluster_tolerance, 
                                            dense ? std::min(150, input.min_cluster_size) : input.min_cluster_size,
                                            std::numeric_limits<int>::max(),
                                            planeCloudClu);
        output.error_code = 103; // 进行中：欧氏聚类
        if (euclid_status != 0 || planeCloudClu.empty()) {
            return failWithError(input, output, "欧氏聚类失败：EuclideanCluster，稍微增加min_cluster_size值", 2); // 聚类失败
        }
        
        // 合并聚类结果
        pcl::PointCloud<pcl::PointXYZ>::Ptr wire_cloud_clu(new pcl::PointCloud<pcl::PointXYZ>);
        for(int i = 0; i < planeCloudClu.size(); i++){
            *wire_cloud_clu += *planeCloudClu[i];
        }

        if (check_timeout("聚类合并")) return Code::ComputeError;
        
        // 计算包围盒

        std::vector<pcl::PointXYZ> planeOBB;
        int obb_status = computOBB_eigen(cloud, planeOBB);
        output.error_code = 104; // 进行中：OBB 包围盒
        if (obb_status != 0) {
            return failWithError(input, output, "包围盒计算失败：computOBB_eigen", 3); // 包围盒计算失败
        }

        if (check_timeout("包围盒")) return Code::ComputeError;

        // 运行到此处耗时
        // end = std::chrono::high_resolution_clock::now();
        // std::cout << "计算包围盒耗时：" << std::chrono::duration_cast<std::chrono::milliseconds>(end - start).count() << " 毫秒" << std::endl;
        
        // 计算出两部分端部点云
        pcl::PointCloud<pcl::PointXYZ>::Ptr large_end_cloud(
            new pcl::PointCloud<pcl::PointXYZ>);
        pcl::PointCloud<pcl::PointXYZ>::Ptr small_end_cloud(
            new pcl::PointCloud<pcl::PointXYZ>);
        pcl::PointCloud<pcl::PointXYZ>::Ptr largest_end_cloud(
            new pcl::PointCloud<pcl::PointXYZ>);
        const geometry::Vec rawAxis = planeOBB[4].getVector3fMap();
        const geometry::Vec across = planeOBB[5].getVector3fMap();
        const auto& main = **std::max_element(planeCloudClu.begin(),planeCloudClu.end(),
            [](const geometry::Cloud::Ptr& a, const geometry::Cloud::Ptr& b){ return a->size() < b->size(); });
        // 在端部判断和夹具过滤之前统一截面。重算时锁定首轮规格，
        // 避免加密采样改变标称值。固定搜索包络与手填尺寸无关。
        if (!dense) {
            output.fit_source = input.auto_correct_section ? "manual" : "disabled";
            if (input.auto_correct_section) {
                auto evidence = geometry::measureSection(*wire_cloud_clu, rawAxis, across, 28, 28, false);
                if (!evidence.measured && planeCloudClu.size() > 1) {
                    // 独立横杆可能污染所有切片。仅在主簇覆盖全长、双侧均可测时采用。
                    const auto body = geometry::measureSection(main, rawAxis, across, 28, 28, false);
                    if (body.measured && body.span > 0.9f*evidence.span) evidence = body;
                }
                auto fit = geometry::fitStraightSection(*input.cloud,*wire_cloud_clu,rawAxis,across);
                if (input.nonstandard_section && !fit.slices && evidence.measured > 0) {
                    fit = geometry::fitStraightSection(*input.cloud,*wire_cloud_clu,rawAxis,across,&evidence);
                }
                output.fit_width = fit.width;
                output.fit_length = fit.length;
                output.fit_slices = fit.slices;
                output.fit_precise = fit.precise;
                Input calibrated = input;
                const bool matched = !input.nonstandard_section && geometry::selectSection(calibrated, evidence);
                if (matched && !fit.precise) {
                    input.wire_width = calibrated.wire_width;
                    input.wire_length = calibrated.wire_length;
                    output.fit_source = "calibrated";
                } else if (geometry::useMeasurement(input,fit)) {
                    output.fit_source = "measured";
                }
                if (input.savePCD && !fit.example.empty()) {
                    std::ofstream csv("out/section_fit.csv");
                    csv << "u,v\n";
                    for (const auto& p : fit.example) csv << p.x() << "," << p.y() << "\n";
                }
                std::cout << "Section selection: span=" << evidence.span << " q35=" << evidence.measured
                          << " q80=" << evidence.upper << " matched=" << matched << std::endl;
            }
            std::cout << "Section fit: width=" << output.fit_width << " length=" << output.fit_length
                      << " slices=" << output.fit_slices << " source=" << output.fit_source << std::endl;
            output.section_width = input.wire_width;
            output.section_length = input.wire_length;
            std::cout << "Section input: adopted=" << output.section_width << "x" << output.section_length << std::endl;
        } else {
            input.wire_width = output.section_width;
            input.wire_length = output.section_length;
        }
        bool openScan = false;
        const auto endHint = geometry::resolveEndDirection(input, *wire_cloud_clu, rawAxis, across, openScan);
        // 只在一端完全敞开时剔除独立低位细横杆；主簇须确实横跨两条直线且覆盖全长。
        if (openScan && planeCloudClu.size() > 1) {
            const geometry::Vec normal = rawAxis.cross(across);
            const float diagonal = std::hypot(input.wire_length, input.wire_width);
            auto range = [](const geometry::Cloud& pts, const geometry::Vec& dir) {
                float lo = std::numeric_limits<float>::max(), hi = -lo;
                for (const auto& p : pts) {
                    const float t = p.getVector3fMap().dot(dir);
                    lo = std::min(lo,t); hi = std::max(hi,t);
                }
                return std::make_pair(lo,hi);
            };
            const auto x = range(main, rawAxis), y = range(main, across), z = range(main, normal);
            const auto whole = range(*wire_cloud_clu, rawAxis);
            if (x.second-x.first > 0.9f*(whole.second-whole.first) && y.second-y.first > 6*diagonal) {
                wire_cloud_clu->clear();
                for (const auto& c : planeCloudClu) {
                    const auto w = range(*c, across), h = range(*c, normal);
                    if (w.second-w.first < std::min(3*diagonal, 0.2f*(y.second-y.first)) &&
                        std::max(z.first-h.second,h.first-z.second) > 2*diagonal) continue;
                    *wire_cloud_clu += *c;
                }
            }
        }
        const bool fixtures = !openScan && geometry::filterEndFixtures(planeCloudClu, *wire_cloud_clu,
            rawAxis, across, endHint, std::hypot(input.wire_width, input.wire_length));
        if (input.savePCD && !wire_cloud_clu->empty())
            pcl::io::savePCDFile("out/02_out_all.pcd", *wire_cloud_clu);
        const auto section = geometry::calibrateSection(input, *wire_cloud_clu, rawAxis, across, openScan,
            output.fit_source == "measured" || output.fit_source == "manual");
        const float diagonal = std::hypot(input.wire_length, input.wire_width);
        std::cout << "Section: measured=" << section.measured << " effective=" << input.wire_width
                  << "x" << input.wire_length << " open=" << openScan << " compact=" << section.compact << std::endl;

        int split_status = splitEndClouds(
            wire_cloud_clu, planeOBB,
            endHint, input.savePCD,
            large_end_cloud, small_end_cloud, largest_end_cloud);
        output.error_code = 105; // 进行中：端部分割
        if (split_status != 0) {
            return failWithError(input, output, "端部点云分割失败：splitEndClouds；检查endWireDirection端部指向是否正确、检查OBB计算是否正确；", 4);
        }

        if (check_timeout("端部分割")) return Code::ComputeError;

        const Eigen::Vector3f axis = planeOBB[4].getVector3fMap();
        if (!dense && input.check_long_path && axis.dot(input.endWireDirection.normalized()) > 0.75f) {
            float low = std::numeric_limits<float>::max(), high = -low;
            for (const auto& p : *wire_cloud) {
                const float pos = axis.dot(p.getVector3fMap());
                low = std::min(low, pos);
                high = std::max(high, pos);
            }
            // 截去一端的短件只能给出实测路径，无完整四角可用于分配。
            const bool partial = openScan && section.measured > 0 && section.span < 40*section.measured;
            // 包带外形会稍大于可见对角，避免实测尺寸增大后跳过长件检查和加密复核。
            const bool measured = output.fit_source == "measured" && input.nonstandard_section;
            const float checkScale = measured && section.measured > 0 ?
                std::min(diagonal,std::max(0.92f*diagonal,section.measured)) : diagonal;
            longPart = !partial && high - low >= 28 * checkScale;
        }

        // 运行到此处耗时
        // end = std::chrono::high_resolution_clock::now();
        // std::cout << "计算端部点云耗时：" << std::chrono::duration_cast<std::chrono::milliseconds>(end - start).count() << " 毫秒" << std::endl;

        // 切片点云-纵向
        std::vector<pcl::PointCloud<pcl::PointXYZ>::Ptr> segPlaneClouds;
        int plane_cut_status = PlaneCutCloud(wire_cloud_clu, planeOBB[4], planeOBB[3], planeOBB[8], input.cut_distance, input.in_cut_plane_distance, segPlaneClouds);
        output.error_code = 106; // 进行中：纵向切片
        if (plane_cut_status != 0) {
            return failWithError(input, output, "纵向切片失败：PlaneCutCloud，in_cut_plane_distance不能过小", 5); // 切片点云失败
        }

        // 切片点云-大端-横向
        plane_cut_status = PlaneCutCloud(large_end_cloud, planeOBB[5], planeOBB[3], planeOBB[8], input.cut_distance, input.in_cut_plane_distance, segPlaneClouds);
        output.error_code = 107; // 进行中：大端切片
        if (plane_cut_status != 0) {
            return failWithError(input, output, "大端切片失败：PlaneCutCloud，in_cut_plane_distance不能过小", 6); // 切片点云失败
        }

        plane_cut_status = PlaneCutCloud(small_end_cloud, planeOBB[5], planeOBB[3], planeOBB[8], input.cut_distance, input.in_cut_plane_distance, segPlaneClouds);
        output.error_code = 108; // 进行中：小端切片
        if (plane_cut_status != 0) {
            return failWithError(input, output, "小端切片失败：PlaneCutCloud，in_cut_plane_distance不能过小", 7); // 切片点云失败
        }

        if (check_timeout("切片")) return Code::ComputeError;

        // 运行到此处耗时
        // end = std::chrono::high_resolution_clock::now();
        // std::cout << "切片点云-纵向耗时：" << std::chrono::duration_cast<std::chrono::milliseconds>(end - start).count() << " 毫秒" << std::endl;

        
        // 处理最大端点云
        pcl::PointCloud<pcl::PointXYZ>::Ptr largest_end_centroid_cloud(
            new pcl::PointCloud<pcl::PointXYZ>);
        int largest_status = processLargestEndCloud(
            largest_end_cloud, planeOBB,
            input.cut_distance * 0.5, input.in_cut_plane_distance * 3.75,
            input.largest_end_filter_hw_main, input.largest_end_filter_hw_other,
            input.savePCD,
            largest_end_centroid_cloud); 
        output.error_code = 109; // 进行中：大大端收口路径
        if (largest_status != 0) {
            return failWithError(input, output, "大大端收口路径生成失败：processLargestEndCloud；检查largest_end_cloud宽度，若宽度太小", 8);
        }

        if (check_timeout("收口路径")) return Code::ComputeError;

        // 保存切片结果
        if(input.savePCD && !largest_end_centroid_cloud->empty())
            pcl::io::savePCDFile("out/07_largest_end_centroid_cloud.pcd", *largest_end_centroid_cloud);


        // 保存切片结果（切片数量较多，统一放入带序号的子文件夹）
        if(input.savePCD){
            for(int i = 0; i < segPlaneClouds.size(); i++){
                if (!segPlaneClouds[i]->empty())
                    pcl::io::savePCDFile("out/08_segPlaneClouds/segPlaneClouds_"+ std::to_string(i) +".pcd", *segPlaneClouds[i]);
            }
        }

        // end = std::chrono::high_resolution_clock::now();
        // std::cout << "切片点云-耗时：" << std::chrono::duration_cast<std::chrono::milliseconds>(end - start).count() << " 毫秒" << std::endl;

        
        // 依次处理每一个切片-纵向
        pcl::PointCloud<pcl::PointXYZ>::Ptr path_cloud_clu(new pcl::PointCloud<pcl::PointXYZ>);
        std::vector<pcl::PointCloud<pcl::PointXYZ>::Ptr> ori_wire;
        int find_path_status = findOriPath(segPlaneClouds,
                                           input.wire_width * 1.1,
                                           input.wire_length * 1.1,
                                           input.same_side_min_ratio,
                                           input.cluster_tolerance_find_ori,
                                           input.min_cluster_size_find_ori,
                                           input.max_cluster_size_find_ori,
                                           30.0f,
                                           6,
                                           std::numeric_limits<int>::max(),
                                           path_cloud_clu,
                                           ori_wire,
                                           output.fit_source == "measured" && output.fit_precise);
        output.error_code = 110; // 进行中：找路径
        if (find_path_status != 0) {
            return failWithError(input, output, "寻找路径失败：findOriPath，检查segPlaneClouds是否为空；检查wire_width、wire_length是否对应实际工件尺寸；如果正确，减小same_side_min_ratio，调宽min_cluster_size_find_ori、max_cluster_size_find_ori；减小cluster_tolerance_find_ori", 9); // 寻找路径失败
        }

        if (check_timeout("找路径")) return Code::ComputeError;

        // end = std::chrono::high_resolution_clock::now();
        // std::cout << "找路径-耗时：" << std::chrono::duration_cast<std::chrono::milliseconds>(end - start).count() << " 毫秒" << std::endl;

        
        // 保存检测到的线包结果
        output.wires = ori_wire;
        
        // 保存去噪路径
        if(input.savePCD && !path_cloud_clu->empty())
            pcl::io::savePCDFile("out/09_ori_path_1.pcd", *path_cloud_clu);

        // 去除下方点（阈值可正可负：正数去除下方，负数去除上方）
        removePointsBelowPlane(path_cloud_clu, input.remove_plane_distance, input.remove_plane_fit_threshold);
        output.error_code = 111; // 进行中：平面过滤
        // 保存去噪路径
        if(input.savePCD && !path_cloud_clu->empty())
            pcl::io::savePCDFile("out/10_ori_path_2.pcd", *path_cloud_clu);

        if (check_timeout("平面过滤")) return Code::ComputeError;
        
        // 路径分割排序
        std::vector<pcl::PointCloud<pcl::PointXYZ>::Ptr> path_0_1;
        seg_status = planeSegCloud(path_cloud_clu, planeOBB[3], planeOBB[4], planeOBB[6], input.plane_seg_distance_threshold, path_0_1);
        output.error_code = 112; // 进行中：路径分割
        if (seg_status != 0 || path_0_1.size() != 2 || path_0_1[0]->size() < 4 || path_0_1[1]->size() < 4) {
            return failWithError(input, output, "路径分割失败，双分支各需至少 4 个有效截面，请检查扫描范围、截面尺寸和分割阈值。", 10);
        }

        const bool compact = section.compact &&
            geometry::compactBranches(*wire_cloud_clu, axis, across, diagonal, path_0_1);
        if (compact) std::cout << "Section: radial slices" << std::endl;

        if (check_timeout("路径分割")) return Code::ComputeError;

        // 保存path_0_1
        if(input.savePCD)
            for(int i = 0; i < path_0_1.size(); i++){
                if (!path_0_1[i]->empty())
                    pcl::io::savePCDFile("out/11_path_seg_"+ std::to_string(i) +".pcd", *path_0_1[i]);
            }

        output.error_code = 113; // 进行中：聚类连接
        // 在任何插值和平滑之前检查真实截面，避免把跨折弯的长弦当作线包。
        bool resliced = false;
        if (!resliceShortEnd(input, planeOBB, wire_cloud, path_0_1, ori_wire, resliced))
            return failWithError(input, output, "小端分支长度失衡，重新切片后仍缺少连续截面，请检查扫描范围。", 12);
        if (resliced) {
            output.wires = ori_wire;
            if (input.savePCD) pcl::io::savePCDFile("out/11_reslice_scan.pcd", *wire_cloud);
        }
        geometry::ShapeGuard shape(input, resliced ? wire_cloud : wire_cloud_clu, axis, dense);
        const bool recoverCap = moreSamples && longPart && !resliced;
        if (!shape.apply(path_0_1, ori_wire, (fixtures || recoverCap) && !resliced ? path_cloud_clu.get() : nullptr,
                         recoverCap ? largest_end_centroid_cloud.get() : nullptr) ||
            (resliced && !shape.hasRails())) {
            return failWithError(input, output, "转角缺口缺少扫描支持，无法确定折弯位置，请检查遮挡或补扫。", 12);
        }
        if (!shape.sparsePoints().empty()) {
            *wire_cloud += shape.sparsePoints();
            std::cout << "Shape check: sparse arm returns=" << shape.sparsePoints().size() << std::endl;
            if (input.savePCD) pcl::io::savePCDFile("out/11_reslice_scan.pcd", *wire_cloud);
        }
        if (longPart && !shape.continuousTips(path_0_1))
            return failWithError(input, output, "开口端相邻切片跳变，可能混入另一分支或夹具。", 12);
        if (resliced || shape.corners() || shape.tips || shape.rejected) {
            std::cout << "Shape check: corners=" << shape.corners() << " tips=" << shape.tips
                      << " rejected=" << shape.rejected << " resliced=" << resliced << std::endl;
            if (input.savePCD)
                for (int i = 0; i < 2; ++i)
                    pcl::io::savePCDFile("out/11_path_seg_shape_" + std::to_string(i) + ".pcd", *path_0_1[i]);
        }

        // 聚类连接：对每条路径聚类后按最近点桥接，连成完整路径
        for (int i = 0; i < path_0_1.size(); i++) {
            connectClusters(path_0_1[i],
                            input.connect_cluster_tolerance,
                            input.connect_min_cluster_size,
                            input.connect_insert_dis,
                            input.connect_check_k,
                            input.connect_check_max_dist);
        }

        if (check_timeout("聚类连接")) return Code::ComputeError;

        // 保存聚类连接后的路径（11 号族中间态）
        if(input.savePCD)
            for(int i = 0; i < path_0_1.size(); i++){
                if (!path_0_1[i]->empty())
                    pcl::io::savePCDFile("out/11_path_seg_connected_"+ std::to_string(i) +".pcd", *path_0_1[i]);
            }


        
        // 排序路径
        if(!compact && planeOBB[4].y < 0){
            planeOBB[4].x = - planeOBB[4].x;
            planeOBB[4].y = - planeOBB[4].y;
            planeOBB[4].z = - planeOBB[4].z;
        }
        std::vector<double> path_dir{planeOBB[4].x, planeOBB[4].y, planeOBB[4].z};
        output.error_code = 114; // 进行中：路径排序/平滑/插值
        sortPath(path_0_1[0], path_dir);
        sortPath(path_0_1[1], path_dir);
        for (int i = 0; i < 2; ++i) shape.stabilize(*path_0_1[i], i);
        geometry::Cloud originalTips;
        if (longPart && !resliced && output.fit_source == "measured") {
            for (const auto& branch : path_0_1) if (!branch->empty()) {
                originalTips.push_back(*std::min_element(branch->begin(),branch->end(),
                    [&](const geometry::Point& a, const geometry::Point& b) {
                        return axis.dot(a.getVector3fMap()) < axis.dot(b.getVector3fMap());
                    }));
            }
        }
        
        // 路径平滑
        cloudMeanFilter(path_0_1[0], compact ? 1 : 2);
        cloudMeanFilter(path_0_1[1], compact ? 1 : 2);
        
        // 路径插值
        for (const auto& branch : path_0_1)
            if (!insert_cloud_same_dis_improved(branch, 4, 10))
                return failWithError(input, output, "分支控制点退化，无法可靠插值。", 12);
        for (const auto& path : path_0_1) {
            if (path->size() < 4)
                return failWithError(input, output, "分支过短，不能构成完整的双直线线包，请检查扫描范围和截面尺寸。", 10);
        }

        // 保存path_0_1里面的每一个点云
        if(input.savePCD)
            for(int i = 0; i < path_0_1.size(); i++){
                if (!path_0_1[i]->empty())
                    pcl::io::savePCDFile("out/11_path_seg_corrected_inserted_"+ std::to_string(i) +".pcd", *path_0_1[i]);
            }

        if (check_timeout("排序/平滑/插值")) return Code::ComputeError;

        
        // 寻找折点（每路径至多2个，可能1个或没有；强度=折角°=内侧角；位置=两侧直线公垂线段中点）
        pcl::PointCloud<pcl::PointXYZI>::Ptr path_0_Zig(new pcl::PointCloud<pcl::PointXYZI>);
        pcl::PointCloud<pcl::PointXYZI>::Ptr path_1_Zig(new pcl::PointCloud<pcl::PointXYZI>);
        
        int zigzag_status1 = findZigZag(path_0_1[0], input.zigzag_radius,
                                        input.zigzag_max_bend_dist, input.zigzag_angle_min,
                                        input.zigzag_angle_max, 1,
                                        input.savePCD, 0, path_0_Zig);
        output.error_code = 115; // 进行中：找折点
        int zigzag_status2 = findZigZag(path_0_1[1], input.zigzag_radius,
                                        input.zigzag_max_bend_dist, input.zigzag_angle_min,
                                        input.zigzag_angle_max, 1,
                                        input.savePCD, 1, path_1_Zig);
        // 已由连续斜臂和双直线独立确定的折点优先于局部曲率极大值。
        if (!shape.bends(0).empty()) *path_0_Zig = shape.bends(0);
        if (!shape.bends(1).empty()) *path_1_Zig = shape.bends(1);
        
        if (zigzag_status1 != 0 || zigzag_status2 != 0) {
            return failWithError(input, output, "寻找折点失败：findZigZag，调大zigzag_radius、调大zigzag_max_bend_dist，调宽zigzag_angle_min、zigzag_angle_max", 11); // 寻找折点失败
        }

        if (check_timeout("找折点")) return Code::ComputeError;

        // 折点平面修正：合并 path_0_1 所有点云拟合一个平面（阈值 5mm），
        // 所有折点按 zigzag_correct_strength 强度修正（投影距离 < 25mm 才修正）；
        // 原地更新 path_0_Zig / path_1_Zig 供后续折角修正使用，
        // 同时保存修正前后折点（12_zigzag_path_<i>.pcd / 12_zigzag_path_<i>_corrected.pcd）
        std::vector<pcl::PointCloud<pcl::PointXYZI>::Ptr> zig_clouds;
        zig_clouds.push_back(path_0_Zig);
        zig_clouds.push_back(path_1_Zig);
        correctZigzagByPlane(path_0_1, zig_clouds, 5.0f, 25.0f,
                             input.zigzag_correct_strength, input.savePCD);
        output.error_code = 116; // 进行中：折点平面修正
        // 输出修正后的折点（供 UI 可视化）
        output.zigzag_points = zig_clouds;
        
        // 保存线包截面簇（findOriPath 结果，每簇中心点在第 0 位）
        if(input.savePCD){
            for(int i = 0; i < ori_wire.size(); i++){
                if (!ori_wire[i]->empty())
                    pcl::io::savePCDFile("out/13_ori_wires/ori_wire_"+ std::to_string(i) +".pcd", *ori_wire[i]);
            }
        }

        if (check_timeout("折点修正")) return Code::ComputeError;

        // 第一步：计算所有路径点的 distance_real（强度值），使用与 path_0_1 一一对应的结构
        output.error_code = 117; // 进行中：高度修正（distance_real 计算）
        std::vector<pcl::PointCloud<pcl::PointXYZI>::Ptr> distance_real_paths;
        distance_real_paths.resize(2);
        for(int k = 0; k < 2; k++){
            distance_real_paths[k] = pcl::PointCloud<pcl::PointXYZI>::Ptr(new pcl::PointCloud<pcl::PointXYZI>);
            distance_real_paths[k]->resize(path_0_1[k]->size());  // 与原路径点云大小一致
        }
        
        for(int k = 0; k < 2; k++)
            for(int i = 0; i < path_0_1[k]->size() - 1; i++){
                // 构建一个向量vectorFeed由path_0_1[k]的第i个点指向第i+1个点
                pcl::PointXYZ vectorFeed;
                vectorFeed.x = path_0_1[k]->at(i+1).x - path_0_1[k]->at(i).x;
                vectorFeed.y = path_0_1[k]->at(i+1).y - path_0_1[k]->at(i).y;
                vectorFeed.z = path_0_1[k]->at(i+1).z - path_0_1[k]->at(i).z;
                vectorFeed.z = 0;

                // 找到ori_wire里面距离最近的点云
                pcl::PointCloud<pcl::PointXYZ>::ConstPtr true_wire;
                double min_wire_distance = input.min_wire_distance;
                for(int j = 0; j < ori_wire.size(); j++){
                    double current_wire_distance = pcl::euclideanDistance(path_0_1[k]->at(i), ori_wire[j]->at(0));
                    if(current_wire_distance < min_wire_distance){
                        min_wire_distance = current_wire_distance;
                        true_wire = ori_wire[j];
                    }
                    if(min_wire_distance < 2)
                        break;
                }

                // 所有线包簇中心都距当前路径点 >=100mm 时 true_wire 为空，
                // 直接跳过该点，避免下方 at(1)/at(2) 越界崩溃（vector::_M_range_check）
                if (!true_wire || true_wire->size() < 3) {
                    auto& missing = distance_real_paths[k]->at(i);
                    missing.getVector3fMap() = path_0_1[k]->at(i).getVector3fMap();
                    missing.intensity = 0;
                    continue;
                }

                // 如果向量vectorFeed和Y轴正方向的夹角大于30度
                if(angleBetweenVectors(vectorFeed, pcl::PointXYZ(0, 1, 0)) > 30){
                    
                    
                    // 计算true_wire里面点对->at(1)和->at(2)在normal为vectorFeed时的PointDistanceNormal距离 distance_real
                    double distance_real = PointDistanceNormal(true_wire->at(1), true_wire->at(2), vectorFeed);
                    // double dist2 = pcl::euclideanDistance(true_wire->at(1), true_wire->at(2)) / 1.414;
                    // double distance_real = (dist1 < dist2) ? dist1 : dist2;
                    
                    // 使用 pcl::PointXYZI 存储点坐标和强度值，保持与原路径一一对应
                    pcl::PointXYZI point;
                    point.x = path_0_1[k]->at(i).x;
                    point.y = path_0_1[k]->at(i).y;
                    point.z = path_0_1[k]->at(i).z;
                    point.intensity = distance_real;  // 将 distance_real 存储为强度值
                    distance_real_paths[k]->at(i) = point;
                } else {
                    // 对于不满足条件的点，强度值设为0
                    pcl::PointXYZI point;
                    point.x = path_0_1[k]->at(i).x;
                    point.y = path_0_1[k]->at(i).y;
                    point.z = path_0_1[k]->at(i).z;
                    point.intensity = pcl::euclideanDistance(true_wire->at(1), true_wire->at(2));
                    distance_real_paths[k]->at(i) = point;
                }
            }

        // 补全每段最后一个点（上面循环只处理到 size-1，最后一个点仍是 resize 的默认 (0,0,0,0)）
        for(int k = 0; k < 2; k++){
            if(path_0_1[k]->size() > 0){
                const pcl::PointXYZ& last = path_0_1[k]->at(path_0_1[k]->size() - 1);
                pcl::PointXYZI last_pt;
                last_pt.x = last.x;
                last_pt.y = last.y;
                last_pt.z = last.z;
                last_pt.intensity = (path_0_1[k]->size() >= 2)
                    ? distance_real_paths[k]->at(path_0_1[k]->size() - 2).intensity
                    : 0.0f;
                distance_real_paths[k]->at(path_0_1[k]->size() - 1) = last_pt;
            }
        }

        // 计算所有 distance_real 的均值
        double mean_distance_real = 0.0;
        int valid_count = 0;
        for(int k = 0; k < 2; k++){
            for(int i = 0; i < distance_real_paths[k]->size(); i++){
                if(distance_real_paths[k]->at(i).intensity > 0.0){  // 只统计有效强度值
                    mean_distance_real += distance_real_paths[k]->at(i).intensity;
                    valid_count++;
                }
            }
        }
        if(valid_count > 0){
            mean_distance_real /= valid_count;
            // std::cout << "所有路径点的 distance_real 均值: " << mean_distance_real << std::endl;
        }
        
        // 保存 distance_real 路径点云（可选）
        if(input.savePCD){
            for(int k = 0; k < 2; k++){
                if (!distance_real_paths[k]->empty())
                    pcl::io::savePCDFile("out/14_distance_real_path_" + std::to_string(k) + ".pcd", *distance_real_paths[k]);
            }
        }

        if (check_timeout("高度修正")) return Code::ComputeError;
        
        // 第二步：使用计算好的 distance_real 进行后续处理（直接使用一一对应关系）
        for(int k = 0; k < 2; k++)
            for(int i = 0; i < distance_real_paths[k]->size() - 1; i++){
                if(!compact && distance_real_paths[k]->at(i).intensity > 0 &&
                   distance_real_paths[k]->at(i).intensity < mean_distance_real * 0.7){
                    double distance_real = distance_real_paths[k]->at(i).intensity;
                    // if(distance_real < input.wire_width * 2.0){
                        double decreaseD = std::sqrt(std::abs(distance_real * distance_real - input.wire_width * input.wire_width * 1.1));
                        path_0_1[k]->at(i).z = path_0_1[k]->at(i).z - 0.4 * (input.wire_length - decreaseD);
                    // }
                }
            }

        // 保存路径点云（可选）
        if(input.savePCD){
            for(int k = 0; k < 2; k++){
                if (!path_0_1[k]->empty())
                    pcl::io::savePCDFile("out/15_path_" + std::to_string(k) + ".pcd", *path_0_1[k]);
            }
        }

        if (check_timeout("高度修正补偿")) return Code::ComputeError;

        
        // 路径平滑
        output.error_code = 118; // 进行中：路径平滑/插值
        const bool shortBends = compact || openScan || (section.measured > 0 && section.measured < 26 && section.span < 40*section.measured);
        const int halfWindow = shortBends ? std::min(1, input.mean_filter_window_size) : input.mean_filter_window_size;
        cloudMeanFilter(path_0_1[0], halfWindow);
        cloudMeanFilter(path_0_1[1], halfWindow);
        
        // 路径插值
        for (const auto& branch : path_0_1)
            if (!insert_cloud_same_dis_improved(branch, 4, input.insert_dis))
                return failWithError(input, output, "分支平滑后样条退化，缺少有效截面。", 12);

        if (check_timeout("平滑插值")) return Code::ComputeError;

        // 合并路径
        output.error_code = 119; // 进行中：合并成环
        pcl::PointCloud<pcl::PointXYZ>::Ptr merged_cloud(new pcl::PointCloud<pcl::PointXYZ>);
        *merged_cloud += *path_0_1[0];
        *merged_cloud += *path_0_1[1];
        
        // cloudKnnMeanFilter(largest_end_centroid_cloud, 3);

        //对largest_end_centroid_cloud进行降采样到10
        if (shortBends) geometry::trimCap(*largest_end_centroid_cloud, path_0_1, axis, across, diagonal);
        voxelDownsample(largest_end_centroid_cloud, 10.0f);

        if (dense) {
            // 重算把小簇纳入后，夹具底脚可能占据收口的若干横切片。
            // 限定高度在两条臂的末端附近，避免最近点排序连接到底脚。
            const auto normal = planeOBB[6].getVector3fMap();
            float low = std::numeric_limits<float>::max(), high = -low;
            for (const auto& branch : path_0_1) {
                if (branch->size() < 4)
                    return failWithError(input, output, "重算分支过短。", 12);
                const auto& p = *std::max_element(branch->begin(), branch->end(),
                    [&](const pcl::PointXYZ& a, const pcl::PointXYZ& b) {
                        return axis.dot(a.getVector3fMap()) < axis.dot(b.getVector3fMap());
                    });
                const float h = normal.dot(p.getVector3fMap());
                low = std::min(low, h);
                high = std::max(high, h);
            }
            for (const auto& p : *largest_end_centroid_cloud) {
                const float h = normal.dot(p.getVector3fMap());
                if (h >= low - 1.5f*diagonal && h <= high + 1.5f*diagonal) merged_cloud->push_back(p);
            }
        } else {
            *merged_cloud += *largest_end_centroid_cloud;
        }

        // 保存合并后的路径点云 merged_cloud（折角修正/平滑前）
        if(input.savePCD && !merged_cloud->empty()){
            pcl::io::savePCDFile("out/16_merged_cloud_raw.pcd", *merged_cloud);
        }

        if (check_timeout("合并成环")) return Code::ComputeError;

        
        // 均值滤波
        if (!shortBends) cloudKnnMeanFilter(merged_cloud, 2);
        sortNearestCloud(merged_cloud);
        cloudMeanFilter(merged_cloud, halfWindow);

        // 保存平滑排序后的合并路径（折角修正前，16 号族中间态）
        if(input.savePCD && !merged_cloud->empty()){
            pcl::io::savePCDFile("out/16_merged_cloud_smooth.pcd", *merged_cloud);
        }

        // 折角修正：将折点附近最近的 k 个路径点沿折点连线拉向折点（k/参数见 Input）
        // zig_clouds 复用前面 correctZigzagByPlane 处的声明（path_0_Zig + path_1_Zig）
        // zigzag_correct_param>=1 时按 0.99 处理（避免完全拉到位导致折角过尖）
        float zigzag_correct_param_eff = (input.zigzag_correct_param >= 1.0f)
                                            ? 0.99f : input.zigzag_correct_param;
        if (!compact) zigzagCorrectCloud(merged_cloud, zig_clouds,
                           input.zigzag_correct_k, zigzag_correct_param_eff);
        output.error_code = 120; // 进行中：折角修正

        // 保存折角修正后的合并路径（插值前，16 号族中间态）
        if(input.savePCD && !merged_cloud->empty()){
            pcl::io::savePCDFile("out/16_merged_cloud_zigzag.pcd", *merged_cloud);
        }

        if (check_timeout("折角修正")) return Code::ComputeError;

        // cloudKnnMeanFilter(merged_cloud, 2);
        output.error_code = 121; // 进行中：闭环插值
        if (longPart && (dense || resliced)) shape.trimTips(*merged_cloud, previous, path_0_1);
        if (!shortBends && geometry::restoreSmoothedTip(*merged_cloud,originalTips,*input.cloud,
                                                       axis,input.wire_width,diagonal,dense))
            std::cout << "Section: restored observed tip before resampling" << std::endl;
        if (!insert_cloud_same_dis_improved(merged_cloud, 4, input.insert_dis))
            return failWithError(input, output, "合并路径样条退化，请检查端部扫描。", 12);
        if (longPart && input.nonstandard_section)
            geometry::balanceShortSteps(*merged_cloud,input.insert_dis);
        if (!compact) {
            const float shift = geometry::correctArmHeight(*merged_cloud, wire_cloud_clu, axis, diagonal, shortBends);
            if (shift > 0) std::cout << "Section: max dz=" << shift << std::endl;
        }

        if (longPart && dense && !shortBends && input.remove_plane_fit_threshold <= 0) {
            geometry::Cloud candidate = *merged_cloud;
            const float tip = geometry::registerSteepTip(candidate, *input.cloud, axis, diagonal, input.insert_dis);
            if (tip > 0 && shape.validate(candidate)) {
                merged_cloud->swap(candidate);
                std::cout << "Section: free tip shift=" << tip << std::endl;
            }
        }
        geometry::Cloud beforeRefinement = *merged_cloud;
        float advance = geometry::refineCap(*merged_cloud, *wire_cloud_clu, axis, diagonal, input.insert_dis);
        // 过滤后横切面点数临界时，回到原始扫描独立复核。若两次仍需
        // 大幅推出，首轮弧顶很可能已经偏到一侧，应重切而非叠加位移。
        if (longPart && !shortBends && input.nonstandard_section) {
            geometry::Cloud candidate = *merged_cloud;
            const float extra = geometry::refineCap(candidate, *input.cloud, axis, diagonal, input.insert_dis, true);
            if (!dense && advance > 0 && extra > 0.25f*diagonal)
                return failWithError(input, output, "收口弧顶与原始截面仍有较大偏差，需加密复核。", 12);
            if (extra > 0 && advance+extra <= 0.82f*diagonal) {
                merged_cloud->swap(candidate);
                advance += extra;
            }
        }
        if (advance > 0) std::cout << "Section: cap advance=" << advance << std::endl;
        const float recovery = shortBends ? 0.f : geometry::recoverSparseCap(
            *merged_cloud, *wire_cloud_clu, *input.cloud, axis, diagonal, input.insert_dis);
        if (recovery < 0) return failWithError(input, output, "闭合端连续缺扫，原始扫描不足以确认外缘。", 12);
        if (recovery > 0) std::cout << "Section: cap recovery=" << recovery << std::endl;
        geometry::Cloud beforeShoulders;
        if (compact && !openScan) beforeShoulders = *merged_cloud;
        const float shoulderShift = geometry::centerShoulders(*merged_cloud, wire_cloud_clu, axis, diagonal, input.insert_dis);
        if (shoulderShift > 0) std::cout << "Section: shoulder shift=" << shoulderShift << std::endl;
        geometry::Cloud::Ptr beforeBends;
        bool reviewCenters = false;
        float registration = 0;
        if (compact && !openScan && input.nonstandard_section && output.fit_source == "measured") {
            geometry::Cloud candidate = *merged_cloud;
            registration = geometry::registerCompactProfiles(candidate,input.cloud,axis,
                input.wire_width,input.wire_length,input.insert_dis);
            if (registration > 0 && shape.validate(candidate) &&
                geometry::supportedBends(candidate,wire_cloud_clu,axis,diagonal)) {
                merged_cloud->swap(candidate);
                std::cout << "Section: compact shift=" << registration << std::endl;
            } else registration = 0;
        } else if (!shortBends) {
            geometry::Cloud candidate = *merged_cloud;
            const auto profiles = input.cloud->size() <= 1000000 ? input.cloud : wire_cloud_clu;
            const bool measured = output.fit_source == "measured" && input.nonstandard_section;
            pcl::KdTreeFLANN<geometry::Point> tree;
            registration = geometry::registerProfiles(candidate,profiles,
                axis, input.wire_width, input.wire_length, input.insert_dis,
                measured || (longPart && input.nonstandard_section && output.fit_source == "manual"), &tree);
            if (registration > 0 && shape.validate(candidate)) merged_cloud->swap(candidate);
            else registration = 0;
            // 大幅纠偏可能意味着初始切片选错了面。存在转角桥接或尺寸
            // 只能回退手填时，优先用加密点云同时复核直段和斜臂。
            reviewCenters = !dense && longPart && input.nonstandard_section &&
                (registration > 0.5f*diagonal ||
                 (shape.corners() && registration > 0.3f*diagonal) ||
                 (output.fit_source == "manual" && registration > 0.25f*diagonal));
            if (longPart && measured && tree.getInputCloud()) {
                candidate = *merged_cloud;
                const float bend = geometry::refineVisibleBends(candidate,*profiles,tree,axis,
                    input.wire_width,input.wire_length,input.insert_dis);
                if (bend > 0 && shape.validate(candidate)) {
                    merged_cloud->swap(candidate);
                    beforeBends.reset(new geometry::Cloud);
                    beforeBends->swap(candidate);
                    registration = std::max(registration,bend);
                    std::cout << "Section: bend shift=" << bend << std::endl;
                }
                candidate = *merged_cloud;
                // 初算保留原肩部偏差供支撑检查，避免局部补偿掩盖应重切的长弦。
                const float arm = dense ? geometry::centerArmRoofs(candidate,*profiles,tree,axis,
                    input.wire_width,input.wire_length,input.insert_dis) : 0.f;
                if (arm > 0 && shape.validate(candidate)) {
                    merged_cloud->swap(candidate);
                    if (!beforeBends) beforeBends.reset(new geometry::Cloud(candidate));
                    registration = std::max(registration,arm);
                    std::cout << "Section: arm shift=" << arm << std::endl;
                }
            }
        }
        const bool refined = advance > 0 || shoulderShift > 0 || recovery > 0 || registration > 0;

        if(input.savePCD && !merged_cloud->empty()){
            pcl::io::savePCDFile("out/17_merged_cloud.pcd", *merged_cloud);
        }

        if (check_timeout("闭环插值")) return Code::ComputeError;

        if (shortBends && !geometry::supportedBends(*merged_cloud, wire_cloud_clu, axis, diagonal))
            return failWithError(input, output, "短件端部连续偏离扫描，无法可靠闭合，请检查收口和夹具遮挡。", 12);
        if (!shape.validate(*merged_cloud)) {
            return failWithError(input, output, "路径形状校验失败，结果退化、偏离中部直线或遗漏已验证转角。", 12);
        }
        output.wire_cloud = merged_cloud;

        // 根据 is_clockwise 参数调整 wire_cloud 的旋转方向（判断是否需要倒序输出）
        output.error_code = 122; // 进行中：路径定向
        adjustPathDirection(output.wire_cloud, input.is_clockwise);
        if (refined && !beforeRefinement.empty() &&
            (output.wire_cloud->front().getVector3fMap()-beforeRefinement.front().getVector3fMap()).squaredNorm() > 0) {
            std::reverse(beforeRefinement.begin(),beforeRefinement.end());
            std::reverse(beforeShoulders.begin(),beforeShoulders.end());
            if (beforeBends) std::reverse(beforeBends->begin(),beforeBends->end());
        }

        
        
        // // 构建输出结果
        // std::vector<pcl::PointCloud<pcl::PointXYZ>::Ptr> path;
        // path.push_back(path_0_1[0]);
        // path.push_back(path_0_1[1]);
        // path.push_back(path_0_Zig);
        // path.push_back(path_1_Zig);
        
        // 交互式路径选择
        std::vector<pcl::PointCloud<pcl::PointXYZ>::Ptr> pathWillSelect;
        pathWillSelect.push_back(path_0_1[0]);
        pathWillSelect.push_back(path_0_1[1]);
        
        // std::vector<pcl::PointCloud<pcl::PointXYZ>::Ptr> selectedPaths;
        // int select_status = selectPointsFromTwoClouds(pathWillSelect, selectedPaths);
        // if (select_status != 0) {
        //     std::cerr << "警告：点选择不符合要求，程序将继续执行。" << std::endl;
        //     // 可以选择继续执行或返回错误，这里选择继续执行
        //     return Code::ComputeError;
        // }
        
        // 设置输出结果
        // output.paths = selectedPaths;
        output.paths = pathWillSelect;
        output.path_count = pathWillSelect.size();

        // 将 wire_cloud 拆分为 直线段L1、闭合段C1、直线段L2（基于 paths[0]、paths[1] 建立KdTree）
        output.error_code = 123; // 进行中：LCL 分段
        splitLCLCloud(output.wire_cloud, output.paths, input.insert_dis * 1.5, input.node_offset, input.savePCD, output.LCL_cloud,
                      refined ? &beforeRefinement : nullptr);
        if (output.LCL_cloud.size() != 3) {
            output.wire_cloud.reset();
            output.paths.clear();
            output.path_count = 0;
            return failWithError(input, output, "LCL 分段退化，请检查闭合端和 node_offset，三段均须至少保留两个点。", 13);
        }

        // 保存LCL_cloud
        if(input.savePCD){
            for(int i = 0; i < output.LCL_cloud.size(); i++){
                if (!output.LCL_cloud[i]->empty())
                    pcl::io::savePCDFile("out/19_LCL_cloud_" + std::to_string(i) + ".pcd", *output.LCL_cloud[i]);
            }
        }

        if (check_timeout("LCL分段")) return Code::ComputeError;

        // 计算点分配路径函数
        output.error_code = 124; // 进行中：点分配路径
        if (compact && !openScan) {
            // 角点不足仍保留通过形状检查的实测路径，不强行补造分配点。
            output.point_path.reset(new geometry::Cloud);
            if (compactPointPath(input, output, axis, across, diagonal,
                                 shoulderShift > 0 || registration > 0 ? &beforeShoulders : nullptr) && input.savePCD) {
                for (int i = 0; i < 2; ++i)
                    pcl::io::savePCDFile("out/12_zigzag_path_"+std::to_string(i)+"_corrected.pcd",*output.zigzag_points[i]);
            }
        } else {
            computePointPath(output.wire_cloud, output.zigzag_points,
                             openScan ? nullptr : output.LCL_cloud[1],
                             input.rect_angle_tol, output.point_path, beforeBends);
        }

        if (check_timeout("点分配路径")) return Code::ComputeError;

        if (longPart && !geometry::checkLongPath(input, output, axis, wire_cloud, dense)) {
            return failWithError(input, output, "长线包缺少有效折点、双直线或端部扫描支持，请检查夹具遮挡及扫描范围。", 12);
        }
        if (reviewCenters)
            return failWithError(input, output, "直段中心修正较大，需加密复核折角和截面。", 12);
        if (const char* why = geometry::outlineError(*output.wire_cloud, axis, openScan))
            return failWithError(input, output, std::string("图纸轮廓校验失败：")+why+"。请核对截面尺寸和扫描范围。", 14);
        if (check_timeout("最终形状检查")) return Code::ComputeError;
        
        // 结束计时
        end = std::chrono::high_resolution_clock::now();
        auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - t0);
        output.processing_time = duration.count();
        
        output.error_code = 0; // 成功：无错误
        return Code::Success;        
        
    } catch (const std::exception& e) {
        std::cerr << "Compute error: " << e.what() << std::endl;
        output.errorString = e.what();
        // 保留"进行中"标记（101~124）定位异常阶段；异常发生在首个标记前时兜底为 99
        if (output.error_code == 0) output.error_code = 99;
        return Code::ComputeError;
    }
}

Code CalculatePath(const Input& input, Output& output) {
    const auto start = std::chrono::high_resolution_clock::now();
    output.section_width = output.section_length = 0;
    output.fit_width = output.fit_length = 0;
    output.fit_slices = 0;
    output.fit_precise = false;
    output.fit_source.clear();
    bool longPart = false;
    Code code = calculatePass(input, output, false, longPart, start);
    if (code == Code::ComputeError && longPart && output.error_code >= 8 && output.error_code <= 13) {
        std::cout << "Dense retry: " << output.error_code << " " << output.errorString << std::endl;
        code = calculatePass(input, output, true, longPart, start);
        // 稀疏输入在首轮随机抽样后可能仅剩少量截面。仅在长件形状检查失败时
        // 再扩大一次样本，不放宽形状、分段、39 点或总时限的校验。
        if (code == Code::ComputeError && output.error_code == 12 && input.cloud->size() < 1000000) {
            std::cout << "Sparse support retry" << std::endl;
            code = calculatePass(input, output, true, longPart, start, true);
        }
    }
    if (code != Code::Success) {
        output.paths.clear();
        output.wires.clear();
        output.wire_cloud.reset();
        output.LCL_cloud.clear();
        output.zigzag_points.clear();
        output.point_path.reset();
        output.path_count = 0;
        if (code == Code::ComputeError && output.error_code != 200 && output.error_code != 14)
            output.errorString += CheckError(input);
    }
    return code;
}

} // namespace WireDetection
