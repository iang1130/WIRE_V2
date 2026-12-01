#include "wire_detection.h"

// PCL 相关头文件
#include <pcl/io/pcd_io.h>             // PCD 文件输入输出
#include <pcl/io/ply_io.h>             // PLY 文件输入输出
#include <pcl/filters/voxel_grid.h>    // Voxel Grid 过滤器
#include <pcl/segmentation/extract_clusters.h> // 聚类分割
#include <pcl/segmentation/sac_segmentation.h>
#include <pcl/visualization/pcl_visualizer.h>     // PCL 可视化器
#include <pcl/filters/extract_indices.h>
#include <pcl/filters/statistical_outlier_removal.h> // 统计滤波去噪
#include <pcl/kdtree/kdtree_flann.h>
#include <pcl/common/distances.h>
#include <pcl/common/common.h>
#include <pcl/octree/octree_pointcloud.h>  // 必加头文件（所有版本都有）

// 其他必要头文件
#include <iostream>
#include <fstream>
#include <cstdlib>           // system() 清空输出目录
#include <vector>
#include <cmath>
#include <limits>
#include <algorithm>
#include <unordered_set>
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
           std::vector<pcl::PointCloud<pcl::PointXYZ>::Ptr>& result_Wire);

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
void insert_cloud_same_dis(pcl::PointCloud<pcl::PointXYZ>::Ptr cloud, int degree, double point_distance);

// 改进的等弧长插值
void insert_cloud_same_dis_improved(pcl::PointCloud<pcl::PointXYZ>::Ptr cloud, int degree, double point_distance);

// 从两个点云中选择点
int selectPointsFromTwoClouds(const std::vector<pcl::PointCloud<pcl::PointXYZ>::Ptr>& input_clouds,
                              std::vector<pcl::PointCloud<pcl::PointXYZ>::Ptr>& result);

void sortNearestCloud(pcl::PointCloud<pcl::PointXYZ>::Ptr cloud);

// 判断路径在XY平面投影的旋转方向，按需倒序输出
void adjustPathDirection(pcl::PointCloud<pcl::PointXYZ>::Ptr cloud, bool is_clockwise);

// 将线包路径拆分为 直线段L1、闭合段C1、直线段L2（保持原路径顺序）
void splitLCLCloud(pcl::PointCloud<pcl::PointXYZ>::Ptr wire_cloud,
                   const std::vector<pcl::PointCloud<pcl::PointXYZ>::Ptr>& paths,
                   float insert_dis,
                   int node_offset,
                   bool save_pcd,
                   std::vector<pcl::PointCloud<pcl::PointXYZ>::Ptr>& LCL_cloud);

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
    *inputCloud = *result;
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
                *cloud = *downsampled;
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

    *inputCloud = *filteredCloud;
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
  
  // 标记每个点是否需要保留（索引对应）
  std::vector<bool> keep_points(total_points, false);
  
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
           std::vector<pcl::PointCloud<pcl::PointXYZ>::Ptr>& result_Wire){

    try {
        
        result_Wire.clear();

        float hypotenuse_distance = std::sqrt(wire_width * wire_width + wire_length * wire_length);
        float min_distance = 20.0f;    // 点云最远点最小距离(默认值)
        float max_distance = 45.0f;    // 点云最远点最大距离(默认值)
        float min_distance_toline = 2.0f;  // 点到直线最小距离(默认值)
        float max_distance_toline = 20.0f; // 点到直线最大距离(默认值)
        min_distance = hypotenuse_distance * 0.65;    // 点云最远点最小距离(修改值)
        max_distance = hypotenuse_distance * 1.4;    // 点云最远点最大距离(修改值)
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

        // 3.1 贪心选取至多两个折点：两个折点索引间隔必须超过 r 个点（不能靠太近），
        //     有靠近的保留曲率大的
        const int max_bends = 2;
        const int min_sep = radius + 1; // 超过 r 个点 => 索引差 >= r + 1
        std::vector<int> selected_indices;
        for (int idx : candidate_indices) {
            if (static_cast<int>(selected_indices.size()) >= max_bends) break;
            bool too_close = false;
            for (int sel : selected_indices) {
                if (std::abs(idx - sel) < min_sep) { too_close = true; break; }
            }
            if (too_close) continue;
            selected_indices.push_back(idx);
        }

        std::vector<int> valid_bend_indices; // 通过筛选的折角点索引（用于折角前后分段滤波）
        pcl::PointCloud<pcl::PointXYZI>::Ptr prefilter_points(new pcl::PointCloud<pcl::PointXYZI>); // 筛选前折点（调试用）
        for (int idx0 : selected_indices) {
            if (static_cast<int>(result->size()) >= max_bends) break;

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
void insert_cloud_same_dis(pcl::PointCloud<pcl::PointXYZ>::Ptr cloud, int degree, double point_distance){
  const int n = cloud->size();
    if (n < 4) {
        std::cerr << "Error: Need at least 4 points for spline interpolation." << std::endl;
        return;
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
}

void insert_cloud_same_dis_improved(
    pcl::PointCloud<pcl::PointXYZ>::Ptr cloud, 
    int degree,
    double point_distance) {
        
    double gap_threshold = 3.0 * point_distance;
    
    // 1. 检测空缺区域
    std::vector<bool> is_gap(cloud->size(), false);
    for (size_t i = 1; i < cloud->size(); ++i) {
        double dist = std::sqrt(
            std::pow(cloud->points[i].x - cloud->points[i-1].x, 2) +
            std::pow(cloud->points[i].y - cloud->points[i-1].y, 2) +
            std::pow(cloud->points[i].z - cloud->points[i-1].z, 2));
        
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
    insert_cloud_same_dis(new_cloud, 3, point_distance);
    *cloud = *new_cloud;
}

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
            mkdir("out/06_segClouds", 0755);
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
            // 两个方向都无有效点，跳过当前剩余点（避免死循环）
            // 可选逻辑：break（直接退出循环） 或 continue（跳过当前点，处理下一个）
            // 推荐：删除当前剩余点中第一个点（或全部跳过），避免无限循环
            remaining->erase(remaining->begin());
            continue;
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
    cloud->points = sorted_cloud->points;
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
 * 思路：先用距离判断对每个点打标签（L1 / C1 / L2），再穷举两个分界节点，
 * 最小化分类代价，最后将有序的 wire_cloud 直接从节点处切成三段，
 * 保证三段无重叠且大致符合距离判断结果。
 *
 * 打标签规则：到 paths[0] 最近距离 < insert_dis 记为 L1；到 paths[1] 最近距离
 * < insert_dis 记为 L2；否则记为 C1。
 * 两个分界点 (split1, split2) 在标签序列上穷举：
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
                   std::vector<pcl::PointCloud<pcl::PointXYZ>::Ptr>& LCL_cloud) {

    insert_dis = insert_dis * insert_dis;
    // 清空并初始化输出
    LCL_cloud.clear();
    pcl::PointCloud<pcl::PointXYZ>::Ptr L1(new pcl::PointCloud<pcl::PointXYZ>);
    pcl::PointCloud<pcl::PointXYZ>::Ptr C1(new pcl::PointCloud<pcl::PointXYZ>);
    pcl::PointCloud<pcl::PointXYZ>::Ptr L2(new pcl::PointCloud<pcl::PointXYZ>);

    if (!wire_cloud || wire_cloud->empty() || paths.size() < 2 || insert_dis <= 0.0f) {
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
        const pcl::PointXYZ& pt = wire_cloud->points[i];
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

    // 2. 判断闭环方向：两个直线段 + 一个闭合段在闭环上只有两种遍历顺序：
    //    L1→C1→L2（正向）或 L2→C1→L1（反向，即闭环起点落在 L2 侧）。
    //    统计每个标签为1（C1）点的前一个点(循环)的标签：0 多→正向，2 多→反向
    bool reversed_order = false;
    {
        int prev_zero = 0, prev_two = 0;
        for (size_t i = 0; i < n; ++i) {
            if (labels[i] != 1) continue;
            int prev = (static_cast<int>(i) - 1 + static_cast<int>(n)) % static_cast<int>(n);
            if (labels[prev] == 0) ++prev_zero;
            else if (labels[prev] == 2) ++prev_two;
        }
        reversed_order = (prev_two > prev_zero);
    }

    // 3. 穷举两个分界点 (split1, split2)，最小化分类代价。
    //    三段弧 A=[0..split1], B=(split1, split2), C=[split2..n-1]：
    //    正向时 A/C 对应 L1/L2，反向时 A/C 对应 L2/L1，B 始终对应 C1
    const int expA = reversed_order ? 2 : 0; // 弧 A 期望标签（L1 或 L2）
    const int expC = reversed_order ? 0 : 2; // 弧 C 期望标签（L2 或 L1）

    int best_split1 = 0;
    int best_split2 = static_cast<int>(n) - 1;
    int best_cost = std::numeric_limits<int>::max();

    for (int s1 = 0; s1 < static_cast<int>(n) - 1; ++s1) {
        for (int s2 = s1 + 1; s2 < static_cast<int>(n); ++s2) {
            int cost = 0;
            for (int i = 0; i <= s1; ++i) {
                if (labels[i] != expA) ++cost;                 // A 段内的非期望标签点
            }
            for (int i = s1 + 1; i < s2; ++i) {
                if (labels[i] != 1) ++cost;                    // C1 段内的非C1点
            }
            for (int i = s2; i < static_cast<int>(n); ++i) {
                if (labels[i] != expC) ++cost;                 // C 段内的非期望标签点
            }
            if (cost < best_cost) {
                best_cost = cost;
                best_split1 = s1;
                best_split2 = s2;
            }
        }
    }
    int split1 = best_split1; // 弧 A 的结束索引
    int split2 = best_split2; // 弧 C 的开始索引

    // 应用节点偏移：正数时向直线段内侧偏移（L1 近 C1 端、L2 近 C1 端各 node_offset 个点划归 C1）
    if (node_offset > 0) {
        split1 -= node_offset; // 弧 A 缩短，末尾 node_offset 个点进入 C1
        split2 += node_offset; // 弧 C 缩短，开头 node_offset 个点进入 C1
    } else if (node_offset < 0) {
        split1 += -node_offset; // C1 缩短，弧 A 延长
        split2 -= -node_offset; // C1 缩短，弧 C 延长
    }

    // 保护：split1 < split2，且 split1 在 [0, n-2]，split2 在 [split1+1, n-1]
    split1 = std::max(0, std::min(split1, static_cast<int>(n) - 2));
    split2 = std::max(split1 + 1, std::min(split2, static_cast<int>(n) - 1));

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

int computePointPath(
    const pcl::PointCloud<pcl::PointXYZ>::Ptr& wire_cloud,
    const std::vector<pcl::PointCloud<pcl::PointXYZI>::Ptr>& zigzag_points,
    const pcl::PointCloud<pcl::PointXYZ>::Ptr& c1_cloud, // LCL_cloud[1]
    float rect_angle_tol,                                 // 矩形判定：内角与90°偏差容差（度）
    pcl::PointCloud<pcl::PointXYZ>::Ptr& point_path) {   // 输出：39 点或空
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
        kdtree.setInputCloud(wire_cloud);
        std::vector<int> idx6;
        std::vector<int> ki(1);
        std::vector<float> kd(1);
        for (const auto& p : corners) {
            if (kdtree.nearestKSearch(p, 1, ki, kd) > 0) idx6.push_back(ki[0]);
        }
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
            for (const auto& p : seg) res->push_back(p);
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
// 防递归：诊断重跑 CalculatePath 再次失败时不再嵌套检查
static bool g_diagnosing = false;

static std::string CheckError(const Input& input) {
    if (g_diagnosing) return ""; // 诊断重跑失败，避免无限递归
    std::string diag;
    if (input.savePCD) {
        diag = "\n【诊断】savePCD=1：过程点云已生成于 out/ 文件夹。";
    } else {
        diag = "\n【诊断】savePCD=0：重新执行 CalculatePath(savePCD=1) 生成过程点云…";
        g_diagnosing = true;
        {
            // 主函数类比：构造 savePCD=1 的输入副本，再次执行 CalculatePath
            // （失败也会在 out/ 留下过程文件，正好用于定位失败阶段）
            Input diag_input = input;
            diag_input.savePCD = 1;
            Output diag_output;
            CalculatePath(diag_input, diag_output);
        }
        g_diagnosing = false;
        diag += "\n重跑完成，过程点云已生成于 out/ 文件夹。";
    }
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

// 内部辅助：统一设置错误信息 + 错误码 + 附加诊断字符串，供各错误返回点调用
static Code failWithError(const Input& input, Output& output,
                          const std::string& msg, int code) {
    output.errorString = msg;
    output.error_code = code;
    output.errorString += CheckError(input);
    return Code::ComputeError;
}


// 核心函数实现
Code CalculatePath(const Input& input, Output& output) {
    try {
        // 固定随机种子：保证同一进程内多次调用（如 UI 连续点击运行）结果确定一致
        std::srand(0);

        
        // 开始计时
        std::cout<<"START."<<std::endl;
        auto start = std::chrono::high_resolution_clock::now();
        // 总起始时间（保持不被下方局部计时覆盖），用于节点检查式超时
        const auto t0 = start;
        const float timeout_ms = 20000.0f; // 超时阈值 20000ms
        // 节点检查式超时：每个阶段节点检查总耗时，超时则中止并返回错误
        auto check_timeout = [&](const char* stage) -> bool {
            auto now = std::chrono::high_resolution_clock::now();
            if (std::chrono::duration_cast<std::chrono::milliseconds>(now - t0).count() >= timeout_ms) {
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
        if (!input.cloud || input.cloud->empty()) {
            output.error_code = 100; // 输入无效
            return Code::InvalidInput;
        }
        
        // 清空 out 文件夹（删除旧文件与子文件夹），避免多次执行时文件混乱，再重新创建
        system("rm -rf out");
        mkdir("out", 0755);
        // 统一创建所有子目录，避免后续各阶段保存过程点云时父目录缺失导致写入失败
        mkdir("out/06_segClouds", 0755);
        mkdir("out/08_segPlaneClouds", 0755);
        mkdir("out/13_ori_wires", 0755);


        // 随机降采样到指定比例
        pcl::PointCloud<pcl::PointXYZ>::Ptr cloud(new pcl::PointCloud<pcl::PointXYZ>);
        double ratio = 0.35;
            {
                if (input.cloud->size() > 0) {
                    pcl::PointCloud<pcl::PointXYZ>::Ptr downsampled(new pcl::PointCloud<pcl::PointXYZ>);
                    downsampled->reserve(static_cast<size_t>(input.cloud->size() * ratio));
                    for (size_t i = 0; i < input.cloud->size(); i++) {
                        if (static_cast<double>(rand()) / RAND_MAX < ratio) {
                            downsampled->push_back(input.cloud->at(i));
                        }
                    }
                    // std::cout << "随机降采样前后点云数量：" << input.cloud->size() << " -> " << downsampled->size() << std::endl;
                    *cloud = *downsampled;
                }
            }
        
        pcl::PointCloud<pcl::PointXYZ>::Ptr cloud_copy(new pcl::PointCloud<pcl::PointXYZ>);
        *cloud_copy = *cloud;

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

        // 运行到此处耗时
        auto end = std::chrono::high_resolution_clock::now();
        // std::cout << "平面分割耗时：" << std::chrono::duration_cast<std::chrono::milliseconds>(end - start).count() << " 毫秒" << std::endl;
        
        // 随机+体素+统计滤波组合去噪
        if(input.is_statistical_filter){
            output.error_code = 102; // 进行中：统计滤波
            // 运行到此处耗时
            start = std::chrono::high_resolution_clock::now();
            std::cout << "Start voxel statistical filter denoising..." << std::endl;
            randomVoxelStatisticalFilter(wire_cloud, 0.2f, 0.25f, input.statistical_mean_k, input.statistical_std_dev_mul);
            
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
                                            input.min_cluster_size, 
                                            std::numeric_limits<int>::max(),
                                            planeCloudClu);
        output.error_code = 103; // 进行中：欧氏聚类
        if (euclid_status != 0) {
            return failWithError(input, output, "欧氏聚类失败：EuclideanCluster，稍微增加min_cluster_size值", 2); // 聚类失败
        }
        
        // 合并聚类结果
        pcl::PointCloud<pcl::PointXYZ>::Ptr wire_cloud_clu(new pcl::PointCloud<pcl::PointXYZ>);
        for(int i = 0; i < planeCloudClu.size(); i++){
            *wire_cloud_clu += *planeCloudClu[i];
        }

        // 保存中间结果
        if(input.savePCD && !wire_cloud_clu->empty())
            pcl::io::savePCDFile("out/02_out_all.pcd", *wire_cloud_clu);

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
        int split_status = splitEndClouds(
            wire_cloud_clu, planeOBB,
            input.endWireDirection, input.savePCD,
            large_end_cloud, small_end_cloud, largest_end_cloud);
        output.error_code = 105; // 进行中：端部分割
        if (split_status != 0) {
            return failWithError(input, output, "端部点云分割失败：splitEndClouds；检查endWireDirection端部指向是否正确、检查OBB计算是否正确；", 4);
        }

        if (check_timeout("端部分割")) return Code::ComputeError;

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
            mkdir("out/08_segPlaneClouds", 0755);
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
                                           ori_wire);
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
        if (seg_status != 0) {
            return failWithError(input, output, "路径分割失败：planeSegCloud；减小plane_seg_distance_threshold", 10); // 路径分割失败
        }

        if (check_timeout("路径分割")) return Code::ComputeError;

        // 保存path_0_1
        if(input.savePCD)
            for(int i = 0; i < path_0_1.size(); i++){
                if (!path_0_1[i]->empty())
                    pcl::io::savePCDFile("out/11_path_seg_"+ std::to_string(i) +".pcd", *path_0_1[i]);
            }

        // 聚类连接：对每条路径聚类后按最近点桥接，连成完整路径
        output.error_code = 113; // 进行中：聚类连接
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
        if(planeOBB[4].y < 0){
            planeOBB[4].x = - planeOBB[4].x;
            planeOBB[4].y = - planeOBB[4].y;
            planeOBB[4].z = - planeOBB[4].z;
        }
        std::vector<double> path_dir{planeOBB[4].x, planeOBB[4].y, planeOBB[4].z};
        output.error_code = 114; // 进行中：路径排序/平滑/插值
        sortPath(path_0_1[0], path_dir);
        sortPath(path_0_1[1], path_dir);
        
        // 路径平滑
        cloudMeanFilter(path_0_1[0], 2);
        cloudMeanFilter(path_0_1[1], 2);
        
        // 路径插值
        insert_cloud_same_dis_improved(path_0_1[0], 4, 10);
        insert_cloud_same_dis_improved(path_0_1[1], 4, 10);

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
            mkdir("out/13_ori_wires", 0755);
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
                pcl::PointCloud<pcl::PointXYZ>::Ptr true_wire(new pcl::PointCloud<pcl::PointXYZ>);
                double min_wire_distance = input.min_wire_distance;
                for(int j = 0; j < ori_wire.size(); j++){
                    double current_wire_distance = pcl::euclideanDistance(path_0_1[k]->at(i), ori_wire[j]->at(0));
                    if(current_wire_distance < min_wire_distance){
                        min_wire_distance = current_wire_distance;
                        *true_wire = *ori_wire[j];
                    }
                    if(min_wire_distance < 2)
                        break;
                }

                // 所有线包簇中心都距当前路径点 >=100mm 时 true_wire 为空，
                // 直接跳过该点，避免下方 at(1)/at(2) 越界崩溃（vector::_M_range_check）
                if (true_wire->size() < 3) continue;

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
                if(distance_real_paths[k]->at(i).intensity < mean_distance_real * 0.7){  // 只处理有强度值的点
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
        cloudMeanFilter(path_0_1[0], input.mean_filter_window_size);
        cloudMeanFilter(path_0_1[1], input.mean_filter_window_size);
        
        // 路径插值
        insert_cloud_same_dis_improved(path_0_1[0], 4, input.insert_dis);
        insert_cloud_same_dis_improved(path_0_1[1], 4, input.insert_dis);

        if (check_timeout("平滑插值")) return Code::ComputeError;

        // 合并路径
        output.error_code = 119; // 进行中：合并成环
        pcl::PointCloud<pcl::PointXYZ>::Ptr merged_cloud(new pcl::PointCloud<pcl::PointXYZ>);
        *merged_cloud += *path_0_1[0];
        *merged_cloud += *path_0_1[1];
        
        // cloudKnnMeanFilter(largest_end_centroid_cloud, 3);

        //对largest_end_centroid_cloud进行降采样到10
         voxelDownsample(largest_end_centroid_cloud, 10.0f);

        *merged_cloud += *largest_end_centroid_cloud;

        // 保存合并后的路径点云 merged_cloud（折角修正/平滑前）
        if(input.savePCD && !merged_cloud->empty()){
            pcl::io::savePCDFile("out/16_merged_cloud_raw.pcd", *merged_cloud);
        }

        if (check_timeout("合并成环")) return Code::ComputeError;

        
        // 均值滤波
        cloudKnnMeanFilter(merged_cloud, 2);
        sortNearestCloud(merged_cloud);
        cloudMeanFilter(merged_cloud, input.mean_filter_window_size);

        // 保存平滑排序后的合并路径（折角修正前，16 号族中间态）
        if(input.savePCD && !merged_cloud->empty()){
            pcl::io::savePCDFile("out/16_merged_cloud_smooth.pcd", *merged_cloud);
        }

        // 折角修正：将折点附近最近的 k 个路径点沿折点连线拉向折点（k/参数见 Input）
        // zig_clouds 复用前面 correctZigzagByPlane 处的声明（path_0_Zig + path_1_Zig）
        // zigzag_correct_param>=1 时按 0.99 处理（避免完全拉到位导致折角过尖）
        float zigzag_correct_param_eff = (input.zigzag_correct_param >= 1.0f)
                                            ? 0.99f : input.zigzag_correct_param;
        zigzagCorrectCloud(merged_cloud, zig_clouds,
                           input.zigzag_correct_k, zigzag_correct_param_eff);
        output.error_code = 120; // 进行中：折角修正

        // 保存折角修正后的合并路径（插值前，16 号族中间态）
        if(input.savePCD && !merged_cloud->empty()){
            pcl::io::savePCDFile("out/16_merged_cloud_zigzag.pcd", *merged_cloud);
        }

        if (check_timeout("折角修正")) return Code::ComputeError;

        // cloudKnnMeanFilter(merged_cloud, 2);
        output.error_code = 121; // 进行中：闭环插值
        insert_cloud_same_dis_improved(merged_cloud, 4, input.insert_dis);



        if(input.savePCD && !merged_cloud->empty()){
            pcl::io::savePCDFile("out/17_merged_cloud.pcd", *merged_cloud);
        }

        if (check_timeout("闭环插值")) return Code::ComputeError;

        output.wire_cloud = merged_cloud;

        // 根据 is_clockwise 参数调整 wire_cloud 的旋转方向（判断是否需要倒序输出）
        output.error_code = 122; // 进行中：路径定向
        adjustPathDirection(output.wire_cloud, input.is_clockwise);

        
        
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
        splitLCLCloud(output.wire_cloud, output.paths, input.insert_dis * 1.5, input.node_offset, input.savePCD, output.LCL_cloud);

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
        computePointPath(output.wire_cloud, output.zigzag_points,
                         (output.LCL_cloud.size() > 1) ? output.LCL_cloud[1] : nullptr,
                         input.rect_angle_tol, output.point_path);

        if (check_timeout("点分配路径")) return Code::ComputeError;
        
        // 结束计时
        end = std::chrono::high_resolution_clock::now();
        auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);
        output.processing_time = duration.count();
        
        output.error_code = 0; // 成功：无错误
        return Code::Success;        
        
    } catch (const std::exception& e) {
        std::cerr << "Compute error: " << e.what() << std::endl;
        output.errorString = e.what();
        // 保留"进行中"标记（101~124）定位异常阶段；异常发生在首个标记前时兜底为 99
        if (output.error_code == 0) output.error_code = 99;
        output.errorString += CheckError(input);
        return Code::ComputeError;
    }
}

} // namespace WireDetection