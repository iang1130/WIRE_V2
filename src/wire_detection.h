#ifndef WIRE_DETECTION_H
#define WIRE_DETECTION_H

// 包含PCL点云库必要头文件
#include <pcl/point_types.h>
#include <pcl/point_cloud.h>
// 标准库依赖
#include <string>
#include <vector>
#include <Eigen/Core>

// 命名空间隔离，避免命名冲突
namespace WireDetection {

/**
 * @brief 线包检测函数返回状态码
 */
enum class Code {
    Success = 0,         // 检测成功
    InvalidInput = -1,   // 输入参数无效（如点云为空）
    ComputeError = -2    // 计算过程出错
};

/**
 * @brief 线包检测函数输入参数结构体
 */
struct Input {
    // 输入点云
    pcl::PointCloud<pcl::PointXYZ>::Ptr cloud;

    // isOriPath 参数（带包形状控制判断阈值；已经测试过两种线包分别是10*20的和10*28的）
    // float wire_width = 10.0f;    // 线包截面宽度/mm
    // float wire_length = 20.0f;    // 线包截面长度/mm
    float wire_width = 10.0f;    // 线包截面宽度/mm
    float wire_length = 28.0f;    // 线包截面长度/mm

    // 端部方向向量（由中部指向端部折弯的大概方向，根据工件摆放方位修改），控制闭合段位置；
    // splitEndClouds 判定该向量指向的一端为大端，反方向一端为小端）
    // Eigen::Vector3f endWireDirection = Eigen::Vector3f(1, 0, 0);
    Eigen::Vector3f endWireDirection = Eigen::Vector3f(0, 1, 0);

    // 顺时针或者逆时针（路径在XY平面的投影的旋转方向，右手定则，+Z轴为顺时针，-Z轴为逆时针，顺时针为1，逆时针为0）
    bool is_clockwise =1;

    // 输入点云是否进行体素统计滤波
    bool is_statistical_filter = 1;

    // 生成路径均值滤波半窗口大小
    int mean_filter_window_size = 3;

    // 生成路径插值参数
    float insert_dis = 15.0f; // 插值距离阈值
    

    // LCL_cloud 分段节点偏移量（正数时向直线段偏移）
    // 例如 =5 时，将 L1 末尾 5 个点、L2 开头 5 个点划归到闭合段 C1
    int node_offset =5;

    // 折角修正参数（将折点附近的 k 个最近路径点沿折点连线线性拉向折点）
    int zigzag_correct_k = 10;       // 修正点数：修正折点周围最近的 k 个路径点
    float zigzag_correct_param = 0.5f;   // 修正参数：0=路径原位不进行修正，1=完全折点，0.5=中点（线性插值）
    float zigzag_correct_strength = 0.5f; // 折点平面投影修正强度：0=保留原折点，1=投影到平面垂足（线性插值）
    float zigzag_radius = 80.0f;          // 折点检测半径/mm（按点间距10换算半窗口 r，即默认 r=5）
    float zigzag_max_bend_dist = 15.0f;   // 折点筛选：公垂线中点距折角点最大距离（超则删）
    float zigzag_angle_min = 115.0f;      // 折角下限（度），超出范围删除
    float zigzag_angle_max = 155.0f;      // 折角上限（度），超出范围删除
    float rect_angle_tol = 30.0f;         // 点分配路径矩形判定：内角与 90° 偏差容差（度）
    

    // 基本参数 不建议修改 调试阶段可修改
    float voxel_size = 1.0f;       // 降采样体素大小
    float plane_distance = 10.0f;  // 平面分割距离阈值
    float cluster_tolerance = 8.0f; // 聚类容差
    int min_cluster_size = 1000;   // 最小聚类大小
    float cut_distance = 5.0f; // 切片平面距离
    float in_cut_plane_distance = 2.5f;   // 切片平面内点距离
    
    int statistical_mean_k = 15;     // 统计滤波近邻点数量
    float statistical_std_dev_mul = 1.2f; // 统计滤波标准差倍数阈值
    
    // 比例阈值参数
    float same_side_min_ratio = 0.6f;  // 同一侧点最小比例
    
    // findOriPath EuclideanCluster参数
    float cluster_tolerance_find_ori = 60.0f; // 寻找原始带包时的聚类容差,如果在夹具附近出现较大干扰,建议增加此值,如60.0f，去除附近点；如果线圈较小，干扰较少，可以减少此值增大精度，示例 20.0f；
    int min_cluster_size_find_ori = 0.05 * wire_width * wire_length ;      // 寻找原始带包时的最小聚类大小,当截面长宽为30*10的时候此值建议为15
    int max_cluster_size_find_ori = 250;     // 寻找原始带包时的最大聚类大小
    
    // planeSegCloud参数
    float plane_seg_distance_threshold = 20.0f; // 两路径分割时跳过的距离阈值

    // 聚类连接参数（将 path_0_1 内聚类按最近点桥接连成完整路径）
    float connect_cluster_tolerance = 90.0f; // 聚类连接：聚类距离阈值
    int connect_min_cluster_size = 1;        // 聚类连接：最小聚类点数
    float connect_insert_dis = 10.0f;        // 聚类连接：桥接线性插值间距
    int connect_check_k = 3;                 // 聚类连接：桥接前边界校验的最近点数（<=0 则不校验）
    float connect_check_max_dist = 15.0f;    // 聚类连接：边界校验点彼此最大距离阈值

    // removePointsBelowPlane参数
    // 平面过滤距离阈值：正数时去除平面下方距离大于该值的点；
    // 负数时去除平面上方距离大于 |该值| 的点；0 时保留平面上方及平面上的点
    float remove_plane_distance = 50.0f;
    // 拟合水平面时的 RANSAC 内点距离阈值；为 0 时不进行该过滤；线圈下方有较多干扰时打开（打开时建议阈值10）
    float remove_plane_fit_threshold = 0.0f;

    // 大大端质心点云逐轴滑动均值滤波半窗口（0=不滤波）
    int largest_end_filter_hw_main = 2;   // 最长轴(planeOBB[4])主导轴的半窗口
    int largest_end_filter_hw_other = 1;  // 剩余轴的半窗口（planeOBB[5]主导轴恒为0不滤波）

    // 寻找最近线包簇的距离阈值（mm）；路径点距所有线包簇中心超过该值时跳过该点
    float min_wire_distance = 100.0f;

    // 节点检查式超时阈值（ms）：非正数关闭超时检查
    float timeout_ms = 20000.0f;

    // 是否保存过程点云
    bool savePCD = 1;  

    // 长线包要求四个折点、有效的 39 点分配和完整收口。非此类工件可关闭。
    bool check_long_path = true;

    // 总开关。开启时在直线段上测量截面。关闭时沿用旧尺度校准流程，忽略下项。
    bool auto_correct_section = true;
    // 仅在自动测量开启时有效。true 跳过内置规格，实测不足时保留参考值。
    // false 允许兼容旧规格，在证据匹配时采用内置宽长。
    bool nonstandard_section = true;
};

/**
 * @brief 线包检测函数输出结果结构体
 */
struct Output {
    // 检测到的路径点云
    std::vector<pcl::PointCloud<pcl::PointXYZ>::Ptr> paths;
    
    // 检测到的线包点云（包含center_point）
    std::vector<pcl::PointCloud<pcl::PointXYZ>::Ptr> wires;

    // 检测到的带有端部折弯部分的线包路径
    pcl::PointCloud<pcl::PointXYZ>::Ptr wire_cloud;
    
    // 分成直线段 闭合段 直线段
    std::vector<pcl::PointCloud<pcl::PointXYZ>::Ptr> LCL_cloud;

    // 修正后的折点（每条路径至多两个，XYZI，强度=折角，对应 12_zigzag_path_*_corrected.pcd）
    std::vector<pcl::PointCloud<pcl::PointXYZI>::Ptr> zigzag_points;

    // 点分配路径
    pcl::PointCloud<pcl::PointXYZ>::Ptr point_path;

    // 错误提示
    std::string errorString;
    // 错误代码 0=无错误；1~14=已知失败阶段（1=平面分割 2=欧氏聚类 3=包围盒 4=端部分割 5/6/7=纵向/大端/小端切片
    // 8=收口路径 9=找路径 10=分支不足 11=找折点 12=形状校验失败 13=LCL分段退化 14=最终路径偏离图纸轮廓）
    // 100=输入无效；99=未设标记的异常
    // 101~124=异常发生时的"进行中"阶段标记（101=平面分割 102=统计滤波 103=聚类 104=OBB 105=端部分割
    // 106/107/108=切片 109=收口 110=找路径 111=平面过滤 112=路径分割 113=聚类连接 114=排序/平滑/插值
    // 115=找折点 116=折点修正 117=高度修正 118=平滑插值 119=合并成环 120=折角修正 121=闭环插值
    // 122=定向 123=LCL分段 124=点分配路径）；200=处理超时（节点检查式，>20000ms 中止）
    int error_code = 0;
    
    // 预留扩展结果
    float processing_time = 0.0f;   // 处理时间（毫秒）
    int path_count = 0;             // 检测到的路径数量
    // 本次采用的截面（mm），未进入截面判定时为 0。不会改写调用方的 Input。
    float section_width = 0, section_length = 0;
    // 多片实测的可见边长（mm），0 表示证据不足。与工艺标称尺寸可能不同。
    float fit_width = 0, fit_length = 0;
    int fit_slices = 0;
    bool fit_precise = false; // 双侧低残差且片间离散小，允许扩展斜切面的候选范围
    std::string fit_source; // measured / calibrated / manual / disabled
};

/**
 * @brief 线包检测核心函数
 * @param input 输入参数
 * @param output 输出结果
 * @return Code 检测状态码
 */
Code CalculatePath(const Input& input, Output& output);

} // namespace WireDetection

#endif // WIRE_DETECTION_H
