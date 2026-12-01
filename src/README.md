# WIRE_V2 线包路径检测

基于 PCL 的点云处理工具：从激光扫描的 PLY 点云中自动检测线包（wire harness），输出有序的三维路径点，并把路径拆分为「直线段 L1 → 闭合段 C1 → 直线段 L2」。

## 文件结构

| 文件 | 说明 |
|---|---|
| `main.cpp` | 命令行入口：读 PLY → 调 `CalculatePath` → 打印耗时/路径数 → 保存结果 PCD |
| `wire_detection.h` | 对外 API：`Input` / `Output` 参数结构、`Code` 状态码、`CalculatePath` 声明 |
| `wire_detection.cpp` | 全部算法实现 |
| `../ui/` | Qt5 + PCL 可视化测试界面（参数面板/持久化、点云预览、运行测试、结果复选显示） |
| `../determinism_test/` | 确定性测试：CLI 连跑 10 次 md5 对比、UI 行为模拟（读真实 `wire_ui.ini` 连跑 10 次） |

## 主流程（CalculatePath）

1. **入口**：固定随机种子 `std::srand(0)`（保证同一进程内多次调用结果确定）→ 清空 `Output` → 清空重建 `out/` 目录
2. **预处理**：随机降采样 35% → 体素降采样（3×voxel）→ `seg_plane` RANSAC 拟合台面 → `removePointsNearPlane` 剥离平面点得到 `wire_cloud`
3. **去噪**：可选统计滤波 → 体素降采样 → 欧氏聚类并合并
4. **位姿估计**：`computOBB_eigen` 用 PCA 特征向量计算 OBB（`planeOBB[3]`=中心、`[4]`=最长轴、`[5]`/`[6]`=次短轴、`[8]`=包围盒尺寸）
5. **端部处理**：`splitEndClouds` 沿最长轴切出两端各 15%（大端 = `endWireDirection` 指向的一端，小端 = 反方向一端；大端侧再取 10% 作为「大大端」）；`processLargestEndCloud` 切片（按宽度 25mm 裁剪首尾）→ 逐片聚类取最大簇质心 → 输出前逐轴滑动均值滤波（OBB[5] 轴不滤波、OBB[4] 轴与剩余轴半窗口可调）生成收口路径点
6. **找路径**：`findOriPath` 对每个切片聚类，`isOriPath` 判定线包截面（距离阈值基于截面斜边 √(w²+l²)），通过则输出中心点并保留整簇（多线程；结果按线程序号=切片顺序拼接，保证确定性）
7. **分线与排序**：`planeSegCloud` 用 OBB 平面分成两条分支（丢弃距分割面 `plane_seg_distance_threshold` 内的点）；`sortPath` 沿最长轴排序；均值滤波
8. **聚类连接**：`connectClusters` 对每条路径聚类，第一个聚类为基点云，找最近聚类并在最近点对间线性插值桥接（桥接前校验候选聚类边界 k 点是否密集，异常则不桥接），直到全部连通
9. **高度修正**：为每个路径点找最近的原始线包簇，估计真实线宽（>30° 夹角用 `PointDistanceNormal`），对低于均值 0.7 倍的点做 z 补偿
10. **平滑与插值**：均值滤波 → `insert_cloud_same_dis_improved`（先补大间隙，再样条等弧长重采样）
11. **折点检测**：`findZigZag` 找折角（半径→半窗口换算；公垂线中点距折角点 >15mm 或折角不在 [115°,155°] 则删；折角前后分段均值滤波保护折角不模糊）→ `correctZigzagByPlane` 用路径点云拟合平面（RANSAC+PCA 精修）把折点投影到平面（投影距离 <20mm 且按 `zigzag_correct_strength` 强度修正）
12. **合并成环**：两路径 + 大大端质心 → KNN 均值滤波 → `sortNearestCloud` 串成环 → 平滑/插值 → `zigzagCorrectCloud` 把折点附近最近 k 个路径点拉向折点 → `adjustPathDirection` 按 `is_clockwise` 定向
13. **分段**：`splitLCLCloud` 按「到两条直线路径的最近距离」打标签（标签=0/1/2 与 paths[0]/paths[1] 对应），**方向自适应**（检测 C1 块前驱标签判断闭环起点方向，反向时交换 L1/L2 的期望与输出映射），穷举两个分界点使代价最小，应用 `node_offset` 后切成 L1/C1/L2 三段

## 主要输入参数（Input，见 wire_detection.h；默认值为 .h 内默认，UI 会按 wire_ui.ini 持久化覆盖）

| 参数 | 默认值 | 说明 |
|---|---|---|
| `wire_width` / `wire_length` | 10 / 30 | 线包截面尺寸（mm） |
| `endWireDirection` | (0,1,0) | 由中部指向端部折弯的大概方向，决定 OBB 最长轴朝向 |
| `is_clockwise` | 1 | 输出路径在 XY 平面投影的旋转方向 |
| `mean_filter_window_size` | 3 | 路径均值滤波半窗口 |
| `insert_dis` | 15 | 路径插值间距（mm） |
| `node_offset` | 5 | LCL 分段节点偏移（正数把边界点划入 C1） |
| `zigzag_radius` | 80 | 折点检测半径/mm（按点间距10换算半窗口 r） |
| `zigzag_max_bend_dist` | 15 | 折点筛选：公垂线中点距折角点最大距离（超则删） |
| `zigzag_angle_min` / `zigzag_angle_max` | 115 / 155 | 折角范围（度），超出范围删除 |
| `zigzag_correct_k` | 10 | 折角修正：修正折点周围最近 k 个路径点 |
| `zigzag_correct_param` | 0.5 | 拉向折点的强度（0=原位，1=完全折点） |
| `zigzag_correct_strength` | 0.5 | 折点平面投影修正强度（0=原折点，1=投影垂足） |
| `connect_cluster_tolerance` | 90 | 聚类连接：聚类距离阈值 |
| `connect_min_cluster_size` | 1 | 聚类连接：最小聚类点数 |
| `connect_insert_dis` | 10 | 聚类连接：桥接插值间距 |
| `connect_check_k` / `connect_check_max_dist` | 3 / 15 | 聚类连接：桥接前边界校验（最近 k 点彼此最大距离阈值） |
| `largest_end_filter_hw_main` / `_other` | 2 / 1 | 大大端质心逐轴滤波半窗口（0=不滤波；OBB[5] 轴恒不滤波） |
| `voxel_size` | 1.0 | 体素降采样大小 |
| `plane_distance` | 10 | 台面平面分割距离阈值 |
| `cluster_tolerance` | 8 | 欧氏聚类容差 |
| `min_cluster_size` | 1000 | 最小聚类大小 |
| `cut_distance` | 5 | 切片平面间距 |
| `in_cut_plane_distance` | 2.5 | 切片平面内点距离 |
| `statistical_mean_k` / `statistical_std_dev_mul` | 15 / 1.2 | 统计滤波参数 |
| `same_side_min_ratio` | 0.6 | 同一侧点最小比例 |
| `cluster_tolerance_find_ori` | 50 | findOriPath 聚类容差 |
| `min_cluster_size_find_ori` | 0.05×w×l | findOriPath 最小聚类（截面 30×10 时建议 15） |
| `max_cluster_size_find_ori` | 250 | findOriPath 最大聚类 |
| `plane_seg_distance_threshold` | 20 | 两路径分割时跳过距分割面的距离 |
| `remove_plane_distance` | 50 | 平面过滤阈值：正数去下方，负数去上方 |
| `remove_plane_fit_threshold` | 0 | 水平面 RANSAC 拟合阈值；为 0 时不做该过滤 |
make| `rect_angle_tol` | 30 | 点分配路径矩形判定：4 折点内角与 90° 的偏差容差（度） |
| `savePCD` | 1 | 是否保存过程点云 |

## 输出（Output）

- `paths`：两条直线分支路径
- `wires`：每个截面簇（中心点在第 0 位）
- `wire_cloud`：合并、平滑、插值、定向后的最终闭环路径
- `LCL_cloud`：`[L1, C1, L2]` 三段
- `zigzag_points`：修正后的折点（每条路径一个，XYZI，强度=折角）
- `point_path`：点分配路径（4 折点构成近似矩形时输出 39 点，否则空）

## 过程点云（build/out，`savePCD=1` 时）

按执行顺序编号（全部带空点云保护，空时跳过不写）：

| 序号 | 文件 | 内容 |
|---|---|---|
| 01 | `01_voxelOutlierFilter.pcd` | 去噪后的线包点云 |
| 02 | `02_out_all.pcd` | 聚类合并后的线包点云 |
| 03-05 | `03_large_end` / `04_small_end` / `05_largest_end` | 两端 15% 及大端侧 10% |
| 06 | `06_segClouds/segClouds_<i>.pcd` | 大大端全部切片（裁剪前，含被丢弃的首尾） |
| 06 | `06_largest_end_centroid.pcd` | 大大端质心（滤波前） |
| 06 | `06_largest_end_centroid_filtered.pcd` | 大大端质心（逐轴滑动均值滤波后） |
| 07 | `07_largest_end_centroid_cloud.pcd` | 收口质心路径点 |
| 08 | `08_segPlaneClouds/segPlaneClouds_<i>.pcd` | 主点云 + 两端的所有切片 |
| 09 | `09_ori_path_1.pcd` | `findOriPath` 原始中心点 |
| 10 | `10_ori_path_2.pcd` | 平面过滤后的中心点 |
| 11 | `11_path_seg_<i>.pcd` | 平面分割的两条路径 |
| 11 | `11_path_seg_connected_<i>.pcd` | 聚类连接后的两条路径 |
| 12 | `12_bend_curvature_<i>.pcd` | 每点弯曲度（XYZI，强度=局部残差） |
| 12 | `12_bend_points_prefilter_<i>.pcd` | 筛选前的折点（阈值判断前） |
| 12 | `12_zigzag_path_<i>.pcd` | 筛选后的折点（XYZI，强度=折角=线包内侧角） |
| 12 | `12_zigzag_plane_inliers.pcd` | 折点平面修正的拟合平面内点 |
| 12 | `12_zigzag_path_<i>_corrected.pcd` | 平面投影修正后的折点 |
| 13 | `13_ori_wires/ori_wire_<i>.pcd` | 线包截面簇（findOriPath 结果，每簇中心点在第 0 位） |
| 14 | `14_distance_real_path_<i>.pcd` | 带线宽强度的路径（XYZI，高度修正前） |
| 15 | `15_path_<i>.pcd` | 高度修正后的两条路径 |
| 16 | `16_merged_cloud_raw.pcd` | 合并成环的原始点云（平滑前） |
| 16 | `16_merged_cloud_smooth.pcd` | 平滑排序后（折角修正前） |
| 16 | `16_merged_cloud_zigzag.pcd` | 折角修正后（插值前） |
| 17 | `17_merged_cloud.pcd` | 合并成环、平滑、折角修正、插值后 |
| 18 | `18_splitLCL_label_{L1,C1,L2}.pcd` | LCL 初步距离分类（未寻优） |
| 19 | `19_LCL_cloud_<i>.pcd` | LCL 最终分段结果 |

`main.cpp` 额外保存最终结果：`mian_out_<i>.pcd`（两条分支）、`mian_wire_cloud.pcd`（闭环）、`mian_LCL_cloud_<i>.pcd`（三段）。

## 确定性说明

- `CalculatePath` 入口 `std::srand(0)` 固定随机种子 + `findOriPath` 多线程结果按线程序号（=切片顺序）拼接 → **同一输入、同一参数下重复运行结果逐位一致**（CLI 与 UI 连续点击均验证通过，见 `determinism_test/`）。
- 随机降采样用 `rand()`（固定种子序列），与数据集无关。

## UI（../ui）

Qt5 + QVTKWidget 内嵌 PCL 可视化：

- 参数面板覆盖全部 `Input` 字段，`wire_ui.ini` 持久化（启动加载、运行时保存）
- 选择点云自动预览（体素 2.0 降采样，点大小 1）
- 【运行测试】后台线程执行 `CalculatePath`，按勾选显示 路径/闭环/LCL/折点（点大小 10，不同颜色）
- 【清空预览区】一键移除所有点云；右下角 XYZ 三色坐标系指示
- 默认打开目录：容器内 `/mnt/code/WIRE_V2/build`（Windows 本机回退 `C:/CODE/WIRE_V2/build`）

## 已知注意事项

- 大量阈值与数据集强相关（0.35 采样、+Y 夹角 30°、均值 0.7 倍、0.4 补偿系数、`sortNearestCloud` 220mm、折角范围 115°~155° 等）。
- `splitLCLCloud` 内部分类用 KdTree 的 `nearestKSearch`，返回的是**平方距离**，与 `insert_dis * 2.0` 比较时实际生效半径为 √(2×insert_dis)。
- `findZigZag` 公垂线中点对平缓 3D 曲线会外推偏离路径（已被 15mm 距离筛选兜底）；两侧直线取"紧贴折角、仅排除前后各 2 个点"。
- `build/` 与 `determinism_test/build/` 是 Linux/WSL 的 Unix Makefiles 配置，Windows 本机需另行配置构建环境。
