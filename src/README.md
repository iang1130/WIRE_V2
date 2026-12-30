# WIRE_V2 线包路径检测

从激光扫描的 PLY 点云中检测线包，输出按行进顺序排列的三维路径点。工件中部是两条近似平行的长直线，两端有斜臂。路径在 `endWireDirection` 指向的大端收口，小端留有两个自由端。不要再将末点连回首点。

## 文件结构

| 文件 | 说明 |
|---|---|
| `main.cpp` | 命令行入口：读 PLY → 调 `CalculatePath` → 打印耗时/路径数 → 保存结果 PCD |
| `wire_detection.h` | 对外 API：`Input` / `Output` 参数结构、`Code` 状态码、`CalculatePath` 声明 |
| `wire_detection.cpp` | 点云预处理、截面检测、双直线拟合、夹具剔除、转角恢复、路径分段与完整性检查 |
| `../tests/` | 合成几何测试、真实 PLY 批量回归 |
| `../ui/` | Qt5 + PCL 可视化测试界面（参数面板/持久化、点云预览、运行测试、结果复选显示） |
| `../determinism_test/` | 确定性测试：CLI 连跑 10 次 md5 对比、UI 行为模拟（读真实 `wire_ui.ini` 连跑 10 次） |

## 在其他项目中使用

只需成对替换 `wire_detection.h` 与 `wire_detection.cpp`，将后者作为一个源文件编译一次，使用新头文件重新编译调用方。沿用原有的 `WireDetection::CalculatePath(const Input&, Output&)` 接口。几何检查、缺口恢复和二次计算均在实现文件内部完成，不需要项目的主程序、UI、参数说明文件或测试代码。

```cpp
#include "wire_detection.h"

// 示例调用方，坐标单位为 mm。
bool detectWire(const pcl::PointCloud<pcl::PointXYZ>::Ptr& cloud,
                WireDetection::Output& output) {
    WireDetection::Input input;
    input.cloud = cloud;
    input.savePCD = false;  // 只使用内存结果时关闭过程文件输出
    return WireDetection::CalculatePath(input, output) == WireDetection::Code::Success;
}
```

成功后从 `output.wire_cloud` 取合并路径，使用 `output.point_path` 前检查点数。失败时读取 `output.error_code` 和 `output.errorString`。

已在独立 C++14 工程验证。依赖 PCL、Eigen、线程库和 Boost.Filesystem。本地 PCL 的 `${PCL_LIBRARIES}` 已包含 Boost.Filesystem，若其他环境未传递链接该库，需显式链接 `Boost::filesystem`。默认算法无需 Qt 或 PCL 可视化模块。仅维护内部交互选点工具时才需要定义 `WIRE_DETECTION_ENABLE_POINT_PICKER` 并链接 PCL 可视化模块。

从更早版本迁移时，建议按成员名设置 `Input`，核对 `endWireDirection`（默认 +Y）、`timeout_ms`（默认 20000）和 `check_long_path`（默认开启）。请勿将旧版二进制对象与新头文件混用。

## 截面尺寸与端部扫描

工人按线包短边、长边填写 `wire_width`、`wire_length`，单位为 mm。它们是截面尺寸，和整件长度无关。可先用手量值。命令行支持在文件名后依次传入宽、高，省略时仍用 10 × 28。默认的截面簇最小点数在构造时为 14，后改宽、高不会重新计算这个字段。

```bash
./build/wire build/0.ply 8 20
./build/wire build/tapecloud.ply 8 15
```

| 现场情况 | 处理与复核 |
|---|---|
| 主干截面尺寸有测量误差 | 在中段双侧抽取横截面，使用最远点对距离的稳健分位数评估对角尺度。证据不足时保留输入值。短件按实测尺度及输入宽高比确定筛选阈值。接近默认规格、截面支持一致的长件沿用标定阈值。 |
| 一端缺扫，另一端收拢完整 | 先看两端横向连续性。方向提示与长轴近乎垂直时允许按实测收口定向。明确方向仍优先。保留敞开端，不补造另一段收口或 39 点。 |
| 小件转角容易被跨过 | 将俯视投影按长宽比归一化后分扇区，按局部径向和高度聚类。两臂覆盖率、连续性和双直线拟合合格后才替换纵切分支。短件限制平滑半窗，检查两端是否仍有扫描支撑。 |
| 收口臂高度有偏差 | 长件用相邻侧壁可见的截面估计高度，仅对连续偏高区域作限幅、限坡修正。短件在邻近完整截面同向偏移时双向调整。最终高度修正针对合并路径，后续分段及分配以此为准。 |
| 闭合段弧顶内缩 | 在局部切向分箱，同时核对内外边界和相邻截面。只有连续三片支持时才修正内缩部分。单个突出点、层间断开或边界不足时保留原路径。 |
| 短件未能分配 39 点 | 扇区切片成功后，用短件尺度在有序路径上重新核对四角。在角点与闭合段仅隔一步时仍能沿折线按弧长分配。缺少完整四角时仅保留路径。 |

日志中的 `Section: measured` 为估计的对角尺度，0 表示证据不足。`effective` 是内部阈值采用的宽高。`open` 标记单侧敞开，`compact` 表示候选小件，`radial slices` 表示扇区提取已采用。`max dz` 表示收口臂高度的最大调整量。`cap advance` 表示修正前后弧顶沿工件长轴的投影差，单位 mm，仅在采用修正时输出。弧顶可能从原路径点移到相邻点，因此该值与单个路径点的最大位移含义不同。以上均不改写调用方传入的参数。

报告中的 R01、R02、R11、R17 采用 8 × 20，R18、R19 采用 8 × 15，其余采用 10 × 28。工件编号仅用于测试配置。可在项目根目录运行 `python3 tests/section_sweep.py build/wire build build/section_check`，按报告中的 19 份原始文件顺序对重点件交叉改变宽度 ±1、高度 ±2，并对两个非默认规格复跑 10 × 28。使用独立的新输出目录。

## 主流程（CalculatePath）

1. **入口**：固定随机种子 `std::srand(0)`，清空 `Output`。开启过程输出时只清理 `out/` 中本程序命名的 PCD，保留其他文件。并行运行多个实例时使用独立工作目录。
2. **预处理**：随机降采样 35% → 体素降采样（3×voxel）→ `seg_plane` RANSAC 拟合台面 → `removePointsNearPlane` 剥离平面点得到 `wire_cloud`
3. **去噪**：可选统计滤波 → 体素降采样 → 欧氏聚类并合并
4. **位姿估计**：`computOBB_eigen` 用 PCA 特征向量计算 OBB（`planeOBB[3]`=中心、`[4]`=最长轴、`[5]`/`[6]`=次短轴、`[8]`=包围盒尺寸）
5. **端部处理**：`splitEndClouds` 沿最长轴切出两端各 15%（大端 = `endWireDirection` 指向的一端，小端 = 反方向一端；大端侧再取 10% 作为「大大端」）；`processLargestEndCloud` 切片（按宽度 25mm 裁剪首尾）→ 逐片聚类取最大簇质心 → 输出前逐轴滑动均值滤波（OBB[5] 轴不滤波、OBB[4] 轴与剩余轴半窗口可调）生成收口路径点
6. **找路径**：`findOriPath` 对切片聚类。`isOriPath` 按截面斜边 √(w²+l²) 约束尺寸。保留中心点和最远点对，按切片顺序合并多线程结果，再去除中心点的小簇。
7. **分线与形状检查**：`planeSegCloud` 用 OBB 平面分成两条分支，丢弃距分割面 `plane_seg_distance_threshold` 内的点。`ShapeGuard` 在任何桥接和平滑前检查真实截面，详见下节。
8. **聚类连接**：`connectClusters` 对每条路径聚类，第一个聚类为基点云，找最近聚类并在最近点对间线性插值桥接（桥接前校验候选聚类边界 k 点是否密集，异常则不桥接），直到全部连通
9. **排序与插值**：沿最长轴排序，检查剩余缺口，平滑并按 10 mm 重采样。
10. **折点检测**：`findZigZag` 按曲率依次验证候选。默认要求公垂线中点距折角点不超过 15 mm，折角在 [115°,155°]。未通过的候选不占两处折点的名额。`correctZigzagByPlane` 对投影距离小于 25 mm 的折点按 `zigzag_correct_strength` 修正。
11. **高度修正**：为每个路径点找最近的原始线包簇，估计实际截面跨度。仅对有效且低于均值 0.7 倍的点做 Z 补偿。超过 `min_wire_distance` 没有匹配的点保留原高度。平滑后按 `insert_dis` 重新等弧长采样。
12. **合并成环**：两路径 + 大大端质心 → KNN 均值滤波 → `sortNearestCloud` 串成环 → 平滑/插值 → `zigzagCorrectCloud` 把折点附近最近 k 个路径点拉向折点 → `adjustPathDirection` 按 `is_clockwise` 定向
13. **分段**：`splitLCLCloud` 按到两条分支的距离打标签，同时比较 L1→C1→L2 与 L2→C1→L1。用前缀计数在线性时间内选择标签错配最少的分界点，再应用 `node_offset`。L1、L2 始终分别对应 `paths[0]`、`paths[1]`，实际行进顺序以 `wire_cloud` 为准。
14. **分配与整体验证**。按折点、收口首尾分配 39 点。对长线包执行下述完整性检查，必要时重算一次。

## 闭合段精度与短件分配

合并路径插值和收口臂高度修正后，`refineCap` 以长轴投影最远的路径点为原点，从前后两点的连线中去掉长轴分量，得到局部切向。以本轮截面对角线 D 为尺度，每隔 D/4 取一片去噪扫描。用轴向第 3 和第 97 百分位估计内外沿，稀疏时至少去掉两个方向各一个极值。片内还要检查点数、跨度和最大空隙。连续三片的外缘和中点都支持内缩时，对比原折线在各片横坐标处的位置，沿长轴逐点修正。修正量随观测支撑变化，最大不超过 0.82D。局部重新分配超长步距时固定弧顶和路径点数，步距检查失败就放弃本次修正。

直线接斜臂的转角由 `centerShoulders` 单独复核。根据路径的 XY 有向面积判断内外侧，按弧长找转向明显的区域。沿局部切向取薄片，按水平法向的第 2、98 百分位估计两侧边界，检查点数、宽高和点带间隙。中心偏差超过 0.11D 且另一处相隔至少 0.4D 的截面支持同向偏差才启动。缺扫、明显分层、已居中或向外偏的截面不移动，修正也不跨过它们。仅平滑位移量并限制其变化率，水平位移上限为 0.26D，保留原高度、自由端、弧顶和点数。若相邻步距超限或出现折返，撤销这次转角修正。日志中的 `Section: shoulder shift` 为本轮最大位移，单位 mm。

为避免弧顶或转角修正改变分段，LCL 距离标签沿用修正前的对应点，三段坐标与分配点取自修正后的路径。原始点云只有部分表面可见，截面中点用于比较内缩趋势，绝对中心误差仍需实物标定。

对扇区切片成功的完整短件，`compactPointPath` 在 C1 两侧分别按约 2.5D 弧长观察转角。用弧顶调整后、转角居中前的路径选定四个点号，避免相邻转角评分互换时分配点跳动。再用最终路径核对四角位置、同向转折、矩形内角和双直线平行性。通过后沿折线依次分配 6、3、6、9、6、3、6 点，第 16 和第 24 点为 C1 首尾（从 1 计数）。短过渡段的工艺点距可能小于 `insert_dis`，后者控制合并路径步距。使用时先核对 `point_path` 是否存在并恰有 39 点。

## 收口下方的独立夹具与稀疏斜臂

这些检查都在 `wire_detection.cpp`，沿用原 `Input` 和 `Output`，无需附加头文件。下文 D 为输入或经截面校准后的对角线长度。

- 收口方向明确、法向与 Z 轴基本一致时，检查原始欧氏簇。主体轴向覆盖至少 90%，收口两侧均有实测支撑时，才考虑删除完全位于收口外侧 15% 的短簇。该簇的中位高度须比收口低至少 1.2D，且距主簇最近点超过 D。夹具与线包相接、主簇断裂或方向不可靠时，保留原候选。
- 日志 `Section: excluded end fixtures` 给出排除的簇数。检测到独立夹具并进入密集重算时，按两条实测直线之间的中面重新分配原候选截面，保留 `plane_seg_distance_threshold` 隔离带。短支受平滑影响而严重内缩时，只在原分支方向和沿途扫描一致时恢复其端点。
- 重算只靠单侧投票找回直线且一条收口斜臂缺少截面时，检查另一臂、两个开口和收口。若实测支持足够，从原始扫描重切四臂。每臂需至少 10 个连续有效截面，跨越至少 4D，且通过弯点和整体校验。日志 `Shape check: sparse arm returns` 给出用于支持检查的实测回波数。
- 对 12 × 40 mm 附近的输入，宽度偏差不超过 1 mm、高度不超过 2 mm 且中段两侧截面测量支持该规格时，内部统一使用 12 × 40 mm。有效测量尺度须介于标称对角线的 85% 至 112%。这样可减少手量误差导致的长件检查切换。操作时仍应输入实际截面规格。

## 夹具附近的转角缺口

12 月 25 日的两次扫描中，夹具使部分截面尺寸超限，少数有效中心又被小簇过滤丢弃。原逻辑即使跳过了聚类桥接，后面的均值和样条也会跨越缺口，导致直线提前向内弯、侧视高度提前变化。仅检查折角角度和分配点数无法发现这类错误。

设 D 为本轮内部截面的对角线长度。以下判断只使用工件局部坐标与实测点，不依赖文件名、机器人坐标原点或固定工件长度。

对于明显缺失的整条斜臂，先检查两支开口端的轴向位置差。如果有效轴向跨度至少为 10D，端差同时达到 4D 和跨度的 12%，则在聚类前点云的缺失区域用双倍切片间距和厚度重新提取连续截面。重新切片后要求端差不超过 3D，且下述双线模型拟合成功。日志中的 `resliced=1` 表示执行了此步骤，后续近邻搜索使用 `11_reslice_scan.pcd`。

1. 取聚类点云沿 OBB 长轴的中间 50%。每支先按横向、高度中位数筛选，再拟合三维直线。要求每支至少 8 个内点、覆盖中点两侧，两线近似平行且相距至少 3D。支撑不足时跳过模型修复，保留原提取流程和基本退化检查。
2. 在有内点夹住的中段剔除偏离直线的截面。端部纵横切片重复时，只有同位置另有更可信的实测截面，才剔除向外突出的候选。
3. 长缺口的内端仍在直线附近、外端已朝另一支收拢时，联合横向和高度偏移，沿主线搜索折弯位置。按切片间距在直连线和各折线路径上采样，查询 `02_out_all` 的第三近邻，按 P90 加一半最大距离评分。只有评分至少降低 20%、P90 不超过 0.5D 且最大值不超过 D 才接受修复。若直连线 P90 超过 0.7D 且没有可靠替代方案，则返回错误 12。
4. 小端两支相差至少 2D 时，尝试找回小簇过滤前的实测截面。需有两个同向、同侧候选且沿途扫描支持充分。开启额外平面过滤时不恢复，以免重新引入被过滤的点。
5. 最终检查有限坐标。双线模型成立时还检查两支的中段覆盖、偏移及已恢复的折弯是否在平滑后保留。修复发生时日志中的 `corners`、`tips`、`rejected` 分别统计恢复的转角数、恢复的自由端数、剔除的截面数。

调用方必须先检查 `Code::Success`。错误 10 表示分支不足，12 表示缺口缺乏支持或最终形状异常，13 表示分段退化。39 点仅在四个折点满足矩形条件时生成。扫描近邻也可能来自夹具，最邻近距离不能代表中心线精度。上机前仍需检查工件坐标、夹具间隙和实际走带位置。

## 合并路径的局部截面配准

等距插值后，在路径切向的法平面内投影扫描点，按网格等权拟合可旋转的矩形轮廓。原始输入不超过 100 万点时使用原始扫描，更大时使用聚类后的线包点云。短件和开口扫描保留各自的修正流程。

- 仍按毫米输入 `wire_width` 和 `wire_length`。至少 6 个较完整的截面能支持估计时，依据可见边长修正本件的外形尺寸。日志 `Section: registered` 中的尺寸只用于配准，`max shift` 是候选修正量。
- 顶面和侧面同时可辨时分别定位。单面可辨时只沿该面的法向调整。仅处理连续至少 3 个方向相符的截面，限制相邻修正向量的变化，保留直线、折弯与点序检查。配准未通过形状检查时退回原候选。
- 收口出现横跨两臂的宽弦时，检查过滤点云的缺口和原始外缘，连续回波支持充分才局部重采样。陡峭自由端在密集重算时另行核对至少 9 个连续切片，末 5 片须同时支持顶面和侧壁。两种端部修正分别记录为 `cap recovery` 和 `free tip shift`，可改变路径长度，自由端可改变点数。使用更新的合并路径、L1/C1/L2 和 39 点输出，原始候选截面仅用于诊断。

## 长线包的完整性检查与重算

默认开启 `check_long_path`。若去噪后的点云沿工件长轴跨度至少为 28D，且该轴与指定端部方向的夹角余弦大于 0.75，程序按具有四个折弯、两个自由端和一处收口的长线包处理。D 是截面对角线。其他形状可在调用参数或 UI 中关闭此项，基本退化检查仍生效。

- 平滑前检查自由端相邻截面跳变。输出前重新拟合中段双直线，检查折点到直线的偏离、折点分布、端部方向和轴向折返。沿路径检查扫描第三近邻，直线中部可容许短时缺测，收口和斜臂需有扫描支撑。长线包必须有 39 个有限分配点，投影到有序折线后严格递增，偏离不得超过设定步距的 10%。
- 首轮在收口处理到最终检查之间报错 8～13 时，启动 `Dense retry`。启用统计滤波时，重算保留初次 35% 采样，跳过第二次随机删点，改用 `2 × voxel_size` 体素和统计滤波。全局最小簇点数取 `min(min_cluster_size, 150)`。若仍报 12 且原始输入小于 100 万点，再用 70% 采样复核一次，记录为 `Sparse support retry`。各轮共用 `timeout_ms`，过程文件反映最后一轮。
- 重算时，若一条主线缺少完整截面，利用另一侧方向和本侧实测候选，在中部轴向分 24 区投票。每区最多一票，至少 12 区有足够观测才尝试重拟合。剔除大幅偏离的夹具底座。利用各斜臂跨切片的斜率和中位截距反推折点，校验角度、截面数量和沿途扫描支撑。无法同时确定两端时保留原有局部桥接判断。
- 对开口端比较轴向和横向两个投影。若某端沿长轴比对侧后退超过 0.5D，距双直线中面的距离比对侧大 1D 以上，且两项差值的合成长度超过 1.5D，则首轮要求重算。单方向错位允许保留。
- 重算的收口横切片须与两支末端的高度范围相符。重算或重新切片时，按工件长轴为开口端保留 5% 边界。两轮同侧端点接近、切向一致时，用首轮端点限制额外延伸，这项修正最多一个插值步距。若一支明显偏短，限制合并平滑造成的额外缩短，仅使用合并前本支已覆盖的线段。高密度重算增加耗时，仍失败时清空路径并返回错误。关闭 `savePCD` 时失败不会再自动启动额外的诊断计算。

## 主要输入参数（Input，见 wire_detection.h；默认值为 .h 内默认，UI 会按 wire_ui.ini 持久化覆盖）

| 参数 | 默认值 | 说明 |
|---|---|---|
| `wire_width` / `wire_length` | 10 / 28 | 线包截面尺寸（mm） |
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
| `cluster_tolerance_find_ori` | 60 | findOriPath 聚类容差 |
| `min_cluster_size_find_ori` | 0.05×w×l | findOriPath 最小聚类（截面 30×10 时建议 15） |
| `max_cluster_size_find_ori` | 250 | findOriPath 最大聚类 |
| `plane_seg_distance_threshold` | 20 | 两路径分割时跳过距分割面的距离 |
| `remove_plane_distance` | 50 | 平面过滤阈值：正数去下方，负数去上方 |
| `remove_plane_fit_threshold` | 0 | 水平面 RANSAC 拟合阈值；为 0 时不做该过滤 |
| `rect_angle_tol` | 30 | 点分配路径矩形判定：4 折点内角与 90° 的偏差容差（度） |
| `min_wire_distance` | 100 | 高度修正的最大匹配距离（mm） |
| `timeout_ms` | 20000 | 算法总耗时上限（ms），非正数关闭超时检查 |
| `savePCD` | 1 | 是否保存过程点云 |
| `check_long_path` | 1 | 启用长线包的四折点、收口、39 点及扫描支撑检查与重算 |

## 输出（Output）

- `paths`：两条直线分支路径
- `wires`：每个截面簇（中心点在第 0 位）
- `wire_cloud`：合并、平滑、插值、定向后的最终有序路径，小端开口
- `LCL_cloud`：`[L1, C1, L2]` 三段
- `zigzag_points`：修正后的折点（每条路径至多两个，XYZI，强度=折角）
- `point_path`：点分配路径（4 折点构成近似矩形时输出 39 点，否则空）

## 过程点云（build/out，`savePCD=1` 时）

按执行顺序编号（全部带空点云保护，空时跳过不写）：

| 序号 | 文件 | 内容 |
|---|---|---|
| 01 | `01_voxelOutlierFilter.pcd` | 去噪后的线包点云 |
| 02 | `02_out_all.pcd` | 聚类合并并排除符合条件的独立夹具后，实际用于切片的扫描点 |
| 03-05 | `03_large_end` / `04_small_end` / `05_largest_end` | 两端 15% 及大端侧 10% |
| 06 | `06_segClouds/segClouds_<i>.pcd` | 大大端全部切片（裁剪前，含被丢弃的首尾） |
| 06 | `06_largest_end_centroid.pcd` | 大大端质心（滤波前） |
| 06 | `06_largest_end_centroid_filtered.pcd` | 大大端质心（逐轴滑动均值滤波后） |
| 07 | `07_largest_end_centroid_cloud.pcd` | 收口质心路径点 |
| 08 | `08_segPlaneClouds/segPlaneClouds_<i>.pcd` | 主点云 + 两端的所有切片 |
| 09 | `09_ori_path_1.pcd` | `findOriPath` 原始中心点 |
| 10 | `10_ori_path_2.pcd` | 平面过滤后的中心点 |
| 11 | `11_path_seg_<i>.pcd` | 平面分割的两条路径 |
| 11 | `11_reslice_scan.pcd` | 重切时的扫描支持集。稀疏斜臂恢复后还包括从原始输入找回的实测点 |
| 11 | `11_path_seg_shape_<i>.pcd` | 形状修复后、聚类连接前的两条路径，仅发生修复或剔除时保存 |
| 11 | `11_path_seg_connected_<i>.pcd` | 聚类连接后的两条路径 |
| 11 | `11_path_seg_corrected_inserted_<i>.pcd` | 排序、补采、平滑和 10 mm 重采样后 |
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

`main.cpp` 沿用现有输出名 `mian_paths_<i>.pcd`（两条分支）、`mian_wire_cloud.pcd`（有序路径）、`mian_LCL_cloud_<i>.pcd`（三段）、`mian_point_path.pcd`（可选 39 点）。

## 编译与离线回归

在项目根目录运行以下命令。本地使用 Linux 容器中的 PCL 1.12、Boost.Filesystem、Eigen、CMake。批量回归脚本依赖 Python 3 和 NumPy，每份输入使用独立临时目录，不覆盖已有 `build/out`。

```bash
cmake -S . -B build -DBUILD_TESTING=ON
cmake --build build -j2
python3 tests/check_paths.py --require-39 --max-distance 18 build/wire build/PointCloud_2026*.ply
python3 tests/check_paths.py --perturb --require-39 --max-distance 18 build/wire build/PointCloud_2026_12_25*.ply
python3 tests/check_paths.py build/wire build/*.ply
cmake --build build --target path_geometry_test -j2
(cd build && ctest --output-on-failure -R '^path_geometry$')
```

第一条回归命令覆盖 5 份 Rob1 采样点云，18 mm 是该组的回归阈值。脚本检查点序、步距、分段能否原样拼回、默认方向，并报告路径到参考点云的最近距离。默认使用 `02_out_all.pcd`，重新切片时改用 `11_reslice_scan.pcd`。生成 39 点时，脚本还会将分配点投影到合并路径的折线上，检查投影顺序严格递增、端点一致、偏离折线不超过步距的 10%。

`--perturb` 对纯 XYZ ASCII PLY 加测绕 Z 轴旋转 ±8° 以及两次打乱点序，不修改原文件。全量命令会将拒绝输出的局部扫描也列为 FAIL，需检查对应错误码。合成测试涵盖三个空间方向、双端缺口、夹具假截面、整片漏扫及单支丢失。

夹具可见面、反光、缺扫与严重裁切的半合成压力测试见 [tests/README.md](../tests/README.md)。它使用未加扰的扫描结果作参照，评估重算结果的路径稳定性，不能替代标定中心线测量。

## 确定性说明

- `CalculatePath` 入口 `std::srand(0)` 固定随机种子 + `findOriPath` 多线程结果按线程序号（=切片顺序）拼接 → **同一输入、同一参数下重复运行结果逐位一致**（CLI 与 UI 连续点击均验证通过，见 `determinism_test/`）。
- 随机降采样用 `rand()`（固定种子序列），与数据集无关。

## UI（../ui）

Qt5 + QVTKWidget 内嵌 PCL 可视化：

- 参数面板按键时更新输入框，计算使用点击【运行测试】时的参数。计算期间的编辑留给下一次运行。启动时读取当前工作目录的 `wire_ui.ini`，运行和退出时保存。
- 点云在后台读取，生成预览时先用 2 mm 体素，超过 80 万点再用 4 mm 体素，最终预览最多 25 万点。旋转、缩放合并刷新，计算始终使用原始输入。加载失败保留上一份点云。
- 【运行测试】后台线程执行 `CalculatePath`，按勾选显示 路径/闭环/LCL/折点（点大小 10，不同颜色）
- 【清空预览区】一键移除所有点云；右下角 XYZ 三色坐标系指示
- 默认打开目录：容器内 `/mnt/code/WIRE_V2/build`（Windows 本机回退 `C:/CODE/WIRE_V2/build`）

本机使用 PCLS 容器和已开启的 X Server。从 PowerShell 运行以下命令可沿用 `ui/build/wire_ui.ini`。

```powershell
docker exec -it -w /mnt/code/WIRE_V2/ui/build PCLS ./wire_ui
```

## 已知注意事项

- 大量阈值与数据集强相关（0.35 采样、+Y 夹角 30°、均值 0.7 倍、0.4 补偿系数、`sortNearestCloud` 220mm、折角范围 115°~155° 等）。
- `splitLCLCloud` 以 `1.5 × insert_dis` 为分类半径，内部比较平方距离。
- `findZigZag` 公垂线中点对平缓 3D 曲线会外推偏离路径（已被 15mm 距离筛选兜底）；两侧直线取"紧贴折角、仅排除前后各 2 个点"。
- `build/` 与 `determinism_test/build/` 是 Linux/WSL 的 Unix Makefiles 配置，Windows 本机需另行配置构建环境。
