// 确定性测试（模拟 wire_ui 的【运行测试】）：
// 1) 用与 UI 相同的 PCL 加载器读取 PLY；
// 2) 读取与 UI 相同的 wire_ui.ini（cwd 下）作为面板持久化参数，字段对应 ui/main.cpp ParamsPanel::apply；
// 3) 连续 10 次：构造全新 Input（默认值 + ini 覆盖）+ 同一加载点云 → CalculatePath；
// 4) 对每次输出（paths / wire_cloud / LCL_cloud / zigzag_points / path_count）计算哈希并比较。
#include "wire_detection.h"
#include <pcl/io/ply_io.h>
#include <pcl/io/pcd_io.h>
#include <iostream>
#include <fstream>
#include <sstream>
#include <string>
#include <map>
#include <cstdlib>
#include <chrono>

static bool parseBool(const std::string& v) { return v == "true" || v == "1"; }

// 读取 QSettings IniFormat 格式（如 [General] 段）的参数键值对
static std::map<std::string, std::string> readIni(const std::string& path) {
    std::map<std::string, std::string> kv;
    std::ifstream f(path);
    std::string line;
    while (std::getline(f, line)) {
        if (line.empty() || line[0] == '[' || line[0] == ';' || line[0] == '#') continue;
        size_t eq = line.find('=');
        if (eq == std::string::npos) continue;
        std::string k = line.substr(0, eq);
        std::string v = line.substr(eq + 1);
        auto trim = [](std::string& s) {
            s.erase(0, s.find_first_not_of(" \t\r\n"));
            size_t pos = s.find_last_not_of(" \t\r\n");
            if (pos != std::string::npos) s.erase(pos + 1);
        };
        trim(k); trim(v);
        kv[k] = v;
    }
    return kv;
}

// 将 ini 参数应用到 Input（字段与 ui/main.cpp ParamsPanel::apply 完全一致）
static void applyIni(WireDetection::Input& in, const std::map<std::string, std::string>& kv) {
    auto has = [&](const std::string& k) { return kv.find(k) != kv.end(); };
    auto f = [&](const std::string& k, float def) { return has(k) ? (float)std::atof(kv.at(k).c_str()) : def; };
    auto i = [&](const std::string& k, int def) { return has(k) ? std::atoi(kv.at(k).c_str()) : def; };
    auto b = [&](const std::string& k, bool def) { return has(k) ? parseBool(kv.at(k)) : def; };

    in.node_offset                    = i("node_offset", in.node_offset);
    in.mean_filter_window_size        = i("mean_filter_window_size", in.mean_filter_window_size);
    in.wire_width                     = f("wire_width", in.wire_width);
    in.wire_length                    = f("wire_length", in.wire_length);
    in.endWireDirection               = Eigen::Vector3f(f("endWireDirection.x", in.endWireDirection.x()),
                                                        f("endWireDirection.y", in.endWireDirection.y()),
                                                        f("endWireDirection.z", in.endWireDirection.z()));
    in.is_clockwise                   = b("is_clockwise", in.is_clockwise);
    in.is_statistical_filter          = b("is_statistical_filter", in.is_statistical_filter);
    in.insert_dis                     = f("insert_dis", in.insert_dis);
    in.zigzag_correct_k               = i("zigzag_correct_k", in.zigzag_correct_k);
    in.zigzag_correct_param           = f("zigzag_correct_param", in.zigzag_correct_param);
    in.zigzag_correct_strength        = f("zigzag_correct_strength", in.zigzag_correct_strength);
    in.voxel_size                     = f("voxel_size", in.voxel_size);
    in.plane_distance                 = f("plane_distance", in.plane_distance);
    in.cluster_tolerance              = f("cluster_tolerance", in.cluster_tolerance);
    in.min_cluster_size               = i("min_cluster_size", in.min_cluster_size);
    in.cut_distance                   = f("cut_distance", in.cut_distance);
    in.in_cut_plane_distance          = f("in_cut_plane_distance", in.in_cut_plane_distance);
    in.statistical_mean_k             = i("statistical_mean_k", in.statistical_mean_k);
    in.statistical_std_dev_mul        = f("statistical_std_dev_mul", in.statistical_std_dev_mul);
    in.same_side_min_ratio            = f("same_side_min_ratio", in.same_side_min_ratio);
    in.cluster_tolerance_find_ori     = f("cluster_tolerance_find_ori", in.cluster_tolerance_find_ori);
    in.min_cluster_size_find_ori      = i("min_cluster_size_find_ori", in.min_cluster_size_find_ori);
    in.max_cluster_size_find_ori      = i("max_cluster_size_find_ori", in.max_cluster_size_find_ori);
    in.plane_seg_distance_threshold   = f("plane_seg_distance_threshold", in.plane_seg_distance_threshold);
    in.connect_cluster_tolerance      = f("connect_cluster_tolerance", in.connect_cluster_tolerance);
    in.connect_min_cluster_size       = i("connect_min_cluster_size", in.connect_min_cluster_size);
    in.connect_insert_dis             = f("connect_insert_dis", in.connect_insert_dis);
    in.connect_check_k                = i("connect_check_k", in.connect_check_k);
    in.connect_check_max_dist         = f("connect_check_max_dist", in.connect_check_max_dist);
    in.remove_plane_distance          = f("remove_plane_distance", in.remove_plane_distance);
    in.remove_plane_fit_threshold     = f("remove_plane_fit_threshold", in.remove_plane_fit_threshold);
    in.savePCD                        = b("savePCD", in.savePCD);
}

// 对 Output 中 UI 会展示的关键内容计算哈希（paths/wire_cloud/LCL/zigzag_points）
static unsigned long long hashOutput(const WireDetection::Output& o) {
    unsigned long long h = 0;
    auto mix = [&h](const void* d, size_t n) {
        const unsigned char* p = static_cast<const unsigned char*>(d);
        for (size_t i = 0; i < n; ++i) h = h * 131 + p[i];
    };
    auto mixXYZ = [&](const pcl::PointCloud<pcl::PointXYZ>::Ptr c) {
        h = h * 31 + (c ? c->size() : 0);
        if (c && !c->empty()) mix(c->points.data(), c->points.size() * sizeof(pcl::PointXYZ));
    };
    auto mixXYZI = [&](const pcl::PointCloud<pcl::PointXYZI>::Ptr c) {
        h = h * 31 + (c ? c->size() : 0);
        if (c && !c->empty()) mix(c->points.data(), c->points.size() * sizeof(pcl::PointXYZI));
    };
    h = h * 17 + o.paths.size();
    for (auto& c : o.paths) mixXYZ(c);
    h = h * 17 + o.LCL_cloud.size();
    for (auto& c : o.LCL_cloud) mixXYZ(c);
    mixXYZ(o.wire_cloud);
    h = h * 17 + o.zigzag_points.size();
    for (auto& c : o.zigzag_points) mixXYZI(c);
    h = h * 7 + static_cast<unsigned long long>(o.path_count);
    return h;
}

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "usage: ui_sim_test <ply>\n";
        return 1;
    }

    // 与 UI 相同：读取 cwd 下的 wire_ui.ini（无则用默认参数）
    std::map<std::string, std::string> ini;
    {
        std::ifstream f("wire_ui.ini");
        if (f.good()) {
            ini = readIni("wire_ui.ini");
            std::cout << "已读取 wire_ui.ini（" << ini.size() << " 个参数）" << std::endl;
        } else {
            std::cout << "未找到 wire_ui.ini，使用 Input 默认参数" << std::endl;
        }
    }

    // 与 UI onLoad 相同的加载方式
    pcl::PointCloud<pcl::PointXYZ>::Ptr cloud(new pcl::PointCloud<pcl::PointXYZ>);
    if (pcl::io::loadPLYFile(argv[1], *cloud) != 0 || cloud->empty()) {
        std::cerr << "loadPLYFile failed: " << argv[1] << std::endl;
        return 1;
    }
    std::cout << "loaded " << cloud->size() << " pts" << std::endl;

    bool all_same = true;
    unsigned long long first_hash = 0;
    for (int k = 1; k <= 10; ++k) {
        // 与 UI 每次运行一致：全新 Input（默认值）+ ini 覆盖 + 同一加载点云
        WireDetection::Input input;
        applyIni(input, ini);
        input.cloud = cloud;

        WireDetection::Output out;
        auto t0 = std::chrono::high_resolution_clock::now();
        WireDetection::Code code = WireDetection::CalculatePath(input, out);
        auto t1 = std::chrono::high_resolution_clock::now();
        long ms = std::chrono::duration_cast<std::chrono::milliseconds>(t1 - t0).count();

        unsigned long long h = hashOutput(out);
        if (k == 1) first_hash = h;
        if (h != first_hash) all_same = false;

        std::cout << "run " << k << ": code=" << static_cast<int>(code)
                  << " paths=" << out.paths.size()
                  << " wire=" << (out.wire_cloud ? out.wire_cloud->size() : 0)
                  << " LCL=" << out.LCL_cloud.size()
                  << " zig=" << out.zigzag_points.size()
                  << " hash=" << h
                  << " time=" << ms << "ms" << std::endl;
    }

    if (all_same) {
        std::cout << "RESULT: 10 次运行输出完全一致（确定性通过）" << std::endl;
        return 0;
    } else {
        std::cout << "RESULT: 10 次运行输出不一致！" << std::endl;
        return 1;
    }
}
