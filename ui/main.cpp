// WIRE_V2 线包路径检测 UI 测试程序
// 技术栈：Qt5 Widgets + QVTKWidget(VTK 7.1) 内嵌 PCLVisualizer
// 功能：
//   1. 参数面板（含全部算法参数，QSettings 持久化到 wire_ui.ini）
//   2. 选择输入点云 -> 体素降采样(2.0) 自动预览，点大小 1
//   3. 运行测试 -> 调用 WireDetection::CalculatePath，输出 LCL_cloud(L1/C1/L2) 点大小 10
//   4. 清空预览区按钮
#include <QApplication>
#include <QMainWindow>
#include <QWidget>
#include <QSplitter>
#include <QScrollArea>
#include <QFormLayout>
#include <QVBoxLayout>
#include <QDoubleSpinBox>
#include <QSpinBox>
#include <QCheckBox>
#include <QPushButton>
#include <QToolBar>
#include <QStatusBar>
#include <QFileDialog>
#include <QMessageBox>
#include <QLabel>
#include <QSettings>
#include <QDir>
#include <QCloseEvent>
#include <QMap>
#include <QMutex>
#include <QColor>
#include <QTextCodec>

#include <thread>
#include <atomic>
#include <mutex>
#include <iostream>

// VTK / QVTK
#include <vtkRenderer.h>
#include <vtkRenderWindow.h>
#include <vtkRenderWindowInteractor.h>
#include <vtkAxesActor.h>
#include <vtkOrientationMarkerWidget.h>
#include <QVTKWidget.h>

// PCL
#include <pcl/io/ply_io.h>
#include <pcl/io/pcd_io.h>
#include <pcl/filters/voxel_grid.h>
#include <pcl/visualization/pcl_visualizer.h>
#include <pcl/visualization/point_cloud_color_handlers.h>

#include "wire_detection.h"

// =====================================================================
// 参数面板：根据参数表生成控件，支持 QSettings 持久化
// =====================================================================
class ParamsPanel : public QWidget {
    Q_OBJECT
public:
    enum PType { T_INT, T_FLOAT, T_BOOL };

    struct Spec {
        QString key;      // 参数名（也是 ini 的键）
        QString label;    // 界面显示
        PType type;
        double min, max, step, def;
        int decimals;
    };

    explicit ParamsPanel(QWidget* parent = nullptr) : QWidget(parent) {
        QVBoxLayout* v = new QVBoxLayout(this);
        QFormLayout* f = new QFormLayout;

        for (const Spec& s : specs()) {
            if (s.type == T_BOOL) {
                QCheckBox* cb = new QCheckBox;
                widgets_[s.key] = cb;
                f->addRow(s.label, cb);
            } else if (s.type == T_INT) {
                QSpinBox* sb = new QSpinBox;
                sb->setRange(static_cast<int>(s.min), static_cast<int>(s.max));
                sb->setSingleStep(static_cast<int>(s.step));
                sb->setKeyboardTracking(true); // 键盘输入立即更新显示
                // 数值变化时同步重绘，避免输入框显示被延迟刷新
                connect(sb, QOverload<int>::of(&QSpinBox::valueChanged), sb,
                        [sb](int) { sb->repaint(); });
                widgets_[s.key] = sb;
                f->addRow(s.label, sb);
            } else {
                QDoubleSpinBox* d = new QDoubleSpinBox;
                d->setRange(s.min, s.max);
                d->setSingleStep(s.step);
                d->setDecimals(s.decimals);
                d->setKeyboardTracking(true); // 键盘输入立即更新显示
                // 数值变化时同步重绘，避免输入框显示被延迟刷新
                connect(d, QOverload<double>::of(&QDoubleSpinBox::valueChanged), d,
                        [d](double) { d->repaint(); });
                widgets_[s.key] = d;
                f->addRow(s.label, d);
            }
        }
        v->addLayout(f);
        v->addStretch();
        load();
    }

    // 将面板参数写入 Input
    void apply(WireDetection::Input& in) const {
        auto db = [this](const QString& k) { return qobject_cast<QDoubleSpinBox*>(widgets_.value(k)); };
        auto sb = [this](const QString& k) { return qobject_cast<QSpinBox*>(widgets_.value(k)); };
        auto cb = [this](const QString& k) { return qobject_cast<QCheckBox*>(widgets_.value(k)); };

        in.node_offset                    = sb("node_offset")->value();
        in.mean_filter_window_size        = sb("mean_filter_window_size")->value();
        in.wire_width                     = db("wire_width")->value();
        in.wire_length                    = db("wire_length")->value();
        in.endWireDirection               = Eigen::Vector3f(db("endWireDirection.x")->value(),
                                                            db("endWireDirection.y")->value(),
                                                            db("endWireDirection.z")->value());
        in.is_clockwise                   = cb("is_clockwise")->isChecked();
        in.is_statistical_filter          = cb("is_statistical_filter")->isChecked();
        in.insert_dis                     = db("insert_dis")->value();
        in.zigzag_correct_k               = sb("zigzag_correct_k")->value();
        in.zigzag_correct_param           = db("zigzag_correct_param")->value();
        in.zigzag_correct_strength        = db("zigzag_correct_strength")->value();
        in.zigzag_radius                  = db("zigzag_radius")->value();
        in.zigzag_max_bend_dist           = db("zigzag_max_bend_dist")->value();
        in.zigzag_angle_min               = db("zigzag_angle_min")->value();
        in.zigzag_angle_max               = db("zigzag_angle_max")->value();
        in.rect_angle_tol                 = db("rect_angle_tol")->value();
        in.voxel_size                     = db("voxel_size")->value();
        in.plane_distance                 = db("plane_distance")->value();
        in.cluster_tolerance              = db("cluster_tolerance")->value();
        in.min_cluster_size               = sb("min_cluster_size")->value();
        in.cut_distance                   = db("cut_distance")->value();
        in.in_cut_plane_distance          = db("in_cut_plane_distance")->value();
        in.statistical_mean_k             = sb("statistical_mean_k")->value();
        in.statistical_std_dev_mul        = db("statistical_std_dev_mul")->value();
        in.same_side_min_ratio            = db("same_side_min_ratio")->value();
        in.cluster_tolerance_find_ori     = db("cluster_tolerance_find_ori")->value();
        in.min_cluster_size_find_ori      = sb("min_cluster_size_find_ori")->value();
        in.max_cluster_size_find_ori      = sb("max_cluster_size_find_ori")->value();
        in.plane_seg_distance_threshold   = db("plane_seg_distance_threshold")->value();
        in.connect_cluster_tolerance      = db("connect_cluster_tolerance")->value();
        in.connect_min_cluster_size       = sb("connect_min_cluster_size")->value();
        in.connect_insert_dis             = db("connect_insert_dis")->value();
        in.connect_check_k                = sb("connect_check_k")->value();
        in.connect_check_max_dist         = db("connect_check_max_dist")->value();
        in.remove_plane_distance          = db("remove_plane_distance")->value();
        in.remove_plane_fit_threshold     = db("remove_plane_fit_threshold")->value();
        in.largest_end_filter_hw_main     = sb("largest_end_filter_hw_main")->value();
        in.largest_end_filter_hw_other    = sb("largest_end_filter_hw_other")->value();
        in.min_wire_distance              = db("min_wire_distance")->value();
        in.savePCD                        = cb("savePCD")->isChecked();
    }

    // 从 ini 加载参数
    void load() {
        QSettings s(iniPath(), QSettings::IniFormat);
        for (const Spec& sp : specs()) {
            QVariant def = (sp.type == T_BOOL) ? QVariant(sp.def != 0.0) : QVariant(sp.def);
            QVariant val = s.value(sp.key, def);
            if (sp.type == T_BOOL)
                qobject_cast<QCheckBox*>(widgets_.value(sp.key))->setChecked(val.toBool());
            else if (sp.type == T_INT)
                qobject_cast<QSpinBox*>(widgets_.value(sp.key))->setValue(val.toInt());
            else
                qobject_cast<QDoubleSpinBox*>(widgets_.value(sp.key))->setValue(val.toDouble());
        }
    }

    // 保存参数到 ini
    void save() const {
        QSettings s(iniPath(), QSettings::IniFormat);
        for (const Spec& sp : specs()) {
            if (sp.type == T_BOOL)
                s.setValue(sp.key, qobject_cast<QCheckBox*>(widgets_.value(sp.key))->isChecked());
            else if (sp.type == T_INT)
                s.setValue(sp.key, qobject_cast<QSpinBox*>(widgets_.value(sp.key))->value());
            else
                s.setValue(sp.key, qobject_cast<QDoubleSpinBox*>(widgets_.value(sp.key))->value());
        }
        s.sync();
    }

private:
    static QString iniPath() { return QDir::currentPath() + "/wire_ui.ini"; }

    static QVector<Spec> specs() {
        QVector<Spec> s;
        auto fl = [&s](const QString& k, const QString& l, double mn, double mx, double st, double def, int dec = 2) {
            s.push_back({ k, l, T_FLOAT, mn, mx, st, def, dec });
        };
        auto in = [&s](const QString& k, const QString& l, int mn, int mx, int st, int def) {
            s.push_back({ k, l, T_INT, static_cast<double>(mn), static_cast<double>(mx), static_cast<double>(st), static_cast<double>(def), 0 });
        };
        auto bo = [&s](const QString& k, const QString& l, bool def) {
            s.push_back({ k, l, T_BOOL, 0, 0, 0, def ? 1.0 : 0.0, 0 });
        };

        in("node_offset",                "node_offset 分段节点偏移",           -20, 20, 1, 5);
        in("mean_filter_window_size",    "mean_filter_window_size",             1, 10, 1, 3);
        fl("wire_width",                 "wire_width (mm)",                    1, 100, 0.5, 10);
        fl("wire_length",                "wire_length (mm)",                   1, 200, 0.5, 28);
        fl("endWireDirection.x", "endWireDirection.x (指向大端)",      -1, 1, 0.05, 0, 3);
        fl("endWireDirection.y", "endWireDirection.y (指向大端)",      -1, 1, 0.05, 1, 3);
        fl("endWireDirection.z", "endWireDirection.z (指向大端)",      -1, 1, 0.05, 0, 3);
        bo("is_clockwise",               "is_clockwise 顺时针",                true);
        bo("is_statistical_filter",      "is_statistical_filter 统计滤波",     true);
        fl("insert_dis",                 "insert_dis 插值间距",                1, 100, 0.5, 15);
        in("zigzag_correct_k",           "zigzag_correct_k",                   1, 50, 1, 10);
        fl("zigzag_correct_param",       "zigzag_correct_param",               0, 1, 0.05, 0.5, 3);
        fl("zigzag_correct_strength",    "zigzag_correct_strength",            0, 1, 0.05, 0.5, 3);
        fl("zigzag_radius",              "zigzag_radius 折点检测半径/mm",       1, 500, 1, 80, 1);
        fl("zigzag_max_bend_dist",       "zigzag_max_bend_dist 折点距离阈值",    0, 100, 0.5, 15);
        fl("zigzag_angle_min",           "zigzag_angle_min 折角下限°",          10, 170, 1, 115, 1);
        fl("zigzag_angle_max",           "zigzag_angle_max 折角上限°",          10, 180, 1, 155, 1);
        fl("rect_angle_tol",             "rect_angle_tol 矩形内角容差°",         0, 90, 1, 30, 1);
        fl("voxel_size",                 "voxel_size",                       0.1, 10, 0.1, 1);
        fl("plane_distance",             "plane_distance",                     1, 100, 0.5, 10);
        fl("cluster_tolerance",          "cluster_tolerance",                0.1, 100, 0.5, 8);
        in("min_cluster_size",           "min_cluster_size",                   1, 1000000, 100, 1000);
        fl("cut_distance",               "cut_distance",                       1, 100, 0.5, 5);
        fl("in_cut_plane_distance",      "in_cut_plane_distance",            0.1, 100, 0.5, 2.5);
        in("statistical_mean_k",         "statistical_mean_k",                 1, 100, 1, 15);
        fl("statistical_std_dev_mul",    "statistical_std_dev_mul",          0.1, 10, 0.1, 1.2);
        fl("same_side_min_ratio",        "same_side_min_ratio",              0.1, 1, 0.05, 0.6);
        fl("cluster_tolerance_find_ori", "cluster_tolerance_find_ori",         1, 500, 1, 60);
        in("min_cluster_size_find_ori",  "min_cluster_size_find_ori",          1, 100000, 1, 15);
        in("max_cluster_size_find_ori",  "max_cluster_size_find_ori",          1, 1000000, 10, 250);
        fl("plane_seg_distance_threshold","plane_seg_distance_threshold",      1, 500, 1, 20);
        fl("connect_cluster_tolerance",  "connect_cluster_tolerance",          1, 500, 1, 90);
        in("connect_min_cluster_size",   "connect_min_cluster_size",           1, 100000, 1, 1);
        fl("connect_insert_dis",         "connect_insert_dis",                 1, 100, 0.5, 10);
        in("connect_check_k",            "connect_check_k",                    0, 50, 1, 3);
        fl("connect_check_max_dist",     "connect_check_max_dist",             1, 100, 0.5, 15);
        fl("remove_plane_distance",      "remove_plane_distance",           -500, 500, 1, 50);
        fl("remove_plane_fit_threshold", "remove_plane_fit_threshold",         0, 100, 0.5, 0);
        in("largest_end_filter_hw_main", "largest_end_filter_hw_main 大端滤波", 0, 20, 1, 2);
        in("largest_end_filter_hw_other","largest_end_filter_hw_other 大端滤波", 0, 20, 1, 1);
        fl("min_wire_distance",          "min_wire_distance 线包簇距离阈值",    0, 500, 1, 100);
        bo("savePCD",                    "savePCD 保存过程点云",               true);
        return s;
    }

    QMap<QString, QWidget*> widgets_;
};

// =====================================================================
// 主窗口
// =====================================================================
class MainWindow : public QMainWindow {
    Q_OBJECT
public:
    explicit MainWindow(QWidget* parent = nullptr) : QMainWindow(parent) {
        setWindowTitle("WIRE_V2 线包路径检测 UI");

        // 中央区域：左参数 / 右可视化
        QSplitter* split = new QSplitter(Qt::Horizontal, this);

        QScrollArea* scroll = new QScrollArea;
        scroll->setWidgetResizable(true);
        params_ = new ParamsPanel;
        scroll->setWidget(params_);
        scroll->setMinimumWidth(340);
        split->addWidget(scroll);

        qvtk_ = new QVTKWidget;
        split->addWidget(qvtk_);
        split->setStretchFactor(0, 0);
        split->setStretchFactor(1, 1);
        setCentralWidget(split);

        // 工具栏
        QToolBar* tb = addToolBar("main");
        btnLoad_  = new QPushButton("选择输入点云");
        btnRun_   = new QPushButton("运行测试");
        btnClear_ = new QPushButton("清空预览区");
        tb->addWidget(btnLoad_);
        tb->addWidget(btnRun_);
        tb->addWidget(btnClear_);

        // 输出显示勾选（默认全选）：勾选哪个，运行结束后就显示哪个
        chkPaths_ = new QCheckBox("路径");
        chkWire_  = new QCheckBox("闭环");
        chkLCL_   = new QCheckBox("LCL");
        chkZig_   = new QCheckBox("折点");
        chkPointPath_ = new QCheckBox("点分配路径");
        for (QCheckBox* cb : {chkPaths_, chkWire_, chkLCL_, chkZig_, chkPointPath_}) cb->setChecked(true);
        tb->addSeparator();
        tb->addWidget(chkPaths_);
        tb->addWidget(chkWire_);
        tb->addWidget(chkLCL_);
        tb->addWidget(chkZig_);
        tb->addWidget(chkPointPath_);
        statusBar()->addWidget(new QLabel("请选择 PLY/PCD 点云"));

        connect(btnLoad_,  &QPushButton::clicked, this, &MainWindow::onLoad);
        connect(btnRun_,   &QPushButton::clicked, this, &MainWindow::onRun);
        connect(btnClear_, &QPushButton::clicked, this, &MainWindow::onClear);
        connect(this, &MainWindow::runFinished, this, &MainWindow::onRunFinished);

        // PCLVisualizer 嵌入 QVTKWidget
        vtkSmartPointer<vtkRenderer> renderer = vtkSmartPointer<vtkRenderer>::New();
        qvtk_->GetRenderWindow()->AddRenderer(renderer);
        viewer_.reset(new pcl::visualization::PCLVisualizer(
            renderer, qvtk_->GetRenderWindow(), "viewer", false));
        viewer_->setupInteractor(qvtk_->GetInteractor(), qvtk_->GetRenderWindow());
        viewer_->setBackgroundColor(0.12, 0.12, 0.14);
        // 关闭多重采样：容器内无 GPU 时走软件渲染，MSAA 会大幅拖慢重绘
        qvtk_->GetRenderWindow()->SetMultiSamples(0);

        // 软件渲染优化（无 GPU 时关键）：
        // QVTKWidget 默认每次 paintEvent 都同步触发 GL 渲染，参数交互时窗口重绘会反复触发，
        // 抢占事件循环导致输入框卡顿。改为空闲时批量渲染 + 声明为不透明，减少无效重绘。
        qvtk_->setDeferRenderInPaintEvent(true);
        qvtk_->setAttribute(Qt::WA_OpaquePaintEvent, true);
        qvtk_->setAttribute(Qt::WA_NoSystemBackground, true);

        // 基坐标系指示（XYZ 三色箭头：X=红 Y=绿 Z=蓝），固定在显示区右下角
        // （用 vtkOrientationMarkerWidget，不随场景移动）
        vtkSmartPointer<vtkAxesActor> axes = vtkSmartPointer<vtkAxesActor>::New();
        marker_ = vtkSmartPointer<vtkOrientationMarkerWidget>::New();
        marker_->SetOrientationMarker(axes);
        marker_->SetInteractor(qvtk_->GetInteractor());
        marker_->SetViewport(0.72, 0.0, 1.0, 0.28); // 右下角（归一化坐标）
        marker_->SetEnabled(1);
        marker_->InteractiveOff();
    }

    ~MainWindow() override {
        if (worker_.joinable()) worker_.join();
        params_->save();
    }

protected:
    void closeEvent(QCloseEvent* e) override {
        params_->save();
        if (worker_.joinable()) worker_.join();
        QMainWindow::closeEvent(e);
    }

private slots:
    // 选择输入点云：加载并降采样(2.0)预览，点大小 1
    void onLoad() {
        QString path = QFileDialog::getOpenFileName(
            this, "选择输入点云", defaultCloudDir(), "PLY (*.ply);;PCD (*.pcd)");
        if (path.isEmpty()) return;

        pcl::PointCloud<pcl::PointXYZ>::Ptr raw(new pcl::PointCloud<pcl::PointXYZ>);
        int rc = (path.endsWith(".pcd", Qt::CaseInsensitive))
                     ? pcl::io::loadPCDFile<pcl::PointXYZ>(path.toStdString(), *raw)
                     : pcl::io::loadPLYFile<pcl::PointXYZ>(path.toStdString(), *raw);
        if (rc < 0 || raw->empty()) {
            QMessageBox::critical(this, "错误", "点云加载失败或点云为空！");
            return;
        }

        // 降采样预览（体素 2.0）
        pcl::VoxelGrid<pcl::PointXYZ> vg;
        vg.setInputCloud(raw);
        vg.setLeafSize(2.0, 2.0, 2.0);
        pcl::PointCloud<pcl::PointXYZ>::Ptr preview(new pcl::PointCloud<pcl::PointXYZ>);
        vg.filter(*preview);

        // 预览点数过大时（>80万）再降采样一次，避免软件渲染卡顿
        if (preview->size() > 800000) {
            pcl::VoxelGrid<pcl::PointXYZ> vg2;
            vg2.setInputCloud(preview);
            vg2.setLeafSize(4.0, 4.0, 4.0);
            pcl::PointCloud<pcl::PointXYZ>::Ptr reduced(new pcl::PointCloud<pcl::PointXYZ>);
            vg2.filter(*reduced);
            preview = reduced;
        }

        cloud_   = raw;
        loaded_  = true;
        preview_ = preview;

        viewer_->removePointCloud("preview");
        viewer_->addPointCloud<pcl::PointXYZ>(preview, "preview");
        viewer_->setPointCloudRenderingProperties(
            pcl::visualization::PCL_VISUALIZER_POINT_SIZE, 1.0, "preview");
        viewer_->resetCamera();
        qvtk_->update();

        statusBar()->showMessage(QString("已加载: %1   原始 %2 点 / 预览 %3 点")
                                     .arg(path)
                                     .arg(raw->size())
                                     .arg(preview->size()));
    }

    // 运行测试：后台线程调用 CalculatePath
    void onRun() {
        if (busy_.load()) {
            statusBar()->showMessage("正在运行中，请稍候…");
            return;
        }
        if (!loaded_ || !cloud_) {
            QMessageBox::warning(this, "提示", "请先选择输入点云！");
            return;
        }
        params_->save();

        // 重新运行时：清除上次的结果显示（路径/闭环/LCL/折点），保留预览降采样点云；
        // 运行结束后 onRunFinished 按勾选重新添加
        for (int i = 0; i < 2; i++) {
            viewer_->removePointCloud(("out_path_" + std::to_string(i)).c_str());
            viewer_->removePointCloud(("out_zig_" + std::to_string(i)).c_str());
        }
        viewer_->removePointCloud("out_wire_cloud");
        viewer_->removePointCloud("out_point_path");
        for (int i = 0; i < 3; i++) {
            viewer_->removePointCloud(("LCL_" + std::to_string(i)).c_str());
        }
        qvtk_->update();

        WireDetection::Input input;
        params_->apply(input);
        input.cloud = cloud_;

        busy_.store(true);
        btnRun_->setEnabled(false);
        statusBar()->showMessage("正在计算…");

        if (worker_.joinable()) worker_.join();
        worker_ = std::thread([this, input]() {
            WireDetection::Output out;
            WireDetection::Code code = WireDetection::CalculatePath(input, out);
            {
                std::lock_guard<std::mutex> lk(mutex_);
                run_code_ = code;
                run_out_  = out;
            }
            emit runFinished();
        });
    }

    // 清空预览区
    void onClear() {
        viewer_->removeAllPointClouds();
        qvtk_->update();
        statusBar()->showMessage("预览区已清空");
    }

    // 计算完成：按复选框勾选显示输出点云（点大小 10，不同颜色）
    void onRunFinished() {
        if (worker_.joinable()) worker_.join();
        busy_.store(false);
        btnRun_->setEnabled(true);

        WireDetection::Code code;
        WireDetection::Output out;
        {
            std::lock_guard<std::mutex> lk(mutex_);
            code = run_code_;
            out  = run_out_;
        }

        if (code != WireDetection::Code::Success) {
            statusBar()->showMessage("计算失败");
            QMessageBox::critical(this, "错误",
                out.errorString.empty() ? QString("CalculatePath 计算失败！")
                                      : QString::fromStdString(out.errorString));
            return;
        }

        // 路径（两条直线分支）
        if (chkPaths_->isChecked()) {
            const QRgb colors[] = { qRgb(255, 140, 0), qRgb(180, 0, 255) };
            for (int i = 0; i < out.paths.size() && i < 2; i++) {
                if (!out.paths[i] || out.paths[i]->empty()) continue;
                std::string id = "out_path_" + std::to_string(i);
                pcl::visualization::PointCloudColorHandlerCustom<pcl::PointXYZ> handler(
                    out.paths[i], qRed(colors[i]), qGreen(colors[i]), qBlue(colors[i]));
                viewer_->addPointCloud<pcl::PointXYZ>(out.paths[i], handler, id);
                viewer_->setPointCloudRenderingProperties(
                    pcl::visualization::PCL_VISUALIZER_POINT_SIZE, 10.0, id);
            }
        }

        // 闭环 wire_cloud
        if (chkWire_->isChecked() && out.wire_cloud && !out.wire_cloud->empty()) {
            pcl::visualization::PointCloudColorHandlerCustom<pcl::PointXYZ> handler(
                out.wire_cloud, 255, 255, 80);
            viewer_->addPointCloud<pcl::PointXYZ>(out.wire_cloud, handler, "out_wire_cloud");
            viewer_->setPointCloudRenderingProperties(
                pcl::visualization::PCL_VISUALIZER_POINT_SIZE, 10.0, "out_wire_cloud");
        }

        // LCL 三段（L1 红 / C1 绿 / L2 蓝）
        if (chkLCL_->isChecked()) {
            const QRgb colors[] = { qRgb(255, 60, 60), qRgb(60, 255, 60), qRgb(60, 60, 255) };
            for (int i = 0; i < out.LCL_cloud.size() && i < 3; i++) {
                if (!out.LCL_cloud[i] || out.LCL_cloud[i]->empty()) continue;
                std::string id = "LCL_" + std::to_string(i);
                pcl::visualization::PointCloudColorHandlerCustom<pcl::PointXYZ> handler(
                    out.LCL_cloud[i], qRed(colors[i]), qGreen(colors[i]), qBlue(colors[i]));
                viewer_->addPointCloud<pcl::PointXYZ>(out.LCL_cloud[i], handler, id);
                viewer_->setPointCloudRenderingProperties(
                    pcl::visualization::PCL_VISUALIZER_POINT_SIZE, 10.0, id);
            }
        }

        // 修正后折点（XYZI）
        if (chkZig_->isChecked()) {
            const QRgb colors[] = { qRgb(0, 255, 255), qRgb(255, 0, 255) };
            for (int i = 0; i < out.zigzag_points.size() && i < 2; i++) {
                if (!out.zigzag_points[i] || out.zigzag_points[i]->empty()) continue;
                std::string id = "out_zig_" + std::to_string(i);
                pcl::visualization::PointCloudColorHandlerCustom<pcl::PointXYZI> handler(
                    out.zigzag_points[i], qRed(colors[i]), qGreen(colors[i]), qBlue(colors[i]));
                viewer_->addPointCloud<pcl::PointXYZI>(out.zigzag_points[i], handler, id);
                viewer_->setPointCloudRenderingProperties(
                    pcl::visualization::PCL_VISUALIZER_POINT_SIZE, 10.0, id);
            }
        }

        // 点分配路径（白色）
        if (chkPointPath_->isChecked() && out.point_path && !out.point_path->empty()) {
            pcl::visualization::PointCloudColorHandlerCustom<pcl::PointXYZ> handler(
                out.point_path, 255, 255, 255);
            viewer_->addPointCloud<pcl::PointXYZ>(out.point_path, handler, "out_point_path");
            viewer_->setPointCloudRenderingProperties(
                pcl::visualization::PCL_VISUALIZER_POINT_SIZE, 10.0, "out_point_path");
        }

        viewer_->resetCamera();
        qvtk_->update();

        statusBar()->showMessage(QString("计算完成：耗时 %1 ms，路径 %2 条")
                                     .arg(out.processing_time)
                                     .arg(out.path_count));
    }

signals:
    void runFinished();

private:
    // 点云默认目录：容器内 /mnt/code 对应 Windows 的 C:\CODE
    static QString defaultCloudDir() {
        QDir mnt("/mnt/code/WIRE_V2/build");
        if (mnt.exists()) return mnt.absolutePath();
        QDir win("C:/CODE/WIRE_V2/build");
        if (win.exists()) return win.absolutePath();
        return QDir::currentPath();
    }

    QVTKWidget* qvtk_ = nullptr;
    pcl::visualization::PCLVisualizer::Ptr viewer_;
    vtkSmartPointer<vtkOrientationMarkerWidget> marker_; // 右下角坐标系指示
    ParamsPanel* params_ = nullptr;
    QPushButton *btnLoad_ = nullptr, *btnRun_ = nullptr, *btnClear_ = nullptr;
    QCheckBox *chkPaths_ = nullptr, *chkWire_ = nullptr, *chkLCL_ = nullptr, *chkZig_ = nullptr;
    QCheckBox *chkPointPath_ = nullptr;

    pcl::PointCloud<pcl::PointXYZ>::Ptr cloud_;   // 原始输入（用于计算）
    pcl::PointCloud<pcl::PointXYZ>::Ptr preview_; // 降采样预览
    bool loaded_ = false;

    std::atomic<bool> busy_{ false };
    std::thread worker_;
    std::mutex  mutex_;
    WireDetection::Code   run_code_;
    WireDetection::Output run_out_;
};

int main(int argc, char** argv) {
    QApplication app(argc, argv);
    // 强制 UTF-8 文本编解码，避免中文乱码
    QTextCodec::setCodecForLocale(QTextCodec::codecForName("UTF-8"));
    MainWindow w;
    w.resize(1500, 850);
    w.show();
    return app.exec();
}

#include "main.moc"
