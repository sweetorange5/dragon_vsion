# RoboMaster 视觉识别系统

## 项目简介

本项目是一个基于华腾威视工业相机的 RoboMaster 机器人视觉识别系统，主要用于检测和识别敌方机器人的装甲板。系统使用 OpenCV 进行图像处理，通过工业相机 SDK 获取图像，并实现了装甲板的实时检测、数字识别和目标跟踪功能。

## 功能特性

- **工业相机控制**：支持工业相机的初始化、参数设置和图像捕获
- **装甲板检测**：通过灯条匹配算法检测红蓝装甲板
- **数字识别**：使用模板匹配技术识别装甲板上的数字
- **目标跟踪**：基于特征匹配的目标跟踪系统
- **实时处理**：多线程设计确保实时性

## 项目结构

```
robomaster/
├── .robomaster_ok!/
│   ├── dragon_vsion/
│   │   ├── have_zhu_shi/
│   │   │   ├── connectok.py     # 相机连接模块
│   │   │   ├── moban.py         # 主要视觉识别代码
│   │   │   └── mvsdk.py         # 工业相机SDK
│   │   ├── connectok.py
│   │   ├── keyi_fps.py
│   │   ├── moban_okok.py
│   │   └── mvsdk.py
├── .venv/                       # 虚拟环境
└── data11.yaml                  # 配置文件
```

## 核心模块

### 1. 相机捕获模块 (`CameraCapture`)

负责工业相机的初始化、图像捕获和资源管理。使用多线程方式获取相机图像，确保实时性。

### 2. 装甲板检测模块 (`ArmorDetector`)

实现了完整的装甲板检测流程：
- 图像预处理（高斯模糊、二值化、形态学操作）
- 灯条检测与筛选
- 灯条匹配组成装甲板
- 数字区域提取与增强
- 模板匹配识别数字

### 3. 目标跟踪模块 (`ArmorTrack`)

基于特征匹配的目标跟踪系统，使用马氏距离、IOU等多种匹配策略，确保目标跟踪的稳定性。

### 4. 工具模块 (`ToolUtils`)

提供各种工具函数，如：
- Gamma校正（增强暗部数字）
- IOU计算（用于目标匹配）
- 马氏距离计算（用于目标跟踪）
- 尺寸和角度评分（用于目标匹配）

## 技术栈

- **Python 3.13**
- **OpenCV** - 图像处理
- **NumPy** - 数值计算
- **mvsdk** - 工业相机SDK
- **scipy** - 线性分配算法（用于目标跟踪）
- **threading** - 多线程处理
- **queue** - 线程间通信

## 环境配置

1. **安装依赖**：
   ```bash
   pip install opencv-python numpy scipy
   ```

2. **工业相机驱动**：
   - 安装工业相机对应的驱动程序下载（提供华腾威视相机驱动）
   ```
   https://www.huatengvision.com/download/1/
   ```
   - 确保 `mvsdk.py` 能够正确导入

3. **模板文件**：
   - 准备小装甲板数字模板（1-8）
   - 准备大装甲板数字模板（11-18）

## 使用方法

1. **初始化相机**：
   ```python
   frame_queue = queue.Queue(maxsize=FRAME_QUEUE_MAXSIZE)
   with CameraCapture(frame_queue) as camera:
       # 相机已初始化并开始捕获图像
   ```

2. **初始化检测器**：
   ```python
   detector = ArmorDetector(
       small_template_dir="path/to/small_templates",
       big_template_dir="path/to/big_templates"
   )
   ```

3. **检测装甲板**：
   ```python
   while True:
       if not frame_queue.empty():
           frame = frame_queue.get()
           detector.load_image(frame)
           detector.detect_all_colors()
           armors = detector.all_armors
           # 处理检测结果
   ```

## 配置参数

主要配置参数位于 `ArmorParam` 类中，可根据实际环境调整：

- `brightness_threshold` - 亮度阈值，用于灯条提取
- `light_min_area` - 灯条最小面积，过滤小面积噪声
- `light_max_ratio` - 灯条最大宽长比，过滤非灯条形状
- `armor_min_aspect_ratio` - 装甲板最小宽长比
- `armor_max_aspect_ratio` - 装甲板最大宽长比

## 常见问题

### 相机未检测到
- 检查相机连接是否正常
- 确保相机驱动已正确安装
- 检查 `mvsdk.py` 是否正确导入

### 装甲板检测不准确
- 调整 `ArmorParam` 中的参数
- 确保模板文件与实际装甲板数字匹配
- 调整相机曝光时间和增益

### 跟踪不稳定
- 调整 `IOU_THRESHOLD`、`MAHAL_THRESHOLD` 等跟踪参数
- 确保相机帧率稳定

## 性能优化

- **多线程设计**：相机捕获与图像处理分离，提高实时性
- **ROI 处理**：只处理感兴趣区域，减少计算量
- **模板匹配优化**：使用二值化模板，提高匹配速度
- **特征压缩**：跟踪时只保留最近5个特征，减少内存使用

## 未来改进

- 增加深度学习模型，提高识别准确率
- 实现自动参数调整，适应不同环境
- 增加多相机支持，实现3D定位
- 优化算法，提高在复杂环境下的鲁棒性

## 贡献指南

欢迎提交 Issue 和 Pull Request 来改进这个项目。在提交代码前，请确保：

1. 代码风格与现有代码保持一致
2. 添加必要的注释和文档
3. 测试代码在不同环境下的运行情况

## 许可证

本项目采用 MIT 许可证，详见 LICENSE 文件。

## 联系方式

如有问题或建议，请联系项目维护者。

---

**注意**：本项目为 RoboMaster 机器人竞赛专用视觉识别系统，使用前请确保符合竞赛规则。