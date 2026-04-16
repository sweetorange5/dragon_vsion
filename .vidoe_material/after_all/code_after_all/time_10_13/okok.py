import cv2
import numpy as np
import math
import json
import os
from typing import List, Tuple, Optional, Dict, Any

# ---------------------- 常量定义（红蓝颜色标记与绘制配置） ----------------------
RED = 1
BLUE = 0
BIG_ARMOR = 1
SMALL_ARMOR = 0
UNKNOWN_ARMOR = -1
# 红蓝装甲板绘制样式（BGR格式，OpenCV默认）
RED_ARMOR_BOX = (0, 0, 255)    # 红色装甲板框线颜色（红色）
BLUE_ARMOR_BOX = (255, 0, 0)   # 蓝色装甲板框线颜色（蓝色）
RED_ARMOR_TEXT = (0, 255, 255) # 红色装甲板文字颜色（黄色）
BLUE_ARMOR_TEXT = (255, 255, 0)# 蓝色装甲板文字颜色（青色）


class LightDescriptor:
    """灯条特征描述类：存储灯条的几何信息"""
    def __init__(self):
        self.width = 0.0          # 灯条宽度
        self.length = 0.0         # 灯条长度（竖长方向）
        self.center = (0.0, 0.0)  # 灯条中心坐标 (x, y)
        self.angle = 0.0          # 灯条旋转角度（°）
        self.area = 0.0           # 灯条面积（宽度×长度）

    def __init__(self, light: Tuple[Tuple[float, float], Tuple[float, float], float]):
        """从旋转矩形参数初始化灯条"""
        self.width = light[1][0]
        self.length = light[1][1]
        self.center = light[0]
        self.angle = light[2]
        self.area = self.width * self.length

    def rec(self) -> Tuple[Tuple[float, float], Tuple[float, float], float]:
        """返回灯条的旋转矩形参数（用于绘制和计算）"""
        return (self.center, (self.width, self.length), self.angle)


class ArmorParam:
    def __init__(self):
        # ---------------------- 灯条提取参数（适配55mm长、0.7mm宽、实心发光） ----------------------
        self.brightness_threshold = 170  # 亮度阈值：中等光照下，过滤暗部噪声（可±30调整）
        self.light_min_area = 80  # 灯条最小面积：≥80像素（0.7mm宽的灯条在图像中面积较小，避免漏检）
        self.light_max_ratio = 0.1  # 灯条宽高比≤0.1（0.7/55≈0.0127，留8倍冗余，应对图像比例误差）
        self.light_contour_min_solidity = 0.6  # 紧凑度≥0.6（实心发光，过滤空心噪声，如圆环、空心轮廓）

        # ---------------------- 灯条配对参数（适配135mm间距的装甲板） ----------------------
        self.light_max_angle_diff_ = 8  # 左右灯条角度差≤8°（允许轻微倾斜，避免因角度偏差导致不配对）
        self.light_max_height_diff_ratio_ = 0.2  # 灯条长度差≤20%（同一装甲板的灯条尺寸几乎一致）
        self.light_max_y_diff_ratio_ = 1.2  # 上下偏差≤1.2倍灯长（135mm间距的装甲板，上下错位不会太大）
        self.light_min_x_diff_ratio_ = 2.0  # 水平间距≥2.0倍灯长（135/55≈2.45，确保间距符合装甲板结构）

        # ---------------------- 装甲板类型参数（单一种类，按135mm间距设置） ----------------------
        self.armor_big_armor_ratio = 3.0  # 预留大装甲板阈值（若只有一种，此值无效）
        self.armor_small_armor_ratio = 2.4  # 核心比例：135/55≈2.45，设2.4覆盖实际比例
        self.armor_min_aspect_ratio_ = 2.2  # 最小比例：避免过近灯条误配（低于2.2的间距不符合135mm规格）
        self.armor_max_aspect_ratio_ = 2.7  # 最大比例：避免过远灯条误配（高于2.7的间距不符合135mm规格）

        # ---------------------- 固定参数（无需修改） ----------------------
        self.light_color_detect_extend_ratio = 1.1  # 灯条检测范围扩展比例
        self.area_normalized_base = 1000.0  # 面积归一化基数（用于评分）
        self.max_track_num = 3000  # 最大跟踪数量（预留）


class ArmorDescriptor:
    """装甲板特征描述类：存储装甲板的灯条对、类型、颜色等信息"""
    def __init__(self):
        self.lightPairs = [None, None]     # 左右灯条的旋转矩形参数
        self.sizeScore = 0.0               # 尺寸评分（面积相关）
        self.distScore = 0.0               # 距离评分（预留）
        self.rotationScore = 0.0           # 旋转评分（灯条对齐程度）
        self.finalScore = 0.0             # 最终评分（综合筛选）
        self.vertex = [(0.0, 0.0)] * 4     # 装甲板四个顶点坐标
        self.frontImg = None               # 装甲板正面矫正图像（预留）
        self.type = UNKNOWN_ARMOR          # 装甲板类型（大/小/未知）
        self.color = -1                    # 装甲板颜色（RED=1，BLUE=0，未知=-1）

    def initialize(self, l_light: LightDescriptor, r_light: LightDescriptor, armor_type: int,
                   armor_color: int, gray_img: np.ndarray, rotation_score: float, param: ArmorParam):
        """从左右灯条初始化装甲板信息"""
        # 初始化灯条对和颜色
        self.lightPairs[0] = l_light.rec()
        self.lightPairs[1] = r_light.rec()
        self.color = armor_color  # 记录装甲板颜色
        self.type = armor_type    # 记录装甲板类型
        self.rotationScore = rotation_score  # 记录旋转评分

        # 扩展灯条范围（用于计算装甲板顶点）
        ex_l_size = (int(self.lightPairs[0][1][0]), int(self.lightPairs[0][1][1] * 2))
        ex_r_size = (int(self.lightPairs[1][1][0]), int(self.lightPairs[1][1][1] * 2))
        ex_l_light = (self.lightPairs[0][0], ex_l_size, self.lightPairs[0][2])
        ex_r_light = (self.lightPairs[1][0], ex_r_size, self.lightPairs[1][2])

        # 计算装甲板四个顶点
        pts_l = self.get_rotated_rect_points(ex_l_light)
        pts_r = self.get_rotated_rect_points(ex_r_light)
        self.vertex = [pts_l[2], pts_r[1], pts_r[0], pts_l[3]]  # 上左、上右、下右、下左

        # 生成装甲板正面矫正图像（预留后续识别）
        self.get_front_img(gray_img)

        # 计算尺寸评分（面积越大评分越高）
        normalized_area = cv2.contourArea(np.array(self.vertex)) / param.area_normalized_base
        self.sizeScore = math.exp(normalized_area)

    @staticmethod
    def get_rotated_rect_points(rot_rect: Tuple[Tuple[float, float], Tuple[float, float], float]) -> List[Tuple[float, float]]:
        """计算旋转矩形的四个顶点坐标"""
        box = cv2.boxPoints(rot_rect)  # OpenCV内置函数，返回四个顶点
        return [(p[0], p[1]) for p in box]

    def get_front_img(self, gray_img: np.ndarray):
        """通过透视变换获取装甲板正面矫正图像"""
        tl, tr, br, bl = self.vertex
        # 根据装甲板类型设置矫正后尺寸（大装甲板92×50，小装甲板50×50）
        if self.type == BIG_ARMOR:
            width, height = 92, 50
        else:
            width, height = 50, 50
        # 透视变换矩阵计算
        src = np.float32([tl, tr, br, bl])  # 原始顶点
        dst = np.float32([[0, 0], [width, 0], [width, height], [0, height]])  # 目标顶点
        persp_mat = cv2.getPerspectiveTransform(src, dst)
        # 执行透视变换
        self.frontImg = cv2.warpPerspective(gray_img, persp_mat, (width, height))

    def clear(self):
        """清空装甲板信息（用于重置）"""
        self.rotationScore = 0.0
        self.sizeScore = 0.0
        self.distScore = 0.0
        self.finalScore = 0.0
        self.vertex = [(0.0, 0.0)] * 4
        self.type = UNKNOWN_ARMOR
        self.color = -1


class ArmorDetector:
    """装甲板检测器类：实现红蓝双色装甲板的检测逻辑"""
    def __init__(self):
        # 图像与ROI（感兴趣区域）相关
        self._src_img = None          # 原始输入图像
        self._roi_img = None          # ROI区域图像（裁剪后）
        self._roi = None              # ROI坐标 (x, y, w, h)
        self._gray_img_red = None     # 红色目标灰度图（R-B通道相减）
        self._gray_img_blue = None    # 蓝色目标灰度图（B-R通道相减）
        # 检测结果相关
        self._armors = []             # 存储所有识别到的装甲板（红蓝混合）
        self._debug_img = None        # 调试图像（绘制灯条和装甲板）
        # 参数与配置
        self._param = ArmorParam()    # 检测参数实例

    def init(self):
        """初始化检测器（默认支持双色，无需额外参数）"""
        pass

    def load_img(self, img: np.ndarray):
        """加载输入图像并设置ROI区域（减少计算量）"""
        self._src_img = img.copy()
        height, width = self._src_img.shape[:2]
        # 设置ROI：从(50,50)开始，裁剪到(width-100, height-100)（去除边缘干扰）
        self._roi = (50, 50, width - 100, height - 100)
        x, y, w, h = self._roi
        self._roi_img = self._src_img[y:y + h, x:x + w].copy()
        # 生成红蓝双色的灰度图（突出对应颜色目标）
        self._separate_colors_dual()

    def _separate_colors_dual(self):
        """生成红蓝两种目标的灰度图（颜色通道相减，突出目标）"""
        channels = cv2.split(self._roi_img)  # 拆分BGR通道：channels[0]=B, 1=G, 2=R
        # 红色目标：R通道 - B通道（红色区域差值大，非红色区域差值小）
        self._gray_img_red = cv2.subtract(channels[2], channels[0])
        # 蓝色目标：B通道 - R通道（蓝色区域差值大，非蓝色区域差值小）
        self._gray_img_blue = cv2.subtract(channels[0], channels[2])

    def detect(self) -> int:
        """主检测函数：同时检测红蓝装甲板，返回检测结果状态（-1=无装甲板，0=检测成功）"""
        # 1. 分别检测红色和蓝色装甲板
        red_armors = self._detect_single_color(RED, self._gray_img_red)
        blue_armors = self._detect_single_color(BLUE, self._gray_img_blue)
        # 2. 合并红蓝装甲板结果
        self._armors = red_armors + blue_armors
        # 3. 绘制检测结果（差异化颜色）
        self._draw_detection_result()
        # 4. 返回检测状态
        return 0 if self._armors else -1

    def _detect_single_color(self, target_color: int, gray_img: np.ndarray) -> List[ArmorDescriptor]:
        """单颜色装甲板检测（复用逻辑，支持红色或蓝色）"""
        # 步骤1：亮度阈值化（过滤低亮度区域，保留高亮度灯条）
        _, bin_bright_img = cv2.threshold(
            gray_img,
            self._param.brightness_threshold,
            255,
            cv2.THRESH_BINARY
        )
        # 步骤2：形态学膨胀（增强灯条轮廓，连接断裂部分）
        dilate_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        bin_bright_img = cv2.dilate(bin_bright_img, dilate_kernel)
        # 步骤3：提取轮廓（只保留外轮廓，减少计算量）
        contours, _ = cv2.findContours(
            bin_bright_img.copy(),
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )
        # 步骤4：筛选有效灯条（面积、比例、紧凑度等）
        valid_lights = []
        self._filter_valid_lights(contours, valid_lights)
        if not valid_lights:
            return []  # 无有效灯条，返回空列表
        # 步骤5：灯条配对生成装甲板
        armors = self._match_light_to_armor(valid_lights, target_color, gray_img)
        return armors

    def _filter_valid_lights(self, contours: List[np.ndarray], valid_lights: List[LightDescriptor]):
        """筛选有效灯条（排除非灯条轮廓，如噪点、空心轮廓）"""
        for contour in contours:
            # 过滤1：面积过小（排除小噪点）
            contour_area = cv2.contourArea(contour)
            if contour_area < self._param.light_min_area:
                continue
            # 过滤2：轮廓点数过少（无法拟合椭圆）
            if len(contour) < 5:
                continue
            # 拟合灯条的旋转椭圆（获取中心、尺寸、角度）
            light_rot_ellipse = cv2.fitEllipse(contour)
            light_rec = list(light_rot_ellipse)  # 转换为列表，便于调整
            # 调整灯条角度和宽高（确保长度为竖长方向）
            self._adjust_light_rot_rect(light_rec)
            width, height = light_rec[1]
            # 过滤3：宽高比过大（非竖长形态，如横向线条）
            if width / height > self._param.light_max_ratio:
                continue
            # 过滤4：轮廓紧凑度过低（空心轮廓，如圆环）
            solidity = contour_area / (width * height)  # 紧凑度=轮廓面积/外接矩形面积
            if solidity < self._param.light_contour_min_solidity:
                continue
            # 扩展灯条检测范围（提高颜色匹配容错性）
            light_rec[1] = (
                width * self._param.light_color_detect_extend_ratio,
                height * self._param.light_color_detect_extend_ratio
            )
            # 添加到有效灯条列表
            valid_lights.append(LightDescriptor(tuple(light_rec)))

    def _match_light_to_armor(self, valid_lights: List[LightDescriptor],
                              armor_color: int, gray_img: np.ndarray) -> List[ArmorDescriptor]:
        """灯条配对生成装甲板（确保左右灯条符合装甲板结构）"""
        armors = []
        # 按灯条x坐标排序（便于从左到右配对）
        valid_lights.sort(key=lambda x: x.center[0])
        # 遍历所有灯条对（i<j，避免重复配对）
        for i in range(len(valid_lights)):
            left_light = valid_lights[i]
            for j in range(i + 1, len(valid_lights)):
                right_light = valid_lights[j]
                # 配对条件1：左右灯条角度差（避免倾斜方向差异过大）
                angle_diff = abs(left_light.angle - right_light.angle)
                if angle_diff > self._param.light_max_angle_diff_:
                    continue
                # 配对条件2：左右灯条长度差（避免尺寸差异过大）
                max_length = max(left_light.length, right_light.length)
                length_diff_ratio = abs(left_light.length - right_light.length) / max_length
                if length_diff_ratio > self._param.light_max_height_diff_ratio_:
                    continue
                # 计算灯条间距和平均长度
                light_dist = math.hypot(
                    left_light.center[0] - right_light.center[0],
                    left_light.center[1] - right_light.center[1]
                )
                mean_length = (left_light.length + right_light.length) / 2
                # 配对条件3：y轴偏差（避免上下错位过大）
                y_diff_ratio = abs(left_light.center[1] - right_light.center[1]) / mean_length
                if y_diff_ratio > self._param.light_max_y_diff_ratio_:
                    continue
                # 配对条件4：x轴间距（避免间距过小或过大）
                x_diff_ratio = abs(left_light.center[0] - right_light.center[0]) / mean_length
                if x_diff_ratio < self._param.light_min_x_diff_ratio_:
                    continue
                # 配对条件5：装甲板宽高比（间距/平均长度，符合大/小装甲板比例）
                armor_ratio = light_dist / mean_length
                if not (self._param.armor_min_aspect_ratio_ <= armor_ratio <= self._param.armor_max_aspect_ratio_):
                    continue
                # 判断装甲板类型（大/小）
                armor_type = BIG_ARMOR if armor_ratio > self._param.armor_big_armor_ratio else SMALL_ARMOR
                # 计算旋转评分（偏差越小，评分越高）
                ratio_offset = max(self._param.armor_big_armor_ratio - armor_ratio, 0) if armor_type == BIG_ARMOR else max(self._param.armor_small_armor_ratio - armor_ratio, 0)
                rotation_score = -(ratio_offset ** 2 + y_diff_ratio ** 2)
                # 初始化装甲板并添加到列表
                armor = ArmorDescriptor()
                armor.initialize(left_light, right_light, armor_type, armor_color, gray_img, rotation_score, self._param)
                armors.append(armor)
                break  # 每个灯条只配对一次，避免重复
        return armors

    def _draw_detection_result(self):
        """绘制检测结果（差异化颜色框选红蓝装甲板）"""
        self._debug_img = self._roi_img.copy()  # 基于ROI图像绘制
        if not self._armors:
            return
        # 遍历所有装甲板，按颜色绘制
        for armor in self._armors:
            # 转换顶点坐标为整数（OpenCV绘制要求）
            vertices = np.array(armor.vertex, np.int32).reshape((-1, 1, 2))
            # 按颜色选择框线和文字样式
            if armor.color == RED:
                box_color = RED_ARMOR_BOX
                text_color = RED_ARMOR_TEXT
                color_label = "Red"
            else:
                box_color = BLUE_ARMOR_BOX
                text_color = BLUE_ARMOR_TEXT
                color_label = "Blue"
            # 绘制装甲板框线（闭合多边形）
            cv2.polylines(self._debug_img, [vertices], True, box_color, 2)
            # 绘制装甲板类型标签（如"Red Big Armor"）
            armor_type = "Big Armor" if armor.type == BIG_ARMOR else "Small Armor"
            label_text = f"{color_label} {armor_type}"
            label_pos = (int(vertices[0][0][0]), int(vertices[0][0][1]) - 10)  # 文字位置在装甲板上方
            cv2.putText(self._debug_img, label_text, label_pos,
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, text_color, 2)

    @staticmethod
    def _adjust_light_rot_rect(light_rec: List[Any]):
        """调整灯条旋转矩形的角度和宽高（确保长度为竖长方向）"""
        angle = light_rec[2]
        width, height = light_rec[1]
        # 标准化角度到[-90°, 90°)
        while angle >= 90.0:
            angle -= 180.0
        while angle < -90.0:
            angle += 180.0
        # 若角度≥45°或<-45°，交换宽高（确保长度为竖长方向）
        if angle >= 45.0:
            light_rec[1] = (height, width)
            angle -= 90.0
        elif angle < -45.0:
            light_rec[1] = (height, width)
            angle += 90.0
        # 更新角度
        light_rec[2] = angle


class ArmorParamTuner:
    """装甲板参数调优工具类：提供可视化界面调整检测参数，支持参数保存/加载"""
    def __init__(self, detector: ArmorDetector, cam_index=0):
        self.detector = detector        # 装甲板检测器实例
        self.cam_index = cam_index      # 摄像头索引（默认0）
        self.cap = None                 # 摄像头捕获对象
        self.window_name = "Dual-Color Armor Tuner"  # 窗口名称
        self.trackbar_names = {}        # 滑动条名称与参数映射
        self.param_save_path = "dual_color_armor_params.json"  # 参数保存路径
        # 可调整的参数列表（与ArmorParam对应）
        self.tunable_params = [
            "brightness_threshold", "light_min_area", "light_max_ratio",
            "light_contour_min_solidity", "light_max_angle_diff_",
            "light_max_height_diff_ratio_", "light_max_y_diff_ratio_", "light_min_x_diff_ratio_"
        ]
        self.window_active = False      # 窗口活跃状态（避免回调异常）

    def _init_camera(self):
        """初始化摄像头（设置分辨率为1280×720）"""
        self.cap = cv2.VideoCapture(self.cam_index)
        if not self.cap.isOpened():
            raise Exception(f"Failed to open camera (index: {self.cam_index})")
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    def _create_trackbars(self):
        """创建参数调整滑动条（根据参数类型设置范围）"""
        if not self.window_active:
            return
        # 滑动条配置：(滑动条名称, 参数名, 最小值, 最大值, 默认值)
        trackbar_config = {
            "Brightness Threshold": ("brightness_threshold", 50, 255, self.detector._param.brightness_threshold),
            "Light Min Area": ("light_min_area", 20, 500, self.detector._param.light_min_area),
            "Light Max W/H Ratio": ("light_max_ratio", 0.1, 1.0, self.detector._param.light_max_ratio),
            "Light Min Solidity": ("light_contour_min_solidity", 0.1, 1.0, self.detector._param.light_contour_min_solidity),
            "Light Max Angle Diff (°)": ("light_max_angle_diff_", 1, 30, self.detector._param.light_max_angle_diff_),
            "Light Height Diff Ratio": ("light_max_height_diff_ratio_", 0.05, 0.8, self.detector._param.light_max_height_diff_ratio_),
            "Light Y Diff Ratio": ("light_max_y_diff_ratio_", 0.2, 5.0, self.detector._param.light_max_y_diff_ratio_),
            "Light X Min Diff Ratio": ("light_min_x_diff_ratio_", 0.1, 3.0, self.detector._param.light_min_x_diff_ratio_)
        }
        # 记录滑动条名称与参数的映射
        self.trackbar_names = {name: cfg[0] for name, cfg in trackbar_config.items()}
        # 创建每个滑动条
        for trackbar_name, (param_name, min_val, max_val, default_val) in trackbar_config.items():
            # 处理浮点型参数（放大100倍转为整数，避免滑动条精度问题）
            if isinstance(default_val, float) and (max_val - min_val) < 10:
                cv2.createTrackbar(
                    trackbar_name, self.window_name,
                    int(default_val * 100), int(max_val * 100),
                    self._on_trackbar_change
                )
                cv2.setTrackbarMin(trackbar_name, self.window_name, int(min_val * 100))
            else:
                cv2.createTrackbar(
                    trackbar_name, self.window_name,
                    int(default_val), int(max_val),
                    self._on_trackbar_change
                )
                cv2.setTrackbarMin(trackbar_name, self.window_name, int(min_val))
        # 初始化滑动条位置（确保与当前参数一致）
        self._sync_trackbars_with_params()

    def _on_trackbar_change(self, val):
        """滑动条值变化回调：更新检测器参数"""
        if not self.window_active:
            return
        # 找到触发变化的滑动条（避免遍历所有）
        target_trackbar = None
        for trackbar_name in self.trackbar_names.keys():
            try:
                current_val = cv2.getTrackbarPos(trackbar_name, self.window_name)
                target_trackbar = trackbar_name
                break
            except:
                continue
        if target_trackbar is None:
            return
        # 获取对应的参数名
        param_name = self.trackbar_names[target_trackbar]
        # 更新参数（浮点型参数需缩小100倍）
        try:
            current_val = cv2.getTrackbarPos(target_trackbar, self.window_name)
            param_default = getattr(self.detector._param, param_name)
            if isinstance(param_default, float) and (
                    param_name in ["light_max_ratio", "light_contour_min_solidity",
                                   "light_max_height_diff_ratio_", "light_max_y_diff_ratio_", "light_min_x_diff_ratio_"]
            ):
                setattr(self.detector._param, param_name, current_val / 100.0)
            else:
                setattr(self.detector._param, param_name, current_val)
        except Exception as e:
            print(f"Warning: Failed to update param '{param_name}': {str(e)}")

    def _sync_trackbars_with_params(self):
        """同步滑动条位置与当前参数值（确保一致）"""
        if not self.window_active:
            return
        for trackbar_name, param_name in self.trackbar_names.items():
            try:
                param_val = getattr(self.detector._param, param_name)
                # 浮点型参数放大100倍
                if isinstance(param_val, float) and (
                        param_name in ["light_max_ratio", "light_contour_min_solidity",
                                       "light_max_height_diff_ratio_", "light_max_y_diff_ratio_", "light_min_x_diff_ratio_"]
                ):
                    cv2.setTrackbarPos(trackbar_name, self.window_name, int(param_val * 100))
                else:
                    cv2.setTrackbarPos(trackbar_name, self.window_name, int(param_val))
            except Exception as e:
                print(f"Warning: Failed to sync trackbar '{trackbar_name}': {str(e)}")

    def _save_params(self):
        """保存当前参数到JSON文件"""
        try:
            param_dict = {param: getattr(self.detector._param, param) for param in self.tunable_params}
            with open(self.param_save_path, "w", encoding="utf-8") as f:
                json.dump(param_dict, f, indent=4)
            print(f"✅ Params saved to: {os.path.abspath(self.param_save_path)}")
        except Exception as e:
            print(f"❌ Failed to save params: {str(e)}")

    def _load_params(self):
        """从JSON文件加载历史参数"""
        if not os.path.exists(self.param_save_path):
            print(f"ℹ️ No saved params found, use default values")
            return
        try:
            with open(self.param_save_path, "r", encoding="utf-8") as f:
                param_dict = json.load(f)
            # 更新检测器参数（只更新已定义的参数）
            for param_name, param_val in param_dict.items():
                if param_name in self.tunable_params:
                    setattr(self.detector._param, param_name, param_val)
            print(f"✅ Loaded saved params from: {os.path.abspath(self.param_save_path)}")
        except Exception as e:
            print(f"❌ Failed to load params, use default values: {str(e)}")

    def _create_dual_screen(self, orig_frame: np.ndarray, detect_frame: np.ndarray) -> np.ndarray:
        """创建双屏显示（左侧原始图像，右侧检测结果）"""
        # 调整图像尺寸为640×720（适配窗口）
        orig_resized = cv2.resize(orig_frame, (640, 720))
        detect_resized = cv2.resize(detect_frame, (640, 720))
        # 添加文字标注
        cv2.putText(orig_resized, "Original Frame", (220, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        cv2.putText(detect_resized, "Detection Result (Red=Red, Blue=Blue)", (100, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        # 添加参数保存路径标注
        save_path_label = f"Params Save: {os.path.basename(self.param_save_path)}"
        cv2.putText(orig_resized, save_path_label, (10, 700),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        # 水平拼接双屏
        return np.hstack((orig_resized, detect_resized))

    def run(self):
        """启动参数调优工具（主循环）"""
        try:
            # 加载历史参数
            self._load_params()
            # 初始化摄像头
            self._init_camera()
            # 初始化窗口
            self.window_active = True
            cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(self.window_name, 1280, 720)
            # 创建滑动条
            self._create_trackbars()
            # 打印操作说明
            self._print_operation_tips()
            # 主循环（实时采集与检测）
            while True:
                # 检查窗口是否被关闭
                if not self.window_active or cv2.getWindowProperty(self.window_name, cv2.WND_PROP_VISIBLE) < 1:
                    break
                # 读取摄像头帧
                ret, frame = self.cap.read()
                if not ret:
                    print("❌ Failed to capture frame, exiting...")
                    break
                # 水平翻转图像（镜像显示，操作更直观）
                frame_mirrored = cv2.flip(frame, 1)
                frame_detect = frame_mirrored.copy()
                # 执行检测
                self.detector.load_img(frame_detect)
                self.detector.detect()
                # 将检测结果绘制到原始图像的ROI区域
                if self.detector._debug_img is not None:
                    x, y, w, h = self.detector._roi
                    frame_detect[y:y + h, x:x + w] = self.detector._debug_img
                # 创建双屏显示并展示
                dual_screen = self._create_dual_screen(frame_mirrored, frame_detect)
                cv2.imshow(self.window_name, dual_screen)
                # 键盘事件处理（q/ESC退出）
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q') or key == 27:
                    break
        except Exception as e:
            print(f"❌ Tuner error: {str(e)}")
        finally:
            # 清理资源
            self.window_active = False
            self._save_params()  # 退出时保存参数
            if self.cap is not None:
                self.cap.release()
            cv2.destroyAllWindows()
            print("\n✅ Tuner exited, resources released")

    def _print_operation_tips(self):
        """打印操作说明"""
        print("=" * 70)
        print("Dual-Color Armor Param Tuner (Support Red/Blue Armor)")
        print("Operation Tips:")
        print("1. Drag trackbars to adjust detection parameters (real-time effect)")
        print("2. Left Screen: Original Frame | Right Screen: Detection Result")
        print("3. Press 'q' or ESC / Close window to save params and exit")
        print(f"4. Params will be saved to: {os.path.abspath(self.param_save_path)}")
        print("=" * 70)


# ---------------------- 程序启动入口 ----------------------
if __name__ == "__main__":
    # 初始化检测器（默认支持红蓝双色）
    armor_detector = ArmorDetector()
    armor_detector.init()
    # 初始化参数调优工具（使用默认摄像头0）
    param_tuner = ArmorParamTuner(armor_detector, cam_index=0)
    # 启动调优工具
    param_tuner.run()