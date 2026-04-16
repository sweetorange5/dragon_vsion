# 导入项目依赖库（注释每个库的核心用途）
import cv2  # OpenCV库：用于图像处理（如轮廓检测、形态学操作、绘图、透视变换等）
import numpy as np  # 数值计算库：用于数组操作（如图像矩阵、数学运算）
import math  # 数学运算库：用于距离计算（如欧氏距离）、指数运算（如评分计算）
import json  # JSON库：用于检测参数的保存与加载（存储为json文件，便于复用）
import os  # 操作系统库：用于文件路径处理（如判断参数文件是否存在、获取绝对路径）
from typing import List, Tuple, Optional, Dict, Any  # 类型注解库：明确变量/函数类型，提升代码可读性

# ---------------------- 核心常量定义（装甲板检测的基础标识，避免魔法数字） ----------------------
RED = 1  # 颜色标识：红色装甲板（可代表己方或敌方，根据init()方法配置）
BLUE = 0  # 颜色标识：蓝色装甲板（同上）
BIG_ARMOR = 1  # 装甲板类型标识：大装甲板（间距/灯条长度比例更大）
SMALL_ARMOR = 0  # 装甲板类型标识：小装甲板（间距/灯条长度比例更小）
UNKNOWN_ARMOR = -1  # 装甲板类型标识：未知（未识别成功或不符合条件）


# ---------------------- 灯条描述类（存储单条灯条的核心几何特征，便于后续配对） ----------------------
class LightDescriptor:
    # 空构造方法：初始化灯条特征为默认值（0或空元组，避免属性未定义）
    def __init__(self):
        self.width = 0.0  # 灯条宽度（浮点型，单位：像素）
        self.length = 0.0  # 灯条长度（浮点型，单位：像素，竖长方向为长度）
        self.center = (0.0, 0.0)  # 灯条中心坐标（(x, y)，浮点型，单位：像素）
        self.angle = 0.0  # 灯条旋转角度（浮点型，单位：度，范围[-45°, 45°]）
        self.area = 0.0  # 灯条面积（宽度×长度，浮点型，单位：像素²）

    # 带参构造方法：通过灯条旋转矩形信息快速初始化（核心构造方式）
    # 参数light：旋转矩形元组，格式为(中心坐标(x,y), (宽度, 长度), 旋转角度)
    def __init__(self, light: Tuple[Tuple[float, float], Tuple[float, float], float]):
        self.width = light[1][0]  # 从旋转矩形中提取灯条宽度
        self.length = light[1][1]  # 从旋转矩形中提取灯条长度
        self.center = light[0]  # 从旋转矩形中提取灯条中心坐标
        self.angle = light[2]  # 从旋转矩形中提取灯条旋转角度
        self.area = self.width * self.length  # 计算灯条面积（简化计算，避免重复调用contourArea）

    # 方法：返回灯条的旋转矩形信息（与带参构造的输入格式一致，便于复用）
    def rec(self) -> Tuple[Tuple[float, float], Tuple[float, float], float]:
        return (self.center, (self.width, self.length), self.angle)


# ---------------------- 装甲板参数类（存储所有检测阈值与配置，集中管理便于调试） ----------------------
class ArmorParam:
    def __init__(self):
        # 1. 亮度与颜色相关参数（影响灯条提取的基础阈值）
        self.brightness_threshold = 100.0  # 灯条亮度阈值：仅保留亮度≥该值的像素（0-255），过滤暗部噪声
        self.color_threshold = 40  # 颜色对比度阈值（预留，用于颜色通道差值过滤）
        self.light_color_detect_extend_ratio = 1.1  # 灯条检测范围扩展比例：扩大灯条矩形，避免漏检装甲板区域

        # 2. 灯条筛选参数（过滤非灯条轮廓，如噪声、横向线条）
        self.light_min_area = 95.0  # 灯条最小面积：过滤＜该值的小噪声（如反光点、灰尘）
        self.light_max_angle = 45.0  # 灯条最大旋转角度（预留，当前通过adjust_rec()归一到[-45°,45°]）
        self.light_min_size = 5.0  # 灯条最小尺寸（预留，过滤极小轮廓）
        self.light_contour_min_solidity = 0.5  # 灯条最小紧凑度：轮廓面积/外接矩形面积，过滤空心/细长轮廓
        self.light_max_ratio = 0.25  # 灯条最大宽高比（宽度/长度）：确保灯条为竖长形态，过滤横向干扰

        # 3. 灯条配对参数（确保左右灯条符合装甲板结构，避免误配）
        self.light_max_angle_diff_ = 7.0  # 左右灯条最大角度差：超过该值则不配对（避免一正一斜的灯条）
        self.light_max_height_diff_ratio_ = 0.2  # 左右灯条长度差比例：超过则不配对（同一装甲板灯条尺寸应接近）
        self.light_max_y_diff_ratio_ = 0.5  # 左右灯条y轴偏差比例：y轴差/平均长度，超过则不配对（避免上下错位）
        self.light_min_x_diff_ratio_ = 0.5  # 左右灯条x轴最小间距比例：x轴差/平均长度，低于则不配对（避免过近）

        # 4. 装甲板类型判定参数（区分大/小装甲板）
        self.armor_big_armor_ratio = 7.9  # 大装甲板比例阈值：间距/灯条长度＞该值为大装甲板
        self.armor_small_armor_ratio = 5.3  # 小装甲板比例阈值：间距/灯条长度≤该值为小装甲板
        self.armor_min_aspect_ratio_ = 0.4  # 装甲板最小宽高比：过滤过窄的无效区域
        self.armor_max_aspect_ratio_ = 5.0  # 装甲板最大宽高比：过滤过宽的无效区域

        # 5. 评分与跟踪相关参数（用于装甲板优先级排序与后续跟踪）
        self.sight_offset_normalized_base = 200.0  # 视野偏移归一化基准（预留，用于跟踪偏差计算）
        self.area_normalized_base = 1000.0  # 面积归一化基准（用于尺寸评分计算，面积越大评分越高）
        self.enemy_color = BLUE  # 默认敌方颜色：蓝色（可通过init()方法修改）
        self.max_track_num = 3000  # 最大跟踪数量（预留，用于多目标跟踪）


# ---------------------- 装甲板描述类（存储单块装甲板的特征、评分与状态，便于筛选最优） ----------------------
class ArmorDescriptor:
    def __init__(self):
        self.lightPairs = [None, None]  # 装甲板的左右灯条对：存储两个灯条的旋转矩形信息
        self.sizeScore = 0.0  # 尺寸评分：装甲板面积越大，评分越高（用于优先级排序）
        self.distScore = 0.0  # 距离评分（预留，用于距离越近评分越高的场景）
        self.rotationScore = 0.0  # 旋转评分：灯条匹配度越高（角度/位置偏差小），评分越高（负值，绝对值越小越好）
        self.finalScore = 0.0  # 最终评分：综合尺寸、旋转等评分，用于筛选最优装甲板
        self.vertex = [(0.0, 0.0)] * 4  # 装甲板四个顶点坐标：顺时针排序（左上、右上、右下、左下）
        self.frontImg = None  # 装甲板正面图：通过透视变换矫正后的图像（预留，用于数字识别）
        self.type = UNKNOWN_ARMOR  # 装甲板类型：大/小/未知（初始化时赋值）

    # 方法：初始化装甲板信息（核心方法，从灯条对生成装甲板）
    # 参数说明：
    # l_light/r_light：左右灯条的LightDescriptor对象
    # armor_type：装甲板类型（BIG_ARMOR/SMALL_ARMOR）
    # gray_img：分色后的灰度图（用于生成正面图）
    # rotation_score：旋转评分（灯条匹配度）
    # param：ArmorParam对象（获取面积归一化基准）
    def initialize(self, l_light: LightDescriptor, r_light: LightDescriptor, armor_type: int,
                   gray_img: np.ndarray, rotation_score: float, param: ArmorParam):
        # 1. 存储左右灯条的旋转矩形信息
        self.lightPairs[0] = l_light.rec()
        self.lightPairs[1] = r_light.rec()

        # 2. 扩展灯条尺寸（长度×2）：确保覆盖装甲板主体区域（灯条只是装甲板的一部分）
        ex_l_size = (int(self.lightPairs[0][1][0]), int(self.lightPairs[0][1][1] * 2))
        ex_r_size = (int(self.lightPairs[1][1][0]), int(self.lightPairs[1][1][1] * 2))
        ex_l_light = (self.lightPairs[0][0], ex_l_size, self.lightPairs[0][2])
        ex_r_light = (self.lightPairs[1][0], ex_r_size, self.lightPairs[1][2])

        # 3. 计算扩展后灯条的四个顶点（用于确定装甲板顶点）
        pts_l = self.get_rotated_rect_points(ex_l_light)  # 左灯条顶点
        pts_r = self.get_rotated_rect_points(ex_r_light)  # 右灯条顶点

        # 4. 确定装甲板的四个顶点（顺时针排序，确保后续透视变换正确）
        upper_l = pts_l[2]  # 左灯条上顶点
        lower_l = pts_l[3]  # 左灯条下顶点
        upper_r = pts_r[1]  # 右灯条上顶点
        lower_r = pts_r[0]  # 右灯条下顶点
        self.vertex = [upper_l, upper_r, lower_r, lower_l]

        # 5. 存储装甲板类型与旋转评分
        self.type = armor_type
        self.rotationScore = rotation_score

        # 6. 生成装甲板正面图（透视变换，将倾斜装甲板转为正视图，预留用于数字识别）
        self.get_front_img(gray_img)

        # 7. 计算尺寸评分：面积归一化后用指数函数映射（面积越大，评分越高，便于筛选近目标）
        normalized_area = cv2.contourArea(np.array(self.vertex)) / param.area_normalized_base
        self.sizeScore = math.exp(normalized_area)

    # 静态方法：计算旋转矩形的四个顶点（OpenCV内置boxPoints封装，返回列表格式）
    @staticmethod
    def get_rotated_rect_points(rot_rect: Tuple[Tuple[float, float], Tuple[float, float], float]) -> List[
        Tuple[float, float]]:
        box = cv2.boxPoints(rot_rect)  # OpenCV函数：根据旋转矩形计算四个顶点（顺序为任意）
        return [(p[0], p[1]) for p in box]  # 转换为列表格式，便于后续顶点排序

    # 方法：透视变换生成装甲板正面图（核心作用：矫正倾斜，便于后续数字识别或尺寸测量）
    def get_front_img(self, gray_img: np.ndarray):
        tl, tr, br, bl = self.vertex  # 装甲板四个顶点（左上、右上、右下、左下，已排序）
        # 根据装甲板类型设置目标尺寸（行业常用尺寸，大装甲板92×50，小装甲板50×50，单位：像素）
        if self.type == BIG_ARMOR:
            width, height = 92, 50
        else:
            width, height = 50, 50

        # 透视变换核心逻辑：将倾斜的装甲板转为正视图
        src = np.float32([tl, tr, br, bl])  # 原始顶点（装甲板倾斜状态）
        dst = np.float32([[0, 0], [width, 0], [width, height], [0, height]])  # 目标顶点（正视图，轴对齐）
        persp_mat = cv2.getPerspectiveTransform(src, dst)  # 计算透视变换矩阵
        # 执行透视变换：将灰度图中的装甲板区域转为正视图
        self.frontImg = cv2.warpPerspective(gray_img, persp_mat, (width, height))

    # 方法：重置装甲板所有信息为默认值（用于多帧检测时的状态清零，避免残留旧数据）
    def clear(self):
        self.rotationScore = 0
        self.sizeScore = 0
        self.distScore = 0
        self.finalScore = 0
        self.vertex = [(0.0, 0.0)] * 4
        self.type = UNKNOWN_ARMOR


# ---------------------- 装甲板检测核心类（实现从图像输入到装甲板输出的完整流程） ----------------------
class ArmorDetector:
    def __init__(self):
        # 1. 颜色配置（默认己方红色，敌方蓝色，可通过init()修改）
        self._enemy_color = BLUE  # 敌方颜色（检测目标）
        self._self_color = RED  # 己方颜色（用于区分目标）

        # 2. 图像与ROI相关（ROI：感兴趣区域，减少计算量，排除边缘噪声）
        self._roi = None  # ROI坐标：(x, y, w, h)，x/y为左上角坐标，w/h为宽高
        self._src_img = None  # 原始输入图像（BGR格式，未修改）
        self._roi_img = None  # ROI区域的图像（从原始图像裁剪，用于后续处理）
        self._gray_img = None  # 分色后的灰度图（突出敌方灯条，抑制其他颜色）

        # 3. 检测结果与调试相关
        self._armors = []  # 检测到的装甲板列表（存储ArmorDescriptor对象）
        self._debug_img = None  # 调试图像：在ROI图像上绘制轮廓、灯条、装甲板，便于调试
        self._param = ArmorParam()  # 检测参数对象：存储所有阈值与配置

    # 方法：初始化己方颜色，自动设置敌方颜色（核心逻辑：己方与敌方颜色相反）
    # 参数self_color：己方颜色（RED/BLUE）
    def init(self, self_color: int):
        if self_color == RED:
            self._enemy_color = BLUE  # 己方红色 → 敌方蓝色
        else:
            self._enemy_color = RED  # 己方蓝色 → 敌方红色
        self._self_color = self_color

    # 方法：加载输入图像，并设置ROI区域（减少计算量，排除图像边缘的无效区域）
    # 参数img：输入图像（BGR格式，通常来自摄像头）
    def load_img(self, img: np.ndarray):
        self._src_img = img.copy()  # 保存原始图像（避免后续修改影响原始数据）
        height, width = self._src_img.shape[:2]  # 获取图像尺寸（高、宽，单位：像素）
        # 设置ROI：距离图像边缘50像素，避免边缘噪声（如摄像头边框、暗角）
        self._roi = (50, 50, width - 100, height - 100)
        x, y, w, h = self._roi  # 解析ROI坐标：x（左）、y（上）、w（宽）、h（高）
        self._roi_img = self._src_img[y:y + h, x:x + w].copy()  # 裁剪ROI区域图像

    # 方法：核心检测流程（从分色到装甲板输出，返回检测状态：0=成功，-1=失败）
    def detect(self) -> int:
        # 1. 分色处理：突出敌方灯条，抑制其他颜色（核心步骤，决定灯条提取效果）
        self._gray_img = self.separate_colors()

        # 2. 动态更新形态学参数：根据距离和亮度调整，适配不同环境（优化步骤）
        self.update_morphology_params()

        # 3. 亮度阈值化：将分色后的灰度图转为二值图（白色=灯条候选，黑色=背景）
        _, bin_bright_img = cv2.threshold(
            self._gray_img,
            self._param.brightness_threshold,  # 亮度阈值（来自参数配置，可动态调整）
            255,  # 最大值：超过阈值的像素设为255（白色）
            cv2.THRESH_BINARY  # 二值化类型：超过阈值取最大值，否则取0（黑色）
        )

        # 4. 专业形态学处理：修复灯条边缘、去除噪声（优化步骤，解决灯条断裂问题）
        bin_bright_img = self.optimize_morphology(bin_bright_img)

        # 5. 轮廓检测：提取二值图中的所有外轮廓（灯条候选区域）
        contours, _ = cv2.findContours(
            bin_bright_img.copy(),  # 输入二值图（复制避免修改原始数据）
            cv2.RETR_EXTERNAL,  # 只检测最外层轮廓，减少计算量
            cv2.CHAIN_APPROX_SIMPLE  # 简化轮廓：去除冗余顶点，保留关键顶点
        )

        # 6. 初始化调试图像：在ROI图像上绘制轮廓，便于观察轮廓检测效果
        self._debug_img = self._roi_img.copy()
        cv2.drawContours(self._debug_img, contours, -1, (0, 0, 255), 1)  # 红色绘制所有轮廓，线宽1

        # 7. 筛选有效灯条：从轮廓中过滤非灯条区域（如噪声、横向线条）
        light_infos = []  # 存储有效灯条（LightDescriptor对象）
        self.filter_contours(contours, light_infos)
        if not light_infos:  # 无有效灯条，返回检测失败
            return -1

        # 8. 绘制有效灯条：在调试图像上绘制灯条，便于观察灯条筛选效果
        self.draw_light_info(light_infos)

        # 9. 灯条配对生成装甲板：将有效灯条两两配对，符合条件的组成装甲板
        self._armors = self.match_armor(light_infos)
        if not self._armors:  # 无匹配的装甲板，返回检测失败
            return -1

        # 10. 绘制装甲板：在调试图像上绘制装甲板边框与类型，便于验证检测结果
        for armor in self._armors:
            points = np.array(armor.vertex, np.int32)  # 转换顶点为整数（OpenCV绘图要求）
            points = points.reshape((-1, 1, 2))  # 调整形状为OpenCV绘图格式（(4,1,2)）
            # 绘制装甲板边框：绿色（0,255,0），线宽2，闭合多边形
            cv2.polylines(self._debug_img, [points], True, (0, 255, 0), 2)
            # 确定装甲板类型文字（大/小）
            armor_type = "Big Armor" if armor.type == BIG_ARMOR else "Small Armor"
            # 绘制类型文字：黄色（0,255,255），字体大小0.5，线宽2，位置在装甲板上方10像素
            cv2.putText(self._debug_img, armor_type,
                        (int(points[0][0][0]), int(points[0][0][1]) - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)

        # 11. 检测成功，返回0
        return 0

    # 方法：动态更新形态学相关参数（根据距离和亮度适配环境，提升鲁棒性）
    def update_morphology_params(self):
        """动态更新形态学相关参数（灯条最小面积、亮度阈值）"""
        # 1. 简化距离估计：根据装甲板面积粗略判断距离（面积越大，距离越近）
        if self._armors:  # 若已有检测到的装甲板，用其面积估计距离
            armor = self._armors[0]
            area = cv2.contourArea(np.array(armor.vertex))  # 装甲板轮廓面积
            distance = 1000 / (area + 1)  # 简化公式：面积越大，距离越小（+1避免除零）
        else:  # 若无装甲板，默认距离为2.0（中等距离）
            distance = 2.0

        # 2. 动态调整灯条最小面积：距离越近，灯条面积越大，最小面积阈值越高（过滤小噪声）
        if distance < 1.5:  # 近距离（＜1.5米）：灯条面积大，最小面积设150
            self._param.light_min_area = 150
        elif distance < 3.0:  # 中等距离（1.5-3.0米）：最小面积设100
            self._param.light_min_area = 100
        else:  # 远距离（＞3.0米）：灯条面积小，最小面积设70（避免漏检）
            self._param.light_min_area = 70

        # 3. 动态调整亮度阈值：根据图像亮度均值调整（避免强光过曝或弱光漏检）
        v_channel = cv2.cvtColor(self._roi_img, cv2.COLOR_BGR2HSV)[:, :, 2]  # 提取HSV的V通道（亮度）
        brightness = np.mean(v_channel)  # 计算图像平均亮度（0-255）
        # 亮度阈值 = 平均亮度×0.7，限制在100-255之间（避免过严或过松）
        self._param.brightness_threshold = max(100, min(255, int(brightness * 0.7)))

    # 方法：专业级形态学处理（修复灯条边缘、去除噪声，解决强光/弱光下的灯条断裂问题）
    def optimize_morphology(self, bin_bright_img):
        """专业级形态学处理流程（闭运算+边缘修复）"""
        # 1. 获取当前画面亮度：用于动态选择形态学核大小（适配不同光照）
        v_channel = cv2.cvtColor(self._roi_img, cv2.COLOR_BGR2HSV)[:, :, 2]
        brightness = np.mean(v_channel)

        # 2. 动态选择形态学核大小：根据亮度调整，强光用小核，弱光用大核（核心优化）
        if brightness > 220:  # 强光环境：噪声多，用小核（3×20）避免放大噪声
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 33))
        elif brightness > 180:  # 标准环境：中等核（3×25）
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 33))
        elif brightness > 120:  # 弱光环境：灯条暗，用大核（3×30）增强灯条
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 33))
        else:  # 极弱光环境：最大核（3×35），尽可能保留灯条
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 33))

        # 3. 闭运算：先膨胀后腐蚀，填充灯条内部小孔，修复轻微断裂（核心形态学操作）
        bin_bright_img = cv2.morphologyEx(bin_bright_img, cv2.MORPH_CLOSE, kernel, iterations=1)

        # 4. 灯条边缘修复：处理严重断裂的灯条，用最小外接矩形替代不规则轮廓
        bin_bright_img = self.repair_light_bar_edges(bin_bright_img)

        return bin_bright_img

    # 方法：修复灯条边缘断裂问题（针对弱光/噪声导致的灯条不连续）
    def repair_light_bar_edges(self, mask):
        """修复灯条边缘断裂问题（只处理竖长的灯条轮廓）"""
        # 提取掩码中的所有轮廓（可能包含断裂的灯条）
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        fixed_mask = np.zeros_like(mask)  # 初始化修复后的掩码（全黑）

        for cnt in contours:
            # 计算轮廓的边界框（x,y=左上角，w=宽，h=高）
            x, y, w, h = cv2.boundingRect(cnt)
            aspect_ratio = h / w if w != 0 else 0  # 计算宽高比（竖长轮廓h/w大）
            contour_area = cv2.contourArea(cnt)  # 计算轮廓面积

            # 只处理竖长的灯条轮廓（宽高比>4.0，高度>20像素，避免小噪声）
            if aspect_ratio > 4.0 and h > 20:
                perimeter = cv2.arcLength(cnt, True)  # 计算轮廓周长（闭合轮廓）
                # 计算轮廓紧凑度：面积/（宽×高），值越接近1越接近矩形
                solidity = contour_area / (w * h + 1e-6) if w * h > 0 else 0

                # 若轮廓不规则（周长占比大或紧凑度低），用最小外接矩形替代（修复断裂）
                if perimeter / (w * h + 1e-6) > 0.5 or solidity < 0.7:
                    rect = cv2.minAreaRect(cnt)  # 计算最小外接矩形（旋转矩形）
                    box = cv2.boxPoints(rect)  # 计算矩形顶点
                    box = np.int64(box)  # 转换为整数
                    cv2.drawContours(fixed_mask, [box], 0, 255, -1)  # 填充矩形（白色）
                else:
                    # 轮廓规则，直接保留原轮廓
                    cv2.drawContours(fixed_mask, [cnt], 0, 255, -1)

        return fixed_mask

    # 方法：分色处理（根据敌方颜色，通过通道减法突出灯条，抑制其他颜色）
    def separate_colors(self) -> np.ndarray:
        channels = cv2.split(self._roi_img)  # 拆分BGR通道：channels[0]=B，channels[1]=G，channels[2]=R
        if self._enemy_color == RED:
            # 敌方为红色：用R通道（channels[2]）减去B通道（channels[0]），突出红色区域
            gray_img = cv2.subtract(channels[2], channels[0])
        else:
            # 敌方为蓝色：用B通道（channels[0]）减去R通道（channels[2]），突出蓝色区域
            gray_img = cv2.subtract(channels[0], channels[2])
        return gray_img

    # 方法：筛选有效灯条（从轮廓中过滤非灯条区域，核心筛选逻辑）
    def filter_contours(self, contours: List[np.ndarray], light_infos: List[LightDescriptor]):
        for contour in contours:  # 遍历每个检测到的轮廓
            # 1. 过滤面积过小的轮廓：小于灯条最小面积，判定为噪声
            contour_area = cv2.contourArea(contour)
            if contour_area < self._param.light_min_area:
                continue

            # 2. 过滤顶点数过少的轮廓：小于5个顶点，无法拟合椭圆（旋转矩形）
            if len(contour) < 5:
                continue

            # 3. 拟合椭圆（旋转矩形）：通过椭圆获取灯条的中心、尺寸、角度（核心步骤）
            light_rot_rect = cv2.fitEllipse(contour)  # 格式：(中心, (宽, 长), 角度)

            # 4. 调整旋转矩形的角度和宽高：确保长度为竖长方向，角度在[-45°,45°]
            light_rec = [light_rot_rect[0], light_rot_rect[1], light_rot_rect[2]]  # 转为列表便于修改
            self.adjust_rec(light_rec)

            # 5. 提取调整后的宽高
            width, height = light_rec[1]

            # 6. 过滤宽高比过大的轮廓：灯条应为竖长（宽/长≤最大比例），排除横向干扰
            # 7. 过滤紧凑度过低的轮廓：灯条应为实心（面积/外接矩形面积≥最小紧凑度），排除空心/细长轮廓
            if (width / height > self._param.light_max_ratio or
                    contour_area / (width * height) < self._param.light_contour_min_solidity):
                continue

            # 8. 扩展灯条尺寸：根据扩展比例扩大灯条矩形，避免漏检装甲板区域
            light_rec[1] = (
                width * self._param.light_color_detect_extend_ratio,
                height * self._param.light_color_detect_extend_ratio
            )

            # 9. 转换为LightDescriptor对象，加入有效灯条列表
            adjusted_rot_rect = (light_rec[0], light_rec[1], light_rec[2])
            light_infos.append(LightDescriptor(adjusted_rot_rect))

    # 方法：在调试图像上绘制有效灯条（黄色边框，便于观察灯条筛选效果）
    def draw_light_info(self, light_infos: List[LightDescriptor]):
        for light_info in light_infos:
            rot_rect = light_info.rec()  # 获取灯条的旋转矩形信息
            # 计算旋转矩形的四个顶点（整数格式，用于绘图）
            points = cv2.boxPoints(rot_rect).astype(np.int32)
            points = points.reshape((-1, 1, 2))  # 调整为OpenCV绘图格式
            # 绘制灯条边框：黄色（0,255,255），线宽2，闭合多边形
            cv2.polylines(self._debug_img, [points], True, (0, 255, 255), 2)

    # 方法：灯条配对生成装甲板（核心配对逻辑，确保只有符合条件的灯条对组成装甲板）
    def match_armor(self, light_infos: List[LightDescriptor]) -> List[ArmorDescriptor]:
        armors = []  # 存储匹配成功的装甲板
        # 按灯条中心x坐标排序：确保左灯条在右灯条左侧，避免重复配对（i<j）
        light_infos.sort(key=lambda x: x.center[0])

        # 双重循环：遍历所有灯条对（i为左灯条，j为右灯条，j>i）
        for i in range(len(light_infos)):
            for j in range(i + 1, len(light_infos)):
                left_light = light_infos[i]  # 左灯条
                right_light = light_infos[j]  # 右灯条

                # 1. 过滤角度差过大的灯条对：左右灯条角度应接近（避免一正一斜）
                angle_diff = abs(left_light.angle - right_light.angle)
                if angle_diff > self._param.light_max_angle_diff_:
                    continue

                # 2. 过滤长度差过大的灯条对：左右灯条长度应接近（同一装甲板尺寸一致）
                max_len = max(left_light.length, right_light.length)
                len_diff_ratio = abs(left_light.length - right_light.length) / max_len
                if len_diff_ratio > self._param.light_max_height_diff_ratio_:
                    continue

                # 3. 计算灯条间的关键距离参数（用于后续筛选）
                dis = math.hypot(  # 欧氏距离：两灯条中心间距（单位：像素）
                    left_light.center[0] - right_light.center[0],
                    left_light.center[1] - right_light.center[1]
                )
                mean_len = (left_light.length + right_light.length) / 2  # 两灯条平均长度（单位：像素）
                y_diff = abs(left_light.center[1] - right_light.center[1])  # 两灯条y轴偏差（垂直方向）
                y_diff_ratio = y_diff / mean_len  # y轴偏差比例（相对平均长度）
                x_diff = abs(left_light.center[0] - right_light.center[0])  # 两灯条x轴间距（水平方向）
                x_diff_ratio = x_diff / mean_len  # x轴间距比例（相对平均长度）
                ratio = dis / mean_len  # 两灯条间距/平均长度（用于判定装甲板类型）

                # 4. 过滤不符合间距/偏差要求的灯条对（确保符合装甲板结构）
                if (y_diff_ratio > self._param.light_max_y_diff_ratio_ or  # y轴偏差过大（上下错位）
                        x_diff_ratio < self._param.light_min_x_diff_ratio_ or  # x轴间距过小（太近）
                        ratio < self._param.armor_min_aspect_ratio_ or  # 装甲板宽高比过小（过窄）
                        ratio > self._param.armor_max_aspect_ratio_):  # 装甲板宽高比过大（过宽）
                    continue

                # 5. 判定装甲板类型（大/小）：根据间距/平均长度比例
                armor_type = BIG_ARMOR if ratio > self._param.armor_big_armor_ratio else SMALL_ARMOR

                # 6. 计算旋转评分：偏差越小，评分越高（负值，绝对值越小越好）
                if armor_type == BIG_ARMOR:
                    # 大装甲板：计算比例偏差（实际比例-大装甲比例，取非负）
                    rati_off = max(self._param.armor_big_armor_ratio - ratio, 0)
                else:
                    # 小装甲板：计算比例偏差（实际比例-小装甲比例，取非负）
                    rati_off = max(self._param.armor_small_armor_ratio - ratio, 0)
                y_off = y_diff / mean_len  # y轴偏差比例
                rotation_score = -(rati_off ** 2 + y_off ** 2)  # 评分=-(比例偏差² + y轴偏差²)

                # 7. 创建装甲板对象，初始化信息，加入装甲板列表
                armor = ArmorDescriptor()
                armor.initialize(left_light, right_light, armor_type, self._gray_img, rotation_score, self._param)
                armors.append(armor)

                # 跳出j循环：避免左灯条与多个右灯条配对（取第一个匹配的右灯条，减少冗余）
                break

        return armors

    # 静态方法：调整旋转矩形的角度和宽高（确保长度为竖长方向，角度在[-45°,45°]）
    @staticmethod
    def adjust_rec(rot_rect: List[Any]):
        angle = rot_rect[2]  # 旋转矩形的原始角度（可能超出[-45°,45°]）
        width, height = rot_rect[1]  # 原始宽高（可能宽>长，不符合竖长灯条）

        # 1. 角度归一化：将角度调整到[-90°, 90°]范围
        while angle >= 90.0:
            angle -= 180.0
        while angle < -90.0:
            angle += 180.0

        # 2. 宽高交换：若角度≥45°或<-45°，交换宽高，确保长度为竖长方向
        if angle >= 45.0:
            rot_rect[1] = (height, width)  # 交换宽高
            angle -= 90.0  # 角度减90°，归一到[-45°,45°]
        elif angle < -45.0:
            rot_rect[1] = (height, width)  # 交换宽高
            angle += 90.0  # 角度加90°，归一到[-45°,45°]

        # 3. 保存调整后的角度
        rot_rect[2] = angle


# ---------------------- 调试工具类（可视化调整检测参数，支持参数保存/加载，提升调试效率） ----------------------
class ArmorParamTuner:
    # 构造方法：初始化调试器（关联检测器与相机）
    # 参数：
    # detector：ArmorDetector对象（用于修改参数和执行检测）
    # cam_index：相机索引（默认0，即系统默认摄像头）
    def __init__(self, detector: ArmorDetector, cam_index=1):
        self.detector = detector  # 关联的装甲板检测器
        self.cam_index = cam_index  # 相机索引
        self.cap = None  # 相机捕获对象（OpenCV的VideoCapture）
        self.window_name = "Armor Param Tuner"  # 调试窗口名称
        self.trackbar_names = {}  # 滑动条名称与参数名的映射（{滑动条显示名: 参数名}）
        self.param_save_path = "armor_params.json"  # 参数保存路径（JSON文件，便于复用）
        # 可调参数列表：定义哪些参数支持滑动条调整（与ArmorParam的属性对应）
        self.tunable_params = [
            "brightness_threshold", "light_min_area", "light_max_ratio",
            "light_contour_min_solidity", "light_max_angle_diff_",
            "light_max_height_diff_ratio_", "light_max_y_diff_ratio_", "light_min_x_diff_ratio_"
        ]
        self.window_active = False  # 窗口激活状态（控制滑动条回调，避免窗口关闭后报错）

    # 方法：初始化相机（打开相机并设置分辨率，确保图像质量与性能平衡）
    def _init_camera(self):
        self.cap = cv2.VideoCapture(self.cam_index)  # 打开指定索引的相机
        if not self.cap.isOpened():  # 相机打开失败，抛出异常（提示用户检查相机）
            raise Exception(f"Failed to open camera (index: {self.cam_index})")
        # 设置相机分辨率为1280×720（平衡清晰度与实时性，避免过高分辨率导致卡顿）
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    # 方法：创建滑动条（用于动态调整检测参数，支持浮点型参数处理）
    def _create_trackbars(self):
        if not self.window_active:  # 窗口未激活，直接返回（避免无效操作）
            return

        # 滑动条配置字典：key=滑动条显示名称，value=(参数名, 最小值, 最大值, 默认值)
        params_to_tune = {
            "Brightness Threshold": ("brightness_threshold", 150, 255, self.detector._param.brightness_threshold),
            "Light Min Area": ("light_min_area", 50, 300, self.detector._param.light_min_area),
            "Light Max Ratio (W/H)": ("light_max_ratio", 0.1, 1.0, self.detector._param.light_max_ratio),
            "Light Min Solidity": (
                "light_contour_min_solidity", 0.1, 1.0, self.detector._param.light_contour_min_solidity),
            "Light Max Angle Diff": ("light_max_angle_diff_", 1, 20, self.detector._param.light_max_angle_diff_),
            "Light Max Height Diff Ratio": (
                "light_max_height_diff_ratio_", 0.05, 0.5, self.detector._param.light_max_height_diff_ratio_),
            "Light Max Y Diff Ratio": (
                "light_max_y_diff_ratio_", 0.5, 5.0, self.detector._param.light_max_y_diff_ratio_),
            "Light Min X Diff Ratio": (
                "light_min_x_diff_ratio_", 0.1, 2.0, self.detector._param.light_min_x_diff_ratio_)
        }

        # 建立滑动条名称与参数名的映射（用于回调函数中关联滑动条与参数）
        self.trackbar_names = {name: attr for name, (attr, _, _, _) in params_to_tune.items()}

        # 遍历配置，创建每个滑动条
        for trackbar_name, (attr, min_val, max_val, default_val) in params_to_tune.items():
            # 处理浮点型参数：OpenCV滑动条只支持整数，将浮点值×100转为整数（后续回调再还原）
            if isinstance(default_val, float) and max_val - min_val < 10:
                cv2.createTrackbar(
                    trackbar_name, self.window_name,
                    int(default_val * 100),  # 默认值（×100，转为整数）
                    int(max_val * 100),  # 最大值（×100，转为整数）
                    self._on_trackbar  # 滑动条回调函数（参数变化时触发）
                )
                cv2.setTrackbarMin(trackbar_name, self.window_name, int(min_val * 100))  # 设置最小值（×100）
            # 处理整型参数：直接使用原始值创建滑动条
            else:
                cv2.createTrackbar(
                    trackbar_name, self.window_name,
                    int(default_val),  # 默认值（整数）
                    int(max_val),  # 最大值（整数）
                    self._on_trackbar  # 回调函数
                )
                cv2.setTrackbarMin(trackbar_name, self.window_name, int(min_val))  # 设置最小值（整数）

        # 同步参数到滑动条：确保滑动条初始位置与检测器当前参数一致
        self._update_trackbars_from_params()

    # 方法：滑动条回调函数（滑动条值变化时，更新检测器的对应参数）
    def _on_trackbar(self, val):
        if not self.window_active:  # 窗口未激活，直接返回（避免窗口关闭后回调报错）
            return

        # 找到当前变化的滑动条名称（遍历映射，验证滑动条是否存在）
        trackbar_name = None
        for name, attr in self.trackbar_names.items():
            try:
                # 尝试获取滑动条位置：存在则为当前变化的滑动条
                current_val = cv2.getTrackbarPos(name, self.window_name)
                trackbar_name = name
                break
            except:
                continue  # 滑动条不存在，跳过

        if trackbar_name is None:  # 未找到有效滑动条，返回
            return

        # 获取滑动条对应的参数名（从映射中查找）
        attr = self.trackbar_names[trackbar_name]
        try:
            # 获取滑动条当前值
            current_val = cv2.getTrackbarPos(trackbar_name, self.window_name)
            # 获取参数的默认类型（判断是否为浮点型）
            param_default = getattr(self.detector._param, attr)

            # 处理浮点型参数：将滑动条值÷100还原为原始浮点值
            if isinstance(param_default, float) and (
                    attr in ["light_max_ratio", "light_contour_min_solidity",
                             "light_max_height_diff_ratio_", "light_max_y_diff_ratio_", "light_min_x_diff_ratio_"]
            ):
                setattr(self.detector._param, attr, current_val / 100.0)
            # 处理整型参数：直接赋值（无需转换）
            else:
                setattr(self.detector._param, attr, current_val)
        except Exception as e:
            # 打印参数更新错误信息（便于调试定位问题）
            print(f"Error updating trackbar {trackbar_name}: {e}")

    # 方法：同步检测器参数到滑动条（确保滑动条位置与参数值一致，避免错位）
    def _update_trackbars_from_params(self):
        if not self.window_active:  # 窗口未激活，直接返回
            return

        # 遍历所有滑动条，更新位置
        for trackbar_name, attr in self.trackbar_names.items():
            try:
                # 获取检测器当前的参数值
                param_val = getattr(self.detector._param, attr)

                # 处理浮点型参数：×100转为整数，更新滑动条位置
                if isinstance(param_val, float) and (
                        attr in ["light_max_ratio", "light_contour_min_solidity",
                                 "light_max_height_diff_ratio_", "light_max_y_diff_ratio_", "light_min_x_diff_ratio_"]
                ):
                    cv2.setTrackbarPos(trackbar_name, self.window_name, int(param_val * 100))
                # 处理整型参数：直接更新滑动条位置
                else:
                    cv2.setTrackbarPos(trackbar_name, self.window_name, int(param_val))
            except Exception as e:
                # 打印滑动条更新错误信息
                print(f"Error setting trackbar {trackbar_name}: {e}")

    # 方法：保存当前参数到JSON文件（便于后续复用，避免重复调试）
    def _save_params(self):
        try:
            param_dict = {}  # 存储参数的字典（{参数名: 参数值}）
            # 遍历可调参数列表，获取当前值
            for param_name in self.tunable_params:
                param_dict[param_name] = getattr(self.detector._param, param_name)
            # 写入JSON文件：缩进4空格，便于人工阅读和修改
            with open(self.param_save_path, "w", encoding="utf-8") as f:
                json.dump(param_dict, f, indent=4)
            # 打印保存成功信息（包含绝对路径，方便用户查找文件）
            print(f"✅ 参数已保存到: {os.path.abspath(self.param_save_path)}")
        except Exception as e:
            # 打印保存失败信息（提示用户可能的原因，如权限不足）
            print(f"❌ 保存参数失败: {str(e)}")

    # 方法：从JSON文件加载历史参数（若文件存在，避免每次调试都从头开始）
    def _load_params(self):
        if not os.path.exists(self.param_save_path):  # 参数文件不存在，使用默认参数
            print(f"ℹ️ 未找到历史参数文件，使用默认参数")
            return
        try:
            # 读取JSON文件中的参数字典
            with open(self.param_save_path, "r", encoding="utf-8") as f:
                param_dict = json.load(f)
            # 遍历参数字典，更新检测器的参数（只更新可调参数列表中的参数）
            for param_name, param_val in param_dict.items():
                if param_name in self.tunable_params:
                    setattr(self.detector._param, param_name, param_val)
            # 打印加载成功信息（包含绝对路径）
            print(f"✅ 已加载历史参数: {os.path.abspath(self.param_save_path)}")
        except Exception as e:
            # 打印加载失败信息，使用默认参数（避免程序崩溃）
            print(f"❌ 加载参数失败，使用默认参数: {str(e)}")

    # 方法：绘制双屏图像（左侧原始图像，右侧检测结果，便于对比调试）
    def _draw_dual_screen(self, orig_frame, detection_frame):
        # 调整图像尺寸为640×720（双屏总尺寸1280×720，适配调试窗口）
        orig_frame = cv2.resize(orig_frame, (640, 720))
        detection_frame = cv2.resize(detection_frame, (640, 720))

        # 在原始图像上绘制标题：白色文字，字体大小0.8，线宽2（便于区分左右屏）
        cv2.putText(orig_frame, "Original Frame", (220, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        # 在检测结果图像上绘制标题：绿色文字，字体大小0.8，线宽2（突出检测结果）
        cv2.putText(detection_frame, "Detection Result", (180, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

        # 在原始图像底部绘制参数保存路径：黄色文字，字体大小0.5，线宽1（提示用户参数保存位置）
        cv2.putText(orig_frame, f"Param Save: {os.path.basename(self.param_save_path)}", (10, 700),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)

        # 水平拼接两图（左侧原始图，右侧检测结果），返回双屏图像
        return np.hstack((orig_frame, detection_frame))

    # 方法：调试主流程（加载参数→初始化相机→创建窗口→实时检测→响应按键）
    def run(self):
        try:
            # 1. 加载历史参数（若存在，避免重复调试）
            self._load_params()
            # 2. 初始化相机（打开相机并设置分辨率）
            self._init_camera()
            # 3. 激活窗口状态（允许滑动条回调）
            self.window_active = True
            # 4. 创建调试窗口（支持调整大小，适配不同屏幕）
            cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(self.window_name, 1280, 720)  # 设置窗口尺寸为1280×720
            # 5. 创建滑动条（关联参数，支持实时调整）
            self._create_trackbars()

            # 打印调试器启动信息与操作提示（帮助用户快速上手）
            print("=" * 60)
            print("Armor Param Tuner Started")
            print("Operation Tips:")
            print("1. Drag trackbars to adjust parameters (real-time effect)")
            print("2. Left: Original Frame | Right: Detection Result")
            print("3. Close window / Press 'q'/ESC to SAVE params and quit")
            print(f"4. Params saved to: {os.path.abspath(self.param_save_path)}")
            print("=" * 60)

            # 6. 实时检测循环（持续从相机获取图像，执行检测，更新显示）
            while True:
                # 检查窗口是否关闭：窗口关闭则退出循环（避免死循环）
                if not self.window_active or cv2.getWindowProperty(self.window_name, cv2.WND_PROP_VISIBLE) < 1:
                    break

                # 读取相机帧：ret=是否成功读取，frame=读取到的图像（BGR格式）
                ret, frame = self.cap.read()
                if not ret:  # 读取失败（如相机断开），打印信息并退出
                    print("Failed to get camera frame, exiting...")
                    break

                # 水平翻转图像：模拟镜像效果，便于用户操作（如镜头对着自己时，移动方向与操作一致）
                frame_orig = cv2.flip(frame, 1)
                # 复制原图用于绘制检测结果（避免修改原始图像）
                frame_detect = frame_orig.copy()

                # 7. 执行装甲板检测：加载图像→执行检测
                self.detector.load_img(frame_detect)
                self.detector.detect()

                # 8. 将检测结果（调试图像）叠加到检测图的ROI区域（替换原始ROI，显示调试信息）
                if self.detector._debug_img is not None:
                    x, y, w, h = self.detector._roi
                    frame_detect[y:y + h, x:x + w] = self.detector._debug_img

                # 9. 绘制双屏图像（原始图+检测结果），并显示在调试窗口
                dual_screen = self._draw_dual_screen(frame_orig, frame_detect)
                cv2.imshow(self.window_name, dual_screen)

                # 10. 响应按键操作：q键或ESC键退出循环（用户主动退出）
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q') or key == 27:
                    break

        except Exception as e:
            # 打印调试器运行错误信息（便于定位问题，如相机初始化失败）
            print(f"Error in tuner: {str(e)}")

        finally:
            # 11. 资源释放与参数保存（无论正常退出还是异常，都执行）
            self.window_active = False  # 关闭窗口激活状态（避免回调报错）
            self._save_params()  # 保存当前参数（确保调试成果不丢失）
            if self.cap is not None:  # 释放相机资源（避免占用）
                self.cap.release()
            cv2.destroyAllWindows()  # 关闭所有OpenCV窗口（释放内存）
            # 打印退出信息（提示用户资源已释放）
            print("\nTuner exited, resources released")


# ---------------------- 程序启动入口（主函数，执行检测与调试流程） ----------------------
if __name__ == "__main__":
    # 1. 创建装甲板检测器对象（核心检测实例）
    detector = ArmorDetector()
    # 2. 初始化己方颜色为红色（敌方自动设为蓝色，检测目标为蓝色装甲板）
    detector.init(BLUE)
    # 3. 创建参数调试工具对象（关联检测器，使用默认相机索引0）
    tuner = ArmorParamTuner(detector, cam_index=0)
    # 4. 运行调试工具主流程（启动相机、创建窗口、实时检测）
    tuner.run()