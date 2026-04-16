# 导入必要的第三方库和类型提示模块
import cv2  # OpenCV库，用于图像处理、轮廓检测、透视变换等核心功能
import numpy as np  # NumPy库，用于数值计算和数组操作（处理图像像素矩阵）
import math  # 数学库，用于计算距离、指数等数学运算
import json  # JSON库，用于参数的保存与加载（序列化/反序列化）
import os  # 操作系统库，用于路径处理、文件存在性判断
from typing import List, Tuple, Optional, Dict, Any  # 类型提示模块，增强代码可读性和类型检查

# ---------------------- 原有核心类（完全未修改）：装甲板检测基础数据结构与逻辑 ----------------------
# 全局常量：定义颜色类型（装甲板/灯光颜色）
RED = 1  # 红色（值为1）
BLUE = 0  # 蓝色（值为0）
# 全局常量：定义装甲板类型
BIG_ARMOR = 1  # 大型装甲板（值为1）
SMALL_ARMOR = 0  # 小型装甲板（值为0）
UNKNOWN_ARMOR = -1  # 未知装甲板（值为-1，初始化默认值）


class LightDescriptor:
    """
    灯光描述符类：存储单个装甲板灯光（左右两侧的发光条）的关键信息
    包括尺寸、位置、角度、面积等，用于后续装甲板配对
    """

    def __init__(self):
        """默认构造函数：初始化灯光属性为默认值"""
        self.width = 0.0  # 灯光宽度（短边长度）
        self.length = 0.0  # 灯光长度（长边长度）
        self.center = (0.0, 0.0)  # 灯光中心坐标 (x, y)
        self.angle = 0.0  # 灯光旋转角度（与水平方向的夹角，单位：度）
        self.area = 0.0  # 灯光面积（宽度×长度，近似值）

    def __init__(self, light: Tuple[Tuple[float, float], Tuple[float, float], float]):
        """
        带参构造函数：通过灯光的旋转矩形信息初始化属性
        Args:
            light: 灯光的旋转矩形数据，格式为 (中心坐标, (宽度, 长度), 角度)
        """
        self.width = light[1][0]  # 从旋转矩形中提取宽度
        self.length = light[1][1]  # 从旋转矩形中提取长度
        self.center = light[0]  # 从旋转矩形中提取中心坐标
        self.angle = light[2]  # 从旋转矩形中提取旋转角度
        self.area = self.width * self.length  # 计算灯光面积（宽×长）

    def rec(self) -> Tuple[Tuple[float, float], Tuple[float, float], float]:
        """
        转换为旋转矩形格式：将当前灯光属性打包为OpenCV可识别的旋转矩形结构
        Returns:
            旋转矩形元组，格式为 (中心坐标, (宽度, 长度), 角度)
        """
        return (self.center, (self.width, self.length), self.angle)


class ArmorParam:
    """
    装甲板检测参数配置类：存储所有检测相关的阈值和比例参数
    这些参数可通过调优工具动态调整，以适配不同环境下的检测需求
    """

    def __init__(self):
        # 1. 颜色与亮度阈值参数
        self.brightness_threshold = 250  # 亮度阈值：高于此值的像素视为亮区（用于灯光提取）
        self.color_threshold = 40  # 颜色阈值：颜色通道差值需高于此值（区分红/蓝灯光）
        self.light_color_detect_extend_ratio = 1.1  # 灯光颜色检测区域扩展比例（扩大灯光检测范围）

        # 2. 灯光筛选参数
        self.light_min_area = 100.0  # 灯光最小面积：低于此值的轮廓视为噪声，过滤掉
        self.light_max_angle = 45.0  # 灯光最大角度：超过此角度的灯光视为无效
        self.light_min_size = 5.0  # 灯光最小尺寸：宽/长低于此值的轮廓过滤
        self.light_contour_min_solidity = 0.5  # 灯光轮廓Solidity最小值（轮廓面积/外接矩形面积）：过滤不规则轮廓
        self.light_max_ratio = 0.3  # 灯光最大宽长比（宽度/长度）：超过此比例的视为非灯光（灯光应为长条状）

        # 3. 灯光配对（左右灯光匹配）参数
        self.light_max_angle_diff_ = 10.0  # 左右灯光最大角度差：超过此值的配对视为无效
        self.light_max_height_diff_ratio_ = 0.2  # 左右灯光最大长度差比例（|长1-长2|/max(长1,长2)）：超过此值无效
        self.light_max_y_diff_ratio_ = 0.5  # 左右灯光Y轴坐标差比例（|y1-y2|/平均长度）：超过此值无效
        self.light_min_x_diff_ratio_ = 2  # 左右灯光X轴坐标差比例（|x1-x2|/平均长度）：低于此值无效

        # 4. 装甲板类型判断参数
        self.armor_big_armor_ratio = 3.2  # 大型装甲板判定比例（两灯距离/平均长度）：超过此值为大型
        self.armor_small_armor_ratio = 2.0  # 小型装甲板判定比例：低于此值为小型
        self.armor_min_aspect_ratio_ = 1.8  # 装甲板最小宽高比（两灯距离/平均长度）：低于此值无效
        self.armor_max_aspect_ratio_ = 2.5  # 装甲板最大宽高比：超过此值无效

        # 5. 其他辅助参数
        self.sight_offset_normalized_base = 200.0  # 视野偏移归一化基准值
        self.area_normalized_base = 1000.0  # 面积归一化基准值（用于计算尺寸得分）
        self.enemy_color = BLUE  # 初始敌方颜色（默认蓝色）
        self.max_track_num = 3000  # 最大跟踪数量（用于多装甲板跟踪）


class ArmorDescriptor:
    """
    装甲板描述符类：存储单个装甲板的完整信息
    包括配对的左右灯光、检测得分、顶点坐标、正视图图像、装甲板类型等
    """

    def __init__(self):
        """默认构造函数：初始化装甲板属性为默认值"""
        self.lightPairs = [None, None]  # 左右灯光配对（存储两个灯光的旋转矩形信息）
        self.sizeScore = 0.0  # 尺寸得分：基于装甲板面积的得分（面积越大得分越高）
        self.distScore = 0.0  # 距离得分：基于装甲板距离的得分（预留，未实际使用）
        self.rotationScore = 0.0  # 旋转得分：基于灯光配对合理性的得分（偏差越小得分越高）
        self.finalScore = 0.0  # 最终得分：综合各分项得分（用于筛选最优装甲板）
        self.vertex = [(0.0, 0.0)] * 4  # 装甲板四个顶点坐标（顺时针顺序：上左、上右、下右、下左）
        self.frontImg = None  # 装甲板正视图图像（通过透视变换得到，用于后续数字识别）
        self.type = UNKNOWN_ARMOR  # 装甲板类型（默认未知，后续判定为大型/小型）

    def initialize(self, l_light: LightDescriptor, r_light: LightDescriptor, armor_type: int,
                   gray_img: np.ndarray, rotation_score: float, param: ArmorParam):
        """
        装甲板初始化：通过左右灯光信息计算装甲板顶点、类型、得分等关键属性
        Args:
            l_light: 左侧灯光描述符
            r_light: 右侧灯光描述符
            armor_type: 装甲板类型（BIG_ARMOR/SMALL_ARMOR）
            gray_img: 灰度图像（用于提取装甲板正视图）
            rotation_score: 旋转得分（由灯光配对偏差计算得出）
            param: 装甲板检测参数配置（用于得分计算）
        """
        # 1. 存储左右灯光的旋转矩形信息
        self.lightPairs[0] = l_light.rec()
        self.lightPairs[1] = r_light.rec()

        # 2. 扩展灯光区域（垂直方向扩展2倍，确保覆盖整个装甲板区域）
        ex_l_size = (int(self.lightPairs[0][1][0]), int(self.lightPairs[0][1][1] * 2))  # 左侧扩展后尺寸
        ex_r_size = (int(self.lightPairs[1][1][0]), int(self.lightPairs[1][1][1] * 2))  # 右侧扩展后尺寸
        ex_l_light = (self.lightPairs[0][0], ex_l_size, self.lightPairs[0][2])  # 左侧扩展后旋转矩形
        ex_r_light = (self.lightPairs[1][0], ex_r_size, self.lightPairs[1][2])  # 右侧扩展后旋转矩形

        # 3. 计算扩展后灯光的四个顶点（用于确定装甲板顶点）
        pts_l = self.get_rotated_rect_points(ex_l_light)  # 左侧扩展灯光顶点
        pts_r = self.get_rotated_rect_points(ex_r_light)  # 右侧扩展灯光顶点

        # 4. 确定装甲板四个顶点（基于扩展灯光顶点的对角线组合）
        upper_l = pts_l[2]  # 装甲板上左顶点
        lower_l = pts_l[3]  # 装甲板下左顶点
        upper_r = pts_r[1]  # 装甲板上右顶点
        lower_r = pts_r[0]  # 装甲板下右顶点
        self.vertex = [upper_l, upper_r, lower_r, lower_l]  # 按顺时针顺序存储顶点

        # 5. 存储装甲板类型和旋转得分
        self.type = armor_type
        self.rotationScore = rotation_score

        # 6. 提取装甲板正视图（用于后续数字识别）
        self.get_front_img(gray_img)

        # 7. 计算尺寸得分（基于装甲板面积的指数函数，面积越大得分越高）
        normalized_area = cv2.contourArea(np.array(self.vertex)) / param.area_normalized_base  # 面积归一化
        self.sizeScore = math.exp(normalized_area)  # 指数函数转换为得分

    @staticmethod
    def get_rotated_rect_points(rot_rect: Tuple[Tuple[float, float], Tuple[float, float], float]) -> List[
        Tuple[float, float]]:
        """
        静态方法：计算旋转矩形的四个顶点坐标
        Args:
            rot_rect: 旋转矩形，格式为 (中心坐标, (宽度, 长度), 角度)
        Returns:
            四个顶点的列表，顺序为 [左下、右下、右上、左上]（OpenCV默认输出顺序）
        """
        box = cv2.boxPoints(rot_rect)  # OpenCV内置函数，计算旋转矩形顶点
        return [(p[0], p[1]) for p in box]  # 转换为元组列表返回

    def get_front_img(self, gray_img: np.ndarray):
        """
        提取装甲板正视图：通过透视变换将倾斜的装甲板转为正立的矩形图像
        Args:
            gray_img: 灰度图像（输入图像，用于提取正视图像素）
        """
        # 1. 获取装甲板四个顶点（从初始化结果中获取）
        tl, tr, br, bl = self.vertex  # tl=上左, tr=上右, br=下右, bl=下左

        # 2. 定义正视图尺寸（根据装甲板类型确定固定尺寸，用于后续统一处理）
        if self.type == BIG_ARMOR:
            width, height = 92, 50  # 大型装甲板正视图尺寸（宽92像素，高50像素）
        else:
            width, height = 50, 50  # 小型装甲板正视图尺寸（宽50像素，高50像素）

        # 3. 定义透视变换的源点和目标点
        src = np.float32([tl, tr, br, bl])  # 源点：装甲板在原图像中的四个顶点
        dst = np.float32([[0, 0], [width, 0], [width, height], [0, height]])  # 目标点：正视图的四个顶点

        # 4. 计算透视变换矩阵并执行变换
        persp_mat = cv2.getPerspectiveTransform(src, dst)  # 计算透视矩阵
        self.frontImg = cv2.warpPerspective(gray_img, persp_mat, (width, height))  # 执行透视变换，得到正视图

    def clear(self):
        """重置装甲板属性：将所有属性恢复为默认值（用于重新检测或释放资源）"""
        self.rotationScore = 0
        self.sizeScore = 0
        self.distScore = 0
        self.finalScore = 0
        self.vertex = [(0.0, 0.0)] * 4
        self.type = UNKNOWN_ARMOR


class ArmorDetector:
    """
    装甲板检测器类：核心检测逻辑实现类
    负责图像预处理、灯光提取、灯光配对、装甲板生成等完整检测流程
    """

    def __init__(self):
        """默认构造函数：初始化检测器属性为默认值"""
        self._enemy_color = BLUE  # 敌方颜色（默认蓝色，可通过init方法修改）
        self._self_color = RED  # 己方颜色（默认红色，可通过init方法修改）
        self._roi = None  # 感兴趣区域（ROI）：(x, y, w, h)，只在该区域内检测，提高效率
        self._src_img = None  # 原始输入图像（存储完整图像）
        self._roi_img = None  # ROI区域图像（原始图像的子区域，检测的核心区域）
        self._gray_img = None  # 颜色分离后的灰度图像（只保留敌方颜色的亮度信息）
        self._armors = []  # 检测到的装甲板列表（存储ArmorDescriptor对象）
        self._debug_img = None  # 调试图像（绘制了轮廓、灯光、装甲板等标记，用于可视化调试）
        self._param = ArmorParam()  # 检测参数配置（关联ArmorParam类，存储所有阈值和比例）

    def init(self, self_color: int):
        """
        初始化检测器：设置己方颜色，自动计算敌方颜色
        Args:
            self_color: 己方颜色（RED/BLUE）
        """
        if self_color == RED:
            self._enemy_color = BLUE  # 若己方为红色，敌方为蓝色
        else:
            self._enemy_color = RED  # 若己方为蓝色，敌方为红色
        self._self_color = self_color  # 存储己方颜色

    def load_img(self, img: np.ndarray):
        """
        加载图像：存储原始图像并设置感兴趣区域（ROI）
        Args:
            img: 输入图像（BGR格式，OpenCV默认读取格式）
        """
        self._src_img = img.copy()  # 深拷贝原始图像，避免后续修改影响原图像
        height, width = self._src_img.shape[:2]  # 获取图像的高和宽（shape[0]=高，shape[1]=宽）

        # 设置ROI：从图像边缘向内偏移50像素，排除边缘噪声（ROI格式：(x, y, w, h)，x/y为左上角坐标，w/h为宽/高）
        self._roi = (50, 50, width - 100, height - 100)
        x, y, w, h = self._roi
        self._roi_img = self._src_img[y:y + h, x:x + w].copy()  # 提取ROI区域图像

    def detect(self) -> int:
        """
        核心检测流程：完整执行装甲板检测，返回检测结果状态
        Returns:
            0：检测成功（至少检测到1个装甲板）；-1：检测失败（未检测到装甲板或灯光）
        """
        # 1. 颜色分离：将ROI图像按敌方颜色分离，得到灰度图（只保留敌方灯光的亮度信息）
        self._gray_img = self.separate_colors()

        self._gray_img = cv2.GaussianBlur(self._gray_img, (5, 5), 0)
        #cv2.imshow('gray_img', self._gray_img)


        # 2. 亮度二值化：将灰度图转为二值图，只保留亮度高于阈值的区域（提取灯光亮区）
        _, bin_bright_img =cv2.threshold(
            self._gray_img,  # 输入灰度图
            85,  # 亮度阈值（来自ArmorParam）
            255,  # 最大值（高于阈值的像素设为255，即白色）
            cv2.THRESH_BINARY  # 二值化类型（高于阈值为255，低于为0）
           )
        #cv2.imshow('bin_bright_img', bin_bright_img)


        close_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 6))  # 椭圆核更适合填充不规则空洞
        bin_bright_img = cv2.dilate(bin_bright_img, close_kernel, iterations=4)

        bin_bright_img = cv2.morphologyEx(bin_bright_img, cv2.MORPH_CLOSE, close_kernel, iterations=4)

        bin_bright_img = cv2.erode(bin_bright_img, close_kernel, iterations=1)

        # 4. 去除小噪声（开运算）
        open_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        bin_bright_img = cv2.morphologyEx(bin_bright_img, cv2.MORPH_OPEN, open_kernel, iterations=5)
        # cv2.imshow('bin_bright_img', bin_bright_img)
        # 5. 轮廓填充：处理较大空洞（针对闭运算未填充的区域）
        # 找到所有轮廓
        contours, _ = cv2.findContours(bin_bright_img.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        # 遍历轮廓并填充内部空洞
        for cnt in contours:
            # 填充轮廓内部（使用-1表示填充整个轮廓）
            cv2.drawContours(bin_bright_img, [cnt], -1, 255, thickness=cv2.FILLED)


        #3. 形态学操作：膨胀→腐蚀→闭运算，去除噪声并连接灯光断点（增强灯光轮廓完整性）
        element = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)) # 定义3×3矩形结构元素
        bin_bright_img = cv2.dilate(bin_bright_img, element, iterations=10)  # 膨胀50次：扩大亮区，连接断点
        bin_bright_img = cv2.erode(bin_bright_img, element, iterations=15)  # 腐蚀40次：缩小亮区，去除细噪声
        bin_bright_img = cv2.morphologyEx(bin_bright_img, cv2.MORPH_CLOSE, element, iterations=2)  # 闭运算：填充亮区内部小孔
        bin_bright_img = cv2.morphologyEx(bin_bright_img, cv2.MORPH_OPEN, element, iterations=1)

        cv2.imshow('bin_bright_img', bin_bright_img)

        # 4. 轮廓检测：从二值图中提取所有外部轮廓（只保留最外层轮廓，排除嵌套轮廓）
        contours, _ = cv2.findContours(
            bin_bright_img.copy(),  # 输入二值图（深拷贝，避免原图像被修改）
            cv2.RETR_EXTERNAL,  # 轮廓检索模式：只保留外部轮廓
            cv2.CHAIN_APPROX_SIMPLE  # 轮廓逼近方法：简化轮廓，减少点数量
        )

        # 5. 初始化调试图像：基于ROI图像创建调试图，用于绘制检测过程中的标记
        self._debug_img = self._roi_img.copy()
        cv2.drawContours(self._debug_img, contours, -1, (0, 255, 0), 1)  # 绘制所有检测到的轮廓（红色，线宽1）

        # 6. 轮廓过滤：从所有轮廓中筛选出符合灯光特征的轮廓，生成灯光描述符列表
        light_infos = []
        self.filter_contours(contours, light_infos)
        if not light_infos:  # 若未筛选出任何灯光，返回检测失败
            return -1

        # 7. 绘制灯光信息：在调试图上绘制筛选后的灯光（黄色矩形，线宽2）
        self.draw_light_info(light_infos)

        # 8. 灯光配对：将筛选后的灯光两两配对，生成装甲板列表
        self._armors = self.match_armor(light_infos)
        if not self._armors:  # 若未配对出任何装甲板，返回检测失败
            return -1

        # 9. 绘制装甲板信息：在调试图上绘制检测到的装甲板（绿色多边形，线宽2）和类型标签
        for armor in self._armors:
            points = np.array(armor.vertex, np.int32)  # 将顶点坐标转为int32类型（OpenCV绘图要求）
            points = points.reshape((-1, 1, 2))  # 调整形状为 (4,1,2)，符合OpenCV多边形绘制格式
            cv2.polylines(self._debug_img, [points], True, (0, 255, 0), 2)  # 绘制装甲板轮廓（绿色，闭合，线宽2）

            # 生成装甲板类型标签（大型/小型）
            armor_type = "Big Armor" if armor.type == BIG_ARMOR else "Small Armor"
            # 在装甲板左上角顶点上方绘制类型标签（黄色文字，字体大小0.5，线宽2）
            cv2.putText(self._debug_img, armor_type,
                        (int(points[0][0][0]), int(points[0][0][1]) - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)

        # 10. 检测成功，返回0
        return 0

    def separate_colors(self) -> np.ndarray:
        """
        颜色分离：根据敌方颜色，从ROI图像中提取对应的颜色通道差值，生成灰度图
        原理：红色灯光在R通道亮度高，蓝色灯光在B通道亮度高，通过通道差值突出敌方灯光
        Returns:
            颜色分离后的灰度图像（单通道，uint8类型）
        """
        channels = cv2.split(self._roi_img)  # 将ROI图像按B、G、R通道拆分（返回列表：[B, G, R]）
        if self._enemy_color == RED:
            # 敌方为红色：用R通道 - B通道，突出红色区域（红色区域差值大，其他区域差值小）
            gray_img = cv2.subtract(channels[2], channels[0])
        else:
            # 敌方为蓝色：用B通道 - R通道，突出蓝色区域（蓝色区域差值大，其他区域差值小）
            gray_img = cv2.subtract(channels[0], channels[2])
        return gray_img

    def filter_contours(self, contours: List[np.ndarray], light_infos: List[LightDescriptor]):
        """
        轮廓过滤：遍历所有检测到的轮廓，筛选出符合灯光特征的轮廓，生成灯光描述符
        Args:
            contours: 输入轮廓列表（从二值图中检测到的所有外部轮廓）
            light_infos: 输出灯光描述符列表（存储筛选后的有效灯光）
        """
        for contour in contours:
            # 1. 面积过滤：轮廓面积低于最小灯光面积，视为噪声，跳过
            contour_area = cv2.contourArea(contour)
            if contour_area < self._param.light_min_area:
                continue

            # 2. 轮廓点数过滤：轮廓点数少于5，无法拟合椭圆（旋转矩形），跳过
            if len(contour) < 5:
                continue

            # 3. 拟合旋转矩形：用椭圆拟合轮廓，得到旋转矩形（中心、尺寸、角度）
            light_rot_rect = cv2.fitEllipse(contour)  # 返回格式：(中心, (宽, 长), 角度)

            # 4. 调整旋转矩形：统一角度范围（-45°~45°），并确保宽<长（灯光为长条状）
            light_rec = [list(light_rot_rect[0]), list(light_rot_rect[1]), light_rot_rect[2]]  # 转为列表便于修改
            self.adjust_rec(light_rec)  # 调用调整方法，修正角度和宽长

            # 5. 宽长比过滤：宽度/长度超过最大比例，视为非灯光（灯光应为长条状，宽<长）
            width, height = light_rec[1]
            if width / height > self._param.light_max_ratio:
                continue

            # 6. Solidity过滤：轮廓面积/外接矩形面积低于最小值，视为不规则轮廓（非灯光），跳过
            if contour_area / (width * height) < self._param.light_contour_min_solidity:
                continue

            # 7. 扩展灯光检测区域：按比例扩大灯光的宽和长，确保覆盖完整灯光区域
            light_rec[1] = (
                width * self._param.light_color_detect_extend_ratio,
                height * self._param.light_color_detect_extend_ratio
            )

            # 8. 生成灯光描述符：将调整后的旋转矩形转为LightDescriptor对象，加入列表
            adjusted_rot_rect = (tuple(light_rec[0]), tuple(light_rec[1]), light_rec[2])
            light_infos.append(LightDescriptor(adjusted_rot_rect))

    def draw_light_info(self, light_infos: List[LightDescriptor]):
        """
        绘制灯光信息：在调试图上绘制所有筛选后的灯光（黄色旋转矩形，线宽2）
        Args:
            light_infos: 灯光描述符列表（需要绘制的有效灯光）
        """
        for light_info in light_infos:
            rot_rect = light_info.rec()  # 获取灯光的旋转矩形
            points = cv2.boxPoints(rot_rect).astype(np.int32)  # 计算旋转矩形的四个顶点（转为int32）
            points = points.reshape((-1, 1, 2))  # 调整形状为 (4,1,2)，符合OpenCV绘图格式
            # 绘制灯光轮廓（黄色，闭合多边形，线宽2）
            cv2.polylines(self._debug_img, [points], True, (0, 255, 255), 2)

    def match_armor(self, light_infos: List[LightDescriptor]) -> List[ArmorDescriptor]:
        """
        灯光配对：将灯光按X坐标排序后，两两配对，筛选出符合装甲板特征的配对，生成装甲板列表
        核心逻辑：装甲板由左右两个对称的灯光组成，需满足角度、长度、位置等偏差在阈值内
        Args:
            light_infos: 有效灯光描述符列表（已筛选后的灯光）
        Returns:
            装甲板描述符列表（符合条件的装甲板）
        """
        armors = []
        # 1. 灯光按X坐标排序：确保左侧灯光在左，右侧灯光在右（便于两两配对）
        light_infos.sort(key=lambda x: x.center[0])

        # 2. 双重循环遍历所有灯光对（i为左侧灯光索引，j为右侧灯光索引，j > i）
        for i in range(len(light_infos)):
            for j in range(i + 1, len(light_infos)):
                left_light = light_infos[i]  # 左侧灯光
                right_light = light_infos[j]  # 右侧灯光

                # 3. 角度差过滤：左右灯光角度差超过阈值，视为不对称，跳过
                angle_diff = abs(left_light.angle - right_light.angle)
                if angle_diff > self._param.light_max_angle_diff_:
                    continue

                # 4. 长度差比例过滤：左右灯光长度差比例超过阈值，视为不对称，跳过
                max_len = max(left_light.length, right_light.length)
                len_diff_ratio = abs(left_light.length - right_light.length) / max_len
                if len_diff_ratio > self._param.light_max_height_diff_ratio_:
                    continue

                # 5. 计算关键距离和比例（用于后续过滤和装甲板类型判定）
                # 5.1 两灯中心距离（欧氏距离）
                dis = math.hypot(
                    left_light.center[0] - right_light.center[0],
                    left_light.center[1] - right_light.center[1]
                )
                # 5.2 两灯平均长度
                mean_len = (left_light.length + right_light.length) / 2
                # 5.3 Y轴坐标差比例（|y左 - y右| / 平均长度）：衡量灯光在垂直方向的对齐程度
                y_diff = abs(left_light.center[1] - right_light.center[1])
                y_diff_ratio = y_diff / mean_len
                # 5.4 X轴坐标差比例（|x左 - x右| / 平均长度）：衡量灯光在水平方向的间距
                x_diff = abs(left_light.center[0] - right_light.center[0])
                x_diff_ratio = x_diff / mean_len
                # 5.5 装甲板宽高比（两灯距离 / 平均长度）：用于判定装甲板类型和有效性
                ratio = dis / mean_len

                # 6. 位置和比例过滤：不符合条件的配对跳过
                if (y_diff_ratio > self._param.light_max_y_diff_ratio_ or  # Y轴偏差过大
                        x_diff_ratio < self._param.light_min_x_diff_ratio_ or  # X轴间距过小
                        ratio < self._param.armor_min_aspect_ratio_ or  # 装甲板宽高比过小
                        ratio > self._param.armor_max_aspect_ratio_):  # 装甲板宽高比过大
                    continue

                # 7. 判定装甲板类型（大型/小型）
                armor_type = BIG_ARMOR if ratio > self._param.armor_big_armor_ratio else SMALL_ARMOR

                # 8. 计算旋转得分（基于比例偏差和Y轴偏差，偏差越小得分越高，为负值）
                if armor_type == BIG_ARMOR:
                    # 大型装甲板：比例偏差 = max(标准比例 - 实际比例, 0)
                    rati_off = max(self._param.armor_big_armor_ratio - ratio, 0)
                else:
                    # 小型装甲板：比例偏差 = max(标准比例 - 实际比例, 0)
                    rati_off = max(self._param.armor_small_armor_ratio - ratio, 0)
                y_off = y_diff / mean_len  # Y轴偏差比例
                rotation_score = -(rati_off ** 2 + y_off ** 2)  # 得分 = -（比例偏差² + Y轴偏差²）

                # 9. 生成装甲板描述符：初始化装甲板并加入列表
                armor = ArmorDescriptor()
                armor.initialize(left_light, right_light, armor_type, self._gray_img, rotation_score, self._param)
                armors.append(armor)
                break  # 每个左侧灯光只配对一个右侧灯光，避免重复配对

        return armors

    @staticmethod
    def adjust_rec(rot_rect: List[Any]):
        """
        调整旋转矩形：统一角度范围（-45°~45°），并确保宽<长（灯光为长条状，宽是短边，长是长边）
        Args:
            rot_rect: 旋转矩形列表（格式：[中心坐标列表, (宽, 长)列表, 角度]，需原地修改）
        """
        angle = rot_rect[2]  # 当前角度
        width, height = rot_rect[1]  # 当前宽和长

        # 1. 统一角度范围：将角度调整到 [-90°, 90°) 之间
        while angle >= 90.0:
            angle -= 180.0
        while angle < -90.0:
            angle += 180.0

        # 2. 调整宽长和角度：若角度≥45°或≤-45°，交换宽长并调整角度（确保宽<长，角度在-45°~45°）
        if angle >= 45.0:
            rot_rect[1] = (height, width)  # 交换宽长
            angle -= 90.0  # 角度减90°（例如60°→-30°）
        elif angle < -45.0:
            rot_rect[1] = (height, width)  # 交换宽长
            angle += 90.0  # 角度加90°（例如-60°→30°）

        # 3. 保存调整后的角度
        rot_rect[2] = angle


# ---------------------- 调试工具类（修改：支持视频文件读取，原版本为摄像头） ----------------------
class ArmorParamTuner:
    """
    装甲板参数调优工具类：提供可视化界面，支持通过滑块动态调整检测参数
    并实时查看检测效果（双屏显示：原视频帧 + 检测结果帧），支持参数保存与加载
    核心修改：将输入源从摄像头改为视频文件，便于离线调试
    """

    def __init__(self, detector: ArmorDetector, video_path: str):
        """
        构造函数：初始化调优工具的核心属性
        Args:
            detector: 装甲板检测器对象（关联ArmorDetector，用于执行检测）
            video_path: 视频文件路径（输入源，支持绝对路径和相对路径）
        """
        self.detector = detector  # 装甲板检测器（复用核心检测逻辑）
        self.video_path = video_path  # 视频文件路径（离线调试的输入源）
        self.cap = None  # 视频捕获对象（OpenCV的VideoCapture，用于读取视频帧）
        self.window_name = "Armor Param Tuner (Video Mode)"  # 调试窗口名称
        self.trackbar_names = {}  # 滑块名称与参数属性的映射（{滑块名称: 参数属性名}）
        self.param_save_path = "armor_params.json2"  # 参数保存路径（JSON文件，与代码同目录）
        # 可调整的参数列表（与ArmorParam类中的属性名对应，只开放关键参数用于调优）
        self.tunable_params = [
            "brightness_threshold", "light_min_area", "light_max_ratio",
            "light_contour_min_solidity", "light_max_angle_diff_",
            "light_max_height_diff_ratio_", "light_max_y_diff_ratio_", "light_min_x_diff_ratio_"
        ]
        self.window_active = False  # 窗口激活状态（标记窗口是否已创建并可见）
        self.frame_delay = 25  # 视频帧播放延迟（单位：毫秒，25ms≈40fps，可调整播放速度）

    def _init_video(self):
        """
        初始化视频捕获：创建VideoCapture对象，打开指定视频文件
        替代原版本的摄像头初始化，支持离线视频调试
        Raises:
            Exception: 视频文件无法打开时抛出异常（路径错误、文件损坏等）
        """
        # 打开视频文件（传入视频路径，支持本地文件）
        self.cap = cv2.VideoCapture(self.video_path)
        # 检查视频是否成功打开（isOpened()返回True表示成功）
        if not self.cap.isOpened():
            # 抛出异常，提示用户检查路径
            raise Exception(f"无法打开视频文件！请检查路径：{self.video_path}")

    def _create_trackbars(self):
        """
        创建参数调整滑块：在调试窗口中创建所有可调整参数的滑块
        滑块值与ArmorParam类的参数关联，支持实时更新
        """
        if not self.window_active:  # 若窗口未激活，直接返回
            return

        # 定义滑块配置：键为滑块显示名称，值为（参数属性名、最小值、最大值、默认值）
        params_to_tune = {
            "Brightness Threshold": ("brightness_threshold", 150, 255, self.detector._param.brightness_threshold),
            "Light Min Area": ("light_min_area", 50, 300, self.detector._param.light_min_area),
            "Light Max Ratio (W/H)": ("light_max_ratio", 0.1, 1.0, self.detector._param.light_max_ratio),
            "Light Min Solidity": (
                "light_contour_min_solidity", 0.1, 1.0, self.detector._param.light_contour_min_solidity
            ),
            "Light Max Angle Diff": ("light_max_angle_diff_", 1, 20, self.detector._param.light_max_angle_diff_),
            "Light Max Height Diff Ratio": (
                "light_max_height_diff_ratio_", 0.05, 0.5, self.detector._param.light_max_height_diff_ratio_
            ),
            "Light Max Y Diff Ratio": (
                "light_max_y_diff_ratio_", 0.5, 5.0, self.detector._param.light_max_y_diff_ratio_
            ),
            "Light Min X Diff Ratio": (
                "light_min_x_diff_ratio_", 0.1, 2.0, self.detector._param.light_min_x_diff_ratio_
            )
        }

        # 建立滑块名称与参数属性的映射（用于后续滑块回调）
        self.trackbar_names = {name: attr for name, (attr, _, _, _) in params_to_tune.items()}

        # 遍历所有滑块配置，创建滑块
        for trackbar_name, (attr, min_val, max_val, default_val) in params_to_tune.items():
            # 区分浮点型参数和整型参数：浮点型参数通过乘以100转为整型滑块（避免滑块支持浮点值的问题）
            if isinstance(default_val, float) and max_val - min_val < 10:
                # 浮点型参数：滑块值 = 实际值 × 100（例如0.5→50）
                cv2.createTrackbar(
                    trackbar_name,  # 滑块显示名称
                    self.window_name,  # 所属窗口
                    int(default_val * 100),  # 初始值（转为整型）
                    int(max_val * 100),  # 最大值（转为整型）
                    self._on_trackbar  # 滑块回调函数（值变化时触发）
                )
                cv2.setTrackbarMin(trackbar_name, self.window_name, int(min_val * 100))  # 设置最小值
            else:
                # 整型参数：直接使用原始值
                cv2.createTrackbar(
                    trackbar_name,
                    self.window_name,
                    int(default_val),
                    int(max_val),
                    self._on_trackbar
                )
                cv2.setTrackbarMin(trackbar_name, self.window_name, int(min_val))  # 设置最小值

        # 从当前参数更新滑块位置（确保滑块初始值与参数一致）
        self._update_trackbars_from_params()

    def _on_trackbar(self, val):
        """
        滑块回调函数：当滑块值变化时，更新对应的检测参数
        Args:
            val: 滑块当前值（整型，浮点型参数需转为原始值）
        """
        if not self.window_active:  # 若窗口未激活，直接返回
            return

        # 找到当前被调整的滑块名称（遍历所有滑块，获取存在的名称）
        trackbar_name = None
        for name, attr in self.trackbar_names.items():
            try:
                # 尝试获取滑块值，若成功则当前滑块为该名称
                cv2.getTrackbarPos(name, self.window_name)
                trackbar_name = name
                break
            except:
                continue

        if trackbar_name is None:  # 未找到有效滑块，返回
            return

        # 获取当前滑块对应的参数属性名
        attr = self.trackbar_names[trackbar_name]
        try:
            # 获取滑块当前值
            current_val = cv2.getTrackbarPos(trackbar_name, self.window_name)
            # 获取参数的默认值（用于判断参数类型）
            param_default = getattr(self.detector._param, attr)

            # 区分浮点型参数和整型参数，更新参数值
            if isinstance(param_default, float) and (
                    # 属于浮点型的可调整参数列表
                    attr in ["light_max_ratio", "light_contour_min_solidity",
                             "light_max_height_diff_ratio_", "light_max_y_diff_ratio_", "light_min_x_diff_ratio_"]
            ):
                # 浮点型参数：滑块值 / 100 恢复为原始浮点值
                setattr(self.detector._param, attr, current_val / 100.0)
            else:
                # 整型参数：直接使用滑块值
                setattr(self.detector._param, attr, current_val)
        except Exception as e:
            # 捕获异常，打印错误信息（避免调优过程中断）
            print(f"更新滑块 {trackbar_name} 时出错: {e}")

    def _update_trackbars_from_params(self):
        """
        从参数更新滑块：将当前检测参数的值同步到滑块上
        用于参数加载后或初始化时，确保滑块与参数一致
        """
        if not self.window_active:  # 若窗口未激活，直接返回
            return

        # 遍历所有滑块，更新位置
        for trackbar_name, attr in self.trackbar_names.items():
            try:
                # 获取当前参数值
                param_val = getattr(self.detector._param, attr)
                # 区分浮点型和整型参数，设置滑块值
                if isinstance(param_val, float) and (
                        # 属于浮点型的可调整参数列表
                        attr in ["light_max_ratio", "light_contour_min_solidity",
                                 "light_max_height_diff_ratio_", "light_max_y_diff_ratio_", "light_min_x_diff_ratio_"]
                ):
                    # 浮点型参数：参数值 × 100 转为滑块整型值
                    cv2.setTrackbarPos(trackbar_name, self.window_name, int(param_val * 100))
                else:
                    # 整型参数：直接设置滑块值
                    cv2.setTrackbarPos(trackbar_name, self.window_name, int(param_val))
            except Exception as e:
                # 捕获异常，打印错误信息
                print(f"设置滑块 {trackbar_name} 时出错: {e}")

    def _save_params(self):
        """
        保存参数：将当前所有可调整参数保存到JSON文件中
        保存路径为 param_save_path（默认：armor_params.json）
        """
        try:
            # 构建参数字典：键为参数属性名，值为当前参数值
            param_dict = {}
            for param_name in self.tunable_params:
                param_dict[param_name] = getattr(self.detector._param, param_name)
            # 写入JSON文件（缩进4格，便于阅读）
            with open(self.param_save_path, "w", encoding="utf-8") as f:
                json.dump(param_dict, f, indent=4)
            # 打印成功信息（显示绝对路径）
            print(f"✅ 参数已保存到: {os.path.abspath(self.param_save_path)}")
        except Exception as e:
            # 捕获异常，打印错误信息
            print(f"❌ 保存参数失败: {str(e)}")

    def _load_params(self):
        """
        加载参数：从JSON文件中加载历史参数，覆盖当前检测参数
        若文件不存在或加载失败，使用默认参数
        """
        # 检查参数文件是否存在
        if not os.path.exists(self.param_save_path):
            print(f"ℹ️ 未找到历史参数文件，使用默认参数")
            return
        try:
            # 读取JSON文件
            with open(self.param_save_path, "r", encoding="utf-8") as f:
                param_dict = json.load(f)
            # 遍历参数字典，更新检测参数（只更新可调整的参数）
            for param_name, param_val in param_dict.items():
                if param_name in self.tunable_params:
                    setattr(self.detector._param, param_name, param_val)
            # 打印成功信息（显示绝对路径）
            print(f"✅ 已加载历史参数: {os.path.abspath(self.param_save_path)}")
        except Exception as e:
            # 捕获异常，打印错误信息，使用默认参数
            print(f"❌ 加载参数失败，使用默认参数: {str(e)}")

    def _draw_dual_screen(self, orig_frame, detection_frame):
        """
        绘制双屏显示：将原始视频帧和检测结果帧拼接为一个画面（左右布局）
        并添加标题和视频路径信息，便于调试查看
        Args:
            orig_frame: 原始视频帧（未处理的视频帧）
            detection_frame: 检测结果帧（绘制了ROI、灯光、装甲板的帧）
        Returns:
            拼接后的双屏图像（BGR格式，可直接显示）
        """
        # 1. 统一帧尺寸：将两帧都缩放到 640×720（宽×高），确保拼接后尺寸一致
        orig_frame = cv2.resize(orig_frame, (640, 720))
        detection_frame = cv2.resize(detection_frame, (640, 720))

        # 2. 添加帧标题：在每帧顶部添加文字说明
        # 原始帧标题（白色文字，字体大小0.8，线宽2）
        cv2.putText(orig_frame, "Original Video Frame", (180, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        # 检测结果帧标题（绿色文字，字体大小0.8，线宽2）
        cv2.putText(detection_frame, "Armor Detection Result", (150, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

        # 3. 添加视频路径信息：在原始帧底部显示当前视频文件名（黄色文字，字体大小0.5，线宽1）
        cv2.putText(orig_frame, f"Video Path: {os.path.basename(self.video_path)}", (10, 700),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)

        # 4. 拼接双屏：水平拼接（左为原始帧，右为检测结果帧）
        return np.hstack((orig_frame, detection_frame))

    def run(self):
        """
        调优工具主循环：执行视频读取、参数调整、检测、显示等完整流程
        直到视频播放结束或用户退出（按q/ESC或关闭窗口）
        """
        try:
            # 1. 加载历史参数（若存在）
            self._load_params()
            # 2. 初始化视频捕获（替代原摄像头初始化）
            self._init_video()

            # 3. 创建调试窗口并激活
            self.window_active = True
            cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)  # 创建可调整大小的窗口
            cv2.resizeWindow(self.window_name, 1280, 720)  # 设置窗口初始大小（双屏总尺寸：1280×720）
            self._create_trackbars()  # 创建参数调整滑块

            # 4. 打印操作提示信息
            print("=" * 70)
            print("Armor Param Tuner (Video Mode) Started")
            print(f"当前视频文件: {os.path.abspath(self.video_path)}")
            print("Operation Tips:")
            print("1. Drag trackbars to adjust parameters (real-time effect)")
            print("2. Left: Original Video Frame | Right: Detection Result")
            print("3. Press 'q'/ESC / Close window to SAVE params and quit")
            print("4. Video will stop automatically when finished")
            print(f"5. Params saved to: {os.path.abspath(self.param_save_path)}")
            print("=" * 70)

            # 5. 视频帧读取与检测循环（核心主循环）
            while True:
                # 5.1 检查窗口状态：若窗口已关闭，退出循环
                if not self.window_active or cv2.getWindowProperty(self.window_name, cv2.WND_PROP_VISIBLE) < 1:
                    break

                # 5.2 读取视频帧：ret为读取成功标志（True=成功，False=视频结束），frame为当前帧
                ret, frame = self.cap.read()
                if not ret:
                    print("\n✅ 视频播放结束！")
                    break

                # 5.3 备份原始帧和检测帧（避免原图像被修改）
                frame_orig = frame.copy()  # 原始视频帧（用于双屏左侧显示）
                frame_detect = frame_orig.copy()  # 检测帧（用于执行检测并绘制结果）

                # 5.4 执行装甲板检测（调用检测器的核心检测逻辑）
                self.detector.load_img(frame_detect)  # 加载检测帧到检测器
                self.detector.detect()  # 执行检测

                # 5.5 将检测结果（调试图）叠加到检测帧的ROI区域
                if self.detector._debug_img is not None:
                    x, y, w, h = self.detector._roi  # 获取ROI坐标
                    # 将调试图（绘制了轮廓、灯光、装甲板）覆盖到检测帧的ROI区域
                    frame_detect[y:y + h, x:x + w] = self.detector._debug_img

                # 5.6 绘制双屏显示并显示
                dual_screen = self._draw_dual_screen(frame_orig, frame_detect)  # 拼接双屏
                cv2.imshow(self.window_name, dual_screen)  # 显示双屏图像

                # 5.7 按键监听：处理退出指令（按q或ESC退出）
                key = cv2.waitKey(self.frame_delay) & 0xFF  # 等待按键（延迟frame_delay毫秒）
                if key == ord('q') or key == 27:  # ord('q')=113，ESC=27
                    break

        except Exception as e:
            # 捕获循环中的异常，打印错误信息
            print(f"调优工具运行出错: {str(e)}")
        finally:
            # 6. 资源释放与参数保存（无论是否正常退出，都执行）
            self.window_active = False  # 标记窗口为非激活
            self._save_params()  # 保存当前参数到JSON文件

            # 释放视频捕获资源（关闭视频文件）
            if self.cap is not None:
                self.cap.release()
            # 关闭所有OpenCV窗口
            cv2.destroyAllWindows()
            # 打印退出信息
            print("\nTuner exited, resources released")


# ---------------------- 启动入口（核心修改：指定视频路径，支持离线视频调试） ----------------------
if __name__ == "__main__":
    """
    程序入口：初始化检测器和调优工具，启动参数调优流程
    用户只需修改 video_path 变量，指定待调试的视频文件路径
    """
    # ---------------------- 你只需修改这里的视频路径 ----------------------
    # 示例1：绝对路径（Windows系统注意用双反斜杠"\\"或单斜杠"/"，避免转义）
    # video_path = "D:/armor_videos/test_video.mp4"
    # 示例2：相对路径（视频文件与代码在同一文件夹时，直接写文件名）
    video_path = r"C:\Users\瑞\robomaster\.vidoe_material\manny_red.mp4"  # 替换为你的视频文件路径
    # -------------------------------------------------------------------

    # 1. 初始化装甲板检测器：设置己方颜色（此处设为BLUE，敌方自动设为RED）
    # 若己方为红色，将参数改为 RED 即可（detector.init(RED)）
    detector = ArmorDetector()
    detector.init(BLUE)

    # 2. 初始化视频模式的参数调优工具：传入检测器和视频路径
    tuner = ArmorParamTuner(detector, video_path=video_path)

    # 3. 启动调优工具：开始视频读取、参数调整和实时检测
    tuner.run()