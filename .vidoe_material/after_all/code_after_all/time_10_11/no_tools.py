import cv2
import numpy as np
import math
from typing import List, Tuple, Optional, Dict, Any

# 定义常量：用于区分颜色和装甲板类型
RED = 0               # 己方/敌方颜色标识：红色
BLUE = 1              # 己方/敌方颜色标识：蓝色
BIG_ARMOR = 1         # 装甲板类型：大装甲板
SMALL_ARMOR = 0       # 装甲板类型：小装甲板
UNKNOWN_ARMOR = -1    # 装甲板类型：未知（未识别到）


class LightDescriptor:
    """灯条描述类（Light Descriptor Class）
    作用：存储单个灯条的关键特征（尺寸、位置、角度等），便于后续装甲板配对
    """

    def __init__(self):
        # 无参构造：初始化默认值（备用，实际常用带参构造）
        self.width = 0.0          # 灯条宽度（像素）
        self.length = 0.0         # 灯条长度（像素，灯条为细长型，长度>宽度）
        self.center = (0.0, 0.0)  # 灯条中心点坐标 (x, y)
        self.angle = 0.0          # 灯条旋转角度（°，范围[-90, 90)）
        self.area = 0.0           # 灯条面积（像素，宽度×长度）

    def __init__(self, light: Tuple[Tuple[float, float], Tuple[float, float], float]):
        # 带参构造：从旋转矩形元组初始化灯条特征
        # light格式：((中心x, 中心y), (宽度, 长度), 角度)
        self.width = light[1][0]  # 从元组中提取灯条宽度
        self.length = light[1][1] # 从元组中提取灯条长度
        self.center = light[0]   # 从元组中提取灯条中心点坐标
        self.angle = light[2]    # 从元组中提取灯条旋转角度
        self.area = self.width * self.length  # 计算灯条面积

    def rec(self) -> Tuple[Tuple[float, float], Tuple[float, float], float]:
        """返回灯条对应的旋转矩形（元组格式）
        作用：将灯条特征转换为OpenCV可处理的旋转矩形格式，用于绘制或计算
        返回：((中心x, 中心y), (宽度, 长度), 角度)
        """
        return (self.center, (self.width, self.length), self.angle)


class ArmorParam:
    """装甲板检测参数类（Armor Detection Parameter Class）
    作用：集中管理所有检测参数，便于统一调整（如曝光适配、灯条筛选条件等）
    """

    def __init__(self):
        # ---------------------- 预处理参数（图像前期处理） ----------------------
        self.brightness_threshold = 210  # 亮度阈值：过滤过曝/欠曝区域（核心曝光适配参数）
        self.color_threshold = 40        # 颜色阈值：备用（当前代码未直接使用）
        self.light_color_detect_extend_ratio = 1.1  # 灯条扩展比例：扩大灯条区域，确保覆盖完整灯条

        # ---------------------- 灯条过滤参数（筛选有效灯条） ----------------------
        self.light_min_area = 100.0      # 灯条最小面积：排除过小的光斑噪点（如过曝产生的小亮点）
        self.light_max_angle = 45.0      # 灯条最大角度：排除角度过大的非灯条目标
        self.light_min_size = 5.0        # 灯条最小尺寸：排除过小的无效目标
        self.light_contour_min_solidity = 0.5  # 灯条最小凸度：排除轮廓破碎的目标（凸度=轮廓面积/外接矩形面积）
        self.light_max_ratio = 0.4       # 灯条最大宽高比：确保灯条为细长型（宽/高≤0.4）

        # ---------------------- 灯条配对参数（筛选有效灯条对） ----------------------
        self.light_max_angle_diff_ = 7.0  # 灯条对最大角度差：左右灯条角度需接近（避免非同一装甲板的灯条）
        self.light_max_height_diff_ratio_ = 0.2  # 灯条对最大长度差比例：左右灯条长度需接近（差值/最大长度≤0.2）
        self.light_max_y_diff_ratio_ = 2.0  # 灯条对最大y差比例：左右灯条垂直位置需接近（y差/平均长度≤2.0）
        self.light_min_x_diff_ratio_ = 0.5  # 灯条对最小x差比例：左右灯条水平距离需足够（x差/平均长度≥0.5）

        # ---------------------- 装甲板过滤参数（筛选有效装甲板） ----------------------
        self.armor_big_armor_ratio = 3.2  # 大装甲板比例阈值：灯条间距/平均长度>3.2则为大装甲板
        self.armor_small_armor_ratio = 2.0  # 小装甲板比例阈值：灯条间距/平均长度≤2.0则为小装甲板
        self.armor_min_aspect_ratio_ = 1.0  # 装甲板最小宽高比：排除过窄的目标
        self.armor_max_aspect_ratio_ = 5.0  # 装甲板最大宽高比：排除过宽的目标

        # ---------------------- 其他辅助参数 ----------------------
        self.sight_offset_normalized_base = 200.0  # 视野偏移归一化基数：备用（当前代码未直接使用）
        self.area_normalized_base = 1000.0         # 面积归一化基数：用于计算装甲板尺寸得分
        self.enemy_color = BLUE                    # 默认敌方颜色：蓝色（可通过detector.init()修改）
        self.max_track_num = 3000                 # 最大跟踪数量：备用（当前代码未直接使用）


class ArmorDescriptor:
    """装甲板描述类（Armor Descriptor Class）
    作用：存储单个装甲板的关键特征（灯条对、顶点、正视图、得分等）
    """

    def __init__(self):
        # 初始化所有属性（默认值）
        self.lightPairs = [None, None]  # 灯条对：[0=左灯条, 1=右灯条]（旋转矩形元组格式）
        self.sizeScore = 0.0            # 尺寸得分：基于装甲板面积的评分（面积越大得分越高）
        self.distScore = 0.0            # 距离得分：备用（当前代码未直接使用）
        self.rotationScore = 0.0        # 旋转得分：基于灯条对角度/位置偏差的评分（偏差越小得分越高）
        self.finalScore = 0.0           # 最终得分：备用（当前代码未直接使用）
        self.vertex = [(0.0, 0.0)] * 4  # 装甲板四个顶点：顺序为[上左、上右、下右、下左]
        self.frontImg = None            # 装甲板正视图：通过透视变换得到的正面图像（便于后续识别）
        self.type = UNKNOWN_ARMOR       # 装甲板类型：默认未知（BIG_ARMOR/SMALL_ARMOR/UNKNOWN_ARMOR）

    def initialize(self, l_light: LightDescriptor, r_light: LightDescriptor, armor_type: int,
                   gray_img: np.ndarray, rotation_score: float, param: ArmorParam):
        """带参数的初始化方法（替代多构造函数，避免Python构造函数覆盖问题）
        作用：根据左右灯条特征，计算装甲板的顶点、正视图、得分等关键信息
        参数：
            l_light: 左灯条描述符（LightDescriptor实例）
            r_light: 右灯条描述符（LightDescriptor实例）
            armor_type: 装甲板类型（BIG_ARMOR/SMALL_ARMOR）
            gray_img: 颜色分离后的灰度图（用于生成装甲板正视图）
            rotation_score: 旋转得分（基于灯条对偏差的评分）
            param: 检测参数实例（ArmorParam，用于计算尺寸得分）
        """
        # 1. 保存左右灯条的旋转矩形（元组格式）
        self.lightPairs[0] = l_light.rec()
        self.lightPairs[1] = r_light.rec()

        # 2. 扩展灯条尺寸（高度×2）：确保覆盖灯条上下边缘，便于计算装甲板顶点
        ex_l_size = (int(self.lightPairs[0][1][0]), int(self.lightPairs[0][1][1] * 2))  # 左灯条扩展尺寸
        ex_r_size = (int(self.lightPairs[1][1][0]), int(self.lightPairs[1][1][1] * 2))  # 右灯条扩展尺寸
        ex_l_light = (self.lightPairs[0][0], ex_l_size, self.lightPairs[0][2])  # 扩展后的左灯条旋转矩形
        ex_r_light = (self.lightPairs[1][0], ex_r_size, self.lightPairs[1][2])  # 扩展后的右灯条旋转矩形

        # 3. 获取扩展灯条的四个顶点（用于确定装甲板顶点）
        pts_l = self.get_rotated_rect_points(ex_l_light)  # 左灯条顶点
        pts_r = self.get_rotated_rect_points(ex_r_light)  # 右灯条顶点

        # 4. 确定装甲板四个顶点（基于灯条上下边缘）
        upper_l = pts_l[2]  # 左灯条上边缘顶点
        lower_l = pts_l[3]  # 左灯条下边缘顶点
        upper_r = pts_r[1]  # 右灯条上边缘顶点
        lower_r = pts_r[0]  # 右灯条下边缘顶点
        self.vertex = [upper_l, upper_r, lower_r, lower_l]  # 保存装甲板顶点

        # 5. 初始化装甲板类型和旋转得分
        self.type = armor_type
        self.rotationScore = rotation_score

        # 6. 生成装甲板正视图（透视变换：将倾斜的装甲板转为正面矩形）
        self.get_front_img(gray_img)

        # 7. 计算尺寸得分（基于装甲板面积，面积越大得分越高）
        normalized_area = cv2.contourArea(np.array(self.vertex)) / param.area_normalized_base  # 归一化面积
        self.sizeScore = math.exp(normalized_area)  # 指数函数确保得分随面积增长

    @staticmethod
    def get_rotated_rect_points(rot_rect: Tuple[Tuple[float, float], Tuple[float, float], float]) -> List[
        Tuple[float, float]]:
        """获取旋转矩形的四个顶点（静态方法）
        作用：将OpenCV旋转矩形元组转换为顶点列表，便于计算装甲板顶点
        参数：rot_rect：旋转矩形元组（((中心x, 中心y), (宽度, 长度), 角度)）
        返回：顶点列表（[(x1,y1), (x2,y2), (x3,y3), (x4,y4)]）
        """
        box = cv2.boxPoints(rot_rect)  # OpenCV内置函数：根据旋转矩形生成四个顶点
        return [(p[0], p[1]) for p in box]  # 转换为列表格式并返回

    def get_front_img(self, gray_img: np.ndarray):
        """生成装甲板正视图（透视变换）
        作用：将倾斜的装甲板转为正面矩形，便于后续识别（如数字识别）
        参数：gray_img：颜色分离后的灰度图（仅包含敌方颜色信息）
        """
        tl, tr, br, bl = self.vertex  # 装甲板四个顶点（上左、上右、下右、下左）

        # 根据装甲板类型设置正视图尺寸（大装甲板92×50，小装甲板50×50）
        if self.type == BIG_ARMOR:
            width, height = 92, 50
        else:
            width, height = 50, 50

        # 透视变换：将倾斜顶点映射到正面矩形顶点
        src = np.float32([tl, tr, br, bl])  # 原始倾斜顶点
        dst = np.float32([[0, 0], [width, 0], [width, height], [0, height]])  # 目标正面顶点
        persp_mat = cv2.getPerspectiveTransform(src, dst)  # 计算透视变换矩阵
        self.frontImg = cv2.warpPerspective(gray_img, persp_mat, (width, height))  # 执行透视变换，得到正视图

    def clear(self):
        """清空装甲板信息（重置为默认值）
        作用：复用ArmorDescriptor实例时，避免旧数据干扰
        """
        self.rotationScore = 0
        self.sizeScore = 0
        self.distScore = 0
        self.finalScore = 0
        self.vertex = [(0.0, 0.0)] * 4
        self.type = UNKNOWN_ARMOR


class ArmorDetector:
    """装甲板检测器（Armor Detector Class）
    核心类：实现从图像读取到装甲板检测的完整流程（颜色分离→灯条筛选→装甲板配对→结果绘制）
    """

    def __init__(self):
        # 初始化检测器内部属性
        self._enemy_color = BLUE        # 敌方颜色：默认蓝色
        self._self_color = RED          # 己方颜色：默认红色
        self._roi = None                # ROI区域（感兴趣区域）：(x, y, w, h)，排除画面边缘干扰
        self._src_img = None            # 原始输入图像
        self._roi_img = None            # ROI区域裁剪后的图像
        self._gray_img = None           # 颜色分离后的灰度图（仅包含敌方颜色）
        self._armors = []               # 检测到的装甲板列表（ArmorDescriptor实例）
        self._debug_img = None          # 调试图像：绘制轮廓、灯条、装甲板，便于观察检测过程
        self._param = ArmorParam()      # 检测参数实例：加载所有检测配置

    def init(self, self_color: int):
        """初始化检测器（设置己方/敌方颜色）
        作用：根据实际阵营设置敌我颜色，确保只检测敌方装甲板
        参数：self_color：己方颜色（RED/BLUE）
        """
        if self_color == RED:
            self._enemy_color = BLUE    # 己方为红色→敌方为蓝色
        else:
            self._enemy_color = RED     # 己方为蓝色→敌方为红色
        self._self_color = self_color   # 保存己方颜色

    def load_img(self, img: np.ndarray):
        """加载图像并设置ROI区域（感兴趣区域）
        作用：裁剪图像边缘（避免边缘畸变干扰），缩小检测范围，提高效率
        参数：img：原始输入图像（摄像头帧或图片）
        """
        self._src_img = img.copy()  # 保存原始图像（避免后续修改影响原始数据）
        # 计算ROI区域：从图像边缘向内收缩50像素（(x, y)为左上角坐标，w/h为宽高）
        height, width = self._src_img.shape[:2]
        self._roi = (50, 50, width - 100, height - 100)  # ROI：x=50, y=50, w=width-100, h=height-100
        x, y, w, h = self._roi
        self._roi_img = self._src_img[y:y + h, x:x + w].copy()  # 裁剪ROI区域图像

    def detect(self) -> int:
        """装甲板检测主函数（核心流程）
        作用：执行完整检测逻辑，返回检测结果
        返回：0=检测到装甲板，-1=未检测到灯条或装甲板
        """
        # 1. 颜色分离：提取敌方颜色，抑制其他颜色（核心预处理，减少干扰）
        self._gray_img = self.separate_colors()

        # 2. 阈值化：将灰度图转为二值图（只保留亮度高于阈值的区域，过滤过曝/欠曝干扰）
        _, bin_bright_img = cv2.threshold(
            self._gray_img,
            self._param.brightness_threshold,  # 亮度阈值（从ArmorParam加载）
            255,                              # 最大值：亮度高于阈值的像素设为255（白色）
            cv2.THRESH_BINARY                  # 二值化类型：高于阈值→255，低于→0（黑色）
        )

        # 3. 膨胀操作：增强灯条轮廓（填补灯条内部小孔，连接断裂轮廓）
        element = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))  # 膨胀核（椭圆型，3×3）
        bin_bright_img = cv2.dilate(bin_bright_img, element)  # 执行膨胀

        # 4. 查找轮廓：提取二值图中的外部轮廓（只保留外部轮廓，减少内部噪点）
        contours, _ = cv2.findContours(
            bin_bright_img.copy(),  # 输入二值图（复制避免修改原始数据）
            cv2.RETR_EXTERNAL,     # 轮廓检索模式：只保留最外层轮廓
            cv2.CHAIN_APPROX_SIMPLE  # 轮廓逼近方法：简化轮廓，减少点数
        )

        # 5. 绘制轮廓（调试用）：在调试图像上绘制所有检测到的轮廓（红色，线宽1）
        self._debug_img = self._roi_img.copy()  # 基于ROI图像创建调试图像
        cv2.drawContours(self._debug_img, contours, -1, (0, 0, 255), 1)  # -1=绘制所有轮廓

        # 6. 筛选灯条：从轮廓中筛选符合灯条特征的目标（面积、宽高比、凸度等）
        light_infos = []  # 存储有效灯条描述符（LightDescriptor实例）
        self.filter_contours(contours, light_infos)
        if not light_infos:  # 无有效灯条→返回-1
            return -1

        # 7. 绘制灯条（调试用）：在调试图像上绘制所有有效灯条（黄色，线宽2）
        self.draw_light_info(light_infos)

        # 8. 灯条配对：将有效灯条两两配对，筛选符合装甲板物理特征的灯条对
        self._armors = self.match_armor(light_infos)
        if not self._armors:  # 无有效装甲板→返回-1
            return -1

        # 9. 绘制装甲板（调试用）：在调试图像上绘制装甲板和类型标签
        for armor in self._armors:
            # 将装甲板顶点转换为整数格式（OpenCV绘图要求）
            points = np.array(armor.vertex, np.int32)
            points = points.reshape((-1, 1, 2))  # 调整形状为OpenCV绘图所需格式
            # 绘制装甲板多边形（绿色，闭合，线宽2）
            cv2.polylines(self._debug_img, [points], True, (0, 255, 0), 2)
            # 添加装甲板类型标签（大装甲板/Big Armor，小装甲板/Small Armor）
            armor_type = "Big Armor" if armor.type == BIG_ARMOR else "Small Armor"
            cv2.putText(
                self._debug_img, armor_type,  # 标签文本
                (int(points[0][0][0]), int(points[0][0][1]) - 10),  # 标签位置（装甲板上方10像素）
                cv2.FONT_HERSHEY_SIMPLEX,  # 字体
                0.5,  # 字体大小
                (0, 255, 255),  # 标签颜色（黄色）
                2  # 字体线宽
            )

        return 0  # 检测成功→返回0

    def separate_colors(self) -> np.ndarray:
        """颜色分离：提取敌方颜色，抑制其他颜色
        作用：通过通道相减突出敌方颜色的相对亮度，减少背景和己方颜色干扰
        返回：只包含敌方颜色信息的灰度图
        """
        channels = cv2.split(self._roi_img)  # 拆分BGR通道（OpenCV图像默认BGR格式：channels[0]=B, 1=G, 2=R）

        # 根据敌方颜色选择通道相减逻辑：突出敌方颜色，抑制干扰
        if self._enemy_color == RED:
            # 敌方为红色：R通道 - B通道（红色目标在R通道亮度高，B通道低，相减后红色区域更突出）
            gray_img = cv2.subtract(channels[2], channels[0])
        else:
            # 敌方为蓝色：B通道 - R通道（蓝色目标在B通道亮度高，R通道低，相减后蓝色区域更突出）
            gray_img = cv2.subtract(channels[0], channels[2])

        return gray_img  # 返回颜色分离后的灰度图

    def filter_contours(self, contours: List[np.ndarray], light_infos: List[LightDescriptor]):
        """从轮廓中筛选有效灯条
        作用：基于灯条的物理特征（面积、宽高比、凸度等），排除非灯条目标（如光斑、背景轮廓）
        参数：
            contours：输入轮廓列表（从findContours获取）
            light_infos：输出有效灯条列表（存储LightDescriptor实例）
        """
        for contour in contours:
            # 1. 面积过滤：排除过小的轮廓（视为噪点，如过曝产生的小光斑）
            contour_area = cv2.contourArea(contour)  # 计算轮廓面积
            if contour_area < self._param.light_min_area:  # 面积小于最小阈值→跳过
                continue

            # 2. 椭圆拟合：为轮廓拟合旋转矩形（灯条为细长型，椭圆拟合更贴合）
            if len(contour) < 5:  # 椭圆拟合至少需要5个轮廓点→点数不足→跳过
                continue
            light_rot_rect = cv2.fitEllipse(contour)  # 拟合椭圆，返回旋转矩形元组

            # 3. 转换为列表：元组不可修改，转换为列表便于后续调整角度和尺寸
            light_rec = [
                light_rot_rect[0],  # 0：灯条中心点坐标 (cx, cy)
                light_rot_rect[1],  # 1：灯条宽高 (w, h)
                light_rot_rect[2]   # 2：灯条旋转角度 (°)
            ]

            # 4. 调整灯条角度：将角度归一化到[-45, 45)，确保宽<高（灯条为细长型）
            self.adjust_rec(light_rec)

            # 5. 宽高比过滤：确保灯条为细长型（宽/高≤最大阈值，避免正方形或扁形目标）
            width, height = light_rec[1]
            if width / height > self._param.light_max_ratio:  # 宽高比过大→跳过
                continue

            # 6. 凸度过滤：确保灯条轮廓接近矩形（凸度过低→轮廓破碎→非灯条）
            solidity = contour_area / (width * height)  # 凸度=轮廓面积/外接矩形面积
            if solidity < self._param.light_contour_min_solidity:  # 凸度过低→跳过
                continue

            # 7. 扩展灯条尺寸：按比例扩大灯条区域，确保覆盖完整灯条（避免边缘裁剪）
            light_rec[1] = (
                width * self._param.light_color_detect_extend_ratio,  # 宽度×扩展比例
                height * self._param.light_color_detect_extend_ratio  # 高度×扩展比例
            )

            # 8. 保存有效灯条：转换为元组，创建LightDescriptor实例并添加到列表
            adjusted_rot_rect = (light_rec[0], light_rec[1], light_rec[2])
            light_infos.append(LightDescriptor(adjusted_rot_rect))

    def draw_light_info(self, light_infos: List[LightDescriptor]):
        """绘制有效灯条（调试用）
        作用：在调试图像上绘制所有筛选后的灯条，便于观察灯条筛选效果
        参数：light_infos：有效灯条列表（LightDescriptor实例）
        """
        for i, light_info in enumerate(light_infos):
            # 获取灯条对应的旋转矩形（元组格式）
            rot_rect = light_info.rec()
            # 生成旋转矩形的四个顶点（整数格式，用于绘图）
            points = cv2.boxPoints(rot_rect).astype(np.int32)
            points = points.reshape((-1, 1, 2))  # 调整为OpenCV绘图所需形状
            # 绘制灯条多边形（黄色，闭合，线宽2）
            cv2.polylines(self._debug_img, [points], True, (0, 255, 255), 2)

    def match_armor(self, light_infos: List[LightDescriptor]) -> List[ArmorDescriptor]:
        """灯条配对：筛选符合装甲板物理特征的灯条对，生成装甲板
        作用：基于灯条对的角度、长度、距离等特征，判断是否为同一装甲板的灯条
        参数：light_infos：有效灯条列表（LightDescriptor实例）
        返回：有效装甲板列表（ArmorDescriptor实例）
        """
        armors = []  # 存储有效装甲板
        # 按灯条中心点x坐标排序（确保左灯条在前，右灯条在后，避免重复配对）
        light_infos.sort(key=lambda x: x.center[0])

        # 遍历所有灯条对（i=左灯条索引，j=右灯条索引，j>i避免重复）
        for i in range(len(light_infos)):
            for j in range(i + 1, len(light_infos)):
                left_light = light_infos[i]  # 左灯条
                right_light = light_infos[j]  # 右灯条

                # 1. 角度差检查：左右灯条角度需接近（避免非同一装甲板的灯条）
                angle_diff = abs(left_light.angle - right_light.angle)
                if angle_diff > self._param.light_max_angle_diff_:  # 角度差过大→跳过
                    continue

                # 2. 长度差比例检查：左右灯条长度需接近（同一装甲板灯条长度应相似）
                max_len = max(left_light.length, right_light.length)
                len_diff_ratio = abs(left_light.length - right_light.length) / max_len
                if len_diff_ratio > self._param.light_max_height_diff_ratio_:  # 长度差比例过大→跳过
                    continue

                # 3. 计算灯条对的距离和比例特征（基于物理尺寸判断是否为装甲板）
                # 3.1 灯条中心点间距（像素）
                dis = math.hypot(
                    left_light.center[0] - right_light.center[0],
                    left_light.center[1] - right_light.center[1]
                )
                # 3.2 灯条平均长度（像素）
                mean_len = (left_light.length + right_light.length) / 2
                # 3.3 垂直差比例：左右灯条y坐标差/平均长度（垂直位置需接近）
                y_diff = abs(left_light.center[1] - right_light.center[1])
                y_diff_ratio = y_diff / mean_len
                # 3.4 水平差比例：左右灯条x坐标差/平均长度（水平距离需足够）
                x_diff = abs(left_light.center[0] - right_light.center[0])
                x_diff_ratio = x_diff / mean_len
                # 3.5 间距-长度比：灯条间距/平均长度（核心物理特征，符合装甲板尺寸）
                ratio = dis / mean_len

                # 4. 距离和比例检查：排除不符合装甲板物理特征的灯条对
                if (y_diff_ratio > self._param.light_max_y_diff_ratio_ or  # 垂直差过大
                    x_diff_ratio < self._param.light_min_x_diff_ratio_ or  # 水平差过小
                    ratio < self._param.armor_min_aspect_ratio_ or        # 间距-长度比过小
                    ratio > self._param.armor_max_aspect_ratio_):        # 间距-长度比过大
                    continue

                # 5. 确定装甲板类型（大/小装甲板）
                armor_type = BIG_ARMOR if ratio > self._param.armor_big_armor_ratio else SMALL_ARMOR

                # 6. 计算旋转得分（偏差越小得分越高，用于后续优先级排序）
                if armor_type == BIG_ARMOR:
                    # 大装甲板：计算间距-长度比与标准值的偏差
                    rati_off = max(self._param.armor_big_armor_ratio - ratio, 0)
                else:
                    # 小装甲板：计算间距-长度比与标准值的偏差
                    rati_off = max(self._param.armor_small_armor_ratio - ratio, 0)
                y_off = y_diff / mean_len  # 垂直偏差比例
                rotation_score = -(rati_off ** 2 + y_off ** 2)  # 负偏差平方和（偏差小→得分高）

                # 7. 创建并初始化装甲板描述符
                armor = ArmorDescriptor()
                armor.initialize(
                    left_light, right_light, armor_type,  # 灯条对和装甲板类型
                    self._gray_img, rotation_score, self._param  # 灰度图、得分、参数
                )
                armors.append(armor)
                break  # 每个左灯条只匹配一个最优右灯条，避免重复配对

        return armors  # 返回有效装甲板列表

    @staticmethod
    def adjust_rec(rot_rect: List[Any]):
        """调整旋转矩形的角度和宽高（静态方法）
        作用：将角度归一化到[-45, 45)，确保宽<高（符合灯条“细长”的物理特征）
        参数：rot_rect：旋转矩形列表（[中心点, (宽高), 角度]，列表可修改）
        """
        # rot_rect格式：[ (cx, cy), (width, height), angle ]
        angle = rot_rect[2]  # 当前角度
        width, height = rot_rect[1]  # 当前宽高

        # 1. 角度归一化：将角度调整到[-90, 90)范围
        while angle >= 90.0:
            angle -= 180.0
        while angle < -90.0:
            angle += 180.0

        # 2. 宽高交换：若角度>45°或<-45°，交换宽高并调整角度（确保宽<高）
        if angle >= 45.0:
            rot_rect[1] = (height, width)  # 交换宽高
            angle -= 90.0  # 角度减90°（归一化到[-45, 45)）
        elif angle < -45.0:
            rot_rect[1] = (height, width)  # 交换宽高
            angle += 90.0  # 角度加90°（归一化到[-45, 45)）

        # 3. 更新角度：将调整后的角度写回列表
        rot_rect[2] = angle


if __name__ == "__main__":
    # ---------------------- 初始化摄像头 ----------------------
    cap = cv2.VideoCapture(0)  # 打开默认摄像头（0=默认，外接摄像头可尝试1/2等）

    # 检查摄像头是否成功打开
    if not cap.isOpened():
        print("Failed to open camera, please check camera connection")
        exit(1)  # 摄像头打开失败→退出程序

    # 设置摄像头分辨率（1280×720，兼顾画质和帧率，可根据摄像头性能调整）
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    # ---------------------- 初始化检测器 ----------------------
    detector = ArmorDetector()  # 创建装甲板检测器实例
    detector.init(RED)  # 设置己方颜色为红色→敌方颜色为蓝色（可根据实际阵营修改）

    # ---------------------- 创建显示窗口 ----------------------
    cv2.namedWindow("Armor Real-Time Detection", cv2.WINDOW_NORMAL)  # 创建可调整大小的窗口
    cv2.resizeWindow("Armor Real-Time Detection", 640, 360)  # 设置窗口初始大小（640×360）

    # 打印操作提示
    print("Start real-time detection, press 'q' to quit...")

    # ---------------------- 实时检测循环 ----------------------
    while True:
        # 1. 读取一帧图像（从摄像头）
        ret, frame = cap.read()

        # 检查帧是否读取成功（摄像头断开或无帧时ret为False）
        if not ret:
            print("Failed to get frame, exiting...")
            break  # 读取失败→退出循环

        # 2. 水平翻转图像（可选）：解决摄像头“左右相反”的视觉问题（根据安装方向调整）
        frame = cv2.flip(frame, 1)  # flipCode=1：水平翻转，0=垂直翻转，-1=水平+垂直翻转

        # 3. 加载图像并执行装甲板检测
        detector.load_img(frame)  # 加载帧图像并设置ROI
        detector.detect()  # 执行检测

        # 4. 显示检测结果
        if detector._debug_img is not None:
            # 将调试图像（含轮廓、灯条、装甲板）绘制回原始图像的ROI区域
            x, y, w, h = detector._roi
            frame[y:y + h, x:x + w] = detector._debug_img

            # 显示带有检测结果的原始图像
            cv2.imshow("Armor Real-Time Detection", frame)

        # 5. 退出逻辑：按'q'键或ESC键退出循环
        key = cv2.waitKey(1)  # 等待1ms获取按键（确保实时性）
        if key == ord('q') or key == 27:  # 27=ESC键的ASCII码
            break  # 退出循环

    # ---------------------- 释放资源 ----------------------
    cap.release()  # 释放摄像头资源（避免摄像头被占用）
    cv2.destroyAllWindows()  # 关闭所有OpenCV窗口
    print("Program exited, resources released")  # 打印退出提示