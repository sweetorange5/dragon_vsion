# 导入项目依赖库
import cv2  # OpenCV库，用于图像处理（如轮廓检测、透视变换、绘图等）
import numpy as np  # 数值计算库，用于数组操作（如图像矩阵处理）
import math  # 数学运算库，用于距离、指数等计算
import json  # JSON库，用于参数文件的读写
import os  # 操作系统库，用于文件路径处理
from typing import List, Tuple, Optional, Dict, Any  # 类型注解库，明确变量/函数的类型，提升代码可读性


# ---------------------- 核心常量定义（装甲板检测的基础标识） ----------------------
RED = 1                  # 颜色标识：红色（代表己方/敌方颜色）
BLUE = 0                 # 颜色标识：蓝色（代表己方/敌方颜色）
BIG_ARMOR = 1            # 装甲板类型：大装甲板
SMALL_ARMOR = 0          # 装甲板类型：小装甲板
UNKNOWN_ARMOR = -1       # 装甲板类型：未知（未识别成功）


# ---------------------- 灯条描述类（存储单条灯条的特征信息） ----------------------
class LightDescriptor:
    # 空构造方法：初始化灯条特征为默认值（0或空元组）
    def __init__(self):
        self.width = 0.0          # 灯条宽度（浮点型，单位：像素）
        self.length = 0.0         # 灯条长度（浮点型，单位：像素）
        self.center = (0.0, 0.0)  # 灯条中心坐标（(x, y)，浮点型，单位：像素）
        self.angle = 0.0          # 灯条旋转角度（浮点型，单位：度）
        self.area = 0.0           # 灯条面积（宽度×长度，浮点型，单位：像素²）

    # 带参构造方法：通过灯条矩形信息初始化特征
    # 参数light：灯条旋转矩形元组，格式为(中心坐标, (宽, 长), 角度)
    def __init__(self, light: Tuple[Tuple[float, float], Tuple[float, float], float]):
        self.width = light[1][0]          # 从元组中提取宽度
        self.length = light[1][1]         # 从元组中提取长度
        self.center = light[0]            # 从元组中提取中心坐标
        self.angle = light[2]             # 从元组中提取旋转角度
        self.area = self.width * self.length  # 计算灯条面积

    # 方法：返回灯条的旋转矩形信息（与构造参数格式一致）
    def rec(self) -> Tuple[Tuple[float, float], Tuple[float, float], float]:
        return (self.center, (self.width, self.length), self.angle)


# ---------------------- 装甲板参数类（存储检测所需的所有配置参数） ----------------------
class ArmorParam:
    def __init__(self):
        # 亮度阈值：用于灯条二值化（不可固定，需根据环境光强调整）
        self.brightness_threshold = 210
        # 颜色阈值：用于区分目标颜色与背景（不可固定，需根据环境色干扰调整）
        self.color_threshold = 40
        # 灯条颜色检测扩展比例：扩大灯条检测范围，避免漏检
        self.light_color_detect_extend_ratio = 1.1
        # 灯条最小面积：过滤过小的噪声区域（不可固定，需根据拍摄距离调整）
        self.light_min_area = 100.0
        # 灯条最大旋转角度：过滤倾斜过大的无效区域
        self.light_max_angle = 45.0
        # 灯条最小尺寸：过滤过小的噪声
        self.light_min_size = 5.0
        # 灯条轮廓最小实心度：灯条为实心发光区域，过滤空心/不规则噪声（可固定，默认值足够）
        self.light_contour_min_solidity = 0.5
        # 灯条最大宽高比：灯条为细长型，实际宽高比≈0.0127，过滤过宽区域（可固定）
        self.light_max_ratio = 0.4
        # 左右灯条最大角度差：装甲板两侧灯条角度应接近（不可固定，需根据相机倾斜调整）
        self.light_max_angle_diff_ = 7.0
        # 左右灯条最大长度差比例：两侧灯条长度应接近
        self.light_max_height_diff_ratio_ = 0.2
        # 左右灯条最大y轴偏差比例：两侧灯条在垂直方向偏差应小（不可固定，需根据拍摄角度调整）
        self.light_max_y_diff_ratio_ = 2.0
        # 左右灯条最小x轴间距比例：两侧灯条在水平方向需有足够间距
        self.light_min_x_diff_ratio_ = 0.5
        # 大装甲板判定比例：两灯条间距/灯条长度≈2.45，设为2.3确保实际比例落在大装甲区间（可固定）
        self.armor_big_armor_ratio = 2.3
        # 小装甲板判定比例：设为2.0，小于大装甲比例，避免误判（可固定）
        self.armor_small_armor_ratio = 2.0
        # 装甲板最小宽高比：过滤过窄的无效区域
        self.armor_min_aspect_ratio_ = 1.0
        # 装甲板最大宽高比：实际比例≈2.45，设为5.0覆盖所有有效情况（可固定）
        self.armor_max_aspect_ratio_ = 5.0
        # 视野偏移归一化基准：用于后续跟踪计算
        self.sight_offset_normalized_base = 200.0
        # 面积归一化基准：用于装甲板尺寸评分计算
        self.area_normalized_base = 1000.0
        # 默认敌方颜色：蓝色
        self.enemy_color = BLUE
        # 最大跟踪数量：用于后续多目标跟踪
        self.max_track_num = 3000


# ---------------------- 装甲板描述类（存储单块装甲板的特征与评分） ----------------------
class ArmorDescriptor:
    def __init__(self):
        self.lightPairs = [None, None]  # 装甲板的左右灯条对（存储灯条旋转矩形信息）
        self.sizeScore = 0.0            # 尺寸评分：装甲板面积越大，评分越高
        self.distScore = 0.0            # 距离评分：后续可扩展为距离越近评分越高
        self.rotationScore = 0.0        # 旋转评分：灯条匹配度越高（角度/位置偏差小），评分越高
        self.finalScore = 0.0           # 最终评分：综合上述评分，用于筛选最优装甲板
        self.vertex = [(0.0, 0.0)] * 4  # 装甲板四个顶点坐标（顺时针排序）
        self.frontImg = None            # 装甲板正面图（透视变换后，用于后续数字识别）
        self.type = UNKNOWN_ARMOR       # 装甲板类型（大/小/未知）

    # 方法：初始化装甲板信息
    # 参数：左灯条、右灯条、装甲板类型、灰度图、旋转评分、参数配置
    def initialize(self, l_light: LightDescriptor, r_light: LightDescriptor, armor_type: int,
                   gray_img: np.ndarray, rotation_score: float, param: ArmorParam):
        # 存储左右灯条的旋转矩形信息
        self.lightPairs[0] = l_light.rec()
        self.lightPairs[1] = r_light.rec()

        # 扩展灯条尺寸（长度×2），确保覆盖装甲板主体区域
        ex_l_size = (int(self.lightPairs[0][1][0]), int(self.lightPairs[0][1][1] * 2))
        ex_r_size = (int(self.lightPairs[1][1][0]), int(self.lightPairs[1][1][1] * 2))
        ex_l_light = (self.lightPairs[0][0], ex_l_size, self.lightPairs[0][2])
        ex_r_light = (self.lightPairs[1][0], ex_r_size, self.lightPairs[1][2])

        # 获取扩展后灯条的四个顶点
        pts_l = self.get_rotated_rect_points(ex_l_light)
        pts_r = self.get_rotated_rect_points(ex_r_light)

        # 确定装甲板的四个顶点（顺时针排序：左上、右上、右下、左下）
        upper_l = pts_l[2]  # 左灯条上顶点
        lower_l = pts_l[3]  # 左灯条下顶点
        upper_r = pts_r[1]  # 右灯条上顶点
        lower_r = pts_r[0]  # 右灯条下顶点
        self.vertex = [upper_l, upper_r, lower_r, lower_l]

        # 存储装甲板类型和旋转评分
        self.type = armor_type
        self.rotationScore = rotation_score

        # 获取装甲板正面图（透视变换）
        self.get_front_img(gray_img)

        # 计算尺寸评分：面积归一化后用指数函数映射（面积越大，评分越高）
        normalized_area = cv2.contourArea(np.array(self.vertex)) / param.area_normalized_base
        self.sizeScore = math.exp(normalized_area)

    # 静态方法：获取旋转矩形的四个顶点（顺时针排序）
    # 参数rot_rect：旋转矩形元组，返回顶点列表
    @staticmethod
    def get_rotated_rect_points(rot_rect: Tuple[Tuple[float, float], Tuple[float, float], float]) -> List[
        Tuple[float, float]]:
        box = cv2.boxPoints(rot_rect)  # OpenCV内置函数，计算旋转矩形顶点
        return [(p[0], p[1]) for p in box]  # 转换为列表格式返回

    # 方法：对装甲板进行透视变换，获取正面图（便于后续数字识别）
    def get_front_img(self, gray_img: np.ndarray):
        tl, tr, br, bl = self.vertex  # 装甲板四个顶点（左上、右上、右下、左下）
        # 根据装甲板类型设置目标尺寸（大装甲板92×50，小装甲板50×50，单位：像素）
        if self.type == BIG_ARMOR:
            width, height = 92, 50
        else:
            width, height = 50, 50

        # 透视变换：将倾斜的装甲板转为正视图
        src = np.float32([tl, tr, br, bl])  # 原始顶点（装甲板倾斜状态）
        dst = np.float32([[0, 0], [width, 0], [width, height], [0, height]])  # 目标顶点（正视图）
        persp_mat = cv2.getPerspectiveTransform(src, dst)  # 计算透视变换矩阵
        self.frontImg = cv2.warpPerspective(gray_img, persp_mat, (width, height))  # 执行透视变换

    # 方法：重置装甲板所有信息为默认值
    def clear(self):
        self.rotationScore = 0
        self.sizeScore = 0
        self.distScore = 0
        self.finalScore = 0
        self.vertex = [(0.0, 0.0)] * 4
        self.type = UNKNOWN_ARMOR


# ---------------------- 装甲板检测核心类（实现从图像到装甲板检测的完整流程） ----------------------
class ArmorDetector:
    def __init__(self):
        self._enemy_color = BLUE        # 敌方颜色（默认蓝色）
        self._self_color = RED          # 己方颜色（默认红色）
        self._roi = None                # 感兴趣区域（ROI）：减少计算量，格式为(x, y, w, h)
        self._src_img = None            # 原始输入图像
        self._roi_img = None            # ROI区域的图像
        self._gray_img = None           # 分色后的灰度图（突出敌方灯条）
        self._armors = []               # 检测到的装甲板列表（存储ArmorDescriptor对象）
        self._debug_img = None          # 调试图像（绘制轮廓、灯条、装甲板，便于调试）
        self._param = ArmorParam()      # 检测参数配置（ArmorParam对象）

    # 方法：初始化己方颜色，自动设置敌方颜色（己方红→敌方蓝，己方蓝→敌方红）
    def init(self, self_color: int):
        if self_color == RED:
            self._enemy_color = BLUE
        else:
            self._enemy_color = RED
        self._self_color = self_color

    # 方法：加载输入图像，并设置ROI区域（去除图像边缘噪声）
    def load_img(self, img: np.ndarray):
        self._src_img = img.copy()  # 保存原始图像
        height, width = self._src_img.shape[:2]  # 获取图像尺寸（高、宽）
        # 设置ROI：距离边缘50像素，避免边缘噪声（不可固定，需根据相机视野调整）
        self._roi = (50, 50, width - 100, height - 100)
        x, y, w, h = self._roi  # ROI的x坐标、y坐标、宽度、高度
        self._roi_img = self._src_img[y:y + h, x:x + w].copy()  # 提取ROI图像

    # 方法：核心检测流程，返回检测结果（0=成功，-1=失败）
    def detect(self) -> int:
        # 1. 分色处理：突出敌方灯条（红色灯条用R-B，蓝色灯条用B-R）
        self._gray_img = self.separate_colors()

        # 2. 亮度二值化：将灯条区域转为白色（255），背景转为黑色（0）
        _, bin_bright_img = cv2.threshold(
            self._gray_img,
            self._param.brightness_threshold,  # 亮度阈值（来自参数配置）
            255,                                # 最大值（超过阈值的像素设为255）
            cv2.THRESH_BINARY                   # 二值化类型（超过阈值取最大值，否则取0）
        )

        # 3. 膨胀操作：扩大灯条区域，填补灯条内部小孔
        element = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))  # 椭圆形结构元素（3×3）
        bin_bright_img = cv2.dilate(bin_bright_img, element)  # 执行膨胀

        # 4. 轮廓检测：找到二值化图像中的所有轮廓（灯条候选区域）
        contours, _ = cv2.findContours(
            bin_bright_img.copy(),
            cv2.RETR_EXTERNAL,  # 只检测最外层轮廓
            cv2.CHAIN_APPROX_SIMPLE  # 简化轮廓（保留关键顶点）
        )

        # 初始化调试图像（在ROI图像上绘制调试信息）
        self._debug_img = self._roi_img.copy()
        cv2.drawContours(self._debug_img, contours, -1, (0, 0, 255), 1)  # 绘制所有轮廓（红色，线宽1）

        # 5. 过滤轮廓：筛选出有效灯条
        light_infos = []  # 存储有效灯条（LightDescriptor对象）
        self.filter_contours(contours, light_infos)
        if not light_infos:  # 无有效灯条，返回失败
            return -1

        # 6. 绘制灯条：在调试图像上绘制有效灯条（黄色）
        self.draw_light_info(light_infos)

        # 7. 匹配装甲板：将灯条两两配对，组成装甲板
        self._armors = self.match_armor(light_infos)
        if not self._armors:  # 无匹配的装甲板，返回失败
            return -1

        # 8. 绘制装甲板：在调试图像上绘制装甲板（绿色边框+类型文字）
        for armor in self._armors:
            points = np.array(armor.vertex, np.int32)  # 转换顶点为整数（绘图要求）
            points = points.reshape((-1, 1, 2))  # 调整形状为OpenCV绘图格式
            # 绘制装甲板边框（绿色，线宽2，闭合多边形）
            cv2.polylines(self._debug_img, [points], True, (0, 255, 0), 2)
            # 确定装甲板类型文字
            armor_type = "Big Armor" if armor.type == BIG_ARMOR else "Small Armor"
            # 绘制类型文字（黄色，字体大小0.5，线宽2）
            cv2.putText(self._debug_img, armor_type,
                        (int(points[0][0][0]), int(points[0][0][1]) - 10),  # 文字位置（装甲板左上顶点上方10像素）
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)

        # 检测成功，返回0
        return 0

    # 方法：分色处理，根据敌方颜色突出灯条（红色用R-B，蓝色用B-R）
    def separate_colors(self) -> np.ndarray:
        channels = cv2.split(self._roi_img)  # 拆分RGB通道（channels[0]=B，channels[1]=G，channels[2]=R）
        if self._enemy_color == RED:
            # 敌方为红色：用R通道减去B通道，突出红色区域
            gray_img = cv2.subtract(channels[2], channels[0])
        else:
            # 敌方为蓝色：用B通道减去R通道，突出蓝色区域
            gray_img = cv2.subtract(channels[0], channels[2])
        return gray_img

    # 方法：过滤轮廓，筛选出符合灯条特征的有效轮廓
    def filter_contours(self, contours: List[np.ndarray], light_infos: List[LightDescriptor]):
        for contour in contours:  # 遍历每个轮廓
            # 1. 过滤面积过小的轮廓（小于灯条最小面积）
            contour_area = cv2.contourArea(contour)
            if contour_area < self._param.light_min_area:
                continue

            # 2. 过滤顶点数过少的轮廓（小于5个顶点，无法拟合椭圆）
            if len(contour) < 5:
                continue

            # 3. 拟合椭圆（得到灯条的旋转矩形信息）
            light_rot_rect = cv2.fitEllipse(contour)  # 格式：(中心, (宽, 长), 角度)
            light_rec = [list(light_rot_rect[0]), list(light_rot_rect[1]), light_rot_rect[2]]  # 转为列表便于修改

            # 4. 调整旋转矩形的角度和宽高（确保长度>宽度，角度在-45°~45°之间）
            self.adjust_rec(light_rec)

            # 5. 提取调整后的宽高
            width, height = light_rec[1]

            # 6. 过滤宽高比过大的轮廓（灯条应为细长型，宽高比<最大阈值）
            # 7. 过滤实心度过低的轮廓（灯条为实心，轮廓面积/矩形面积>最小实心度）
            if (width / height > self._param.light_max_ratio or
                    contour_area / (width * height) < self._param.light_contour_min_solidity):
                continue

            # 8. 扩展灯条尺寸（根据扩展比例扩大，避免漏检装甲板区域）
            light_rec[1] = (
                width * self._param.light_color_detect_extend_ratio,
                height * self._param.light_color_detect_extend_ratio
            )

            # 9. 转换为元组格式，创建灯条描述对象，加入有效灯条列表
            adjusted_rot_rect = (tuple(light_rec[0]), tuple(light_rec[1]), light_rec[2])
            light_infos.append(LightDescriptor(adjusted_rot_rect))

    # 方法：在调试图像上绘制有效灯条（黄色边框）
    def draw_light_info(self, light_infos: List[LightDescriptor]):
        for light_info in light_infos:
            rot_rect = light_info.rec()  # 获取灯条的旋转矩形信息
            # 计算旋转矩形的四个顶点
            points = cv2.boxPoints(rot_rect).astype(np.int32)  # 转为整数（绘图要求）
            points = points.reshape((-1, 1, 2))  # 调整为OpenCV绘图格式
            # 绘制灯条边框（黄色，线宽2，闭合多边形）
            cv2.polylines(self._debug_img, [points], True, (0, 255, 255), 2)

    # 方法：灯条配对，组成装甲板（筛选符合装甲板特征的灯条对）
    def match_armor(self, light_infos: List[LightDescriptor]) -> List[ArmorDescriptor]:
        armors = []  # 存储匹配成功的装甲板
        # 按灯条中心x坐标排序（确保左灯条在右灯条左侧，避免重复配对）
        light_infos.sort(key=lambda x: x.center[0])

        # 双重循环：遍历所有灯条对（i为左灯条，j为右灯条，j>i）
        for i in range(len(light_infos)):
            for j in range(i + 1, len(light_infos)):
                left_light = light_infos[i]  # 左灯条
                right_light = light_infos[j]  # 右灯条

                # 1. 过滤角度差过大的灯条对（两侧灯条角度应接近）
                angle_diff = abs(left_light.angle - right_light.angle)
                if angle_diff > self._param.light_max_angle_diff_:
                    continue

                # 2. 过滤长度差过大的灯条对（两侧灯条长度应接近）
                max_len = max(left_light.length, right_light.length)
                len_diff_ratio = abs(left_light.length - right_light.length) / max_len
                if len_diff_ratio > self._param.light_max_height_diff_ratio_:
                    continue

                # 3. 计算灯条中心间距、平均长度、y轴偏差、x轴间距
                dis = math.hypot(  # 欧氏距离：两灯条中心间距
                    left_light.center[0] - right_light.center[0],
                    left_light.center[1] - right_light.center[1]
                )
                mean_len = (left_light.length + right_light.length) / 2  # 两灯条平均长度
                y_diff = abs(left_light.center[1] - right_light.center[1])  # 两灯条y轴偏差
                y_diff_ratio = y_diff / mean_len  # y轴偏差比例
                x_diff = abs(left_light.center[0] - right_light.center[0])  # 两灯条x轴间距
                x_diff_ratio = x_diff / mean_len  # x轴间距比例
                ratio = dis / mean_len  # 两灯条间距/平均长度（用于判定装甲板类型）

                # 4. 过滤不符合间距/偏差要求的灯条对
                if (y_diff_ratio > self._param.light_max_y_diff_ratio_ or  # y轴偏差过大
                        x_diff_ratio < self._param.light_min_x_diff_ratio_ or  # x轴间距过小
                        ratio < self._param.armor_min_aspect_ratio_ or  # 装甲板宽高比过小
                        ratio > self._param.armor_max_aspect_ratio_):  # 装甲板宽高比过大
                    continue

                # 5. 判定装甲板类型（大/小）
                armor_type = BIG_ARMOR if ratio > self._param.armor_big_armor_ratio else SMALL_ARMOR

                # 6. 计算旋转评分（偏差越小，评分越高，为负值，绝对值越小越好）
                if armor_type == BIG_ARMOR:
                    # 大装甲板：计算比例偏差（实际比例-大装甲比例，取非负）
                    rati_off = max(self._param.armor_big_armor_ratio - ratio, 0)
                else:
                    # 小装甲板：计算比例偏差（实际比例-小装甲比例，取非负）
                    rati_off = max(self._param.armor_small_armor_ratio - ratio, 0)
                y_off = y_diff / mean_len  # y轴偏差比例
                rotation_score = -(rati_off ** 2 + y_off ** 2)  # 评分=-(比例偏差² + y轴偏差²)

                # 7. 创建装甲板描述对象，初始化信息，加入装甲板列表
                armor = ArmorDescriptor()
                armor.initialize(left_light, right_light, armor_type, self._gray_img, rotation_score, self._param)
                armors.append(armor)

                # 跳出j循环，避免左灯条与多个右灯条配对（取第一个匹配的右灯条）
                break

        return armors

    # 静态方法：调整旋转矩形的角度和宽高（确保长度>宽度，角度在-45°~45°）
    @staticmethod
    def adjust_rec(rot_rect: List[Any]):
        angle = rot_rect[2]  # 旋转角度
        width, height = rot_rect[1]  # 宽、长

        # 1. 调整角度：将角度归一到-90°~90°之间
        while angle >= 90.0:
            angle -= 180.0
        while angle < -90.0:
            angle += 180.0

        # 2. 调整宽高：若角度≥45°或<-45°，交换宽高并调整角度（确保长度>宽度）
        if angle >= 45.0:
            rot_rect[1] = (height, width)  # 交换宽高
            angle -= 90.0  # 角度减90°（归一到-45°~45°）
        elif angle < -45.0:
            rot_rect[1] = (height, width)  # 交换宽高
            angle += 90.0  # 角度加90°（归一到-45°~45°）

        # 3. 保存调整后的角度
        rot_rect[2] = angle


# ---------------------- 装甲板参数调试类（可视化调整检测参数，支持参数保存/加载） ----------------------
class ArmorParamTuner:
    # 构造方法：初始化调试器
    # 参数：detector=装甲板检测器对象，cam_index=相机索引（默认0，即默认相机）
    def __init__(self, detector: ArmorDetector, cam_index=0):
        self.detector = detector          # 装甲板检测器（用于修改参数和执行检测）
        self.cam_index = cam_index        # 相机索引
        self.cap = None                   # 相机捕获对象（OpenCV）
        self.window_name = "Armor Param Tuner"  # 调试窗口名称
        self.trackbar_names = {}          # 滑动条名称与参数名的映射（{滑动条名: 参数名}）
        self.param_save_path = "armor_params.json"  # 参数保存路径（JSON文件）
        # 可调参数列表：包含需动态调整的参数（新增可固定参数armor_big_armor_ratio便于微调）
        self.tunable_params = [
            "brightness_threshold", "light_min_area", "light_max_ratio",
            "light_contour_min_solidity", "light_max_angle_diff_",
            "light_max_height_diff_ratio_", "light_max_y_diff_ratio_", "light_min_x_diff_ratio_",
            "armor_big_armor_ratio", "armor_small_armor_ratio", "armor_max_aspect_ratio_"
        ]
        self.window_active = False        # 窗口激活状态（用于控制滑动条回调）

    # 方法：初始化相机（打开相机并设置分辨率）
    def _init_camera(self):
        self.cap = cv2.VideoCapture(self.cam_index)  # 打开相机
        if not self.cap.isOpened():  # 相机打开失败，抛出异常
            raise Exception(f"Failed to open camera (index: {self.cam_index})")
        # 设置相机分辨率为1280×720（平衡清晰度和性能）
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    # 方法：创建滑动条（用于调整可调参数，支持浮点型参数处理）
    def _create_trackbars(self):
        if not self.window_active:  # 窗口未激活，直接返回
            return

        # 滑动条配置：key=滑动条显示名称，value=(参数名, 最小值, 最大值, 默认值)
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
            ),
            # 新增：大装甲板比例滑动条（默认2.3，范围1.5~3.5，适配实际间距比）
            "Armor Big Ratio (Dis/Len)": (
                "armor_big_armor_ratio", 1.5, 3.5, self.detector._param.armor_big_armor_ratio
            ),
            # 小装甲板比例滑动条（默认2.0，范围1.0~2.5）
            "Armor Small Ratio (Dis/Len)": (
                "armor_small_armor_ratio", 1.0, 2.5, self.detector._param.armor_small_armor_ratio
            ),
            # 装甲板最大宽高比滑动条（默认5.0，范围3.0~8.0）
            "Armor Max Aspect Ratio": (
                "armor_max_aspect_ratio_", 3.0, 8.0, self.detector._param.armor_max_aspect_ratio_
            )
        }

        # 建立滑动条名称与参数名的映射（用于回调函数）
        self.trackbar_names = {name: attr for name, (attr, _, _, _) in params_to_tune.items()}

        # 遍历配置，创建滑动条
        for trackbar_name, (attr, min_val, max_val, default_val) in params_to_tune.items():
            # 处理浮点型参数：将值×100转为整数（OpenCV滑动条只支持整数）
            if isinstance(default_val, float) and max_val - min_val < 10:
                cv2.createTrackbar(
                    trackbar_name, self.window_name,
                    int(default_val * 100),  # 默认值（×100）
                    int(max_val * 100),       # 最大值（×100）
                    self._on_trackbar         # 滑动条回调函数（参数变化时触发）
                )
                cv2.setTrackbarMin(trackbar_name, self.window_name, int(min_val * 100))  # 设置最小值（×100）
            # 处理整型参数：直接使用原始值
            else:
                cv2.createTrackbar(
                    trackbar_name, self.window_name,
                    int(default_val),  # 默认值
                    int(max_val),       # 最大值
                    self._on_trackbar   # 回调函数
                )
                cv2.setTrackbarMin(trackbar_name, self.window_name, int(min_val))  # 设置最小值

        # 同步参数到滑动条（确保滑动条初始位置与当前参数一致）
        self._update_trackbars_from_params()

    # 方法：滑动条回调函数（参数变化时，更新检测器的对应参数）
    def _on_trackbar(self, val):
        if not self.window_active:  # 窗口未激活，直接返回
            return

        # 找到当前变化的滑动条名称
        trackbar_name = None
        for name, attr in self.trackbar_names.items():
            try:
                # 尝试获取滑动条当前值（存在则为当前变化的滑动条）
                cv2.getTrackbarPos(name, self.window_name)
                trackbar_name = name
                break
            except:
                continue
        if trackbar_name is None:  # 未找到滑动条，返回
            return

        # 获取滑动条对应的参数名
        attr = self.trackbar_names[trackbar_name]
        try:
            # 获取滑动条当前值
            current_val = cv2.getTrackbarPos(trackbar_name, self.window_name)
            # 获取参数的默认类型（判断是否为浮点型）
            param_default = getattr(self.detector._param, attr)

            # 处理浮点型参数：将滑动条值÷100还原为原始浮点值
            if isinstance(param_default, float) and (
                    attr in ["light_max_ratio", "light_contour_min_solidity",
                             "light_max_height_diff_ratio_", "light_max_y_diff_ratio_", "light_min_x_diff_ratio_",
                             "armor_big_armor_ratio", "armor_small_armor_ratio", "armor_max_aspect_ratio_"]
            ):
                setattr(self.detector._param, attr, current_val / 100.0)
            # 处理整型参数：直接赋值
            else:
                setattr(self.detector._param, attr, current_val)
        except Exception as e:
            # 打印参数更新错误信息
            print(f"Error updating trackbar {trackbar_name}: {e}")

    # 方法：同步检测器参数到滑动条（确保滑动条位置与参数一致）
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
                                 "light_max_height_diff_ratio_", "light_max_y_diff_ratio_", "light_min_x_diff_ratio_",
                                 "armor_big_armor_ratio", "armor_small_armor_ratio", "armor_max_aspect_ratio_"]
                ):
                    cv2.setTrackbarPos(trackbar_name, self.window_name, int(param_val * 100))
                # 处理整型参数：直接更新滑动条位置
                else:
                    cv2.setTrackbarPos(trackbar_name, self.window_name, int(param_val))
            except Exception as e:
                # 打印滑动条更新错误信息
                print(f"Error setting trackbar {trackbar_name}: {e}")

    # 方法：保存当前参数到JSON文件
    def _save_params(self):
        try:
            param_dict = {}  # 存储参数的字典（{参数名: 参数值}）
            # 遍历可调参数列表，获取当前值
            for param_name in self.tunable_params:
                param_dict[param_name] = getattr(self.detector._param, param_name)
            # 写入JSON文件（缩进4空格，便于阅读）
            with open(self.param_save_path, "w", encoding="utf-8") as f:
                json.dump(param_dict, f, indent=4)
            # 打印保存成功信息（包含绝对路径）
            print(f"✅ 参数已保存到: {os.path.abspath(self.param_save_path)}")
        except Exception as e:
            # 打印保存失败信息
            print(f"❌ 保存参数失败: {str(e)}")

    # 方法：从JSON文件加载历史参数（若文件存在）
    def _load_params(self):
        if not os.path.exists(self.param_save_path):  # 文件不存在，使用默认参数
            print(f"ℹ️ 未找到历史参数文件，使用默认参数")
            return
        try:
            # 读取JSON文件
            with open(self.param_save_path, "r", encoding="utf-8") as f:
                param_dict = json.load(f)
            # 遍历参数字典，更新检测器参数
            for param_name, param_val in param_dict.items():
                if param_name in self.tunable_params:  # 只更新可调参数列表中的参数
                    setattr(self.detector._param, param_name, param_val)
            # 打印加载成功信息（包含绝对路径）
            print(f"✅ 已加载历史参数: {os.path.abspath(self.param_save_path)}")
        except Exception as e:
            # 打印加载失败信息，使用默认参数
            print(f"❌ 加载参数失败，使用默认参数: {str(e)}")

    # 方法：绘制双屏图像（左侧原图，右侧检测结果）
    def _draw_dual_screen(self, orig_frame, detection_frame):
        # 调整图像尺寸为640×720（双屏总尺寸1280×720）
        orig_frame = cv2.resize(orig_frame, (640, 720))
        detection_frame = cv2.resize(detection_frame, (640, 720))

        # 在原图上绘制标题（白色文字，字体大小0.8，线宽2）
        cv2.putText(orig_frame, "Original Frame", (220, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        # 在检测图上绘制标题（绿色文字，字体大小0.8，线宽2）
        cv2.putText(detection_frame, "Detection Result", (180, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        # 在原图底部绘制参数保存路径（黄色文字，字体大小0.5，线宽1）
        cv2.putText(orig_frame, f"Param Save: {os.path.basename(self.param_save_path)}", (10, 700),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)

        # 水平拼接两图，返回双屏图像
        return np.hstack((orig_frame, detection_frame))

    # 方法：调试主流程（加载参数→初始化相机→创建窗口→实时检测→响应按键）
    def run(self):
        try:
            # 1. 加载历史参数（若存在）
            self._load_params()
            # 2. 初始化相机
            self._init_camera()
            # 3. 激活窗口状态
            self.window_active = True
            # 4. 创建调试窗口（支持调整大小）
            cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(self.window_name, 1280, 720)  # 设置窗口尺寸为1280×720
            # 5. 创建滑动条
            self._create_trackbars()

            # 打印调试器启动信息
            print("=" * 60)
            print("Armor Param Tuner Started")
            print("Operation Tips:")
            print("1. Drag trackbars to adjust parameters (real-time effect)")
            print("2. Left: Original Frame | Right: Detection Result")
            print("3. Close window / Press 'q'/ESC to SAVE params and quit")
            print(f"4. Params saved to: {os.path.abspath(self.param_save_path)}")
            print("=" * 60)

            # 6. 实时检测循环
            while True:
                # 检查窗口是否关闭（关闭则退出循环）
                if not self.window_active or cv2.getWindowProperty(self.window_name, cv2.WND_PROP_VISIBLE) < 1:
                    break

                # 读取相机帧（ret=是否成功，frame=帧图像）
                ret, frame = self.cap.read()
                if not ret:  # 读取失败，打印信息并退出
                    print("Failed to get camera frame, exiting...")
                    break

                # 水平翻转图像（模拟镜像效果，便于调试时操作）
                frame_orig = cv2.flip(frame, 1)
                # 复制原图用于绘制检测结果
                frame_detect = frame_orig.copy()

                # 7. 执行装甲板检测（加载图像→检测）
                self.detector.load_img(frame_detect)
                self.detector.detect()

                # 8. 将检测结果（调试图像）叠加到检测图的ROI区域
                if self.detector._debug_img is not None:
                    x, y, w, h = self.detector._roi
                    frame_detect[y:y + h, x:x + w] = self.detector._debug_img

                # 9. 绘制双屏图像（原图+检测结果）
                dual_screen = self._draw_dual_screen(frame_orig, frame_detect)
                # 显示双屏图像
                cv2.imshow(self.window_name, dual_screen)

                # 10. 响应按键（q键或ESC键退出）
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q') or key == 27:
                    break

        except Exception as e:
            # 打印调试器运行错误信息
            print(f"Error in tuner: {str(e)}")

        finally:
            # 11. 资源释放与参数保存
            self.window_active = False  # 关闭窗口激活状态
            self._save_params()  # 保存当前参数
            if self.cap is not None:  # 释放相机资源
                self.cap.release()
            cv2.destroyAllWindows()  # 关闭所有OpenCV窗口
            # 打印退出信息
            print("\nTuner exited, resources released")


# ---------------------- 程序启动入口（无修改） ----------------------
if __name__ == "__main__":
    # 1. 创建装甲板检测器对象
    detector = ArmorDetector()
    # 2. 初始化己方颜色为红色（敌方自动设为蓝色）
    detector.init(RED)
    # 3. 创建参数调试器对象（使用默认相机索引0）
    tuner = ArmorParamTuner(detector, cam_index=0)
    # 4. 运行调试器主流程
    tuner.run()