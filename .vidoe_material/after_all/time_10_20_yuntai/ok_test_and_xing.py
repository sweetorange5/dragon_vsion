# 导入第三方库：明确各库在代码中的核心用途，避免功能混淆
import cv2  # OpenCV核心库：负责视频读取、图像预处理（模糊/二值化）、轮廓检测、绘图等核心操作
import numpy as np  # 数值计算库：处理图像像素矩阵（如数组转换、透视变换矩阵计算）
import math  # 数学工具库：用于欧氏距离计算、指数函数（如装甲板尺寸得分计算）
from typing import List, Tuple, Optional, Dict, Any  # 类型提示库：明确函数参数/返回值类型，提升代码可读性与类型检查
import os  # 操作系统库：处理文件路径（如获取视频文件名、判断文件存在性，本代码中辅助视频路径相关操作）
# 新增：计数器功能依赖的库
from collections import Counter  # 用于计算众数
import time  # 用于计时

# ---------------------- 核心常量定义：统一数值标识，避免硬编码导致的维护困难 ----------------------
# 颜色类型常量：用于标记装甲板/灯条的颜色，取值固定便于逻辑判断
RED = 1  # 红色标识：代表红色装甲板或红色灯条
BLUE = 0  # 蓝色标识：代表蓝色装甲板或蓝色灯条

# 装甲板类型常量：用于区分装甲板尺寸，适配不同场景的检测需求
BIG_ARMOR = 1  # 大型装甲板标识：如机器人车身侧面的长条形装甲板
SMALL_ARMOR = 0  # 小型装甲板标识：如机器人炮塔的正方形装甲板
UNKNOWN_ARMOR = -1  # 未知装甲板标识：初始化时的默认类型，未完成判定前的临时状态


class LightDescriptor:
    """
    灯条描述符类：专门封装单个装甲板灯条（左右两侧发光条）的几何特征
    核心作用：将灯条的关键信息（尺寸、位置、角度）结构化存储，为后续装甲板配对提供统一数据格式
    """

    def __init__(self):
        """默认构造函数：初始化灯条所有属性为默认值（0或空），用于临时创建对象后动态赋值"""
        self.width = 0.0  # 灯条宽度（短边长度），单位：像素（灯条为长条状，宽度 < 长度）
        self.length = 0.0  # 灯条长度（长边长度），单位：像素
        self.center = (0.0, 0.0)  # 灯条中心坐标，格式：(x轴坐标, y轴坐标)，对应图像坐标系（左上角为原点）
        self.angle = 0.0  # 灯条旋转角度：与图像水平方向的夹角，范围已通过adjust_rec统一为 [-45°, 45°]
        self.area = 0.0  # 灯条近似面积：宽度 × 长度（简化计算，非精确轮廓面积），单位：像素²

    def __init__(self, light: Tuple[Tuple[float, float], Tuple[float, float], float]):
        """
        带参构造函数：通过旋转矩形数据直接初始化灯条属性（OpenCV常用数据格式）
        Args:
            light: 灯条的旋转矩形数据，格式为 (中心坐标, 尺寸, 角度)
                  - 中心坐标：(x, y)，灯条中心点的像素坐标
                  - 尺寸：(width, length)，灯条的宽（短边）和长（长边），单位：像素
                  - 角度：灯条与水平方向的夹角，单位：度
        """
        self.width = light[1][0]  # 从旋转矩形的"尺寸"元组中提取宽度（短边）
        self.length = light[1][1]  # 从旋转矩形的"尺寸"元组中提取长度（长边）
        self.center = light[0]  # 从旋转矩形中提取中心坐标
        self.angle = light[2]  # 从旋转矩形中提取旋转角度
        self.area = self.width * self.length  # 计算灯条近似面积（宽×长）

    def rec(self) -> Tuple[Tuple[float, float], Tuple[float, float], float]:
        """
        格式转换方法：将灯条属性打包为OpenCV兼容的旋转矩形格式
        核心作用：为后续绘图（如cv2.boxPoints计算顶点、cv2.polylines绘制轮廓）提供标准输入
        Returns:
            旋转矩形元组，格式与__init__的light参数一致：( (x, y), (width, length), angle )
        """
        return (self.center, (self.width, self.length), self.angle)


class ArmorParam:
    """
    装甲板检测参数配置类：集中管理所有检测相关的阈值与比例参数
    核心作用：统一参数入口，避免参数散落在代码各处导致的维护困难，便于后续调参优化
    """

    def __init__(self):
        # ---------------------- 1. 颜色与亮度阈值：控制灯条初步提取（区分目标灯条与背景）
        self.brightness_threshold = 90  # 亮度阈值：灰度图中像素值 > 此值时视为"亮区"（可能是灯条）
        self.color_threshold = 40  # 颜色阈值：颜色通道差值（如R-B）需 > 此值，过滤同亮度非目标颜色区域（如白色杂光）
        self.light_color_detect_extend_ratio = 1.1  # 灯条检测区域扩展比例：扩大灯条范围，避免漏检灯条边缘像素

        # ---------------------- 2. 灯条筛选阈值：排除不符合灯条特征的噪声轮廓
        self.light_min_area = 100.0  # 灯条最小面积：轮廓面积 < 此值（像素²）时，视为小噪声（如灰尘、杂光），直接过滤
        self.light_max_angle = 45.0  # 灯条最大角度：旋转角度 > 此值（度）时，不符合灯条"长条状"特征，过滤
        self.light_min_size = 5.0  # 灯条最小尺寸：宽/长比 < 此值时，视为过细轮廓（如发丝），过滤
        self.light_contour_min_solidity = 0.5  # 灯条轮廓紧凑度：轮廓面积/外接矩形面积 < 此值时，为不规则轮廓（如空洞多），过滤
        self.light_max_ratio = 0.25  # 灯条最大宽长比：宽度/长度 > 此值（如0.25即长<4倍宽）时，非长条状，过滤

        # ---------------------- 3. 灯光配对阈值：确保配对的是同一装甲板的左右灯条
        self.light_max_angle_diff_ = 7.0  # 左右灯条最大角度差：角度差 > 此值（度）时，视为不对称，不配对
        self.light_max_height_diff_ratio_ = 0.2  # 左右灯条长度差比例：|长1-长2|/max(长1,长2) > 此值时，尺寸不匹配，不配对
        self.light_max_y_diff_ratio_ = 1  # 左右灯条Y轴偏差比例：|y1-y2|/两灯平均长度 > 此值时，垂直方向不对齐，不配对
        self.light_min_x_diff_ratio_ = 1.5  # 左右灯条X轴间距比例：|x1-x2|/两灯平均长度 < 此值时，水平间距过小，不配对

        # ---------------------- 4. 装甲板类型判定阈值：区分大型/小型装甲板，过滤无效配对
        self.armor_big_armor_ratio = 3.2  # 大型装甲板判定比例：两灯中心距离/两灯平均长度 > 此值时，判定为大型装甲板
        self.armor_small_armor_ratio = 2.0  # 小型装甲板判定比例：两灯中心距离/两灯平均长度 < 此值时，判定为小型装甲板
        self.armor_min_aspect_ratio_ = 2.0  # 装甲板最小宽高比：比值 < 此值时，不符合装甲板宽长特征，过滤
        self.armor_max_aspect_ratio_ = 2.9  # 装甲板最大宽高比：比值 > 此值时，两灯间距过大，过滤

        # ---------------------- 5. 辅助参数：用于得分计算、跟踪等扩展功能
        self.sight_offset_normalized_base = 200.0  # 视野偏移归一化基准：将像素偏移转为统一比例（如瞄准偏差计算）
        self.area_normalized_base = 1000.0  # 面积归一化基准：计算装甲板尺寸得分时，统一不同大小装甲板的得分尺度
        self.max_track_num = 3000  # 最大跟踪数量：多装甲板跟踪时限制目标数量，避免内存溢出


class KalmanTracker:
    """卡尔曼滤波跟踪器：新增id属性，绑定装甲板唯一标识"""

    def __init__(self, init_x, init_y, tracker_id):
        self.kalman = cv2.KalmanFilter(4, 2)  # 状态维度(x,y,vx,vy)，观测维度(x,y)
        self.kalman.transitionMatrix = np.array([
            [1, 0, 1, 0],
            [0, 1, 0, 1],
            [0, 0, 1, 0],
            [0, 0, 0, 1]
        ], dtype=np.float32)
        self.kalman.measurementMatrix = np.array([
            [1, 0, 0, 0],
            [0, 1, 0, 0]
        ], dtype=np.float32)
        self.kalman.processNoiseCov = 1e-4 * np.eye(4, dtype=np.float32)
        self.kalman.measurementNoiseCov = 1e-2 * np.eye(2, dtype=np.float32)
        self.kalman.statePost = np.array([[init_x], [init_y], [0], [0]], dtype=np.float32)
        self.id = tracker_id  # 新增：跟踪器ID（与装甲板ID绑定）
        self.missed_count = 0  # 连续未匹配计数（用于生命周期管理）

    def predict(self):
        pred_state = self.kalman.predict()
        return int(pred_state[0][0]), int(pred_state[1][0])

    def update(self, meas_x, meas_y):
        measurement = np.array([[meas_x], [meas_y]], dtype=np.float32)
        self.kalman.correct(measurement)
        corrected_state = self.kalman.statePost
        return int(corrected_state[0][0]), int(corrected_state[1][0])


class ArmorDescriptor:
    """
    装甲板描述符类：封装单个装甲板的完整信息（几何、得分、图像、颜色）
    核心新增：添加`color`属性，标记装甲板颜色（RED/BLUE）
    """

    def __init__(self):
        """默认构造函数：初始化所有属性为默认值，用于临时创建对象后动态赋值"""
        self.lightPairs = [None, None]  # 左右灯条配对：存储两个灯条的旋转矩形（[0]=左灯，[1]=右灯）
        self.sizeScore = 0.0  # 尺寸得分：基于装甲板面积的得分（面积越大，得分越高，优先级越高）
        self.distScore = 0.0  # 距离得分：预留参数（用于基于距离的优先级排序，暂未实际使用）
        self.rotationScore = 0.0  # 旋转得分：基于灯条配对偏差的得分（偏差越小，得分越高，越接近标准装甲板）
        self.finalScore = 0.0  # 最终得分：综合尺寸、旋转等得分（暂未使用，可用于多装甲板选最优目标）
        self.vertex = [(0.0, 0.0)] * 4  # 装甲板四个顶点：按顺时针顺序（上左、上右、下右、下左），单位：像素
        self.frontImg = None  # 装甲板正视图：通过透视变换得到的正立矩形图像（用于后续数字识别）
        self.type = UNKNOWN_ARMOR  # 装甲板类型：初始为未知（UNKNOWN_ARMOR）
        self.color = -1  # 新增：装甲板颜色（RED=1，BLUE=0，-1=未知）
        self.id = ""  # 新增：装甲板唯一ID

    def initialize(self, l_light: LightDescriptor, r_light: LightDescriptor, armor_type: int,
                   gray_img: np.ndarray, rotation_score: float, param: ArmorParam, color: int):
        """
        装甲板初始化核心方法：新增`color`参数，记录装甲板颜色
        Args:
            color: 装甲板颜色（RED=1 或 BLUE=0）
        """
        # 1. 存储左右灯条的旋转矩形
        self.lightPairs[0] = l_light.rec()
        self.lightPairs[1] = r_light.rec()

        # 2. 扩展灯条区域：垂直方向扩展2倍，确保覆盖装甲板主体
        ex_l_size = (int(self.lightPairs[0][1][0]), int(self.lightPairs[0][1][1]))
        ex_r_size = (int(self.lightPairs[1][1][0]), int(self.lightPairs[1][1][1]))
        ex_l_light = (self.lightPairs[0][0], ex_l_size, self.lightPairs[0][2])
        ex_r_light = (self.lightPairs[1][0], ex_r_size, self.lightPairs[1][2])

        # 3. 计算装甲板四个顶点
        pts_l = self.get_rotated_rect_points(ex_l_light)
        pts_r = self.get_rotated_rect_points(ex_r_light)
        upper_l = pts_l[2]
        lower_l = pts_l[3]
        upper_r = pts_r[1]
        lower_r = pts_r[0]
        self.vertex = [upper_l, upper_r, lower_r, lower_l]

        # 4. 存储装甲板类型、旋转得分、颜色（新增颜色赋值）
        self.type = armor_type
        self.rotationScore = rotation_score
        self.color = color  # 标记装甲板颜色

        # 5. 提取装甲板正视图
        self.get_front_img(gray_img)

        # 6. 计算尺寸得分
        armor_area = cv2.contourArea(np.array(self.vertex))
        normalized_area = armor_area / param.area_normalized_base
        self.sizeScore = math.exp(normalized_area)

        # 7. 生成唯一ID：颜色+中心位置哈希（确保同一装甲板在不同帧ID一致）
        center_x = np.mean([v[0] for v in self.vertex])
        center_y = np.mean([v[1] for v in self.vertex])
        self.id = f"{color}_{int(center_x)}_{int(center_y)}"  # 格式：颜色_中心x_中心y

    @staticmethod
    def get_rotated_rect_points(rot_rect: Tuple[Tuple[float, float], Tuple[float, float], float]) -> List[
        Tuple[float, float]]:
        """计算旋转矩形的四个顶点坐标"""
        box = cv2.boxPoints(rot_rect)
        return [(p[0], p[1]) for p in box]

    def get_front_img(self, gray_img: np.ndarray):
        """提取装甲板正视图"""
        tl, tr, br, bl = self.vertex
        if self.type == BIG_ARMOR:
            width, height = 92, 50
        else:
            width, height = 50, 50
        src = np.float32([tl, tr, br, bl])
        dst = np.float32([[0, 0], [width, 0], [width, height], [0, height]])
        persp_mat = cv2.getPerspectiveTransform(src, dst)
        self.frontImg = cv2.warpPerspective(gray_img, persp_mat, (width, height))

    def clear(self):
        """重置装甲板属性"""
        self.rotationScore = 0
        self.sizeScore = 0
        self.distScore = 0
        self.finalScore = 0
        self.vertex = [(0.0, 0.0)] * 4
        self.type = UNKNOWN_ARMOR
        self.color = -1  # 重置颜色


class ArmorDetector:
    """
    装甲板检测器类：新增`detect_by_color`方法（按指定颜色检测）和`detect_all_colors`方法（同时检测红、蓝）
    原有单颜色检测逻辑完全不变，仅新增结果合并流程
    """

    def __init__(self):
        """默认构造函数：初始化检测器的核心属性"""
        self._src_img = None  # 原始输入图像
        self._roi = None  # 感兴趣区域（ROI）
        self._roi_img = None  # ROI区域图像
        self._param = ArmorParam()  # 检测参数配置
        self._debug_img = None  # 调试图像（用于绘制所有颜色的检测结果）
        self._all_armors = []  # 新增：存储所有颜色的装甲板结果

    def load_img(self, img: np.ndarray):
        """加载图像并设置感兴趣区域（ROI）"""
        self._src_img = img.copy()
        height, width = self._src_img.shape[:2]
        self._roi = (50, 50, width - 100, height - 100)  # 边缘偏移50像素，排除噪声
        x, y, w, h = self._roi
        self._roi_img = self._src_img[y:y + h, x:x + w].copy()
        self._debug_img = self._roi_img.copy()  # 初始化调试图，后续叠加所有颜色结果

    def separate_color_by_type(self, color: int) -> np.ndarray:
        """
        新增：按指定颜色分离通道（替代原有`separate_colors`）
        Args:
            color: 目标颜色（RED=1 或 BLUE=0）
        Returns:
            单通道灰度图：仅保留目标颜色的灯条信息
        """
        channels = cv2.split(self._roi_img)
        if color == RED:
            # 红色：R通道（索引2）- B通道（索引0），突出红色区域
            return cv2.subtract(channels[2], channels[0])
        else:
            # 蓝色：B通道（索引0）- R通道（索引2），突出蓝色区域
            return cv2.subtract(channels[0], channels[2])

    def preprocess(self, gray_img: np.ndarray, color: int) -> np.ndarray:  # 新增color参数
        """
        提取：原有检测中的预处理逻辑（高斯模糊→二值化→形态学操作），复用给两种颜色
        新增：红色装甲板额外多一次腐蚀，解决灯条过宽问题
        Args:
            gray_img: 颜色分离后的灰度图
            color: 当前处理的颜色（RED=1 或 BLUE=0）
        Returns:
            优化后的二值图：仅保留目标颜色的灯条轮廓
        """
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 7))
        # 1. 高斯模糊：降噪
        gray_img = cv2.GaussianBlur(gray_img, (5, 5), 0)
        # 2. 亮度二值化：保留亮区
        _, bin_img = cv2.threshold(gray_img, self._param.brightness_threshold, 255, cv2.THRESH_BINARY)

        if color == RED:
            close_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 5))  # 创建5×5椭圆结构核
            bin_bright_img = cv2.morphologyEx(bin_img, cv2.MORPH_CLOSE, close_kernel, iterations=10)
            # 4.2 开运算（先腐蚀后膨胀）：去除图像中的小噪声点（矩形核适合去除细小的点状噪声）
            open_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 4))  # 创建3×3矩形结构核
            bin_bright_img = cv2.morphologyEx(bin_bright_img, cv2.MORPH_OPEN, open_kernel, iterations=1)

            # 5. 轮廓填充：处理闭运算未填充的较大空洞（确保灯条轮廓为实心，避免后续轮廓检测误判）
            contours, _ = cv2.findContours(bin_bright_img.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for cnt in contours:
                # 填充轮廓内部：thickness=-1表示填充整个轮廓区域（非仅绘制边缘）
                cv2.drawContours(bin_bright_img, [cnt], -1, 255, thickness=cv2.FILLED)

            # 6. 腐蚀操作：细化灯条轮廓，去除边缘的毛刺与细小凸起（避免后续轮廓拟合出现不规则形状）
            bin_bright_img = cv2.dilate(bin_bright_img, close_kernel, iterations=1)
            bin_bright_img = cv2.erode(bin_bright_img, close_kernel, iterations=5)

        elif color == BLUE:
            close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))  # 椭圆核更适合填充不规则空洞
            bin_bright_img = cv2.morphologyEx(bin_img, cv2.MORPH_CLOSE, close_kernel, iterations=5)

            # 4. 去除小噪声（开运算）
            open_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
            bin_bright_img = cv2.morphologyEx(bin_bright_img, cv2.MORPH_OPEN, open_kernel, iterations=1)

            # 5. 轮廓填充：处理较大空洞（针对闭运算未填充的区域）
            # 找到所有轮廓
            contours, _ = cv2.findContours(bin_bright_img.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            # 遍历轮廓并填充内部空洞
            for cnt in contours:
                # 填充轮廓内部（使用-1表示填充整个轮廓）
                cv2.drawContours(bin_bright_img, [cnt], -1, 255, thickness=cv2.FILLED)

            bin_bright_img = cv2.erode(bin_bright_img, close_kernel, iterations=1)

        return bin_bright_img

    def filter_contours(self, bin_img: np.ndarray) -> List[LightDescriptor]:
        """
        复用：原有灯条筛选逻辑，从二值图中筛选有效灯条
        Returns:
            有效灯条列表：LightDescriptor对象
        """
        light_infos = []
        contours, _ = cv2.findContours(bin_img.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        # 绘制所有轮廓（绿色细框，便于调试）
        cv2.drawContours(self._debug_img, contours, -1, (0, 255, 0), 1)

        for contour in contours:
            # 1. 面积过滤：排除小噪声
            contour_area = cv2.contourArea(contour)
            if contour_area < self._param.light_min_area:
                continue
            # 2. 轮廓点数过滤：少于5个点无法拟合椭圆
            if len(contour) < 5:
                continue
            # 3. 拟合旋转矩形并调整格式（角度[-45°,45°]，宽<长）
            light_rot_rect = cv2.fitEllipse(contour)
            light_rec = [list(light_rot_rect[0]), list(light_rot_rect[1]), light_rot_rect[2]]
            self.adjust_rec(light_rec)
            # 4. 宽长比过滤：排除非长条状轮廓
            width, height = light_rec[1]
            if width / height > self._param.light_max_ratio:
                continue
            # 5. 紧凑度过滤：排除不规则轮廓
            if contour_area / (width * height) < self._param.light_contour_min_solidity:
                continue
            # 6. 扩展灯条区域并添加到列表
            light_rec[1] = (width * self._param.light_color_detect_extend_ratio,
                            height * self._param.light_color_detect_extend_ratio)
            adjusted_rot_rect = (tuple(light_rec[0]), tuple(light_rec[1]), light_rec[2])
            light_infos.append(LightDescriptor(adjusted_rot_rect))
        return light_infos

    def match_armor_by_color(self, light_infos: List[LightDescriptor], color: int) -> List[ArmorDescriptor]:
        """
        复用+修改：原有灯条配对逻辑，新增颜色标记
        Args:
            light_infos: 有效灯条列表
            color: 装甲板颜色（RED=1 或 BLUE=0）
        Returns:
            该颜色的装甲板列表：ArmorDescriptor对象（含颜色属性）
        """
        armors = []
        if not light_infos:
            return armors
        # 灯条按X坐标排序，避免反向配对
        light_infos.sort(key=lambda x: x.center[0])
        is_matched = [False] * len(light_infos)  # 标记灯条是否已配对

        for i in range(len(light_infos)):
            if is_matched[i]:
                continue
            left_light = light_infos[i]
            for j in range(i + 1, len(light_infos)):
                if is_matched[j]:
                    continue
                right_light = light_infos[j]

                # 1. 角度差过滤：左右灯条角度不对称
                angle_diff = abs(left_light.angle - right_light.angle)
                if angle_diff > self._param.light_max_angle_diff_:
                    continue
                # 2. 长度差比例过滤：左右灯条尺寸不匹配
                max_len = max(left_light.length, right_light.length)
                len_diff_ratio = abs(left_light.length - right_light.length) / max_len
                if len_diff_ratio > self._param.light_max_height_diff_ratio_:
                    continue
                # 3. 位置与比例过滤：不符合装甲板结构
                dis = math.hypot(left_light.center[0] - right_light.center[0],
                                 left_light.center[1] - right_light.center[1])
                mean_len = (left_light.length + right_light.length) / 2
                y_diff_ratio = abs(left_light.center[1] - right_light.center[1]) / mean_len
                x_diff_ratio = abs(left_light.center[0] - right_light.center[0]) / mean_len
                ratio = dis / mean_len
                if (y_diff_ratio > self._param.light_max_y_diff_ratio_ or
                        x_diff_ratio < self._param.light_min_x_diff_ratio_ or
                        ratio < self._param.armor_min_aspect_ratio_ or
                        ratio > self._param.armor_max_aspect_ratio_):
                    continue

                # 4. 判定装甲板类型与得分
                armor_type = BIG_ARMOR if ratio > self._param.armor_big_armor_ratio else SMALL_ARMOR
                rati_off = max(self._param.armor_big_armor_ratio - ratio, 0) if armor_type == BIG_ARMOR else max(
                    self._param.armor_small_armor_ratio - ratio, 0)
                rotation_score = -(rati_off ** 2 + y_diff_ratio ** 2)

                # 5. 初始化装甲板（新增颜色参数）
                armor = ArmorDescriptor()
                armor.initialize(left_light, right_light, armor_type,
                                 self.separate_color_by_type(color), rotation_score,
                                 self._param, color)
                armors.append(armor)

                # 6. 标记灯条已配对，避免重复
                is_matched[i] = True
                is_matched[j] = True
                break
        return armors

    def draw_armor_by_color(self, armors: List[ArmorDescriptor]):
        """
        新增：按颜色绘制装甲板（红色装甲板用红色框，蓝色用蓝色框）
        Args:
            armors: 某一种颜色的装甲板列表
        """
        for armor in armors:
            # 1. 绘制装甲板轮廓：红色装甲板→红色框，蓝色→蓝色框
            color = (0, 255, 0) if armor.color == RED else (1, 200, 250)
            points = np.array(armor.vertex, np.int32).reshape((-1, 1, 2))
            # cv2.polylines(self._debug_img, [points], True, color, 2)
            cv2.polylines(self._debug_img, [points], True, color, 2, lineType=cv2.LINE_AA)  # 抗锯齿
            # 2. 绘制标签：包含颜色和类型（如"Red Big Armor"）
            color_str = "Red" if armor.color == RED else "Blue"
            # type_str = "Big Armor" if armor.type == BIG_ARMOR else "Small Armor"
            # label = f"{color_str} {type_str}"
            # label = f"{color_str}"
            cv2.putText(self._debug_img, color_str,
                        (int(points[0][0][0]), int(points[0][0][1]) - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2, lineType=cv2.LINE_AA)  # 加lineType

    def draw_light_by_color(self, light_infos: List[LightDescriptor], color: int):
        """
        新增：按颜色绘制灯条（红色灯条用红色框，蓝色用蓝色框）
        Args:
            light_infos: 某一种颜色的灯条列表
            color: 灯条颜色（RED=1 或 BLUE=0）
        """
        draw_color = (0, 0, 255) if color == RED else (255, 0, 0)
        for light in light_infos:
            rot_rect = light.rec()
            points = cv2.boxPoints(rot_rect).astype(np.int32).reshape((-1, 1, 2))
            # cv2.polylines(self._debug_img, [points], True, draw_color, 1)
            cv2.polylines(self._debug_img, [points], True, draw_color, 2, lineType=cv2.LINE_AA)  # 抗锯齿

    def detect_by_color(self, color: int) -> List[ArmorDescriptor]:
        """
        新增：单颜色检测流程（完整复用原有逻辑）
        Args:
            color: 目标颜色（RED=1 或 BLUE=0）
        Returns:
            该颜色的装甲板列表
        """
        # 1. 颜色分离→预处理→轮廓筛选
        gray_img = self.separate_color_by_type(color)
        bin_img = self.preprocess(gray_img, color)

        # mask_window_name = f"Mask - {'Red' if color == RED else 'Blue'}"
        # # 2. 创建可调整窗口（WINDOW_NORMAL 允许手动/固定调整大小）
        # cv2.namedWindow(mask_window_name, cv2.WINDOW_NORMAL)
        # # 3. 固定窗口大小（宽640px，高480px，可按需修改！）
        # mask_window_width = 640  # 掩码窗口宽度（用户可自定义）
        # mask_window_height = 480  # 掩码窗口高度（用户可自定义）
        # cv2.resizeWindow(mask_window_name, mask_window_width, mask_window_height)
        # # 4. 显示掩码（此时窗口已固定为指定大小）
        # cv2.imshow(mask_window_name, bin_img)
        # cv2.waitKey(1)  # 1ms延迟：确保窗口正常刷新，不阻塞视频流

        light_infos = self.filter_contours(bin_img)
        # 2. 绘制该颜色的灯条（调试用）
        self.draw_light_by_color(light_infos, color)
        # 3. 灯条配对→返回装甲板
        return self.match_armor_by_color(light_infos, color)

    def detect_all_colors(self) -> int:
        """
        新增：同时检测红、蓝两种颜色，合并结果
        Returns:
            0：至少检测到1个装甲板；-1：未检测到任何装甲板
        """
        # 1. 分别检测红色和蓝色装甲板
        red_armors = self.detect_by_color(RED)
        blue_armors = self.detect_by_color(BLUE)
        # 2. 合并所有颜色的装甲板结果
        self._all_armors = red_armors + blue_armors
        # 3. 绘制所有颜色的装甲板（调试用）
        self.draw_armor_by_color(red_armors)
        self.draw_armor_by_color(blue_armors)
        # 4. 返回检测状态
        return 0 if self._all_armors else -1

    @staticmethod
    def adjust_rec(rot_rect: List[Any]):
        """复用：调整旋转矩形格式（角度[-45°,45°]，宽<长）"""
        angle = rot_rect[2]
        width, height = rot_rect[1]
        # 统一角度到[-90°, 90°)
        while angle >= 90.0:
            angle -= 180.0
        while angle < -90.0:
            angle += 180.0
        # 调整宽长，确保宽<长
        if angle >= 45.0:
            rot_rect[1] = (height, width)
            angle -= 90.0
        elif angle < -45.0:
            rot_rect[1] = (height, width)
            angle += 90.0
        rot_rect[2] = angle


# ---------------------- 新增：众数计算函数（与参考代码一致） ----------------------
def calculate_mode(numbers):
    """计算众数，空列表返回0"""
    if not numbers:
        return 0
    counter = Counter(numbers)
    max_count = max(counter.values())
    modes = [k for k, v in counter.items() if v == max_count]
    return min(modes)  # 多个众数时取最小值


if __name__ == "__main__":
    video_path = r"C:\Users\瑞\robomaster\.vidoe_material\red_and_blue.mp4"
    detector = ArmorDetector()
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"无法打开视频：{video_path}")
        exit()

    window_name = "Multi-Armor Kalman Tracking"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, 850, 500)

    current_selected_idx = 0

    # 跟踪器管理器：key=装甲板ID，value=KalmanTracker对象
    trackers = {}
    # 最大连续未匹配帧数（超过则删除跟踪器）
    MAX_MISSED_FRAMES = 3

    # ---------------------- 新增：统计相关变量初始化（与参考代码一致） ----------------------
    start_time = time.time()  # 开始时间
    interval = 3  # 统计间隔（秒）
    last_report_time = start_time  # 上一次报告时间
    # 仅存储当前3秒窗口内的数量数据（无需全局存储）
    window_red_counts = []
    window_blue_counts = []
    print(f"开始识别，每{interval}秒输出一次红蓝装甲板数量统计...")
    # -------------------------------------------------------------------------------------

    while True:
        ret, frame = cap.read()
        if not ret:
            print("视频结束")
            break
        # frame1 = frame.copy()
        detector.load_img(frame)
        detect_status = detector.detect_all_colors()
        current_armors = detector._all_armors if detect_status == 0 else []

        fps = cap.get(cv2.CAP_PROP_FPS)
        delay = int(1000 / fps) if fps > 0 else 30

        key = cv2.waitKey(delay) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('a'):  # 按下A：选中前一个装甲板（循环到末尾）
            if current_armors:
                current_selected_idx = (current_selected_idx - 1) % len(current_armors)
        elif key == ord('d'):  # 按下D：选中后一个装甲板（循环到开头）
            if current_armors:
                current_selected_idx = (current_selected_idx + 1) % len(current_armors)

        # ---------------------- 新增：每帧统计红/蓝装甲板数量 ----------------------
        # 统计当前帧的红/蓝装甲板数量
        current_red = sum(1 for armor in current_armors if armor.color == RED)
        current_blue = sum(1 for armor in current_armors if armor.color == BLUE)
        # 将当前帧数据添加到3秒窗口列表
        window_red_counts.append(current_red)
        window_blue_counts.append(current_blue)
        # 画面显示当前帧数量（白色文字，左上角）
        cv2.putText(frame, f"new - red: {current_red}, blue: {current_blue}",
                    (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        # -----------------------------------------------------------------------------

        # ---------------------- 新增：每3秒计算众数并输出 ----------------------
        if time.time() - last_report_time >= interval:
            # 计算过去3秒的众数
            red_mode = calculate_mode(window_red_counts)
            blue_mode = calculate_mode(window_blue_counts)
            # 控制台输出（带时间戳）
            elapsed = int(time.time() - start_time)
            print(f"[{elapsed}秒] 红色装甲板: {red_mode}, 蓝色装甲板: {blue_mode}")
            # 画面显示3秒众数（黄色文字，左上角偏移）
            cv2.putText(frame, f"3s mode - red: {red_mode}, blue: {blue_mode}",
                        (20, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            # 重置窗口数据，开始下一个3秒统计
            window_red_counts = []
            window_blue_counts = []
            last_report_time = time.time()
        # -----------------------------------------------------------------------------

        # ---------------------- 原有帧间装甲板匹配与跟踪器更新（完全不变） ----------------------
        # 1.1 标记所有现有跟踪器为“未匹配”
        for tracker in trackers.values():
            tracker.missed_count += 1  # 先默认未匹配，计数+1

        # 1.2 匹配当前检测到的装甲板与现有跟踪器
        matched_ids = set()  # 记录已匹配的装甲板ID，避免重复匹配
        for armor in current_armors:
            # 计算装甲板中心位置
            center_x = np.mean([v[0] for v in armor.vertex])
            center_y = np.mean([v[1] for v in armor.vertex])

            # 寻找最佳匹配的跟踪器：颜色相同+位置距离最近
            best_tracker = None
            min_dist = float('inf')
            for tracker_id, tracker in trackers.items():
                # 颜色相同（ID前缀判断）
                if not tracker_id.startswith(f"{armor.color}_"):
                    continue
                # 计算跟踪器预测位置与装甲板实际位置的距离
                pred_x, pred_y = tracker.predict()
                dist = math.hypot(pred_x - center_x, pred_y - center_y)
                if dist < min_dist and dist < 50:  # 距离阈值50像素（可调整）
                    min_dist = dist
                    best_tracker = tracker

            if best_tracker:
                # 匹配成功：更新跟踪器，重置未匹配计数
                best_tracker.update(center_x, center_y)
                best_tracker.missed_count = 0
                matched_ids.add(best_tracker.id)
            else:
                # 无匹配跟踪器：创建新跟踪器
                new_tracker = KalmanTracker(center_x, center_y, armor.id)
                trackers[armor.id] = new_tracker

        # ---------------------- 原有清理失效跟踪器（完全不变） ----------------------
        trackers = {
            tid: tracker for tid, tracker in trackers.items()
            if tracker.missed_count <= MAX_MISSED_FRAMES
        }

        # ---------------------- 原有绘制所有跟踪结果（完全不变） ----------------------
        # 3.1 绘制检测到的装甲板（黄色圆点）
        for armor in current_armors:
            center_x = np.mean([v[0] for v in armor.vertex])
            center_y = np.mean([v[1] for v in armor.vertex])
            cv2.circle(frame, (int(center_x+50), int(center_y+50)), 5, (0, 255, 255), -1)
            cv2.putText(frame, f"Detect {armor.id[-8:]}",
                        (int(center_x) + 10, int(center_y) - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)

        # 3.2 绘制跟踪器结果（红色圆点+ID）
        for tracker in trackers.values():
            # 已匹配的跟踪器显示校正后位置，未匹配的显示预测位置
            if tracker.missed_count == 0:
                pos_x, pos_y = tracker.update(0, 0)  # 用最新状态
                color = (0, 0, 255)
                label = f"Track {tracker.id[-8:]}"
            else:
                pos_x, pos_y = tracker.predict()
                color = (255, 0, 0)
                label = f"Pred {tracker.id[-8:]}"
            cv2.circle(frame, (pos_x, pos_y), 5, color, -1)
            cv2.putText(frame, label,
                        (pos_x + 10, pos_y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)

        # ---------------------- 修正：准星绘制（确保显示） ----------------------

        if detector._debug_img is not None:
            x, y, w, h = detector._roi
            frame[y:y + h, x:x + w] = detector._debug_img

        if current_armors:
            current_selected_idx = current_selected_idx % len(current_armors)
            selected_armor = current_armors[current_selected_idx]

            # ---------------------- 关键修正：提取左右灯条的中心坐标 ----------------------
            # 左灯条中心：从lightPairs[0]中获取（lightPairs[0]是左灯条的旋转矩形）
            left_light_center = selected_armor.lightPairs[0][0]  # 格式：(x, y)，ROI内的坐标
            # 右灯条中心：从lightPairs[1]中获取
            right_light_center = selected_armor.lightPairs[1][0]  # 格式：(x, y)，ROI内的坐标

            # 计算两灯条中心的中点（装甲板物理中心）
            roi_center_x = (left_light_center[0] + right_light_center[0]) / 2  # ROI内的x坐标
            roi_center_y = (left_light_center[1] + right_light_center[1]) / 2  # ROI内的y坐标
            # -----------------------------------------------------------------------------

            # 转换为原始图像坐标（加上ROI偏移量：ROI左上角在原图像的坐标是(50,50)）
            center_x = int(roi_center_x + 50)  # 原图像x坐标
            center_y = int(roi_center_y + 50)  # 原图像y坐标

            # 打印调试信息（验证灯条中心和装甲板中心）
            #print(f"左灯条中心：{left_light_center}，右灯条中心：{right_light_center}，装甲板中心：({center_x},{center_y})")

            # 绘制高辨识度准星
            line_length = 20
            line_thickness = 3
            crosshair_color = (0, 0, 255)  # 红色十字
            # 十字准星
            cv2.line(frame, (center_x - line_length, center_y),
                     (center_x + line_length, center_y), crosshair_color, line_thickness)
            cv2.line(frame, (center_x, center_y - line_length),
                     (center_x, center_y + line_length), crosshair_color, line_thickness)
            # 中心点
            cv2.circle(frame, (center_x, center_y), 5, (255, 255, 255), -1)
        else:
            cv2.putText(frame, "No Armor Detected", (50, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        # -----------------------------------------------------------------------------
        # 叠加调试图像
        cv2.imshow(window_name, frame)

        # 控制播放速度（修复延迟计算错误）

    cap.release()
    cv2.destroyAllWindows()
