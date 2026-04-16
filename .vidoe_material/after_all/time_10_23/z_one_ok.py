# 多线程装甲板检测系统（工业相机版）
# 功能：通过工业相机采集图像，采用多线程架构实现取帧与检测分离，实时识别红蓝装甲板并进行跟踪

# ---------------------- 导入必要的第三方库 ----------------------
import cv2  # 计算机视觉库，用于图像处理、特征提取、显示等核心操作
import numpy as np  # 数值计算库，用于矩阵运算、数组处理等
import math  # 数学函数库，用于距离计算、角度转换等
from typing import List, Tuple, Any  # 类型提示工具，明确参数和返回值类型，提升代码可读性
from collections import Counter  # 计数工具，用于统计装甲板数量众数
import time  # 时间工具，用于控制程序节奏、统计时间间隔
from scipy.optimize import linear_sum_assignment  # 匈牙利算法，用于多目标跟踪的最优匹配
import mvsdk  # 工业相机SDK，用于相机枚举、初始化和图像采集
import platform  # 系统信息工具，处理不同操作系统的差异（如帧翻转）
import threading  # 多线程管理，创建独立的相机取帧线程
import queue     # 线程安全队列，实现取帧线程与主线程的帧数据传递


# ---------------------- 核心常量定义 ----------------------
RED = 1               # 红色装甲板/灯条标识
BLUE = 0              # 蓝色装甲板/灯条标识
BIG_ARMOR = 1         # 大型装甲板标识（车身）
SMALL_ARMOR = 0       # 小型装甲板标识（炮塔）
UNKNOWN_ARMOR = -1    # 未知装甲板标识（初始化用）
IOU_THRESHOLD = 0.1   # IOU匹配阈值，用于判断两个装甲板的重叠程度
MAHAL_THRESHOLD = 50.0  # 马氏距离阈值，用于特征匹配
SIZE_CHANGE_THRESHOLD = 0.2  # 尺寸变化阈值，超过此值认为不是同一目标
ANGLE_DIFF_THRESHOLD = 10.0  # 角度差异阈值，超过此值认为不是同一目标
MAX_TRACK_AGE = 8     # 跟踪器最大存活帧数，超过此值未匹配则删除
FRAME_QUEUE_MAXSIZE = 5  # 帧队列最大容量，避免内存堆积


# ---------------------- 灯条描述符类 ----------------------
class LightDescriptor:
    """
    灯条特征描述类，封装单个灯条的几何特征
    作用：统一灯条数据格式，便于后续装甲板配对和跟踪
    """
    def __init__(self, light: Tuple[Tuple[float, float], Tuple[float, float], float]):
        """
        初始化灯条特征
        :param light: 灯条旋转矩形参数 (中心坐标, (宽度, 长度), 角度)
        """
        self.width = light[1][0]  # 灯条宽度
        self.length = light[1][1]  # 灯条长度
        self.center = light[0]  # 灯条中心坐标 (x, y)
        self.angle = light[2]  # 灯条旋转角度
        self.area = self.width * self.length  # 灯条面积

    def rec(self) -> Tuple[Tuple[float, float], Tuple[float, float], float]:
        """返回灯条的旋转矩形参数，用于后续计算"""
        return (self.center, (self.width, self.length), self.angle)


# ---------------------- 装甲板检测参数配置类 ----------------------
class ArmorParam:
    """
    装甲板检测参数配置类
    作用：集中管理所有检测相关参数，便于调试和参数优化
    """
    def __init__(self):

        self.brightness_threshold = 50     # 亮度阈值：用于灯条二值化分割
        self.light_color_detect_extend_ratio = 0.9   # 灯条扩展比例：用于扩大灯条检测区域，提高配对成功率
        self.light_min_area = 80.0      # 灯条最小面积：过滤过小的噪声区域
        self.light_max_ratio = 0.8     # 灯条最大宽长比：过滤不符合形状的区域（灯条应为长条状）
        self.light_contour_min_solidity = 0.5    # 灯条最小Solidity（轮廓面积/外接矩形面积）：过滤空心或不规则区域
        self.light_max_angle_diff_ = 10    # 灯条最大角度差：左右灯条角度差异过大则不配对
        self.light_max_height_diff_ratio_ = 0.8    # 灯条最大高度差比例：左右灯条高度差异过大则不配对
        self.light_max_y_diff_ratio_ = 2     # 灯条最大y坐标差比例：左右灯条上下偏差过大则不配对，可提高单个装甲板旋转上的识别能力
        self.light_min_x_diff_ratio_ = 2.0      # 灯条最小x坐标差比例：左右灯条水平距离过小则不配对

        self.armor_big_armor_ratio = 3.2   # 大型/小型装甲板比例阈值：用于区分装甲板类型
        self.armor_small_armor_ratio = 2.0
        self.armor_min_aspect_ratio_ = 2.0    # 装甲板宽高比范围：过滤不符合形状的装甲板
        self.armor_max_aspect_ratio_ = 4.0
        self.area_normalized_base = 1000.0     # 面积归一化基准：用于计算尺寸得分


# ---------------------- 装甲板描述符类 ----------------------
class ArmorDescriptor:
    """
    装甲板特征描述类，封装装甲板的所有特征信息
    作用：统一装甲板数据格式，便于检测、跟踪和显示
    """
    def __init__(self):
        self.lightPairs = [None, None]  # 组成装甲板的左右灯条
        self.sizeScore = 0.0  # 尺寸得分（用于匹配优先级）
        self.rotationScore = 0.0  # 旋转得分（用于匹配优先级）
        self.vertex = [(0.0, 0.0)] * 4  # 装甲板四个顶点坐标
        self.frontImg = None  # 装甲板正面图（透视变换后）
        self.type = UNKNOWN_ARMOR  # 装甲板类型（大/小/未知）
        self.color = -1  # 装甲板颜色（红/蓝）
        self.id = ""  # 临时ID（用于调试）
        self.center = (0.0, 0.0)  # 装甲板中心坐标
        self.size = (0.0, 0.0)  # 装甲板尺寸（宽，高）
        self.angle = 0.0  # 装甲板旋转角度
        self.light_centers = [(0.0, 0.0), (0.0, 0.0)]  # 左右灯条中心坐标
        self.track_id = -1  # 跟踪ID（用于多帧关联）

    def initialize(self, l_light: LightDescriptor, r_light: LightDescriptor, armor_type: int,
                   gray_img: np.ndarray, rotation_score: float, param: ArmorParam, color: int):
        """
        初始化装甲板特征
        :param l_light: 左灯条
        :param r_light: 右灯条
        :param armor_type: 装甲板类型（大/小）
        :param gray_img: 灰度图（用于提取正面图）
        :param rotation_score: 旋转得分
        :param param: 检测参数配置
        :param color: 装甲板颜色
        """
        self.lightPairs[0] = l_light.rec()
        self.lightPairs[1] = r_light.rec()

        # 扩展灯条区域，便于提取装甲板完整区域
        ex_l_size = (int(self.lightPairs[0][1][0]), int(self.lightPairs[0][1][1]) * 2)
        ex_r_size = (int(self.lightPairs[1][1][0]), int(self.lightPairs[1][1][1]) * 2)
        ex_l_light = (self.lightPairs[0][0], ex_l_size, self.lightPairs[0][2])
        ex_r_light = (self.lightPairs[1][0], ex_r_size, self.lightPairs[1][2])

        # 计算装甲板四个顶点
        pts_l = self.get_rotated_rect_points(ex_l_light)
        pts_r = self.get_rotated_rect_points(ex_r_light)
        self.vertex = [pts_l[2], pts_r[1], pts_r[0], pts_l[3]]

        self.type = armor_type
        self.rotationScore = rotation_score
        self.color = color

        # 提取装甲板正面图（透视变换）
        self.get_front_img(gray_img)

        # 计算尺寸得分（基于面积的归一化）
        armor_area = cv2.contourArea(np.array(self.vertex))
        normalized_area = armor_area / param.area_normalized_base
        self.sizeScore = math.exp(normalized_area)

        # 计算装甲板中心、尺寸和角度
        self.center = (np.mean([v[0] for v in self.vertex]), np.mean([v[1] for v in self.vertex]))
        self.size = (np.linalg.norm(np.array(self.vertex[0]) - np.array(self.vertex[1])),
                     np.linalg.norm(np.array(self.vertex[1]) - np.array(self.vertex[2])))
        self.angle = (self.lightPairs[0][2] + self.lightPairs[1][2]) / 2
        self.light_centers = [self.lightPairs[0][0], self.lightPairs[1][0]]
        self.id = f"{color}_{int(self.center[0])}_{int(self.center[1])}"

    @staticmethod
    def get_rotated_rect_points(rot_rect: Tuple[Tuple[float, float], Tuple[float, float], float]) -> List[Tuple[float, float]]:
        """计算旋转矩形的四个顶点坐标"""
        box = cv2.boxPoints(rot_rect)
        return [(p[0], p[1]) for p in box]

    def get_front_img(self, gray_img: np.ndarray):
        """通过透视变换提取装甲板正面图（用于后续识别）"""
        tl, tr, br, bl = self.vertex
        # 根据装甲板类型设置输出尺寸
        if self.type == BIG_ARMOR:
            width, height = 92, 50
        else:
            width, height = 50, 50
        # 透视变换矩阵计算
        src = np.float32([tl, tr, br, bl])
        dst = np.float32([[0, 0], [width, 0], [width, height], [0, height]])
        persp_mat = cv2.getPerspectiveTransform(src, dst)
        self.frontImg = cv2.warpPerspective(gray_img, persp_mat, (width, height))

    def clear(self):
        """清空装甲板特征（用于重置）"""
        self.rotationScore = 0
        self.sizeScore = 0
        self.vertex = [(0.0, 0.0)] * 4
        self.type = UNKNOWN_ARMOR
        self.color = -1
        self.track_id = -1


# ---------------------- 跟踪器类 ----------------------
class ArmorTrack:
    """
    装甲板跟踪器类，负责单目标的多帧关联
    作用：通过历史特征预测当前位置，实现跨帧目标匹配
    """
    def __init__(self, armor: ArmorDescriptor, track_id: int):
        """
        初始化跟踪器
        :param armor: 初始装甲板
        :param track_id: 跟踪ID
        """
        self.track_id = track_id  # 跟踪唯一标识
        self.color = armor.color  # 装甲板颜色（跟踪期间不变）
        self.age = 0  # 跟踪持续帧数
        self.missed_count = 0  # 未匹配帧数
        # 存储历史特征（中心坐标、尺寸、角度）
        self.features = [np.array([armor.center[0], armor.center[1],
                                   armor.size[0], armor.size[1],
                                   armor.angle])]
        self.cov_matrix = None  # 特征协方差矩阵（用于马氏距离计算）
        self.update_cov_matrix()  # 初始化协方差矩阵

    def update(self, armor: ArmorDescriptor):
        """
        更新跟踪器（匹配到新装甲板时）
        :param armor: 新检测到的装甲板
        """
        self.age += 1  # 跟踪年龄增加
        self.missed_count = 0  # 重置未匹配计数
        # 添加新特征
        new_feature = np.array([armor.center[0], armor.center[1],
                                armor.size[0], armor.size[1],
                                armor.angle])
        self.features.append(new_feature)
        # 保持特征列表长度（只保留最近10帧）
        if len(self.features) > 10:
            self.features.pop(0)
        self.update_cov_matrix()  # 更新协方差矩阵

    def update_cov_matrix(self):
        """更新特征协方差矩阵（用于计算马氏距离）"""
        if len(self.features) >= 3:
            self.cov_matrix = np.cov(np.array(self.features).T)
        else:
            # 特征不足时使用单位矩阵
            self.cov_matrix = np.eye(5) * 100

    def predict_feature(self):
        """预测当前帧的特征（基于前两帧的运动趋势）"""
        if len(self.features) < 2:
            return self.features[-1]  # 特征不足时直接返回最后一帧特征
        # 计算运动增量并预测
        delta = self.features[-1] - self.features[-2]
        return self.features[-1] + delta


# ---------------------- 帧间关联核心辅助函数 ----------------------
def calculate_iou(armor1: ArmorDescriptor, armor2: ArmorDescriptor) -> float:
    """
    计算两个装甲板的交并比（IOU）
    :param armor1: 装甲板1
    :param armor2: 装甲板2
    :return: IOU值（0~1）
    """
    # 获取外接矩形
    rect1 = cv2.boundingRect(np.array(armor1.vertex, dtype=np.int32))
    rect2 = cv2.boundingRect(np.array(armor2.vertex, dtype=np.int32))
    x1, y1, w1, h1 = rect1
    x2, y2, w2, h2 = rect2

    # 计算交集区域
    inter_x1 = max(x1, x2)
    inter_y1 = max(y1, y2)
    inter_x2 = min(x1 + w1, x2 + w2)
    inter_y2 = min(y1 + h1, y2 + h2)
    inter_area = max(0, inter_x2 - inter_x1) * max(0, inter_y2 - inter_y1)

    # 计算并集区域
    area1 = w1 * h1
    area2 = w2 * h2
    union_area = area1 + area2 - inter_area

    return inter_area / union_area if union_area > 0 else 0.0


def calculate_mahalanobis(track: ArmorTrack, armor: ArmorDescriptor) -> float:
    """
    计算跟踪器预测特征与当前装甲板特征的马氏距离（衡量分布差异）
    :param track: 跟踪器
    :param armor: 当前装甲板
    :return: 马氏距离值
    """
    pred_feature = track.predict_feature()  # 预测特征
    # 当前装甲板特征
    curr_feature = np.array([armor.center[0], armor.center[1],
                             armor.size[0], armor.size[1],
                             armor.angle])
    diff = curr_feature - pred_feature  # 特征差异

    # 协方差矩阵处理（添加微小值避免奇异矩阵）
    cov = track.cov_matrix
    cov += np.eye(5) * 1e-6
    try:
        inv_cov = np.linalg.inv(cov)  # 协方差矩阵的逆
    except np.linalg.LinAlgError:
        inv_cov = np.eye(5)  # 逆矩阵计算失败时使用单位矩阵

    # 计算马氏距离
    mahal_dist = np.sqrt(np.dot(np.dot(diff.T, inv_cov), diff))
    return mahal_dist


def score_size_angle(track: ArmorTrack, armor: ArmorDescriptor) -> float:
    """
    计算尺寸和角度的匹配得分（0~1）
    :param track: 跟踪器
    :param armor: 当前装甲板
    :return: 匹配得分
    """
    last_feature = track.features[-1]
    last_size = (last_feature[2], last_feature[3])  # 上一帧尺寸
    last_angle = last_feature[4]  # 上一帧角度

    # 尺寸变化率得分
    w_ratio = abs(armor.size[0] - last_size[0]) / last_size[0]
    h_ratio = abs(armor.size[1] - last_size[1]) / last_size[1]
    size_score = 1 - min(max(w_ratio, h_ratio) / SIZE_CHANGE_THRESHOLD, 1.0)

    # 角度差异得分
    angle_diff = abs(armor.angle - last_angle)
    angle_score = 1 - min(angle_diff / ANGLE_DIFF_THRESHOLD, 1.0)

    return (size_score + angle_score) / 2  # 平均得分


def score_light_pair(track: ArmorTrack, armor: ArmorDescriptor) -> float:
    """
    计算灯条配对的匹配得分（0~1）
    :param track: 跟踪器
    :param armor: 当前装甲板
    :return: 匹配得分
    """
    last_feature = track.features[-1]
    armor_center_last = (last_feature[0], last_feature[1])  # 上一帧装甲板中心

    # 计算灯条相对装甲板中心的偏移量
    curr_l_offset = (armor.light_centers[0][0] - armor.center[0],
                     armor.light_centers[0][1] - armor.center[1])
    curr_r_offset = (armor.light_centers[1][0] - armor.center[0],
                     armor.light_centers[1][1] - armor.center[1])

    # 预测上一帧灯条位置（基于当前偏移量）
    last_l_center = (armor_center_last[0] + curr_l_offset[0],
                     armor_center_last[1] + curr_l_offset[1])
    last_r_center = (armor_center_last[0] + curr_r_offset[0],
                     armor_center_last[1] + curr_r_offset[1])

    # 左右灯条顺序检查（左灯条x应小于右灯条x）
    if not (armor.light_centers[0][0] < armor.light_centers[1][0] and
            last_l_center[0] < last_r_center[0]):
        return 0.0

    # 计算灯条匹配距离
    dist_l = np.hypot(armor.light_centers[0][0] - last_l_center[0],
                      armor.light_centers[0][1] - last_l_center[1])
    dist_r = np.hypot(armor.light_centers[1][0] - last_r_center[0],
                      armor.light_centers[1][1] - last_r_center[1])
    dist_cross = np.hypot(armor.light_centers[0][0] - last_r_center[0],
                          armor.light_centers[0][1] - last_r_center[1])

    # 交叉距离检查（避免左右灯条混淆）
    if dist_l + dist_r >= dist_cross * 2:
        return 0.0
    return 1 - (dist_l + dist_r) / (dist_cross * 2)


# ---------------------- 装甲板检测器核心类 ----------------------
class ArmorDetector:
    """
    装甲板检测器类，实现从图像到装甲板检测的完整流程
    功能：图像预处理、灯条检测、装甲板配对、多目标跟踪
    """
    def __init__(self):
        self._src_img = None  # 原始图像
        self._roi = None  # 感兴趣区域（减少计算量）
        self._roi_img = None  # 感兴趣区域图像
        self._debug_img = None  # 调试图像（用于绘制中间结果）
        self._param = ArmorParam()  # 检测参数配置
        self._all_armors = []  # 检测到的所有装甲板
        self.tracks = []  # 所有跟踪器
        self.next_track_id = 0  # 下一个可用的跟踪ID

    def load_img(self, img: np.ndarray):
        """加载图像并设置感兴趣区域（ROI）"""
        self._src_img = img.copy()
        height, width = self._src_img.shape[:2]
        # 设置ROI（去除边缘50像素，减少无效区域计算）
        self._roi = (50, 50, width - 100, height - 100)
        x, y, w, h = self._roi
        self._roi_img = self._src_img[y:y+h, x:x+w].copy()
        self._debug_img = self._roi_img.copy()  # 初始化调试图像

    def separate_color_by_type(self, color: int) -> np.ndarray:
        """
        按颜色分离通道（突出目标颜色）
        :param color: 目标颜色（RED/BLUE）
        :return: 分离后的灰度图
        """
        channels = cv2.split(self._roi_img)
        if color == RED:
            # 红色：提取红色通道 - 蓝色通道（突出红色）
            return cv2.subtract(channels[2], channels[0])
        else:
            # 蓝色：提取蓝色通道 - 红色通道（突出蓝色）
            return cv2.subtract(channels[0], channels[2])

    def preprocess(self, gray_img: np.ndarray, color: int) -> np.ndarray:
        """
        图像预处理（滤波+二值化+形态学操作）
        :param gray_img: 灰度图
        :param color: 目标颜色
        :return: 二值化图像
        """
        # 高斯滤波去除噪声
        gray_img = cv2.GaussianBlur(gray_img, (5, 5), 0)
        # 二值化（提取高亮度区域，即灯条）
        _, bin_img = cv2.threshold(gray_img, self._param.brightness_threshold, 255, cv2.THRESH_BINARY)

        # 针对不同颜色进行形态学操作（去除噪声，连接灯条）
        if color == RED:
            close_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 5))
            bin_bright_img = cv2.morphologyEx(bin_img, cv2.MORPH_CLOSE, close_kernel, iterations=1)
            open_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 4))
            bin_bright_img = cv2.morphologyEx(bin_bright_img, cv2.MORPH_OPEN, open_kernel, iterations=1)
            bin_bright_img = cv2.dilate(bin_bright_img, close_kernel, iterations=1)
            bin_bright_img = cv2.erode(bin_bright_img, close_kernel, iterations=2)
        else:
            close_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
            bin_bright_img = cv2.morphologyEx(bin_img, cv2.MORPH_CLOSE, close_kernel, iterations=1)
            open_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 4))
            bin_bright_img = cv2.morphologyEx(bin_bright_img, cv2.MORPH_OPEN, open_kernel, iterations=1)
            bin_bright_img = cv2.dilate(bin_bright_img, close_kernel, iterations=1)
            bin_bright_img = cv2.erode(bin_bright_img, close_kernel, iterations=1)

        return bin_bright_img

    def filter_contours(self, bin_img: np.ndarray) -> List[LightDescriptor]:
        """
        轮廓过滤（提取符合灯条特征的轮廓）
        :param bin_img: 二值化图像
        :return: 灯条描述符列表
        """
        light_infos = []
        # 查找所有轮廓
        contours, _ = cv2.findContours(bin_img.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(self._debug_img, contours, -1, (0, 255, 0), 1)  # 绘制轮廓（调试用）

        for contour in contours:
            contour_area = cv2.contourArea(contour)
            # 过滤面积过小的轮廓
            if contour_area < self._param.light_min_area:
                continue
            # 过滤点数过少的轮廓（无法拟合椭圆）
            if len(contour) < 5:
                continue

            # 拟合旋转矩形（灯条近似为旋转矩形）
            light_rot_rect = cv2.fitEllipse(contour)
            light_rec = [list(light_rot_rect[0]), list(light_rot_rect[1]), light_rot_rect[2]]
            self.adjust_rec(light_rec)  # 调整旋转矩形角度和尺寸

            width, height = light_rec[1]
            # 过滤宽长比过大的轮廓（灯条应为长条状）
            if width / height > self._param.light_max_ratio:
                continue
            # 过滤Solidity过低的轮廓（避免空心或不规则形状）
            if contour_area / (width * height) < self._param.light_contour_min_solidity:
                continue

            # 扩展灯条区域，提高后续配对成功率
            light_rec[1] = (width * self._param.light_color_detect_extend_ratio,
                            height * self._param.light_color_detect_extend_ratio)
            adjusted_rot_rect = (tuple(light_rec[0]), tuple(light_rec[1]), light_rec[2])
            light_infos.append(LightDescriptor(adjusted_rot_rect))

        return light_infos

    def match_armor_by_color(self, light_infos: List[LightDescriptor], color: int) -> List[ArmorDescriptor]:
        """
        灯条配对（组成装甲板）
        :param light_infos: 灯条描述符列表
        :param color: 装甲板颜色
        :return: 装甲板描述符列表
        """
        armors = []
        if not light_infos:
            return armors

        # 按x坐标排序灯条（便于左右配对）
        light_infos.sort(key=lambda x: x.center[0])
        is_matched = [False] * len(light_infos)  # 标记灯条是否已配对

        for i in range(len(light_infos)):
            if is_matched[i]:
                continue
            left_light = light_infos[i]

            # 寻找右侧匹配的灯条
            for j in range(i + 1, len(light_infos)):
                if is_matched[j]:
                    continue
                right_light = light_infos[j]

                # 角度差异检查
                angle_diff = abs(left_light.angle - right_light.angle)
                if angle_diff > self._param.light_max_angle_diff_:
                    continue

                # 长度差异检查
                max_len = max(left_light.length, right_light.length)
                len_diff_ratio = abs(left_light.length - right_light.length) / max_len
                if len_diff_ratio > self._param.light_max_height_diff_ratio_:
                    continue

                # 距离和比例检查（装甲板宽高比应在合理范围）
                dis = math.hypot(left_light.center[0]-right_light.center[0],
                                 left_light.center[1]-right_light.center[1])
                mean_len = (left_light.length + right_light.length) / 2
                y_diff_ratio = abs(left_light.center[1]-right_light.center[1]) / mean_len
                x_diff_ratio = abs(left_light.center[0]-right_light.center[0]) / mean_len
                ratio = dis / mean_len

                # 过滤不符合比例的配对
                if (y_diff_ratio > self._param.light_max_y_diff_ratio_ or
                    x_diff_ratio < self._param.light_min_x_diff_ratio_ or
                    ratio < self._param.armor_min_aspect_ratio_ or
                    ratio > self._param.armor_max_aspect_ratio_):
                    continue

                # 判断装甲板类型（大/小）
                armor_type = BIG_ARMOR if ratio > self._param.armor_big_armor_ratio else SMALL_ARMOR
                # 计算旋转得分（衡量装甲板是否规则）
                rati_off = max(self._param.armor_big_armor_ratio - ratio, 0) if armor_type == BIG_ARMOR else max(
                    self._param.armor_small_armor_ratio - ratio, 0)
                rotation_score = -(rati_off **2 + y_diff_ratio** 2)

                # 初始化装甲板
                armor = ArmorDescriptor()
                armor.initialize(left_light, right_light, armor_type,
                                 self.separate_color_by_type(color), rotation_score,
                                 self._param, color)
                armors.append(armor)

                # 标记灯条为已配对
                is_matched[i] = True
                is_matched[j] = True
                break

        return armors

    def draw_armor_by_color(self, armors: List[ArmorDescriptor]):
        """绘制装甲板（调试用）"""
        for armor in armors:
            color = (0, 0, 255) if armor.color == RED else (255, 0, 0)  # 红色/蓝色
            points = np.array(armor.vertex, np.int32).reshape((-1, 1, 2))
            cv2.polylines(self._debug_img, [points], True, color, 2, lineType=cv2.LINE_AA)
            # 绘制标签（颜色+跟踪ID）
            label = f"{'Red' if armor.color == RED else 'Blue'} ID:{armor.track_id}"
            cv2.putText(self._debug_img, label,
                        (int(points[0][0][0]), int(points[0][0][1]) - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2, lineType=cv2.LINE_AA)

    def draw_light_by_color(self, light_infos: List[LightDescriptor], color: int):
        """绘制灯条（调试用）"""
        draw_color = (0, 255, 0) if color == RED else (0, 160, 255)  # 红色灯条/蓝色灯条
        for light in light_infos:
            rot_rect = light.rec()
            points = cv2.boxPoints(rot_rect).astype(np.int32).reshape((-1, 1, 2))
            cv2.polylines(self._debug_img, [points], True, draw_color, 2, lineType=cv2.LINE_AA)

    def detect_by_color(self, color: int) -> List[ArmorDescriptor]:
        """
        按颜色检测装甲板
        :param color: 目标颜色（RED/BLUE）
        :return: 该颜色的装甲板列表
        """
        # 颜色通道分离
        gray_img = self.separate_color_by_type(color)
        # 预处理（二值化+形态学操作）
        bin_img = self.preprocess(gray_img, color)
        # 显示二值化图像（调试用）
        mask_window_name = f"Mask - {'Red' if color == RED else 'Blue'}"
        cv2.namedWindow(mask_window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(mask_window_name, 640, 480)
        cv2.imshow(mask_window_name, bin_img)
        cv2.waitKey(1)

        # 灯条检测与过滤
        light_infos = self.filter_contours(bin_img)
        self.draw_light_by_color(light_infos, color)  # 绘制灯条
        return self.match_armor_by_color(light_infos, color)  # 灯条配对

    def detect_all_colors(self) -> int:
        """检测所有颜色的装甲板"""
        red_armors = self.detect_by_color(RED)
        blue_armors = self.detect_by_color(BLUE)
        self._all_armors = red_armors + blue_armors
        self.draw_armor_by_color([])  # 清空之前的绘制
        return 0 if self._all_armors else -1  # 返回检测状态

    @staticmethod
    def adjust_rec(rot_rect: List[Any]):
        """
        调整旋转矩形的角度和尺寸（统一角度表示方式）
        作用：确保角度在-45°~45°之间，宽<长
        """
        angle = rot_rect[2]
        width, height = rot_rect[1]

        # 标准化角度（-90°~90°）
        while angle >= 90.0:
            angle -= 180.0
        while angle < -90.0:
            angle += 180.0

        # 调整宽长比（确保宽<长）
        if angle >= 45.0:
            rot_rect[1] = (height, width)
            angle -= 90.0
        elif angle < -45.0:
            rot_rect[1] = (height, width)
            angle += 90.0

        rot_rect[2] = angle

    def match_tracks(self, curr_armors: List[ArmorDescriptor]) -> List[ArmorDescriptor]:
        """
        多目标跟踪（帧间装甲板匹配）
        :param curr_armors: 当前帧检测到的装甲板
        :return: 带跟踪ID的装甲板列表
        """
        # 移除过期跟踪器（超过最大未匹配帧数）
        self.tracks = [track for track in self.tracks if track.missed_count <= MAX_TRACK_AGE]

        # 无跟踪器或无当前装甲板时，直接创建新跟踪器
        if not self.tracks or not curr_armors:
            for armor in curr_armors:
                armor.track_id = self.next_track_id
                self.tracks.append(ArmorTrack(armor, self.next_track_id))
                self.next_track_id += 1
            return curr_armors

        # 构建代价矩阵（跟踪器与当前装甲板的匹配代价）
        cost_matrix = []
        for track in self.tracks:
            row = []
            for armor in curr_armors:
                # 颜色不同的目标直接不匹配
                if track.color != armor.color:
                    row.append(1000.0)
                    continue

                # 构建上一帧装甲板特征（用于IOU计算）
                last_feature = track.features[-1]
                last_armor = ArmorDescriptor()
                last_armor.center = (last_feature[0], last_feature[1])
                last_armor.size = (last_feature[2], last_feature[3])
                last_armor.angle = last_feature[4]
                last_armor.vertex = [
                    (last_armor.center[0] - last_armor.size[0]/2, last_armor.center[1] - last_armor.size[1]/2),
                    (last_armor.center[0] + last_armor.size[0]/2, last_armor.center[1] - last_armor.size[1]/2),
                    (last_armor.center[0] + last_armor.size[0]/2, last_armor.center[1] + last_armor.size[1]/2),
                    (last_armor.center[0] - last_armor.size[0]/2, last_armor.center[1] + last_armor.size[1]/2)
                ]

                # 计算各项匹配得分
                iou = calculate_iou(armor, last_armor)
                iou_score = min(iou / IOU_THRESHOLD, 1.0) if iou > IOU_THRESHOLD else 0.0
                mahal_dist = calculate_mahalanobis(track, armor)
                mahal_score = 1 - min(mahal_dist / MAHAL_THRESHOLD, 1.0)
                sa_score = score_size_angle(track, armor)
                lp_score = score_light_pair(track, armor)

                # 综合得分（权重相加）
                total_score = 0.3*iou_score + 0.25*mahal_score + 0.25*sa_score + 0.2*lp_score
                row.append(1 - total_score)  # 代价=1-得分
            cost_matrix.append(row)

        # 匈牙利算法求解最优匹配
        cost_np = np.array(cost_matrix)
        track_indices, armor_indices = linear_sum_assignment(cost_np)

        # 处理匹配结果
        matched_armor_ids = set()
        for t_idx, a_idx in zip(track_indices, armor_indices):
            if cost_np[t_idx, a_idx] < 1.0:  # 代价小于1视为匹配成功
                track = self.tracks[t_idx]
                armor = curr_armors[a_idx]
                armor.track_id = track.track_id  # 赋予跟踪ID
                track.update(armor)  # 更新跟踪器
                matched_armor_ids.add(a_idx)
            else:
                self.tracks[t_idx].missed_count += 1  # 匹配失败，增加未匹配计数

        # 为未匹配的装甲板创建新跟踪器
        for idx, armor in enumerate(curr_armors):
            if idx not in matched_armor_ids:
                armor.track_id = self.next_track_id
                self.tracks.append(ArmorTrack(armor, self.next_track_id))
                self.next_track_id += 1

        # 为未匹配的跟踪器增加未匹配计数
        for track in self.tracks:
            if track.track_id not in [a.track_id for a in curr_armors]:
                track.missed_count += 1

        return curr_armors


# ---------------------- 辅助函数：众数计算 ----------------------
def calculate_mode(numbers):
    """计算众数（用于统计3秒内装甲板数量的最频繁值）"""
    if not numbers:
        return 0
    counter = Counter(numbers)
    max_count = max(counter.values())
    modes = [k for k, v in counter.items() if v == max_count]
    return min(modes)  # 众数有多个时取最小值


# ---------------------- 相机取帧独立线程 ----------------------
def camera_capture_thread(hCamera: int, monoCamera: bool, frame_queue: queue.Queue, stop_flag: threading.Event):
    """
    相机取帧线程：独立于主线程运行，负责从工业相机读取图像并放入队列
    作用：避免取帧操作阻塞主线程，提高系统响应速度
    :param hCamera: 相机句柄
    :param monoCamera: 是否为单色相机
    :param frame_queue: 帧队列（传递图像到主线程）
    :param stop_flag: 线程停止信号
    """
    pFrameBuffer = None  # 帧缓冲区
    try:
        # 初始化相机帧缓冲区
        cap = mvsdk.CameraGetCapability(hCamera)
        # 计算缓冲区大小（最大分辨率）
        FrameBufferSize = cap.sResolutionRange.iWidthMax * cap.sResolutionRange.iHeightMax * (1 if monoCamera else 3)
        pFrameBuffer = mvsdk.CameraAlignMalloc(FrameBufferSize, 16)  # 16字节对齐

        # 循环取帧，直到收到停止信号
        while not stop_flag.is_set():
            try:
                # 200ms超时取帧（避免永久阻塞）
                pRawData, FrameHead = mvsdk.CameraGetImageBuffer(hCamera, 200)
                # ISP处理（转为BGR/灰度格式）
                mvsdk.CameraImageProcess(hCamera, pRawData, pFrameBuffer, FrameHead)
                # 释放原始缓冲区
                mvsdk.CameraReleaseImageBuffer(hCamera, pRawData)

                # Windows下帧翻转（Linux无需）
                if platform.system() == "Windows":
                    mvsdk.CameraFlipFrameBuffer(pFrameBuffer, FrameHead, 1)

                # 转为OpenCV格式
                frame_data = (mvsdk.c_ubyte * FrameHead.uBytes).from_address(pFrameBuffer)
                frame = np.frombuffer(frame_data, dtype=np.uint8)
                # 调整图像形状
                frame_shape = (FrameHead.iHeight, FrameHead.iWidth,
                               1 if FrameHead.uiMediaType == mvsdk.CAMERA_MEDIA_TYPE_MONO8 else 3)
                frame = frame.reshape(frame_shape)
                # 缩放为640x480（减少计算量）
                frame = cv2.resize(frame, (640, 480), interpolation=cv2.INTER_LINEAR)

                # 帧队列处理：满时丢弃旧帧，只保留最新帧
                if not frame_queue.full():
                    frame_queue.put(frame, block=False)
                else:
                    frame_queue.get(block=False)  # 移除旧帧
                    frame_queue.put(frame, block=False)

            except mvsdk.CameraException as e:
                # 忽略取帧超时（正常现象）
                if e.error_code != mvsdk.CAMERA_STATUS_TIME_OUT:
                    print(f"取帧线程异常：{e.error_code} - {e.message}")
                time.sleep(0.001)
            except Exception as e:
                print(f"帧处理异常：{str(e)}")
                time.sleep(0.001)

    finally:
        # 线程退出前释放缓冲区
        if pFrameBuffer is not None:
            mvsdk.CameraAlignFree(pFrameBuffer)
        print("相机取帧线程已安全退出")


# ---------------------- 主函数 ----------------------
if __name__ == "__main__":
    # 多线程核心组件初始化
    frame_queue = queue.Queue(maxsize=FRAME_QUEUE_MAXSIZE)  # 帧传递队列
    stop_flag = threading.Event()                          # 线程停止信号（初始为False）
    hCamera = 0                                           # 相机句柄
    capture_thread = None                                  # 取帧线程对象

    try:
        # ---------------------- 1. 工业相机初始化 ----------------------
        DevList = mvsdk.CameraEnumerateDevice()  # 枚举所有相机
        nDev = len(DevList)
        if nDev < 1:
            print("未找到工业相机！")
            exit()

        # 显示相机列表并选择
        print("检测到的相机列表：")
        for i, DevInfo in enumerate(DevList):
            print(f"{i}: {DevInfo.GetFriendlyName()} ({DevInfo.GetPortType()})")
        i = 0 if nDev == 1 else int(input("请选择相机编号："))
        DevInfo = DevList[i]

        # 打开相机并配置参数
        hCamera = mvsdk.CameraInit(DevInfo, -1, -1)
        cap = mvsdk.CameraGetCapability(hCamera)
        monoCamera = (cap.sIspCapacity.bMonoSensor != 0)  # 判断是否为单色相机
        # 设置输出格式
        if monoCamera:
            mvsdk.CameraSetIspOutFormat(hCamera, mvsdk.CAMERA_MEDIA_TYPE_MONO8)
        else:
            mvsdk.CameraSetIspOutFormat(hCamera, mvsdk.CAMERA_MEDIA_TYPE_BGR8)
        mvsdk.CameraSetTriggerMode(hCamera, 0)  # 连续采集模式
        mvsdk.CameraSetAeState(hCamera, 0)      # 关闭自动曝光
        mvsdk.CameraSetExposureTime(hCamera, 3 * 1000)  # 30ms曝光
        mvsdk.CameraPlay(hCamera)               # 启动相机

        # ---------------------- 2. 启动相机取帧线程 ----------------------
        capture_thread = threading.Thread(
            target=camera_capture_thread,
            args=(hCamera, monoCamera, frame_queue, stop_flag),
            daemon=False  # 非守护线程，确保退出前释放资源
        )
        capture_thread.start()
        print("相机取帧线程已启动")

        # ---------------------- 3. 装甲板检测初始化 ----------------------
        detector = ArmorDetector()
        window_name = "Multi-Armor Detection (Industrial Camera)"
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(window_name, 850, 500)

        # 统计变量初始化
        current_selected_idx = 0  # 当前选中的装甲板索引
        start_time = time.time()
        interval = 3  # 统计间隔（秒）
        last_report_time = start_time
        window_red_counts = []  # 红色装甲板数量窗口
        window_blue_counts = []  # 蓝色装甲板数量窗口
        print(f"开始装甲板识别，每{interval}秒输出一次红蓝装甲板数量统计...")

        # ---------------------- 4. 主线程：帧处理+显示+交互 ----------------------
        while True:
            # 响应键盘退出（优先处理，避免阻塞）
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                print("收到退出指令，正在停止线程并释放资源...")
                stop_flag.set()  # 触发取帧线程退出
                break

            # 从队列取帧（非阻塞，无帧则跳过）
            try:
                frame = frame_queue.get(block=False)
            except queue.Empty:
                time.sleep(0.001)
                continue

            # 装甲板检测核心流程
            detector.load_img(frame)
            detect_status = detector.detect_all_colors()
            current_armors = detector._all_armors if detect_status == 0 else []
            current_armors = detector.match_tracks(current_armors)  # 跟踪匹配
            detector.draw_armor_by_color(current_armors)  # 绘制装甲板

            # 切换选中装甲板（A/D键）
            if key == ord('a') and current_armors:
                current_selected_idx = (current_selected_idx - 1) % len(current_armors)
            elif key == ord('d') and current_armors:
                current_selected_idx = (current_selected_idx + 1) % len(current_armors)

            # 统计当前帧装甲板数量
            current_red = sum(1 for armor in current_armors if armor.color == RED)
            current_blue = sum(1 for armor in current_armors if armor.color == BLUE)
            window_red_counts.append(current_red)
            window_blue_counts.append(current_blue)
            # 显示当前数量
            cv2.putText(frame, f"new - red: {current_red}, blue: {current_blue}",
                        (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, lineType=cv2.LINE_AA)

            # 每3秒输出众数统计
            if time.time() - last_report_time >= interval:
                red_mode = calculate_mode(window_red_counts)
                blue_mode = calculate_mode(window_blue_counts)
                elapsed = int(time.time() - start_time)
                print(f"[{elapsed}秒] 红色装甲板: {red_mode}, 蓝色装甲板: {blue_mode}")
                # 显示统计结果
                cv2.putText(frame, f"3s mode - red: {red_mode}, blue: {blue_mode}",
                            (20, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2, lineType=cv2.LINE_AA)
                # 重置统计窗口
                window_red_counts = []
                window_blue_counts = []
                last_report_time = time.time()

            # 绘制装甲板中心和ID
            for armor in current_armors:
                # 转换到原始图像坐标（加上ROI偏移）
                raw_center_x = int(armor.center[0] + 50)
                raw_center_y = int(armor.center[1] + 50)
                cv2.circle(frame, (raw_center_x, raw_center_y), 5, (0, 255, 255), -1)  # 中心圆点
                cv2.putText(frame, f"ID:{armor.track_id}",
                            (raw_center_x + 10, raw_center_y - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2, lineType=cv2.LINE_AA)

            # 叠加调试图像（ROI区域）
            if detector._debug_img is not None:
                x, y, w, h = detector._roi
                frame[y:y+h, x:x+w] = detector._debug_img

            # 绘制选中装甲板的瞄准星
            if current_armors:
                current_selected_idx %= len(current_armors)
                selected_armor = current_armors[current_selected_idx]
                left_center = selected_armor.light_centers[0]
                right_center = selected_armor.light_centers[1]
                # 计算装甲板中心（左右灯条中心平均）
                roi_center_x = (left_center[0] + right_center[0]) / 2
                roi_center_y = (left_center[1] + right_center[1]) / 2
                # 转换到原始图像坐标
                center_x = int(roi_center_x + 50)
                center_y = int(roi_center_y + 50)
                # 绘制十字准星
                line_len = 15
                line_thick = 3
                cv2.line(frame, (center_x - line_len, center_y), (center_x + line_len, center_y), (0, 255, 0), line_thick)
                cv2.line(frame, (center_x, center_y - line_len), (center_x, center_y + line_len), (0, 255, 0), line_thick)
                cv2.circle(frame, (center_x, center_y), 5, (0, 255, 255), -1)

            cv2.imshow(window_name, frame)

    except Exception as e:
        print(f"主线程异常：{str(e)}")
        stop_flag.set()  # 异常时触发线程停止
    finally:
        # ---------------------- 5. 资源释放 ----------------------
        # 等待取帧线程退出
        if capture_thread and capture_thread.is_alive():
            capture_thread.join(timeout=1)  # 最多等待2秒
        # 释放相机资源
        if hCamera != 0:
            mvsdk.CameraStop(hCamera)
            mvsdk.CameraUnInit(hCamera)
        # 释放OpenCV窗口资源
        cv2.destroyAllWindows()
        print("所有资源已释放（工业相机+OpenCV）")