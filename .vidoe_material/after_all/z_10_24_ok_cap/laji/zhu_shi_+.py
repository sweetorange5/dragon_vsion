# 导入计算机视觉库，用于图像处理（如滤波、二值化、绘制）、特征提取、窗口显示等
import cv2
# 导入数值计算库，用于矩阵运算、数组处理（如特征向量构建、协方差计算）
import numpy as np
# 导入数学函数库，用于距离计算（如欧氏距离）、角度转换等
import math
# 导入类型提示工具，明确函数参数和返回值的类型，提升代码可读性和稳定性
from typing import List, Tuple, Any, Optional
# 导入计数工具，用于统计3秒内装甲板数量的众数（出现最频繁的值）
from collections import Counter
# 导入时间工具，用于控制程序循环节奏、统计时间间隔（如3秒一次的数量统计）
import time
# 导入匈牙利算法工具，用于多目标跟踪中的帧间装甲板最优匹配
from scipy.optimize import linear_sum_assignment
# 导入工业相机SDK，用于相机设备枚举、初始化、图像采集等底层操作
import mvsdk
# 导入系统信息工具，用于识别当前操作系统（如Windows/Linux），处理帧翻转等系统差异
import platform
# 导入多线程管理工具，用于创建独立的相机取帧线程，避免阻塞主线程
import threading
# 导入线程安全队列，用于取帧线程与主线程之间的帧数据传递，防止数据竞争
import queue
# 导入枚举类工具，替代魔法值（如0/1代表红蓝），增强代码可读性和类型安全
from enum import Enum


# 定义装甲板颜色枚举类，统一颜色标识
class ArmorColor(Enum):
    BLUE = 0  # 蓝色装甲板，用0标识
    RED = 1  # 红色装甲板，用1标识


# 定义装甲板尺寸枚举类，统一尺寸标识
class ArmorSize(Enum):
    UNKNOWN = -1  # 未知尺寸（初始化时默认值）
    SMALL = 0  # 小型装甲板（通常对应机器人炮塔）
    BIG = 1  # 大型装甲板（通常对应机器人车身）


# 核心配置常量（全大写+下划线命名，区分变量，便于统一修改）
IOU_THRESHOLD = 0.1  # IOU（交并比）匹配阈值，用于判断两个装甲板是否为同一目标（重叠程度）
MAHAL_THRESHOLD = 50.0  # 马氏距离阈值，用于多目标跟踪中特征匹配的判定（衡量分布差异）
SIZE_CHANGE_THRESHOLD = 0.2  # 尺寸变化阈值，超过此值则认为不是同一跟踪目标
ANGLE_DIFF_THRESHOLD = 10.0  # 角度差异阈值，超过此值则认为不是同一跟踪目标
MAX_TRACK_AGE = 8  # 跟踪器最大存活帧数，超过此帧数未匹配则删除跟踪器
FRAME_QUEUE_MAXSIZE = 5  # 帧队列最大容量，避免帧堆积导致内存占用过高
ROI_OFFSET = 0  # 感兴趣区域（ROI）偏移量，去除图像边缘无效区域，减少计算量


# 工具函数集合类（无状态，仅包含静态方法，用于通用计算）
class ToolUtils:
    """工具函数集合：数学计算、特征匹配、统计辅助"""

    # 静态方法：计算两个装甲板的交并比（IOU），用于判断目标重叠程度
    @staticmethod
    def calculate_iou(armor1: "ArmorDescriptor", armor2: "ArmorDescriptor") -> float:
        # 获取装甲板1的外接矩形（x坐标、y坐标、宽度、高度）
        rect1 = cv2.boundingRect(np.array(armor1.vertex, dtype=np.int32))
        # 获取装甲板2的外接矩形
        rect2 = cv2.boundingRect(np.array(armor2.vertex, dtype=np.int32))
        # 解包两个矩形的参数
        x1, y1, w1, h1 = rect1
        x2, y2, w2, h2 = rect2

        # 计算两个矩形交集区域的左上角和右下角坐标
        inter_x1 = max(x1, x2)  # 交集左上角x（取两个矩形x的最大值）
        inter_y1 = max(y1, y2)  # 交集左上角y（取两个矩形y的最大值）
        inter_x2 = min(x1 + w1, x2 + w2)  # 交集右下角x（取两个矩形右边界的最小值）
        inter_y2 = min(y1 + h1, y2 + h2)  # 交集右下角y（取两个矩形下边界的最小值）
        # 计算交集面积（若交集不存在则为0）
        inter_area = max(0, inter_x2 - inter_x1) * max(0, inter_y2 - inter_y1)

        # 计算两个矩形的面积
        area1 = w1 * h1  # 装甲板1的面积
        area2 = w2 * h2  # 装甲板2的面积
        # 计算并集面积（并集=面积1+面积2-交集，避免重复计算）
        union_area = area1 + area2 - inter_area

        # 返回IOU值（交集/并集，范围0~1，值越大重叠度越高），并集为0时返回0
        return inter_area / union_area if union_area > 0 else 0.0

    # 静态方法：计算跟踪器预测特征与当前装甲板特征的马氏距离（衡量分布差异）
    @staticmethod
    def calculate_mahalanobis(track: "ArmorTrack", armor: "ArmorDescriptor") -> float:
        # 获取跟踪器预测的当前帧装甲板特征（基于历史帧运动趋势）
        pred_feature = track.predict_feature()
        # 构建当前装甲板的特征向量（中心x、中心y、宽度、高度、旋转角度）
        curr_feature = np.array([
            armor.center[0], armor.center[1],
            armor.dimension[0], armor.dimension[1],
            armor.angle
        ])
        # 计算当前特征与预测特征的差异向量
        diff = curr_feature - pred_feature

        # 获取跟踪器的特征协方差矩阵（用于马氏距离计算）
        cov = track.cov_matrix
        # 给协方差矩阵添加微小值（1e-6），避免矩阵奇异（不可逆）
        cov += np.eye(5) * 1e-6
        try:
            # 计算协方差矩阵的逆矩阵（马氏距离公式必需）
            inv_cov = np.linalg.inv(cov)
        except np.linalg.LinAlgError:
            # 若逆矩阵计算失败（如矩阵仍奇异），使用单位矩阵替代
            inv_cov = np.eye(5)

        # 计算马氏距离（sqrt(diff^T * inv_cov * diff)），返回距离值
        mahal_dist = np.sqrt(np.dot(np.dot(diff.T, inv_cov), diff))
        return mahal_dist

    # 静态方法：计算尺寸与角度的匹配得分（0~1，得分越高匹配度越高）
    @staticmethod
    def score_size_angle(track: "ArmorTrack", armor: "ArmorDescriptor") -> float:
        # 获取跟踪器最后一帧的特征（历史特征）
        last_feature = track.features[-1]
        # 提取上一帧装甲板的尺寸（宽度、高度）
        last_size = (last_feature[2], last_feature[3])
        # 提取上一帧装甲板的旋转角度
        last_angle = last_feature[4]

        # 计算当前装甲板与上一帧的宽度变化率（绝对值/上一帧宽度）
        w_ratio = abs(armor.dimension[0] - last_size[0]) / last_size[0]
        # 计算当前装甲板与上一帧的高度变化率
        h_ratio = abs(armor.dimension[1] - last_size[1]) / last_size[1]
        # 尺寸得分：变化率越小得分越高，超过阈值则得0分
        size_score = 1 - min(max(w_ratio, h_ratio) / SIZE_CHANGE_THRESHOLD, 1.0)

        # 计算当前装甲板与上一帧的角度差异（绝对值）
        angle_diff = abs(armor.angle - last_angle)
        # 角度得分：差异越小得分越高，超过阈值则得0分
        angle_score = 1 - min(angle_diff / ANGLE_DIFF_THRESHOLD, 1.0)

        # 返回尺寸得分与角度得分的平均值（综合得分）
        return (size_score + angle_score) / 2

    # 静态方法：计算灯条配对的匹配得分（0~1，得分越高匹配度越高）
    @staticmethod
    def score_light_pair(track: "ArmorTrack", armor: "ArmorDescriptor") -> float:
        # 获取跟踪器最后一帧的特征
        last_feature = track.features[-1]
        # 提取上一帧装甲板的中心坐标
        last_armor_center = (last_feature[0], last_feature[1])

        # 计算当前装甲板左灯条相对装甲板中心的X、Y偏移量
        curr_l_offset = (
            armor.light_centers[0][0] - armor.center[0],
            armor.light_centers[0][1] - armor.center[1]
        )
        # 计算当前装甲板右灯条相对装甲板中心的X、Y偏移量
        curr_r_offset = (
            armor.light_centers[1][0] - armor.center[0],
            armor.light_centers[1][1] - armor.center[1]
        )

        # 基于当前灯条偏移量，预测上一帧左灯条的中心坐标
        last_l_center = (
            last_armor_center[0] + curr_l_offset[0],
            last_armor_center[1] + curr_l_offset[1]
        )
        # 基于当前灯条偏移量，预测上一帧右灯条的中心坐标
        last_r_center = (
            last_armor_center[0] + curr_r_offset[0],
            last_armor_center[1] + curr_r_offset[1]
        )

        # 检查左右灯条顺序：左灯条X坐标必须小于右灯条（避免左右颠倒）
        if not (armor.light_centers[0][0] < armor.light_centers[1][0] and
                last_l_center[0] < last_r_center[0]):
            # 顺序错误，返回0分（不匹配）
            return 0.0

        # 计算当前左灯条与预测上一帧左灯条的欧氏距离
        dist_l = np.hypot(
            armor.light_centers[0][0] - last_l_center[0],
            armor.light_centers[0][1] - last_l_center[1]
        )
        # 计算当前右灯条与预测上一帧右灯条的欧氏距离
        dist_r = np.hypot(
            armor.light_centers[1][0] - last_r_center[0],
            armor.light_centers[1][1] - last_r_center[1]
        )
        # 计算当前左灯条与预测上一帧右灯条的交叉距离（用于判断是否混淆左右）
        dist_cross = np.hypot(
            armor.light_centers[0][0] - last_r_center[0],
            armor.light_centers[0][1] - last_r_center[1]
        )

        # 交叉距离检查：若左右灯条距离和≥2倍交叉距离，说明左右混淆，返回0分
        if dist_l + dist_r >= dist_cross * 2:
            return 0.0
        # 灯条配对得分：距离和越小得分越高，返回综合得分
        return 1 - (dist_l + dist_r) / (dist_cross * 2)

    # 静态方法：计算列表的众数（用于统计3秒内装甲板数量的最频繁值）
    @staticmethod
    def calculate_mode(numbers: List[int]) -> int:
        # 若列表为空（无数据），返回0
        if not numbers:
            return 0
        # 统计列表中每个数字出现的次数（键：数字，值：次数）
        counter = Counter(numbers)
        # 获取最大出现次数（众数的出现次数）
        max_count = max(counter.values())
        # 提取所有出现次数等于最大次数的数字（可能有多个众数）
        modes = [k for k, v in counter.items() if v == max_count]
        # 多众数时返回最小值，保证结果唯一
        return min(modes)


# 灯条特征描述类：封装单个灯条的几何特征，统一数据格式
class LightDescriptor:
    """灯条特征描述类：封装单个灯条的几何特征"""

    # 初始化方法：接收灯条旋转矩形参数，初始化灯条属性
    def __init__(self, light: Tuple[Tuple[float, float], Tuple[float, float], float]):
        self.width: float = light[1][0]  # 灯条宽度（旋转矩形的短边）
        self.length: float = light[1][1]  # 灯条长度（旋转矩形的长边）
        self.center: Tuple[float, float] = light[0]  # 灯条中心坐标 (x, y)
        self.angle: float = light[2]  # 灯条旋转角度（度，范围-90~90）
        self.area: float = self.width * self.length  # 灯条面积（宽度×长度）

    # 方法：返回灯条的旋转矩形参数（用于后续装甲板配对计算）
    def get_rotated_rect(self) -> Tuple[Tuple[float, float], Tuple[float, float], float]:
        return (self.center, (self.width, self.length), self.angle)


# 装甲板检测参数配置类：集中管理所有检测相关参数，便于调试和修改
class ArmorParam:
    """装甲板检测参数配置类：集中管理所有检测相关参数"""

    # 初始化方法：设置灯条检测和装甲板分类的默认参数
    def __init__(self):
        # ---------------------- 灯条检测参数 ----------------------
        self.brightness_threshold: int = 50  # 亮度阈值：用于灯条二值化分割（高于此值视为灯条）
        self.light_extend_ratio: float = 0.9  # 灯条扩展比例：扩展灯条区域，提高装甲板配对成功率
        self.light_min_area: float = 80.0  # 灯条最小面积：过滤面积过小的噪声区域
        self.light_max_ratio: float = 0.28  # 灯条最大宽长比：确保灯条为长条状（宽/长≤0.8）
        self.light_min_solidity: float = 0.5  # 灯条最小Solidity（轮廓面积/外接矩形面积）：过滤空心区域
        self.light_max_angle_diff: int = 10  # 灯条最大角度差：左右灯条角度差异上限（避免配对错误）
        self.light_max_height_diff_ratio: float = 0.8  # 灯条最大高度差比例：左右灯条长度差异上限
        self.light_max_y_diff_ratio: float = 2.0  # 灯条最大Y坐标差比例：允许灯条轻微上下偏移
        self.light_min_x_diff_ratio: float = 2.0  # 灯条最小X坐标差比例：避免灯条过近导致错误配对

        # ---------------------- 装甲板分类参数 ----------------------
        self.armor_big_ratio: float = 3.2  # 大型装甲板比例阈值（灯条中心距/灯条平均长度＞3.2为大型）
        self.armor_small_ratio: float = 2.0  # 小型装甲板比例阈值（2.0≤比例≤3.2为小型）
        self.armor_min_aspect_ratio: float = 2.0  # 装甲板最小宽高比：过滤非装甲板区域
        self.armor_max_aspect_ratio: float = 4.0  # 装甲板最大宽高比：过滤非装甲板区域
        self.area_normalized_base: float = 1000.0  # 面积归一化基准：用于计算装甲板尺寸得分


# 装甲板特征描述类：封装装甲板的所有特征信息，统一数据格式
class ArmorDescriptor:
    """装甲板特征描述类：封装装甲板的所有特征信息"""

    # 初始化方法：初始化装甲板所有属性的默认值
    def __init__(self):
        # 组成装甲板的左右灯条旋转矩形参数（None表示未初始化）
        self.light_pairs: List[Optional[Tuple[Tuple[float, float], Tuple[float, float], float]]] = [None, None]
        self.size_score: float = 0.0  # 尺寸得分：装甲板匹配的优先级依据（面积越大得分越高）
        self.rotation_score: float = 0.0  # 旋转得分：装甲板规则程度的依据（越规则得分越高）
        self.vertex: List[Tuple[float, float]] = [(0.0, 0.0)] * 4  # 装甲板四个顶点坐标（顺时针顺序）
        self.front_img: Optional[np.ndarray] = None  # 装甲板正面图（透视变换后，用于后续识别）
        self.size: ArmorSize = ArmorSize.UNKNOWN  # 装甲板尺寸类型（默认未知）
        self.color: Optional[ArmorColor] = None  # 装甲板颜色（默认未设置）
        self.temp_id: str = ""  # 临时ID（调试用，格式：颜色值_中心X_中心Y）
        self.center: Tuple[float, float] = (0.0, 0.0)  # 装甲板中心坐标（四个顶点的平均坐标）
        self.dimension: Tuple[float, float] = (0.0, 0.0)  # 装甲板尺寸（宽度、高度）
        self.angle: float = 0.0  # 装甲板旋转角度（左右灯条角度的平均值）
        self.light_centers: List[Tuple[float, float]] = [(0.0, 0.0), (0.0, 0.0)]  # 左右灯条中心坐标
        self.track_id: int = -1  # 跟踪ID（多帧关联用，-1表示未分配）

    # 方法：初始化装甲板特征（基于左右灯条和检测参数）
    def initialize(
            self,
            left_light: LightDescriptor,
            right_light: LightDescriptor,
            armor_size: ArmorSize,
            gray_img: np.ndarray,
            rotation_score: float,
            param: ArmorParam,
            color: ArmorColor
    ):
        # 记录左右灯条的旋转矩形参数
        self.light_pairs[0] = left_light.get_rotated_rect()
        self.light_pairs[1] = right_light.get_rotated_rect()

        # 扩展灯条区域（长度×2），便于后续提取完整的装甲板区域
        ex_l_size = (int(self.light_pairs[0][1][0]), int(self.light_pairs[0][1][1]) * 2)
        ex_r_size = (int(self.light_pairs[1][1][0]), int(self.light_pairs[1][1][1]) * 2)
        # 构建扩展后的灯条旋转矩形
        ex_l_light = (self.light_pairs[0][0], ex_l_size, self.light_pairs[0][2])
        ex_r_light = (self.light_pairs[1][0], ex_r_size, self.light_pairs[1][2])

        # 计算扩展后灯条的四个顶点
        pts_l = self.get_rotated_rect_points(ex_l_light)
        pts_r = self.get_rotated_rect_points(ex_r_light)
        # 确定装甲板的四个顶点（顺时针顺序：左下、右下、右上、左上）
        self.vertex = [pts_l[2], pts_r[1], pts_r[0], pts_l[3]]

        # 赋值装甲板基础属性
        self.size = armor_size  # 尺寸类型（大/小）
        self.rotation_score = rotation_score  # 旋转得分
        self.color = color  # 颜色（红/蓝）

        # 提取装甲板正面图（通过透视变换将倾斜装甲板转为正视图）
        self.get_front_img(gray_img)

        # 计算装甲板面积（基于顶点轮廓）
        armor_area = cv2.contourArea(np.array(self.vertex))
        # 面积归一化（除以基准面积）
        normalized_area = armor_area / param.area_normalized_base
        # 计算尺寸得分（指数函数，面积越大得分越高）
        self.size_score = math.exp(normalized_area)

        # 计算装甲板中心坐标（四个顶点X、Y坐标的平均值）
        self.center = (np.mean([v[0] for v in self.vertex]), np.mean([v[1] for v in self.vertex]))
        # 计算装甲板尺寸（宽度：左下-右下距离；高度：右下-右上距离）
        self.dimension = (
            np.linalg.norm(np.array(self.vertex[0]) - np.array(self.vertex[1])),
            np.linalg.norm(np.array(self.vertex[1]) - np.array(self.vertex[2]))
        )
        # 计算装甲板旋转角度（左右灯条角度的平均值）
        self.angle = (self.light_pairs[0][2] + self.light_pairs[1][2]) / 2
        # 记录左右灯条中心坐标
        self.light_centers = [self.light_pairs[0][0], self.light_pairs[1][0]]
        # 生成临时ID（调试用）
        self.temp_id = f"{color.value}_{int(self.center[0])}_{int(self.center[1])}"

    # 静态方法：计算旋转矩形的四个顶点坐标（顺时针顺序）
    @staticmethod
    def get_rotated_rect_points(rot_rect: Tuple[Tuple[float, float], Tuple[float, float], float]) -> List[
        Tuple[float, float]]:
        # 使用OpenCV函数获取旋转矩形的四个顶点
        box = cv2.boxPoints(rot_rect)
        # 转换为元组列表并返回
        return [(p[0], p[1]) for p in box]

    # 方法：通过透视变换提取装甲板正面图（将倾斜装甲板转为正视图）
    def get_front_img(self, gray_img: np.ndarray):
        # 解包装甲板四个顶点（左下、右下、右上、左上）
        tl, tr, br, bl = self.vertex
        # 根据装甲板尺寸设置正面图分辨率（大型：92×50，小型：50×50）
        if self.size == ArmorSize.BIG:
            width, height = 92, 50
        else:
            width, height = 50, 50

        # 定义透视变换的源点（装甲板顶点）和目标点（正面图顶点）
        src = np.float32([tl, tr, br, bl])  # 源点：装甲板的四个顶点
        dst = np.float32([[0, 0], [width, 0], [width, height], [0, height]])  # 目标点：正面图的四个顶点
        # 计算透视变换矩阵
        persp_mat = cv2.getPerspectiveTransform(src, dst)
        # 应用透视变换，得到装甲板正面图
        self.front_img = cv2.warpPerspective(gray_img, persp_mat, (width, height))

    # 方法：清空装甲板特征（用于重置或重新初始化）
    def clear(self):
        self.size_score = 0.0  # 重置尺寸得分
        self.rotation_score = 0.0  # 重置旋转得分
        self.vertex = [(0.0, 0.0)] * 4  # 重置顶点坐标
        self.size = ArmorSize.UNKNOWN  # 重置尺寸类型
        self.color = None  # 重置颜色
        self.track_id = -1  # 重置跟踪ID


# 装甲板跟踪器类：负责单目标的多帧关联与预测，实现稳定跟踪
class ArmorTrack:
    """装甲板跟踪器类：负责单目标的多帧关联与预测"""

    # 初始化方法：基于第一帧检测到的装甲板创建跟踪器
    def __init__(self, armor: ArmorDescriptor, track_id: int):
        self.track_id: int = track_id  # 跟踪器唯一ID（用于区分不同目标）
        self.color: ArmorColor = armor.color  # 装甲板颜色（跟踪期间不变）
        self.age: int = 0  # 跟踪持续帧数（记录跟踪了多少帧）
        self.missed_count: int = 0  # 未匹配帧数（超过阈值则删除跟踪器）
        # 历史特征列表：存储最近10帧的特征（中心x、y，宽、高，角度）
        self.features: List[np.ndarray] = [
            np.array([
                armor.center[0], armor.center[1],
                armor.dimension[0], armor.dimension[1],
                armor.angle
            ])
        ]
        self.cov_matrix: np.ndarray = None  # 特征协方差矩阵（用于马氏距离计算）
        self.update_cov_matrix()  # 初始化协方差矩阵

    # 方法：更新跟踪器（当当前帧检测到匹配的装甲板时）
    def update(self, armor: ArmorDescriptor):
        self.age += 1  # 跟踪持续帧数+1
        self.missed_count = 0  # 未匹配帧数重置为0（成功匹配）

        # 构建当前帧装甲板的特征向量
        new_feature = np.array([
            armor.center[0], armor.center[1],
            armor.dimension[0], armor.dimension[1],
            armor.angle
        ])
        # 将新特征添加到历史列表
        self.features.append(new_feature)
        # 限制历史特征列表长度为10（仅保留最近10帧，减少计算量）
        if len(self.features) > 10:
            self.features.pop(0)

        # 更新特征协方差矩阵（基于最新的历史特征）
        self.update_cov_matrix()

    # 方法：更新特征协方差矩阵（基于历史特征计算）
    def update_cov_matrix(self):
        # 若历史特征≥3帧，计算协方差矩阵（样本量足够，结果更可靠）
        if len(self.features) >= 3:
            # 计算协方差矩阵（特征维度为5，矩阵大小5×5）
            self.cov_matrix = np.cov(np.array(self.features).T)
        else:
            # 若特征不足3帧，使用单位矩阵×100替代（避免计算错误）
            self.cov_matrix = np.eye(5) * 100

    # 方法：预测当前帧的装甲板特征（基于前两帧的运动趋势）
    def predict_feature(self) -> np.ndarray:
        # 若历史特征不足2帧，直接返回最后一帧特征（无法预测）
        if len(self.features) < 2:
            return self.features[-1]
        # 计算前两帧特征的增量（运动趋势）
        delta = self.features[-1] - self.features[-2]
        # 预测当前帧特征（上一帧特征+增量）
        return self.features[-1] + delta


# 工业相机采集管理器类：封装相机初始化、取帧、资源释放，支持上下文管理
class CameraCapture:
    """工业相机采集管理器：封装相机初始化、取帧、资源释放"""

    # 初始化方法：接收帧队列，用于传递采集到的帧
    def __init__(self, frame_queue: queue.Queue):
        self.__frame_queue: queue.Queue = frame_queue  # 帧传递队列（线程安全）
        self.__h_camera: int = 0  # 相机句柄（SDK识别相机的唯一标识）
        self.__stop_flag: threading.Event = threading.Event()  # 线程停止信号（默认未触发）
        self.__capture_thread: Optional[threading.Thread] = None  # 相机取帧线程
        self.__is_mono: bool = False  # 是否为单色相机（True：灰度图，False：彩色图）
        self.__frame_buffer: Optional[Any] = None  # 帧缓冲区（避免频繁内存分配）

    # 上下文管理器进入方法：初始化相机并启动取帧线程
    def __enter__(self) -> "CameraCapture":
        self._init_camera()  # 初始化相机
        self._start_capture_thread()  # 启动取帧线程
        return self

    # 上下文管理器退出方法：停止取帧线程并释放相机资源
    def __exit__(self, exc_type: Optional[type], exc_val: Optional[Exception], exc_tb: Optional[Any]):
        self._stop_capture_thread()  # 停止取帧线程
        self._release_camera()  # 释放相机资源

    # 方法：初始化相机（枚举设备、配置参数、分配缓冲区）
    def _init_camera(self):
        # 枚举所有已连接的工业相机设备
        dev_list = mvsdk.CameraEnumerateDevice()
        # 获取相机设备数量
        dev_count = len(dev_list)
        # 若未检测到相机，抛出运行时错误
        if dev_count < 1:
            raise RuntimeError("未检测到工业相机设备！")

        # 打印相机列表，供用户选择（单设备自动选0，多设备手动输入）
        print("检测到的相机列表：")
        for i, dev_info in enumerate(dev_list):
            # 打印相机编号、名称、端口类型
            print(f"{i}: {dev_info.GetFriendlyName()} ({dev_info.GetPortType()})")
        # 选择相机编号（单设备默认0，多设备手动输入）
        selected_idx = 0 if dev_count == 1 else int(input("请选择相机编号："))
        # 获取选中的相机设备信息
        dev_info = dev_list[selected_idx]

        # 初始化相机（获取相机句柄）
        self.__h_camera = mvsdk.CameraInit(dev_info, -1, -1)
        # 获取相机能力信息（如分辨率范围、是否为单色相机）
        cap = mvsdk.CameraGetCapability(self.__h_camera)
        # 判断相机是否为单色相机（bMonoSensor=1表示单色）
        self.__is_mono = (cap.sIspCapacity.bMonoSensor != 0)

        # 设置相机输出图像格式（单色：Mono8，彩色：BGR8）
        if self.__is_mono:
            mvsdk.CameraSetIspOutFormat(self.__h_camera, mvsdk.CAMERA_MEDIA_TYPE_MONO8)
        else:
            mvsdk.CameraSetIspOutFormat(self.__h_camera, mvsdk.CAMERA_MEDIA_TYPE_BGR8)

        # 配置相机采集参数
        mvsdk.CameraSetTriggerMode(self.__h_camera, 0)  # 设置为连续采集模式（非触发模式）
        mvsdk.CameraSetAeState(self.__h_camera, 0)  # 关闭自动曝光（手动控制曝光时间）
        mvsdk.CameraSetExposureTime(self.__h_camera, 3 * 1000)  # 设置曝光时间为30ms（单位：微秒）
        mvsdk.CameraPlay(self.__h_camera)  # 启动相机采集

        # 计算帧缓冲区大小（基于相机最大分辨率）
        max_width = cap.sResolutionRange.iWidthMax  # 相机最大宽度
        max_height = cap.sResolutionRange.iHeightMax  # 相机最大高度
        # 缓冲区大小 = 宽×高×通道数（单色1通道，彩色3通道）
        buffer_size = max_width * max_height * (1 if self.__is_mono else 3)
        # 分配16字节对齐的帧缓冲区（避免内存访问错误）
        self.__frame_buffer = mvsdk.CameraAlignMalloc(buffer_size, 16)
        # 打印初始化完成信息
        print("相机初始化完成，帧缓冲区已分配")

    # 方法：启动相机取帧线程（独立于主线程，避免阻塞）
    def _start_capture_thread(self):
        # 创建取帧线程（目标函数：_capture_loop，传递必要参数）
        self.__capture_thread = threading.Thread(
            target=self._capture_loop,
            args=(self.__h_camera, self.__is_mono, self.__frame_queue, self.__stop_flag),
            daemon=False  # 非守护线程：确保退出前释放资源
        )
        # 启动线程
        self.__capture_thread.start()
        # 打印线程启动信息
        print("相机取帧线程已启动")

    # 方法：停止相机取帧线程（安全退出）
    def _stop_capture_thread(self):
        # 若线程存在且正在运行
        if self.__capture_thread and self.__capture_thread.is_alive():
            self.__stop_flag.set()  # 触发线程停止信号
            self.__capture_thread.join(timeout=2)  # 等待线程退出（最多2秒）
            # 打印线程停止信息
            print("相机取帧线程已停止")

    # 方法：释放相机资源（停止采集、释放缓冲区、注销相机）
    def _release_camera(self):
        # 若相机句柄有效（已初始化）
        if self.__h_camera != 0:
            mvsdk.CameraStop(self.__h_camera)  # 停止相机采集
            mvsdk.CameraUnInit(self.__h_camera)  # 注销相机（释放句柄）
            # 打印相机资源释放信息
            print("相机资源已释放")

        # 若帧缓冲区已分配
        if self.__frame_buffer is not None:
            mvsdk.CameraAlignFree(self.__frame_buffer)  # 释放帧缓冲区
            # 打印缓冲区释放信息
            print("帧缓冲区已释放")

    # 方法：相机取帧循环（线程执行函数，持续采集并推送帧到队列）
    def _capture_loop(
            self,
            h_camera: int,
            is_mono: bool,
            frame_queue: queue.Queue,
            stop_flag: threading.Event
    ):
        # 循环取帧，直到收到停止信号
        while not stop_flag.is_set():
            try:
                # 从相机获取一帧图像（超时200ms，避免永久阻塞）
                raw_data, frame_head = mvsdk.CameraGetImageBuffer(h_camera, 200)
                # 对原始图像进行ISP处理（转为BGR/灰度格式，存储到帧缓冲区）
                mvsdk.CameraImageProcess(h_camera, raw_data, self.__frame_buffer, frame_head)
                # 释放原始图像缓冲区（避免内存泄漏）
                mvsdk.CameraReleaseImageBuffer(h_camera, raw_data)

                # Windows系统特殊处理：帧翻转（Linux无需，硬件驱动差异）
                if platform.system() == "Windows":
                    # 垂直翻转帧缓冲区中的图像（参数1表示垂直翻转）
                    mvsdk.CameraFlipFrameBuffer(self.__frame_buffer, frame_head, 2)

                # 将帧缓冲区数据转为numpy数组（OpenCV可处理的格式）
                # 构建与帧字节数匹配的c_ubyte数组
                frame_data = (mvsdk.c_ubyte * frame_head.uBytes).from_address(self.__frame_buffer)
                # 从c_ubyte数组转为numpy数组（uint8类型）
                frame = np.frombuffer(frame_data, dtype=np.uint8)
                # 调整数组形状为（高度, 宽度, 通道数）
                frame_shape = (
                    frame_head.iHeight,  # 图像高度
                    frame_head.iWidth,  # 图像宽度
                    # 通道数：单色1通道，彩色3通道
                    1 if frame_head.uiMediaType == mvsdk.CAMERA_MEDIA_TYPE_MONO8 else 3
                )
                # 重塑numpy数组为图像格式
                frame = frame.reshape(frame_shape)

                # 将图像缩放到640×480（减少后续检测计算量）
                frame = cv2.resize(frame, (640, 480), interpolation=cv2.INTER_LINEAR)

                # 管理帧队列：满时丢弃旧帧，保留最新帧
                if not frame_queue.full():
                    # 队列未满，直接放入新帧（非阻塞）
                    frame_queue.put(frame, block=False)
                else:
                    # 队列已满，先移除最旧帧，再放入新帧
                    frame_queue.get(block=False)
                    frame_queue.put(frame, block=False)

            # 捕获相机SDK抛出的异常
            except mvsdk.CameraException as e:
                # 区分异常类型：取帧超时（正常现象，忽略）
                if e.error_code == mvsdk.CAMERA_STATUS_TIME_OUT:
                    time.sleep(0.001)  # 短暂休眠，降低CPU占用
                # 相机设备断开连接（严重错误，触发停止信号）
                elif e.error_code == mvsdk.CAMERA_STATUS_DEVICE_DISCONNECTED:
                    print(f"相机异常：设备已断开连接（错误码：{e.error_code}）")
                    stop_flag.set()
                # 其他相机异常（打印错误信息）
                else:
                    print(f"相机异常（错误码：{e.error_code}）：{e.message}")
                    time.sleep(0.001)
            # 捕获其他未知异常（打印错误信息）
            except Exception as e:
                print(f"帧处理异常：{str(e)}")
                time.sleep(0.001)


# 装甲板数量统计器类：定时计算3秒内装甲板数量的众数并输出
class StatisticsHandler:
    """装甲板数量统计器：定时计算众数并输出统计结果"""

    # 初始化方法：设置统计间隔（默认3秒）
    def __init__(self, interval: int = 3):
        self.__interval: int = interval  # 统计间隔（秒）
        self.__last_report_time: float = time.time()  # 上一次统计时间（初始为当前时间）
        self.__red_counts: List[int] = []  # 红色装甲板数量缓存（存储每帧数量）
        self.__blue_counts: List[int] = []  # 蓝色装甲板数量缓存（存储每帧数量）

    # 方法：添加当前帧的装甲板数量到缓存
    def add_count(self, red_num: int, blue_num: int):
        self.__red_counts.append(red_num)  # 追加红色装甲板数量
        self.__blue_counts.append(blue_num)  # 追加蓝色装甲板数量

    # 方法：定时计算并输出统计结果（众数），返回最新统计值
    def get_latest_stats(self) -> Tuple[Optional[int], Optional[int]]:
        # 获取当前时间
        current_time = time.time()
        # 若未到统计间隔（当前时间-上次统计时间＜间隔），返回None
        if current_time - self.__last_report_time < self.__interval:
            return None, None

        # 计算红色装甲板数量的众数（调用工具函数）
        red_mode = ToolUtils.calculate_mode(self.__red_counts)
        # 计算蓝色装甲板数量的众数（调用工具函数）
        blue_mode = ToolUtils.calculate_mode(self.__blue_counts)
        # 计算距离上次统计的时间（秒，取整）
        elapsed = int(current_time - self.__last_report_time)

        # 打印统计结果（格式：[时间] 红色数量: X, 蓝色数量: Y）
        print(f"[{elapsed}秒] 红色装甲板数量: {red_mode}, 蓝色装甲板数量: {blue_mode}")

        # 重置数量缓存（为下一次统计做准备）
        self.__red_counts = []
        self.__blue_counts = []
        # 更新上次统计时间为当前时间
        self.__last_report_time = current_time

        # 返回红色和蓝色装甲板的众数
        return red_mode, blue_mode


# 装甲板检测器类：实现从图像到装甲板检测的完整流程（核心业务逻辑）
class ArmorDetector:
    """装甲板检测器类：实现从图像到装甲板检测的完整流程"""

    # 初始化方法：初始化检测器的属性
    def __init__(self):
        # ---------------------- 图像与区域变量 ----------------------
        self.__original_image: Optional[np.ndarray] = None  # 原始输入图像（BGR格式）
        self.__roi: Tuple[int, int, int, int] = (0, 0, 0, 0)  # 感兴趣区域（x, y, 宽, 高）
        self.__roi_image: Optional[np.ndarray] = None  # ROI区域图像（裁剪后的图像）
        self.__debug_image: Optional[np.ndarray] = None  # 调试图像（绘制灯条、装甲板等中间结果）

        # ---------------------- 配置与结果变量 ----------------------
        self.__detect_param: ArmorParam = ArmorParam()  # 检测参数配置（实例化参数类）
        self.__all_armors: List[ArmorDescriptor] = []  # 当前帧检测到的所有装甲板

        # ---------------------- 跟踪器变量 ----------------------
        self.__trackers: List[ArmorTrack] = []  # 所有活跃的装甲板跟踪器
        self.__next_track_id: int = 0  # 下一个可用的跟踪ID（递增分配）

    # 只读属性：获取当前帧检测到的所有装甲板（返回副本，避免外部修改）
    @property
    def all_armors(self) -> List[ArmorDescriptor]:
        return self.__all_armors.copy()

    # 只读属性：获取调试图像（返回副本，避免外部修改）
    @property
    def debug_image(self) -> Optional[np.ndarray]:
        return self.__debug_image.copy() if self.__debug_image is not None else None

    # 方法：加载输入图像并设置感兴趣区域（ROI）
    def load_image(self, img: np.ndarray):
        # 保存原始图像的副本
        self.__original_image = img.copy()
        # 获取原始图像的高度和宽度
        height, width = self.__original_image.shape[:2]

        # 计算感兴趣区域（ROI）：去除边缘ROI_OFFSET像素（默认50）
        self.__roi = (
            ROI_OFFSET,  # ROI左上角X坐标
            ROI_OFFSET,  # ROI左上角Y坐标
            width - 2 * ROI_OFFSET,  # ROI宽度（原始宽度-2×偏移）
            height - 2 * ROI_OFFSET  # ROI高度（原始高度-2×偏移）
        )
        # 解包ROI参数
        x, y, w, h = self.__roi
        # 裁剪原始图像，得到ROI区域图像
        self.__roi_image = self.__original_image[y:y + h, x:x + w].copy()
        # 初始化调试图像（以ROI图像为基础，后续绘制中间结果）
        self.__debug_image = self.__roi_image.copy()

    # 方法：按颜色分离图像通道（突出目标颜色的灯条）
    def _separate_color_channel(self, color: ArmorColor) -> np.ndarray:
        # 拆分ROI图像的B、G、R三个通道（OpenCV图像格式为BGR）
        channels = cv2.split(self.__roi_image)
        if color == ArmorColor.RED:
            # 红色灯条：用红色通道（channels[2]）减去蓝色通道（channels[0]），突出红色区域
            return cv2.subtract(channels[2], channels[0])
        else:
            # 蓝色灯条：用蓝色通道（channels[0]）减去红色通道（channels[2]），突出蓝色区域
            return cv2.subtract(channels[0], channels[2])

    # 方法：图像预处理（滤波→二值化→形态学操作），突出灯条区域
    def _preprocess_image(self, gray_img: np.ndarray, color: ArmorColor) -> np.ndarray:
        # 1. 高斯滤波：5×5卷积核，标准差0，去除高频噪声（避免灯条边缘毛刺）
        gray_img = cv2.GaussianBlur(gray_img, (5, 5), 0)

        # 2. 二值化：高于亮度阈值的区域设为255（白），低于设为0（黑），提取灯条
        _, bin_img = cv2.threshold(
            gray_img,  # 输入灰度图
            self.__detect_param.brightness_threshold,  # 亮度阈值（默认50）
            255,  # 最大值（高于阈值的像素值）
            cv2.THRESH_BINARY  # 二值化类型（高于阈值设为最大值）
        )

        # 3. 形态学操作：根据颜色调整卷积核，去除噪声并强化灯条
        if color == ArmorColor.RED:
            # 红色灯条：闭运算核（3×5），开运算核（3×4）
            close_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 5))
            open_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 4))
        else:
            # 蓝色灯条：闭运算核（5×5），开运算核（3×4）
            close_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
            open_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 4))

        # 闭运算：先膨胀后腐蚀，填充灯条内部的小空隙
        bin_img = cv2.morphologyEx(bin_img, cv2.MORPH_CLOSE, close_kernel, iterations=1)
        # 开运算：先腐蚀后膨胀，去除灯条外部的小噪声点
        bin_img = cv2.morphologyEx(bin_img, cv2.MORPH_OPEN, open_kernel, iterations=1)
        # 膨胀：扩大灯条区域，强化灯条轮廓
        bin_img = cv2.dilate(bin_img, close_kernel, iterations=1)
        # 腐蚀：收缩灯条区域，去除边缘毛刺（红色2次，蓝色1次）
        bin_img = cv2.erode(bin_img, close_kernel, iterations=2 if color == ArmorColor.RED else 1)

        # 返回预处理后的二值化图像
        return bin_img

    # 方法：轮廓过滤，从二值化图像中提取符合灯条特征的轮廓
    def _filter_light_contours(self, bin_img: np.ndarray) -> List[LightDescriptor]:
        # 存储符合条件的灯条列表
        light_list = []
        # 查找二值化图像中的所有外部轮廓（忽略内部轮廓，减少计算）
        contours, _ = cv2.findContours(bin_img.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        # 在调试图像上绘制所有轮廓（绿色，线宽1，用于调试）
        cv2.drawContours(self.__debug_image, contours, -1, (0, 255, 0), 1)

        # 遍历每个轮廓，筛选符合灯条特征的轮廓
        for contour in contours:
            # 1. 面积过滤：计算轮廓面积，小于最小面积则视为噪声
            contour_area = cv2.contourArea(contour)
            if contour_area < self.__detect_param.light_min_area:
                continue

            # 2. 轮廓点数过滤：点数过少无法拟合旋转矩形，跳过
            if len(contour) < 5:
                continue

            # 3. 拟合旋转矩形：将轮廓拟合为旋转矩形（中心、尺寸、角度）
            light_rot_rect = cv2.fitEllipse(contour)
            # 转换为列表，便于后续修改（元组不可修改）
            rot_rect_list = [list(light_rot_rect[0]), list(light_rot_rect[1]), light_rot_rect[2]]
            # 标准化旋转矩形（统一角度范围和宽长比）
            self._adjust_rotated_rect(rot_rect_list)

            # 解包旋转矩形的尺寸（宽度、高度）
            width, height = rot_rect_list[1]
            # 4. 宽长比过滤：灯条需为长条状，宽/长＞最大比例则跳过
            if width / height > self.__detect_param.light_max_ratio:
                continue

            # 5. Solidity过滤：计算轮廓面积与外接矩形面积的比值，过低则为空心区域
            if contour_area / (width * height) < self.__detect_param.light_min_solidity:
                continue

            # 6. 扩展灯条区域：按扩展比例调整灯条尺寸（提高后续装甲板配对成功率）
            rot_rect_list[1] = (
                width * self.__detect_param.light_extend_ratio,
                height * self.__detect_param.light_extend_ratio
            )
            # 转换为元组（符合LightDescriptor的参数要求）
            adjusted_rect = (tuple(rot_rect_list[0]), tuple(rot_rect_list[1]), rot_rect_list[2])
            # 创建灯条特征描述符，添加到灯条列表
            light_list.append(LightDescriptor(adjusted_rect))

        # 返回符合条件的灯条列表
        return light_list

    # 方法：灯条配对，将符合条件的左右灯条组合为装甲板
    def _match_armors_from_lights(self, light_list: List[LightDescriptor], color: ArmorColor) -> List[ArmorDescriptor]:
        # 存储配对成功的装甲板列表
        armors = []
        # 若灯条列表为空，直接返回空列表
        if not light_list:
            return armors

        # 按灯条中心X坐标排序（从左到右），便于从左到右配对
        light_list.sort(key=lambda x: x.center[0])
        # 标记灯条是否已配对（避免重复配对）
        is_matched = [False] * len(light_list)

        # 遍历每个灯条作为左灯条，寻找右侧匹配的右灯条
        for left_idx in range(len(light_list)):
            # 若左灯条已配对，跳过
            if is_matched[left_idx]:
                continue
            # 获取左灯条
            left_light = light_list[left_idx]

            # 遍历左灯条右侧的灯条，寻找匹配的右灯条
            for right_idx in range(left_idx + 1, len(light_list)):
                # 若右灯条已配对，跳过
                if is_matched[right_idx]:
                    continue
                # 获取右灯条
                right_light = light_list[right_idx]

                # 1. 角度差异检查：左右灯条角度差异＞阈值，跳过
                angle_diff = abs(left_light.angle - right_light.angle)
                if angle_diff > self.__detect_param.light_max_angle_diff:
                    continue

                # 2. 长度差异检查：左右灯条长度差异比例＞阈值，跳过
                max_len = max(left_light.length, right_light.length)
                len_diff_ratio = abs(left_light.length - right_light.length) / max_len
                if len_diff_ratio > self.__detect_param.light_max_height_diff_ratio:
                    continue

                # 3. 距离与比例检查：确保符合装甲板的宽高比要求
                # 计算左右灯条中心的欧氏距离
                center_dist = math.hypot(
                    left_light.center[0] - right_light.center[0],
                    left_light.center[1] - right_light.center[1]
                )
                # 计算左右灯条的平均长度
                mean_len = (left_light.length + right_light.length) / 2
                # 计算左右灯条Y坐标差比例（Y差/平均长度）
                y_diff_ratio = abs(left_light.center[1] - right_light.center[1]) / mean_len
                # 计算左右灯条X坐标差比例（X差/平均长度）
                x_diff_ratio = abs(left_light.center[0] - right_light.center[0]) / mean_len
                # 计算装甲板宽高比（灯条中心距/平均长度）
                armor_aspect_ratio = center_dist / mean_len

                # 若Y差比例过大、X差比例过小、宽高比超出范围，跳过
                if (y_diff_ratio > self.__detect_param.light_max_y_diff_ratio or
                        x_diff_ratio < self.__detect_param.light_min_x_diff_ratio or
                        armor_aspect_ratio < self.__detect_param.armor_min_aspect_ratio or
                        armor_aspect_ratio > self.__detect_param.armor_max_aspect_ratio):
                    continue

                # 4. 判定装甲板尺寸类型（大/小）
                if armor_aspect_ratio > self.__detect_param.armor_big_ratio:
                    armor_size = ArmorSize.BIG  # 大型装甲板
                else:
                    armor_size = ArmorSize.SMALL  # 小型装甲板

                # 5. 计算旋转得分（衡量装甲板规则程度，值越大越规则）
                # 计算比例偏移量（与标准比例的差异）
                ratio_offset = max(
                    self.__detect_param.armor_big_ratio - armor_aspect_ratio, 0
                ) if armor_size == ArmorSize.BIG else max(
                    self.__detect_param.armor_small_ratio - armor_aspect_ratio, 0
                )
                # 旋转得分：比例偏移和Y差越小，得分越高（负的平方和）
                rotation_score = -(ratio_offset ** 2 + y_diff_ratio ** 2)

                # 6. 初始化装甲板特征
                armor = ArmorDescriptor()
                armor.initialize(
                    left_light=left_light,  # 左灯条
                    right_light=right_light,  # 右灯条
                    armor_size=armor_size,  # 尺寸类型
                    gray_img=self._separate_color_channel(color),  # 颜色分离后的灰度图
                    rotation_score=rotation_score,  # 旋转得分
                    param=self.__detect_param,  # 检测参数
                    color=color  # 装甲板颜色
                )
                # 将初始化后的装甲板添加到列表
                armors.append(armor)

                # 标记左右灯条为已配对
                is_matched[left_idx] = True
                is_matched[right_idx] = True
                # 找到匹配的右灯条，跳出当前循环，继续下一个左灯条
                break

        # 返回配对成功的装甲板列表
        return armors

    # 方法：标准化旋转矩形（统一角度范围-45~45度，确保宽＜长）
    def _adjust_rotated_rect(self, rot_rect: List[Any]):
        # 解包旋转矩形的角度和尺寸
        angle = rot_rect[2]
        width, height = rot_rect[1]

        # 标准化角度范围到-90~90度（OpenCV拟合的角度范围可能超出）
        while angle >= 90.0:
            angle -= 180.0
        while angle < -90.0:
            angle += 180.0

        # 调整宽长比：确保宽度＜长度（角度＞45或＜-45时交换宽高）
        if angle >= 45.0:
            # 角度≥45度，交换宽高，角度减90度（转为-45~45度）
            rot_rect[1] = (height, width)
            angle -= 90.0
        elif angle < -45.0:
            # 角度＜-45度，交换宽高，角度加90度（转为-45~45度）
            rot_rect[1] = (height, width)
            angle += 90.0

        # 更新旋转矩形的角度
        rot_rect[2] = angle

    # 方法：在调试图像上绘制灯条（用于调试）
    def _draw_lights(self, light_list: List[LightDescriptor], color: ArmorColor):
        # 根据颜色设置灯条绘制颜色（红色灯条：绿色，蓝色灯条：橙色）
        draw_color = (0, 255, 0) if color == ArmorColor.RED else (0, 160, 255)
        # 遍历每个灯条，绘制旋转矩形
        for light in light_list:
            # 获取灯条的旋转矩形参数
            rot_rect = light.get_rotated_rect()
            # 计算旋转矩形的四个顶点（转为int32类型，OpenCV要求）
            points = cv2.boxPoints(rot_rect).astype(np.int32).reshape((-1, 1, 2))
            # 在调试图像上绘制灯条矩形（闭合多边形，颜色，线宽2）
            cv2.polylines(self.__debug_image, [points], True, draw_color, 2, lineType=cv2.LINE_AA)

    # 方法：在调试图像上绘制装甲板（边框+标签，用于调试）
    def _draw_armors(self, armors: List[ArmorDescriptor]):
        # 遍历每个装甲板，绘制边框和标签
        for armor in armors:
            # 根据装甲板颜色设置绘制颜色（红色：红，蓝色：蓝）
            draw_color = (0, 0, 255) if armor.color == ArmorColor.RED else (255, 0, 0)
            # 转换装甲板顶点为int32类型（OpenCV要求）
            points = np.array(armor.vertex, np.int32).reshape((-1, 1, 2))
            # 绘制装甲板边框（闭合多边形，颜色，线宽2）
            cv2.polylines(self.__debug_image, [points], True, draw_color, 2, lineType=cv2.LINE_AA)
            # 构建装甲板标签（颜色+跟踪ID）
            label = f"{'Red' if armor.color == ArmorColor.RED else 'Blue'} ID:{armor.track_id}"
            # 在装甲板左上角绘制标签（字体、大小、颜色、线宽2）
            cv2.putText(
                self.__debug_image,
                label,
                (int(points[0][0][0]), int(points[0][0][1]) - 10),  # 标签位置（左上角上方10像素）
                cv2.FONT_HERSHEY_SIMPLEX,  # 字体类型
                0.5,  # 字体大小
                draw_color,  # 字体颜色
                2,  # 字体线宽
                lineType=cv2.LINE_AA  # 抗锯齿线条
            )

    # 方法：按指定颜色检测装甲板（红色或蓝色）
    def detect_by_color(self, color: ArmorColor) -> List[ArmorDescriptor]:
        # 1. 颜色通道分离：突出目标颜色的灯条
        gray_img = self._separate_color_channel(color)

        # 2. 图像预处理：滤波、二值化、形态学操作，得到灯条二值图
        bin_img = self._preprocess_image(gray_img, color)

        # 3. 显示二值化图像（调试用，单独窗口）
        mask_window_name = f"Mask - {'Red' if color == ArmorColor.RED else 'Blue'}"  # 窗口名称
        cv2.namedWindow(mask_window_name, cv2.WINDOW_NORMAL)  # 创建可调整大小的窗口
        cv2.resizeWindow(mask_window_name, 320, 424)  # 设置窗口大小为640×480
        cv2.imshow(mask_window_name, bin_img)  # 显示二值化图像
        cv2.waitKey(1)  # 等待1ms，确保窗口刷新

        # 4. 灯条检测与过滤：从二值图中提取符合条件的灯条
        light_list = self._filter_light_contours(bin_img)
        self._draw_lights(light_list, color)  # 在调试图像上绘制灯条

        # 5. 灯条配对：将符合条件的左右灯条组合为装甲板
        armors = self._match_armors_from_lights(light_list, color)
        # 返回检测到的该颜色装甲板列表
        return armors

    # 方法：检测所有颜色（红色+蓝色）的装甲板
    def detect_all_colors(self) -> bool:
        # 分别检测红色和蓝色装甲板
        red_armors = self.detect_by_color(ArmorColor.RED)  # 检测红色装甲板
        blue_armors = self.detect_by_color(ArmorColor.BLUE)  # 检测蓝色装甲板

        # 合并红色和蓝色装甲板，得到当前帧所有装甲板
        self.__all_armors = red_armors + blue_armors
        self._draw_armors([])  # 清空之前的装甲板绘制（避免残留）
        # 返回是否检测到装甲板（True：有，False：无）
        return len(self.__all_armors) > 0

    # 方法：多目标跟踪（帧间装甲板匹配，基于匈牙利算法）
    def match_tracks(self, curr_armors: List[ArmorDescriptor]) -> List[ArmorDescriptor]:
        # 1. 移除过期跟踪器：未匹配帧数超过MAX_TRACK_AGE（默认8）的跟踪器删除
        self.__trackers = [t for t in self.__trackers if t.missed_count <= MAX_TRACK_AGE]

        # 2. 无跟踪器或无当前装甲板：直接为当前装甲板创建新跟踪器
        if not self.__trackers or not curr_armors:
            # 遍历当前帧所有装甲板
            for armor in curr_armors:
                armor.track_id = self.__next_track_id  # 分配跟踪ID
                # 创建新跟踪器并添加到跟踪器列表
                self.__trackers.append(ArmorTrack(armor, self.__next_track_id))
                self.__next_track_id += 1  # 更新下一个可用ID
            # 返回带跟踪ID的装甲板列表
            return curr_armors

        # 3. 构建代价矩阵：行=跟踪器，列=当前装甲板，值=匹配代价（越小匹配度越高）
        cost_matrix = []
        # 遍历每个跟踪器
        for tracker in self.__trackers:
            cost_row = []  # 存储当前跟踪器与所有当前装甲板的代价
            # 遍历每个当前装甲板
            for armor in curr_armors:
                # 颜色不同：直接不匹配，代价设为1000（极大值）
                if tracker.color != armor.color:
                    cost_row.append(1000.0)
                    continue

                # 构建上一帧装甲板特征（用于IOU计算）
                last_feature = tracker.features[-1]
                last_armor = ArmorDescriptor()
                last_armor.center = (last_feature[0], last_feature[1])  # 上一帧中心
                last_armor.dimension = (last_feature[2], last_feature[3])  # 上一帧尺寸
                last_armor.angle = last_feature[4]  # 上一帧角度
                # 计算上一帧装甲板的四个顶点（基于中心和尺寸）
                last_armor.vertex = [
                    (last_armor.center[0] - last_armor.dimension[0] / 2,
                     last_armor.center[1] - last_armor.dimension[1] / 2),
                    (last_armor.center[0] + last_armor.dimension[0] / 2,
                     last_armor.center[1] - last_armor.dimension[1] / 2),
                    (last_armor.center[0] + last_armor.dimension[0] / 2,
                     last_armor.center[1] + last_armor.dimension[1] / 2),
                    (last_armor.center[0] - last_armor.dimension[0] / 2,
                     last_armor.center[1] + last_armor.dimension[1] / 2)
                ]

                # 计算各项匹配得分（0~1，得分越高匹配度越高）
                # IOU得分：基于上一帧与当前帧装甲板的重叠程度
                iou = ToolUtils.calculate_iou(armor, last_armor)
                iou_score = min(iou / IOU_THRESHOLD, 1.0) if iou > IOU_THRESHOLD else 0.0
                # 马氏距离得分：基于特征分布差异
                mahal_dist = ToolUtils.calculate_mahalanobis(tracker, armor)
                mahal_score = 1 - min(mahal_dist / MAHAL_THRESHOLD, 1.0)
                # 尺寸角度得分：基于尺寸和角度的变化
                sa_score = ToolUtils.score_size_angle(tracker, armor)
                # 灯条配对得分：基于灯条位置的匹配度
                lp_score = ToolUtils.score_light_pair(tracker, armor)

                # 综合得分：加权平均（IOU=0.3, 马氏=0.25, 尺寸角度=0.25, 灯条=0.2）
                total_score = 0.3 * iou_score + 0.25 * mahal_score + 0.25 * sa_score + 0.2 * lp_score
                # 匹配代价：1 - 综合得分（得分越高，代价越小）
                cost_row.append(1 - total_score)
            # 将当前跟踪器的代价行添加到代价矩阵
            cost_matrix.append(cost_row)

        # 4. 匈牙利算法：求解代价矩阵的最优匹配（最小化总代价）
        cost_np = np.array(cost_matrix)  # 转换为numpy数组
        # 计算最优匹配的跟踪器索引和装甲板索引
        tracker_indices, armor_indices = linear_sum_assignment(cost_np)

        # 5. 处理匹配结果：更新跟踪器或标记未匹配
        matched_armor_ids = set()  # 记录已匹配的当前装甲板索引
        # 遍历最优匹配对
        for t_idx, a_idx in zip(tracker_indices, armor_indices):
            # 若代价≥1，视为匹配失败（得分过低）
            if cost_np[t_idx, a_idx] < 1.0:
                # 获取匹配的跟踪器和装甲板
                tracker = self.__trackers[t_idx]
                armor = curr_armors[a_idx]
                armor.track_id = tracker.track_id  # 分配跟踪ID
                tracker.update(armor)  # 更新跟踪器（添加当前帧特征）
                matched_armor_ids.add(a_idx)  # 标记该装甲板已匹配
            else:
                # 匹配失败，跟踪器未匹配帧数+1
                self.__trackers[t_idx].missed_count += 1

        # 6. 为未匹配的当前装甲板创建新跟踪器
        for idx, armor in enumerate(curr_armors):
            if idx not in matched_armor_ids:
                armor.track_id = self.__next_track_id
                self.__trackers.append(ArmorTrack(armor, self.__next_track_id))
                self.__next_track_id += 1

        # 7. 为未匹配的跟踪器增加未匹配计数
        matched_track_ids = {a.track_id for a in curr_armors}
        for tracker in self.__trackers:
            if tracker.track_id not in matched_track_ids:
                tracker.missed_count += 1

        # 绘制匹配后的装甲板
        self._draw_armors(curr_armors)
        return curr_armors


if __name__ == "__main__":
    # ---------------------- 新增：导入串口模块 ----------------------
    import connect  # 导入串口通信模块（connect.py）
    import connectok

    # 初始化核心组件
    frame_queue = queue.Queue(maxsize=FRAME_QUEUE_MAXSIZE)  # 帧传递队列
    stats_handler = StatisticsHandler(interval=3)  # 统计处理器（3秒间隔）
    armor_detector = ArmorDetector()  # 装甲板检测器

    # 初始化显示窗口
    main_window_name = "Multi-Armor Detection (Industrial Camera)"
    cv2.namedWindow(main_window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(main_window_name, 850, 500)

    # ---------------------- 新增：串口初始化配置 ----------------------
    SERIAL_PORT = "COM6"  # 串口端口（Windows用"COMx"，Linux用"/dev/ttyUSB0"）
    BAUD_RATE = 115200  # 波特率（必须与接收端一致）
    # 初始化串口（失败不崩溃，仅提示）
    serial_ok = connectok.init_serial(SERIAL_PORT, BAUD_RATE)
    if not serial_ok:
        print(f"[警告] 串口未初始化成功，瞄准数据无法发送！")

    # 交互变量
    current_selected_idx = 0  # 当前选中的装甲板索引
    # 屏幕中心坐标（基于相机帧尺寸640x480，与缩放后的帧匹配）
    SCREEN_CENTER_X = 320.0  # 640/2
    SCREEN_CENTER_Y = 240.0  # 480/2

    try:
        # 相机上下文管理：自动初始化/释放
        with CameraCapture(frame_queue) as camera:
            print("开始装甲板识别，按 'q' 退出，按 'a/d' 切换选中装甲板...")

            while True:
                # 1. 键盘交互处理（优先响应，避免阻塞）
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    print("收到退出指令，正在清理资源...")
                    break

                # 2. 从队列取帧（非阻塞：无帧则跳过）
                try:
                    frame = frame_queue.get(block=False)
                except queue.Empty:
                    time.sleep(0.001)
                    continue

                # 3. 装甲板检测核心流程
                armor_detector.load_image(frame)
                has_armor = armor_detector.detect_all_colors()
                current_armors = armor_detector.all_armors if has_armor else []
                current_armors = armor_detector.match_tracks(current_armors)

                # 4. 切换选中装甲板（A/D键）
                if (key == ord('a') or key == ord('d')) and current_armors:
                    if key == ord('a'):
                        current_selected_idx = (current_selected_idx - 1) % len(current_armors)
                    else:
                        current_selected_idx = (current_selected_idx + 1) % len(current_armors)

                # 5. 统计装甲板数量并定时输出
                red_count = sum(1 for a in current_armors if a.color == ArmorColor.RED)
                blue_count = sum(1 for a in current_armors if a.color == ArmorColor.BLUE)
                stats_handler.add_count(red_count, blue_count)
                red_mode, blue_mode = stats_handler.get_latest_stats()

                # 6. 绘制当前帧数量统计
                cv2.putText(
                    frame,
                    f"Current - Red: {red_count}, Blue: {blue_count}",
                    (20, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255, 255, 255),
                    2,
                    lineType=cv2.LINE_AA
                )
                # 绘制3秒众数统计（已到间隔时）
                if red_mode is not None and blue_mode is not None:
                    cv2.putText(
                        frame,
                        f"3s Mode - Red: {red_mode}, Blue: {blue_mode}",
                        (20, 70),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (0, 255, 255),
                        2,
                        lineType=cv2.LINE_AA
                    )

                # 7. 绘制装甲板中心与ID（原始图像坐标）
                x_roi, y_roi, _, _ = armor_detector._ArmorDetector__roi  # 获取ROI偏移（50,50）
                selected_aim_id = -666  # 默认无目标（-1）
                selected_dx = -666  # 默认X偏差
                selected_dy = -666  # 默认Y偏差
                for armor in current_armors:
                    # 计算装甲板在640x480帧中的绝对坐标（加ROI偏移）
                    raw_center_x = int(armor.center[0] + x_roi)
                    raw_center_y = int(armor.center[1] + y_roi)
                    # 绘制中心圆点和ID
                    cv2.circle(frame, (raw_center_x, raw_center_y), 5, (0, 255, 255), -1)
                    cv2.putText(
                        frame,
                        f"ID:{armor.track_id}",
                        (raw_center_x + 10, raw_center_y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        (0, 255, 255),
                        2,
                        lineType=cv2.LINE_AA
                    )

                    # ---------------------- 新增：记录当前选中装甲板的误差 ----------------------
                    if current_armors.index(armor) == current_selected_idx:
                        selected_aim_id = armor.track_id  # 当前选中装甲板ID
                        # 计算与屏幕中心的偏差（dx=装甲板X-屏幕中心X，dy=装甲板Y-屏幕中心Y）
                        selected_dx = raw_center_x - SCREEN_CENTER_X
                        selected_dy = raw_center_y - SCREEN_CENTER_Y

                # 8. 叠加调试图像（ROI区域）
                debug_img = armor_detector.debug_image
                if debug_img is not None:
                    x, y, w, h = armor_detector._ArmorDetector__roi
                    frame[y:y + h, x:x + w] = debug_img

                # 9. 绘制选中装甲板的瞄准星
                if current_armors:
                    current_selected_idx %= len(current_armors)
                    selected_armor = current_armors[current_selected_idx]
                    # 计算选中装甲板中心（640x480帧绝对坐标）
                    roi_center_x = (selected_armor.light_centers[0][0] + selected_armor.light_centers[1][0]) / 2
                    roi_center_y = (selected_armor.light_centers[0][1] + selected_armor.light_centers[1][1]) / 2
                    raw_center_x = int(roi_center_x + x_roi)
                    raw_center_y = int(roi_center_y + y_roi)
                    # 绘制十字准星
                    line_len = 15
                    line_thick = 3
                    cv2.line(frame, (raw_center_x - line_len, raw_center_y), (raw_center_x + line_len, raw_center_y),
                             (0, 255, 0), line_thick)
                    cv2.line(frame, (raw_center_x, raw_center_y - line_len), (raw_center_x, raw_center_y + line_len),
                             (0, 255, 0), line_thick)
                    cv2.circle(frame, (raw_center_x, raw_center_y), 5, (0, 255, 255), -1)

                # ---------------------- 新增：发送串口数据（每帧一次） ----------------------
                if serial_ok:
                    connectok.send_aim_data(
                        aim_id=selected_aim_id,
                        dx=selected_dx,
                        dy=selected_dy
                    )

                # 10. 显示最终图像
                cv2.imshow(main_window_name, frame)

    except Exception as e:
        print(f"程序异常：{str(e)}")
    finally:
        # ---------------------- 新增：释放串口资源 ----------------------
        connectok.close_serial()
        # 释放OpenCV窗口资源
        cv2.destroyAllWindows()
        print("所有资源已释放（串口+工业相机+OpenCV）")
