import cv2  # 导入OpenCV库，用于图像处理和计算机视觉任务
import numpy as np  # 导入NumPy库，用于数值计算和数组操作
import math  # 导入math库，用于数学运算
from typing import List, Tuple, Any, Optional, Dict  # 导入类型提示相关模块，用于代码类型标注
import time  # 导入time库，用于时间相关操作
from scipy.optimize import linear_sum_assignment  # 导入线性分配算法，用于目标跟踪中的匹配
import mvsdk  # 导入工业相机SDK，用于工业相机的控制和图像获取
import platform  # 导入platform库，用于获取操作系统信息
import threading  # 导入threading库，用于多线程操作
import queue  # 导入queue库，用于线程间的队列通信
from enum import Enum  # 导入Enum类，用于定义枚举类型
import os  # 补充os导入（模板加载需要），用于文件和目录操作


class ArmorColor(Enum):
    BLUE = 0  # 定义蓝色装甲板枚举值
    RED = 1   # 定义红色装甲板枚举值


class ArmorSize(Enum):
    UNKNOWN = -1  # 未知大小
    SMALL = 0     # 小装甲板
    BIG = 1       # 大装甲板


class LastEnemy:
    """存储上次识别的敌方装甲板信息，用于容错"""
    def __init__(self):
        self.num: int = -1  # 数字ID，初始为-1表示无
        self.center: Tuple[float, float] = (0.0, 0.0)  # 中心位置，初始为(0,0)
        self.lost_times: int = 0  # 丢失次数，初始为0
        self.color: Optional[ArmorColor] = None  # 颜色（区分红蓝），初始为None

    def update(self, num: int, center: Tuple[float, float], color: ArmorColor):
        # 更新敌方装甲板信息
        self.num = num
        self.center = center
        self.lost_times = 0  # 重置丢失次数
        self.color = color

    def increment_lost(self):
        # 增加丢失次数
        self.lost_times += 1


# 模板匹配相关常量
DIGIT_MATCH_THRESHOLD = 0.7  # 匹配阈值，高于此值认为匹配成功
MAX_LOST_TIMES = 0  # 最大丢失次数，超过此次数则认为目标丢失
POSITION_DIFF_THRESHOLD = 50  # 位置差异阈值（像素），用于判断是否为同一目标

IOU_THRESHOLD = 0.1  # IOU（交并比）阈值，用于目标跟踪匹配
MAHAL_THRESHOLD = 50.0  # 马氏距离阈值，用于目标跟踪匹配
SIZE_CHANGE_THRESHOLD = 0.2  # 尺寸变化阈值，用于目标跟踪匹配
ANGLE_DIFF_THRESHOLD = 10.0  # 角度差异阈值，用于目标跟踪匹配
MAX_TRACK_AGE = 5  # 最大跟踪寿命，超过此帧数未匹配则删除跟踪
FRAME_QUEUE_MAXSIZE = 20  # 帧队列最大容量
ROI_OFFSET = 0  # 感兴趣区域偏移量


class ToolUtils:
    @staticmethod
    def gamma_correction局部(image: np.ndarray, gamma: float, mask: np.ndarray) -> np.ndarray:
        """对图像的指定区域（掩码内）进行Gamma校正"""
        corrected = image.copy()  # 复制原图，避免修改原图
        roi = image[mask == 255]  # 获取掩码内的区域（掩码为255的部分）
        if roi.size == 0:  # 若掩码内无区域，直接返回原图复制
            return corrected

        roi_normalized = roi / 255.0  # 归一化到0-1范围
        roi_corrected = np.power(roi_normalized, gamma) * 255.0  # 应用Gamma校正
        roi_corrected = np.clip(roi_corrected, 0, 255).astype(np.uint8)  # 裁剪到0-255并转为uint8
        corrected[mask == 255] = roi_corrected  # 将校正后的区域放回原图
        return corrected

    @staticmethod
    def calculate_iou(armor1: "ArmorDescriptor", armor2: "ArmorDescriptor") -> float:
        # 计算两个装甲板的交并比（IOU）
        rect1 = cv2.boundingRect(np.array(armor1.vertex, dtype=np.int32))  # 获取第一个装甲板的边界矩形
        rect2 = cv2.boundingRect(np.array(armor2.vertex, dtype=np.int32))  # 获取第二个装甲板的边界矩形
        x1, y1, w1, h1 = rect1  # 解析第一个矩形的坐标和尺寸
        x2, y2, w2, h2 = rect2  # 解析第二个矩形的坐标和尺寸

        inter_x1 = max(x1, x2)  # 计算交集左上角x坐标
        inter_y1 = max(y1, y2)  # 计算交集左上角y坐标
        inter_x2 = min(x1 + w1, x2 + w2)  # 计算交集右下角x坐标
        inter_y2 = min(y1 + h1, y2 + h2)  # 计算交集右下角y坐标
        inter_area = max(0, inter_x2 - inter_x1) * max(0, inter_y2 - inter_y1)  # 计算交集面积

        area1 = w1 * h1  # 第一个矩形面积
        area2 = w2 * h2  # 第二个矩形面积
        union_area = area1 + area2 - inter_area  # 计算并集面积

        return inter_area / union_area if union_area > 0 else 0.0  # 返回IOU，避免除零

    @staticmethod
    def calculate_mahalanobis(track: "ArmorTrack", armor: "ArmorDescriptor") -> float:
        # 计算跟踪目标与当前装甲板的马氏距离（用于衡量分布差异）
        pred_feature = track.predict_feature()  # 获取跟踪预测的特征
        curr_feature = np.array([  # 构建当前装甲板的特征向量
            armor.center[0], armor.center[1],
            armor.dimension[0], armor.dimension[1],
            armor.angle
        ])
        diff = curr_feature - pred_feature  # 计算特征差异

        cov = track.cov_matrix  # 获取跟踪的协方差矩阵
        cov += np.eye(5) * 1e-6  # 增加微小值避免奇异矩阵
        try:
            inv_cov = np.linalg.inv(cov)  # 计算协方差矩阵的逆
        except np.linalg.LinAlgError:
            inv_cov = np.eye(5)  # 若求逆失败，使用单位矩阵

        mahal_dist = np.sqrt(np.dot(np.dot(diff.T, inv_cov), diff))  # 计算马氏距离
        return mahal_dist

    @staticmethod
    def score_size_angle(track: "ArmorTrack", armor: "ArmorDescriptor") -> float:
        # 计算尺寸和角度的匹配分数（用于目标跟踪）
        last_feature = track.features[-1]  # 获取跟踪的最后一个特征
        last_size = (last_feature[2], last_feature[3])  # 上一帧的尺寸
        last_angle = last_feature[4]  # 上一帧的角度

        w_ratio = abs(armor.dimension[0] - last_size[0]) / last_size[0]  # 宽度变化比例
        h_ratio = abs(armor.dimension[1] - last_size[1]) / last_size[1]  # 高度变化比例
        size_score = 1 - min(max(w_ratio, h_ratio) / SIZE_CHANGE_THRESHOLD, 1.0)  # 尺寸分数

        angle_diff = abs(armor.angle - last_angle)  # 角度差异
        angle_score = 1 - min(angle_diff / ANGLE_DIFF_THRESHOLD, 1.0)  # 角度分数

        return (size_score + angle_score) / 2  # 返回平均分数

    @staticmethod
    def score_light_pair(track: "ArmorTrack", armor: "ArmorDescriptor") -> float:
        # 计算灯条对的匹配分数（用于目标跟踪）
        last_feature = track.features[-1]  # 获取跟踪的最后一个特征
        last_armor_center = (last_feature[0], last_feature[1])  # 上一帧装甲板中心

        # 计算当前装甲板左右灯条相对中心的偏移
        curr_l_offset = (
            armor.light_centers[0][0] - armor.center[0],
            armor.light_centers[0][1] - armor.center[1]
        )
        curr_r_offset = (
            armor.light_centers[1][0] - armor.center[0],
            armor.light_centers[1][1] - armor.center[1]
        )

        # 预测上一帧灯条的位置（基于当前偏移）
        last_l_center = (
            last_armor_center[0] + curr_l_offset[0],
            last_armor_center[1] + curr_l_offset[1]
        )
        last_r_center = (
            last_armor_center[0] + curr_r_offset[0],
            last_armor_center[1] + curr_r_offset[1]
        )

        # 检查左右灯条的左右关系是否一致
        if not (armor.light_centers[0][0] < armor.light_centers[1][0] and
                last_l_center[0] < last_r_center[0]):
            return 0.0

        # 计算灯条的距离差异
        dist_l = np.hypot(
            armor.light_centers[0][0] - last_l_center[0],
            armor.light_centers[0][1] - last_l_center[1]
        )
        dist_r = np.hypot(
            armor.light_centers[1][0] - last_r_center[0],
            armor.light_centers[1][1] - last_r_center[1]
        )
        dist_cross = np.hypot(
            armor.light_centers[0][0] - last_r_center[0],
            armor.light_centers[0][1] - last_r_center[1]
        )

        # 基于距离计算匹配分数
        if dist_l + dist_r >= dist_cross * 2:
            return 0.0
        return 1 - (dist_l + dist_r) / (dist_cross * 2)


class LightDescriptor:
    def __init__(self, light: Tuple[Tuple[float, float], Tuple[float, float], float]):
        # 初始化灯条描述符
        self.width: float = light[1][0]  # 灯条宽度
        self.length: float = light[1][1]  # 灯条长度
        self.center: Tuple[float, float] = light[0]  # 灯条中心坐标
        self.angle: float = light[2]  # 灯条角度
        self.area: float = self.width * self.length  # 灯条面积

    def get_rotated_rect(self) -> Tuple[Tuple[float, float], Tuple[float, float], float]:
        # 返回灯条的旋转矩形（中心、尺寸、角度）
        return (self.center, (self.width, self.length), self.angle)


class ArmorParam:
    def __init__(self):
        # 初始化装甲板检测参数
        self.brightness_threshold: int = 80  # 亮度阈值，用于灯条提取
        self.light_extend_ratio: float = 0.85  # 灯条扩展比例，用于调整灯条尺寸
        self.light_min_area: float = 80  # 灯条最小面积，过滤小面积噪声
        self.light_max_ratio: float = 0.8  # 灯条最大宽长比，过滤非灯条形状
        self.light_min_solidity: float = 0.2  # 灯条最小坚实度（面积/边界矩形面积）
        self.light_max_angle_diff: int = 15  # 灯条间最大角度差，用于匹配装甲板
        self.light_max_height_diff_ratio: float = 2  # 灯条间最大高度差异比例
        self.light_max_y_diff_ratio: float = 1.0  # 灯条间y方向最大差异比例
        self.light_min_x_diff_ratio: float = 2.0  # 灯条间x方向最小差异比例

        self.armor_big_ratio: float = 3.2  # 大装甲板的宽长比阈值
        self.armor_small_ratio: float = 2.0  # 小装甲板的宽长比阈值
        self.armor_min_aspect_ratio: float = 2.0  # 装甲板最小宽长比
        self.armor_max_aspect_ratio: float = 3.5  # 装甲板最大宽长比
        self.area_normalized_base: float = 1000.0  # 面积归一化基准值


class ArmorDescriptor:
    def __init__(self):
        # 初始化装甲板描述符
        self.light_pairs: List[Optional[Tuple[Tuple[float, float], Tuple[float, float], float]]] = [None, None]  # 左右灯条的旋转矩形
        self.size_score: float = 0.0  # 尺寸分数，用于筛选装甲板
        self.rotation_score: float = 0.0  # 旋转分数，用于筛选装甲板
        self.vertex: List[Tuple[float, float]] = [(0.0, 0.0)] * 4  # 装甲板四个顶点坐标
        self.front_img: Optional[np.ndarray] = None  # 增强后用于匹配的数字区域图像
        self.size: ArmorSize = ArmorSize.UNKNOWN  # 装甲板大小（大/小/未知）
        self.color: Optional[ArmorColor] = None  # 装甲板颜色（红/蓝）
        self.temp_id: str = ""  # 临时ID，用于标识
        self.center: Tuple[float, float] = (0.0, 0.0)  # 装甲板中心坐标
        self.dimension: Tuple[float, float] = (0.0, 0.0)  # 装甲板尺寸（宽，高）
        self.angle: float = 0.0  # 装甲板角度
        self.light_centers: List[Tuple[float, float]] = [(0.0, 0.0), (0.0, 0.0)]  # 左右灯条中心坐标
        self.track_id: int = -1  # 跟踪ID，用于目标跟踪
        self.enemy_num: int = -1  # 数字ID，标识敌方编号
        self.has_valid_digit: bool = False  # 是否有有效数字（通过模板匹配验证）

    def get_roi_mask(self, image_shape: Tuple[int, int]) -> np.ndarray:
        """生成装甲板区域的掩码（仅装甲板区域为255）"""
        mask = np.zeros(image_shape[:2], dtype=np.uint8)  # 创建与图像同大小的全零掩码
        pts = np.array(self.vertex, dtype=np.int32).reshape((-1, 1, 2))  # 转换顶点为适合OpenCV的格式
        cv2.fillPoly(mask, [pts], 255)  # 填充装甲板区域为255
        return mask

    def check_digit(self, small_templates: List[np.ndarray], big_templates: List[np.ndarray],
                    last_enemy: LastEnemy) -> bool:
        """模板匹配验证数字有效性，增加1和4的特殊判断"""
        if self.front_img is None:  # 若数字区域图像不存在，直接返回无效
            self.has_valid_digit = False
            return False

        regulated_img = self.front_img  # 数字区域图像
        score = []  # 存储匹配分数

        # 匹配小装甲模板（1-8）
        for i in range(len(small_templates)):
            result = cv2.matchTemplate(regulated_img, small_templates[i], cv2.TM_CCOEFF_NORMED)  # 模板匹配
            max_val = np.max(result)  # 获取最大匹配值
            score.append((i + 1, max_val))  # 小装甲数字：1-8

        # 匹配大装甲模板（11-18）
        for i in range(len(big_templates)):
            result = cv2.matchTemplate(regulated_img, big_templates[i], cv2.TM_CCOEFF_NORMED)  # 模板匹配
            max_val = np.max(result)  # 获取最大匹配值
            score.append((i + 11, max_val))  # 大装甲数字：11-18

        score.sort(key=lambda x: x[1], reverse=True)  # 按得分从高到低排序
        if not score:  # 若无匹配结果，返回无效
            self.has_valid_digit = False
            return False

        # 新增：处理1和4的特殊情况
        first_num, first_score = score[0]  # 第一名结果
        second_num, second_score = score[1] if len(score) >= 2 else (None, 0)  # 第二名结果

        # 判断：若第一名是1/11（对应数字1），第二名是4/14（对应数字4），则取第二名
        if (first_num in (1, 11)) and (second_num in (4, 14)):
            result_num, max_score = second_num, second_score  # 强制选择4/14
        else:
            result_num, max_score = first_num, first_score  # 正常取第一名

        armor_center = (np.mean([v[0] for v in self.vertex]), np.mean([v[1] for v in self.vertex]))  # 计算装甲板中心

        # 得分不足时尝试用历史信息
        if max_score < DIGIT_MATCH_THRESHOLD:
            # 若历史信息存在且位置相近、丢失次数少，则使用历史数字
            if (last_enemy.color == self.color and
                    abs(last_enemy.center[0] - armor_center[0]) < POSITION_DIFF_THRESHOLD and
                    abs(last_enemy.center[1] - armor_center[1]) < POSITION_DIFF_THRESHOLD and
                    last_enemy.lost_times < MAX_LOST_TIMES):
                last_enemy.increment_lost()  # 增加丢失次数
                last_enemy.center = armor_center  # 更新中心位置
                self.enemy_num = last_enemy.num  # 使用历史数字
                self.has_valid_digit = True
                return True
            self.has_valid_digit = False  # 数字无效
            return False

        # 得分有效，更新数字ID
        if self.size == ArmorSize.SMALL and result_num > 10:  # 若小装甲匹配到大数字，修正为大装甲
            self.size = ArmorSize.BIG
        self.enemy_num = result_num % 10 if result_num % 10 != 0 else 10  # 计算数字ID（11→1，18→8等）
        last_enemy.update(self.enemy_num, armor_center, self.color)  # 更新历史信息
        self.has_valid_digit = True  # 数字有效
        return True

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
        """初始化候选装甲板（仅几何特征，不涉及数字）"""
        self.light_pairs[0] = left_light.get_rotated_rect()  # 左灯条旋转矩形
        self.light_pairs[1] = right_light.get_rotated_rect()  # 右灯条旋转矩形

        # 扩展灯条尺寸，用于计算装甲板顶点
        ex_l_size = (int(self.light_pairs[0][1][0]), int(self.light_pairs[0][1][1]) * 2)
        ex_r_size = (int(self.light_pairs[1][1][0]), int(self.light_pairs[1][1][1]) * 2)
        ex_l_light = (self.light_pairs[0][0], ex_l_size, self.light_pairs[0][2])
        ex_r_light = (self.light_pairs[1][0], ex_r_size, self.light_pairs[1][2])

        # 获取扩展灯条的顶点，用于计算装甲板顶点
        pts_l = self.get_rotated_rect_points(ex_l_light)
        pts_r = self.get_rotated_rect_points(ex_r_light)
        self.vertex = [pts_l[2], pts_r[1], pts_r[0], pts_l[3]]  # 装甲板四个顶点

        self.size = armor_size  # 装甲板大小
        self.rotation_score = rotation_score  # 旋转分数
        self.color = color  # 装甲板颜色
        self.front_img = None  # 初始不提取数字区域（待增强后处理）

        armor_area = cv2.contourArea(np.array(self.vertex))  # 计算装甲板面积
        normalized_area = armor_area / param.area_normalized_base  # 归一化面积
        self.size_score = math.exp(normalized_area)  # 计算尺寸分数

        # 计算装甲板中心、尺寸和角度
        self.center = (np.mean([v[0] for v in self.vertex]), np.mean([v[1] for v in self.vertex]))
        self.dimension = (
            np.linalg.norm(np.array(self.vertex[0]) - np.array(self.vertex[1])),  # 宽度
            np.linalg.norm(np.array(self.vertex[1]) - np.array(self.vertex[2]))   # 高度
        )
        self.angle = (self.light_pairs[0][2] + self.light_pairs[1][2]) / 2  # 平均角度
        self.light_centers = [self.light_pairs[0][0], self.light_pairs[1][0]]  # 左右灯条中心
        self.temp_id = f"{color.value}_{int(self.center[0])}_{int(self.center[1])}"  # 临时ID

    @staticmethod
    def get_rotated_rect_points(rot_rect: Tuple[Tuple[float, float], Tuple[float, float], float]) -> List[
        Tuple[float, float]]:
        # 获取旋转矩形的四个顶点
        box = cv2.boxPoints(rot_rect)
        return [(p[0], p[1]) for p in box]

    def get_front_img(self, gray_img: np.ndarray):
        """从增强后的灰度图中提取数字正视图"""
        tl, tr, br, bl = self.vertex  # 装甲板四个顶点（上左、上右、下右、下左）
        width, height = (100, 100) if self.size == ArmorSize.BIG else (100, 100)  # 数字区域尺寸

        # 透视变换：将装甲板区域转为正视图
        src = np.float32([tl, tr, br, bl])  # 源点（装甲板顶点）
        dst = np.float32([[0, 0], [width, 0], [width, height], [0, height]])  # 目标点（正视图）
        persp_mat = cv2.getPerspectiveTransform(src, dst)  # 计算透视变换矩阵
        self.front_img = cv2.warpPerspective(gray_img, persp_mat, (width, height))  # 应用透视变换

        # 仅裁剪x方向（左右边缘），y方向（上下）不裁剪
        crop_margin_x = 20  # x方向裁剪的像素数（左右各裁10像素）
        # 确保裁剪后宽度合法（避免索引越界）
        if self.front_img.shape[1] > 2 * crop_margin_x:
            # 切片逻辑：y方向保留全部（0:height），x方向裁剪左右边缘
            self.front_img = self.front_img[
                             0: self.front_img.shape[0],  # y方向不裁剪（保留全部高度）
                             crop_margin_x: self.front_img.shape[1] - crop_margin_x  # x方向裁剪左右
                             ]
        # 核心：裁剪后缩放回100×100，与模板尺寸一致
        self.front_img = cv2.resize(self.front_img, (100, 100), interpolation=cv2.INTER_AREA)

        # # 显示每个装甲板的front_img（用唯一窗口名）
        # if self.front_img is not None:
        #     window_name = f"Front Img - Track {self.track_id}"
        #     cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        #     cv2.resizeWindow(window_name, 100, 100)
        #     cv2.imshow(window_name, self.front_img)
        #     cv2.waitKey(1)

    def clear(self):
        # 清空装甲板描述符信息
        self.size_score = 0.0
        self.rotation_score = 0.0
        self.vertex = [(0.0, 0.0)] * 4
        self.size = ArmorSize.UNKNOWN
        self.color = None
        self.track_id = -1


class ArmorTrack:
    def __init__(self, armor: ArmorDescriptor, track_id: int):
        # 初始化装甲板跟踪器
        self.track_id: int = track_id  # 跟踪ID
        self.color: ArmorColor = armor.color  # 装甲板颜色
        self.enemy_num: int = armor.enemy_num  # 数字ID
        self.age: int = 0  # 跟踪年龄（已跟踪的帧数）
        self.missed_count: int = 0  # 未匹配次数
        # 特征向量：[中心x, 中心y, 宽度, 高度, 角度]
        self.features: List[np.ndarray] = [
            np.array([
                armor.center[0], armor.center[1],
                armor.dimension[0], armor.dimension[1],
                armor.angle
            ])
        ]
        self.cov_matrix: np.ndarray = None  # 协方差矩阵，用于马氏距离计算
        self.update_cov_matrix()  # 更新协方差矩阵

    def update(self, armor: ArmorDescriptor):
        # 更新跟踪器信息（当匹配到新装甲板时）
        self.age += 1  # 增加跟踪年龄
        self.missed_count = 0  # 重置未匹配次数
        self.enemy_num = armor.enemy_num  # 更新数字ID
        # 构建新的特征向量
        new_feature = np.array([
            armor.center[0], armor.center[1],
            armor.dimension[0], armor.dimension[1],
            armor.angle
        ])
        self.features.append(new_feature)  # 添加新特征
        if len(self.features) > 5:  # 保留最近5个特征
            self.features.pop(0)
        self.update_cov_matrix()  # 更新协方差矩阵

    def update_cov_matrix(self):
        # 更新协方差矩阵（基于历史特征）
        if len(self.features) >= 3:  # 特征数足够时计算协方差
            self.cov_matrix = np.cov(np.array(self.features).T)
        else:  # 特征数不足时使用单位矩阵
            self.cov_matrix = np.eye(5) * 100

    def predict_feature(self) -> np.ndarray:
        # 预测下一帧的特征（基于前两帧的变化）
        if len(self.features) < 2:  # 特征数不足时直接返回最后一个特征
            return self.features[-1]
        delta = self.features[-1] - self.features[-2]  # 计算特征变化量
        return self.features[-1] + delta  # 预测特征（当前+变化量）


class CameraCapture:
    def __init__(self, frame_queue: queue.Queue):
        # 初始化工业相机捕获器
        self.__frame_queue: queue.Queue = frame_queue  # 帧队列，用于传递图像
        self.__h_camera: int = 0  # 相机句柄
        self.__stop_flag: threading.Event = threading.Event()  # 停止标志，用于控制线程
        self.__capture_thread: Optional[threading.Thread] = None  # 捕获线程
        self.__is_mono: bool = False  # 是否为单色相机
        self.__frame_buffer: Optional[Any] = None  # 帧缓冲区

    def __enter__(self) -> "CameraCapture":
        # 上下文管理器进入方法，初始化相机并启动线程
        self._init_camera()
        self._start_capture_thread()
        return self

    def __exit__(self, exc_type: Optional[type], exc_val: Optional[Exception], exc_tb: Optional[Any]):
        # 上下文管理器退出方法，停止线程并释放资源
        self._stop_capture_thread()
        self._release_camera()

    def _init_camera(self):
        # 初始化工业相机
        dev_list = mvsdk.CameraEnumerateDevice()  # 枚举相机设备
        dev_count = len(dev_list)
        if dev_count < 1:  # 无相机设备时抛出异常
            raise RuntimeError("未检测到工业相机设备！")

        print("检测到的相机列表：")
        for i, dev_info in enumerate(dev_list):  # 打印相机列表
            print(f"{i}: {dev_info.GetFriendlyName()} ({dev_info.GetPortType()})")
        # 选择相机（默认选第一个，多个时手动输入）
        selected_idx = 0 if dev_count == 1 else int(input("请选择相机编号："))
        dev_info = dev_list[selected_idx]

        self.__h_camera = mvsdk.CameraInit(dev_info, -1, -1)  # 初始化相机
        cap = mvsdk.CameraGetCapability(self.__h_camera)  # 获取相机能力
        self.__is_mono = (cap.sIspCapacity.bMonoSensor != 0)  # 判断是否为单色相机

        # 设置输出图像格式
        if self.__is_mono:
            mvsdk.CameraSetIspOutFormat(self.__h_camera, mvsdk.CAMERA_MEDIA_TYPE_MONO8)  # 单色8位
        else:
            mvsdk.CameraSetIspOutFormat(self.__h_camera, mvsdk.CAMERA_MEDIA_TYPE_BGR8)  # BGR8格式

        # 设置相机参数
        mvsdk.CameraSetTriggerMode(self.__h_camera, 0)  # 关闭触发模式
        mvsdk.CameraSetAeState(self.__h_camera, 0)  # 关闭自动曝光
        mvsdk.CameraSetExposureTime(self.__h_camera, 20 * 1000)  # 设置曝光时间（3ms）
        mvsdk.CameraPlay(self.__h_camera)  # 开始取流

        # 分配帧缓冲区
        max_width = cap.sResolutionRange.iWidthMax
        max_height = cap.sResolutionRange.iHeightMax
        buffer_size = max_width * max_height * (1 if self.__is_mono else 3)  # 计算缓冲区大小
        self.__frame_buffer = mvsdk.CameraAlignMalloc(buffer_size, 16)  # 分配对齐的缓冲区
        print("相机初始化完成，帧缓冲区已分配")

    def _start_capture_thread(self):
        # 启动图像捕获线程
        self.__capture_thread = threading.Thread(
            target=self._capture_loop,  # 线程目标函数
            args=(self.__h_camera, self.__is_mono, self.__frame_queue, self.__stop_flag),  # 传递参数
            daemon=False
        )
        self.__capture_thread.start()  # 启动线程
        print("相机取帧线程已启动")

    def _stop_capture_thread(self):
        # 停止图像捕获线程
        if self.__capture_thread and self.__capture_thread.is_alive():
            self.__stop_flag.set()  # 设置停止标志
            self.__capture_thread.join(timeout=2)  # 等待线程结束
            print("相机取帧线程已停止")

    def _release_camera(self):
        # 释放相机资源
        if self.__h_camera != 0:
            mvsdk.CameraStop(self.__h_camera)  # 停止取流
            mvsdk.CameraUnInit(self.__h_camera)  # 反初始化相机
            print("相机资源已释放")

        if self.__frame_buffer is not None:
            mvsdk.CameraAlignFree(self.__frame_buffer)  # 释放帧缓冲区
            print("帧缓冲区已释放")

    def _capture_loop(
            self,
            h_camera: int,
            is_mono: bool,
            frame_queue: queue.Queue,
            stop_flag: threading.Event
    ):
        # 图像捕获循环（在独立线程中运行）
        while not stop_flag.is_set():  # 未收到停止标志时持续运行
            try:
                # 获取图像缓冲区
                raw_data, frame_head = mvsdk.CameraGetImageBuffer(h_camera, 200)
                # 处理图像（ISP处理）
                mvsdk.CameraImageProcess(h_camera, raw_data, self.__frame_buffer, frame_head)
                mvsdk.CameraReleaseImageBuffer(h_camera, raw_data)  # 释放原始数据缓冲区

                # Windows系统下翻转图像（根据相机安装方向）
                if platform.system() == "Windows":
                    mvsdk.CameraFlipFrameBuffer(self.__frame_buffer, frame_head, 1)

                # 将缓冲区数据转换为NumPy数组
                frame_data = (mvsdk.c_ubyte * frame_head.uBytes).from_address(self.__frame_buffer)
                frame = np.frombuffer(frame_data, dtype=np.uint8)
                # 重塑数组为图像形状
                frame_shape = (
                    frame_head.iHeight,
                    frame_head.iWidth,
                    1 if frame_head.uiMediaType == mvsdk.CAMERA_MEDIA_TYPE_MONO8 else 3
                )
                frame = frame.reshape(frame_shape)
                frame = cv2.resize(frame, (480, 320), interpolation=cv2.INTER_LINEAR)  # 缩放到固定尺寸

                # 将帧放入队列（队列满时先弹出一个）
                if not frame_queue.full():
                    frame_queue.put(frame, block=False)
                else:
                    frame_queue.get(block=False)
                    frame_queue.put(frame, block=False)

            except mvsdk.CameraException as e:  # 相机异常处理
                if e.error_code == mvsdk.CAMERA_STATUS_TIME_OUT:  # 超时
                    time.sleep(0.001)
                elif e.error_code == mvsdk.CAMERA_STATUS_DEVICE_DISCONNECTED:  # 设备断开
                    print(f"相机异常：设备已断开连接（错误码：{e.error_code}）")
                    stop_flag.set()
                else:  # 其他错误
                    print(f"相机异常（错误码：{e.error_code}）：{e.message}")
                    time.sleep(0.001)
            except Exception as e:  # 其他异常
                print(f"帧处理异常：{str(e)}")
                time.sleep(0.001)


class ArmorDetector:
    GAMMA_VALUE = 0.5  # 局部增强Gamma值（增强暗部数字）

    def __init__(self, small_template_dir: str, big_template_dir: str):
        # 初始化装甲板检测器
        self.__original_image: Optional[np.ndarray] = None  # 原始图像
        self.__roi: Tuple[int, int, int, int] = (0, 0, 0, 0)  # 感兴趣区域（x,y,w,h）
        self.__roi_image: Optional[np.ndarray] = None  # 感兴趣区域图像
        self.__debug_image: Optional[np.ndarray] = None  # 调试图像（用于绘制中间结果）

        self.__detect_param: ArmorParam = ArmorParam()  # 检测参数
        self.__all_armors: List[ArmorDescriptor] = []  # 所有检测到的装甲板
        self.__red_lights: List[LightDescriptor] = []  # 红色灯条
        self.__blue_lights: List[LightDescriptor] = []  # 蓝色灯条

        self.__trackers: List[ArmorTrack] = []  # 跟踪器列表
        self.__next_track_id: int = 0  # 下一个跟踪ID
        self.small_templates: List[np.ndarray] = self._load_templates(small_template_dir)  # 小装甲数字模板
        self.big_templates: List[np.ndarray] = self._load_templates(big_template_dir)  # 大装甲数字模板
        # 存储红蓝双方的上次敌方信息
        self.last_enemies: Dict[ArmorColor, LastEnemy] = {
            ArmorColor.RED: LastEnemy(),
            ArmorColor.BLUE: LastEnemy()
        }

    def detect_all_colors(self) -> bool:
        """主检测流程：先检测红蓝候选装甲板→局部增强→验证数字→合并结果"""
        red_armors = self.detect_by_color(ArmorColor.RED)  # 检测红色装甲板
        blue_armors = self.detect_by_color(ArmorColor.BLUE)  # 检测蓝色装甲板
        self.__all_armors = red_armors + blue_armors  # 合并所有装甲板
        self._draw_armors([])  # 绘制装甲板（调试用）
        return len(self.__all_armors) > 0  # 返回是否检测到装甲板

    def _load_templates(self, template_dir: str) -> List[np.ndarray]:
        """加载数字模板（灰度+二值化）"""
        templates = []
        if not os.path.exists(template_dir):  # 模板文件夹不存在时抛出异常
            raise FileNotFoundError(f"模板文件夹不存在: {template_dir}")

        # 遍历模板文件夹中的文件
        for filename in sorted(os.listdir(template_dir)):
            if filename.endswith(('.png', '.jpg', '.jpeg')):  # 仅处理图片文件
                path = os.path.join(template_dir, filename)
                tpl = cv2.imread(path, cv2.IMREAD_GRAYSCALE)  # 读取灰度图
                if tpl is None:  # 读取失败则跳过
                    continue
                _, tpl_bin = cv2.threshold(tpl, 127, 255, cv2.THRESH_BINARY)  # 二值化模板
                templates.append(tpl_bin)
        print(f"从 {template_dir} 加载了 {len(templates)} 个模板")
        return templates

    @property
    def all_armors(self) -> List[ArmorDescriptor]:
        # 返回所有装甲板的副本（避免外部修改）
        return self.__all_armors.copy()

    @property
    def red_lights_count(self) -> int:
        # 返回红色灯条数量
        return len(self.__red_lights)

    @property
    def blue_lights_count(self) -> int:
        # 返回蓝色灯条数量
        return len(self.__blue_lights)

    @property
    def debug_image(self) -> Optional[np.ndarray]:
        # 返回调试图像的副本（避免外部修改）
        return self.__debug_image.copy() if self.__debug_image is not None else None

    def load_image(self, img: np.ndarray):
        # 加载输入图像并初始化相关变量
        self.__original_image = img
        height, width = self.__original_image.shape[:2]
        # 计算感兴趣区域（ROI）
        self.__roi = (
            ROI_OFFSET,
            ROI_OFFSET,
            width - 2 * ROI_OFFSET,
            height - 2 * ROI_OFFSET
        )
        x, y, w, h = self.__roi
        self.__roi_image = self.__original_image[y:y + h, x:x + w]  # 提取ROI图像
        self.__debug_image = self.__roi_image.copy()  # 初始化调试图像
        self.__red_lights = []  # 清空红色灯条列表
        self.__blue_lights = []  # 清空蓝色灯条列表

    def _separate_color_channel(self, color: ArmorColor) -> np.ndarray:
        """分离颜色通道（用于灯条检测，不提前增强）"""
        channels = cv2.split(self.__roi_image)  # 分离BGR通道
        if color == ArmorColor.RED:
            return cv2.subtract(channels[2], channels[0])  # R-B（突出红色）
        else:
            return cv2.subtract(channels[0], channels[2])  # B-R（突出蓝色）

    def _preprocess_image(self, gray_img: np.ndarray, color: ArmorColor) -> np.ndarray:
        """预处理图像（用于灯条检测）"""
        gray_img = cv2.GaussianBlur(gray_img, (3, 3), 0)  # 高斯模糊去噪
        # 二值化（分离灯条与背景）
        _, bin_img = cv2.threshold(
            gray_img,
            self.__detect_param.brightness_threshold,
            255,
            cv2.THRESH_BINARY
        )

        # 形态学操作：闭运算→开运算→膨胀→腐蚀（去除噪声，连接灯条）
        close_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3,3))
        open_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))

        bin_img = cv2.morphologyEx(bin_img, cv2.MORPH_CLOSE, close_kernel, iterations=1)  # 闭运算（填充内部孔洞）
        bin_img = cv2.morphologyEx(bin_img, cv2.MORPH_OPEN, open_kernel, iterations=1)  # 开运算（去除小噪声）
        bin_img = cv2.dilate(bin_img, close_kernel, iterations=1)  # 膨胀（扩大灯条）
        # 红色和蓝色腐蚀次数不同（根据实际情况调整）
        bin_img = cv2.erode(bin_img, close_kernel, iterations=0 if color == ArmorColor.RED else 1)
        return bin_img

    def _filter_light_contours(self, bin_img: np.ndarray, color: ArmorColor) -> List[LightDescriptor]:
        """筛选有效灯条（仅几何特征）"""
        light_list = []
        # 查找轮廓（仅外部轮廓，简化轮廓）
        contours, _ = cv2.findContours(bin_img.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(self.__debug_image, contours, -1, (0, 255, 0), 1)  # 绘制轮廓（调试用）

        for contour in contours:
            contour_area = cv2.contourArea(contour)  # 计算轮廓面积
            if contour_area < self.__detect_param.light_min_area:  # 过滤小面积轮廓
                continue

            if len(contour) < 8:  # 轮廓点数不足，无法拟合椭圆
                continue

            light_rot_rect = cv2.fitEllipse(contour)  # 拟合椭圆（获取旋转矩形）
            # 转换为列表便于修改
            rot_rect_list = [list(light_rot_rect[0]), list(light_rot_rect[1]), light_rot_rect[2]]
            self._adjust_rotated_rect(rot_rect_list)  # 调整旋转矩形的角度和尺寸

            width, height = rot_rect_list[1]
            if width / height > self.__detect_param.light_max_ratio:  # 宽长比过大，不是灯条
                continue

            # 坚实度不足（轮廓面积/边界矩形面积），不是灯条
            if contour_area / (width * height) < self.__detect_param.light_min_solidity:
                continue

            # 扩展灯条尺寸（用于后续装甲板顶点计算）
            rot_rect_list[1] = (
                width * self.__detect_param.light_extend_ratio,
                height * self.__detect_param.light_extend_ratio
            )
            adjusted_rect = (tuple(rot_rect_list[0]), tuple(rot_rect_list[1]), rot_rect_list[2])
            light_list.append(LightDescriptor(adjusted_rect))  # 添加到灯条列表

        # 将灯条添加到对应颜色的列表
        if color == ArmorColor.RED:
            self.__red_lights.extend(light_list)
        else:
            self.__blue_lights.extend(light_list)
        return light_list

    def _match_armors_from_lights(self, light_list: List[LightDescriptor], color: ArmorColor) -> List[ArmorDescriptor]:
        """仅通过灯条几何特征生成候选装甲板（不验证数字）"""
        candidate_armors = []  # 候选装甲板（未验证数字）
        if not light_list:  # 无灯条则返回空
            return candidate_armors

        light_list.sort(key=lambda x: x.center[0])  # 按x坐标排序灯条（便于左右匹配）
        is_matched = [False] * len(light_list)  # 标记灯条是否已匹配

        # 遍历灯条，尝试匹配左右灯条组成装甲板
        for left_idx in range(len(light_list)):
            if is_matched[left_idx]:  # 已匹配则跳过
                continue
            left_light = light_list[left_idx]

            for right_idx in range(left_idx + 1, len(light_list)):  # 只匹配右侧灯条
                if is_matched[right_idx]:  # 已匹配则跳过
                    continue
                right_light = light_list[right_idx]

                # 灯条几何校验
                angle_diff = abs(left_light.angle - right_light.angle)  # 角度差异
                if angle_diff > self.__detect_param.light_max_angle_diff:  # 角度差过大
                    continue

                max_len = max(left_light.length, right_light.length)  # 最大长度
                len_diff_ratio = abs(left_light.length - right_light.length) / max_len  # 长度差异比例
                if len_diff_ratio > self.__detect_param.light_max_height_diff_ratio:  # 长度差异过大
                    continue

                # 计算灯条中心距离和平均长度
                center_dist = math.hypot(
                    left_light.center[0] - right_light.center[0],
                    left_light.center[1] - right_light.center[1]
                )
                mean_len = (left_light.length + right_light.length) / 2
                # y方向差异比例（上下偏差）
                y_diff_ratio = abs(left_light.center[1] - right_light.center[1]) / mean_len
                # x方向差异比例（左右距离）
                x_diff_ratio = abs(left_light.center[0] - right_light.center[0]) / mean_len
                # 装甲板宽长比（中心距离/平均长度）
                armor_aspect_ratio = center_dist / mean_len

                # 过滤不符合条件的灯条对
                if (y_diff_ratio > self.__detect_param.light_max_y_diff_ratio or
                        x_diff_ratio < self.__detect_param.light_min_x_diff_ratio or
                        armor_aspect_ratio < self.__detect_param.armor_min_aspect_ratio or
                        armor_aspect_ratio > self.__detect_param.armor_max_aspect_ratio):
                    continue

                # 确定装甲板大小（大/小）
                armor_size = ArmorSize.BIG if armor_aspect_ratio > self.__detect_param.armor_big_ratio else ArmorSize.SMALL
                # 计算旋转分数（基于比例偏移和y差异）
                ratio_offset = max(self.__detect_param.armor_big_ratio - armor_aspect_ratio, 0) if armor_size == ArmorSize.BIG else max(self.__detect_param.armor_small_ratio - armor_aspect_ratio, 0)
                rotation_score = -(ratio_offset **2 + y_diff_ratio** 2)

                # 生成候选装甲板（不验证数字）
                armor = ArmorDescriptor()
                armor.initialize(
                    left_light=left_light,
                    right_light=right_light,
                    armor_size=armor_size,
                    gray_img=self._separate_color_channel(color),  # 初始用原始灰度图
                    rotation_score=rotation_score,
                    param=self.__detect_param,
                    color=color
                )
                candidate_armors.append(armor)
                is_matched[left_idx] = True  # 标记左灯条已匹配
                is_matched[right_idx] = True  # 标记右灯条已匹配
                break  # 一个左灯条只匹配一个右灯条

        return candidate_armors

    def _enhance_armor_digit(self, armor: ArmorDescriptor) -> np.ndarray:
        """对候选装甲板区域进行局部Gamma增强→去噪→返回增强后的灰度图"""
        # 1. 生成装甲板区域掩码
        mask = armor.get_roi_mask(self.__roi_image.shape)

        # 2. 对ROI图像的装甲板区域进行Gamma校正（BGR彩色图）
        enhanced_roi = ToolUtils.gamma_correction局部(
            self.__roi_image,  # 原始ROI图像（BGR）
            self.GAMMA_VALUE,
            mask
        )

        # 3. 按装甲板颜色提取目标通道，并设置对应二值化阈值
        if armor.color == ArmorColor.RED:
            target_channel = cv2.split(enhanced_roi)[2]  # R通道
            binary_threshold = 65  # 红色专用阈值
        else:
            target_channel = cv2.split(enhanced_roi)[0]  # B通道
            binary_threshold = 80  # 蓝色专用阈值

        # 对单通道进行二值化
        _, binary_channel = cv2.threshold(
            target_channel,
            binary_threshold,
            255,
            cv2.THRESH_BINARY
        )

        # 4. 重构为BGR图像（方便显示）
        b, g, r = cv2.split(enhanced_roi)
        if armor.color == ArmorColor.RED:
            enhanced_roi = cv2.merge([np.zeros_like(b), np.zeros_like(g), binary_channel])
        else:
            enhanced_roi = cv2.merge([binary_channel, np.zeros_like(g), np.zeros_like(r)])

        # # 显示处理后的图像
        # window_name = "Gamma Corrected Armor"
        # if not hasattr(self, "_gamma_window_created"):
        #     cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        #     cv2.resizeWindow(window_name, 480, 320)
        #     setattr(self, "_gamma_window_created", True)
        # cv2.imshow(window_name, enhanced_roi)
        # cv2.waitKey(1)

        # 5. 通道相减得到灰度图
        channels = cv2.split(enhanced_roi)
        if armor.color == ArmorColor.RED:
            enhanced_gray = cv2.subtract(channels[2], channels[0])  # R-B
        else:
            enhanced_gray = cv2.subtract(channels[0], channels[2])  # B-R

        # 新增：去噪处理（关键步骤）
        # 方法1：中值滤波（推荐，适合去除椒盐噪点，保留边缘）
        enhanced_gray = cv2.medianBlur(enhanced_gray, ksize=5)  # 3x3核（可改为5x5增强去噪，但可能模糊细节）

        cv2.waitKey(1)

        return enhanced_gray

    def _adjust_rotated_rect(self, rot_rect: List[Any]):
        # 调整旋转矩形的角度和尺寸（确保角度在合理范围）
        angle = rot_rect[2]
        width, height = rot_rect[1]

        # 标准化角度到[-90, 90)范围
        while angle >= 90.0:
            angle -= 180.0
        while angle < -90.0:
            angle += 180.0

        # 若角度接近90度，交换宽高并调整角度
        if angle >= 45.0:
            rot_rect[1] = (height, width)
            angle -= 90.0
        elif angle < -45.0:
            rot_rect[1] = (height, width)
            angle += 90.0

        rot_rect[2] = angle  # 更新角度

    def _draw_lights(self, light_list: List[LightDescriptor], color: ArmorColor):
        # 绘制灯条（调试用）
        draw_color = (0, 0, 255) if color == ArmorColor.RED else (255, 0, 0)  # 红色灯条画红色，蓝色画蓝色
        for light in light_list:
            rot_rect = light.get_rotated_rect()
            points = cv2.boxPoints(rot_rect).astype(np.int32).reshape((-1, 1, 2))  # 获取灯条顶点
            cv2.polylines(self.__debug_image, [points], True, draw_color, 2, lineType=cv2.LINE_AA)  # 绘制多边形

    def _draw_armors(self, armors: List[ArmorDescriptor]):
        # 绘制装甲板（调试用）
        for armor in armors:
            draw_color = (0, 0, 255) if armor.color == ArmorColor.RED else (255, 0, 0)  # 红色装甲板画红色，蓝色画蓝色
            points = np.array(armor.vertex, np.int32).reshape((-1, 1, 2))  # 获取装甲板顶点
            cv2.polylines(self.__debug_image, [points], True, draw_color, 2, lineType=cv2.LINE_AA)  # 绘制多边形

    def detect_by_color(self, color: ArmorColor) -> List[ArmorDescriptor]:
        """按颜色检测装甲板：候选生成→局部增强→数字验证"""
        # 1. 检测灯条并生成候选装甲板（仅几何特征）
        gray_img = self._separate_color_channel(color)  # 原始颜色通道（不增强）
        bin_img = self._preprocess_image(gray_img, color)  # 预处理（二值化+形态学）
        light_list = self._filter_light_contours(bin_img, color)  # 筛选灯条
        self._draw_lights(light_list, color)  # 绘制灯条（调试用）
        candidate_armors = self._match_armors_from_lights(light_list, color)  # 匹配生成候选装甲板

        # 2. 对每个候选装甲板进行局部增强并验证数字
        valid_armors = []
        for armor in candidate_armors:
            # a. 局部Gamma增强装甲板区域
            enhanced_gray = self._enhance_armor_digit(armor)

            # b. 从增强后的图像中提取数字正视图
            armor.get_front_img(enhanced_gray)
            # c. 模板匹配验证数字
            last_enemy = self.last_enemies[color]
            if armor.check_digit(self.small_templates, self.big_templates, last_enemy):
                valid_armors.append(armor)  # 仅保留数字有效的装甲板

        # 显示二值化图像（调试用）
        # mask_window_name = f"Mask - {'Red' if color == ArmorColor.RED else 'Blue'}"
        # cv2.namedWindow(mask_window_name, cv2.WINDOW_NORMAL)
        # cv2.resizeWindow(mask_window_name, 320, 240)
        # cv2.imshow(mask_window_name, bin_img)
        # cv2.waitKey(1)

        return valid_armors

    def match_tracks(self, curr_armors: List[ArmorDescriptor]) -> List[ArmorDescriptor]:
        # 目标跟踪：匹配当前装甲板与已有跟踪器
        # 过滤过期跟踪器（超过最大未匹配次数）
        self.__trackers = [t for t in self.__trackers if t.missed_count <= MAX_TRACK_AGE]

        # 无跟踪器或无当前装甲板时，直接创建新跟踪器
        if not self.__trackers or not curr_armors:
            for armor in curr_armors:
                armor.track_id = self.__next_track_id
                self.__trackers.append(ArmorTrack(armor, self.__next_track_id))
                self.__next_track_id += 1
            return curr_armors

        # 构建成本矩阵（用于匈牙利算法匹配）
        cost_matrix = []
        for tracker in self.__trackers:
            cost_row = []
            for armor in curr_armors:
                # 数字ID或颜色不同，直接赋高成本（不匹配）
                if tracker.enemy_num != armor.enemy_num:
                    cost_row.append(1000.0)
                    continue
                if tracker.color != armor.color:
                    cost_row.append(1000.0)
                    continue

                # 构建上一帧装甲板的特征（用于计算匹配分数）
                last_feature = tracker.features[-1]
                last_armor = ArmorDescriptor()
                last_armor.center = (last_feature[0], last_feature[1])
                last_armor.dimension = (last_feature[2], last_feature[3])
                last_armor.angle = last_feature[4]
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

                # 计算各项匹配分数
                iou = ToolUtils.calculate_iou(armor, last_armor)  # IOU分数
                iou_score = min(iou / IOU_THRESHOLD, 1.0) if iou > IOU_THRESHOLD else 0.0
                mahal_dist = ToolUtils.calculate_mahalanobis(tracker, armor)  # 马氏距离分数
                mahal_score = 1 - min(mahal_dist / MAHAL_THRESHOLD, 1.0)
                sa_score = ToolUtils.score_size_angle(tracker, armor)  # 尺寸角度分数
                lp_score = ToolUtils.score_light_pair(tracker, armor)  # 灯条对分数

                # 综合分数（权重相加）
                total_score = 0.3 * iou_score + 0.25 * mahal_score + 0.25 * sa_score + 0.2 * lp_score
                cost_row.append(1 - total_score)  # 成本=1-分数
            cost_matrix.append(cost_row)

        # 使用匈牙利算法进行匹配
        cost_np = np.array(cost_matrix)
        tracker_indices, armor_indices = linear_sum_assignment(cost_np)

        # 处理匹配结果
        matched_armor_ids = set()
        for t_idx, a_idx in zip(tracker_indices, armor_indices):
            if cost_np[t_idx, a_idx] < 1.0:  # 成本低于1.0视为匹配成功
                tracker = self.__trackers[t_idx]
                armor = curr_armors[a_idx]
                armor.track_id = tracker.track_id  # 赋予跟踪ID
                tracker.update(armor)  # 更新跟踪器
                matched_armor_ids.add(a_idx)
            else:
                self.__trackers[t_idx].missed_count += 1  # 匹配失败，增加未匹配次数

        # 为未匹配的当前装甲板创建新跟踪器
        for idx, armor in enumerate(curr_armors):
            if idx not in matched_armor_ids:
                armor.track_id = self.__next_track_id
                self.__trackers.append(ArmorTrack(armor, self.__next_track_id))
                self.__next_track_id += 1

        # 标记未匹配的跟踪器（增加未匹配次数）
        matched_track_ids = {a.track_id for a in curr_armors}
        for tracker in self.__trackers:
            if tracker.track_id not in matched_track_ids:
                tracker.missed_count += 1

        self._draw_armors(curr_armors)  # 绘制装甲板（调试用）
        return curr_armors


class FrameSource:
    # 帧源基类（抽象类）
    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.release()

    def get_frame(self) -> Optional[np.ndarray]:
        # 获取一帧图像（子类实现）
        raise NotImplementedError

    def release(self):
        # 释放资源（子类实现）
        pass


class CameraFrameSource(FrameSource):
    # 相机帧源（工业相机）
    def __init__(self, frame_queue: queue.Queue):
        self.frame_queue = frame_queue  # 帧队列
        self.camera = CameraCapture(frame_queue)  # 相机捕获器

    def __enter__(self):
        self.camera.__enter__()  # 初始化相机
        return self

    def get_frame(self) -> Optional[np.ndarray]:
        # 从队列获取一帧图像
        try:
            return self.frame_queue.get(block=False)
        except queue.Empty:  # 队列为空时等待
            time.sleep(0.001)
            return None

    def release(self):
        self.camera.__exit__(None, None, None)  # 释放相机资源


class VideoFrameSource(FrameSource):
    # 视频帧源（从视频文件读取）
    def __init__(self, video_path: str):
        self.cap = cv2.VideoCapture(video_path)  # 视频捕获器
        if not self.cap.isOpened():  # 打开失败则抛出异常
            raise FileNotFoundError(f"无法打开视频文件: {video_path}")

    def get_frame(self) -> Optional[np.ndarray]:
        # 读取一帧并缩放
        ret, frame = self.cap.read()
        if ret:
            return cv2.resize(frame, (480, 320), interpolation=cv2.INTER_LINEAR)
        return None  # 视频结束返回None

    def release(self):
        self.cap.release()  # 释放视频捕获器


class ImageFrameSource(FrameSource):
    # 图像帧源（从单张图像读取）
    def __init__(self, image_path: str):
        self.image = cv2.imread(image_path)  # 读取图像
        if self.image is None:  # 读取失败则抛出异常
            raise FileNotFoundError(f"无法打开图片文件: {image_path}")
        self.image = cv2.resize(self.image, (480, 320), interpolation=cv2.INTER_LINEAR)  # 缩放到固定尺寸

    def get_frame(self) -> Optional[np.ndarray]:
        # 返回图像副本（避免外部修改）
        return self.image.copy()

    def release(self):
        pass  # 无需释放资源


if __name__ == "__main__":
    import connectok  # 假设该模块存在（用于串口通信）

    # 模板文件夹路径（根据实际修改）
    SMALL_TEMPLATE_DIR = r"xyg\go_big"  # 小装甲数字模板（1-8）
    BIG_TEMPLATE_DIR = r"xyg\Template_b"    # 大装甲数字模板（11-18）

    # 输入方式设置
    DEFAULT_SOURCE = 1  # 1:摄像头 2:视频 3:图片
    DEFAULT_VIDEO_PATH = r".vidoe_material\red_and_blue.mp4"  # 视频文件绝对路径
    DEFAULT_IMAGE_PATH = r".vidoe_material\test.jpg"  # 图片文件绝对路径

    frame_queue = queue.Queue(maxsize=FRAME_QUEUE_MAXSIZE)  # 帧队列
    # 初始化装甲板检测器
    armor_detector = ArmorDetector(
        small_template_dir=SMALL_TEMPLATE_DIR,
        big_template_dir=BIG_TEMPLATE_DIR
    )

    # 创建主窗口
    main_window_name = "Armor Detection"
    cv2.namedWindow(main_window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(main_window_name, 480, 320)

    # 初始化帧源
    frame_source: FrameSource
    try:
        if DEFAULT_SOURCE == 1:
            frame_source = CameraFrameSource(frame_queue)
            print("使用摄像头")
        elif DEFAULT_SOURCE == 2:
            frame_source = VideoFrameSource(DEFAULT_VIDEO_PATH)
            print(f"使用视频: {DEFAULT_VIDEO_PATH}")
        elif DEFAULT_SOURCE == 3:
            frame_source = ImageFrameSource(DEFAULT_IMAGE_PATH)
            print(f"使用图片: {DEFAULT_IMAGE_PATH}")
        else:
            frame_source = CameraFrameSource(frame_queue)
    except Exception as e:
        print(f"帧源初始化失败，切换为摄像头: {e}")
        frame_source = CameraFrameSource(frame_queue)

    # # 串口初始化
    # SERIAL_PORT = "COM15"
    # BAUD_RATE = 115200
    # serial_ok = connectok.init_serial(SERIAL_PORT, BAUD_RATE)
    # if not serial_ok:
    #     print("[警告] 串口初始化失败")

    current_selected_idx = 0  # 当前选中的装甲板索引
    SCREEN_CENTER_X = 240  # 屏幕中心x坐标
    SCREEN_CENTER_Y = 160  # 屏幕中心y坐标

    # FPS计算
    last_time = time.time()
    fps = 0.0
    fps_alpha = 0.3  # FPS平滑系数

    try:
        with frame_source:
            print("按 'q' 退出，'a/d' 切换装甲板")
            while True:
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):  # 按q退出
                    break

                frame = frame_source.get_frame()  # 获取一帧图像
                if frame is None:
                    if DEFAULT_SOURCE == 2:  # 视频结束
                        print("视频结束")
                        break
                    time.sleep(0.001)
                    continue

                # FPS计算
                current_time = time.time()
                delta_time = current_time - last_time
                last_time = current_time
                current_fps = 1.0 / delta_time if delta_time > 0 else 0.0
                fps = fps_alpha * current_fps + (1 - fps_alpha) * fps  # 平滑FPS

                # 检测流程
                armor_detector.load_image(frame)  # 加载图像
                has_armor = armor_detector.detect_all_colors()  # 检测所有颜色装甲板
                current_armors = armor_detector.all_armors if has_armor else []  # 获取当前装甲板
                current_armors = armor_detector.match_tracks(current_armors)  # 目标跟踪匹配

                # 切换选中装甲板（按a/d）
                if (key == ord('a') or key == ord('d')) and current_armors:
                    # a键左移，d键右移
                    current_selected_idx = (current_selected_idx - 1) % len(current_armors) if key == ord('a') else (current_selected_idx + 1) % len(current_armors)

                # 统计信息
                current_red_armor = sum(1 for a in current_armors if a.color == ArmorColor.RED)  # 红色装甲板数量
                current_blue_armor = sum(1 for a in current_armors if a.color == ArmorColor.BLUE)  # 蓝色装甲板数量
                current_red_light = armor_detector.red_lights_count  # 红色灯条数量
                current_blue_light = armor_detector.blue_lights_count  # 蓝色灯条数量

                # 显示调试图像
                debug_img = armor_detector.debug_image
                if debug_img is not None:
                    x, y, w, h = armor_detector._ArmorDetector__roi
                    frame[y:y + h, x:x + w] = debug_img  # 将调试图像叠加到原图

                # 绘制统计信息
                start_x, start_y = 20, 20
                line_height = 15
                font = cv2.FONT_HERSHEY_SIMPLEX
                font_scale = 0.4
                font_thickness = 1
                text_list = [
                    f"FPS: {fps:.1f}",
                    f"r-t: {current_red_light}",
                    f"b-t: {current_blue_light}",
                    f"r-b: {current_red_armor}",
                    f"b-b: {current_blue_armor}"
                ]
                text_colors = [(255,255,255), (0,0,255), (255,0,0), (0,0,255), (255,0,0)]
                for i, (text, color) in enumerate(zip(text_list, text_colors)):
                    text_y = start_y + i * line_height
                    cv2.putText(frame, text, (start_x, text_y), font, font_scale, color, font_thickness, cv2.LINE_AA)


                # 绘制装甲板中心和数字
                x_roi, y_roi, _, _ = armor_detector._ArmorDetector__roi
                selected_dx, selected_dy = 0, 0
                for armor in current_armors:
                    if math.isnan(armor.center[0]) or math.isnan(armor.center[1]):  # 中心坐标无效则跳过
                        continue

                    # 计算原始图像中的中心坐标（ROI偏移补偿）
                    raw_center_x = int(armor.center[0] + x_roi)
                    raw_center_y = int(armor.center[1] + y_roi)
                    cv2.circle(frame, (raw_center_x, raw_center_y), 1, (0, 255, 255), -1)  # 绘制中心

                    # 绘制数字（仅有效装甲板）
                    if armor.has_valid_digit:
                        text_pos = (raw_center_x - 30, raw_center_y - 30)
                        cv2.putText(
                            frame,
                            str(armor.enemy_num),
                            text_pos,
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.6,
                            (0, 255, 255),
                            2,
                            cv2.LINE_AA
                        )

                    # 记录选中装甲板的偏移量（相对于屏幕中心）
                    if current_armors.index(armor) == current_selected_idx:
                        selected_dx = raw_center_x - SCREEN_CENTER_X
                        selected_dy = raw_center_y - SCREEN_CENTER_Y
                        # if serial_ok:  # 若串口有效，发送瞄准数据
                        #     connectok.send_aim_data(dx=selected_dx, dy=selected_dy)

                # 绘制选中装甲板瞄准星
                if current_armors:
                    selected_armor = current_armors[current_selected_idx % len(current_armors)]
                    # 计算瞄准中心（左右灯条中心的中点）
                    roi_center_x = (selected_armor.light_centers[0][0] + selected_armor.light_centers[1][0]) / 2
                    roi_center_y = (selected_armor.light_centers[0][1] + selected_armor.light_centers[1][1]) / 2
                    raw_center_x = int(roi_center_x + x_roi)  # 原始图像中的瞄准中心x
                    raw_center_y = int(roi_center_y + y_roi)  # 原始图像中的瞄准中心y
                    line_len = 10  # 瞄准线长度
                    # 绘制十字瞄准星
                    cv2.line(frame, (raw_center_x - line_len, raw_center_y), (raw_center_x + line_len, raw_center_y), (0,255,0), 2)
                    cv2.line(frame, (raw_center_x, raw_center_y - line_len), (raw_center_x, raw_center_y + line_len), (0,255,0), 2)
                    cv2.circle(frame, (raw_center_x, raw_center_y), 5, (0,255,255), -1)  # 中心圆点

                cv2.imshow(main_window_name, frame)  # 显示主窗口

    except Exception as e:
        print(f"程序异常：{str(e)}")
    finally:
        connectok.close_serial()  # 关闭串口
        cv2.destroyAllWindows()  # 关闭所有窗口
        print("资源已释放")