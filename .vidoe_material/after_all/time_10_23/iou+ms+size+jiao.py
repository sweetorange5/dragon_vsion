# 导入必要的第三方库
import cv2  # OpenCV库：用于视频读取、图像预处理、轮廓检测、绘图等核心视觉操作
import numpy as np  # 数值计算库：用于矩阵运算、数组处理（如装甲板顶点、特征向量）
import math  # 数学工具库：用于欧氏距离、指数函数（如尺寸得分计算）
from typing import List, Tuple, Any  # 类型提示库：明确函数参数和返回值类型，提升代码可读性
from collections import Counter  # 计数器库：用于统计装甲板数量的众数（3秒统计窗口）
import time  # 计时库：用于控制统计间隔、视频播放速度（按FPS控制延迟）
from scipy.optimize import linear_sum_assignment  # 匈牙利算法：用于多目标帧间最优匹配


# ---------------------- 核心常量定义 ----------------------
# 颜色标识：区分装甲板/灯条颜色（RED=1，BLUE=0，便于后续条件判断）
RED = 1
BLUE = 0
# 装甲板类型：区分大型（车身侧面）和小型（炮塔）装甲板
BIG_ARMOR = 1
SMALL_ARMOR = 0
UNKNOWN_ARMOR = -1# 未知装甲板（初始化默认值）
# 帧间关联阈值：控制跟踪器匹配的松紧程度（可根据实际场景微调）
IOU_THRESHOLD = 0.1               # IOU最小阈值（过滤明显不重叠的目标，值越小容忍度越高）
MAHAL_THRESHOLD = 50.0            # 马氏距离最大阈值（过滤特征差异过大的目标）
SIZE_CHANGE_THRESHOLD = 0.2       # 尺寸最大变化率（≤20%，超过则认为不匹配）
ANGLE_DIFF_THRESHOLD = 10.0       # 角度最大差值（≤10°，超过则认为不匹配）
MAX_TRACK_AGE = 8                  # 跟踪器最大未匹配帧数（延长至8帧，解决短暂丢失后ID重置问题）


# ---------------------- 灯条描述符类 ----------------------
class LightDescriptor:
    """
    灯条描述符类：封装单个灯条的几何特征，便于后续装甲板配对和跟踪
    存储灯条的位置、尺寸、角度等核心信息，提供格式转换方法（用于绘图）
    """
    def __init__(self, light: Tuple[Tuple[float, float], Tuple[float, float], float]):
        self.width = light[1][0]          # 灯条宽度（短边，单位：像素）
        self.length = light[1][1]         # 灯条长度（长边，单位：像素）
        self.center = light[0]            # 灯条中心坐标 (x, y)（像素坐标系）
        self.angle = light[2]             # 灯条旋转角度（已归一化到[-45°,45°]，便于后续匹配）
        self.area = self.width * self.length  # 灯条近似面积（用于过滤小噪声）

    def rec(self) -> Tuple[Tuple[float, float], Tuple[float, float], float]:
        """
        将灯条特征转换为OpenCV旋转矩形格式
        返回格式：(中心坐标, (宽度, 高度), 旋转角度)，用于cv2.drawContours等绘图函数
        """
        return (self.center, (self.width, self.length), self.angle)


# ---------------------- 装甲板检测参数配置类 ----------------------
class ArmorParam:
    """
    装甲板检测参数配置类：统一管理所有检测阈值，便于后续参数调优和维护
    按功能分类存储阈值（颜色亮度、灯条筛选、配对、类型判定等）
    """
    def __init__(self):
        # 1. 颜色与亮度阈值：控制灯条颜色分离的灵敏度
        self.brightness_threshold = 90                # 亮度阈值（灰度图中，高于此值视为亮区，即灯条候选）
        self.light_color_detect_extend_ratio = 1.1     # 灯条检测区域扩展比例（避免装甲板主体被截断）

        # 2. 灯条筛选阈值：过滤非灯条的噪声轮廓（如反光点、小杂质）
        self.light_min_area = 100.0                    # 灯条最小面积（小于此值的轮廓视为噪声，过滤）
        self.light_max_ratio = 0.6                    # 灯条最大宽长比（宽/长>0.6视为非长条，过滤）
        self.light_contour_min_solidity = 0.5          # 灯条轮廓紧凑度（面积/外接矩形面积，<0.5视为不规则，过滤）

        # 3. 灯条配对阈值：判断两个灯条是否能组成装甲板（基于结构特征）
        self.light_max_angle_diff_ = 7.0               # 左右灯条最大角度差（>7°视为不对称，不配对）
        self.light_max_height_diff_ratio_ = 1        # 左右灯条长度差比例（长度差/最长灯条长度>0.2，不配对）
        self.light_max_y_diff_ratio_ = 1               # 左右灯条Y轴偏差比例（Y差/平均长度>1，不配对）
        self.light_min_x_diff_ratio_ = 1.5             # 左右灯条X轴最小间距比例（X间距/平均长度<1.5，不配对）

        # 4. 装甲板类型判定阈值：区分大型和小型装甲板
        self.armor_big_armor_ratio = 3.2              # 大型装甲板判定比例（灯条间距/平均长度>3.2，视为大型）
        self.armor_small_armor_ratio = 2.0            # 小型装甲板判定比例（灯条间距/平均长度≤2.0，视为小型）
        self.armor_min_aspect_ratio_ = 2.0            # 装甲板最小宽高比（宽/高<2.0，视为无效）
        self.armor_max_aspect_ratio_ = 2.9            # 装甲板最大宽高比（宽/高>2.9，视为无效）

        # 5. 辅助参数：用于尺寸得分计算（面积越大，得分越高，优先选择）
        self.area_normalized_base = 1000.0            # 面积归一化基准（避免面积过大导致得分溢出）


# ---------------------- 装甲板描述符类 ----------------------
class ArmorDescriptor:
    """
    装甲板描述符类：封装单个装甲板的完整信息，包括几何特征、颜色、跟踪ID等
    提供初始化、透视变换（获取正视图）、属性重置等方法，支撑检测和跟踪流程
    """
    def __init__(self):
        # 灯条相关特征
        self.lightPairs = [None, None]    # 左右灯条旋转矩形（[0]左灯，[1]右灯，格式同LightDescriptor.rec()）
        # 评分相关特征
        self.sizeScore = 0.0              # 尺寸得分（面积越大得分越高，用于目标优先级排序）
        self.rotationScore = 0.0          # 旋转得分（配对偏差越小得分越高，用于过滤畸形装甲板）
        # 几何相关特征
        self.vertex = [(0.0, 0.0)] * 4    # 装甲板四个顶点（顺时针顺序：上左、上右、下右、下左）
        self.frontImg = None              # 装甲板正视图（透视变换后，预留用于数字识别）
        # 类型与颜色特征
        self.type = UNKNOWN_ARMOR         # 装甲板类型（BIG_ARMOR/SMALL_ARMOR/UNKNOWN_ARMOR）
        self.color = -1                   # 装甲板颜色（RED=1，BLUE=0，-1为未初始化）
        self.id = ""                      # 临时ID（格式：颜色_中心x_中心y，用于调试区分）
        # 帧间跟踪相关特征（核心，用于匹配）
        self.center = (0.0, 0.0)          # 装甲板中心坐标（x, y，像素坐标系）
        self.size = (0.0, 0.0)            # 装甲板尺寸（宽度：上边缘长度；高度：右边缘长度，单位：像素）
        self.angle = 0.0                  # 装甲板平均旋转角度（左右灯条角度均值，便于跟踪匹配）
        self.light_centers = [(0.0, 0.0), (0.0, 0.0)]  # 左右灯条中心坐标（用于灯条配对关系验证）
        self.track_id = -1                # 稳定跟踪ID（帧间唯一，-1为未分配）

    def initialize(self, l_light: LightDescriptor, r_light: LightDescriptor, armor_type: int,
                   gray_img: np.ndarray, rotation_score: float, param: ArmorParam, color: int):
        """
        初始化装甲板信息（核心方法，在灯条配对成功后调用）
        参数说明：
            l_light: 左灯条的LightDescriptor对象
            r_light: 右灯条的LightDescriptor对象
            armor_type: 装甲板类型（BIG_ARMOR/SMALL_ARMOR）
            gray_img: 颜色分离后的灰度图（用于提取装甲板正视图）
            rotation_score: 旋转得分（预先计算的配对偏差得分）
            param: ArmorParam对象（检测参数配置）
            color: 装甲板颜色（RED=1，BLUE=0）
        """
        # 1. 存储左右灯条的旋转矩形
        self.lightPairs[0] = l_light.rec()
        self.lightPairs[1] = r_light.rec()

        # 2. 扩展灯条区域（避免装甲板主体被截断，确保顶点覆盖完整装甲板）
        ex_l_size = (int(self.lightPairs[0][1][0]), int(self.lightPairs[0][1][1]) * 2)
        ex_r_size = (int(self.lightPairs[1][1][0]), int(self.lightPairs[1][1][1]) * 2)
        ex_l_light = (self.lightPairs[0][0], ex_l_size, self.lightPairs[0][2])
        ex_r_light = (self.lightPairs[1][0], ex_r_size, self.lightPairs[1][2])

        # 3. 计算装甲板四个顶点（基于扩展后的灯条旋转矩形）
        pts_l = self.get_rotated_rect_points(ex_l_light)  # 左灯条四个顶点
        pts_r = self.get_rotated_rect_points(ex_r_light)  # 右灯条四个顶点
        # 按顺时针顺序组合装甲板顶点（上左、上右、下右、下左）
        self.vertex = [pts_l[2], pts_r[1], pts_r[0], pts_l[3]]

        # 4. 存储基础属性（类型、旋转得分、颜色）
        self.type = armor_type
        self.rotationScore = rotation_score
        self.color = color

        # 5. 提取装甲板正视图（透视变换，将倾斜装甲板转为正方向，便于后续数字识别）
        self.get_front_img(gray_img)

        # 6. 计算尺寸得分（基于装甲板面积，面积越大得分越高，用指数函数避免得分溢出）
        armor_area = cv2.contourArea(np.array(self.vertex))  # 装甲板轮廓面积
        normalized_area = armor_area / param.area_normalized_base  # 面积归一化
        self.sizeScore = math.exp(normalized_area)  # 指数得分（面积越大，得分越显著）

        # 7. 初始化帧间跟踪相关特征（核心，用于后续匹配）
        self.center = (np.mean([v[0] for v in self.vertex]), np.mean([v[1] for v in self.vertex]))  # 中心坐标（均值计算）
        self.size = (np.linalg.norm(np.array(self.vertex[0]) - np.array(self.vertex[1])),  # 宽度（上边缘两点距离）
                     np.linalg.norm(np.array(self.vertex[1]) - np.array(self.vertex[2])))  # 高度（右边缘两点距离）
        self.angle = (self.lightPairs[0][2] + self.lightPairs[1][2]) / 2  # 平均角度（左右灯条角度均值）
        self.light_centers = [self.lightPairs[0][0], self.lightPairs[1][0]]  # 左右灯条中心（直接从灯条取）
        self.id = f"{color}_{int(self.center[0])}_{int(self.center[1])}"  # 临时ID（便于调试时区分不同装甲板）

    @staticmethod
    def get_rotated_rect_points(rot_rect: Tuple[Tuple[float, float], Tuple[float, float], float]) -> List[Tuple[float, float]]:
        """
        计算旋转矩形的四个顶点（静态方法，可直接调用）
        参数：rot_rect - OpenCV旋转矩形格式（中心坐标, (宽, 高), 角度）
        返回：四个顶点的列表，顺序为[左下, 左上, 右上, 右下]（OpenCV默认顺序）
        """
        box = cv2.boxPoints(rot_rect)  # OpenCV内置函数，计算旋转矩形顶点
        return [(p[0], p[1]) for p in box]  # 转换为列表格式，便于后续处理

    def get_front_img(self, gray_img: np.ndarray):
        """
        透视变换获取装甲板正视图（将倾斜的装甲板转为水平正方向，便于数字识别）
        参数：gray_img - 颜色分离后的灰度图（仅含当前装甲板颜色的亮区）
        """
        tl, tr, br, bl = self.vertex  # 装甲板四个顶点（上左、上右、下右、下左）
        # 按装甲板类型设置正视图尺寸（大型和小型装甲板尺寸不同，适配后续数字识别）
        if self.type == BIG_ARMOR:
            width, height = 92, 50  # 大型装甲板正视图尺寸（宽92，高50）
        else:
            width, height = 50, 50  # 小型装甲板正视图尺寸（宽50，高50）
        # 透视变换矩阵计算（将装甲板顶点映射到正方向矩形）
        src = np.float32([tl, tr, br, bl])  # 原始顶点（装甲板倾斜顶点）
        dst = np.float32([[0, 0], [width, 0], [width, height], [0, height]])  # 目标顶点（正方向矩形）
        persp_mat = cv2.getPerspectiveTransform(src, dst)  # 计算透视变换矩阵
        # 执行透视变换，得到正视图
        self.frontImg = cv2.warpPerspective(gray_img, persp_mat, (width, height))

    def clear(self):
        """重置装甲板属性（用于重新初始化或释放资源）"""
        self.rotationScore = 0
        self.sizeScore = 0
        self.vertex = [(0.0, 0.0)] * 4
        self.type = UNKNOWN_ARMOR
        self.color = -1
        self.track_id = -1


# ---------------------- 跟踪器类 ----------------------
class ArmorTrack:
    """
    装甲板跟踪器类：记录单个装甲板的历史特征，支撑帧间匹配（马氏距离、特征更新）
    存储历史特征、协方差矩阵、跟踪状态（存活帧数、丢失帧数），提供更新和预测方法
    """
    def __init__(self, armor: ArmorDescriptor, track_id: int):
        self.track_id = track_id          # 跟踪ID（与装甲板track_id对应，帧间唯一）
        self.color = armor.color           # 装甲板颜色（跟踪过程中颜色不变，用于快速过滤不匹配目标）
        self.age = 0                       # 跟踪器存活帧数（记录跟踪成功的总帧数）
        self.missed_count = 0              # 连续未匹配帧数（超过MAX_TRACK_AGE则删除跟踪器）
        # 历史特征列表：每个元素为[中心x, 中心y, 宽度, 高度, 角度]（保留最近10帧，平衡实时性和稳定性）
        self.features = [np.array([armor.center[0], armor.center[1],
                                   armor.size[0], armor.size[1],
                                   armor.angle])]
        self.cov_matrix = None             # 特征协方差矩阵（动态更新，用于马氏距离计算）
        self.update_cov_matrix()           # 初始化协方差矩阵

    def update(self, armor: ArmorDescriptor):
        """
        用当前帧的装甲板更新跟踪器（跟踪成功时调用）
        参数：armor - 当前帧匹配成功的装甲板对象
        """
        self.age += 1                      # 存活帧数+1
        self.missed_count = 0              # 重置未匹配计数（跟踪成功）
        # 添加当前帧特征到历史列表
        new_feature = np.array([armor.center[0], armor.center[1],
                                armor.size[0], armor.size[1],
                                armor.angle])
        self.features.append(new_feature)
        # 保留最近10帧特征（避免历史数据过多导致计算缓慢或特征漂移）
        if len(self.features) > 10:
            self.features.pop(0)
        self.update_cov_matrix()  # 更新协方差矩阵（基于最新历史特征）

    def update_cov_matrix(self):
        """
        更新特征协方差矩阵（用于马氏距离计算，衡量特征的离散程度）
        仅当历史特征≥3帧时计算真实协方差，否则用单位矩阵替代（避免计算误差）
        """
        if len(self.features) >= 3:
            # 协方差矩阵计算：np.cov要求每行是特征维度，故转置（features.shape=(n,5)→转置后(5,n)）
            self.cov_matrix = np.cov(np.array(self.features).T)
        else:
            # 特征不足时，用放大的单位矩阵替代（降低马氏距离权重，避免误判）
            self.cov_matrix = np.eye(5) * 100

    def predict_feature(self):
        """
        预测下一帧的特征（基于历史特征的线性趋势，用于丢失帧后的匹配）
        返回：预测的特征向量[中心x, 中心y, 宽度, 高度, 角度]
        """
        if len(self.features) < 2:
            # 历史特征不足2帧，无法预测，直接返回最近一帧特征
            return self.features[-1]
        # 线性预测：用最近两帧的差值作为增量（假设目标匀速运动）
        delta = self.features[-1] - self.features[-2]  # 最近两帧特征差值
        return self.features[-1] + delta  # 预测特征 = 最近一帧特征 + 增量


# ---------------------- 帧间关联核心辅助函数 ----------------------
def calculate_iou(armor1: ArmorDescriptor, armor2: ArmorDescriptor) -> float:
    """
    计算两个装甲板的IOU（交并比，用于衡量位置重叠程度）
    基于装甲板的外接矩形计算（简化计算，兼顾效率和准确性）
    参数：
        armor1: 装甲板1（如跟踪器历史装甲板）
        armor2: 装甲板2（如当前帧装甲板）
    返回：IOU值（0~1，值越大重叠度越高，匹配度越高）
    """
    # 1. 计算两个装甲板的外接矩形（格式：(x, y, w, h)，x/y为左上角坐标，w/h为宽/高）
    rect1 = cv2.boundingRect(np.array(armor1.vertex, dtype=np.int32))
    rect2 = cv2.boundingRect(np.array(armor2.vertex, dtype=np.int32))
    x1, y1, w1, h1 = rect1
    x2, y2, w2, h2 = rect2

    # 2. 计算交集区域的坐标（若无交集则交集面积为0）
    inter_x1 = max(x1, x2)  # 交集左上角x（取两个矩形左上角x的最大值）
    inter_y1 = max(y1, y2)  # 交集左上角y（取两个矩形左上角y的最大值）
    inter_x2 = min(x1 + w1, x2 + w2)  # 交集右下角x（取两个矩形右下角x的最小值）
    inter_y2 = min(y1 + h1, y2 + h2)  # 交集右下角y（取两个矩形右下角y的最小值）
    # 交集面积（若inter_x2 < inter_x1或inter_y2 < inter_y1，则面积为0）
    inter_area = max(0, inter_x2 - inter_x1) * max(0, inter_y2 - inter_y1)

    # 3. 计算并集区域面积（并集 = 面积1 + 面积2 - 交集，避免重复计算）
    area1 = w1 * h1  # 装甲板1的外接矩形面积
    area2 = w2 * h2  # 装甲板2的外接矩形面积
    union_area = area1 + area2 - inter_area

    # 4. 返回IOU值（若并集为0，返回0，避免除以0错误）
    return inter_area / union_area if union_area > 0 else 0.0


def calculate_mahalanobis(track: ArmorTrack, armor: ArmorDescriptor) -> float:
    """
    计算当前装甲板与跟踪器的马氏距离（衡量特征相似度，对异常值更敏感）
    参数：
        track: 跟踪器对象（含历史特征和协方差矩阵）
        armor: 当前帧装甲板对象（含当前特征）
    返回：马氏距离值（值越小，特征相似度越高，匹配度越高）
    """
    # 1. 获取预测特征（跟踪器预测的当前帧特征）和当前特征
    pred_feature = track.predict_feature()  # 跟踪器预测的特征
    curr_feature = np.array([armor.center[0], armor.center[1],
                             armor.size[0], armor.size[1],
                             armor.angle])  # 当前装甲板特征

    # 2. 计算特征差值（当前特征 - 预测特征）
    diff = curr_feature - pred_feature

    # 3. 处理协方差矩阵（添加微小扰动，避免矩阵奇异导致逆矩阵计算失败）
    cov = track.cov_matrix
    cov += np.eye(5) * 1e-6  # 加1e-6的单位矩阵，确保矩阵非奇异
    try:
        inv_cov = np.linalg.inv(cov)  # 计算协方差矩阵的逆矩阵
    except np.linalg.LinAlgError:
        # 极端情况下（逆矩阵仍失败），用单位矩阵替代
        inv_cov = np.eye(5)

    # 4. 计算马氏距离（公式：sqrt((x-μ)^T * Σ⁻¹ * (x-μ))，x为当前特征，μ为预测特征，Σ为协方差矩阵）
    mahal_dist = np.sqrt(np.dot(np.dot(diff.T, inv_cov), diff))
    return mahal_dist


def score_size_angle(track: ArmorTrack, armor: ArmorDescriptor) -> float:
    """
    计算尺寸与角度一致性评分（衡量当前装甲板与跟踪器历史特征的稳定性）
    参数：
        track: 跟踪器对象（含历史特征）
        armor: 当前帧装甲板对象
    返回：评分（0~1，值越大，尺寸和角度变化越小，匹配度越高）
    """
    # 1. 获取跟踪器最近一帧的特征（作为参考基准）
    last_feature = track.features[-1]
    last_size = (last_feature[2], last_feature[3])  # 历史尺寸（宽度，高度）
    last_angle = last_feature[4]  # 历史角度

    # 2. 计算尺寸变化率（宽度变化率和高度变化率，取最大值）
    w_ratio = abs(armor.size[0] - last_size[0]) / last_size[0]  # 宽度变化率
    h_ratio = abs(armor.size[1] - last_size[1]) / last_size[1]  # 高度变化率
    # 尺寸评分：变化率≤SIZE_CHANGE_THRESHOLD（20%）得1分，超过则线性降低
    size_score = 1 - min(max(w_ratio, h_ratio) / SIZE_CHANGE_THRESHOLD, 1.0)

    # 3. 计算角度差（当前角度与历史角度的绝对差）
    angle_diff = abs(armor.angle - last_angle)
    # 角度评分：角度差≤ANGLE_DIFF_THRESHOLD（10°）得1分，超过则线性降低
    angle_score = 1 - min(angle_diff / ANGLE_DIFF_THRESHOLD, 1.0)

    # 4. 返回平均评分（尺寸和角度各占50%权重）
    return (size_score + angle_score) / 2


def score_light_pair(track: ArmorTrack, armor: ArmorDescriptor) -> float:
    """
    计算灯条配对关系评分（验证当前装甲板的灯条是否与跟踪器历史灯条位置一致）
    参数：
        track: 跟踪器对象（含历史特征）
        armor: 当前帧装甲板对象（含当前灯条中心）
    返回：评分（0~1，值越大，灯条位置关系越一致，匹配度越高）
    """
    # 1. 获取跟踪器最近一帧的特征（用于还原历史灯条中心）
    last_feature = track.features[-1]
    armor_center_last = (last_feature[0], last_feature[1])  # 历史装甲板中心

    # 2. 计算当前灯条相对装甲板中心的偏移量（假设偏移量在跟踪过程中不变）
    curr_l_offset = (armor.light_centers[0][0] - armor.center[0],
                     armor.light_centers[0][1] - armor.center[1])  # 左灯偏移
    curr_r_offset = (armor.light_centers[1][0] - armor.center[0],
                     armor.light_centers[1][1] - armor.center[1])  # 右灯偏移

    # 3. 还原跟踪器历史灯条中心（基于历史装甲板中心和当前偏移量）
    last_l_center = (armor_center_last[0] + curr_l_offset[0],
                     armor_center_last[1] + curr_l_offset[1])  # 历史左灯中心
    last_r_center = (armor_center_last[0] + curr_r_offset[0],
                     armor_center_last[1] + curr_r_offset[1])  # 历史右灯中心

    # 4. 检查左右灯条顺序（左灯必须在左，右灯必须在右，否则直接得0分）
    if not (armor.light_centers[0][0] < armor.light_centers[1][0] and
            last_l_center[0] < last_r_center[0]):
        return 0.0

    # 5. 计算灯条匹配距离（正确匹配 vs 交叉匹配）
    # 正确匹配距离：当前左灯→历史左灯，当前右灯→历史右灯
    dist_l = np.hypot(armor.light_centers[0][0] - last_l_center[0],
                      armor.light_centers[0][1] - last_l_center[1])
    dist_r = np.hypot(armor.light_centers[1][0] - last_r_center[0],
                      armor.light_centers[1][1] - last_r_center[1])
    # 交叉匹配距离：当前左灯→历史右灯（错误匹配的参考）
    dist_cross = np.hypot(armor.light_centers[0][0] - last_r_center[0],
                          armor.light_centers[0][1] - last_r_center[1])

    # 6. 评分：正确匹配距离应显著小于交叉匹配距离，否则得0分
    if dist_l + dist_r >= dist_cross * 2:
        return 0.0
    # 正确匹配距离越小，得分越高（线性映射到0~1）
    return 1 - (dist_l + dist_r) / (dist_cross * 2)


# ---------------------- 装甲板检测器核心类 ----------------------
class ArmorDetector:
    """
    装甲板检测器类：整合装甲板检测（颜色分离、灯条筛选、配对）和帧间跟踪（匹配、更新）
    提供加载图像、检测、绘制、跟踪匹配等方法，是整个流程的核心调度类
    """
    def __init__(self):
        # 图像相关属性
        self._src_img = None       # 原始输入图像（未处理的帧图像）
        self._roi = None           # 感兴趣区域（ROI，格式：(x, y, w, h)，排除边缘噪声）
        self._roi_img = None       # ROI区域图像（仅处理ROI，提高效率）
        self._debug_img = None     # 调试图像（绘制灯条、装甲板框、ID，用于可视化）
        # 检测相关属性
        self._param = ArmorParam() # 检测参数配置对象（统一管理阈值）
        self._all_armors = []      # 检测阶段的原始装甲板列表（无跟踪ID，仅含几何和颜色特征）
        # 跟踪相关属性
        self.tracks = []           # 跟踪器列表（存储所有活跃的ArmorTrack对象）
        self.next_track_id = 0     # 下一个可用的跟踪ID（自增，确保帧间唯一）

    def load_img(self, img: np.ndarray):
        """
        加载图像并设置感兴趣区域（ROI）
        作用：排除图像边缘的噪声（如镜头边缘畸变、无关物体），提高检测效率
        参数：img - 原始帧图像（BGR格式，OpenCV默认读取格式）
        """
        self._src_img = img.copy()  # 保存原始图像（避免后续处理修改原始数据）
        height, width = self._src_img.shape[:2]  # 获取图像分辨率（高度，宽度）
        # 设置ROI：边缘偏移50像素（排除边缘噪声），格式：(x, y, w, h)
        self._roi = (50, 50, width - 100, height - 100)
        x, y, w, h = self._roi
        # 提取ROI区域图像（仅处理ROI，减少计算量）
        self._roi_img = self._src_img[y:y+h, x:x+w].copy()
        self._debug_img = self._roi_img.copy()  # 初始化调试图像（基于ROI）

    def separate_color_by_type(self, color: int) -> np.ndarray:
        """
        按颜色分离通道（突出目标颜色的灯条，抑制其他颜色）
        参数：color - 目标颜色（RED=1，BLUE=0）
        返回：颜色分离后的灰度图（目标颜色灯条为亮区，其他为暗区）
        """
        # 拆分ROI图像的B、G、R三通道（OpenCV图像格式为BGR）
        channels = cv2.split(self._roi_img)
        if color == RED:
            # 红色灯条：用R通道 - B通道（红色区域差值大，呈现亮区）
            return cv2.subtract(channels[2], channels[0])
        else:
            # 蓝色灯条：用B通道 - R通道（蓝色区域差值大，呈现亮区）
            return cv2.subtract(channels[0], channels[2])

    def preprocess(self, gray_img: np.ndarray, color: int) -> np.ndarray:
        """
        图像预处理（高斯模糊→二值化→形态学操作）
        作用：降噪、增强灯条区域、抑制噪声，为后续轮廓检测做准备
        参数：
            gray_img: 颜色分离后的灰度图
            color: 目标颜色（RED=1，BLUE=0，不同颜色适配不同形态学操作）
        返回：预处理后的二值图（灯条为白色，背景为黑色）
        """
        # 1. 高斯模糊（降噪：消除高频噪声，避免轮廓检测误判）
        gray_img = cv2.GaussianBlur(gray_img, (5, 5), 0)  # 5x5卷积核，标准差0

        # 2. 亮度二值化（将灰度图转为二值图，保留亮区（灯条候选））
        _, bin_img = cv2.threshold(gray_img, self._param.brightness_threshold, 255, cv2.THRESH_BINARY)
        # 参数说明：threshold=亮度阈值，maxval=255（亮区赋值），type=THRESH_BINARY（高于阈值为255，否则0）

        # 3. 形态学操作（根据颜色适配，进一步增强灯条、抑制噪声）
        if color == RED:
            # 红色灯条：加强闭运算（填充灯条内部空洞）+ 腐蚀（细化灯条，避免过宽）
            close_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 5))  # 3x5矩形闭运算核
            bin_bright_img = cv2.morphologyEx(bin_img, cv2.MORPH_CLOSE, close_kernel, iterations=1)
            open_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 4))  # 3x4矩形开运算核（消除小噪声）
            bin_bright_img = cv2.morphologyEx(bin_bright_img, cv2.MORPH_OPEN, open_kernel, iterations=1)
            # 膨胀后腐蚀（先膨胀恢复灯条宽度，再腐蚀细化）
            bin_bright_img = cv2.dilate(bin_bright_img, close_kernel, iterations=1)
            bin_bright_img = cv2.erode(bin_bright_img, close_kernel, iterations=1)
        else:
            # 蓝色灯条：常规形态学操作（闭运算填充空洞，开运算消除小噪声）
            close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))  # 5x5椭圆形闭运算核
            bin_bright_img = cv2.morphologyEx(bin_img, cv2.MORPH_CLOSE, close_kernel, iterations=1)
            open_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))  # 3x3矩形开运算核
            bin_bright_img = cv2.morphologyEx(bin_bright_img, cv2.MORPH_OPEN, open_kernel, iterations=1)
            bin_bright_img = cv2.erode(bin_bright_img, close_kernel, iterations=1)  # 轻微腐蚀降噪

        return bin_bright_img

    def filter_contours(self, bin_img: np.ndarray) -> List[LightDescriptor]:
        """
        轮廓筛选（从二值图中提取有效灯条轮廓，过滤噪声）
        参数：bin_img - 预处理后的二值图（灯条为白色，背景为黑色）
        返回：有效灯条的LightDescriptor对象列表
        """
        light_infos = []  # 存储有效灯条
        # 1. 提取轮廓（仅提取最外层轮廓，简化计算）
        contours, _ = cv2.findContours(bin_img.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        # 绘制所有轮廓（调试用，绿色，线宽1）
        cv2.drawContours(self._debug_img, contours, -1, (0, 255, 0), 1)

        # 2. 逐个筛选轮廓（按灯条特征过滤）
        for contour in contours:
            # 2.1 面积过滤（小于light_min_area的轮廓视为噪声，过滤）
            contour_area = cv2.contourArea(contour)
            if contour_area < self._param.light_min_area:
                continue

            # 2.2 轮廓点数过滤（少于5点无法拟合椭圆，过滤）
            if len(contour) < 5:
                continue

            # 2.3 拟合旋转矩形并归一化（角度、宽长比）
            light_rot_rect = cv2.fitEllipse(contour)  # 拟合椭圆（返回旋转矩形格式）
            light_rec = [list(light_rot_rect[0]), list(light_rot_rect[1]), light_rot_rect[2]]  # 转为列表便于修改
            self.adjust_rec(light_rec)  # 归一化（角度到[-45°,45°]，宽<长）

            # 2.4 宽长比过滤（宽/长>light_max_ratio视为非长条，过滤）
            width, height = light_rec[1]
            if width / height > self._param.light_max_ratio:
                continue

            # 2.5 紧凑度过滤（轮廓面积/外接矩形面积 < light_contour_min_solidity，视为不规则，过滤）
            if contour_area / (width * height) < self._param.light_contour_min_solidity:
                continue

            # 2.6 扩展灯条区域（避免后续装甲板顶点计算时截断主体）
            light_rec[1] = (width * self._param.light_color_detect_extend_ratio,
                            height * self._param.light_color_detect_extend_ratio)
            # 转为元组格式，创建LightDescriptor对象
            adjusted_rot_rect = (tuple(light_rec[0]), tuple(light_rec[1]), light_rec[2])
            light_infos.append(LightDescriptor(adjusted_rot_rect))

        return light_infos

    def match_armor_by_color(self, light_infos: List[LightDescriptor], color: int) -> List[ArmorDescriptor]:
        """
        灯条配对（将两个符合条件的灯条组成装甲板）
        参数：
            light_infos: 有效灯条列表（同一种颜色）
            color: 装甲板颜色（RED=1，BLUE=0）
        返回：配对成功的ArmorDescriptor对象列表
        """
        armors = []  # 存储配对成功的装甲板
        if not light_infos:  # 无灯条则直接返回空列表
            return armors

        # 1. 灯条按X坐标排序（确保左灯在左，右灯在右，避免反向配对）
        light_infos.sort(key=lambda x: x.center[0])
        is_matched = [False] * len(light_infos)  # 标记灯条是否已配对（避免重复配对）

        # 2. 双重循环遍历灯条，尝试配对
        for i in range(len(light_infos)):
            if is_matched[i]:  # 左灯已配对，跳过
                continue
            left_light = light_infos[i]  # 当前左灯候选

            # 遍历当前左灯之后的灯条（作为右灯候选）
            for j in range(i + 1, len(light_infos)):
                if is_matched[j]:  # 右灯已配对，跳过
                    continue
                right_light = light_infos[j]  # 当前右灯候选

                # 2.1 角度差过滤（左右灯条角度差>阈值，视为不对称，不配对）
                angle_diff = abs(left_light.angle - right_light.angle)
                if angle_diff > self._param.light_max_angle_diff_:
                    continue

                # 2.2 长度差比例过滤（左右灯条长度差异过大，不配对）
                max_len = max(left_light.length, right_light.length)
                len_diff_ratio = abs(left_light.length - right_light.length) / max_len
                if len_diff_ratio > self._param.light_max_height_diff_ratio_:
                    continue

                # 2.3 位置比例过滤（基于装甲板结构特征，不符合则不配对）
                dis = math.hypot(left_light.center[0]-right_light.center[0],
                                 left_light.center[1]-right_light.center[1])  # 左右灯条中心距离
                mean_len = (left_light.length + right_light.length) / 2  # 左右灯条平均长度
                y_diff_ratio = abs(left_light.center[1]-right_light.center[1]) / mean_len  # Y轴偏差比例
                x_diff_ratio = abs(left_light.center[0]-right_light.center[0]) / mean_len  # X轴间距比例
                ratio = dis / mean_len  # 灯条间距/平均长度（用于判定装甲板类型和宽高比）

                # 过滤条件：Y轴偏差过大、X轴间距过小、宽高比超出范围
                if (y_diff_ratio > self._param.light_max_y_diff_ratio_ or
                    x_diff_ratio < self._param.light_min_x_diff_ratio_ or
                    ratio < self._param.armor_min_aspect_ratio_ or
                    ratio > self._param.armor_max_aspect_ratio_):
                    continue

                # 2.4 判定装甲板类型和旋转得分
                # 按ratio判定类型：>armor_big_armor_ratio为大型，否则为小型
                armor_type = BIG_ARMOR if ratio > self._param.armor_big_armor_ratio else SMALL_ARMOR
                # 旋转得分：基于ratio偏差和Y轴偏差（偏差越小，得分越高，为负值，绝对值越小越好）
                rati_off = max(self._param.armor_big_armor_ratio - ratio, 0) if armor_type == BIG_ARMOR else max(
                    self._param.armor_small_armor_ratio - ratio, 0)
                rotation_score = -(rati_off **2 + y_diff_ratio** 2)

                # 2.5 初始化装甲板对象，添加到列表
                armor = ArmorDescriptor()
                armor.initialize(left_light, right_light, armor_type,
                                 self.separate_color_by_type(color), rotation_score,
                                 self._param, color)
                armors.append(armor)

                # 2.6 标记左右灯条已配对
                is_matched[i] = True
                is_matched[j] = True
                break  # 当前左灯已配对，跳出右灯循环，处理下一个左灯

        return armors

    def draw_armor_by_color(self, armors: List[ArmorDescriptor]):
        """
        按颜色绘制装甲板（调试用，在_debug_img上绘制装甲板框和ID）
        参数：armors - 待绘制的ArmorDescriptor对象列表（含跟踪ID）
        """
        for armor in armors:
            # 1. 确定绘制颜色（红色装甲板→红框，蓝色→蓝框）
            color = (0, 0, 255) if armor.color == RED else (255, 0, 0)
            # 2. 转换顶点格式（OpenCV绘图要求的int32类型）
            points = np.array(armor.vertex, np.int32).reshape((-1, 1, 2))
            # 3. 绘制装甲板轮廓（抗锯齿，线宽2）
            cv2.polylines(self._debug_img, [points], True, color, 2, lineType=cv2.LINE_AA)
            # 4. 绘制标签（颜色+跟踪ID，位于装甲板左上角上方）
            label = f"{'Red' if armor.color == RED else 'Blue'} ID:{armor.track_id}"
            cv2.putText(self._debug_img, label,
                        (int(points[0][0][0]), int(points[0][0][1]) - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2, lineType=cv2.LINE_AA)

    def draw_light_by_color(self, light_infos: List[LightDescriptor], color: int):
        """
        按颜色绘制灯条（调试用，在_debug_img上绘制灯条框）
        参数：
            light_infos: 待绘制的LightDescriptor对象列表
            color: 灯条颜色（RED=1→绿框，BLUE=0→青框）
        """
        # 确定绘制颜色（红色灯条→绿色框，蓝色→青色框）
        draw_color = (0, 255, 0) if color == RED else (0, 160, 255)
        for light in light_infos:
            # 转换为旋转矩形格式，计算顶点
            rot_rect = light.rec()
            points = cv2.boxPoints(rot_rect).astype(np.int32).reshape((-1, 1, 2))
            # 绘制灯条轮廓（抗锯齿，线宽2）
            cv2.polylines(self._debug_img, [points], True, draw_color, 2, lineType=cv2.LINE_AA)

    def detect_by_color(self, color: int) -> List[ArmorDescriptor]:
        """
        单颜色装甲板检测流程（颜色分离→预处理→轮廓筛选→灯条配对）
        参数：color - 目标颜色（RED=1，BLUE=0）
        返回：该颜色的ArmorDescriptor对象列表（未分配跟踪ID）
        """
        # 1. 颜色分离（突出目标颜色灯条）
        gray_img = self.separate_color_by_type(color)
        # 2. 图像预处理（降噪、二值化、形态学操作）
        bin_img = self.preprocess(gray_img, color)
        # 3. 显示颜色掩码窗口（调试用，查看颜色分离效果）
        mask_window_name = f"Mask - {'Red' if color == RED else 'Blue'}"
        cv2.namedWindow(mask_window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(mask_window_name, 640, 480)
        cv2.imshow(mask_window_name, bin_img)
        cv2.waitKey(1)  # 等待1ms，确保窗口刷新

        # 4. 轮廓筛选（提取有效灯条）
        light_infos = self.filter_contours(bin_img)
        # 5. 绘制灯条（调试用）
        self.draw_light_by_color(light_infos, color)
        # 6. 灯条配对（生成装甲板）
        return self.match_armor_by_color(light_infos, color)

    def detect_all_colors(self) -> int:
        """
        同时检测红蓝双色装甲板（整合单颜色检测流程）
        返回：检测状态（0=有装甲板，-1=无装甲板）
        """
        # 1. 分别检测红色和蓝色装甲板
        red_armors = self.detect_by_color(RED)
        blue_armors = self.detect_by_color(BLUE)
        # 2. 合并装甲板列表（原始列表，无跟踪ID）
        self._all_armors = red_armors + blue_armors
        # 3. 绘制装甲板（此处传入空列表，避免覆盖后续带ID的绘制）
        self.draw_armor_by_color([])
        # 4. 返回检测状态
        return 0 if self._all_armors else -1

    @staticmethod
    def adjust_rec(rot_rect: List[Any]):
        """
        归一化旋转矩形（静态方法，用于灯条轮廓拟合后的角度和宽长比调整）
        作用：将角度统一到[-45°,45°]，确保宽<长，便于后续特征匹配
        参数：rot_rect - 旋转矩形列表（[中心坐标, (宽, 高), 角度]）
        """
        angle = rot_rect[2]
        width, height = rot_rect[1]

        # 1. 统一角度到[-90°, 90°)（消除角度周期性，如90°和-90°等价）
        while angle >= 90.0:
            angle -= 180.0
        while angle < -90.0:
            angle += 180.0

        # 2. 调整宽长比（确保宽<长，角度≤45°）
        if angle >= 45.0:
            # 角度≥45°，交换宽高，角度减去90°（如60°→-30°，宽高交换）
            rot_rect[1] = (height, width)
            angle -= 90.0
        elif angle < -45.0:
            # 角度<-45°，交换宽高，角度加上90°（如-60°→30°，宽高交换）
            rot_rect[1] = (height, width)
            angle += 90.0

        # 3. 更新旋转矩形的角度
        rot_rect[2] = angle

    def match_tracks(self, curr_armors: List[ArmorDescriptor]) -> List[ArmorDescriptor]:
        """
        帧间关联主逻辑：将当前帧装甲板与历史跟踪器匹配，分配跟踪ID
        核心步骤：过滤无效跟踪器→构建代价矩阵→匈牙利算法匹配→更新跟踪器/分配新ID
        参数：curr_armors - 当前帧检测到的装甲板列表（无跟踪ID）
        返回：带跟踪ID的当前帧装甲板列表
        """
        # 1. 过滤无效跟踪器（连续未匹配帧数超过MAX_TRACK_AGE，删除）
        self.tracks = [track for track in self.tracks if track.missed_count <= MAX_TRACK_AGE]

        # 2. 无跟踪器或无当前装甲板：直接分配新ID（初始化跟踪或无目标）
        if not self.tracks or not curr_armors:
            for armor in curr_armors:
                armor.track_id = self.next_track_id  # 分配新ID
                self.tracks.append(ArmorTrack(armor, self.next_track_id))  # 创建新跟踪器
                self.next_track_id += 1  # 下一个ID自增
            return curr_armors

        # 3. 构建代价矩阵（行=跟踪器，列=当前装甲板，代价=1-匹配得分，代价越小匹配度越高）
        cost_matrix = []
        for track in self.tracks:
            row = []  # 存储当前跟踪器与所有当前装甲板的代价
            for armor in curr_armors:
                # 3.1 颜色过滤（跟踪器与装甲板颜色不同，直接设大代价，视为不匹配）
                if track.color != armor.color:
                    row.append(1000.0)
                    continue

                # 3.2 构建跟踪器历史装甲板（用于计算IOU，基于最近一帧特征）
                last_feature = track.features[-1]
                last_armor = ArmorDescriptor()
                last_armor.center = (last_feature[0], last_feature[1])
                last_armor.size = (last_feature[2], last_feature[3])
                last_armor.angle = last_feature[4]
                # 估算历史装甲板顶点（简化，仅用于IOU计算）
                last_armor.vertex = [
                    (last_armor.center[0] - last_armor.size[0]/2, last_armor.center[1] - last_armor.size[1]/2),
                    (last_armor.center[0] + last_armor.size[0]/2, last_armor.center[1] - last_armor.size[1]/2),
                    (last_armor.center[0] + last_armor.size[0]/2, last_armor.center[1] + last_armor.size[1]/2),
                    (last_armor.center[0] - last_armor.size[0]/2, last_armor.center[1] + last_armor.size[1]/2)
                ]

                # 3.3 计算四大匹配指标得分（归一化到0~1）
                # IOU得分：位置重叠度，越高越好
                iou = calculate_iou(armor, last_armor)
                iou_score = min(iou / IOU_THRESHOLD, 1.0) if iou > IOU_THRESHOLD else 0.0
                # 马氏距离得分：特征相似度，距离越小得分越高
                mahal_dist = calculate_mahalanobis(track, armor)
                mahal_score = 1 - min(mahal_dist / MAHAL_THRESHOLD, 1.0)
                # 尺寸角度得分：特征稳定性，变化越小得分越高
                sa_score = score_size_angle(track, armor)
                # 灯条配对得分：灯条位置关系一致性，越高越好
                lp_score = score_light_pair(track, armor)

                # 3.4 计算总得分（加权求和，权重可根据场景调整）
                total_score = 0.3*iou_score + 0.25*mahal_score + 0.25*sa_score + 0.2*lp_score
                # 代价=1-总得分（代价越小，匹配度越高）
                row.append(1 - total_score)
            cost_matrix.append(row)

        # 4. 匈牙利算法求解最优匹配（找到跟踪器与装甲板的最小代价匹配组合）
        cost_np = np.array(cost_matrix)  # 转换为numpy数组
        track_indices, armor_indices = linear_sum_assignment(cost_np)  # 求解匹配索引

        # 5. 处理匹配结果（分配跟踪ID，更新跟踪器）
        matched_armor_ids = set()  # 记录匹配成功的当前装甲板索引
        for t_idx, a_idx in zip(track_indices, armor_indices):
            # 5.1 代价阈值判断（代价<1.0视为匹配成功，放宽阈值避免短暂丢失后不匹配）
            if cost_np[t_idx, a_idx] < 1.0:
                track = self.tracks[t_idx]  # 匹配成功的跟踪器
                armor = curr_armors[a_idx]  # 匹配成功的当前装甲板
                armor.track_id = track.track_id  # 分配跟踪ID
                track.update(armor)  # 用当前装甲板更新跟踪器
                matched_armor_ids.add(a_idx)  # 标记当前装甲板已匹配
            else:
                # 匹配失败，跟踪器未匹配计数+1
                self.tracks[t_idx].missed_count += 1

        # 6. 处理未匹配的当前装甲板（视为新目标，分配新ID）
        for idx, armor in enumerate(curr_armors):
            if idx not in matched_armor_ids:
                armor.track_id = self.next_track_id  # 分配新ID
                self.tracks.append(ArmorTrack(armor, self.next_track_id))  # 创建新跟踪器
                self.next_track_id += 1  # 下一个ID自增

        # 7. 处理未匹配的跟踪器（未匹配计数+1，后续超过阈值会被过滤）
        for track in self.tracks:
            if track.track_id not in [a.track_id for a in curr_armors]:
                track.missed_count += 1

        # 8. 返回带跟踪ID的当前帧装甲板列表
        return curr_armors


# ---------------------- 辅助函数：众数计算（装甲板数量统计） ----------------------
def calculate_mode(numbers):
    """
    计算列表的众数（用于3秒统计窗口，取出现次数最多的装甲板数量）
    参数：numbers - 装甲板数量列表（如3秒内每帧的红色装甲板数量）
    返回：众数（若列表为空返回0；若有多个众数返回最小的）
    """
    if not numbers:  # 列表为空，返回0
        return 0
    counter = Counter(numbers)  # 统计每个数字的出现次数
    max_count = max(counter.values())  # 获取最大出现次数
    modes = [k for k, v in counter.items() if v == max_count]  # 获取所有众数
    return min(modes)  # 返回最小的众数（避免统计波动）



# ---------------------- 主函数（程序入口） ----------------------
if __name__ == "__main__":
    # 1. 初始化配置（视频路径、检测器、视频读取对象）
    video_path = r"C:\Users\瑞\robomaster\.vidoe_material\red_and_blue.mp4"  # 替换为你的视频路径
    detector = ArmorDetector()  # 创建装甲板检测器对象
    cap = cv2.VideoCapture(video_path)  # 打开视频文件

    # 2. 检查视频是否成功打开（路径错误或格式不支持会失败）
    if not cap.isOpened():
        print(f"无法打开视频：{video_path}")
        exit()  # 退出程序

    # 3. 初始化显示窗口（主窗口，用于显示处理后的帧）
    window_name = "Multi-Armor Detection (With Tracking)"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)  # 可调整窗口大小
    cv2.resizeWindow(window_name, 850, 500)  # 设置初始窗口大小

    # 4. 初始化变量（跟踪选中装甲板、统计装甲板数量）
    current_selected_idx = 0  # 当前选中的装甲板索引（A/D键切换）
    # 统计相关变量（每3秒输出一次众数）
    start_time = time.time()  # 程序启动时间
    interval = 3  # 统计间隔（秒）
    last_report_time = start_time  # 上一次统计时间
    window_red_counts = []  # 红色装甲板数量列表（3秒窗口内）
    window_blue_counts = []  # 蓝色装甲板数量列表（3秒窗口内）
    print(f"开始识别，每{interval}秒输出一次红蓝装甲板数量统计...")

    # 5. 主循环（逐帧处理视频）
    while True:
        # 5.1 读取一帧图像（ret=True表示读取成功，frame为图像数据）
        ret, frame = cap.read()
        if not ret:  # 读取失败（视频结束或摄像头断开）
            print("视频结束或摄像头断开")
            break

        # 5.2 装甲板检测与跟踪匹配（核心流程）
        detector.load_img(frame)  # 加载图像并设置ROI
        detect_status = detector.detect_all_colors()  # 检测红蓝双色装甲板
        current_armors = detector._all_armors if detect_status == 0 else []  # 获取原始装甲板列表
        current_armors = detector.match_tracks(current_armors)  # 帧间匹配，分配跟踪ID
        detector.draw_armor_by_color(current_armors)  # 绘制带ID的装甲板（调试用）

        # 5.3 控制视频播放速度（按视频FPS设置延迟，避免播放过快）
        fps = cap.get(cv2.CAP_PROP_FPS)  # 获取视频FPS（每秒帧数）
        delay = int(1000 / fps) if fps > 0 else 30  # 延迟时间（毫秒），默认30ms

        # 5.4 键盘控制（A=上一个装甲板，D=下一个，Q=退出）
        key = cv2.waitKey(delay) & 0xFF  # 读取键盘输入（0xFF确保兼容性）
        if key == ord('q'):  # 按下Q键，退出循环
            break
        elif key == ord('a') and current_armors:  # 按下A键，切换到上一个装甲板
            current_selected_idx = (current_selected_idx - 1) % len(current_armors)
        elif key == ord('d') and current_armors:  # 按下D键，切换到下一个装甲板
            current_selected_idx = (current_selected_idx + 1) % len(current_armors)

        # 5.5 实时统计装甲板数量（每帧统计，存入列表）
        current_red = sum(1 for armor in current_armors if armor.color == RED)  # 当前帧红色数量
        current_blue = sum(1 for armor in current_armors if armor.color == BLUE)  # 当前帧蓝色数量
        window_red_counts.append(current_red)  # 加入红色统计列表
        window_blue_counts.append(current_blue)  # 加入蓝色统计列表
        # 在帧上绘制当前帧数量（白色文字，位于左上角）
        cv2.putText(frame, f"new - red: {current_red}, blue: {current_blue}",
                    (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, lineType=cv2.LINE_AA)

        # 5.6 每3秒计算众数并输出（稳定统计结果，避免单帧波动）
        if time.time() - last_report_time >= interval:
            red_mode = calculate_mode(window_red_counts)  # 红色装甲板众数
            blue_mode = calculate_mode(window_blue_counts)  # 蓝色装甲板众数
            elapsed = int(time.time() - start_time)  # 程序运行时间（秒）
            print(f"[{elapsed}秒] 红色装甲板: {red_mode}, 蓝色装甲板: {blue_mode}")  # 控制台输出
            # 在帧上绘制3秒众数（黄色文字，位于当前数量下方）
            cv2.putText(frame, f"3s mode - red: {red_mode}, blue: {blue_mode}",
                        (20, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2, lineType=cv2.LINE_AA)
            # 重置统计列表（开始下一个3秒窗口）
            window_red_counts = []
            window_blue_counts = []
            last_report_time = time.time()  # 更新上一次统计时间

        # 5.7 绘制装甲板中心和跟踪ID（在原始帧上，便于查看）
        for armor in current_armors:
            # 转换中心坐标到原始图像（ROI偏移50像素，需加回）
            raw_center_x = int(armor.center[0] + 50)
            raw_center_y = int(armor.center[1] + 50)
            # 绘制中心圆点（黄色，填充）
            cv2.circle(frame, (raw_center_x, raw_center_y), 5, (0, 255, 255), -1)
            # 绘制跟踪ID（黄色文字，位于中心右侧）
            cv2.putText(frame, f"ID:{armor.track_id}",
                        (raw_center_x + 10, raw_center_y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2, lineType=cv2.LINE_AA)

        #5.8 叠加调试图像（将绘制了灯条、装甲板的ROI图像叠加到原始帧）
        if detector._debug_img is not None:
            x, y, w, h = detector._roi  # 获取ROI坐标
            frame[y:y+h, x:x+w] = detector._debug_img  # 叠加ROI区域

        # 5.9 绘制选中装甲板的准星（绿色十字准星，便于瞄准）
        if current_armors:
            # 确保索引在有效范围内（避免数组越界）
            current_selected_idx %= len(current_armors)
            selected_armor = current_armors[current_selected_idx]  # 获取选中的装甲板
            # 计算装甲板物理中心（左右灯条中心的中点）
            left_center = selected_armor.light_centers[0]
            right_center = selected_armor.light_centers[1]
            roi_center_x = (left_center[0] + right_center[0]) / 2
            roi_center_y = (left_center[1] + right_center[1]) / 2
            # 转换到原始图像坐标（加ROI偏移50像素）
            center_x = int(roi_center_x + 50)
            center_y = int(roi_center_y + 50)
            # 绘制十字准星（绿色，线长15，线宽3）
            line_len = 15
            line_thick = 3
            cv2.line(frame, (center_x - line_len, center_y), (center_x + line_len, center_y), (0, 255, 0), line_thick)
            cv2.line(frame, (center_x, center_y - line_len), (center_x, center_y + line_len), (0, 255, 0), line_thick)
            cv2.circle(frame, (center_x, center_y), 5, (0, 255, 255), -1)  # 中心圆点
        else:
            # 无装甲板时，显示提示文字（红色，位于左上角下方）
            cv2.putText(frame, "No Armor Detected", (50, 110),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2, lineType=cv2.LINE_AA)

        # 5.10 显示处理后的帧（主窗口）
        cv2.imshow(window_name, frame)

    # 6. 释放资源（关闭视频、销毁窗口，避免内存泄漏）
    cap.release()  # 释放视频读取对象
    cv2.destroyAllWindows()  # 销毁所有OpenCV窗口