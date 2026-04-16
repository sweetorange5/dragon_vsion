import cv2  # 计算机视觉库，用于图像处理、特征提取、显示等
import numpy as np  # 数值计算库，用于矩阵运算、数组处理等
import math  # 数学函数库，用于距离计算、角度转换等
from typing import List, Tuple, Any, Optional  # 类型提示工具，明确参数和返回值类型
from collections import Counter  # 计数工具，用于统计装甲板数量众数
import time  # 时间工具，用于控制程序节奏、统计时间间隔
from scipy.optimize import linear_sum_assignment  # 匈牙利算法，用于多目标跟踪的最优匹配
import mvsdk  # 工业相机SDK，用于相机枚举、初始化和图像采集
import platform  # 系统信息工具，处理不同操作系统的差异（如帧翻转）
import threading  # 多线程管理，创建独立的相机取帧线程
import queue  # 线程安全队列，实现取帧线程与主线程的帧数据传递
from enum import Enum  # 枚举类，替代魔法值，增强类型安全


class ArmorColor(Enum):
    BLUE = 0  # 蓝色装甲板标识
    RED = 1   # 红色装甲板标识


class ArmorSize(Enum):
    UNKNOWN = -1  # 未知装甲板标识（初始化用）
    SMALL = 0     # 小型装甲板标识（炮塔）
    BIG = 1       # 大型装甲板标识（车身）


# 核心配置常量
IOU_THRESHOLD = 0.1  # IOU匹配阈值，用于判断两个装甲板的重叠程度
MAHAL_THRESHOLD = 50.0  # 马氏距离阈值，用于特征匹配
SIZE_CHANGE_THRESHOLD = 0.2  # 尺寸变化阈值，超过此值认为不是同一目标
ANGLE_DIFF_THRESHOLD = 10.0  # 角度差异阈值，超过此值认为不是同一目标
MAX_TRACK_AGE = 8  # 跟踪器最大存活帧数，超过此值未匹配则删除
FRAME_QUEUE_MAXSIZE = 5  # 帧队列最大容量，避免内存堆积
ROI_OFFSET = 50  # 感兴趣区域偏移，去除边缘无效区域


class ToolUtils:
    """工具函数集合：数学计算、特征匹配、统计辅助"""

    @staticmethod
    def calculate_iou(armor1: "ArmorDescriptor", armor2: "ArmorDescriptor") -> float:
        # 计算两个装甲板的交并比（IOU）
        rect1 = cv2.boundingRect(np.array(armor1.vertex, dtype=np.int32))  # 获取装甲板1外接矩形
        rect2 = cv2.boundingRect(np.array(armor2.vertex, dtype=np.int32))  # 获取装甲板2外接矩形
        x1, y1, w1, h1 = rect1
        x2, y2, w2, h2 = rect2

        # 计算交集区域坐标
        inter_x1 = max(x1, x2)
        inter_y1 = max(y1, y2)
        inter_x2 = min(x1 + w1, x2 + w2)
        inter_y2 = min(y1 + h1, y2 + h2)
        inter_area = max(0, inter_x2 - inter_x1) * max(0, inter_y2 - inter_y1)  # 交集面积

        # 计算并集区域面积
        area1 = w1 * h1
        area2 = w2 * h2
        union_area = area1 + area2 - inter_area

        return inter_area / union_area if union_area > 0 else 0.0  # 返回IOU值（0~1）

    @staticmethod
    def calculate_mahalanobis(track: "ArmorTrack", armor: "ArmorDescriptor") -> float:
        # 计算跟踪器预测特征与当前装甲板特征的马氏距离（衡量分布差异）
        pred_feature = track.predict_feature()  # 获取跟踪器预测特征
        # 构建当前装甲板特征向量
        curr_feature = np.array([
            armor.center[0], armor.center[1],
            armor.dimension[0], armor.dimension[1],
            armor.angle
        ])
        diff = curr_feature - pred_feature  # 特征差异向量

        # 协方差矩阵处理（添加微小值避免奇异矩阵）
        cov = track.cov_matrix
        cov += np.eye(5) * 1e-6
        try:
            inv_cov = np.linalg.inv(cov)  # 计算协方差矩阵的逆
        except np.linalg.LinAlgError:
            inv_cov = np.eye(5)  # 逆矩阵计算失败时用单位矩阵

        # 计算马氏距离并返回
        mahal_dist = np.sqrt(np.dot(np.dot(diff.T, inv_cov), diff))
        return mahal_dist

    @staticmethod
    def score_size_angle(track: "ArmorTrack", armor: "ArmorDescriptor") -> float:
        # 计算尺寸与角度的匹配得分（0~1，得分越高匹配度越高）
        last_feature = track.features[-1]  # 上一帧特征
        last_size = (last_feature[2], last_feature[3])  # 上一帧尺寸
        last_angle = last_feature[4]  # 上一帧角度

        # 尺寸变化率得分：变化越小得分越高
        w_ratio = abs(armor.dimension[0] - last_size[0]) / last_size[0]
        h_ratio = abs(armor.dimension[1] - last_size[1]) / last_size[1]
        size_score = 1 - min(max(w_ratio, h_ratio) / SIZE_CHANGE_THRESHOLD, 1.0)

        # 角度差异得分：差异越小得分越高
        angle_diff = abs(armor.angle - last_angle)
        angle_score = 1 - min(angle_diff / ANGLE_DIFF_THRESHOLD, 1.0)

        return (size_score + angle_score) / 2  # 返回平均得分

    @staticmethod
    def score_light_pair(track: "ArmorTrack", armor: "ArmorDescriptor") -> float:
        # 计算灯条配对的匹配得分（0~1，得分越高匹配度越高）
        last_feature = track.features[-1]  # 上一帧特征
        last_armor_center = (last_feature[0], last_feature[1])  # 上一帧装甲板中心

        # 计算当前灯条相对装甲板中心的偏移量
        curr_l_offset = (
            armor.light_centers[0][0] - armor.center[0],
            armor.light_centers[0][1] - armor.center[1]
        )
        curr_r_offset = (
            armor.light_centers[1][0] - armor.center[0],
            armor.light_centers[1][1] - armor.center[1]
        )

        # 预测上一帧灯条位置（基于当前偏移量）
        last_l_center = (
            last_armor_center[0] + curr_l_offset[0],
            last_armor_center[1] + curr_l_offset[1]
        )
        last_r_center = (
            last_armor_center[0] + curr_r_offset[0],
            last_armor_center[1] + curr_r_offset[1]
        )

        # 左右灯条顺序检查：左灯条x坐标必须小于右灯条
        if not (armor.light_centers[0][0] < armor.light_centers[1][0] and
                last_l_center[0] < last_r_center[0]):
            return 0.0

        # 计算灯条匹配距离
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

        # 交叉距离检查：避免左右灯条混淆
        if dist_l + dist_r >= dist_cross * 2:
            return 0.0
        return 1 - (dist_l + dist_r) / (dist_cross * 2)  # 返回匹配得分

    @staticmethod
    def calculate_mode(numbers: List[int]) -> int:
        # 计算列表的众数（用于统计3秒内装甲板数量的最频繁值）
        if not numbers:
            return 0
        counter = Counter(numbers)  # 计数每个数字出现的次数
        max_count = max(counter.values())  # 获取最大出现次数
        modes = [k for k, v in counter.items() if v == max_count]  # 提取众数
        return min(modes)  # 多众数时取最小值


class LightDescriptor:
    """灯条特征描述类：封装单个灯条的几何特征"""

    def __init__(self, light: Tuple[Tuple[float, float], Tuple[float, float], float]):
        # 初始化灯条特征
        self.width: float = light[1][0]  # 灯条宽度
        self.length: float = light[1][1]  # 灯条长度
        self.center: Tuple[float, float] = light[0]  # 灯条中心坐标 (x,y)
        self.angle: float = light[2]  # 灯条旋转角度（度）
        self.area: float = self.width * self.length  # 灯条面积（宽度×长度）

    def get_rotated_rect(self) -> Tuple[Tuple[float, float], Tuple[float, float], float]:
        # 返回灯条的旋转矩形参数（用于后续计算）
        return (self.center, (self.width, self.length), self.angle)


class ArmorParam:
    """装甲板检测参数配置类：集中管理所有检测相关参数"""

    def __init__(self):
        # 灯条检测参数
        self.brightness_threshold: int = 50  # 亮度阈值：灯条二值化分割
        self.light_extend_ratio: float = 0.9  # 灯条扩展比例：提高配对成功率
        self.light_min_area: float = 80.0  # 灯条最小面积：过滤噪声
        self.light_max_ratio: float = 0.8  # 灯条最大宽长比：确保长条状
        self.light_min_solidity: float = 0.5  # 灯条最小Solidity：过滤空心/不规则区域
        self.light_max_angle_diff: int = 10  # 灯条最大角度差：左右灯条角度差异上限
        self.light_max_height_diff_ratio: float = 0.8  # 灯条最大高度差比例
        self.light_max_y_diff_ratio: float = 2.0  # 灯条最大y坐标差比例：允许一定旋转
        self.light_min_x_diff_ratio: float = 2.0  # 灯条最小x坐标差比例：避免过近配对

        # 装甲板分类参数
        self.armor_big_ratio: float = 3.2  # 大型装甲板比例阈值
        self.armor_small_ratio: float = 2.0  # 小型装甲板比例阈值
        self.armor_min_aspect_ratio: float = 2.0  # 装甲板最小宽高比
        self.armor_max_aspect_ratio: float = 4.0  # 装甲板最大宽高比
        self.area_normalized_base: float = 1000.0  # 面积归一化基准：计算尺寸得分


class ArmorDescriptor:
    """装甲板特征描述类：封装装甲板的所有特征信息"""

    def __init__(self):
        self.light_pairs: List[Optional[Tuple[Tuple[float, float], Tuple[float, float], float]]] = [None, None]  # 组成装甲板的左右灯条
        self.size_score: float = 0.0  # 尺寸得分：匹配优先级依据
        self.rotation_score: float = 0.0  # 旋转得分：匹配优先级依据
        self.vertex: List[Tuple[float, float]] = [(0.0, 0.0)] * 4  # 四个顶点坐标
        self.front_img: Optional[np.ndarray] = None  # 正面图（透视变换后）
        self.size: ArmorSize = ArmorSize.UNKNOWN  # 装甲板尺寸类型
        self.color: Optional[ArmorColor] = None  # 装甲板颜色
        self.temp_id: str = ""  # 临时ID（调试用）
        self.center: Tuple[float, float] = (0.0, 0.0)  # 中心坐标
        self.dimension: Tuple[float, float] = (0.0, 0.0)  # 尺寸（宽，高）
        self.angle: float = 0.0  # 旋转角度（度）
        self.light_centers: List[Tuple[float, float]] = [(0.0, 0.0), (0.0, 0.0)]  # 左右灯条中心
        self.track_id: int = -1  # 跟踪ID（多帧关联用）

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
        # 初始化装甲板特征
        self.light_pairs[0] = left_light.get_rotated_rect()  # 左灯条旋转矩形参数
        self.light_pairs[1] = right_light.get_rotated_rect()  # 右灯条旋转矩形参数

        # 扩展灯条区域：便于提取完整装甲板
        ex_l_size = (int(self.light_pairs[0][1][0]), int(self.light_pairs[0][1][1]) * 2)
        ex_r_size = (int(self.light_pairs[1][1][0]), int(self.light_pairs[1][1][1]) * 2)
        ex_l_light = (self.light_pairs[0][0], ex_l_size, self.light_pairs[0][2])
        ex_r_light = (self.light_pairs[1][0], ex_r_size, self.light_pairs[1][2])

        # 计算装甲板四个顶点
        pts_l = self.get_rotated_rect_points(ex_l_light)
        pts_r = self.get_rotated_rect_points(ex_r_light)
        self.vertex = [pts_l[2], pts_r[1], pts_r[0], pts_l[3]]

        # 基础属性赋值
        self.size = armor_size
        self.rotation_score = rotation_score
        self.color = color

        # 提取装甲板正面图（透视变换）
        self.get_front_img(gray_img)

        # 计算尺寸得分（基于面积归一化）
        armor_area = cv2.contourArea(np.array(self.vertex))
        normalized_area = armor_area / param.area_normalized_base
        self.size_score = math.exp(normalized_area)

        # 计算中心、尺寸、角度
        self.center = (np.mean([v[0] for v in self.vertex]), np.mean([v[1] for v in self.vertex]))
        self.dimension = (
            np.linalg.norm(np.array(self.vertex[0]) - np.array(self.vertex[1])),
            np.linalg.norm(np.array(self.vertex[1]) - np.array(self.vertex[2]))
        )
        self.angle = (self.light_pairs[0][2] + self.light_pairs[1][2]) / 2
        self.light_centers = [self.light_pairs[0][0], self.light_pairs[1][0]]
        self.temp_id = f"{color.value}_{int(self.center[0])}_{int(self.center[1])}"

    @staticmethod
    def get_rotated_rect_points(rot_rect: Tuple[Tuple[float, float], Tuple[float, float], float]) -> List[Tuple[float, float]]:
        # 计算旋转矩形的四个顶点坐标
        box = cv2.boxPoints(rot_rect)
        return [(p[0], p[1]) for p in box]

    def get_front_img(self, gray_img: np.ndarray):
        # 通过透视变换提取装甲板正面图（用于后续识别）
        tl, tr, br, bl = self.vertex
        # 根据装甲板尺寸设置输出分辨率
        if self.size == ArmorSize.BIG:
            width, height = 92, 50
        else:
            width, height = 50, 50

        # 透视变换矩阵计算与应用
        src = np.float32([tl, tr, br, bl])
        dst = np.float32([[0, 0], [width, 0], [width, height], [0, height]])
        persp_mat = cv2.getPerspectiveTransform(src, dst)
        self.front_img = cv2.warpPerspective(gray_img, persp_mat, (width, height))

    def clear(self):
        # 清空装甲板特征（重置用）
        self.size_score = 0.0
        self.rotation_score = 0.0
        self.vertex = [(0.0, 0.0)] * 4
        self.size = ArmorSize.UNKNOWN
        self.color = None
        self.track_id = -1


class ArmorTrack:
    """装甲板跟踪器类：负责单目标的多帧关联与预测"""

    def __init__(self, armor: ArmorDescriptor, track_id: int):
        # 初始化跟踪器
        self.track_id: int = track_id  # 跟踪唯一标识
        self.color: ArmorColor = armor.color  # 装甲板颜色（跟踪期间不变）
        self.age: int = 0  # 跟踪持续帧数
        self.missed_count: int = 0  # 未匹配帧数（超时则删除）
        # 历史特征列表：[中心x, 中心y, 宽, 高, 角度]
        self.features: List[np.ndarray] = [
            np.array([
                armor.center[0], armor.center[1],
                armor.dimension[0], armor.dimension[1],
                armor.angle
            ])
        ]
        self.cov_matrix: np.ndarray = None  # 特征协方差矩阵（马氏距离计算用）
        self.update_cov_matrix()  # 初始化协方差矩阵

    def update(self, armor: ArmorDescriptor):
        # 更新跟踪器（匹配到新装甲板时）
        self.age += 1  # 跟踪年龄增加
        self.missed_count = 0  # 重置未匹配计数

        # 添加新特征并限制列表长度（仅保留最近10帧）
        new_feature = np.array([
            armor.center[0], armor.center[1],
            armor.dimension[0], armor.dimension[1],
            armor.angle
        ])
        self.features.append(new_feature)
        if len(self.features) > 10:
            self.features.pop(0)

        self.update_cov_matrix()  # 更新协方差矩阵

    def update_cov_matrix(self):
        # 更新特征协方差矩阵（确保马氏距离计算有效性）
        if len(self.features) >= 3:
            self.cov_matrix = np.cov(np.array(self.features).T)
        else:
            # 特征不足时用单位矩阵（避免计算错误）
            self.cov_matrix = np.eye(5) * 100

    def predict_feature(self) -> np.ndarray:
        # 预测当前帧的装甲板特征（基于前两帧运动趋势）
        if len(self.features) < 2:
            return self.features[-1]  # 特征不足时直接返回最后一帧特征
        # 计算运动增量并预测
        delta = self.features[-1] - self.features[-2]
        return self.features[-1] + delta


class CameraCapture:
    """工业相机采集管理器：封装相机初始化、取帧、资源释放"""

    def __init__(self, frame_queue: queue.Queue):
        self.__frame_queue: queue.Queue = frame_queue  # 帧传递队列
        self.__h_camera: int = 0  # 相机句柄
        self.__stop_flag: threading.Event = threading.Event()  # 线程停止信号
        self.__capture_thread: Optional[threading.Thread] = None  # 取帧线程
        self.__is_mono: bool = False  # 是否为单色相机
        self.__frame_buffer: Optional[Any] = None  # 帧缓冲区（避免频繁内存分配）

    def __enter__(self) -> "CameraCapture":
        # 上下文管理器进入：初始化相机并启动取帧线程
        self._init_camera()
        self._start_capture_thread()
        return self

    def __exit__(self, exc_type: Optional[type], exc_val: Optional[Exception], exc_tb: Optional[Any]):
        # 上下文管理器退出：自动停止线程并释放资源
        self._stop_capture_thread()
        self._release_camera()

    def _init_camera(self):
        # 初始化相机：枚举设备、配置参数、分配缓冲区
        dev_list = mvsdk.CameraEnumerateDevice()  # 枚举相机设备
        dev_count = len(dev_list)
        if dev_count < 1:
            raise RuntimeError("未检测到工业相机设备！")

        # 选择相机（单设备自动选择，多设备手动选择）
        print("检测到的相机列表：")
        for i, dev_info in enumerate(dev_list):
            print(f"{i}: {dev_info.GetFriendlyName()} ({dev_info.GetPortType()})")
        selected_idx = 0 if dev_count == 1 else int(input("请选择相机编号："))
        dev_info = dev_list[selected_idx]

        # 打开相机并配置基础参数
        self.__h_camera = mvsdk.CameraInit(dev_info, -1, -1)
        cap = mvsdk.CameraGetCapability(self.__h_camera)
        self.__is_mono = (cap.sIspCapacity.bMonoSensor != 0)  # 判断相机类型

        # 设置图像输出格式
        if self.__is_mono:
            mvsdk.CameraSetIspOutFormat(self.__h_camera, mvsdk.CAMERA_MEDIA_TYPE_MONO8)
        else:
            mvsdk.CameraSetIspOutFormat(self.__h_camera, mvsdk.CAMERA_MEDIA_TYPE_BGR8)

        # 配置采集参数
        mvsdk.CameraSetTriggerMode(self.__h_camera, 0)  # 连续采集模式
        mvsdk.CameraSetAeState(self.__h_camera, 0)  # 关闭自动曝光
        mvsdk.CameraSetExposureTime(self.__h_camera, 3 * 1000)  # 30ms曝光时间
        mvsdk.CameraPlay(self.__h_camera)  # 启动相机采集

        # 分配帧缓冲区（16字节对齐，避免内存访问错误）
        max_width = cap.sResolutionRange.iWidthMax
        max_height = cap.sResolutionRange.iHeightMax
        buffer_size = max_width * max_height * (1 if self.__is_mono else 3)
        self.__frame_buffer = mvsdk.CameraAlignMalloc(buffer_size, 16)
        print("相机初始化完成，帧缓冲区已分配")

    def _start_capture_thread(self):
        # 启动相机取帧线程（独立于主线程，避免阻塞）
        self.__capture_thread = threading.Thread(
            target=self._capture_loop,
            args=(self.__h_camera, self.__is_mono, self.__frame_queue, self.__stop_flag),
            daemon=False  # 非守护线程：确保退出前释放资源
        )
        self.__capture_thread.start()
        print("相机取帧线程已启动")

    def _stop_capture_thread(self):
        # 停止取帧线程（安全退出）
        if self.__capture_thread and self.__capture_thread.is_alive():
            self.__stop_flag.set()
            self.__capture_thread.join(timeout=2)  # 最多等待2秒
            print("相机取帧线程已停止")

    def _release_camera(self):
        # 释放相机资源：停止采集、释放缓冲区、注销相机
        if self.__h_camera != 0:
            mvsdk.CameraStop(self.__h_camera)
            mvsdk.CameraUnInit(self.__h_camera)
            print("相机资源已释放")

        if self.__frame_buffer is not None:
            mvsdk.CameraAlignFree(self.__frame_buffer)
            print("帧缓冲区已释放")

    def _capture_loop(
            self,
            h_camera: int,
            is_mono: bool,
            frame_queue: queue.Queue,
            stop_flag: threading.Event
    ):
        # 相机取帧循环（线程执行函数）
        while not stop_flag.is_set():
            try:
                # 200ms超时取帧（避免永久阻塞）
                raw_data, frame_head = mvsdk.CameraGetImageBuffer(h_camera, 200)
                # ISP处理：将原始数据转为BGR/灰度格式
                mvsdk.CameraImageProcess(h_camera, raw_data, self.__frame_buffer, frame_head)
                # 释放原始数据缓冲区
                mvsdk.CameraReleaseImageBuffer(h_camera, raw_data)

                # Windows系统帧翻转（Linux无需，硬件差异处理）
                if platform.system() == "Windows":
                    mvsdk.CameraFlipFrameBuffer(self.__frame_buffer, frame_head, 2)

                # 转为OpenCV格式（numpy数组）
                frame_data = (mvsdk.c_ubyte * frame_head.uBytes).from_address(self.__frame_buffer)
                frame = np.frombuffer(frame_data, dtype=np.uint8)
                # 调整图像形状（高度, 宽度, 通道数）
                frame_shape = (
                    frame_head.iHeight,
                    frame_head.iWidth,
                    1 if frame_head.uiMediaType == mvsdk.CAMERA_MEDIA_TYPE_MONO8 else 3
                )
                frame = frame.reshape(frame_shape)

                # 缩放为640x480（减少后续检测计算量）
                frame = cv2.resize(frame, (640, 480), interpolation=cv2.INTER_LINEAR)

                # 帧队列管理：满时丢弃旧帧，保留最新帧
                if not frame_queue.full():
                    frame_queue.put(frame, block=False)
                else:
                    frame_queue.get(block=False)  # 移除旧帧
                    frame_queue.put(frame, block=False)

            except mvsdk.CameraException as e:
                # 区分异常类型：取帧超时为正常现象，其他异常需提示
                if e.error_code == mvsdk.CAMERA_STATUS_TIME_OUT:
                    time.sleep(0.001)
                elif e.error_code == mvsdk.CAMERA_STATUS_DEVICE_DISCONNECTED:
                    print(f"相机异常：设备已断开连接（错误码：{e.error_code}）")
                    stop_flag.set()
                else:
                    print(f"相机异常（错误码：{e.error_code}）：{e.message}")
                    time.sleep(0.001)
            except Exception as e:
                print(f"帧处理异常：{str(e)}")
                time.sleep(0.001)


class StatisticsHandler:
    """装甲板数量统计器：定时计算众数并输出统计结果"""

    def __init__(self, interval: int = 3):
        self.__interval: int = interval  # 统计间隔（秒）
        self.__last_report_time: float = time.time()  # 上一次统计时间
        self.__red_counts: List[int] = []  # 红色装甲板数量缓存
        self.__blue_counts: List[int] = []  # 蓝色装甲板数量缓存

    def add_count(self, red_num: int, blue_num: int):
        # 添加当前帧的装甲板数量到缓存
        self.__red_counts.append(red_num)
        self.__blue_counts.append(blue_num)

    def get_latest_stats(self) -> Tuple[Optional[int], Optional[int]]:
        # 定时计算并输出统计结果（众数）
        current_time = time.time()
        if current_time - self.__last_report_time < self.__interval:
            return None, None  # 未到间隔，返回None

        # 计算众数（调用工具函数）
        red_mode = ToolUtils.calculate_mode(self.__red_counts)
        blue_mode = ToolUtils.calculate_mode(self.__blue_counts)
        elapsed = int(current_time - self.__last_report_time)

        # 输出统计结果
        print(f"[{elapsed}秒] 红色装甲板数量: {red_mode}, 蓝色装甲板数量: {blue_mode}")

        # 重置缓存与时间
        self.__red_counts = []
        self.__blue_counts = []
        self.__last_report_time = current_time

        return red_mode, blue_mode


class ArmorDetector:
    """装甲板检测器类：实现从图像到装甲板检测的完整流程"""

    def __init__(self):
        # 图像与区域变量
        self.__original_image: Optional[np.ndarray] = None  # 原始输入图像
        self.__roi: Tuple[int, int, int, int] = (0, 0, 0, 0)  # 感兴趣区域（x,y,w,h）
        self.__roi_image: Optional[np.ndarray] = None  # ROI区域图像
        self.__debug_image: Optional[np.ndarray] = None  # 调试图像（绘制中间结果）

        # 配置与结果变量
        self.__detect_param: ArmorParam = ArmorParam()  # 检测参数
        self.__all_armors: List[ArmorDescriptor] = []  # 当前帧检测到的所有装甲板

        # 跟踪器变量
        self.__trackers: List[ArmorTrack] = []  # 所有活跃跟踪器
        self.__next_track_id: int = 0  # 下一个可用的跟踪ID

    @property
    def all_armors(self) -> List[ArmorDescriptor]:
        # 获取当前帧检测到的所有装甲板（只读）
        return self.__all_armors.copy()

    @property
    def debug_image(self) -> Optional[np.ndarray]:
        # 获取调试图像（用于显示中间结果，只读）
        return self.__debug_image.copy() if self.__debug_image is not None else None

    def load_image(self, img: np.ndarray):
        # 加载输入图像并设置感兴趣区域（ROI）
        self.__original_image = img.copy()
        height, width = self.__original_image.shape[:2]

        # 设置ROI：去除边缘ROI_OFFSET像素，减少无效计算
        self.__roi = (
            ROI_OFFSET,
            ROI_OFFSET,
            width - 2 * ROI_OFFSET,
            height - 2 * ROI_OFFSET
        )
        x, y, w, h = self.__roi
        self.__roi_image = self.__original_image[y:y+h, x:x+w].copy()
        self.__debug_image = self.__roi_image.copy()  # 初始化调试图像

    def _separate_color_channel(self, color: ArmorColor) -> np.ndarray:
        # 按颜色分离图像通道（突出目标颜色灯条）
        channels = cv2.split(self.__roi_image)
        if color == ArmorColor.RED:
            # 红色灯条：红色通道 - 蓝色通道（突出红色）
            return cv2.subtract(channels[2], channels[0])
        else:
            # 蓝色灯条：蓝色通道 - 红色通道（突出蓝色）
            return cv2.subtract(channels[0], channels[2])

    def _preprocess_image(self, gray_img: np.ndarray, color: ArmorColor) -> np.ndarray:
        # 图像预处理：滤波→二值化→形态学操作（突出灯条区域）
        # 高斯滤波：5×5卷积核去除高频噪声
        gray_img = cv2.GaussianBlur(gray_img, (5, 5), 0)

        # 二值化：提取高亮度区域（灯条）
        _, bin_img = cv2.threshold(
            gray_img,
            self.__detect_param.brightness_threshold,
            255,
            cv2.THRESH_BINARY
        )

        # 形态学操作：根据颜色调整核大小，去除噪声并连接灯条
        if color == ArmorColor.RED:
            close_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 5))
            open_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 4))
        else:
            close_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
            open_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 4))

        # 闭运算：填充灯条内部空隙
        bin_img = cv2.morphologyEx(bin_img, cv2.MORPH_CLOSE, close_kernel, iterations=1)
        # 开运算：去除小噪声点
        bin_img = cv2.morphologyEx(bin_img, cv2.MORPH_OPEN, open_kernel, iterations=1)
        # 膨胀+腐蚀：强化灯条区域
        bin_img = cv2.dilate(bin_img, close_kernel, iterations=1)
        bin_img = cv2.erode(bin_img, close_kernel, iterations=2 if color == ArmorColor.RED else 1)

        return bin_img

    def _filter_light_contours(self, bin_img: np.ndarray) -> List[LightDescriptor]:
        # 轮廓过滤：从二值化图像中提取符合灯条特征的轮廓
        light_list = []
        # 查找所有外部轮廓（忽略内部轮廓，减少计算）
        contours, _ = cv2.findContours(bin_img.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(self.__debug_image, contours, -1, (0, 255, 0), 1)  # 绘制轮廓（调试用）

        for contour in contours:
            # 过滤面积过小的轮廓（噪声）
            contour_area = cv2.contourArea(contour)
            if contour_area < self.__detect_param.light_min_area:
                continue

            # 过滤点数过少的轮廓（无法拟合旋转矩形）
            if len(contour) < 5:
                continue

            # 拟合旋转矩形（灯条近似为旋转矩形）
            light_rot_rect = cv2.fitEllipse(contour)
            rot_rect_list = [list(light_rot_rect[0]), list(light_rot_rect[1]), light_rot_rect[2]]
            self._adjust_rotated_rect(rot_rect_list)  # 标准化角度与宽长比

            width, height = rot_rect_list[1]
            # 过滤宽长比过大的轮廓（灯条需为长条状）
            if width / height > self.__detect_param.light_max_ratio:
                continue

            # 过滤Solidity过低的轮廓（空心/不规则区域）
            if contour_area / (width * height) < self.__detect_param.light_min_solidity:
                continue

            # 扩展灯条区域：提高后续装甲板配对成功率
            rot_rect_list[1] = (
                width * self.__detect_param.light_extend_ratio,
                height * self.__detect_param.light_extend_ratio
            )
            adjusted_rect = (tuple(rot_rect_list[0]), tuple(rot_rect_list[1]), rot_rect_list[2])
            light_list.append(LightDescriptor(adjusted_rect))

        return light_list

    def _match_armors_from_lights(self, light_list: List[LightDescriptor], color: ArmorColor) -> List[ArmorDescriptor]:
        # 灯条配对：将符合条件的左右灯条组合为装甲板
        armors = []
        if not light_list:
            return armors

        # 按x坐标排序灯条：便于从左到右配对
        light_list.sort(key=lambda x: x.center[0])
        is_matched = [False] * len(light_list)  # 标记灯条是否已配对

        for left_idx in range(len(light_list)):
            if is_matched[left_idx]:
                continue
            left_light = light_list[left_idx]

            # 寻找右侧匹配的灯条
            for right_idx in range(left_idx + 1, len(light_list)):
                if is_matched[right_idx]:
                    continue
                right_light = light_list[right_idx]

                # 1. 角度差异检查：左右灯条角度差异不能过大
                angle_diff = abs(left_light.angle - right_light.angle)
                if angle_diff > self.__detect_param.light_max_angle_diff:
                    continue

                # 2. 长度差异检查：左右灯条长度差异比例上限
                max_len = max(left_light.length, right_light.length)
                len_diff_ratio = abs(left_light.length - right_light.length) / max_len
                if len_diff_ratio > self.__detect_param.light_max_height_diff_ratio:
                    continue

                # 3. 距离与比例检查：确保符合装甲板宽高比
                center_dist = math.hypot(
                    left_light.center[0] - right_light.center[0],
                    left_light.center[1] - right_light.center[1]
                )
                mean_len = (left_light.length + right_light.length) / 2
                y_diff_ratio = abs(left_light.center[1] - right_light.center[1]) / mean_len
                x_diff_ratio = abs(left_light.center[0] - right_light.center[0]) / mean_len
                armor_aspect_ratio = center_dist / mean_len

                # 过滤不符合比例的配对
                if (y_diff_ratio > self.__detect_param.light_max_y_diff_ratio or
                    x_diff_ratio < self.__detect_param.light_min_x_diff_ratio or
                    armor_aspect_ratio < self.__detect_param.armor_min_aspect_ratio or
                    armor_aspect_ratio > self.__detect_param.armor_max_aspect_ratio):
                    continue

                # 4. 判定装甲板尺寸类型（大/小）
                if armor_aspect_ratio > self.__detect_param.armor_big_ratio:
                    armor_size = ArmorSize.BIG
                else:
                    armor_size = ArmorSize.SMALL

                # 5. 计算旋转得分（衡量装甲板规则程度）
                ratio_offset = max(
                    self.__detect_param.armor_big_ratio - armor_aspect_ratio, 0
                ) if armor_size == ArmorSize.BIG else max(
                    self.__detect_param.armor_small_ratio - armor_aspect_ratio, 0
                )
                rotation_score = -(ratio_offset ** 2 + y_diff_ratio ** 2)

                # 6. 初始化装甲板特征
                armor = ArmorDescriptor()
                armor.initialize(
                    left_light=left_light,
                    right_light=right_light,
                    armor_size=armor_size,
                    gray_img=self._separate_color_channel(color),
                    rotation_score=rotation_score,
                    param=self.__detect_param,
                    color=color
                )
                armors.append(armor)

                # 标记灯条为已配对
                is_matched[left_idx] = True
                is_matched[right_idx] = True
                break

        return armors

    def _adjust_rotated_rect(self, rot_rect: List[Any]):
        # 标准化旋转矩形：统一角度范围（-45°~45°），确保宽<长
        angle = rot_rect[2]
        width, height = rot_rect[1]

        # 标准化角度到-90°~90°
        while angle >= 90.0:
            angle -= 180.0
        while angle < -90.0:
            angle += 180.0

        # 调整宽长比：确保宽<长（角度>45°或<-45°时交换宽高）
        if angle >= 45.0:
            rot_rect[1] = (height, width)
            angle -= 90.0
        elif angle < -45.0:
            rot_rect[1] = (height, width)
            angle += 90.0

        rot_rect[2] = angle

    def _draw_lights(self, light_list: List[LightDescriptor], color: ArmorColor):
        # 绘制灯条（调试用）
        draw_color = (0, 255, 0) if color == ArmorColor.RED else (0, 160, 255)
        for light in light_list:
            rot_rect = light.get_rotated_rect()
            points = cv2.boxPoints(rot_rect).astype(np.int32).reshape((-1, 1, 2))
            cv2.polylines(self.__debug_image, [points], True, draw_color, 2, lineType=cv2.LINE_AA)

    def _draw_armors(self, armors: List[ArmorDescriptor]):
        # 绘制装甲板（调试用：边框+标签）
        for armor in armors:
            # 根据颜色设置绘制颜色
            draw_color = (0, 0, 255) if armor.color == ArmorColor.RED else (255, 0, 0)
            # 绘制装甲板边框
            points = np.array(armor.vertex, np.int32).reshape((-1, 1, 2))
            cv2.polylines(self.__debug_image, [points], True, draw_color, 2, lineType=cv2.LINE_AA)
            # 绘制标签（颜色+跟踪ID）
            label = f"{'Red' if armor.color == ArmorColor.RED else 'Blue'} ID:{armor.track_id}"
            cv2.putText(
                self.__debug_image,
                label,
                (int(points[0][0][0]), int(points[0][0][1]) - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                draw_color,
                2,
                lineType=cv2.LINE_AA
            )

    def detect_by_color(self, color: ArmorColor) -> List[ArmorDescriptor]:
        # 按指定颜色检测装甲板
        # 1. 颜色通道分离
        gray_img = self._separate_color_channel(color)

        # 2. 图像预处理（二值化）
        bin_img = self._preprocess_image(gray_img, color)

        # 3. 显示二值化图像（调试用）
        mask_window_name = f"Mask - {'Red' if color == ArmorColor.RED else 'Blue'}"
        cv2.namedWindow(mask_window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(mask_window_name, 640, 480)
        cv2.imshow(mask_window_name, bin_img)
        cv2.waitKey(1)

        # 4. 灯条检测与过滤
        light_list = self._filter_light_contours(bin_img)
        self._draw_lights(light_list, color)  # 绘制灯条

        # 5. 灯条配对为装甲板
        armors = self._match_armors_from_lights(light_list, color)
        return armors

    def detect_all_colors(self) -> bool:
        # 检测所有颜色（红+蓝）的装甲板
        # 分别检测红色和蓝色装甲板
        red_armors = self.detect_by_color(ArmorColor.RED)
        blue_armors = self.detect_by_color(ArmorColor.BLUE)

        # 合并结果并绘制
        self.__all_armors = red_armors + blue_armors
        self._draw_armors([])  # 清空之前的绘制
        return len(self.__all_armors) > 0

    def match_tracks(self, curr_armors: List[ArmorDescriptor]) -> List[ArmorDescriptor]:
        # 多目标跟踪：帧间装甲板匹配（基于匈牙利算法）
        # 1. 移除过期跟踪器（超过最大未匹配帧数）
        self.__trackers = [t for t in self.__trackers if t.missed_count <= MAX_TRACK_AGE]

        # 2. 无跟踪器/无当前装甲板：直接创建新跟踪器
        if not self.__trackers or not curr_armors:
            for armor in curr_armors:
                armor.track_id = self.__next_track_id
                self.__trackers.append(ArmorTrack(armor, self.__next_track_id))
                self.__next_track_id += 1
            return curr_armors

        # 3. 构建代价矩阵（跟踪器→当前装甲板的匹配代价）
        cost_matrix = []
        for tracker in self.__trackers:
            cost_row = []
            for armor in curr_armors:
                # 颜色不同：直接不匹配（代价设为1000）
                if tracker.color != armor.color:
                    cost_row.append(1000.0)
                    continue

                # 构建上一帧装甲板特征（用于IOU计算）
                last_feature = tracker.features[-1]
                last_armor = ArmorDescriptor()
                last_armor.center = (last_feature[0], last_feature[1])
                last_armor.dimension = (last_feature[2], last_feature[3])
                last_armor.angle = last_feature[4]
                last_armor.vertex = [
                    (last_armor.center[0] - last_armor.dimension[0]/2, last_armor.center[1] - last_armor.dimension[1]/2),
                    (last_armor.center[0] + last_armor.dimension[0]/2, last_armor.center[1] - last_armor.dimension[1]/2),
                    (last_armor.center[0] + last_armor.dimension[0]/2, last_armor.center[1] + last_armor.dimension[1]/2),
                    (last_armor.center[0] - last_armor.dimension[0]/2, last_armor.center[1] + last_armor.dimension[1]/2)
                ]

                # 计算各项匹配得分（调用工具函数）
                iou = ToolUtils.calculate_iou(armor, last_armor)
                iou_score = min(iou / IOU_THRESHOLD, 1.0) if iou > IOU_THRESHOLD else 0.0

                mahal_dist = ToolUtils.calculate_mahalanobis(tracker, armor)
                mahal_score = 1 - min(mahal_dist / MAHAL_THRESHOLD, 1.0)

                sa_score = ToolUtils.score_size_angle(tracker, armor)
                lp_score = ToolUtils.score_light_pair(tracker, armor)

                # 综合得分（权重：IOU=0.3, 马氏=0.25, 尺寸角度=0.25, 灯条配对=0.2）
                total_score = 0.3 * iou_score + 0.25 * mahal_score + 0.25 * sa_score + 0.2 * lp_score
                cost_row.append(1 - total_score)  # 代价 = 1 - 得分（代价越小匹配度越高）
            cost_matrix.append(cost_row)

        # 4. 匈牙利算法求解最优匹配
        cost_np = np.array(cost_matrix)
        tracker_indices, armor_indices = linear_sum_assignment(cost_np)

        # 5. 处理匹配结果
        matched_armor_ids = set()
        for t_idx, a_idx in zip(tracker_indices, armor_indices):
            if cost_np[t_idx, a_idx] < 1.0:  # 代价<1视为匹配成功
                tracker = self.__trackers[t_idx]
                armor = curr_armors[a_idx]
                armor.track_id = tracker.track_id  # 赋予跟踪ID
                tracker.update(armor)  # 更新跟踪器
                matched_armor_ids.add(a_idx)
            else:
                self.__trackers[t_idx].missed_count += 1  # 匹配失败：增加未匹配计数

        # 6. 为未匹配的装甲板创建新跟踪器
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
    BAUD_RATE = 115200    # 波特率（必须与接收端一致）
    # 初始化串口（失败不崩溃，仅提示）
    serial_ok = connect.init_serial(SERIAL_PORT, BAUD_RATE)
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
                selected_aim_id = -1  # 默认无目标（-1）
                selected_dx = 0.0     # 默认X偏差
                selected_dy = 0.0     # 默认Y偏差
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
                    frame[y:y+h, x:x+w] = debug_img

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
                    cv2.line(frame, (raw_center_x - line_len, raw_center_y), (raw_center_x + line_len, raw_center_y), (0, 255, 0), line_thick)
                    cv2.line(frame, (raw_center_x, raw_center_y - line_len), (raw_center_x, raw_center_y + line_len), (0, 255, 0), line_thick)
                    cv2.circle(frame, (raw_center_x, raw_center_y), 5, (0, 255, 255), -1)

                # ---------------------- 新增：发送串口数据（每帧一次） ----------------------
                if serial_ok:
                    connect.send_aim_data(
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
        connect.close_serial()
        # 释放OpenCV窗口资源
        cv2.destroyAllWindows()
        print("所有资源已释放（串口+工业相机+OpenCV）")