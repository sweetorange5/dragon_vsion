import cv2
import numpy as np
import math
from typing import List, Tuple, Any, Optional, Dict
import time
from scipy.optimize import linear_sum_assignment
import mvsdk
import platform
import threading
import queue
from enum import Enum
import os  # 补充os导入（模板加载需要）


class ArmorColor(Enum):
    BLUE = 0
    RED = 1


class ArmorSize(Enum):
    UNKNOWN = -1
    SMALL = 0
    BIG = 1


class LastEnemy:
    """存储上次识别的敌方装甲板信息，用于容错"""
    def __init__(self):
        self.num: int = -1  # 数字ID
        self.center: Tuple[float, float] = (0.0, 0.0)  # 中心位置
        self.lost_times: int = 0  # 丢失次数
        self.color: Optional[ArmorColor] = None  # 颜色（区分红蓝）

    def update(self, num: int, center: Tuple[float, float], color: ArmorColor):
        self.num = num
        self.center = center
        self.lost_times = 0
        self.color = color

    def increment_lost(self):
        self.lost_times += 1


# 模板匹配相关常量
DIGIT_MATCH_THRESHOLD = 0.5  # 匹配阈值
MAX_LOST_TIMES = 0  # 最大丢失次数
POSITION_DIFF_THRESHOLD = 50  # 位置差异阈值（像素）

IOU_THRESHOLD = 0.1
MAHAL_THRESHOLD = 50.0
SIZE_CHANGE_THRESHOLD = 0.2
ANGLE_DIFF_THRESHOLD = 10.0
MAX_TRACK_AGE = 5
FRAME_QUEUE_MAXSIZE = 20
ROI_OFFSET = 0


class ToolUtils:
    @staticmethod
    def gamma_correction局部(image: np.ndarray, gamma: float, mask: np.ndarray) -> np.ndarray:
        """对图像的指定区域（掩码内）进行Gamma校正"""
        corrected = image.copy()
        roi = image[mask == 255]
        if roi.size == 0:
            return corrected

        roi_normalized = roi / 255.0
        roi_corrected = np.power(roi_normalized, gamma) * 255.0
        roi_corrected = np.clip(roi_corrected, 0, 255).astype(np.uint8)
        corrected[mask == 255] = roi_corrected
        return corrected

    @staticmethod
    def calculate_iou(armor1: "ArmorDescriptor", armor2: "ArmorDescriptor") -> float:
        rect1 = cv2.boundingRect(np.array(armor1.vertex, dtype=np.int32))
        rect2 = cv2.boundingRect(np.array(armor2.vertex, dtype=np.int32))
        x1, y1, w1, h1 = rect1
        x2, y2, w2, h2 = rect2

        inter_x1 = max(x1, x2)
        inter_y1 = max(y1, y2)
        inter_x2 = min(x1 + w1, x2 + w2)
        inter_y2 = min(y1 + h1, y2 + h2)
        inter_area = max(0, inter_x2 - inter_x1) * max(0, inter_y2 - inter_y1)

        area1 = w1 * h1
        area2 = w2 * h2
        union_area = area1 + area2 - inter_area

        return inter_area / union_area if union_area > 0 else 0.0

    @staticmethod
    def calculate_mahalanobis(track: "ArmorTrack", armor: "ArmorDescriptor") -> float:
        pred_feature = track.predict_feature()
        curr_feature = np.array([
            armor.center[0], armor.center[1],
            armor.dimension[0], armor.dimension[1],
            armor.angle
        ])
        diff = curr_feature - pred_feature

        cov = track.cov_matrix
        cov += np.eye(5) * 1e-6
        try:
            inv_cov = np.linalg.inv(cov)
        except np.linalg.LinAlgError:
            inv_cov = np.eye(5)

        mahal_dist = np.sqrt(np.dot(np.dot(diff.T, inv_cov), diff))
        return mahal_dist

    @staticmethod
    def score_size_angle(track: "ArmorTrack", armor: "ArmorDescriptor") -> float:
        last_feature = track.features[-1]
        last_size = (last_feature[2], last_feature[3])
        last_angle = last_feature[4]

        w_ratio = abs(armor.dimension[0] - last_size[0]) / last_size[0]
        h_ratio = abs(armor.dimension[1] - last_size[1]) / last_size[1]
        size_score = 1 - min(max(w_ratio, h_ratio) / SIZE_CHANGE_THRESHOLD, 1.0)

        angle_diff = abs(armor.angle - last_angle)
        angle_score = 1 - min(angle_diff / ANGLE_DIFF_THRESHOLD, 1.0)

        return (size_score + angle_score) / 2

    @staticmethod
    def score_light_pair(track: "ArmorTrack", armor: "ArmorDescriptor") -> float:
        last_feature = track.features[-1]
        last_armor_center = (last_feature[0], last_feature[1])

        curr_l_offset = (
            armor.light_centers[0][0] - armor.center[0],
            armor.light_centers[0][1] - armor.center[1]
        )
        curr_r_offset = (
            armor.light_centers[1][0] - armor.center[0],
            armor.light_centers[1][1] - armor.center[1]
        )

        last_l_center = (
            last_armor_center[0] + curr_l_offset[0],
            last_armor_center[1] + curr_l_offset[1]
        )
        last_r_center = (
            last_armor_center[0] + curr_r_offset[0],
            last_armor_center[1] + curr_r_offset[1]
        )

        if not (armor.light_centers[0][0] < armor.light_centers[1][0] and
                last_l_center[0] < last_r_center[0]):
            return 0.0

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

        if dist_l + dist_r >= dist_cross * 2:
            return 0.0
        return 1 - (dist_l + dist_r) / (dist_cross * 2)


class LightDescriptor:
    def __init__(self, light: Tuple[Tuple[float, float], Tuple[float, float], float]):
        self.width: float = light[1][0]
        self.length: float = light[1][1]
        self.center: Tuple[float, float] = light[0]
        self.angle: float = light[2]
        self.area: float = self.width * self.length

    def get_rotated_rect(self) -> Tuple[Tuple[float, float], Tuple[float, float], float]:
        return (self.center, (self.width, self.length), self.angle)


class ArmorParam:
    def __init__(self):
        self.brightness_threshold: int = 80
        self.light_extend_ratio: float = 0.85
        self.light_min_area: float = 80
        self.light_max_ratio: float = 0.8
        self.light_min_solidity: float = 0.2
        self.light_max_angle_diff: int = 15
        self.light_max_height_diff_ratio: float = 2
        self.light_max_y_diff_ratio: float = 1.0
        self.light_min_x_diff_ratio: float = 2.0

        self.armor_big_ratio: float = 3.2
        self.armor_small_ratio: float = 2.0
        self.armor_min_aspect_ratio: float = 2.0
        self.armor_max_aspect_ratio: float = 3.5
        self.area_normalized_base: float = 1000.0


class ArmorDescriptor:
    def __init__(self):
        self.light_pairs: List[Optional[Tuple[Tuple[float, float], Tuple[float, float], float]]] = [None, None]
        self.size_score: float = 0.0
        self.rotation_score: float = 0.0
        self.vertex: List[Tuple[float, float]] = [(0.0, 0.0)] * 4
        self.front_img: Optional[np.ndarray] = None  # 增强后用于匹配的数字区域
        self.size: ArmorSize = ArmorSize.UNKNOWN
        self.color: Optional[ArmorColor] = None
        self.temp_id: str = ""
        self.center: Tuple[float, float] = (0.0, 0.0)
        self.dimension: Tuple[float, float] = (0.0, 0.0)
        self.angle: float = 0.0
        self.light_centers: List[Tuple[float, float]] = [(0.0, 0.0), (0.0, 0.0)]
        self.track_id: int = -1
        self.enemy_num: int = -1  # 数字ID
        self.has_valid_digit: bool = False  # 是否有有效数字

    def get_roi_mask(self, image_shape: Tuple[int, int]) -> np.ndarray:
        """生成装甲板区域的掩码（仅装甲板区域为255）"""
        mask = np.zeros(image_shape[:2], dtype=np.uint8)
        pts = np.array(self.vertex, dtype=np.int32).reshape((-1, 1, 2))
        cv2.fillPoly(mask, [pts], 255)  # 填充装甲板区域为255
        return mask

    def check_digit(self, small_templates: List[np.ndarray], big_templates: List[np.ndarray],
                    last_enemy: LastEnemy) -> bool:
        """模板匹配验证数字有效性，增加1和4的特殊判断"""
        if self.front_img is None:
            self.has_valid_digit = False
            return False

        regulated_img = self.front_img
        score = []

        # 匹配小装甲模板（1-8）
        for i in range(len(small_templates)):
            result = cv2.matchTemplate(regulated_img, small_templates[i], cv2.TM_CCOEFF_NORMED)
            max_val = np.max(result)
            score.append((i + 1, max_val))  # 小装甲数字：1-8

        # 匹配大装甲模板（11-18）
        for i in range(len(big_templates)):
            result = cv2.matchTemplate(regulated_img, big_templates[i], cv2.TM_CCOEFF_NORMED)
            max_val = np.max(result)
            score.append((i + 11, max_val))  # 大装甲数字：11-18

        score.sort(key=lambda x: x[1], reverse=True)  # 按得分从高到低排序
        if not score:
            self.has_valid_digit = False
            return False

        # --------------------------
        # 新增：处理1和4的特殊情况
        # --------------------------
        # 取前两名结果（确保至少有两个结果时才判断）
        first_num, first_score = score[0]
        second_num, second_score = score[1] if len(score) >= 2 else (None, 0)

        # 判断：若第一名是1/11（对应数字1），第二名是4/14（对应数字4），则取第二名
        if (first_num in (1, 11)) and (second_num in (4, 14)):
            result_num, max_score = second_num, second_score  # 强制选择4/14
        else:
            result_num, max_score = first_num, first_score  # 正常取第一名
        # --------------------------

        armor_center = (np.mean([v[0] for v in self.vertex]), np.mean([v[1] for v in self.vertex]))

        # 得分不足时尝试用历史信息
        if max_score < DIGIT_MATCH_THRESHOLD:
            if (last_enemy.color == self.color and
                    abs(last_enemy.center[0] - armor_center[0]) < POSITION_DIFF_THRESHOLD and
                    abs(last_enemy.center[1] - armor_center[1]) < POSITION_DIFF_THRESHOLD and
                    last_enemy.lost_times < MAX_LOST_TIMES):
                last_enemy.increment_lost()
                last_enemy.center = armor_center
                self.enemy_num = last_enemy.num
                self.has_valid_digit = True
                return True
            self.has_valid_digit = False
            return False

        # 得分有效，更新数字ID
        if self.size == ArmorSize.SMALL and result_num > 10:
            self.size = ArmorSize.BIG
        self.enemy_num = result_num % 10 if result_num % 10 != 0 else 10
        last_enemy.update(self.enemy_num, armor_center, self.color)
        self.has_valid_digit = True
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
        self.light_pairs[0] = left_light.get_rotated_rect()
        self.light_pairs[1] = right_light.get_rotated_rect()

        ex_l_size = (int(self.light_pairs[0][1][0]), int(self.light_pairs[0][1][1]) * 2)
        ex_r_size = (int(self.light_pairs[1][1][0]), int(self.light_pairs[1][1][1]) * 2)
        ex_l_light = (self.light_pairs[0][0], ex_l_size, self.light_pairs[0][2])
        ex_r_light = (self.light_pairs[1][0], ex_r_size, self.light_pairs[1][2])

        pts_l = self.get_rotated_rect_points(ex_l_light)
        pts_r = self.get_rotated_rect_points(ex_r_light)
        self.vertex = [pts_l[2], pts_r[1], pts_r[0], pts_l[3]]

        self.size = armor_size
        self.rotation_score = rotation_score
        self.color = color
        self.front_img = None  # 初始不提取数字区域（待增强后处理）

        armor_area = cv2.contourArea(np.array(self.vertex))
        normalized_area = armor_area / param.area_normalized_base
        self.size_score = math.exp(normalized_area)

        self.center = (np.mean([v[0] for v in self.vertex]), np.mean([v[1] for v in self.vertex]))
        self.dimension = (
            np.linalg.norm(np.array(self.vertex[0]) - np.array(self.vertex[1])),
            np.linalg.norm(np.array(self.vertex[1]) - np.array(self.vertex[2]))
        )
        self.angle = (self.light_pairs[0][2] + self.light_pairs[1][2]) / 2
        self.light_centers = [self.light_pairs[0][0], self.light_pairs[1][0]]
        self.temp_id = f"{color.value}_{int(self.center[0])}_{int(self.center[1])}"

    @staticmethod
    def get_rotated_rect_points(rot_rect: Tuple[Tuple[float, float], Tuple[float, float], float]) -> List[
        Tuple[float, float]]:
        box = cv2.boxPoints(rot_rect)
        return [(p[0], p[1]) for p in box]

    def get_front_img(self, gray_img: np.ndarray):
        """从增强后的灰度图中提取数字正视图"""
        tl, tr, br, bl = self.vertex
        width, height = (100, 100) if self.size == ArmorSize.BIG else (100, 100)

        src = np.float32([tl, tr, br, bl])
        dst = np.float32([[0, 0], [width, 0], [width, height], [0, height]])
        persp_mat = cv2.getPerspectiveTransform(src, dst)
        self.front_img = cv2.warpPerspective(gray_img, persp_mat, (width, height))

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

        # 显示每个装甲板的front_img（用唯一窗口名）
        if self.front_img is not None:
            window_name = f"Front Img - Track {self.track_id}"
            cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(window_name, 100, 100)
            cv2.imshow(window_name, self.front_img)
            cv2.waitKey(1)

    def clear(self):
        self.size_score = 0.0
        self.rotation_score = 0.0
        self.vertex = [(0.0, 0.0)] * 4
        self.size = ArmorSize.UNKNOWN
        self.color = None
        self.track_id = -1


class ArmorTrack:
    def __init__(self, armor: ArmorDescriptor, track_id: int):
        self.track_id: int = track_id
        self.color: ArmorColor = armor.color
        self.enemy_num: int = armor.enemy_num
        self.age: int = 0
        self.missed_count: int = 0
        self.features: List[np.ndarray] = [
            np.array([
                armor.center[0], armor.center[1],
                armor.dimension[0], armor.dimension[1],
                armor.angle
            ])
        ]
        self.cov_matrix: np.ndarray = None
        self.update_cov_matrix()

    def update(self, armor: ArmorDescriptor):
        self.age += 1
        self.missed_count = 0
        self.enemy_num = armor.enemy_num
        new_feature = np.array([
            armor.center[0], armor.center[1],
            armor.dimension[0], armor.dimension[1],
            armor.angle
        ])
        self.features.append(new_feature)
        if len(self.features) > 5:
            self.features.pop(0)
        self.update_cov_matrix()

    def update_cov_matrix(self):
        if len(self.features) >= 3:
            self.cov_matrix = np.cov(np.array(self.features).T)
        else:
            self.cov_matrix = np.eye(5) * 100

    def predict_feature(self) -> np.ndarray:
        if len(self.features) < 2:
            return self.features[-1]
        delta = self.features[-1] - self.features[-2]
        return self.features[-1] + delta


class CameraCapture:
    def __init__(self, frame_queue: queue.Queue):
        self.__frame_queue: queue.Queue = frame_queue
        self.__h_camera: int = 0
        self.__stop_flag: threading.Event = threading.Event()
        self.__capture_thread: Optional[threading.Thread] = None
        self.__is_mono: bool = False
        self.__frame_buffer: Optional[Any] = None

    def __enter__(self) -> "CameraCapture":
        self._init_camera()
        self._start_capture_thread()
        return self

    def __exit__(self, exc_type: Optional[type], exc_val: Optional[Exception], exc_tb: Optional[Any]):
        self._stop_capture_thread()
        self._release_camera()

    def _init_camera(self):
        dev_list = mvsdk.CameraEnumerateDevice()
        dev_count = len(dev_list)
        if dev_count < 1:
            raise RuntimeError("未检测到工业相机设备！")

        print("检测到的相机列表：")
        for i, dev_info in enumerate(dev_list):
            print(f"{i}: {dev_info.GetFriendlyName()} ({dev_info.GetPortType()})")
        selected_idx = 0 if dev_count == 1 else int(input("请选择相机编号："))
        dev_info = dev_list[selected_idx]

        self.__h_camera = mvsdk.CameraInit(dev_info, -1, -1)
        cap = mvsdk.CameraGetCapability(self.__h_camera)
        self.__is_mono = (cap.sIspCapacity.bMonoSensor != 0)

        if self.__is_mono:
            mvsdk.CameraSetIspOutFormat(self.__h_camera, mvsdk.CAMERA_MEDIA_TYPE_MONO8)
        else:
            mvsdk.CameraSetIspOutFormat(self.__h_camera, mvsdk.CAMERA_MEDIA_TYPE_BGR8)

        mvsdk.CameraSetTriggerMode(self.__h_camera, 0)
        mvsdk.CameraSetAeState(self.__h_camera, 0)
        mvsdk.CameraSetExposureTime(self.__h_camera, 3 * 1000)
        mvsdk.CameraPlay(self.__h_camera)

        max_width = cap.sResolutionRange.iWidthMax
        max_height = cap.sResolutionRange.iHeightMax
        buffer_size = max_width * max_height * (1 if self.__is_mono else 3)
        self.__frame_buffer = mvsdk.CameraAlignMalloc(buffer_size, 16)
        print("相机初始化完成，帧缓冲区已分配")

    def _start_capture_thread(self):
        self.__capture_thread = threading.Thread(
            target=self._capture_loop,
            args=(self.__h_camera, self.__is_mono, self.__frame_queue, self.__stop_flag),
            daemon=False
        )
        self.__capture_thread.start()
        print("相机取帧线程已启动")

    def _stop_capture_thread(self):
        if self.__capture_thread and self.__capture_thread.is_alive():
            self.__stop_flag.set()
            self.__capture_thread.join(timeout=2)
            print("相机取帧线程已停止")

    def _release_camera(self):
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
        while not stop_flag.is_set():
            try:
                raw_data, frame_head = mvsdk.CameraGetImageBuffer(h_camera, 200)
                mvsdk.CameraImageProcess(h_camera, raw_data, self.__frame_buffer, frame_head)
                mvsdk.CameraReleaseImageBuffer(h_camera, raw_data)

                if platform.system() == "Windows":
                    mvsdk.CameraFlipFrameBuffer(self.__frame_buffer, frame_head, 1)

                frame_data = (mvsdk.c_ubyte * frame_head.uBytes).from_address(self.__frame_buffer)
                frame = np.frombuffer(frame_data, dtype=np.uint8)
                frame_shape = (
                    frame_head.iHeight,
                    frame_head.iWidth,
                    1 if frame_head.uiMediaType == mvsdk.CAMERA_MEDIA_TYPE_MONO8 else 3
                )
                frame = frame.reshape(frame_shape)
                frame = cv2.resize(frame, (480, 320), interpolation=cv2.INTER_LINEAR)

                if not frame_queue.full():
                    frame_queue.put(frame, block=False)
                else:
                    frame_queue.get(block=False)
                    frame_queue.put(frame, block=False)

            except mvsdk.CameraException as e:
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


class ArmorDetector:
    GAMMA_VALUE = 0.5  # 局部增强Gamma值（增强暗部数字）

    def __init__(self, small_template_dir: str, big_template_dir: str):
        self.__original_image: Optional[np.ndarray] = None
        self.__roi: Tuple[int, int, int, int] = (0, 0, 0, 0)
        self.__roi_image: Optional[np.ndarray] = None
        self.__debug_image: Optional[np.ndarray] = None

        self.__detect_param: ArmorParam = ArmorParam()
        self.__all_armors: List[ArmorDescriptor] = []
        self.__red_lights: List[LightDescriptor] = []
        self.__blue_lights: List[LightDescriptor] = []

        self.__trackers: List[ArmorTrack] = []
        self.__next_track_id: int = 0
        self.small_templates: List[np.ndarray] = self._load_templates(small_template_dir)
        self.big_templates: List[np.ndarray] = self._load_templates(big_template_dir)
        self.last_enemies: Dict[ArmorColor, LastEnemy] = {
            ArmorColor.RED: LastEnemy(),
            ArmorColor.BLUE: LastEnemy()
        }

    def detect_all_colors(self) -> bool:
        """主检测流程：先检测红蓝候选装甲板→局部增强→验证数字→合并结果"""
        red_armors = self.detect_by_color(ArmorColor.RED)
        blue_armors = self.detect_by_color(ArmorColor.BLUE)
        self.__all_armors = red_armors + blue_armors
        self._draw_armors([])
        return len(self.__all_armors) > 0

    def _load_templates(self, template_dir: str) -> List[np.ndarray]:
        """加载数字模板（灰度+二值化）"""
        templates = []
        if not os.path.exists(template_dir):
            raise FileNotFoundError(f"模板文件夹不存在: {template_dir}")

        for filename in sorted(os.listdir(template_dir)):
            if filename.endswith(('.png', '.jpg', '.jpeg')):
                path = os.path.join(template_dir, filename)
                tpl = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
                if tpl is None:
                    continue
                _, tpl_bin = cv2.threshold(tpl, 127, 255, cv2.THRESH_BINARY)
                templates.append(tpl_bin)
        print(f"从 {template_dir} 加载了 {len(templates)} 个模板")
        return templates

    @property
    def all_armors(self) -> List[ArmorDescriptor]:
        return self.__all_armors.copy()

    @property
    def red_lights_count(self) -> int:
        return len(self.__red_lights)

    @property
    def blue_lights_count(self) -> int:
        return len(self.__blue_lights)

    @property
    def debug_image(self) -> Optional[np.ndarray]:
        return self.__debug_image.copy() if self.__debug_image is not None else None

    def load_image(self, img: np.ndarray):
        self.__original_image = img
        height, width = self.__original_image.shape[:2]
        self.__roi = (
            ROI_OFFSET,
            ROI_OFFSET,
            width - 2 * ROI_OFFSET,
            height - 2 * ROI_OFFSET
        )
        x, y, w, h = self.__roi
        self.__roi_image = self.__original_image[y:y + h, x:x + w]
        self.__debug_image = self.__roi_image.copy()
        self.__red_lights = []
        self.__blue_lights = []

    def _separate_color_channel(self, color: ArmorColor) -> np.ndarray:
        """分离颜色通道（用于灯条检测，不提前增强）"""
        channels = cv2.split(self.__roi_image)
        if color == ArmorColor.RED:
            return cv2.subtract(channels[2], channels[0])  # R-B
        else:
            return cv2.subtract(channels[0], channels[2])  # B-R

    def _preprocess_image(self, gray_img: np.ndarray, color: ArmorColor) -> np.ndarray:
        """预处理图像（用于灯条检测）"""
        gray_img = cv2.GaussianBlur(gray_img, (3, 3), 0)
        _, bin_img = cv2.threshold(
            gray_img,
            self.__detect_param.brightness_threshold,
            255,
            cv2.THRESH_BINARY
        )

        close_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3,3))
        open_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))

        bin_img = cv2.morphologyEx(bin_img, cv2.MORPH_CLOSE, close_kernel, iterations=1)
        bin_img = cv2.morphologyEx(bin_img, cv2.MORPH_OPEN, open_kernel, iterations=1)
        bin_img = cv2.dilate(bin_img, close_kernel, iterations=1)
        bin_img = cv2.erode(bin_img, close_kernel, iterations=0 if color == ArmorColor.RED else 1)
        return bin_img

    def _filter_light_contours(self, bin_img: np.ndarray, color: ArmorColor) -> List[LightDescriptor]:
        """筛选有效灯条（仅几何特征）"""
        light_list = []
        contours, _ = cv2.findContours(bin_img.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(self.__debug_image, contours, -1, (0, 255, 0), 1)

        for contour in contours:
            contour_area = cv2.contourArea(contour)
            if contour_area < self.__detect_param.light_min_area:
                continue

            if len(contour) < 8:
                continue

            light_rot_rect = cv2.fitEllipse(contour)
            rot_rect_list = [list(light_rot_rect[0]), list(light_rot_rect[1]), light_rot_rect[2]]
            self._adjust_rotated_rect(rot_rect_list)

            width, height = rot_rect_list[1]
            if width / height > self.__detect_param.light_max_ratio:
                continue

            if contour_area / (width * height) < self.__detect_param.light_min_solidity:
                continue

            rot_rect_list[1] = (
                width * self.__detect_param.light_extend_ratio,
                height * self.__detect_param.light_extend_ratio
            )
            adjusted_rect = (tuple(rot_rect_list[0]), tuple(rot_rect_list[1]), rot_rect_list[2])
            light_list.append(LightDescriptor(adjusted_rect))

        if color == ArmorColor.RED:
            self.__red_lights.extend(light_list)
        else:
            self.__blue_lights.extend(light_list)
        return light_list

    def _match_armors_from_lights(self, light_list: List[LightDescriptor], color: ArmorColor) -> List[ArmorDescriptor]:
        """仅通过灯条几何特征生成候选装甲板（不验证数字）"""
        candidate_armors = []  # 候选装甲板（未验证数字）
        if not light_list:
            return candidate_armors

        light_list.sort(key=lambda x: x.center[0])
        is_matched = [False] * len(light_list)

        for left_idx in range(len(light_list)):
            if is_matched[left_idx]:
                continue
            left_light = light_list[left_idx]

            for right_idx in range(left_idx + 1, len(light_list)):
                if is_matched[right_idx]:
                    continue
                right_light = light_list[right_idx]

                # 灯条几何校验
                angle_diff = abs(left_light.angle - right_light.angle)
                if angle_diff > self.__detect_param.light_max_angle_diff:
                    continue

                max_len = max(left_light.length, right_light.length)
                len_diff_ratio = abs(left_light.length - right_light.length) / max_len
                if len_diff_ratio > self.__detect_param.light_max_height_diff_ratio:
                    continue

                center_dist = math.hypot(
                    left_light.center[0] - right_light.center[0],
                    left_light.center[1] - right_light.center[1]
                )
                mean_len = (left_light.length + right_light.length) / 2
                y_diff_ratio = abs(left_light.center[1] - right_light.center[1]) / mean_len
                x_diff_ratio = abs(left_light.center[0] - right_light.center[0]) / mean_len
                armor_aspect_ratio = center_dist / mean_len

                if (y_diff_ratio > self.__detect_param.light_max_y_diff_ratio or
                        x_diff_ratio < self.__detect_param.light_min_x_diff_ratio or
                        armor_aspect_ratio < self.__detect_param.armor_min_aspect_ratio or
                        armor_aspect_ratio > self.__detect_param.armor_max_aspect_ratio):
                    continue

                # 确定装甲板大小
                armor_size = ArmorSize.BIG if armor_aspect_ratio > self.__detect_param.armor_big_ratio else ArmorSize.SMALL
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
                is_matched[left_idx] = True
                is_matched[right_idx] = True
                break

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
        #cv2.imshow('binary_channel', binary_channel)

        # 4. 重构为BGR图像（方便显示）
        b, g, r = cv2.split(enhanced_roi)
        if armor.color == ArmorColor.RED:
            enhanced_roi = cv2.merge([np.zeros_like(b), np.zeros_like(g), binary_channel])
        else:
            enhanced_roi = cv2.merge([binary_channel, np.zeros_like(g), np.zeros_like(r)])

        # 显示处理后的图像
        window_name = "Gamma Corrected Armor"
        if not hasattr(self, "_gamma_window_created"):
            cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(window_name, 480, 320)
            setattr(self, "_gamma_window_created", True)
        cv2.imshow(window_name, enhanced_roi)
        cv2.waitKey(1)

        # 5. 通道相减得到灰度图
        channels = cv2.split(enhanced_roi)
        if armor.color == ArmorColor.RED:
            enhanced_gray = cv2.subtract(channels[2], channels[0])  # R-B
        else:
            enhanced_gray = cv2.subtract(channels[0], channels[2])  # B-R

        # --------------------------
        # 新增：去噪处理（关键步骤）
        # --------------------------
        # 方法1：中值滤波（推荐，适合去除椒盐噪点，保留边缘）
        enhanced_gray = cv2.medianBlur(enhanced_gray, ksize=5)  # 3x3核（可改为5x5增强去噪，但可能模糊细节）

        # 方法2：高斯模糊（适合去除高频噪声，轻微模糊边缘）
        # enhanced_gray = cv2.GaussianBlur(enhanced_gray, ksize=(3, 3), sigmaX=1)  # 3x3核，sigma=1


        cv2.waitKey(1)

        return enhanced_gray

    def _adjust_rotated_rect(self, rot_rect: List[Any]):
        angle = rot_rect[2]
        width, height = rot_rect[1]

        while angle >= 90.0:
            angle -= 180.0
        while angle < -90.0:
            angle += 180.0

        if angle >= 45.0:
            rot_rect[1] = (height, width)
            angle -= 90.0
        elif angle < -45.0:
            rot_rect[1] = (height, width)
            angle += 90.0

        rot_rect[2] = angle

    def _draw_lights(self, light_list: List[LightDescriptor], color: ArmorColor):
        draw_color = (0, 0, 255) if color == ArmorColor.RED else (255, 0, 0)
        for light in light_list:
            rot_rect = light.get_rotated_rect()
            points = cv2.boxPoints(rot_rect).astype(np.int32).reshape((-1, 1, 2))
            cv2.polylines(self.__debug_image, [points], True, draw_color, 2, lineType=cv2.LINE_AA)

    def _draw_armors(self, armors: List[ArmorDescriptor]):
        for armor in armors:
            draw_color = (0, 0, 255) if armor.color == ArmorColor.RED else (255, 0, 0)
            points = np.array(armor.vertex, np.int32).reshape((-1, 1, 2))
            cv2.polylines(self.__debug_image, [points], True, draw_color, 2, lineType=cv2.LINE_AA)

    def detect_by_color(self, color: ArmorColor) -> List[ArmorDescriptor]:
        """按颜色检测装甲板：候选生成→局部增强→数字验证"""
        # 1. 检测灯条并生成候选装甲板（仅几何特征）
        gray_img = self._separate_color_channel(color)  # 原始颜色通道（不增强）
        bin_img = self._preprocess_image(gray_img, color)
        light_list = self._filter_light_contours(bin_img, color)
        self._draw_lights(light_list, color)
        candidate_armors = self._match_armors_from_lights(light_list, color)  # 候选装甲板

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

        mask_window_name = f"Mask - {'Red' if color == ArmorColor.RED else 'Blue'}"
        cv2.namedWindow(mask_window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(mask_window_name, 320, 240)
        cv2.imshow(mask_window_name, bin_img)
        cv2.waitKey(1)

        return valid_armors

    def match_tracks(self, curr_armors: List[ArmorDescriptor]) -> List[ArmorDescriptor]:
        self.__trackers = [t for t in self.__trackers if t.missed_count <= MAX_TRACK_AGE]

        if not self.__trackers or not curr_armors:
            for armor in curr_armors:
                armor.track_id = self.__next_track_id
                self.__trackers.append(ArmorTrack(armor, self.__next_track_id))
                self.__next_track_id += 1
            return curr_armors

        cost_matrix = []
        for tracker in self.__trackers:
            cost_row = []
            for armor in curr_armors:
                if tracker.enemy_num != armor.enemy_num:
                    cost_row.append(1000.0)
                    continue

                if tracker.color != armor.color:
                    cost_row.append(1000.0)
                    continue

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

                iou = ToolUtils.calculate_iou(armor, last_armor)
                iou_score = min(iou / IOU_THRESHOLD, 1.0) if iou > IOU_THRESHOLD else 0.0
                mahal_dist = ToolUtils.calculate_mahalanobis(tracker, armor)
                mahal_score = 1 - min(mahal_dist / MAHAL_THRESHOLD, 1.0)
                sa_score = ToolUtils.score_size_angle(tracker, armor)
                lp_score = ToolUtils.score_light_pair(tracker, armor)

                total_score = 0.3 * iou_score + 0.25 * mahal_score + 0.25 * sa_score + 0.2 * lp_score
                cost_row.append(1 - total_score)
            cost_matrix.append(cost_row)

        cost_np = np.array(cost_matrix)
        tracker_indices, armor_indices = linear_sum_assignment(cost_np)

        matched_armor_ids = set()
        for t_idx, a_idx in zip(tracker_indices, armor_indices):
            if cost_np[t_idx, a_idx] < 1.0:
                tracker = self.__trackers[t_idx]
                armor = curr_armors[a_idx]
                armor.track_id = tracker.track_id
                tracker.update(armor)
                matched_armor_ids.add(a_idx)
            else:
                self.__trackers[t_idx].missed_count += 1

        for idx, armor in enumerate(curr_armors):
            if idx not in matched_armor_ids:
                armor.track_id = self.__next_track_id
                self.__trackers.append(ArmorTrack(armor, self.__next_track_id))
                self.__next_track_id += 1

        matched_track_ids = {a.track_id for a in curr_armors}
        for tracker in self.__trackers:
            if tracker.track_id not in matched_track_ids:
                tracker.missed_count += 1

        self._draw_armors(curr_armors)
        return curr_armors


class FrameSource:
    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.release()

    def get_frame(self) -> Optional[np.ndarray]:
        raise NotImplementedError

    def release(self):
        pass


class CameraFrameSource(FrameSource):
    def __init__(self, frame_queue: queue.Queue):
        self.frame_queue = frame_queue
        self.camera = CameraCapture(frame_queue)

    def __enter__(self):
        self.camera.__enter__()
        return self

    def get_frame(self) -> Optional[np.ndarray]:
        try:
            return self.frame_queue.get(block=False)
        except queue.Empty:
            time.sleep(0.001)
            return None

    def release(self):
        self.camera.__exit__(None, None, None)


class VideoFrameSource(FrameSource):
    def __init__(self, video_path: str):
        self.cap = cv2.VideoCapture(video_path)
        if not self.cap.isOpened():
            raise FileNotFoundError(f"无法打开视频文件: {video_path}")

    def get_frame(self) -> Optional[np.ndarray]:
        ret, frame = self.cap.read()
        if ret:
            return cv2.resize(frame, (480, 320), interpolation=cv2.INTER_LINEAR)
        return None

    def release(self):
        self.cap.release()


class ImageFrameSource(FrameSource):
    def __init__(self, image_path: str):
        self.image = cv2.imread(image_path)
        if self.image is None:
            raise FileNotFoundError(f"无法打开图片文件: {image_path}")
        self.image = cv2.resize(self.image, (480, 320), interpolation=cv2.INTER_LINEAR)

    def get_frame(self) -> Optional[np.ndarray]:
        return self.image.copy()

    def release(self):
        pass


if __name__ == "__main__":
    import connectok  # 假设该模块存在

    # 模板文件夹路径（根据实际修改）
    SMALL_TEMPLATE_DIR = r"xyg\go_big"  # 小装甲数字模板（1-8）
    BIG_TEMPLATE_DIR = r"xyg\Template_b"    # 大装甲数字模板（11-18）

    # 输入方式设置
    DEFAULT_SOURCE = 1  # 1:摄像头 2:视频 3:图片
    DEFAULT_VIDEO_PATH = r".vidoe_material\red_and_blue.mp4"  # 视频文件绝对路径
    DEFAULT_IMAGE_PATH = r".vidoe_material\test.jpg"  # 图片文件绝对路径

    frame_queue = queue.Queue(maxsize=FRAME_QUEUE_MAXSIZE)
    armor_detector = ArmorDetector(
        small_template_dir=SMALL_TEMPLATE_DIR,
        big_template_dir=BIG_TEMPLATE_DIR
    )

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

    # 串口初始化
    SERIAL_PORT = "COM15"
    BAUD_RATE = 115200
    serial_ok = connectok.init_serial(SERIAL_PORT, BAUD_RATE)
    if not serial_ok:
        print("[警告] 串口初始化失败")

    current_selected_idx = 0
    SCREEN_CENTER_X = 240
    SCREEN_CENTER_Y = 160

    # FPS计算
    last_time = time.time()
    fps = 0.0
    fps_alpha = 0.3

    try:
        with frame_source:
            print("按 'q' 退出，'a/d' 切换装甲板")
            while True:
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break

                frame = frame_source.get_frame()
                if frame is None:
                    if DEFAULT_SOURCE == 2:
                        print("视频结束")
                        break
                    time.sleep(0.001)
                    continue

                # FPS计算
                current_time = time.time()
                delta_time = current_time - last_time
                last_time = current_time
                current_fps = 1.0 / delta_time if delta_time > 0 else 0.0
                fps = fps_alpha * current_fps + (1 - fps_alpha) * fps

                # 检测流程
                armor_detector.load_image(frame)
                has_armor = armor_detector.detect_all_colors()
                current_armors = armor_detector.all_armors if has_armor else []
                current_armors = armor_detector.match_tracks(current_armors)

                # 切换选中装甲板
                if (key == ord('a') or key == ord('d')) and current_armors:
                    current_selected_idx = (current_selected_idx - 1) % len(current_armors) if key == ord('a') else (current_selected_idx + 1) % len(current_armors)

                # 统计信息
                current_red_armor = sum(1 for a in current_armors if a.color == ArmorColor.RED)
                current_blue_armor = sum(1 for a in current_armors if a.color == ArmorColor.BLUE)
                current_red_light = armor_detector.red_lights_count
                current_blue_light = armor_detector.blue_lights_count

                # 显示调试图像
                debug_img = armor_detector.debug_image
                if debug_img is not None:
                    x, y, w, h = armor_detector._ArmorDetector__roi
                    frame[y:y + h, x:x + w] = debug_img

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
                    if math.isnan(armor.center[0]) or math.isnan(armor.center[1]):
                        continue

                    raw_center_x = int(armor.center[0] + x_roi)
                    raw_center_y = int(armor.center[1] + y_roi)
                    cv2.circle(frame, (raw_center_x, raw_center_y), 1, (0, 255, 255), -1)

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

                    if current_armors.index(armor) == current_selected_idx:
                        selected_dx = raw_center_x - SCREEN_CENTER_X
                        selected_dy = raw_center_y - SCREEN_CENTER_Y
                        if serial_ok:
                            connectok.send_aim_data(dx=selected_dx, dy=selected_dy)

                # 绘制选中装甲板瞄准星
                if current_armors:
                    selected_armor = current_armors[current_selected_idx % len(current_armors)]
                    roi_center_x = (selected_armor.light_centers[0][0] + selected_armor.light_centers[1][0]) / 2
                    roi_center_y = (selected_armor.light_centers[0][1] + selected_armor.light_centers[1][1]) / 2
                    raw_center_x = int(roi_center_x + x_roi)
                    raw_center_y = int(roi_center_y + y_roi)
                    line_len = 10
                    cv2.line(frame, (raw_center_x - line_len, raw_center_y), (raw_center_x + line_len, raw_center_y), (0,255,0), 2)
                    cv2.line(frame, (raw_center_x, raw_center_y - line_len), (raw_center_x, raw_center_y + line_len), (0,255,0), 2)
                    cv2.circle(frame, (raw_center_x, raw_center_y), 5, (0,255,255), -1)

                cv2.imshow(main_window_name, frame)

    except Exception as e:
        print(f"程序异常：{str(e)}")
    finally:
        connectok.close_serial()
        cv2.destroyAllWindows()
        print("资源已释放")