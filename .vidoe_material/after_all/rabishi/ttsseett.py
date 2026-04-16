import cv2
import numpy as np
import math
from typing import List, Tuple, Any, Optional
import time
from scipy.optimize import linear_sum_assignment
import mvsdk
import platform
import threading
import queue
from enum import Enum


class ArmorColor(Enum):
    BLUE = 0
    RED = 1


class ArmorSize(Enum):
    UNKNOWN = -1
    SMALL = 0
    BIG = 1


IOU_THRESHOLD = 0.1
MAHAL_THRESHOLD = 50.0
SIZE_CHANGE_THRESHOLD = 0.2
ANGLE_DIFF_THRESHOLD = 10.0
MAX_TRACK_AGE = 5
FRAME_QUEUE_MAXSIZE = 20
ROI_OFFSET = 0


class ToolUtils:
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
        self.brightness_threshold: int = 50
        self.light_extend_ratio: float = 0.98
        self.light_min_area: float = 10
        self.light_max_ratio: float = 0.8
        self.light_min_solidity: float = 0.5
        self.light_max_angle_diff: int = 15
        self.light_max_height_diff_ratio: float = 0.8
        self.light_max_y_diff_ratio: float = 0.5
        self.light_min_x_diff_ratio: float = 1.0

        self.armor_big_ratio: float = 3.2
        self.armor_small_ratio: float = 2.0
        self.armor_min_aspect_ratio: float = 1.0
        self.armor_max_aspect_ratio: float = 5.0
        self.area_normalized_base: float = 1000.0


class ArmorDescriptor:
    def __init__(self):
        self.light_pairs: List[Optional[Tuple[Tuple[float, float], Tuple[float, float], float]]] = [None, None]
        self.size_score: float = 0.0
        self.rotation_score: float = 0.0
        self.vertex: List[Tuple[float, float]] = [(0.0, 0.0)] * 4
        self.front_img: Optional[np.ndarray] = None
        self.size: ArmorSize = ArmorSize.UNKNOWN
        self.color: Optional[ArmorColor] = None
        self.temp_id: str = ""
        self.center: Tuple[float, float] = (0.0, 0.0)
        self.dimension: Tuple[float, float] = (0.0, 0.0)
        self.angle: float = 0.0
        self.light_centers: List[Tuple[float, float]] = [(0.0, 0.0), (0.0, 0.0)]
        self.track_id: int = -1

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

        self.get_front_img(gray_img)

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
        tl, tr, br, bl = self.vertex
        if self.size == ArmorSize.BIG:
            width, height = 92, 50
        else:
            width, height = 50, 50

        src = np.float32([tl, tr, br, bl])
        dst = np.float32([[0, 0], [width, 0], [width, height], [0, height]])
        persp_mat = cv2.getPerspectiveTransform(src, dst)
        self.front_img = cv2.warpPerspective(gray_img, persp_mat, (width, height))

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


class TemplateParam:
    def __init__(self):
        self.template_dir = r"C:\xyg\images"  # 数字模板文件夹路径
        self.match_threshold = 0.5  # 模板匹配阈值（0~1，越高越严格）
        self.template_size_small = (20, 30)  # 小装甲板数字模板尺寸
        self.template_size_big = (30, 40)    # 大装甲板数字模板尺寸


class ArmorDetector:
    def __init__(self):
        self.__original_image: Optional[np.ndarray] = None
        self.__roi: Tuple[int, int, int, int] = (0, 0, 0, 0)
        self.__roi_image: Optional[np.ndarray] = None
        self.__debug_image: Optional[np.ndarray] = None

        self.__detect_param: ArmorParam = ArmorParam()
        self.__all_armors: List[ArmorDescriptor] = []
        # 新增：红蓝光条列表（独立存储）
        self.__red_lights: List[LightDescriptor] = []
        self.__blue_lights: List[LightDescriptor] = []

        self.__debug: bool = False  # 新增：定义调试模式开关（默认关闭）
        self.__template_param = TemplateParam()
        self.__number_templates = self._load_number_templates()  # 加载数字模板

        self.__trackers: List[ArmorTrack] = []
        self.__next_track_id: int = 0

    def _load_number_templates(self) -> List[np.ndarray]:
        """加载数字模板（假设模板为二值图，黑底白字）"""
        import os
        templates = []
        if not os.path.exists(self.__template_param.template_dir):
            raise FileNotFoundError(f"数字模板文件夹不存在：{self.__template_param.template_dir}")

        # 遍历文件夹中所有图片作为模板（建议命名为0.png, 1.png...9.png）
        for filename in os.listdir(self.__template_param.template_dir):
            if filename.endswith(('.png', '.jpg')):
                path = os.path.join(self.__template_param.template_dir, filename)
                template = cv2.imread(path, cv2.IMREAD_GRAYSCALE)  # 灰度读取
                if template is None:
                    print(f"警告：无法加载模板 {filename}")
                    continue
                # 二值化模板（确保与装甲板图像格式一致）
                _, template = cv2.threshold(template, 127, 255, cv2.THRESH_BINARY)
                templates.append(template)
        if not templates:
            raise RuntimeError("未加载到任何数字模板，请检查模板文件夹")
        print(f"成功加载 {len(templates)} 个数字模板")
        return templates

    def _match_number_template(self, armor: ArmorDescriptor) -> bool:
        """
        在装甲板正视图中匹配数字模板
        返回：True（包含数字）/ False（不包含数字）
        """
        if armor.front_img is None:
            return False  # 没有正视图，直接过滤

        # 1. 预处理装甲板正视图（转为二值图，突出数字）
        gray = armor.front_img
        _, binary = cv2.threshold(gray, 50, 255, cv2.THRESH_BINARY_INV)  # 反相二值化（假设数字为白色）

        # 2. 根据装甲板尺寸调整模板大小
        target_size = (
            self.__template_param.template_size_big
            if armor.size == ArmorSize.BIG
            else self.__template_param.template_size_small
        )

        # 3. 遍历所有数字模板进行匹配
        max_match_val = 0.0
        for template in self.__number_templates:
            # 缩放模板到目标尺寸
            resized_template = cv2.resize(template, target_size, interpolation=cv2.INTER_AREA)
            # 执行模板匹配（TM_CCOEFF_NORMED适合二值图匹配）
            result = cv2.matchTemplate(binary, resized_template, cv2.TM_CCOEFF_NORMED)
            # 记录最大匹配值
            current_max = np.max(result)
            if current_max > max_match_val:
                max_match_val = current_max
                # 提前退出（如果已找到满足阈值的匹配）
                if max_match_val >= self.__template_param.match_threshold:
                    break

        # 调试：显示装甲板正视图与匹配结果
        if self.__debug:  # 可在ArmorDetector初始化时添加__debug=True参数
            debug_img = cv2.cvtColor(armor.front_img, cv2.COLOR_GRAY2BGR)
            if max_match_val >= self.__template_param.match_threshold:
                # 绘制最佳匹配位置
                min_val, max_val, min_loc, max_loc = cv2.minMaxLoc(result)
                h, w = resized_template.shape[:2]
                top_left = max_loc
                bottom_right = (top_left[0] + w, top_left[1] + h)
                cv2.rectangle(debug_img, top_left, bottom_right, (0, 255, 0), 2)
                cv2.putText(
                    debug_img, f"Match: {max_val:.2f}", (10, 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1
                )
            else:
                cv2.putText(
                    debug_img, f"No Match ({max_match_val:.2f})", (10, 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1
                )
            cv2.imshow(f"Armor {armor.temp_id} Template Match", debug_img)
            cv2.waitKey(1)

        # 4. 匹配值超过阈值则认为包含数字
        return max_match_val >= self.__template_param.match_threshold

    @property
    def all_armors(self) -> List[ArmorDescriptor]:
        return self.__all_armors.copy()

    # 新增：红蓝光条数量获取接口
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
        # 每次加载图像重置灯条列表
        self.__red_lights = []
        self.__blue_lights = []

    def _separate_color_channel(self, color: ArmorColor) -> np.ndarray:
        channels = cv2.split(self.__roi_image)
        if color == ArmorColor.RED:
            return cv2.subtract(channels[2], channels[0])
        else:
            return cv2.subtract(channels[0], channels[2])

    def _preprocess_image(self, gray_img: np.ndarray, color: ArmorColor) -> np.ndarray:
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
        bin_img = cv2.erode(bin_img, close_kernel, iterations=2 if color == ArmorColor.RED else 1)

        return bin_img

    # 新增：按颜色分类存储灯条
    def _filter_light_contours(self, bin_img: np.ndarray, color: ArmorColor) -> List[LightDescriptor]:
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

        # 按颜色添加到对应列表
        if color == ArmorColor.RED:
            self.__red_lights.extend(light_list)
        else:
            self.__blue_lights.extend(light_list)
        return light_list

    def _match_armors_from_lights(self, light_list: List[LightDescriptor], color: ArmorColor) -> List[ArmorDescriptor]:
        armors = []
        if not light_list:
            return armors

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

                if armor_aspect_ratio > self.__detect_param.armor_big_ratio:
                    armor_size = ArmorSize.BIG
                else:
                    armor_size = ArmorSize.SMALL

                ratio_offset = max(
                    self.__detect_param.armor_big_ratio - armor_aspect_ratio, 0
                ) if armor_size == ArmorSize.BIG else max(
                    self.__detect_param.armor_small_ratio - armor_aspect_ratio, 0
                )
                rotation_score = -(ratio_offset **2 + y_diff_ratio** 2)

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

                # 新增：模板匹配校验（不包含数字则跳过该装甲板）
                if not self._match_number_template(armor):
                    continue  # 过滤不包含数字的装甲板

                armors.append(armor)

                is_matched[left_idx] = True
                is_matched[right_idx] = True
                break

        return armors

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
        gray_img = self._separate_color_channel(color)
        bin_img = self._preprocess_image(gray_img, color)

        # mask_window_name = f"Mask - {'Red' if color == ArmorColor.RED else 'Blue'}"
        # cv2.namedWindow(mask_window_name, cv2.WINDOW_NORMAL)
        # cv2.resizeWindow(mask_window_name, 320, 240)
        # cv2.imshow(mask_window_name, bin_img)
        # cv2.waitKey(1)

        # 按颜色过滤并存储灯条
        light_list = self._filter_light_contours(bin_img, color)
        self._draw_lights(light_list, color)

        armors = self._match_armors_from_lights(light_list, color)
        return armors

    def detect_all_colors(self) -> bool:
        red_armors = self.detect_by_color(ArmorColor.RED)
        blue_armors = self.detect_by_color(ArmorColor.BLUE)
        self.__all_armors = red_armors + blue_armors
        self._draw_armors([])
        return len(self.__all_armors) > 0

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
    """帧源基类，定义统一接口"""
    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.release()

    def get_frame(self) -> Optional[np.ndarray]:
        """获取一帧图像，返回None表示结束"""
        raise NotImplementedError

    def release(self):
        """释放资源"""
        pass


class CameraFrameSource(FrameSource):
    """摄像头帧源（封装原有摄像头逻辑）"""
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
    """视频流帧源（通过文件路径读取）"""
    def __init__(self, video_path: str):
        self.cap = cv2.VideoCapture(video_path)
        if not self.cap.isOpened():
            raise FileNotFoundError(f"无法打开视频文件: {video_path}")

    def get_frame(self) -> Optional[np.ndarray]:
        ret, frame = self.cap.read()
        if ret:
            # 统一缩放为640x480，与摄像头输出一致
            return cv2.resize(frame, (480, 320), interpolation=cv2.INTER_LINEAR)
        return None  # 视频结束

    def release(self):
        self.cap.release()


class ImageFrameSource(FrameSource):
    """单张图片帧源（循环显示单张图片）"""
    def __init__(self, image_path: str):
        self.image = cv2.imread(image_path)
        if self.image is None:
            raise FileNotFoundError(f"无法打开图片文件: {image_path}")
        # 统一缩放为640x480
        self.image = cv2.resize(self.image, (480, 320), interpolation=cv2.INTER_LINEAR)
        self.is_first = True  # 标记是否首次返回

    def get_frame(self) -> Optional[np.ndarray]:
        # 图片模式下一直返回同一张图，直到用户退出
        return self.image.copy()

    def release(self):
        pass

if __name__ == "__main__":
    import connectok

    # --------------------------
    # 预设输入方式（修改这里切换）
    # 1: 摄像头  2: 视频文件  3: 单张图片
    DEFAULT_SOURCE = 3  # 默认使用摄像头
    # 若使用视频/图片，需填写绝对路径
    DEFAULT_VIDEO_PATH = r"C:\Users\瑞\robomaster\.vidoe_material\red_bluck.mp4"  # 视频文件绝对路径
    DEFAULT_IMAGE_PATH = r"C:\xyg\okok.png"  # 图片文件绝对路径
    # --------------------------

    frame_queue = queue.Queue(maxsize=FRAME_QUEUE_MAXSIZE)
    armor_detector = ArmorDetector()

    main_window_name = "Multi-Armor Detection"
    cv2.namedWindow(main_window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(main_window_name, 480, 320)

    # 根据预设变量初始化帧源
    frame_source: FrameSource
    try:
        if DEFAULT_SOURCE == 1:
            frame_source = CameraFrameSource(frame_queue)
            print("使用预设方式：摄像头")
        elif DEFAULT_SOURCE == 2:
            frame_source = VideoFrameSource(DEFAULT_VIDEO_PATH)
            print(f"使用预设方式：视频文件 ({DEFAULT_VIDEO_PATH})")
        elif DEFAULT_SOURCE == 3:
            frame_source = ImageFrameSource(DEFAULT_IMAGE_PATH)
            print(f"使用预设方式：单张图片 ({DEFAULT_IMAGE_PATH})")
        else:
            raise ValueError("无效的预设方式，默认使用摄像头")
    except Exception as e:
        print(f"预设帧源初始化失败: {e}，自动切换为摄像头")
        frame_source = CameraFrameSource(frame_queue)

    # 串口初始化（保持不变）
    SERIAL_PORT = "COM15"
    BAUD_RATE = 115200
    serial_ok = connectok.init_serial(SERIAL_PORT, BAUD_RATE)
    if not serial_ok:
        print(f"[警告] 串口未初始化成功，瞄准数据无法发送！")

    current_selected_idx = 0
    SCREEN_CENTER_X = 240
    SCREEN_CENTER_Y = 160

    # FPS计时变量（保持不变）
    last_time = time.time()
    fps = 0.0
    fps_alpha = 0.3

    try:
        with frame_source:
            print("开始识别，按 'q' 退出，按 'a/d' 切换选中装甲板...")

            while True:
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    print("收到退出指令，正在清理资源...")
                    break

                # 获取帧（统一接口）
                frame = frame_source.get_frame()
                if frame is None:
                    if DEFAULT_SOURCE == 2:  # 视频结束
                        print("视频播放结束")
                        break
                    time.sleep(0.001)
                    continue

                # 后续处理逻辑与之前完全一致（省略，保持

                # 2. 计算FPS（每帧更新）
                current_time = time.time()
                delta_time = current_time - last_time  # 两帧时间差（秒）
                last_time = current_time  # 更新上一帧时间
                # 平滑处理：新FPS = 平滑系数×当前FPS + (1-平滑系数)×历史FPS
                current_fps = 1.0 / delta_time if delta_time > 0 else 0.0
                fps = fps_alpha * current_fps + (1 - fps_alpha) * fps

                # 检测流程
                armor_detector.load_image(frame)
                has_armor = armor_detector.detect_all_colors()
                current_armors = armor_detector.all_armors if has_armor else []
                current_armors = armor_detector.match_tracks(current_armors)

                # 切换选中装甲板
                if (key == ord('a') or key == ord('d')) and current_armors:
                    if key == ord('a'):
                        current_selected_idx = (current_selected_idx - 1) % len(current_armors)
                    else:
                        current_selected_idx = (current_selected_idx + 1) % len(current_armors)

                # 实时统计数量（装甲板+灯条）
                current_red_armor = sum(1 for a in current_armors if a.color == ArmorColor.RED)
                current_blue_armor = sum(1 for a in current_armors if a.color == ArmorColor.BLUE)
                current_red_light = armor_detector.red_lights_count  # 红灯条数量
                current_blue_light = armor_detector.blue_lights_count  # 蓝灯条数量

                # 左上角实时显示（添加FPS）
                start_x, start_y = 20, 20
                line_height = 15
                font = cv2.FONT_HERSHEY_SIMPLEX
                font_scale = 0.4
                font_thickness = 1
                text_pad = 5
                red_color = (0, 0, 255)
                blue_color = (255, 0, 0)
                white_color = (255, 255, 255)  # FPS用白色
                bg_color = (0, 0, 0)
                bg_alpha = 0.5

                # 3. 文字列表添加FPS（放在第一行）
                text_list = [
                    f"FPS: {fps:.1f}",  # 保留1位小数
                    f"r-t: {current_red_light}",
                    f"b-t: {current_blue_light}",
                    f"r-b: {current_red_armor}",
                    f"b-b: {current_blue_armor}"
                ]
                text_colors = [white_color, red_color, blue_color, red_color, blue_color]  # 对应颜色

                # 绘制装甲板中心与ID（原代码不变）
                x_roi, y_roi, _, _ = armor_detector._ArmorDetector__roi
                selected_aim_id = 0
                selected_dx = 0
                selected_dy = 0

                for armor in current_armors:

                    # 跳过中心坐标无效的装甲板
                    if math.isnan(armor.center[0]) or math.isnan(armor.center[1]):
                        continue

                    # 计算装甲板中心在原始图像中的坐标（加上ROI偏移）
                    raw_center_x = int(armor.center[0] + x_roi)
                    raw_center_y = int(armor.center[1] + y_roi)
                    # 绘制装甲板中心（黄色小点）
                    cv2.circle(frame, (raw_center_x, raw_center_y), 1, (0, 255, 255), -1)

                    if current_armors.index(armor) == current_selected_idx:
                        selected_dx = raw_center_x - SCREEN_CENTER_X
                        selected_dy = raw_center_y - SCREEN_CENTER_Y

                        # 发送串口数据
                        if serial_ok and (current_red_armor != 0 or current_blue_armor != 0):
                            connectok.send_aim_data(dx=selected_dx, dy=selected_dy)

                # 叠加调试图像（原代码不变）
                debug_img = armor_detector.debug_image
                if debug_img is not None:
                    x, y, w, h = armor_detector._ArmorDetector__roi
                    frame[y:y + h, x:x + w] = debug_img

                # 绘制选中装甲板的瞄准星（原代码不变）
                if current_armors:
                    current_selected_idx %= len(current_armors)
                    selected_armor = current_armors[current_selected_idx]
                    roi_center_x = (selected_armor.light_centers[0][0] + selected_armor.light_centers[1][0]) / 2
                    roi_center_y = (selected_armor.light_centers[0][1] + selected_armor.light_centers[1][1]) / 2
                    raw_center_x = int(roi_center_x + x_roi)
                    raw_center_y = int(roi_center_y + y_roi)
                    line_len = 10
                    line_thick = 2
                    cv2.line(frame, (raw_center_x - line_len, raw_center_y), (raw_center_x + line_len, raw_center_y),
                             (0, 255, 0), line_thick)
                    cv2.line(frame, (raw_center_x, raw_center_y - line_len), (raw_center_x, raw_center_y + line_len),
                             (0, 255, 0), line_thick)
                    cv2.circle(frame, (raw_center_x, raw_center_y), 5, (0, 255, 255), -1)

                # 逐行绘制文字（带半透明背景，包含FPS）
                for i, (text, color) in enumerate(zip(text_list, text_colors)):
                    text_y = start_y + i * line_height
                    (text_width, text_height), _ = cv2.getTextSize(text, font, font_scale, font_thickness)
                    bg_x1 = start_x - text_pad
                    bg_y1 = text_y - text_height - text_pad
                    bg_x2 = start_x + text_width + text_pad
                    bg_y2 = text_y + text_pad
                    cv2.putText(
                        frame,
                        text,
                        (start_x, text_y),
                        font,
                        font_scale,
                        color,
                        font_thickness,
                        cv2.LINE_AA
                    )



                cv2.imshow(main_window_name, frame)

    except Exception as e:
        print(f"程序异常：{str(e)}")
    finally:
        connectok.close_serial()
        cv2.destroyAllWindows()
        print("所有资源已释放")