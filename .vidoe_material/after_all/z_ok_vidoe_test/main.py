# 导入必要的第三方库（新增connect模块导入）
import cv2
import numpy as np
import math
from typing import List, Tuple, Any
from collections import Counter
import time
from scipy.optimize import linear_sum_assignment
import connect  # 导入自定义的connect串口模块


# ---------------------- 核心常量定义（新增屏幕中心和发送间隔） ----------------------
RED = 1
BLUE = 0
BIG_ARMOR = 1
SMALL_ARMOR = 0
UNKNOWN_ARMOR = -1
IOU_THRESHOLD = 0.1
MAHAL_THRESHOLD = 50.0
SIZE_CHANGE_THRESHOLD = 0.2
ANGLE_DIFF_THRESHOLD = 10.0
MAX_TRACK_AGE = 8
# 新增：屏幕中心（与窗口大小850x500匹配）
SCREEN_CENTER_X = 425.0
SCREEN_CENTER_Y = 250.0
# 新增：串口发送间隔（每10帧发送1次，避免刷屏）
SEND_INTERVAL = 10


# ---------------------- 以下为原有类定义（LightDescriptor/ArmorParam等），完全保留 ----------------------
class LightDescriptor:
    def __init__(self, light: Tuple[Tuple[float, float], Tuple[float, float], float]):
        self.width = light[1][0]
        self.length = light[1][1]
        self.center = light[0]
        self.angle = light[2]
        self.area = self.width * self.length

    def rec(self) -> Tuple[Tuple[float, float], Tuple[float, float], float]:
        return (self.center, (self.width, self.length), self.angle)


class ArmorParam:
    def __init__(self):
        self.brightness_threshold = 90
        self.light_color_detect_extend_ratio = 1.0
        self.light_min_area = 100.0
        self.light_max_ratio = 0.8
        self.light_contour_min_solidity = 0.5
        self.light_max_angle_diff_ = 7.0
        self.light_max_height_diff_ratio_ = 1
        self.light_max_y_diff_ratio_ = 1
        self.light_min_x_diff_ratio_ = 1.5
        self.armor_big_armor_ratio = 3.2
        self.armor_small_armor_ratio = 2.0
        self.armor_min_aspect_ratio_ = 2.0
        self.armor_max_aspect_ratio_ = 2.9
        self.area_normalized_base = 1000.0


class ArmorDescriptor:
    def __init__(self):
        self.lightPairs = [None, None]
        self.sizeScore = 0.0
        self.rotationScore = 0.0
        self.vertex = [(0.0, 0.0)] * 4
        self.frontImg = None
        self.type = UNKNOWN_ARMOR
        self.color = -1
        self.id = ""
        self.center = (0.0, 0.0)
        self.size = (0.0, 0.0)
        self.angle = 0.0
        self.light_centers = [(0.0, 0.0), (0.0, 0.0)]
        self.track_id = -1

    def initialize(self, l_light: LightDescriptor, r_light: LightDescriptor, armor_type: int,
                   gray_img: np.ndarray, rotation_score: float, param: ArmorParam, color: int):
        self.lightPairs[0] = l_light.rec()
        self.lightPairs[1] = r_light.rec()
        ex_l_size = (int(self.lightPairs[0][1][0]), int(self.lightPairs[0][1][1]) * 2)
        ex_r_size = (int(self.lightPairs[1][1][0]), int(self.lightPairs[1][1][1]) * 2)
        ex_l_light = (self.lightPairs[0][0], ex_l_size, self.lightPairs[0][2])
        ex_r_light = (self.lightPairs[1][0], ex_r_size, self.lightPairs[1][2])
        pts_l = self.get_rotated_rect_points(ex_l_light)
        pts_r = self.get_rotated_rect_points(ex_r_light)
        self.vertex = [pts_l[2], pts_r[1], pts_r[0], pts_l[3]]
        self.type = armor_type
        self.rotationScore = rotation_score
        self.color = color
        self.get_front_img(gray_img)
        armor_area = cv2.contourArea(np.array(self.vertex))
        normalized_area = armor_area / param.area_normalized_base
        self.sizeScore = math.exp(normalized_area)
        self.center = (np.mean([v[0] for v in self.vertex]), np.mean([v[1] for v in self.vertex]))
        self.size = (np.linalg.norm(np.array(self.vertex[0]) - np.array(self.vertex[1])),
                     np.linalg.norm(np.array(self.vertex[1]) - np.array(self.vertex[2])))
        self.angle = (self.lightPairs[0][2] + self.lightPairs[1][2]) / 2
        self.light_centers = [self.lightPairs[0][0], self.lightPairs[1][0]]
        self.id = f"{color}_{int(self.center[0])}_{int(self.center[1])}"

    @staticmethod
    def get_rotated_rect_points(rot_rect: Tuple[Tuple[float, float], Tuple[float, float], float]) -> List[Tuple[float, float]]:
        box = cv2.boxPoints(rot_rect)
        return [(p[0], p[1]) for p in box]

    def get_front_img(self, gray_img: np.ndarray):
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
        self.rotationScore = 0
        self.sizeScore = 0
        self.vertex = [(0.0, 0.0)] * 4
        self.type = UNKNOWN_ARMOR
        self.color = -1
        self.track_id = -1


class ArmorTrack:
    def __init__(self, armor: ArmorDescriptor, track_id: int):
        self.track_id = track_id
        self.color = armor.color
        self.age = 0
        self.missed_count = 0
        self.features = [np.array([armor.center[0], armor.center[1],
                                   armor.size[0], armor.size[1],
                                   armor.angle])]
        self.cov_matrix = None
        self.update_cov_matrix()

    def update(self, armor: ArmorDescriptor):
        self.age += 1
        self.missed_count = 0
        new_feature = np.array([armor.center[0], armor.center[1],
                                armor.size[0], armor.size[1],
                                armor.angle])
        self.features.append(new_feature)
        if len(self.features) > 10:
            self.features.pop(0)
        self.update_cov_matrix()

    def update_cov_matrix(self):
        if len(self.features) >= 3:
            self.cov_matrix = np.cov(np.array(self.features).T)
        else:
            self.cov_matrix = np.eye(5) * 100

    def predict_feature(self):
        if len(self.features) < 2:
            return self.features[-1]
        delta = self.features[-1] - self.features[-2]
        return self.features[-1] + delta


def calculate_iou(armor1: ArmorDescriptor, armor2: ArmorDescriptor) -> float:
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


def calculate_mahalanobis(track: ArmorTrack, armor: ArmorDescriptor) -> float:
    pred_feature = track.predict_feature()
    curr_feature = np.array([armor.center[0], armor.center[1],
                             armor.size[0], armor.size[1],
                             armor.angle])
    diff = curr_feature - pred_feature
    cov = track.cov_matrix
    cov += np.eye(5) * 1e-6
    try:
        inv_cov = np.linalg.inv(cov)
    except np.linalg.LinAlgError:
        inv_cov = np.eye(5)
    mahal_dist = np.sqrt(np.dot(np.dot(diff.T, inv_cov), diff))
    return mahal_dist


def score_size_angle(track: ArmorTrack, armor: ArmorDescriptor) -> float:
    last_feature = track.features[-1]
    last_size = (last_feature[2], last_feature[3])
    last_angle = last_feature[4]
    w_ratio = abs(armor.size[0] - last_size[0]) / last_size[0]
    h_ratio = abs(armor.size[1] - last_size[1]) / last_size[1]
    size_score = 1 - min(max(w_ratio, h_ratio) / SIZE_CHANGE_THRESHOLD, 1.0)
    angle_diff = abs(armor.angle - last_angle)
    angle_score = 1 - min(angle_diff / ANGLE_DIFF_THRESHOLD, 1.0)
    return (size_score + angle_score) / 2


def score_light_pair(track: ArmorTrack, armor: ArmorDescriptor) -> float:
    last_feature = track.features[-1]
    armor_center_last = (last_feature[0], last_feature[1])
    curr_l_offset = (armor.light_centers[0][0] - armor.center[0],
                     armor.light_centers[0][1] - armor.center[1])
    curr_r_offset = (armor.light_centers[1][0] - armor.center[0],
                     armor.light_centers[1][1] - armor.center[1])
    last_l_center = (armor_center_last[0] + curr_l_offset[0],
                     armor_center_last[1] + curr_l_offset[1])
    last_r_center = (armor_center_last[0] + curr_r_offset[0],
                     armor_center_last[1] + curr_r_offset[1])
    if not (armor.light_centers[0][0] < armor.light_centers[1][0] and
            last_l_center[0] < last_r_center[0]):
        return 0.0
    dist_l = np.hypot(armor.light_centers[0][0] - last_l_center[0],
                      armor.light_centers[0][1] - last_l_center[1])
    dist_r = np.hypot(armor.light_centers[1][0] - last_r_center[0],
                      armor.light_centers[1][1] - last_r_center[1])
    dist_cross = np.hypot(armor.light_centers[0][0] - last_r_center[0],
                          armor.light_centers[0][1] - last_r_center[1])
    if dist_l + dist_r >= dist_cross * 2:
        return 0.0
    return 1 - (dist_l + dist_r) / (dist_cross * 2)


class ArmorDetector:
    def __init__(self):
        self._src_img = None
        self._roi = None
        self._roi_img = None
        self._debug_img = None
        self._param = ArmorParam()
        self._all_armors = []
        self.tracks = []
        self.next_track_id = 0

    def load_img(self, img: np.ndarray):
        self._src_img = img.copy()
        height, width = self._src_img.shape[:2]
        self._roi = (50, 50, width - 100, height - 100)
        x, y, w, h = self._roi
        self._roi_img = self._src_img[y:y+h, x:x+w].copy()
        self._debug_img = self._roi_img.copy()

    def separate_color_by_type(self, color: int) -> np.ndarray:
        channels = cv2.split(self._roi_img)
        if color == RED:
            return cv2.subtract(channels[2], channels[0])
        else:
            return cv2.subtract(channels[0], channels[2])

    def preprocess(self, gray_img: np.ndarray, color: int) -> np.ndarray:
        gray_img = cv2.GaussianBlur(gray_img, (5, 5), 0)
        _, bin_img = cv2.threshold(gray_img, self._param.brightness_threshold, 255, cv2.THRESH_BINARY)
        if color == RED:
            close_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 5))
            bin_bright_img = cv2.morphologyEx(bin_img, cv2.MORPH_CLOSE, close_kernel, iterations=10)
            open_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 4))
            bin_bright_img = cv2.morphologyEx(bin_bright_img, cv2.MORPH_OPEN, open_kernel, iterations=1)
            bin_bright_img = cv2.dilate(bin_bright_img, close_kernel, iterations=2)
            bin_bright_img = cv2.erode(bin_bright_img, close_kernel, iterations=5)
        else:
            close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
            bin_bright_img = cv2.morphologyEx(bin_img, cv2.MORPH_CLOSE, close_kernel, iterations=5)
            open_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
            bin_bright_img = cv2.morphologyEx(bin_bright_img, cv2.MORPH_OPEN, open_kernel, iterations=1)
            bin_bright_img = cv2.erode(bin_bright_img, close_kernel, iterations=1)
        return bin_bright_img

    def filter_contours(self, bin_img: np.ndarray) -> List[LightDescriptor]:
        light_infos = []
        contours, _ = cv2.findContours(bin_img.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(self._debug_img, contours, -1, (0, 255, 0), 1)
        for contour in contours:
            contour_area = cv2.contourArea(contour)
            if contour_area < self._param.light_min_area:
                continue
            if len(contour) < 5:
                continue
            light_rot_rect = cv2.fitEllipse(contour)
            light_rec = [list(light_rot_rect[0]), list(light_rot_rect[1]), light_rot_rect[2]]
            self.adjust_rec(light_rec)
            width, height = light_rec[1]
            if width / height > self._param.light_max_ratio:
                continue
            if contour_area / (width * height) < self._param.light_contour_min_solidity:
                continue
            light_rec[1] = (width * self._param.light_color_detect_extend_ratio,
                            height * self._param.light_color_detect_extend_ratio)
            adjusted_rot_rect = (tuple(light_rec[0]), tuple(light_rec[1]), light_rec[2])
            light_infos.append(LightDescriptor(adjusted_rot_rect))
        return light_infos

    def match_armor_by_color(self, light_infos: List[LightDescriptor], color: int) -> List[ArmorDescriptor]:
        armors = []
        if not light_infos:
            return armors
        light_infos.sort(key=lambda x: x.center[0])
        is_matched = [False] * len(light_infos)
        for i in range(len(light_infos)):
            if is_matched[i]:
                continue
            left_light = light_infos[i]
            for j in range(i + 1, len(light_infos)):
                if is_matched[j]:
                    continue
                right_light = light_infos[j]
                angle_diff = abs(left_light.angle - right_light.angle)
                if angle_diff > self._param.light_max_angle_diff_:
                    continue
                max_len = max(left_light.length, right_light.length)
                len_diff_ratio = abs(left_light.length - right_light.length) / max_len
                if len_diff_ratio > self._param.light_max_height_diff_ratio_:
                    continue
                dis = math.hypot(left_light.center[0]-right_light.center[0],
                                 left_light.center[1]-right_light.center[1])
                mean_len = (left_light.length + right_light.length) / 2
                y_diff_ratio = abs(left_light.center[1]-right_light.center[1]) / mean_len
                x_diff_ratio = abs(left_light.center[0]-right_light.center[0]) / mean_len
                ratio = dis / mean_len
                if (y_diff_ratio > self._param.light_max_y_diff_ratio_ or
                    x_diff_ratio < self._param.light_min_x_diff_ratio_ or
                    ratio < self._param.armor_min_aspect_ratio_ or
                    ratio > self._param.armor_max_aspect_ratio_):
                    continue
                armor_type = BIG_ARMOR if ratio > self._param.armor_big_armor_ratio else SMALL_ARMOR
                rati_off = max(self._param.armor_big_armor_ratio - ratio, 0) if armor_type == BIG_ARMOR else max(
                    self._param.armor_small_armor_ratio - ratio, 0)
                rotation_score = -(rati_off **2 + y_diff_ratio** 2)
                armor = ArmorDescriptor()
                armor.initialize(left_light, right_light, armor_type,
                                 self.separate_color_by_type(color), rotation_score,
                                 self._param, color)
                armors.append(armor)
                is_matched[i] = True
                is_matched[j] = True
                break
        return armors

    def draw_armor_by_color(self, armors: List[ArmorDescriptor]):
        for armor in armors:
            color = (0, 0, 255) if armor.color == RED else (255, 0, 0)
            points = np.array(armor.vertex, np.int32).reshape((-1, 1, 2))
            cv2.polylines(self._debug_img, [points], True, color, 2, lineType=cv2.LINE_AA)
            label = f"{'Red' if armor.color == RED else 'Blue'} ID:{armor.track_id}"
            cv2.putText(self._debug_img, label,
                        (int(points[0][0][0]), int(points[0][0][1]) - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2, lineType=cv2.LINE_AA)

    def draw_light_by_color(self, light_infos: List[LightDescriptor], color: int):
        draw_color = (0, 255, 0) if color == RED else (0, 160, 255)
        for light in light_infos:
            rot_rect = light.rec()
            points = cv2.boxPoints(rot_rect).astype(np.int32).reshape((-1, 1, 2))
            cv2.polylines(self._debug_img, [points], True, draw_color, 2, lineType=cv2.LINE_AA)

    def detect_by_color(self, color: int) -> List[ArmorDescriptor]:
        gray_img = self.separate_color_by_type(color)
        bin_img = self.preprocess(gray_img, color)
        # mask_window_name = f"Mask - {'Red' if color == RED else 'Blue'}"
        # cv2.namedWindow(mask_window_name, cv2.WINDOW_NORMAL)
        # cv2.resizeWindow(mask_window_name, 640, 480)
        # cv2.imshow(mask_window_name, bin_img)
        # cv2.waitKey(1)
        light_infos = self.filter_contours(bin_img)
        self.draw_light_by_color(light_infos, color)
        return self.match_armor_by_color(light_infos, color)

    def detect_all_colors(self) -> int:
        red_armors = self.detect_by_color(RED)
        blue_armors = self.detect_by_color(BLUE)
        self._all_armors = red_armors + blue_armors
        self.draw_armor_by_color([])
        return 0 if self._all_armors else -1

    @staticmethod
    def adjust_rec(rot_rect: List[Any]):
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

    def match_tracks(self, curr_armors: List[ArmorDescriptor]) -> List[ArmorDescriptor]:
        self.tracks = [track for track in self.tracks if track.missed_count <= MAX_TRACK_AGE]
        if not self.tracks or not curr_armors:
            for armor in curr_armors:
                armor.track_id = self.next_track_id
                self.tracks.append(ArmorTrack(armor, self.next_track_id))
                self.next_track_id += 1
            return curr_armors
        cost_matrix = []
        for track in self.tracks:
            row = []
            for armor in curr_armors:
                if track.color != armor.color:
                    row.append(1000.0)
                    continue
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
                iou = calculate_iou(armor, last_armor)
                iou_score = min(iou / IOU_THRESHOLD, 1.0) if iou > IOU_THRESHOLD else 0.0
                mahal_dist = calculate_mahalanobis(track, armor)
                mahal_score = 1 - min(mahal_dist / MAHAL_THRESHOLD, 1.0)
                sa_score = score_size_angle(track, armor)
                lp_score = score_light_pair(track, armor)
                total_score = 0.3*iou_score + 0.25*mahal_score + 0.25*sa_score + 0.2*lp_score
                row.append(1 - total_score)
            cost_matrix.append(row)
        cost_np = np.array(cost_matrix)
        track_indices, armor_indices = linear_sum_assignment(cost_np)
        matched_armor_ids = set()
        for t_idx, a_idx in zip(track_indices, armor_indices):
            if cost_np[t_idx, a_idx] < 1.0:
                track = self.tracks[t_idx]
                armor = curr_armors[a_idx]
                armor.track_id = track.track_id
                track.update(armor)
                matched_armor_ids.add(a_idx)
            else:
                self.tracks[t_idx].missed_count += 1
        for idx, armor in enumerate(curr_armors):
            if idx not in matched_armor_ids:
                armor.track_id = self.next_track_id
                self.tracks.append(ArmorTrack(armor, self.next_track_id))
                self.next_track_id += 1
        for track in self.tracks:
            if track.track_id not in [a.track_id for a in curr_armors]:
                track.missed_count += 1
        return curr_armors


def calculate_mode(numbers):
    if not numbers:
        return 0
    counter = Counter(numbers)
    max_count = max(counter.values())
    modes = [k for k, v in counter.items() if v == max_count]
    return min(modes)


# ---------------------- 主函数（核心修改：新增参数计算和connect调用） ----------------------
if __name__ == "__main__":
    # 1. 初始化串口（调用connect模块，需修改端口和波特率为你的硬件参数）
    serial_port = "COM6"  # 替换为你的串口（如COM3、/dev/ttyUSB0）
    baud_rate = 115200    # 替换为你的波特率（需与接收端一致）
    if not connect.init_serial(serial_port, baud_rate):
        print("串口初始化失败，程序退出")
        exit()

    # 2. 初始化装甲板检测相关配置
    video_path = r"C:\Users\瑞\robomaster\.vidoe_material\red_and_blue.mp4"  # 替换为你的视频路径
    detector = ArmorDetector()
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"无法打开视频：{video_path}")
        connect.close_serial()  # 关闭串口
        exit()

    # 3. 初始化窗口和变量（新增帧计数器控制发送间隔）
    window_name = "Multi-Armor Detection (With Tracking)"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, 850, 500)
    current_selected_idx = 0
    start_time = time.time()
    interval = 3
    last_report_time = start_time
    window_red_counts = []
    window_blue_counts = []
    frame_count = 0  # 新增：帧计数器，控制串口发送频率
    print(f"开始识别，每{interval}秒输出一次红蓝装甲板数量统计...")

    # 4. 主循环（新增参数计算和connect发送）
    while True:
        ret, frame = cap.read()
        if not ret:
            print("视频结束或摄像头断开")
            break

        # 4.1 原有检测逻辑（完全保留）
        detector.load_img(frame)
        detect_status = detector.detect_all_colors()
        current_armors = detector._all_armors if detect_status == 0 else []
        current_armors = detector.match_tracks(current_armors)
        detector.draw_armor_by_color(current_armors)

        # 4.2 原有速度控制和键盘逻辑（完全保留）
        fps = cap.get(cv2.CAP_PROP_FPS)
        delay = int(1000 / fps) if fps > 0 else 30
        key = cv2.waitKey(delay) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('a') and current_armors:
            current_selected_idx = (current_selected_idx - 1) % len(current_armors)
        elif key == ord('d') and current_armors:
            current_selected_idx = (current_selected_idx + 1) % len(current_armors)

        # 4.3 原有统计逻辑（完全保留）
        current_red = sum(1 for armor in current_armors if armor.color == RED)
        current_blue = sum(1 for armor in current_armors if armor.color == BLUE)
        window_red_counts.append(current_red)
        window_blue_counts.append(current_blue)
        cv2.putText(frame, f"new - red: {current_red}, blue: {current_blue}",
                    (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, lineType=cv2.LINE_AA)

        if time.time() - last_report_time >= interval:
            red_mode = calculate_mode(window_red_counts)
            blue_mode = calculate_mode(window_blue_counts)
            elapsed = int(time.time() - start_time)
            print(f"[{elapsed}秒] 红色装甲板: {red_mode}, 蓝色装甲板: {blue_mode}")
            cv2.putText(frame, f"3s mode - red: {red_mode}, blue: {blue_mode}",
                        (20, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2, lineType=cv2.LINE_AA)
            window_red_counts = []
            window_blue_counts = []
            last_report_time = time.time()

        # 4.4 原有装甲板中心绘制（完全保留）
        for armor in current_armors:
            raw_center_x = int(armor.center[0] + 50)
            raw_center_y = int(armor.center[1] + 50)
            cv2.circle(frame, (raw_center_x, raw_center_y), 5, (0, 255, 255), -1)
            cv2.putText(frame, f"ID:{armor.track_id}",
                        (raw_center_x + 10, raw_center_y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2, lineType=cv2.LINE_AA)

        if detector._debug_img is not None:
            x, y, w, h = detector._roi
            frame[y:y+h, x:x+w] = detector._debug_img

        # 4.5 原有准星绘制（完全保留）
        if current_armors:
            current_selected_idx %= len(current_armors)
            selected_armor = current_armors[current_selected_idx]
            left_center = selected_armor.light_centers[0]
            right_center = selected_armor.light_centers[1]
            roi_center_x = (left_center[0] + right_center[0]) / 2
            roi_center_y = (left_center[1] + right_center[1]) / 2
            center_x = int(roi_center_x + 50)
            center_y = int(roi_center_y + 50)
            line_len = 15
            line_thick = 3
            cv2.line(frame, (center_x - line_len, center_y), (center_x + line_len, center_y), (0, 255, 0), line_thick)
            cv2.line(frame, (center_x, center_y - line_len), (center_x, center_y + line_len), (0, 255, 0), line_thick)
            cv2.circle(frame, (center_x, center_y), 5, (0, 255, 255), -1)

            # ---------------------- 新增：计算瞄准参数并调用connect发送 ----------------------
            aim_id = selected_armor.track_id  # 瞄准装甲板的ID
            # 计算装甲板原始中心与屏幕中心的差值
            dx = (roi_center_x + 50) - SCREEN_CENTER_X  # 原始X - 屏幕中心X
            dy = (roi_center_y + 50) - SCREEN_CENTER_Y  # 原始Y - 屏幕中心Y
            # 按间隔发送（每SEND_INTERVAL帧发送1次）
            if frame_count % SEND_INTERVAL == 0:
                connect.send_aim_data(aim_id, dx, dy)
        else:
            # 无装甲板时发送默认参数
            if frame_count % SEND_INTERVAL == 0:
                connect.send_aim_data(aim_id=-999, dx=0.0, dy=0.0)
            cv2.putText(frame, "No Armor Detected", (50, 110),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2, lineType=cv2.LINE_AA)

        # 4.6 原有画面叠加和显示（完全保留）

        cv2.imshow(window_name, frame)
        frame_count += 1  # 帧计数器自增

    # 5. 释放资源（新增：关闭串口）
    cap.release()
    cv2.destroyAllWindows()
    connect.close_serial()  # 调用connect模块关闭串口
    print("所有资源已释放")