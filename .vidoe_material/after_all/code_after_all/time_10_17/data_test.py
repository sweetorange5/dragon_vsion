import cv2
import numpy as np
import math
from typing import List, Tuple, Optional, Dict, Any
import os
from collections import Counter  # 用于计算众数
import time  # 用于计时

# 核心常量定义
RED = 1
BLUE = 0
BIG_ARMOR = 1
SMALL_ARMOR = 0
UNKNOWN_ARMOR = -1


class LightDescriptor:
    # 保持不变
    def __init__(self):
        self.width = 0.0
        self.length = 0.0
        self.center = (0.0, 0.0)
        self.angle = 0.0
        self.area = 0.0

    def __init__(self, light: Tuple[Tuple[float, float], Tuple[float, float], float]):
        self.width = light[1][0]
        self.length = light[1][1]
        self.center = light[0]
        self.angle = light[2]
        self.area = self.width * self.length

    def rec(self) -> Tuple[Tuple[float, float], Tuple[float, float], float]:
        return (self.center, (self.width, self.length), self.angle)


class ArmorParam:
    # 保持不变
    def __init__(self):
        self.brightness_threshold = 90
        self.color_threshold = 40
        self.light_color_detect_extend_ratio = 1.1

        self.light_min_area = 100.0
        self.light_max_angle = 45.0
        self.light_min_size = 5.0
        self.light_contour_min_solidity = 0.5
        self.light_max_ratio = 0.25

        self.light_max_angle_diff_ = 7.0
        self.light_max_height_diff_ratio_ = 0.2
        self.light_max_y_diff_ratio_ = 1
        self.light_min_x_diff_ratio_ = 1.5

        self.armor_big_armor_ratio = 3.2
        self.armor_small_armor_ratio = 2.0
        self.armor_min_aspect_ratio_ = 1.5
        self.armor_max_aspect_ratio_ = 2.9

        self.sight_offset_normalized_base = 200.0
        self.area_normalized_base = 1000.0
        self.max_track_num = 3000


class KalmanTracker:
    # 保持不变
    def __init__(self, init_x, init_y, tracker_id):
        self.kalman = cv2.KalmanFilter(4, 2)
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
        self.id = tracker_id
        self.missed_count = 0

    def predict(self):
        pred_state = self.kalman.predict()
        return int(pred_state[0][0]), int(pred_state[1][0])

    def update(self, meas_x, meas_y):
        measurement = np.array([[meas_x], [meas_y]], dtype=np.float32)
        self.kalman.correct(measurement)
        corrected_state = self.kalman.statePost
        return int(corrected_state[0][0]), int(corrected_state[1][0])


class ArmorDescriptor:
    # 保持不变
    def __init__(self):
        self.lightPairs = [None, None]
        self.sizeScore = 0.0
        self.distScore = 0.0
        self.rotationScore = 0.0
        self.finalScore = 0.0
        self.vertex = [(0.0, 0.0)] * 4
        self.frontImg = None
        self.type = UNKNOWN_ARMOR
        self.color = -1
        self.id = ""

    def initialize(self, l_light: LightDescriptor, r_light: LightDescriptor, armor_type: int,
                   gray_img: np.ndarray, rotation_score: float, param: ArmorParam, color: int):
        self.lightPairs[0] = l_light.rec()
        self.lightPairs[1] = r_light.rec()

        ex_l_size = (int(self.lightPairs[0][1][0]), int(self.lightPairs[0][1][1]))
        ex_r_size = (int(self.lightPairs[1][1][0]), int(self.lightPairs[1][1][1]))
        ex_l_light = (self.lightPairs[0][0], ex_l_size, self.lightPairs[0][2])
        ex_r_light = (self.lightPairs[1][0], ex_r_size, self.lightPairs[1][2])

        pts_l = self.get_rotated_rect_points(ex_l_light)
        pts_r = self.get_rotated_rect_points(ex_r_light)
        upper_l = pts_l[2]
        lower_l = pts_l[3]
        upper_r = pts_r[1]
        lower_r = pts_r[0]
        self.vertex = [upper_l, upper_r, lower_r, lower_l]

        self.type = armor_type
        self.rotationScore = rotation_score
        self.color = color

        self.get_front_img(gray_img)

        armor_area = cv2.contourArea(np.array(self.vertex))
        normalized_area = armor_area / param.area_normalized_base
        self.sizeScore = math.exp(normalized_area)

        center_x = np.mean([v[0] for v in self.vertex])
        center_y = np.mean([v[1] for v in self.vertex])
        self.id = f"{color}_{int(center_x)}_{int(center_y)}"

    @staticmethod
    def get_rotated_rect_points(rot_rect: Tuple[Tuple[float, float], Tuple[float, float], float]) -> List[
        Tuple[float, float]]:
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
        self.distScore = 0
        self.finalScore = 0
        self.vertex = [(0.0, 0.0)] * 4
        self.type = UNKNOWN_ARMOR
        self.color = -1


class ArmorDetector:
    # 保持不变
    def __init__(self):
        self._src_img = None
        self._roi = None
        self._roi_img = None
        self._param = ArmorParam()
        self._debug_img = None
        self._all_armors = []

    def load_img(self, img: np.ndarray):
        self._src_img = img.copy()
        height, width = self._src_img.shape[:2]
        self._roi = (50, 50, width - 100, height - 100)
        x, y, w, h = self._roi
        self._roi_img = self._src_img[y:y + h, x:x + w].copy()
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
        close_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 7))
        bin_img = cv2.morphologyEx(bin_img, cv2.MORPH_CLOSE, close_kernel, iterations=10)
        open_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 6))
        bin_img = cv2.morphologyEx(bin_img, cv2.MORPH_OPEN, open_kernel, iterations=1)
        contours, _ = cv2.findContours(bin_img.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            cv2.drawContours(bin_img, [cnt], -1, 255, thickness=cv2.FILLED)
        bin_img = cv2.erode(bin_img, close_kernel, iterations=1)
        if color == RED:
            bin_img = cv2.erode(bin_img, close_kernel, iterations=1)
        return bin_img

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

                armor_type = BIG_ARMOR if ratio > self._param.armor_big_armor_ratio else SMALL_ARMOR
                rati_off = max(self._param.armor_big_armor_ratio - ratio, 0) if armor_type == BIG_ARMOR else max(
                    self._param.armor_small_armor_ratio - ratio, 0)
                rotation_score = -(rati_off ** 2 + y_diff_ratio ** 2)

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
            color = (0, 255, 0) if armor.color == RED else (1, 200, 250)
            points = np.array(armor.vertex, np.int32).reshape((-1, 1, 2))
            cv2.polylines(self._debug_img, [points], True, color, 2, lineType=cv2.LINE_AA)
            color_str = "Red" if armor.color == RED else "Blue"
            cv2.putText(self._debug_img, color_str,
                        (int(points[0][0][0]), int(points[0][0][1]) - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2, lineType=cv2.LINE_AA)

    def draw_light_by_color(self, light_infos: List[LightDescriptor], color: int):
        draw_color = (0, 0, 255) if color == RED else (255, 0, 0)
        for light in light_infos:
            rot_rect = light.rec()
            points = cv2.boxPoints(rot_rect).astype(np.int32).reshape((-1, 1, 2))
            cv2.polylines(self._debug_img, [points], True, draw_color, 2, lineType=cv2.LINE_AA)

    def detect_by_color(self, color: int) -> List[ArmorDescriptor]:
        gray_img = self.separate_color_by_type(color)
        bin_img = self.preprocess(gray_img, color)

        mask_window_name = f"Mask - {'Red' if color == RED else 'Blue'}"
        cv2.namedWindow(mask_window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(mask_window_name, 640, 480)
        cv2.imshow(mask_window_name, bin_img)
        cv2.waitKey(1)

        light_infos = self.filter_contours(bin_img)
        self.draw_light_by_color(light_infos, color)
        return self.match_armor_by_color(light_infos, color)

    def detect_all_colors(self) -> int:
        red_armors = self.detect_by_color(RED)
        blue_armors = self.detect_by_color(BLUE)
        self._all_armors = red_armors + blue_armors
        self.draw_armor_by_color(red_armors)
        self.draw_armor_by_color(blue_armors)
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


def calculate_mode(numbers):
    """计算众数，空列表返回0"""
    if not numbers:
        return 0
    counter = Counter(numbers)
    max_count = max(counter.values())
    modes = [k for k, v in counter.items() if v == max_count]
    return min(modes)  # 多个众数时取最小值


if __name__ == "__main__":
    # 视频文件路径（替换为摄像头时用：cap = cv2.VideoCapture(0)）
    video_path = r"C:\Users\瑞\robomaster\.vidoe_material\red_and_blue.mp4"
    cap = cv2.VideoCapture(video_path)
    # 摄像头使用：
    # cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print(f"无法打开视频/摄像头")
        exit()

    window_name = "Armor Detection with Statistics"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, 1280, 485)

    detector = ArmorDetector()
    trackers = {}
    MAX_MISSED_FRAMES = 3

    # 统计相关变量初始化
    start_time = time.time()  # 开始时间
    interval = 3  # 统计间隔（秒）
    last_report_time = start_time  # 上一次报告时间

    # 仅存储当前3秒窗口内的数量数据（无需全局存储）
    window_red_counts = []
    window_blue_counts = []

    print(f"开始识别，每{interval}秒输出一次红蓝装甲板数量统计...")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("视频结束/摄像头断开")
            break

        current_time = time.time()
        frame1 = frame.copy()
        detector.load_img(frame)
        detect_status = detector.detect_all_colors()
        current_armors = detector._all_armors if detect_status == 0 else []

        # 统计当前帧的红/蓝装甲板数量
        current_red = sum(1 for armor in current_armors if armor.color == RED)
        current_blue = sum(1 for armor in current_armors if armor.color == BLUE)

        # 将当前帧数据添加到3秒窗口列表
        window_red_counts.append(current_red)
        window_blue_counts.append(current_blue)

        # 画面显示当前帧数量
        cv2.putText(frame, f"new - red: {current_red}, blue: {current_blue}",
                    (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        # 每3秒输出一次窗口内的众数
        if current_time - last_report_time >= interval:
            # 计算过去3秒的众数
            red_mode = calculate_mode(window_red_counts)
            blue_mode = calculate_mode(window_blue_counts)

            # 控制台输出（带时间戳）
            elapsed = int(current_time - start_time)
            print(f"红色装甲板: {red_mode}, 蓝色装甲板: {blue_mode}")

            # 画面显示3秒众数
            cv2.putText(frame, f"new{interval} - red: {red_mode}, blue: {blue_mode}",
                        (20, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

            # 重置窗口数据，开始下一个3秒统计
            window_red_counts = []
            window_blue_counts = []
            last_report_time = current_time

        # 原有跟踪逻辑（不变）
        for tracker in trackers.values():
            tracker.missed_count += 1
        matched_ids = set()
        for armor in current_armors:
            center_x = np.mean([v[0] for v in armor.vertex])
            center_y = np.mean([v[1] for v in armor.vertex])
            best_tracker = None
            min_dist = float('inf')
            for tracker_id, tracker in trackers.items():
                if not tracker_id.startswith(f"{armor.color}_"):
                    continue
                pred_x, pred_y = tracker.predict()
                dist = math.hypot(pred_x - center_x, pred_y - center_y)
                if dist < min_dist and dist < 50:
                    min_dist = dist
                    best_tracker = tracker
            if best_tracker:
                best_tracker.update(center_x, center_y)
                best_tracker.missed_count = 0
                matched_ids.add(best_tracker.id)
            else:
                new_tracker = KalmanTracker(center_x, center_y, armor.id)
                trackers[armor.id] = new_tracker

        trackers = {tid: tracker for tid, tracker in trackers.items() if tracker.missed_count <= MAX_MISSED_FRAMES}

        for armor in current_armors:
            center_x = np.mean([v[0] for v in armor.vertex])
            center_y = np.mean([v[1] for v in armor.vertex])
            cv2.circle(frame, (int(center_x), int(center_y)), 5, (0, 255, 255), -1, lineType=cv2.LINE_AA)
            cv2.putText(frame, f"Detect {armor.id[-8:]}", (int(center_x) + 10, int(center_y) - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1, lineType=cv2.LINE_AA)

        for tracker in trackers.values():
            if tracker.missed_count == 0:
                pos_x, pos_y = tracker.update(0, 0)
                color = (0, 0, 255)
                label = f"Track {tracker.id[-8:]}"
            else:
                pos_x, pos_y = tracker.predict()
                color = (255, 0, 0)
                label = f"Pred {tracker.id[-8:]}"
            cv2.circle(frame, (pos_x, pos_y), 5, color, -1, lineType=cv2.LINE_AA)
            cv2.putText(frame, label, (pos_x + 10, pos_y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1, lineType=cv2.LINE_AA)

        if detector._debug_img is not None:
            x, y, w, h = detector._roi
            frame[y:y + h, x:x + w] = detector._debug_img

        cv2.imshow(window_name, np.hstack((frame1, frame)))

        fps = cap.get(cv2.CAP_PROP_FPS)
        delay = int(100 / fps) if fps > 0 else 30
        if cv2.waitKey(delay) & 0xFF == ord('q'):
            print("用户退出")
            break

    # 移除最终全局统计，直接释放资源
    cap.release()
    cv2.destroyAllWindows()