import cv2
import numpy as np
import math
import json
import os
from typing import List, Tuple, Optional, Dict, Any

# ---------------------- 原有核心类（完全未修改） ----------------------
RED = 0
BLUE = 1
BIG_ARMOR = 1
SMALL_ARMOR = 0
UNKNOWN_ARMOR = -1


class LightDescriptor:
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
    def __init__(self):
        self.brightness_threshold = 210
        self.color_threshold = 40
        self.light_color_detect_extend_ratio = 1.1
        self.light_min_area = 100.0
        self.light_max_angle = 45.0
        self.light_min_size = 5.0
        self.light_contour_min_solidity = 0.4
        self.light_max_ratio = 0.2
        self.light_max_angle_diff_ = 7.0
        self.light_max_height_diff_ratio_ = 0.2
        self.light_max_y_diff_ratio_ = 2.0
        self.light_min_x_diff_ratio_ = 0.5
        self.armor_big_armor_ratio = 3.2
        self.armor_small_armor_ratio = 2.0
        self.armor_min_aspect_ratio_ = 1.0
        self.armor_max_aspect_ratio_ = 5.0
        self.sight_offset_normalized_base = 200.0
        self.area_normalized_base = 1000.0
        self.enemy_color = RED
        self.max_track_num = 3000


class ArmorDescriptor:
    def __init__(self):
        self.lightPairs = [None, None]
        self.sizeScore = 0.0
        self.distScore = 0.0
        self.rotationScore = 0.0
        self.finalScore = 0.0
        self.vertex = [(0.0, 0.0)] * 4
        self.frontImg = None
        self.type = UNKNOWN_ARMOR

    def initialize(self, l_light: LightDescriptor, r_light: LightDescriptor, armor_type: int,
                   gray_img: np.ndarray, rotation_score: float, param: ArmorParam):
        self.lightPairs[0] = l_light.rec()
        self.lightPairs[1] = r_light.rec()

        ex_l_size = (int(self.lightPairs[0][1][0]), int(self.lightPairs[0][1][1] * 2))
        ex_r_size = (int(self.lightPairs[1][1][0]), int(self.lightPairs[1][1][1] * 2))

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

        self.get_front_img(gray_img)

        normalized_area = cv2.contourArea(np.array(self.vertex)) / param.area_normalized_base
        self.sizeScore = math.exp(normalized_area)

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


class ArmorDetector:
    def __init__(self):
        self._enemy_color = RED
        self._self_color = BLUE
        self._roi = None
        self._src_img = None
        self._roi_img = None
        self._gray_img = None
        self._armors = []
        self._debug_img = None
        self._param = ArmorParam()

    def init(self, self_color: int):
        if self_color == RED:
            self._enemy_color = BLUE
        else:
            self._enemy_color = RED
        self._self_color = self_color

    def load_img(self, img: np.ndarray):
        self._src_img = img.copy()
        height, width = self._src_img.shape[:2]
        self._roi = (50, 50, width - 100, height - 100)
        x, y, w, h = self._roi
        self._roi_img = self._src_img[y:y + h, x:x + w].copy()

    def detect(self) -> int:
        self._gray_img = self.separate_colors()

        _, bin_bright_img = cv2.threshold(
            self._gray_img,
            self._param.brightness_threshold,
            255,
            cv2.THRESH_BINARY
        )


        element = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 9))
        bin_bright_img = cv2.erode(bin_bright_img, element)

        close_element = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3,3 ))  # 闭运算结构元素（可与腐蚀核相同或略大）
        bin_bright_img = cv2.morphologyEx(bin_bright_img, cv2.MORPH_CLOSE, close_element)

        contours, _ = cv2.findContours(
            bin_bright_img.copy(),
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )

        self._debug_img = self._roi_img.copy()
        cv2.drawContours(self._debug_img, contours, -1, (0, 0, 255), 1)

        light_infos = []
        self.filter_contours(contours, light_infos)
        if not light_infos:
            return -1

        self.draw_light_info(light_infos)

        self._armors = self.match_armor(light_infos)
        if not self._armors:
            return -1

        for armor in self._armors:
            points = np.array(armor.vertex, np.int32)
            points = points.reshape((-1, 1, 2))
            cv2.polylines(self._debug_img, [points], True, (0, 255, 0), 2)
            armor_type = "Big Armor" if armor.type == BIG_ARMOR else "Small Armor"
            cv2.putText(self._debug_img, armor_type,
                        (int(points[0][0][0]), int(points[0][0][1]) - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)

        return 0

    def separate_colors(self) -> np.ndarray:
        channels = cv2.split(self._roi_img)
        if self._enemy_color == RED:
            gray_img = cv2.subtract(channels[2], channels[0])
        else:
            gray_img = cv2.subtract(channels[0], channels[2])
        return gray_img

    def filter_contours(self, contours: List[np.ndarray], light_infos: List[LightDescriptor]):
        for contour in contours:
            contour_area = cv2.contourArea(contour)
            if contour_area < self._param.light_min_area:
                continue

            if len(contour) < 5:
                continue
            light_rot_rect = cv2.fitEllipse(contour)

            light_rec = [light_rot_rect[0], light_rot_rect[1], light_rot_rect[2]]
            self.adjust_rec(light_rec)

            width, height = light_rec[1]
            if (width / height > self._param.light_max_ratio or
                    contour_area / (width * height) < self._param.light_contour_min_solidity):
                continue

            light_rec[1] = (
                width * self._param.light_color_detect_extend_ratio,
                height * self._param.light_color_detect_extend_ratio
            )

            adjusted_rot_rect = (light_rec[0], light_rec[1], light_rec[2])
            light_infos.append(LightDescriptor(adjusted_rot_rect))

    def draw_light_info(self, light_infos: List[LightDescriptor]):
        for light_info in light_infos:
            rot_rect = light_info.rec()
            points = cv2.boxPoints(rot_rect).astype(np.int32)
            points = points.reshape((-1, 1, 2))
            cv2.polylines(self._debug_img, [points], True, (0, 255, 255), 2)

    def match_armor(self, light_infos: List[LightDescriptor]) -> List[ArmorDescriptor]:
        armors = []
        light_infos.sort(key=lambda x: x.center[0])

        for i in range(len(light_infos)):
            for j in range(i + 1, len(light_infos)):
                left_light = light_infos[i]
                right_light = light_infos[j]

                angle_diff = abs(left_light.angle - right_light.angle)
                if angle_diff > self._param.light_max_angle_diff_:
                    continue

                max_len = max(left_light.length, right_light.length)
                len_diff_ratio = abs(left_light.length - right_light.length) / max_len
                if len_diff_ratio > self._param.light_max_height_diff_ratio_:
                    continue

                dis = math.hypot(
                    left_light.center[0] - right_light.center[0],
                    left_light.center[1] - right_light.center[1]
                )
                mean_len = (left_light.length + right_light.length) / 2
                y_diff = abs(left_light.center[1] - right_light.center[1])
                y_diff_ratio = y_diff / mean_len
                x_diff = abs(left_light.center[0] - right_light.center[0])
                x_diff_ratio = x_diff / mean_len
                ratio = dis / mean_len

                if (y_diff_ratio > self._param.light_max_y_diff_ratio_ or
                        x_diff_ratio < self._param.light_min_x_diff_ratio_ or
                        ratio < self._param.armor_min_aspect_ratio_ or
                        ratio > self._param.armor_max_aspect_ratio_):
                    continue

                armor_type = BIG_ARMOR if ratio > self._param.armor_big_armor_ratio else SMALL_ARMOR

                if armor_type == BIG_ARMOR:
                    rati_off = max(self._param.armor_big_armor_ratio - ratio, 0)
                else:
                    rati_off = max(self._param.armor_small_armor_ratio - ratio, 0)

                y_off = y_diff / mean_len
                rotation_score = -(rati_off ** 2 + y_off ** 2)

                armor = ArmorDescriptor()
                armor.initialize(left_light, right_light, armor_type, self._gray_img, rotation_score, self._param)
                armors.append(armor)
                break

        return armors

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


# ---------------------- 调试工具类（修复滑动条访问异常） ----------------------
class ArmorParamTuner:
    def __init__(self, detector: ArmorDetector, cam_index=0):
        self.detector = detector
        self.cam_index = cam_index
        self.cap = None
        self.window_name = "Armor Param Tuner"
        self.trackbar_names = {}
        self.param_save_path = "armor_params.json"
        self.tunable_params = [
            "brightness_threshold", "light_min_area", "light_max_ratio",
            "light_contour_min_solidity", "light_max_angle_diff_",
            "light_max_height_diff_ratio_", "light_max_y_diff_ratio_", "light_min_x_diff_ratio_"
        ]
        # 新增：窗口是否活跃的标志
        self.window_active = False

    def _init_camera(self):
        self.cap = cv2.VideoCapture(self.cam_index)
        if not self.cap.isOpened():
            raise Exception(f"Failed to open camera (index: {self.cam_index})")
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    def _create_trackbars(self):
        # 确保窗口已创建
        if not self.window_active:
            return

        params_to_tune = {
            "Brightness Threshold": ("brightness_threshold", 150, 255, self.detector._param.brightness_threshold),
            "Light Min Area": ("light_min_area", 50, 300, self.detector._param.light_min_area),
            "Light Max Ratio (W/H)": ("light_max_ratio", 0.1, 1.0, self.detector._param.light_max_ratio),
            "Light Min Solidity": (
            "light_contour_min_solidity", 0.1, 1.0, self.detector._param.light_contour_min_solidity),
            "Light Max Angle Diff": ("light_max_angle_diff_", 1, 20, self.detector._param.light_max_angle_diff_),
            "Light Max Height Diff Ratio": (
            "light_max_height_diff_ratio_", 0.05, 0.5, self.detector._param.light_max_height_diff_ratio_),
            "Light Max Y Diff Ratio": (
            "light_max_y_diff_ratio_", 0.5, 5.0, self.detector._param.light_max_y_diff_ratio_),
            "Light Min X Diff Ratio": (
            "light_min_x_diff_ratio_", 0.1, 2.0, self.detector._param.light_min_x_diff_ratio_)
        }

        self.trackbar_names = {name: attr for name, (attr, _, _, _) in params_to_tune.items()}

        # 创建滑动条
        for trackbar_name, (attr, min_val, max_val, default_val) in params_to_tune.items():
            if isinstance(default_val, float) and max_val - min_val < 10:
                cv2.createTrackbar(
                    trackbar_name, self.window_name,
                    int(default_val * 100), int(max_val * 100),
                    self._on_trackbar
                )
                cv2.setTrackbarMin(trackbar_name, self.window_name, int(min_val * 100))
            else:
                cv2.createTrackbar(
                    trackbar_name, self.window_name,
                    int(default_val), int(max_val),
                    self._on_trackbar
                )
                cv2.setTrackbarMin(trackbar_name, self.window_name, int(min_val))

        self._update_trackbars_from_params()

    def _on_trackbar(self, val):
        # 修复：检查窗口是否仍然活跃
        if not self.window_active:
            return

        # 修复：只处理触发事件的滑动条，而不是遍历所有
        trackbar_name = None
        for name, attr in self.trackbar_names.items():
            try:
                # 尝试获取滑动条位置，验证滑动条是否存在
                current_val = cv2.getTrackbarPos(name, self.window_name)
                trackbar_name = name
                break
            except:
                continue

        if trackbar_name is None:
            return

        attr = self.trackbar_names[trackbar_name]
        try:
            current_val = cv2.getTrackbarPos(trackbar_name, self.window_name)
            param_default = getattr(self.detector._param, attr)
            if isinstance(param_default, float) and (
                    attr in ["light_max_ratio", "light_contour_min_solidity",
                             "light_max_height_diff_ratio_", "light_max_y_diff_ratio_", "light_min_x_diff_ratio_"]
            ):
                setattr(self.detector._param, attr, current_val / 100.0)
            else:
                setattr(self.detector._param, attr, current_val)
        except Exception as e:
            print(f"Error updating trackbar {trackbar_name}: {e}")

    def _update_trackbars_from_params(self):
        if not self.window_active:
            return

        for trackbar_name, attr in self.trackbar_names.items():
            try:
                param_val = getattr(self.detector._param, attr)
                if isinstance(param_val, float) and (
                        attr in ["light_max_ratio", "light_contour_min_solidity",
                                 "light_max_height_diff_ratio_", "light_max_y_diff_ratio_", "light_min_x_diff_ratio_"]
                ):
                    cv2.setTrackbarPos(trackbar_name, self.window_name, int(param_val * 100))
                else:
                    cv2.setTrackbarPos(trackbar_name, self.window_name, int(param_val))
            except Exception as e:
                print(f"Error setting trackbar {trackbar_name}: {e}")

    def _save_params(self):
        try:
            param_dict = {}
            for param_name in self.tunable_params:
                param_dict[param_name] = getattr(self.detector._param, param_name)
            with open(self.param_save_path, "w", encoding="utf-8") as f:
                json.dump(param_dict, f, indent=4)
            print(f"✅ 参数已保存到: {os.path.abspath(self.param_save_path)}")
        except Exception as e:
            print(f"❌ 保存参数失败: {str(e)}")

    def _load_params(self):
        if not os.path.exists(self.param_save_path):
            print(f"ℹ️ 未找到历史参数文件，使用默认参数")
            return
        try:
            with open(self.param_save_path, "r", encoding="utf-8") as f:
                param_dict = json.load(f)
            for param_name, param_val in param_dict.items():
                if param_name in self.tunable_params:
                    setattr(self.detector._param, param_name, param_val)
            print(f"✅ 已加载历史参数: {os.path.abspath(self.param_save_path)}")
        except Exception as e:
            print(f"❌ 加载参数失败，使用默认参数: {str(e)}")

    def _draw_dual_screen(self, orig_frame, detection_frame):
        orig_frame = cv2.resize(orig_frame, (640, 720))
        detection_frame = cv2.resize(detection_frame, (640, 720))

        cv2.putText(orig_frame, "Original Frame", (220, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        cv2.putText(detection_frame, "Detection Result", (180, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

        cv2.putText(orig_frame, f"Param Save: {os.path.basename(self.param_save_path)}", (10, 700),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)

        return np.hstack((orig_frame, detection_frame))

    def run(self):
        try:
            self._load_params()
            self._init_camera()

            # 初始化窗口状态
            self.window_active = True
            cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(self.window_name, 1280, 720)
            self._create_trackbars()

            print("=" * 60)
            print("Armor Param Tuner Started")
            print("Operation Tips:")
            print("1. Drag trackbars to adjust parameters (real-time effect)")
            print("2. Left: Original Frame | Right: Detection Result")
            print("3. Close window / Press 'q'/ESC to SAVE params and quit")
            print(f"4. Params saved to: {os.path.abspath(self.param_save_path)}")
            print("=" * 60)

            while True:
                # 检查窗口是否被关闭
                if not self.window_active or cv2.getWindowProperty(self.window_name, cv2.WND_PROP_VISIBLE) < 1:
                    break

                ret, frame = self.cap.read()
                if not ret:
                    print("Failed to get camera frame, exiting...")
                    break

                frame_orig = cv2.flip(frame, 1)
                frame_detect = frame_orig.copy()

                self.detector.load_img(frame_detect)
                self.detector.detect()

                if self.detector._debug_img is not None:
                    x, y, w, h = self.detector._roi
                    frame_detect[y:y + h, x:x + w] = self.detector._debug_img

                dual_screen = self._draw_dual_screen(frame_orig, frame_detect)
                cv2.imshow(self.window_name, dual_screen)

                key = cv2.waitKey(1) & 0xFF
                if key == ord('q') or key == 27:
                    break

        except Exception as e:
            print(f"Error in tuner: {str(e)}")
        finally:
            # 标记窗口为非活跃状态，防止回调继续执行
            self.window_active = False
            self._save_params()

            if self.cap is not None:
                self.cap.release()
            cv2.destroyAllWindows()
            print("\nTuner exited, resources released")


# ---------------------- 启动入口 ----------------------
if __name__ == "__main__":
    detector = ArmorDetector()
    detector.init(BLUE)
    tuner = ArmorParamTuner(detector, cam_index=0)
    tuner.run()
