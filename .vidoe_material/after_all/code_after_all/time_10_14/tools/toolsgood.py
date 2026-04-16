import cv2
import numpy as np
import json
import os
import time
import math
from collections import deque
from typing import List, Tuple, Dict, Any


class AutoCalibrator:
    def __init__(self,
                 param_save_path="armor_params_auto.json",
                 sample_count=100,
                 min_light_height=10,
                 max_light_height=60,
                 min_light_width=3,
                 max_light_width=10):
        """
        初始化自动校准器

        Args:
            param_save_path: 参数保存路径
            sample_count: 采样帧数
            min/max_light_height: 灯条高度范围 (px)
            min/max_light_width: 灯条宽度范围 (px)
        """
        self.param_save_path = param_save_path
        self.sample_count = sample_count
        self.min_light_height = min_light_height
        self.max_light_height = max_light_height
        self.min_light_width = min_light_width
        self.max_light_width = max_light_width

        # 数据存储
        self.light_heights = deque(maxlen=1000)
        self.light_widths = deque(maxlen=1000)
        self.light_distances = deque(maxlen=1000)
        self.brightness_values = deque(maxlen=1000)

        # 状态跟踪
        self.collected_samples = 0
        self.calibration_complete = False
        self.window_name = "Auto Calibrator"
        self.running = True
        self.current_frame = None
        self.debug_mask = None
        self.calibration_results = None

        # 创建参数保存目录
        os.makedirs(os.path.dirname(param_save_path) or '.', exist_ok=True)

    def analyze_light_bars(self, frame: np.ndarray) -> bool:
        """
        分析当前帧中的灯条特征

        Args:
            frame: BGR格式的图像帧

        Returns:
            bool: 是否成功检测到有效灯条
        """
        if frame is None or frame.size == 0:
            return False

        # 转换为HSV空间
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        v_channel = hsv[:, :, 2]

        # 记录亮度
        self.brightness_values.append(np.mean(v_channel))

        # 创建红色掩码 (使用安全范围)
        mask1 = cv2.inRange(hsv, np.array([0, 100, 100]), np.array([10, 255, 255]))
        mask2 = cv2.inRange(hsv, np.array([165, 100, 100]), np.array([180, 255, 255]))
        mask = cv2.bitwise_or(mask1, mask2)

        # 形态学处理 (保守处理)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 15))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

        # 查找轮廓
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        light_bars = []

        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < 30:  # 最小面积阈值
                continue

            x, y, w, h = cv2.boundingRect(cnt)
            aspect_ratio = h / w if w != 0 else 0

            # 灯条特征过滤
            if (self.min_light_height <= h <= self.max_light_height and
                    self.min_light_width <= w <= self.max_light_width and
                    aspect_ratio > 3.0):
                light_bars.append({
                    'x': x, 'y': y, 'w': w, 'h': h,
                    'center': (x + w // 2, y + h // 2),
                    'area': area
                })

        # 需要至少两个灯条才能配对
        if len(light_bars) < 2:
            return False

        # 按X坐标排序
        light_bars.sort(key=lambda lb: lb['x'])

        # 寻找最佳灯条对
        best_pair = None
        min_y_diff = float('inf')

        for i in range(len(light_bars) - 1):
            left = light_bars[i]
            right = light_bars[i + 1]

            # 检查Y坐标差异
            y_diff = abs(left['center'][1] - right['center'][1])
            if y_diff < min_y_diff:
                min_y_diff = y_diff
                best_pair = (left, right)

        if best_pair is None:
            return False

        # 计算特征
        left, right = best_pair
        self.light_heights.append((left['h'] + right['h']) / 2)
        self.light_widths.append((left['w'] + right['w']) / 2)

        # 计算灯条间距 (中心点水平距离)
        distance = right['center'][0] - left['center'][0]
        self.light_distances.append(distance)

        # 保存掩码用于调试
        self.debug_mask = mask.copy()

        return True

    def calculate_optimal_params(self) -> Dict[str, Any]:
        """
        计算最佳参数

        Returns:
            dict: 优化后的参数配置
        """
        if not self.light_heights:
            return {}

        # 计算统计值
        mean_height = np.mean(self.light_heights)
        std_height = np.std(self.light_heights)
        mean_width = np.mean(self.light_widths)
        mean_distance = np.mean(self.light_distances)
        mean_brightness = np.mean(self.brightness_values)

        # 计算形态学核大小
        kernel_height = int(mean_height * 1.2)  # 核高度 = 灯条高度×1.2
        kernel_height = max(15, min(45, kernel_height))  # 限制在合理范围

        # 计算亮度阈值
        brightness_threshold = int(mean_brightness * 0.7)
        brightness_threshold = max(100, min(255, brightness_threshold))

        # 计算最小灯条面积
        min_light_area = int((mean_width * 0.7) * (mean_height * 0.8))
        min_light_area = max(30, min(200, min_light_area))

        # 几何约束参数
        max_height_diff_ratio = min(0.2, std_height / mean_height * 1.5)
        max_y_diff_ratio = min(1.5, mean_height * 0.05 / mean_distance)

        # 生成参数配置
        params = {
            # 形态学参数
            "morphology_kernel_height": kernel_height,

            # 亮度参数
            "brightness_threshold": brightness_threshold,

            # 灯条过滤参数
            "light_min_area": min_light_area,
            "light_max_ratio": mean_width / mean_height * 1.5,

            # 几何约束参数
            "light_max_height_diff_ratio_": max_height_diff_ratio,
            "light_max_y_diff_ratio_": max_y_diff_ratio,
            "light_min_x_diff_ratio_": 0.5,
            "armor_big_armor_ratio": mean_distance / mean_height * 1.2,
            "armor_small_armor_ratio": mean_distance / mean_height * 0.8
        }

        # 确保关键参数在合理范围
        params["light_max_height_diff_ratio_"] = max(0.05, min(0.3, params["light_max_height_diff_ratio_"]))
        params["light_max_y_diff_ratio_"] = max(0.5, min(2.0, params["light_max_y_diff_ratio_"]))

        return params

    def save_params(self, params: Dict[str, Any]):
        """保存参数到文件"""
        try:
            # 转换为JSON兼容类型
            json_params = {k: float(v) if isinstance(v, (int, float)) else v
                           for k, v in params.items()}

            with open(self.param_save_path, "w", encoding="utf-8") as f:
                json.dump(json_params, f, indent=4)

            print(f"✅ 参数已自动校准并保存至: {os.path.abspath(self.param_save_path)}")
            print(f"   灯条高度: {np.mean(self.light_heights):.1f}px")
            print(f"   亮度阈值: {params['brightness_threshold']}")
            print(f"   形态学核: {params['morphology_kernel_height']}px")

        except Exception as e:
            print(f"❌ 保存参数失败: {str(e)}")

    def draw_calibration_status(self, frame: np.ndarray) -> np.ndarray:
        """绘制校准状态可视化"""
        if frame is None or frame.size == 0:
            return frame

        result = frame.copy()
        height, width = result.shape[:2]

        # 绘制进度条
        progress = min(1.0, self.collected_samples / self.sample_count)
        cv2.rectangle(result, (50, height - 70), (width - 50, height - 50), (50, 50, 50), -1)
        cv2.rectangle(result, (50, height - 70),
                      (int(50 + (width - 100) * progress), height - 50), (0, 200, 0), -1)

        # 绘制状态文本
        status_text = f"自动校准中... ({self.collected_samples}/{self.sample_count})"
        cv2.putText(result, status_text, (100, height - 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        # 绘制掩码（如果可用）
        if self.debug_mask is not None:
            mask_vis = cv2.cvtColor(self.debug_mask, cv2.COLOR_GRAY2BGR)
            mask_vis = cv2.resize(mask_vis, (width // 3, height // 4))
            result[20:20 + mask_vis.shape[0], 20:20 + mask_vis.shape[1]] = mask_vis

        return result

    def run(self, cam_index=0):
        """启动自动校准流程"""
        print("=" * 60)
        print("🔍 RoboMaster 自动参数校准工具")
        print(f"📸 采样帧数: {self.sample_count}")
        print(f"💡 请将装甲板置于摄像头前方 1-2 米处")
        print(f"⏳ 校准过程约需 {self.sample_count / 15:.1f} 秒")
        print("=" * 60)

        cap = cv2.VideoCapture(cam_index)
        if not cap.isOpened():
            print("❌ 无法打开摄像头")
            return

        # 设置窗口
        cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(self.window_name, 1200, 800)

        # 校准循环
        start_time = time.time()
        while self.running and self.collected_samples < self.sample_count:
            ret, frame = cap.read()
            if not ret:
                print("❌ 无法获取视频帧")
                break

            # 处理当前帧
            self.current_frame = frame.copy()
            detected = self.analyze_light_bars(frame)

            # 如果检测到灯条，增加样本计数
            if detected:
                self.collected_samples += 1

            # 显示校准状态
            display_frame = self.draw_calibration_status(frame)
            cv2.imshow(self.window_name, display_frame)

            # 检查退出键
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q') or key == 27:
                self.running = False
                break

            # 限制帧率
            time.sleep(0.03)

        cap.release()

        # 完成校准
        if self.collected_samples >= self.sample_count or not self.running:
            self.finalize_calibration()

        cv2.destroyAllWindows()
        print("\n🛑 校准流程已结束")

    def finalize_calibration(self):
        """完成校准并保存参数"""
        if not self.light_heights:
            print("❌ 未检测到有效灯条，校准失败")
            return

        # 计算最佳参数
        optimal_params = self.calculate_optimal_params()

        # 保存参数
        self.save_params(optimal_params)

        # 显示结果
        print("\n📊 校准结果摘要:")
        print(f"  采样帧数: {self.collected_samples}")
        print(f"  灯条高度: {np.mean(self.light_heights):.1f}±{np.std(self.light_heights):.1f}px")
        print(f"  灯条宽度: {np.mean(self.light_widths):.1f}±{np.std(self.light_widths):.1f}px")
        print(f"  灯条间距: {np.mean(self.light_distances):.1f}±{np.std(self.light_distances):.1f}px")
        print(f"  画面亮度: {np.mean(self.brightness_values):.1f}")

        # 生成可视化报告
        self.generate_visual_report()

    def generate_visual_report(self):
        """生成可视化校准报告"""
        if not self.light_heights:
            return

        # 创建报告图像
        report = np.zeros((600, 1000, 3), dtype=np.uint8)

        # 绘制标题
        cv2.putText(report, "RoboMaster 自动参数校准报告", (50, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 2)

        # 绘制灯条高度分布
        heights = np.array(self.light_heights)
        mean_height = np.mean(heights)
        std_height = np.std(heights)

        cv2.putText(report, f"灯条高度分布 (px): 均值={mean_height:.1f}, 标准差={std_height:.1f}",
                    (50, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1)

        # 绘制直方图
        hist, bins = np.histogram(heights, bins=20, range=(self.min_light_height, self.max_light_height))
        hist = hist / max(hist) * 250  # 归一化

        for i in range(len(hist) - 1):
            x1 = 50 + i * 40
            y1 = 500 - int(hist[i])
            x2 = 50 + (i + 1) * 40
            y2 = 500
            cv2.rectangle(report, (x1, y1), (x2, y2), (0, 200, 0), -1)

            # 绘制均值线
            mean_x = 50 + int((mean_height - self.min_light_height) /
                              (self.max_light_height - self.min_light_height) * 800)
            cv2.line(report, (mean_x, 300), (mean_x, 550), (0, 0, 255), 2)

        # 绘制推荐参数
        params = self.calculate_optimal_params()
        y_pos = 550
        for i, (key, value) in enumerate(params.items()):
            if i > 8: break  # 只显示关键参数
            cv2.putText(report, f"{key}: {value:.2f}", (50, y_pos),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1)
            y_pos += 25

        # 保存报告
        report_path = "calibration_report.jpg"
        cv2.imwrite(report_path, report)
        print(f"📊 校准报告已生成: {os.path.abspath(report_path)}")

        # 显示报告
        cv2.imshow("Calibration Report", report)
        cv2.waitKey(3000)


# ======================
# 主执行流程
# ======================
if __name__ == "__main__":
    print("🚀 启动 RoboMaster 装甲板参数自动校准工具")
    print("💡 请将装甲板置于摄像头前方 1-2 米处")
    print("⏳ 校准过程约需 7 秒（100 帧 @ 15FPS）")

    calibrator = AutoCalibrator(
        param_save_path="armor_params_auto.json",
        sample_count=100,
        min_light_height=15,
        max_light_height=50,
        min_light_width=4,
        max_light_width=10
    )

    calibrator.run(cam_index=0)

    print("\n✅ 自动校准完成！")
    print("🔹 参数已保存至: armor_params_auto.json")
    print("🔹 可在主程序中加载此文件使用")