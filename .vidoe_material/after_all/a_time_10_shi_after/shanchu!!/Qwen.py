import cv2
import numpy as np
import sys


class ArmorPlateEnhancer:
    """无GUI依赖的装甲板灯条增强工具"""

    def __init__(self):
        # 初始化参数
        self.brightness = 0
        self.contrast = 1.0
        self.saturation = 1.0
        self.color_temp = 6500  # 色温(K)
        self.gamma = 1.0
        self.sharpness = 0.0
        self.noise_reduction = 2
        self.color_mask_enabled = False
        self.color_mask_type = "Red"  # "Red" or "Blue"
        self.hue_range = [0, 10, 170, 180]  # Red
        self.sat_val_thresholds = [50, 30]  # [S_min, V_min]

        # 创建窗口
        cv2.namedWindow("Armor Plate Enhancer", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("Armor Plate Enhancer", 1200, 700)

        # 创建滑动条
        self.create_sliders()

        # 打开摄像头
        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            print("无法打开摄像头")
            sys.exit(1)

    def create_sliders(self):
        """创建OpenCV滑动条"""
        # 亮度滑动条
        cv2.createTrackbar("Brightness", "Armor Plate Enhancer", 0, 100, self.on_brightness_change)
        cv2.setTrackbarMin("Brightness", "Armor Plate Enhancer", -100)

        # 对比度滑动条 (0.5-3.0)
        cv2.createTrackbar("Contrast", "Armor Plate Enhancer", 100, 200, self.on_contrast_change)

        # 饱和度滑动条 (0.0-3.0)
        cv2.createTrackbar("Saturation", "Armor Plate Enhancer", 100, 300, self.on_saturation_change)

        # 白平衡 (2500K-10000K)
        cv2.createTrackbar("Color Temp (K)", "Armor Plate Enhancer", 6500, 10000, self.on_wb_change)
        cv2.setTrackbarMin("Color Temp (K)", "Armor Plate Enhancer", 2500)

        # 伽马滑动条 (0.5-2.0)
        cv2.createTrackbar("Gamma", "Armor Plate Enhancer", 100, 200, self.on_gamma_change)

        # 颜色掩码开关
        cv2.createTrackbar("Color Mask", "Armor Plate Enhancer", 0, 1, self.on_mask_toggle)

        # 颜色选择 (0=Red, 1=Blue)
        cv2.createTrackbar("Color Type", "Armor Plate Enhancer", 0, 1, self.on_color_type_change)

        # 锐化滑动条
        cv2.createTrackbar("Sharpness", "Armor Plate Enhancer", 0, 100, self.on_sharpness_change)

        # 噪声抑制滑动条
        cv2.createTrackbar("Noise Reduction", "Armor Plate Enhancer", 2, 10, self.on_noise_change)

        # 一键优化按钮
        cv2.createTrackbar("Auto Optimize", "Armor Plate Enhancer", 0, 1, self.auto_optimize)

        # 显示当前参数值
        self.update_param_display()

    def update_param_display(self):
        """更新参数显示文本"""
        # 在窗口标题中显示当前参数
        title = f"Armor Plate Enhancer | Bright: {self.brightness} | Contrast: {self.contrast:.1f} | "
        title += f"Sat: {self.saturation:.1f} | Gamma: {self.gamma:.1f} | Mask: {'ON' if self.color_mask_enabled else 'OFF'}"
        cv2.setWindowTitle("Armor Plate Enhancer", title)

    def on_brightness_change(self, value):
        """亮度滑动条回调"""
        self.brightness = value
        self.update_param_display()

    def on_contrast_change(self, value):
        """对比度滑动条回调"""
        self.contrast = value / 100.0
        self.update_param_display()

    def on_saturation_change(self, value):
        """饱和度滑动条回调"""
        self.saturation = value / 100.0
        self.update_param_display()

    def on_wb_change(self, value):
        """白平衡滑动条回调"""
        self.color_temp = value
        self.update_param_display()

    def on_gamma_change(self, value):
        """伽马滑动条回调"""
        self.gamma = value / 100.0
        self.update_param_display()

    def on_mask_toggle(self, value):
        """颜色掩码开关回调"""
        self.color_mask_enabled = bool(value)
        self.update_param_display()

    def on_color_type_change(self, value):
        """颜色类型回调"""
        self.color_mask_type = "Red" if value == 0 else "Blue"
        if self.color_mask_type == "Red":
            self.hue_range = [0, 10, 170, 180]
        else:
            self.hue_range = [100, 130]
        self.update_param_display()

    def on_sharpness_change(self, value):
        """锐化滑动条回调"""
        self.sharpness = value / 100.0
        self.update_param_display()

    def on_noise_change(self, value):
        """噪声抑制滑动条回调"""
        self.noise_reduction = value
        self.update_param_display()

    def auto_optimize(self, value):
        """一键优化功能"""
        if value == 1:
            # 暂时设置为0，避免重复触发
            cv2.setTrackbarPos("Auto Optimize", "Armor Plate Enhancer", 0)

            # 模拟获取当前帧
            ret, frame = self.cap.read()
            if ret:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                hist = cv2.calcHist([gray], [0], None, [256], [0, 256])
                overexposed = hist[-50:].sum() > 0.3 * gray.size

                if overexposed:
                    # 自动调整参数
                    cv2.setTrackbarPos("Brightness", "Armor Plate Enhancer", -40)
                    cv2.setTrackbarPos("Gamma", "Armor Plate Enhancer", 70)
                    cv2.setTrackbarPos("Saturation", "Armor Plate Enhancer", 180)
                    cv2.setTrackbarPos("Color Mask", "Armor Plate Enhancer", 1)
                    print("【优化完成】已自动调整参数解决过曝问题")
                else:
                    print("画面未检测到过曝，无需优化")

    def adjust_brightness_contrast(self, img, brightness, contrast):
        """调整亮度和对比度"""
        adjusted = cv2.convertScaleAbs(img, alpha=contrast, beta=brightness * 0.5)
        return adjusted

    def adjust_gamma(self, img, gamma):
        """伽马校正"""
        if gamma == 1.0:
            return img

        inv_gamma = 1.0 / gamma
        table = np.array([((i / 255.0) ** inv_gamma) * 255 for i in range(256)]).astype("uint8")
        return cv2.LUT(img, table)

    def adjust_saturation(self, img, saturation):
        """调整饱和度"""
        if saturation == 1.0:
            return img

        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        hsv[:, :, 1] = np.clip(hsv[:, :, 1] * saturation, 0, 255).astype(np.uint8)
        return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

    def adjust_white_balance(self, img, temperature):
        """白平衡调整（模拟色温）"""
        if temperature == 6500:
            return img

        # 简化实现：色温越高越偏蓝，越低越偏黄
        if temperature < 6500:  # 暖色调 (黄)
            blue_gain = 1.0 + (6500 - temperature) / 5000
            red_gain = 1.0 - (6500 - temperature) / 10000
        else:  # 冷色调 (蓝)
            blue_gain = 1.0 - (temperature - 6500) / 10000
            red_gain = 1.0 + (temperature - 6500) / 5000

        # 应用增益
        b, g, r = cv2.split(img)
        b = np.clip(b * blue_gain, 0, 255).astype(np.uint8)
        r = np.clip(r * red_gain, 0, 255).astype(np.uint8)
        return cv2.merge((b, g, r))

    def apply_color_mask(self, img, color_type):
        """应用颜色掩码突出红/蓝色"""
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

        if color_type == "Red":
            # 红色在HSV中跨边界
            lower1 = np.array([0, self.sat_val_thresholds[0], self.sat_val_thresholds[1]])
            upper1 = np.array([10, 255, 255])
            lower2 = np.array([170, self.sat_val_thresholds[0], self.sat_val_thresholds[1]])
            upper2 = np.array([180, 255, 255])

            mask1 = cv2.inRange(hsv, lower1, upper1)
            mask2 = cv2.inRange(hsv, lower2, upper2)
            mask = cv2.bitwise_or(mask1, mask2)
        else:  # Blue
            lower = np.array([100, self.sat_val_thresholds[0], self.sat_val_thresholds[1]])
            upper = np.array([130, 255, 255])
            mask = cv2.inRange(hsv, lower, upper)

        # 创建掩码效果：只保留目标颜色，其他区域变灰
        result = img.copy()
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        gray = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

        # 将掩码区域放回原色
        result = np.where(mask[:, :, np.newaxis] == 255, img, gray)
        return result

    def sharpen_image(self, img, strength):
        """图像锐化"""
        if strength == 0:
            return img

        # 创建锐化核
        kernel = np.array([[-1, -1, -1],
                           [-1, 8 + strength * 5, -1],
                           [-1, -1, -1]])
        return cv2.filter2D(img, -1, kernel)

    def process_frame(self, frame):
        """应用所有增强参数到帧"""
        # 1. 白平衡调整
        frame = self.adjust_white_balance(frame, self.color_temp)

        # 2. 亮度/对比度调整
        frame = self.adjust_brightness_contrast(frame, self.brightness, self.contrast)

        # 3. 伽马校正
        frame = self.adjust_gamma(frame, self.gamma)

        # 4. 饱和度调整
        frame = self.adjust_saturation(frame, self.saturation)

        # 5. 颜色掩码
        if self.color_mask_enabled:
            frame = self.apply_color_mask(frame, self.color_mask_type)

        # 6. 锐化
        if self.sharpness > 0:
            frame = self.sharpen_image(frame, self.sharpness)

        # 7. 噪声抑制
        if self.noise_reduction > 0:
            frame = cv2.fastNlMeansDenoisingColored(
                frame, None,
                h=self.noise_reduction * 5,
                hColor=self.noise_reduction * 5,
                templateWindowSize=7,
                searchWindowSize=21
            )

        return frame

    def run(self):
        """主循环"""
        while True:
            # 读取摄像头帧
            ret, frame = self.cap.read()
            if not ret:
                break

            # 处理帧
            processed = self.process_frame(frame)

            # 调整显示大小
            h, w = frame.shape[:2]
            display_width = int(w * 0.6)
            display_height = int(h * 0.6)

            frame = cv2.resize(frame, (display_width, display_height))
            processed = cv2.resize(processed, (display_width, display_height))

            # 创建水平拼接图像
            display_img = np.hstack((frame, processed))

            # 添加标签
            cv2.putText(display_img, "Original", (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            cv2.putText(display_img, "Processed", (display_width + 20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                        (255, 255, 255), 2)

            # 显示结果
            cv2.imshow("Armor Plate Enhancer", display_img)

            # 按Q退出
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        # 释放资源
        self.cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    print("装甲板灯条增强工具")
    print("按Q退出程序")
    print("一键优化功能：将'Auto Optimize'滑块拖到1，自动调整参数解决过曝问题")

    enhancer = ArmorPlateEnhancer()
    enhancer.run()