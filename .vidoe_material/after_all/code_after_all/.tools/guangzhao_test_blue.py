import cv2
import numpy as np
import json
import os


class BlueDetector:
    def __init__(self, source=0):
        self.source = source  # .originally=摄像头, 或视频路径
        self.cap = cv2.VideoCapture(source)
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        # 蓝色的默认HSV参数（优化初始值）
        self.params = {
            "H_low": 90, "H_high": 130,  # 蓝色的H值范围
            "S_low": 50, "S_high": 255,
            "V_low": 50, "V_high": 255
        }
        self.load_params()

    def load_params(self, filename="blue_params.json"):
        """加载已保存的蓝色参数"""
        if os.path.exists(filename):
            with open(filename, 'r') as f:
                self.params = json.load(f)
                print(f"✅ 已加载蓝色参数: {filename}")

    def save_params(self, filename="blue_params.json"):
        """保存当前蓝色参数"""
        with open(filename, 'w') as f:
            json.dump(self.params, f, indent=2)
        print(f"💾 蓝色参数已保存至 {filename}")

    def create_trackbars(self):
        """创建滑动条"""
        cv2.namedWindow('Blue Mask', cv2.WINDOW_NORMAL)
        cv2.resizeWindow('Blue Mask', 800, 600)

        # 创建滑动条
        cv2.createTrackbar('H_low', 'Blue Mask', self.params["H_low"], 180, lambda x: None)
        cv2.createTrackbar('H_high', 'Blue Mask', self.params["H_high"], 180, lambda x: None)
        cv2.createTrackbar('S_low', 'Blue Mask', self.params["S_low"], 255, lambda x: None)
        cv2.createTrackbar('S_high', 'Blue Mask', self.params["S_high"], 255, lambda x: None)
        cv2.createTrackbar('V_low', 'Blue Mask', self.params["V_low"], 255, lambda x: None)
        cv2.createTrackbar('V_high', 'Blue Mask', self.params["V_high"], 255, lambda x: None)

        # 添加操作按钮
        cv2.createTrackbar('Save', 'Blue Mask', 0, 1, lambda x: self.save_params() if x == 1 else None)

    def run(self):
        self.create_trackbars()

        while True:
            ret, frame = self.cap.read()
            if not ret:
                break

            # 获取滑动条值
            self.params["H_low"] = cv2.getTrackbarPos('H_low', 'Blue Mask')
            self.params["H_high"] = cv2.getTrackbarPos('H_high', 'Blue Mask')
            self.params["S_low"] = cv2.getTrackbarPos('S_low', 'Blue Mask')
            self.params["S_high"] = cv2.getTrackbarPos('S_high', 'Blue Mask')
            self.params["V_low"] = cv2.getTrackbarPos('V_low', 'Blue Mask')
            self.params["V_high"] = cv2.getTrackbarPos('V_high', 'Blue Mask')

            # 处理帧
            hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

            # 创建蓝色掩码
            lower_blue = np.array([self.params["H_low"], self.params["S_low"], self.params["V_low"]])
            upper_blue = np.array([self.params["H_high"], self.params["S_high"], self.params["V_high"]])
            mask = cv2.inRange(hsv, lower_blue, upper_blue)

            # 形态学处理，去除噪声
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

            # 将单通道掩码转换为三通道以便显示文字
            mask_rgb = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)

            # 显示当前参数值
            param_text = f"H: {self.params['H_low']}-{self.params['H_high']} S: {self.params['S_low']}-{self.params['S_high']} V: {self.params['V_low']}-{self.params['V_high']}"
            cv2.putText(mask_rgb, param_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

            # 显示掩码结果
            cv2.imshow('Blue Mask', mask_rgb)

            # 检查窗口是否被关闭
            if cv2.getWindowProperty('Blue Mask', cv2.WND_PROP_VISIBLE) < 1:
                self.save_params()  # 窗口关闭时保存参数
                break

            # 检查键盘输入
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                self.save_params()  # 按q退出时也保存参数
                break
            elif key == ord('s'):
                self.save_params()  # 按s手动保存参数
            elif key == ord('r'):
                # 重置参数为默认值
                self.params = {
                    "H_low": 90, "H_high": 130,
                    "S_low": 50, "S_high": 255,
                    "V_low": 50, "V_high": 255
                }
                print("🔄 参数已重置为默认值")

        self.cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    # 使用摄像头
    detector = BlueDetector(0)

    # 或使用视频文件
    # detector = BlueDetector("blue_objects_video.mp4")

    detector.run()
