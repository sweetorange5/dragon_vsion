import cv2
import numpy as np
import json
import os


class HSV_Tuner:
    def __init__(self, source=0):
        self.source = source  # .originally=摄像头, 或视频路径
        self.cap = cv2.VideoCapture(source)
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        # 默认参数（已删除H_low1和H_high1）
        self.params = {
            "H_low2": 160, "H_high2": 180,
            "S_low": 150, "S_high": 255,
            "V_low": 150, "V_high": 255
        }
        self.load_params()

    def load_params(self, filename="hsv_params.json"):
        """加载已保存的参数"""
        if os.path.exists(filename):
            with open(filename, 'r') as f:
                loaded_params = json.load(f)
                # 只保留需要的参数，过滤已删除的参数
                for key in self.params.keys():
                    if key in loaded_params:
                        self.params[key] = loaded_params[key]
                print(f"✅ 已加载参数: {filename}")

    def save_params(self, filename="hsv_params.json"):
        """保存当前参数"""
        with open(filename, 'w') as f:
            json.dump(self.params, f, indent=2)
        print(f"💾 参数已保存至 {filename}")

    def create_trackbars(self):
        """创建滑动条（已移除H_low1和H_high1的滑动条）"""
        cv2.namedWindow('HSV Tuner', cv2.WINDOW_NORMAL)
        cv2.resizeWindow('HSV Tuner', 1200, 800)

        # 创建滑动条（只保留需要的参数）
        cv2.createTrackbar('H_low2', 'HSV Tuner', self.params["H_low2"], 180, lambda x: None)
        cv2.createTrackbar('H_high2', 'HSV Tuner', self.params["H_high2"], 180, lambda x: None)
        cv2.createTrackbar('S_low', 'HSV Tuner', self.params["S_low"], 255, lambda x: None)
        cv2.createTrackbar('S_high', 'HSV Tuner', self.params["S_high"], 255, lambda x: None)
        cv2.createTrackbar('V_low', 'HSV Tuner', self.params["V_low"], 255, lambda x: None)
        cv2.createTrackbar('V_high', 'HSV Tuner', self.params["V_high"], 255, lambda x: None)

        # 添加操作按钮
        cv2.createTrackbar('Save', 'HSV Tuner', 0, 1, lambda x: self.save_params() if x == 1 else None)

    def run(self):
        self.create_trackbars()

        while True:
            ret, frame = self.cap.read()
            if not ret:
                break

            # 获取滑动条值（已移除H_low1和H_high1的获取）
            self.params["H_low2"] = cv2.getTrackbarPos('H_low2', 'HSV Tuner')
            self.params["H_high2"] = cv2.getTrackbarPos('H_high2', 'HSV Tuner')
            self.params["S_low"] = cv2.getTrackbarPos('S_low', 'HSV Tuner')
            self.params["S_high"] = cv2.getTrackbarPos('S_high', 'HSV Tuner')
            self.params["V_low"] = cv2.getTrackbarPos('V_low', 'HSV Tuner')
            self.params["V_high"] = cv2.getTrackbarPos('V_high', 'HSV Tuner')

            # 处理帧
            hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

            # 创建掩码（只使用一组H范围）
            mask = cv2.inRange(hsv,
                               np.array([self.params["H_low2"], self.params["S_low"], self.params["V_low"]]),
                               np.array([self.params["H_high2"], self.params["S_high"], self.params["V_high"]]))

            # 形态学处理
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 15))
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

            # 显示结果
            combined = np.zeros((self.height, self.width * 2, 3), dtype=np.uint8)
            combined[:, :self.width] = frame
            combined[:, self.width:] = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)

            cv2.putText(combined, "Original", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            cv2.putText(combined, "Mask", (self.width + 50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            cv2.imshow('HSV Tuner', combined)

            # 检查窗口是否被关闭
            if cv2.getWindowProperty('HSV Tuner', cv2.WND_PROP_VISIBLE) < 1:
                self.save_params()  # 窗口关闭时保存参数
                break

            # 检查键盘输入
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                self.save_params()  # 按q退出时也保存参数
                break
            elif key == ord('s'):
                self.save_params()  # 按s手动保存参数

        self.cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    # 使用摄像头
    tuner = HSV_Tuner(0)

    # 或使用视频文件
    # tuner = HSV_Tuner("test_video.mp4")

    tuner.run()
