import cv2
import numpy as np


def nothing(x):
    pass


def create_hsv_tuner():
    # 创建窗口
    cv2.namedWindow('HSV Tuner')
    cv2.namedWindow('Mask Result')

    # 创建滑动条用于调整HSV阈值
    # H范围：.originally-179，S和V范围：.originally-255
    cv2.createTrackbar('H Lower', 'HSV Tuner', 100, 179, nothing)
    cv2.createTrackbar('H Upper', 'HSV Tuner', 130, 179, nothing)
    cv2.createTrackbar('S Lower', 'HSV Tuner', 50, 255, nothing)
    cv2.createTrackbar('S Upper', 'HSV Tuner', 255, 255, nothing)
    cv2.createTrackbar('V Lower', 'HSV Tuner', 50, 255, nothing)
    cv2.createTrackbar('V Upper', 'HSV Tuner', 255, 255, nothing)

    # 打开摄像头
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("无法打开摄像头")
        return

    print("使用说明：")
    print("1. 调整滑动条，使右侧掩码窗口中只显示目标蓝色物体")
    print("2. 最佳状态是目标清晰显示，背景尽可能少显示")
    print("3. 按 's' 保存当前阈值")
    print("4. 按 'q' 退出程序")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("无法获取帧")
            break

        # 水平翻转，使画面更自然（镜像效果）
        frame = cv2.flip(frame, 1)

        # 转换到HSV颜色空间
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

        # 获取当前滑动条值
        h_low = cv2.getTrackbarPos('H Lower', 'HSV Tuner')
        h_high = cv2.getTrackbarPos('H Upper', 'HSV Tuner')
        s_low = cv2.getTrackbarPos('S Lower', 'HSV Tuner')
        s_high = cv2.getTrackbarPos('S Upper', 'HSV Tuner')
        v_low = cv2.getTrackbarPos('V Lower', 'HSV Tuner')
        v_high = cv2.getTrackbarPos('V Upper', 'HSV Tuner')

        # 创建掩码
        lower = np.array([h_low, s_low, v_low])
        upper = np.array([h_high, s_high, v_high])
        mask = cv2.inRange(hsv, lower, upper)

        # 应用形态学操作，与原检测代码保持一致
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 25))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

        # 在原始帧上叠加掩码结果，便于对比
        result = cv2.bitwise_and(frame, frame, mask=mask)

        # 显示当前阈值参数
        param_text = f"H: {h_low}-{h_high}  S: {s_low}-{s_high}  V: {v_low}-{v_high}"
        cv2.putText(frame, param_text, (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        # 显示操作提示
        help_text = "按 's' 保存 | 按 'q' 退出"
        cv2.putText(frame, help_text, (10, frame.shape[0] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        # 显示窗口
        cv2.imshow('HSV Tuner', frame)
        cv2.imshow('Mask Result', mask)

        # 键盘事件处理
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('s'):
            # 保存当前阈值
            with open('best_hsv_values.txt', 'w') as f:
                f.write(f"LOWER_BLUE = np.array([{h_low}, {s_low}, {v_low}])\n")
                f.write(f"UPPER_BLUE = np.array([{h_high}, {s_high}, {v_high}])\n")
            print(f"已保存阈值: H[{h_low}-{h_high}], S[{s_low}-{s_high}], V[{v_low}-{v_high}]")
            print("文件保存为: best_hsv_values.txt")

    # 释放资源
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    create_hsv_tuner()
