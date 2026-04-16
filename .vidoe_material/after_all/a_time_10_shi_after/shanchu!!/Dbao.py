import cv2
import numpy as np

def software_exposure_adjust():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("无法打开摄像头！")
        return

    brightness = 0  # 初始亮度补偿值（范围可自定义）
    step = 5        # 每次调整的步长
    print("按 'w' 增加亮度 | 按 's' 降低亮度 | 按 'q' 退出")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # 软件模拟曝光：调整图像亮度
        # 公式：new_pixel = pixel + brightness，需避免溢出（0-255）
        adjusted_frame = cv2.convertScaleAbs(frame, alpha=1, beta=brightness)

        # 显示当前亮度值
        cv2.putText(adjusted_frame, f"Brightness: {brightness}",
                    (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.imshow("Software Exposure Adjust", adjusted_frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('w'):
            brightness += step
        elif key == ord('s'):
            brightness -= step

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    software_exposure_adjust()