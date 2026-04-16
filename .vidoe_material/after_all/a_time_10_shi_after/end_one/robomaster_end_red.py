import cv2
import numpy as np

# 摄像头初始化
video = cv2.VideoCapture(0)
if not video.isOpened():
    print("无法打开摄像头")
    exit()

# 核心参数（使用已优化的阈值）
MIN_ASPECT_RATIO = 2.0
MAX_ASPECT_RATIO = 10.0
MIN_AREA = 100  # 最小轮廓面积
# 已优化的HSV阈值
H_LOW, H_HIGH = 0, 180
S_LOW, S_HIGH = 0, 255
V_LOW, V_HIGH = 210, 255

while True:
    ret, img = video.read()
    if not ret:
        print("无法获取视频帧，退出...")
        break

    # 颜色空间转换与掩码生成
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array([H_LOW, S_LOW, V_LOW]), np.array([H_HIGH, S_HIGH, V_HIGH]))

    # 形态学处理
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.GaussianBlur(mask, (5, 5), 0)
    cv2.imshow('mask', mask)

    # 轮廓检测
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    # 筛选有效轮廓
    valid = []
    for cont in contours:
        area = cv2.contourArea(cont)
        if area < MIN_AREA:
            continue

        x, y, w, h = cv2.boundingRect(cont)
        if w == 0:
            continue

        aspect = h / w
        if MIN_ASPECT_RATIO <= aspect <= MAX_ASPECT_RATIO:
            cx, cy = x + w / 2, y + h / 2
            valid.append((x, y, w, h, area, cx, cy))

    # 寻找最佳匹配对并绘制
    if len(valid) >= 2:
        valid.sort(key=lambda c: c[4], reverse=True)
        min_diff, best_pair = float('inf'), None

        for i in range(len(valid) - 1):
            for j in range(i + 1, len(valid)):
                diff = abs(valid[i][4] - valid[j][4])
                if diff < min_diff:
                    min_diff, best_pair = diff, (i, j)

        if best_pair:
            c1, c2 = valid[best_pair[0]], valid[best_pair[1]]
            # 绘制矩形
            cv2.rectangle(img, (c1[0], c1[1]), (c1[0] + c1[2], c1[1] + c1[3]), (255, 0, 0), 2)
            cv2.rectangle(img, (c2[0], c2[1]), (c2[0] + c2[2], c2[1] + c2[3]), (255, 0, 0), 2)
            # 绘制多边形
            pts = np.array([
                [c1[5], c1[1]], [c1[5], c1[1] + c1[3]],
                [c2[5], c2[1] + c2[3]], [c2[5], c2[1]]
            ], np.int32).reshape((-1, 1, 2))
            cv2.polylines(img, [pts], True, (0, 255, 0), 2)

    # 仅保留摄像头检测结果窗口
    cv2.imshow('Camera View', img)

    # 按q退出
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# 释放资源
video.release()
cv2.destroyAllWindows()
