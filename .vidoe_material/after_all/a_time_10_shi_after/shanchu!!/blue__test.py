import cv2
import numpy as np

# 使用摄像头作为输入源
video = cv2.VideoCapture(0)

# 检查摄像头是否成功打开
if not video.isOpened():
    print("无法打开摄像头")
    exit()

# 参数设置
MIN_ASPECT_RATIO = 2.0  # 最小高宽比
MAX_ASPECT_RATIO = 10.0  # 最大高宽比

# HSV颜色空间中蓝色的范围（可根据实际蓝色调整）
# 低蓝光条件
lower_blue = np.array([80, 50, 120])
# 高蓝光条件
upper_blue = np.array([140, 230, 255])

while True:
    ret, img = video.read()
    if not ret:
        print("无法获取视频帧，退出...")
        break

    # 转换到HSV颜色空间（更适合颜色检测）
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    # 创建蓝色掩码：只保留蓝色区域
    blue_mask = cv2.inRange(hsv, lower_blue, upper_blue)

    # 对掩码进行形态学操作，去除噪点并增强蓝色区域
    kernel = np.ones((5, 5), np.uint8)
    blue_mask = cv2.morphologyEx(blue_mask, cv2.MORPH_CLOSE, kernel)  # 填充空洞
    blue_mask = cv2.morphologyEx(blue_mask, cv2.MORPH_OPEN, kernel)  # 去除噪点

    # 高斯滤波进一步平滑
    blue_mask = cv2.GaussianBlur(blue_mask, (5, 5), 0)

    # 在蓝色掩码上检测轮廓（只处理蓝色区域）
    contours, _ = cv2.findContours(
        image=blue_mask,
        mode=cv2.RETR_EXTERNAL,  # 只检测外轮廓
        method=cv2.CHAIN_APPROX_SIMPLE
    )

    # 筛选符合条件的蓝色轮廓（宽高比+蓝色区域）
    valid_contours = []
    for cont in contours:
        # 计算轮廓面积，过滤过小的区域
        area = cv2.contourArea(cont)
        if area < 100:  # 最小面积过滤（避免小光斑）
            continue

        x, y, w, h = cv2.boundingRect(cont)
        if w == 0:
            continue

        # 计算宽高比
        aspect_ratio = h / w

        # 宽高比筛选
        if MIN_ASPECT_RATIO <= aspect_ratio <= MAX_ASPECT_RATIO and h > w:
            valid_contours.append({
                'x': x, 'y': y, 'w': w, 'h': h,
                'area': area,
                'center_x': x + w / 2,
                'center_y': y + h / 2
            })

    # 寻找最匹配的一对蓝色区域
    if len(valid_contours) >= 2:
        valid_contours.sort(key=lambda c: c['area'], reverse=True)
        best_pair = None
        min_area_diff = float('inf')

        for i in range(len(valid_contours) - 1):
            for j in range(i + 1, len(valid_contours)):
                area_diff = abs(valid_contours[i]['area'] - valid_contours[j]['area'])
                if area_diff < min_area_diff:
                    min_area_diff = area_diff
                    best_pair = (i, j)

        if best_pair:
            i, j = best_pair
            c1, c2 = valid_contours[i], valid_contours[j]

            # 绘制蓝色区域边框
            cv2.rectangle(img, (c1['x'], c1['y']),
                          (c1['x'] + c1['w'], c1['y'] + c1['h']), (255, 0, 0), 2)
            cv2.rectangle(img, (c2['x'], c2['y']),
                          (c2['x'] + c2['w'], c2['y'] + c2['h']), (255, 0, 0), 2)

            # 绘制连接多边形
            point1 = [c1['center_x'], c1['y']]
            point2 = [c1['center_x'], c1['y'] + c1['h']]
            point3 = [c2['center_x'], c2['y']]
            point4 = [c2['center_x'], c2['y'] + c2['h']]

            pts = np.array([point1, point2, point4, point3], np.int32)
            pts = pts.reshape((-1, 1, 2))
            cv2.polylines(img, [pts], True, (0, 255, 0), 2)

    # 显示结果和蓝色掩码（方便调试）
    cv2.imshow('Blue Detection Result', img)
    cv2.imshow('Blue Mask', blue_mask)  # 显示蓝色区域掩码

    # 按q退出
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# 释放资源
video.release()
cv2.destroyAllWindows()
