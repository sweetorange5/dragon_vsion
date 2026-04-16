import cv2
import numpy as np

# 使用摄像头作为输入源
video = cv2.VideoCapture(0)

# 检查摄像头是否成功打开
if not video.isOpened():
    print("无法打开摄像头")
    exit()

# 蓝色检测参数设置
MIN_ASPECT_RATIO_BLUE = 2.0  # 最小高宽比
MAX_ASPECT_RATIO_BLUE = 10.0  # 最大高宽比
# HSV颜色空间中蓝色的范围
lower_blue = np.array([40, 55, 120])
upper_blue = np.array([120, 255, 255])

# 红色检测参数设置
MIN_ASPECT_RATIO_RED = 2.0
MAX_ASPECT_RATIO_RED = 10.0
MIN_AREA_RED = 100  # 最小轮廓面积
# 已优化的HSV阈值
H_LOW, H_HIGH = 0, 180
S_LOW, S_HIGH = 0, 255
V_LOW, V_HIGH = 210, 255

while True:
    ret, img = video.read()
    if not ret:
        print("无法获取视频帧，退出...")
        break

    # 转换到HSV颜色空间
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    # ---------------------- 蓝色检测流程 ----------------------
    # 创建蓝色掩码
    blue_mask = cv2.inRange(hsv, lower_blue, upper_blue)

    # 形态学操作
    kernel = np.ones((5, 5), np.uint8)
    blue_mask = cv2.morphologyEx(blue_mask, cv2.MORPH_CLOSE, kernel)
    blue_mask = cv2.morphologyEx(blue_mask, cv2.MORPH_OPEN, kernel)
    blue_mask = cv2.GaussianBlur(blue_mask, (5, 5), 0)

    # 检测轮廓
    contours_blue, _ = cv2.findContours(
        image=blue_mask,
        mode=cv2.RETR_EXTERNAL,
        method=cv2.CHAIN_APPROX_SIMPLE
    )

    # 筛选有效蓝色轮廓
    valid_blue = []
    for cont in contours_blue:
        area = cv2.contourArea(cont)
        if area < 100:
            continue

        x, y, w, h = cv2.boundingRect(cont)
        if w == 0:
            continue

        aspect_ratio = h / w
        if MIN_ASPECT_RATIO_BLUE <= aspect_ratio <= MAX_ASPECT_RATIO_BLUE and h > w:
            valid_blue.append({
                'x': x, 'y': y, 'w': w, 'h': h,
                'area': area,
                'center_x': x + w / 2,
                'center_y': y + h / 2
            })

    # 寻找最佳蓝色匹配对并绘制
    if len(valid_blue) >= 2:
        valid_blue.sort(key=lambda c: c['area'], reverse=True)
        best_pair_blue = None
        min_area_diff_blue = float('inf')

        for i in range(len(valid_blue) - 1):
            for j in range(i + 1, len(valid_blue)):
                area_diff = abs(valid_blue[i]['area'] - valid_blue[j]['area'])
                if area_diff < min_area_diff_blue:
                    min_area_diff_blue = area_diff
                    best_pair_blue = (i, j)

        if best_pair_blue:
            i, j = best_pair_blue
            c1, c2 = valid_blue[i], valid_blue[j]

            # 绘制蓝色区域边框（蓝色）
            cv2.rectangle(img, (c1['x'], c1['y']),
                          (c1['x'] + c1['w'], c1['y'] + c1['h']), (255, 0, 0), 2)
            cv2.rectangle(img, (c2['x'], c2['y']),
                          (c2['x'] + c2['w'], c2['y'] + c2['h']), (255, 0, 0), 2)

            # 绘制蓝色连接多边形（绿色）
            point1 = [c1['center_x'], c1['y']]
            point2 = [c1['center_x'], c1['y'] + c1['h']]
            point3 = [c2['center_x'], c2['y']]
            point4 = [c2['center_x'], c2['y'] + c2['h']]

            pts_blue = np.array([point1, point2, point4, point3], np.int32)
            pts_blue = pts_blue.reshape((-1, 1, 2))
            cv2.polylines(img, [pts_blue], True, (0, 255, 0), 2)

    # ---------------------- 红色检测流程 ----------------------
    # 创建红色掩码
    red_mask = cv2.inRange(hsv, np.array([H_LOW, S_LOW, V_LOW]), np.array([H_HIGH, S_HIGH, V_HIGH]))

    # 形态学操作
    kernel = np.ones((5, 5), np.uint8)
    red_mask = cv2.morphologyEx(red_mask, cv2.MORPH_CLOSE, kernel)
    red_mask = cv2.morphologyEx(red_mask, cv2.MORPH_OPEN, kernel)
    red_mask = cv2.GaussianBlur(red_mask, (5, 5), 0)

    # 检测轮廓
    contours_red, _ = cv2.findContours(red_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    # 筛选有效红色轮廓
    valid_red = []
    for cont in contours_red:
        area = cv2.contourArea(cont)
        if area < MIN_AREA_RED:
            continue

        x, y, w, h = cv2.boundingRect(cont)
        if w == 0:
            continue

        aspect = h / w
        if MIN_ASPECT_RATIO_RED <= aspect <= MAX_ASPECT_RATIO_RED:
            cx, cy = x + w / 2, y + h / 2
            valid_red.append((x, y, w, h, area, cx, cy))

    # 寻找最佳红色匹配对并绘制
    if len(valid_red) >= 2:
        valid_red.sort(key=lambda c: c[4], reverse=True)
        min_diff_red, best_pair_red = float('inf'), None

        for i in range(len(valid_red) - 1):
            for j in range(i + 1, len(valid_red)):
                diff = abs(valid_red[i][4] - valid_red[j][4])
                if diff < min_diff_red:
                    min_diff_red, best_pair_red = diff, (i, j)

        if best_pair_red:
            c1, c2 = valid_red[best_pair_red[0]], valid_red[best_pair_red[1]]
            # 绘制红色区域边框（红色）
            cv2.rectangle(img, (c1[0], c1[1]), (c1[0] + c1[2], c1[1] + c1[3]), (0, 0, 255), 2)
            cv2.rectangle(img, (c2[0], c2[1]), (c2[0] + c2[2], c2[1] + c2[3]), (0, 0, 255), 2)
            # 绘制红色连接多边形（黄色）
            pts_red = np.array([
                [c1[5], c1[1]], [c1[5], c1[1] + c1[3]],
                [c2[5], c2[1] + c2[3]], [c2[5], c2[1]]
            ], np.int32).reshape((-1, 1, 2))
            cv2.polylines(img, [pts_red], True, (0, 255, 255), 2)

    # 显示结果（保留原代码显示特性）
    cv2.imshow('Detection Result', img)
    cv2.imshow('Blue Mask', blue_mask)  # 保留蓝色掩码窗口

    # 按q退出
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# 释放资源
video.release()
cv2.destroyAllWindows()