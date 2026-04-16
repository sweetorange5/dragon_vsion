import cv2
import numpy as np

# 使用摄像头作为输入源
video = cv2.VideoCapture(0)

# 检查摄像头是否成功打开
if not video.isOpened():
    print("无法打开摄像头")
    exit()

# 蓝色检测参数设置（收紧筛选条件）
MIN_ASPECT_RATIO_BLUE = 2.0  # 提高最小高宽比，减少宽扁区域
MAX_ASPECT_RATIO_BLUE = 10.0  # 降低最大高宽比，减少过窄区域
MIN_AREA_BLUE = 100  # 增大最小面积，过滤小噪点
# HSV颜色空间中蓝色的范围（稍收紧）
lower_blue = np.array([50, 60, 130])
upper_blue = np.array([110, 255, 240])

# 红色检测参数设置
MIN_ASPECT_RATIO_RED = 2.0
MAX_ASPECT_RATIO_RED = 10.0
MIN_AREA_RED = 100
H_LOW, H_HIGH = 0, 180
S_LOW, S_HIGH = 0, 255
V_LOW, V_HIGH = 200, 255

# 统一框颜色
BOX_COLOR = (255, 0, 0)
POLY_COLOR = (0, 255, 0)

while True:
    ret, img = video.read()
    if not ret:
        print("无法获取视频帧，退出...")
        break

    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    kernel = np.ones((5, 5), np.uint8)

    # ---------------------- 蓝色检测流程 ----------------------
    blue_mask = cv2.inRange(hsv, lower_blue, upper_blue)
    # 增强形态学处理，减少噪点
    blue_mask = cv2.morphologyEx(blue_mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    blue_mask = cv2.morphologyEx(blue_mask, cv2.MORPH_OPEN, kernel, iterations=2)
    blue_mask = cv2.GaussianBlur(blue_mask, (7, 7), 0)  # 增大模糊核

    contours_blue, _ = cv2.findContours(blue_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    valid_blue = []
    for cont in contours_blue:
        area = cv2.contourArea(cont)
        if area < MIN_AREA_BLUE:
            continue

        x, y, w, h = cv2.boundingRect(cont)
        if w == 0 or h < 30:  # 增加最小高度限制
            continue

        aspect_ratio = h / w
        # 更严格的宽高比筛选
        if MIN_ASPECT_RATIO_BLUE <= aspect_ratio <= MAX_ASPECT_RATIO_BLUE and h > w * 2:
            valid_blue.append({
                'x': x, 'y': y, 'w': w, 'h': h,
                'area': area,
                'center_x': x + w / 2,
                'center_y': y + h / 2
            })

    # 限制最多处理前3个轮廓，减少无效匹配
    if len(valid_blue) >= 2:
        valid_blue = valid_blue[:3]
        valid_blue.sort(key=lambda c: c['area'], reverse=True)
        best_pair_blue = None
        min_area_diff_blue = float('inf')

        for i in range(len(valid_blue) - 1):
            for j in range(i + 1, len(valid_blue)):
                area_diff = abs(valid_blue[i]['area'] - valid_blue[j]['area'])
                # 增加面积差比例限制
                if area_diff < min_area_diff_blue and area_diff < valid_blue[i]['area'] * 0.4:
                    min_area_diff_blue = area_diff
                    best_pair_blue = (i, j)

        if best_pair_blue:
            i, j = best_pair_blue
            c1, c2 = valid_blue[i], valid_blue[j]
            cv2.rectangle(img, (c1['x'], c1['y']),
                          (c1['x'] + c1['w'], c1['y'] + c1['h']), BOX_COLOR, 2)
            cv2.rectangle(img, (c2['x'], c2['y']),
                          (c2['x'] + c2['w'], c2['y'] + c2['h']), BOX_COLOR, 2)

            pts_blue = np.array([
                [c1['center_x'], c1['y']], [c1['center_x'], c1['y'] + c1['h']],
                [c2['center_x'], c2['y'] + c2['h']], [c2['center_x'], c2['y']]
            ], np.int32).reshape((-1, 1, 2))
            cv2.polylines(img, [pts_blue], True, POLY_COLOR, 2)

    # ---------------------- 红色检测流程 ----------------------
    red_mask = cv2.inRange(hsv, np.array([H_LOW, S_LOW, V_LOW]), np.array([H_HIGH, S_HIGH, V_HIGH]))
    red_mask = cv2.morphologyEx(red_mask, cv2.MORPH_CLOSE, kernel)
    red_mask = cv2.morphologyEx(red_mask, cv2.MORPH_OPEN, kernel)
    red_mask = cv2.GaussianBlur(red_mask, (5, 5), 0)

    contours_red, _ = cv2.findContours(red_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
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
            cv2.rectangle(img, (c1[0], c1[1]), (c1[0] + c1[2], c1[1] + c1[3]), BOX_COLOR, 2)
            cv2.rectangle(img, (c2[0], c2[1]), (c2[0] + c2[2], c2[1] + c2[3]), BOX_COLOR, 2)
            pts_red = np.array([
                [c1[5], c1[1]], [c1[5], c1[1] + c1[3]],
                [c2[5], c2[1] + c2[3]], [c2[5], c2[1]]
            ], np.int32).reshape((-1, 1, 2))
            cv2.polylines(img, [pts_red], True, POLY_COLOR, 2)

    cv2.imshow('Detection Result', img)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

video.release()
cv2.destroyAllWindows()