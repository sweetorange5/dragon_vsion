import cv2
import numpy as np
import time

# 使用摄像头作为输入源
video = cv2.VideoCapture(0)

# 检查摄像头是否成功打开
if not video.isOpened():
    print("无法打开摄像头")
    exit()

# ---------------------- 装甲板物理尺寸参数 ----------------------
LIGHT_PHYSICAL_LENGTH = 55  # 单个灯条物理长度（mm）
ARMOR_PHYSICAL_SPACING = 135  # 同装甲板灯条间距（mm）
SPACING_TOLERANCE = 0.1  # 误差容忍度±10%
MIN_STANDARD_RATIO = (ARMOR_PHYSICAL_SPACING / LIGHT_PHYSICAL_LENGTH) * (1 - SPACING_TOLERANCE)
MAX_STANDARD_RATIO = (ARMOR_PHYSICAL_SPACING / LIGHT_PHYSICAL_LENGTH) * (1 + SPACING_TOLERANCE)

# ---------------------- 新增：角度判断参数 ----------------------
MAX_ANGLE_WITH_HORIZONTAL = 40  # 与水平方向的最大允许夹角（°）

# 蓝色检测参数
MIN_ASPECT_RATIO_BLUE = 2.0
MAX_ASPECT_RATIO_BLUE = 10.0
MIN_AREA_BLUE = 150
MIN_HEIGHT_BLUE = 25
lower_blue = np.array([45, 5, 205])
upper_blue = np.array([130, 160, 255])
DILATE_KERNEL = np.ones((3, 7), np.uint8)
ERODE_KERNEL = np.ones((3, 3), np.uint8)

# 红色检测参数
MIN_ASPECT_RATIO_RED = 2.0
MAX_ASPECT_RATIO_RED = 10.0
MIN_AREA_RED = 100
H_LOW, H_HIGH = 0, 180
S_LOW, S_HIGH = 0, 255
V_LOW, V_HIGH = 210, 255

# 颜色标识
BOX_COLOR_BLUE = (255, 0, 0)
BOX_COLOR_RED = (0, 0, 255)
POLY_COLOR_BLUE = (255, 255, 0)
POLY_COLOR_RED = (0, 255, 255)

# ---------------------- 灯条计数相关参数 ----------------------
COUNT_INTERVAL = 5  # 5秒打印一次实时最优值
last_print_time = time.time()
blue_count_list = []  # 存储5秒内每帧的蓝色灯条数
red_count_list = []  # 存储5秒内每帧的红色灯条数

# ---------------------- 整个周期的统计列表 ----------------------
total_blue_best = []  # 存储每5秒的蓝色最优值
total_red_best = []  # 存储每5秒的红色最优值


# 计算众数（最优值，复用逻辑）
def get_mode(num_list):
    if not num_list:  # 列表为空时返回0
        return 0
    counts = np.bincount(num_list)
    return np.argmax(counts)


# 计算整个周期的最终灯条数（对每5秒最优值求众数）
def get_final_count(total_best_list):
    if not total_best_list:  # 无任何5秒统计数据
        return 0
    return get_mode(total_best_list)


# ---------------------- 新增：计算两点连线与水平方向的夹角（°） ----------------------
def calculate_angle_with_horizontal(pt1_x, pt1_y, pt2_x, pt2_y):
    """
    计算两点连线与水平方向（x轴正方向）的夹角，返回绝对值（.originally-90°）
    pt1: 第一个点坐标（x,y）
    pt2: 第二个点坐标（x,y）
    """
    # 计算x、y方向的差值
    dx = pt2_x - pt1_x  # x轴差值（水平方向）
    dy = pt2_y - pt1_y  # y轴差值（垂直方向）

    # 用arctan2计算弧度（处理dx=0的情况，避免除零错误）
    radian = np.arctan2(dy, dx)
    # 转换为角度，并取绝对值（确保夹角为0-90°）
    angle = abs(np.degrees(radian))

    # 若角度>90°，取其补角（因为夹角是最小角度，如120°等效于60°与水平方向的夹角）
    if angle > 90:
        angle = 180 - angle
    return angle


try:
    while True:
        ret, img = video.read()
        if not ret:
            print("无法获取视频帧，退出...")
            break

        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        kernel = np.ones((5, 5), np.uint8)
        blue_light_mask = np.zeros_like(img[:, :, 0], dtype=np.uint8)

        # ---------------------- 蓝色检测流程 ----------------------
        blue_mask = cv2.inRange(hsv, lower_blue, upper_blue)
        #cv2.imshow('blue', blue_mask)
        blue_mask = cv2.morphologyEx(blue_mask, cv2.MORPH_CLOSE, ERODE_KERNEL, iterations=1)
        blue_mask = cv2.dilate(blue_mask, DILATE_KERNEL, iterations=1)
        blue_mask = cv2.morphologyEx(blue_mask, cv2.MORPH_CLOSE, kernel, iterations=1)
        blue_mask = cv2.erode(blue_mask, ERODE_KERNEL, iterations=3)
        blue_mask = cv2.GaussianBlur(blue_mask, (5, 5), 1)
        cv2.imshow('blue_mask', blue_mask)

        contours_blue, _ = cv2.findContours(blue_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        valid_blue = []
        for cont in contours_blue:
            area = cv2.contourArea(cont)
            if area < MIN_AREA_BLUE:
                continue
            x, y, w, h = cv2.boundingRect(cont)
            if w == 0 or h < MIN_HEIGHT_BLUE:
                continue
            aspect_ratio = h / w
            if not (MIN_ASPECT_RATIO_BLUE <= aspect_ratio <= MAX_ASPECT_RATIO_BLUE and h > w * 1.5):
                continue
            rect_area = w * h
            solidity = area / rect_area if rect_area > 0 else 0
            if solidity < 0.4:
                continue
            valid_blue.append({
                'x': x, 'y': y, 'w': w, 'h': h,
                'area': area,
                'center_x': x + w / 2,
                'center_y': y + h / 2
            })

        # 记录当前帧蓝色灯条数
        current_blue_count = len(valid_blue)
        blue_count_list.append(current_blue_count)

        # 蓝色灯条配对（新增：角度判断）
        if len(valid_blue) >= 2:
            valid_blue.sort(key=lambda c: c['area'], reverse=True)
            valid_blue = valid_blue[:20]
            valid_pairs_blue = []
            for i in range(len(valid_blue) - 1):
                for j in range(i + 1, len(valid_blue)):
                    c1, c2 = valid_blue[i], valid_blue[j]

                    # 1. 面积差过滤（原有）
                    area_diff = abs(c1['area'] - c2['area'])
                    if area_diff >= c1['area'] * 0.4:
                        continue

                    # 2. 物理比例过滤（原有）
                    density1 = c1['h'] / LIGHT_PHYSICAL_LENGTH
                    density2 = c2['h'] / LIGHT_PHYSICAL_LENGTH
                    avg_density = (density1 + density2) / 2
                    if avg_density <= 0:
                        continue
                    pixel_dist = np.sqrt(
                        (c1['center_x'] - c2['center_x']) ** 2 + (c1['center_y'] - c2['center_y']) ** 2)
                    physical_dist = pixel_dist / avg_density
                    actual_ratio = physical_dist / LIGHT_PHYSICAL_LENGTH
                    if not (MIN_STANDARD_RATIO <= actual_ratio <= MAX_STANDARD_RATIO):
                        continue

                    # ---------------------- 新增3：角度过滤 ----------------------
                    # 计算两灯条中心点连线与水平方向的夹角
                    angle = calculate_angle_with_horizontal(
                        c1['center_x'], c1['center_y'],
                        c2['center_x'], c2['center_y']
                    )
                    # 夹角大于45°，排除该对灯条
                    if angle >= MAX_ANGLE_WITH_HORIZONTAL:
                        continue

                    valid_pairs_blue.append((area_diff, i, j))

            valid_pairs_blue.sort(key=lambda x: x[0])
            used_blue = [False] * len(valid_blue)
            for pair in valid_pairs_blue:
                _, i, j = pair
                if not used_blue[i] and not used_blue[j]:
                    c1, c2 = valid_blue[i], valid_blue[j]
                    cv2.rectangle(img, (c1['x'], c1['y']), (c1['x'] + c1['w'], c1['y'] + c1['h']), BOX_COLOR_BLUE, 2)
                    cv2.rectangle(img, (c2['x'], c2['y']), (c2['x'] + c2['w'], c2['y'] + c2['h']), BOX_COLOR_BLUE, 2)
                    pts_blue = np.array([
                        [c1['center_x'], c1['y']], [c1['center_x'], c1['y'] + c1['h']],
                        [c2['center_x'], c2['y'] + c2['h']], [c2['center_x'], c2['y']]
                    ], np.int32).reshape((-1, 1, 2))
                    cv2.polylines(img, [pts_blue], True, POLY_COLOR_BLUE, 2)
                    cv2.rectangle(blue_light_mask, (c1['x'] - 2, c1['y'] - 2),
                                  (c1['x'] + c1['w'] + 2, c1['y'] + c1['h'] + 2), 255, -1)
                    cv2.rectangle(blue_light_mask, (c2['x'] - 2, c2['y'] - 2),
                                  (c2['x'] + c2['w'] + 2, c2['y'] + c2['h'] + 2), 255, -1)
                    used_blue[i] = True
                    used_blue[j] = True
        cv2.imshow('Blue Armor Mask (To Exclude)', blue_light_mask)

        # ---------------------- 红色检测流程 ----------------------
        red_mask_raw = cv2.inRange(hsv, np.array([H_LOW, S_LOW, V_LOW]), np.array([H_HIGH, S_HIGH, V_HIGH]))
        red_mask = cv2.bitwise_and(red_mask_raw, cv2.bitwise_not(blue_light_mask))
        red_mask = cv2.morphologyEx(red_mask, cv2.MORPH_CLOSE, kernel)
        red_mask = cv2.morphologyEx(red_mask, cv2.MORPH_OPEN, kernel)
        red_mask = cv2.GaussianBlur(red_mask, (5, 5), 0)
        #cv2.imshow('Red Mask', red_mask)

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
                valid_red.append((x, y, w, h, area, cx, cy))  # 元组：索引5=center_x，6=center_y

        # 记录当前帧红色灯条数
        current_red_count = len(valid_red)
        red_count_list.append(current_red_count)

        # 红色灯条配对（新增：角度判断）
        if len(valid_red) >= 2:
            valid_red.sort(key=lambda c: c[4], reverse=True)
            valid_red = valid_red[:20]
            valid_pairs_red = []
            for i in range(len(valid_red) - 1):
                for j in range(i + 1, len(valid_red)):
                    c1, c2 = valid_red[i], valid_red[j]

                    # 1. 面积差过滤（原有）
                    area_diff = abs(c1[4] - c2[4])
                    if area_diff >= c1[4] * 0.4:
                        continue

                    # 2. 物理比例过滤（原有）
                    density1 = c1[3] / LIGHT_PHYSICAL_LENGTH  # c1[3]是h（高度）
                    density2 = c2[3] / LIGHT_PHYSICAL_LENGTH
                    avg_density = (density1 + density2) / 2
                    if avg_density <= 0:
                        continue
                    # c1[5]=center_x，c1[6]=center_y（元组索引）
                    pixel_dist = np.sqrt((c1[5] - c2[5]) ** 2 + (c1[6] - c2[6]) ** 2)
                    physical_dist = pixel_dist / avg_density
                    actual_ratio = physical_dist / LIGHT_PHYSICAL_LENGTH
                    if not (MIN_STANDARD_RATIO <= actual_ratio <= MAX_STANDARD_RATIO):
                        continue

                    # ---------------------- 新增3：角度过滤 ----------------------
                    angle = calculate_angle_with_horizontal(
                        c1[5], c1[6],  # c1的中心点（x,y）
                        c2[5], c2[6]  # c2的中心点（x,y）
                    )
                    if angle >= MAX_ANGLE_WITH_HORIZONTAL:
                        continue

                    valid_pairs_red.append((area_diff, i, j))

            valid_pairs_red.sort(key=lambda x: x[0])
            used_red = [False] * len(valid_red)
            for pair in valid_pairs_red:
                _, i, j = pair
                if not used_red[i] and not used_red[j]:
                    c1, c2 = valid_red[i], valid_red[j]
                    cv2.rectangle(img, (c1[0], c1[1]), (c1[0] + c1[2], c1[1] + c1[3]), BOX_COLOR_RED, 2)
                    cv2.rectangle(img, (c2[0], c2[1]), (c2[0] + c2[2], c2[1] + c2[3]), BOX_COLOR_RED, 2)
                    pts_red = np.array([
                        [c1[5], c1[1]], [c1[5], c1[1] + c1[3]],
                        [c2[5], c2[1] + c2[3]], [c2[5], c2[1]]
                    ], np.int32).reshape((-1, 1, 2))
                    cv2.polylines(img, [pts_red], True, POLY_COLOR_RED, 2)
                    used_red[i] = True
                    used_red[j] = True

        # ---------------------- 5秒实时统计与打印 ----------------------
        current_time = time.time()
        if current_time - last_print_time >= COUNT_INTERVAL:
            best_blue = get_mode(blue_count_list)
            best_red = get_mode(red_count_list)
            print(f"【{time.strftime('%H:%M:%S')}】5秒内最优灯条数 - 蓝色：{best_blue}个，红色：{best_red}个")
            total_blue_best.append(best_blue)
            total_red_best.append(best_red)
            last_print_time = current_time
            blue_count_list.clear()
            red_count_list.clear()

        # 显示结果
        cv2.imshow('Detection Result', img)

        # 退出按键（q或ESC）
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q') or key == 27:
            break

except KeyboardInterrupt:
    print("\n程序被手动中断")

finally:
    # 关闭窗口后执行最终统计
    print("\n" + "=" * 50)
    print("摄像头运行周期结束，最终统计结果：")
    final_blue = get_final_count(total_blue_best)
    final_red = get_final_count(total_red_best)
    print(f"蓝色灯条最终数量：{final_blue}个")
    print(f"红色灯条最终数量：{final_red}个")
    print("=" * 50)

    # 释放资源
    video.release()
    cv2.destroyAllWindows()