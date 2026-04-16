import cv2
import numpy as np

# 使用摄像头作为输入源
video = cv2.VideoCapture(0)

# 检查摄像头是否成功打开
if not video.isOpened():
    print("无法打开摄像头")
    exit()

# ---------------------- 装甲板物理尺寸参数 ----------------------
LIGHT_PHYSICAL_LENGTH = 55  # 单个灯条物理长度（mm）
ARMOR_PHYSICAL_SPACING = 135  # 同装甲板灯条间距（mm）
SPACING_TOLERANCE = 0.3  # 误差容忍度±30%
MIN_STANDARD_RATIO = (ARMOR_PHYSICAL_SPACING / LIGHT_PHYSICAL_LENGTH) * (1 - SPACING_TOLERANCE)
MAX_STANDARD_RATIO = (ARMOR_PHYSICAL_SPACING / LIGHT_PHYSICAL_LENGTH) * (1 + SPACING_TOLERANCE)

# 蓝色检测参数（新增噪音过滤和灯条增强相关参数）
MIN_ASPECT_RATIO_BLUE = 2.0
MAX_ASPECT_RATIO_BLUE = 10.0
MIN_AREA_BLUE = 150  # 提高最小面积，过滤更小的噪音（原100→150）
MIN_HEIGHT_BLUE = 25  # 新增最小高度限制，排除矮胖噪音
lower_blue = np.array([80, 50, 120])
upper_blue = np.array([140, 230, 255])
# 新增：形态学增强参数（竖长核针对灯条，横向核过滤横向噪音）
DILATE_KERNEL = np.ones((3, 7), np.uint8)  # 竖长膨胀核（让灯条更粗）
ERODE_KERNEL = np.ones((3, 3), np.uint8)  # 小腐蚀核（先去小噪音）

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

while True:
    ret, img = video.read()
    if not ret:
        print("无法获取视频帧，退出...")
        break

    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    kernel = np.ones((5, 5), np.uint8)
    blue_light_mask = np.zeros_like(img[:, :, 0], dtype=np.uint8)

    # ---------------------- 蓝色检测流程（核心优化） ----------------------
    # 1. 基础颜色掩码提取
    blue_mask = cv2.inRange(hsv, lower_blue, upper_blue)
    # 调试：显示原始颜色掩码（对比优化效果）
    # cv2.imshow('1. Blue Raw Mask', blue_mask)

    # 2. 第一步去噪：小腐蚀+闭运算（先剔除微小噪音，再填充灯条内部空洞）
    # 腐蚀：缩小小噪音，让其断开；闭运算：先膨胀再腐蚀，填充灯条内部空洞，增强连通性
    # blue_mask = cv2.erode(blue_mask, ERODE_KERNEL, iterations=1)   # 先腐蚀去小噪音
    blue_mask = cv2.morphologyEx(blue_mask, cv2.MORPH_CLOSE, ERODE_KERNEL, iterations=2)  # 开运算→闭运算
    # cv2.imshow('2. Blue Mask After Denoise', blue_mask)

    # 3. 灯条增强：竖长膨胀+闭运算（让灯条更粗，修复灯条断裂）
    # 竖长膨胀核：只在纵向（灯条长度方向）膨胀，让灯条更粗，横向噪音膨胀少
    blue_mask = cv2.dilate(blue_mask, DILATE_KERNEL, iterations=1)  # 膨胀灯条
    # 闭运算：先膨胀再腐蚀，填充灯条内部空洞，增强连通性
    blue_mask = cv2.morphologyEx(blue_mask, cv2.MORPH_CLOSE, kernel, iterations=1)
    blue_mask = cv2.erode(blue_mask, ERODE_KERNEL, iterations=1)  # 腐蚀去小噪音
    # cv2.imshow('3. Blue Mask After Enhance', blue_mask)

    # 4. 最终平滑：高斯模糊（保留灯条细节，去除残留小噪点）
    blue_mask = cv2.GaussianBlur(blue_mask, (5, 5), 1)  # 增大标准差（1→原0），平滑效果更好
    # cv2.imshow('4. Final Blue Mask', blue_mask)  # 最终掩码：灯条粗、噪音少

    # 5. 轮廓筛选（新增多重过滤，排除噪音轮廓）
    contours_blue, _ = cv2.findContours(blue_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    valid_blue = []
    for cont in contours_blue:
        # 过滤1：面积（比原大，排除小噪音）
        area = cv2.contourArea(cont)
        if area < MIN_AREA_BLUE:
            continue

        # 过滤2：边界框尺寸（排除宽高比异常的噪音）
        x, y, w, h = cv2.boundingRect(cont)
        if w == 0 or h < MIN_HEIGHT_BLUE:  # 新增最小高度限制，排除矮噪音
            continue

        # 过滤3：宽高比（确保竖长，排除横向噪音）
        aspect_ratio = h / w
        if not (MIN_ASPECT_RATIO_BLUE <= aspect_ratio <= MAX_ASPECT_RATIO_BLUE and h > w * 1.5):
            # 放宽为h>w*1.5（避免过度过滤），但确保竖长
            continue

        # 过滤4：轮廓实心度（排除空心/细长噪音，如发丝、光斑）
        # 实心度=轮廓面积 / 边界框面积，值越接近1越实心（灯条是实心的）
        rect_area = w * h
        solidity = area / rect_area if rect_area > 0 else 0
        if solidity < 0.4:  # 实心度低于40%的视为噪音（如空心轮廓）
            continue

        # 符合条件的灯条，存储信息
        valid_blue.append({
            'x': x, 'y': y, 'w': w, 'h': h,
            'area': area,
            'center_x': x + w / 2,
            'center_y': y + h / 2
        })
    #print(f"有效蓝色灯条数：{len(valid_blue)}")  # 调试：确认噪音被过滤

    # 6. 蓝色装甲板配对 + 标记区域（逻辑不变，确保优先排除）
    if len(valid_blue) >= 2:
        valid_blue.sort(key=lambda c: c['area'], reverse=True)
        valid_blue = valid_blue[:20]
        valid_pairs_blue = []

        for i in range(len(valid_blue) - 1):
            for j in range(i + 1, len(valid_blue)):
                c1, c2 = valid_blue[i], valid_blue[j]
                # 面积差过滤
                area_diff = abs(c1['area'] - c2['area'])
                if area_diff >= c1['area'] * 0.4:
                    continue
                # 物理比例过滤
                density1 = c1['h'] / LIGHT_PHYSICAL_LENGTH
                density2 = c2['h'] / LIGHT_PHYSICAL_LENGTH
                avg_density = (density1 + density2) / 2
                if avg_density <= 0:
                    continue
                pixel_dist = np.sqrt((c1['center_x'] - c2['center_x']) ** 2 + (c1['center_y'] - c2['center_y']) ** 2)
                physical_dist = pixel_dist / avg_density
                actual_ratio = physical_dist / LIGHT_PHYSICAL_LENGTH
                if MIN_STANDARD_RATIO <= actual_ratio <= MAX_STANDARD_RATIO:
                    valid_pairs_blue.append((area_diff, i, j))

        valid_pairs_blue.sort(key=lambda x: x[0])
        used_blue = [False] * len(valid_blue)
        for pair in valid_pairs_blue:
            _, i, j = pair
            if not used_blue[i] and not used_blue[j]:
                c1, c2 = valid_blue[i], valid_blue[j]
                # 绘制蓝色装甲板
                cv2.rectangle(img, (c1['x'], c1['y']), (c1['x'] + c1['w'], c1['y'] + c1['h']), BOX_COLOR_BLUE, 2)
                cv2.rectangle(img, (c2['x'], c2['y']), (c2['x'] + c2['w'], c2['y'] + c2['h']), BOX_COLOR_BLUE, 2)
                pts_blue = np.array([
                    [c1['center_x'], c1['y']], [c1['center_x'], c1['y'] + c1['h']],
                    [c2['center_x'], c2['y'] + c2['h']], [c2['center_x'], c2['y']]
                ], np.int32).reshape((-1, 1, 2))
                cv2.polylines(img, [pts_blue], True, POLY_COLOR_BLUE, 2)

                # 标记蓝色区域（完全覆盖灯条）
                cv2.rectangle(blue_light_mask, (c1['x'] - 2, c1['y'] - 2),
                              (c1['x'] + c1['w'] + 2, c1['y'] + c1['h'] + 2), 255, -1)
                cv2.rectangle(blue_light_mask, (c2['x'] - 2, c2['y'] - 2),
                              (c2['x'] + c2['w'] + 2, c2['y'] + c2['h'] + 2), 255, -1)
                used_blue[i] = True
                used_blue[j] = True

    # ---------------------- 红色检测流程（逻辑不变） ----------------------
    red_mask_raw = cv2.inRange(hsv, np.array([H_LOW, S_LOW, V_LOW]), np.array([H_HIGH, S_HIGH, V_HIGH]))
    red_mask = cv2.bitwise_and(red_mask_raw, cv2.bitwise_not(blue_light_mask))
    # cv2.imshow('Red Mask (Excluded Blue)', red_mask)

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
        valid_red = valid_red[:20]
        valid_pairs_red = []
        for i in range(len(valid_red) - 1):
            for j in range(i + 1, len(valid_red)):
                c1, c2 = valid_red[i], valid_red[j]
                area_diff = abs(c1[4] - c2[4])
                if area_diff >= c1[4] * 0.4:
                    continue
                density1 = c1[3] / LIGHT_PHYSICAL_LENGTH
                density2 = c2[3] / LIGHT_PHYSICAL_LENGTH
                avg_density = (density1 + density2) / 2
                if avg_density <= 0:
                    continue
                pixel_dist = np.sqrt((c1[5] - c2[5]) ** 2 + (c1[6] - c2[6]) ** 2)
                physical_dist = pixel_dist / avg_density
                actual_ratio = physical_dist / LIGHT_PHYSICAL_LENGTH
                if MIN_STANDARD_RATIO <= actual_ratio <= MAX_STANDARD_RATIO:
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

    # 显示关键窗口
    #cv2.imshow('Blue Armor Mask (To Exclude)', blue_light_mask)
    cv2.imshow('Detection Result', img)

    # 按q退出（按ESC也可退出，避免中文输入法问题）
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q') or key == 27:
        break

video.release()
cv2.destroyAllWindows()