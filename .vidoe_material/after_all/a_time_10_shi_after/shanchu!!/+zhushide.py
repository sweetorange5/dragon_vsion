import cv2
import numpy as np
import time

# 使用摄像头作为输入源，0表示默认摄像头
video = cv2.VideoCapture(0)

# 检查摄像头是否成功打开，若失败则退出程序
if not video.isOpened():
    print("无法打开摄像头")
    exit()

# ---------------------- 装甲板物理尺寸参数 ----------------------
LIGHT_PHYSICAL_LENGTH = 55  # 单个灯条的物理长度（单位：毫米）
ARMOR_PHYSICAL_SPACING = 135  # 同一装甲板上两个灯条的物理间距（单位：毫米）
SPACING_TOLERANCE = 0.1  # 间距的误差容忍度（±10%）
# 计算灯条间距与长度的标准比例范围（用于筛选符合物理规律的装甲板）
MIN_STANDARD_RATIO = (ARMOR_PHYSICAL_SPACING / LIGHT_PHYSICAL_LENGTH) * (1 - SPACING_TOLERANCE)
MAX_STANDARD_RATIO = (ARMOR_PHYSICAL_SPACING / LIGHT_PHYSICAL_LENGTH) * (1 + SPACING_TOLERANCE)

# ---------------------- 新增：角度判断参数 ----------------------
MAX_ANGLE_WITH_HORIZONTAL = 40  # 装甲板与水平方向的最大允许夹角（单位：度），超过则视为无效

# 蓝色灯条的检测参数
MIN_ASPECT_RATIO_BLUE = 2.0  # 蓝色灯条的最小高宽比
MAX_ASPECT_RATIO_BLUE = 10.0  # 蓝色灯条的最大高宽比
MIN_AREA_BLUE = 150  # 蓝色灯条的最小面积（过滤小噪点）
MIN_HEIGHT_BLUE = 25  # 蓝色灯条的最小高度
# 蓝色在HSV颜色空间的范围（用于颜色掩码提取）
lower_blue = np.array([45, 5, 205])
upper_blue = np.array([130, 160, 255])
# 形态学操作的核（膨胀用，用于增强灯条轮廓）
DILATE_KERNEL = np.ones((3, 7), np.uint8)
# 形态学操作的核（腐蚀用，用于去除小噪点）
ERODE_KERNEL = np.ones((3, 3), np.uint8)

# 红色灯条的检测参数
MIN_ASPECT_RATIO_RED = 2.0  # 红色灯条的最小高宽比
MAX_ASPECT_RATIO_RED = 10.0  # 红色灯条的最大高宽比
MIN_AREA_RED = 100  # 红色灯条的最小面积（过滤小噪点）
# 红色在HSV颜色空间的范围（H通道为0-180，靠S和V筛选亮度高的红色）
H_LOW, H_HIGH = 0, 180
S_LOW, S_HIGH = 0, 255
V_LOW, V_HIGH = 210, 255

# 绘制框和多边形的颜色定义（BGR格式）
BOX_COLOR_BLUE = (255, 0, 0)   # 蓝色灯条 bounding box 颜色
BOX_COLOR_RED = (0, 0, 255)    # 红色灯条 bounding box 颜色
POLY_COLOR_BLUE = (255, 255, 0)  # 蓝色装甲板多边形颜色
POLY_COLOR_RED = (0, 255, 255)    # 红色装甲板多边形颜色

# ---------------------- 灯条计数相关参数 ----------------------
COUNT_INTERVAL = 5  # 统计时间间隔（每5秒打印一次实时最优值）
last_print_time = time.time()  # 上次打印统计的时间
blue_count_list = []  # 存储5秒内每帧的蓝色灯条数
red_count_list = []   # 存储5秒内每帧的红色灯条数

# ---------------------- 整个周期的统计列表 ----------------------
total_blue_best = []  # 存储每个5秒周期的蓝色灯条最优值（众数）
total_red_best = []   # 存储每个5秒周期的红色灯条最优值（众数）


# 计算列表中的众数（出现次数最多的数，作为“最优值”）
def get_mode(num_list):
    if not num_list:  # 列表为空时返回0
        return 0
    counts = np.bincount(num_list)  # 统计每个数的出现次数
    return np.argmax(counts)        # 返回出现次数最多的数


# 计算整个运行周期的最终灯条数（对各5秒周期的最优值再求众数）
def get_final_count(total_best_list):
    if not total_best_list:  # 无统计数据时返回0
        return 0
    return get_mode(total_best_list)


# ---------------------- 计算两点连线与水平方向的夹角（°） ----------------------
def calculate_angle_with_horizontal(pt1_x, pt1_y, pt2_x, pt2_y):
    """
    计算两点连线与水平方向（x轴正方向）的夹角，返回绝对值（范围0-90°）
    参数：
        pt1_x, pt1_y: 第一个点的x、y坐标
        pt2_x, pt2_y: 第二个点的x、y坐标
    返回：
        两点连线与水平方向的夹角（绝对值，0-90°）
    """
    dx = pt2_x - pt1_x  # x轴方向差值（水平）
    dy = pt2_y - pt1_y  # y轴方向差值（垂直）

    radian = np.arctan2(dy, dx)  # 用arctan2计算弧度（避免除零错误）
    angle = abs(np.degrees(radian))  # 弧度转角度并取绝对值

    if angle > 90:  # 若角度>90°，取补角（保证夹角为0-90°）
        angle = 180 - angle
    return angle


try:
    while True:
        # 读取一帧视频
        ret, img = video.read()
        if not ret:
            print("无法获取视频帧，退出...")
            break

        # 转换为HSV颜色空间（更适合颜色检测）
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        kernel = np.ones((5, 5), np.uint8)
        # 初始化蓝色灯条掩码（用于红色检测时排除蓝色区域）
        blue_light_mask = np.zeros_like(img[:, :, 0], dtype=np.uint8)

        # ---------------------- 蓝色检测流程 ----------------------
        # 生成蓝色颜色掩码（提取HSV在[lower_blue, upper_blue]的像素）
        blue_mask = cv2.inRange(hsv, lower_blue, upper_blue)
        # 形态学闭运算（填充灯条内部小孔）
        blue_mask = cv2.morphologyEx(blue_mask, cv2.MORPH_CLOSE, ERODE_KERNEL, iterations=2)
        # 膨胀操作（增强灯条轮廓）
        blue_mask = cv2.dilate(blue_mask, DILATE_KERNEL, iterations=1)
        # 再次闭运算（优化灯条形状）
        blue_mask = cv2.morphologyEx(blue_mask, cv2.MORPH_CLOSE, kernel, iterations=1)
        # 腐蚀操作（去除小噪点）
        blue_mask = cv2.erode(blue_mask, ERODE_KERNEL, iterations=1)
        # 高斯模糊（平滑边缘）
        blue_mask = cv2.GaussianBlur(blue_mask, (5, 5), 1)
        cv2.imshow('blue_mask', blue_mask)  # 显示蓝色掩码（调试用）

        # 查找蓝色掩码的外轮廓
        contours_blue, _ = cv2.findContours(blue_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        valid_blue = []  # 存储符合条件的蓝色灯条
        for cont in contours_blue:
            area = cv2.contourArea(cont)
            if area < MIN_AREA_BLUE:  # 面积过小（噪点），跳过
                continue
            x, y, w, h = cv2.boundingRect(cont)
            if w == 0 or h < MIN_HEIGHT_BLUE:  # 宽度为0或高度不足，跳过
                continue
            aspect_ratio = h / w  # 高宽比
            # 高宽比不在有效范围，或高度不足宽度1.5倍，跳过
            if not (MIN_ASPECT_RATIO_BLUE <= aspect_ratio <= MAX_ASPECT_RATIO_BLUE and h > w * 1.5):
                continue
            rect_area = w * h
            solidity = area / rect_area if rect_area > 0 else 0  # 实心度（判断灯条连贯性）
            if solidity < 0.4:  # 实心度过低（不连贯），跳过
                continue
            # 存储灯条信息（坐标、尺寸、面积、中心点）
            valid_blue.append({
                'x': x, 'y': y, 'w': w, 'h': h,
                'area': area,
                'center_x': x + w / 2,
                'center_y': y + h / 2
            })

        # 记录当前帧蓝色灯条数
        current_blue_count = len(valid_blue)
        blue_count_list.append(current_blue_count)

        # 蓝色灯条配对（筛选符合物理规律+角度的装甲板）
        if len(valid_blue) >= 2:
            valid_blue.sort(key=lambda c: c['area'], reverse=True)  # 按面积降序排序
            valid_blue = valid_blue[:20]  # 保留前20个（减少计算量）
            valid_pairs_blue = []
            for i in range(len(valid_blue) - 1):
                for j in range(i + 1, len(valid_blue)):
                    c1, c2 = valid_blue[i], valid_blue[j]

                    # 1. 面积差过滤：两灯条面积差不能过大
                    area_diff = abs(c1['area'] - c2['area'])
                    if area_diff >= c1['area'] * 0.4:
                        continue

                    # 2. 物理比例过滤：间距与灯条长度的比例需符合物理规律
                    density1 = c1['h'] / LIGHT_PHYSICAL_LENGTH  # 像素密度（高度→物理长度）
                    density2 = c2['h'] / LIGHT_PHYSICAL_LENGTH
                    avg_density = (density1 + density2) / 2
                    if avg_density <= 0:
                        continue
                    pixel_dist = np.sqrt((c1['center_x'] - c2['center_x'])**2 + (c1['center_y'] - c2['center_y'])** 2)
                    physical_dist = pixel_dist / avg_density  # 转换为物理距离（毫米）
                    actual_ratio = physical_dist / LIGHT_PHYSICAL_LENGTH
                    if not (MIN_STANDARD_RATIO <= actual_ratio <= MAX_STANDARD_RATIO):
                        continue

                    # 3. 角度过滤：两灯条连线与水平夹角不能过大
                    angle = calculate_angle_with_horizontal(
                        c1['center_x'], c1['center_y'],
                        c2['center_x'], c2['center_y']
                    )
                    if angle >= MAX_ANGLE_WITH_HORIZONTAL:
                        continue

                    valid_pairs_blue.append((area_diff, i, j))  # 记录符合条件的配对

            valid_pairs_blue.sort(key=lambda x: x[0])  # 按面积差升序排序
            used_blue = [False] * len(valid_blue)
            for pair in valid_pairs_blue:
                _, i, j = pair
                if not used_blue[i] and not used_blue[j]:  # 两灯条均未被使用
                    c1, c2 = valid_blue[i], valid_blue[j]
                    # 绘制灯条 bounding box
                    cv2.rectangle(img, (c1['x'], c1['y']), (c1['x'] + c1['w'], c1['y'] + c1['h']), BOX_COLOR_BLUE, 2)
                    cv2.rectangle(img, (c2['x'], c2['y']), (c2['x'] + c2['w'], c2['y'] + c2['h']), BOX_COLOR_BLUE, 2)
                    # 绘制装甲板多边形
                    pts_blue = np.array([
                        [c1['center_x'], c1['y']], [c1['center_x'], c1['y'] + c1['h']],
                        [c2['center_x'], c2['y'] + c2['h']], [c2['center_x'], c2['y']]
                    ], np.int32).reshape((-1, 1, 2))
                    cv2.polylines(img, [pts_blue], True, POLY_COLOR_BLUE, 2)
                    # 更新蓝色掩码（标记已识别区域，避免红色重复检测）
                    cv2.rectangle(blue_light_mask, (c1['x'] - 2, c1['y'] - 2),
                                  (c1['x'] + c1['w'] + 2, c1['y'] + c1['h'] + 2), 255, -1)
                    cv2.rectangle(blue_light_mask, (c2['x'] - 2, c2['y'] - 2),
                                  (c2['x'] + c2['w'] + 2, c2['y'] + c2['h'] + 2), 255, -1)
                    used_blue[i] = True
                    used_blue[j] = True
        #cv2.imshow('Blue Armor Mask (To Exclude)', blue_light_mask)  # 显示蓝色装甲板掩码（调试用）

        # ---------------------- 红色检测流程 ----------------------
        red_mask_raw = cv2.inRange(hsv, np.array([H_LOW, S_LOW, V_LOW]), np.array([H_HIGH, S_HIGH, V_HIGH]))
        #cv2.imshow('mask0', red_mask_raw)

        # 生成红色颜色掩码（先全范围提取，再排除蓝色区域）
        red_mask = cv2.bitwise_and(red_mask_raw, cv2.bitwise_not(blue_light_mask))
        #cv2.imshow('mask1', red_mask)

        # 形态学闭运算（优化红色灯条形状）
        red_mask = cv2.morphologyEx(red_mask, cv2.MORPH_CLOSE, ERODE_KERNEL, iterations=1)
        #cv2.imshow('mask2b', red_mask)

        # 腐蚀操作（去除小噪点）
        red_mask = cv2.morphologyEx(red_mask, cv2.MORPH_OPEN, kernel)
        #cv2.imshow('mask3f', red_mask)

        # 膨胀操作（增强灯条轮廓）
        red_mask = cv2.dilate(red_mask, DILATE_KERNEL, iterations=1)
        #cv2.imshow('mask4p', red_mask)

        # 再次闭运算（优化灯条形状）
        red_mask = cv2.morphologyEx(red_mask, cv2.MORPH_CLOSE, kernel, iterations=1)
        #cv2.imshow('mask5b', red_mask)

        # 腐蚀操作（去除小噪点）
        red_mask = cv2.morphologyEx(red_mask, cv2.MORPH_OPEN, kernel)
        #cv2.imshow('mask6f', red_mask)

        # 高斯模糊（平滑边缘）
        red_mask = cv2.GaussianBlur(red_mask, (5, 5), 0)
        cv2.imshow('Red Mask', red_mask)  # 显示红色掩码（调试用）

        # 查找红色掩码的外轮廓
        contours_red, _ = cv2.findContours(red_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        valid_red = []  # 存储符合条件的红色灯条
        for cont in contours_red:
            area = cv2.contourArea(cont)
            if area < MIN_AREA_RED:  # 面积过小（噪点），跳过
                continue
            x, y, w, h = cv2.boundingRect(cont)
            if w == 0:  # 宽度为0，跳过
                continue
            aspect = h / w  # 高宽比
            if MIN_ASPECT_RATIO_RED <= aspect <= MAX_ASPECT_RATIO_RED:  # 高宽比有效
                cx, cy = x + w / 2, y + h / 2  # 计算中心点
                valid_red.append((x, y, w, h, area, cx, cy))  # 存储灯条信息

        # 记录当前帧红色灯条数
        current_red_count = len(valid_red)
        red_count_list.append(current_red_count)

        # 红色灯条配对（筛选符合物理规律+角度的装甲板）
        if len(valid_red) >= 2:
            valid_red.sort(key=lambda c: c[4], reverse=True)  # 按面积降序排序
            valid_red = valid_red[:20]  # 保留前20个（减少计算量）
            valid_pairs_red = []
            for i in range(len(valid_red) - 1):
                for j in range(i + 1, len(valid_red)):
                    c1, c2 = valid_red[i], valid_red[j]

                    # 1. 面积差过滤：两灯条面积差不能过大
                    area_diff = abs(c1[4] - c2[4])
                    if area_diff >= c1[4] * 0.4:
                        continue

                    # 2. 物理比例过滤：间距与灯条长度的比例需符合物理规律
                    density1 = c1[3] / LIGHT_PHYSICAL_LENGTH  # c1[3]是灯条高度h
                    density2 = c2[3] / LIGHT_PHYSICAL_LENGTH
                    avg_density = (density1 + density2) / 2
                    if avg_density <= 0:
                        continue
                    pixel_dist = np.sqrt((c1[5] - c2[5])**2 + (c1[6] - c2[6])** 2)  # c1[5]是center_x，c1[6]是center_y
                    physical_dist = pixel_dist / avg_density
                    actual_ratio = physical_dist / LIGHT_PHYSICAL_LENGTH
                    if not (MIN_STANDARD_RATIO <= actual_ratio <= MAX_STANDARD_RATIO):
                        continue

                    # 3. 角度过滤：两灯条连线与水平夹角不能过大
                    angle = calculate_angle_with_horizontal(
                        c1[5], c1[6],  # c1的中心点(x,y)
                        c2[5], c2[6]   # c2的中心点(x,y)
                    )
                    if angle >= MAX_ANGLE_WITH_HORIZONTAL:
                        continue

                    valid_pairs_red.append((area_diff, i, j))  # 记录符合条件的配对

            valid_pairs_red.sort(key=lambda x: x[0])  # 按面积差升序排序
            used_red = [False] * len(valid_red)
            for pair in valid_pairs_red:
                _, i, j = pair
                if not used_red[i] and not used_red[j]:  # 两灯条均未被使用
                    c1, c2 = valid_red[i], valid_red[j]
                    # 绘制灯条 bounding box
                    cv2.rectangle(img, (c1[0], c1[1]), (c1[0] + c1[2], c1[1] + c1[3]), BOX_COLOR_RED, 2)
                    cv2.rectangle(img, (c2[0], c2[1]), (c2[0] + c2[2], c2[1] + c2[3]), BOX_COLOR_RED, 2)
                    # 绘制装甲板多边形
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
            best_blue = get_mode(blue_count_list)  # 计算5秒内蓝色灯条的“最优值”（众数）
            best_red = get_mode(red_count_list)    # 计算5秒内红色灯条的“最优值”（众数）
            print(f"【{time.strftime('%H:%M:%S')}】5秒内最优灯条数 - 蓝色：{best_blue}个，红色：{best_red}个")
            total_blue_best.append(best_blue)  # 记录该周期的蓝色最优值
            total_red_best.append(best_red)    # 记录该周期的红色最优值
            last_print_time = current_time     # 更新上次打印时间
            blue_count_list.clear()            # 清空当前5秒的蓝色计数
            red_count_list.clear()             # 清空当前5秒的红色计数

        # 显示最终检测结果
        cv2.imshow('Detection Result', img)

        # 退出按键：按'q'或ESC键退出
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q') or key == 27:
            break

except KeyboardInterrupt:  # 捕获键盘中断（如Ctrl+C）
    print("\n程序被手动中断")

finally:  # 无论是否异常，最终执行（释放资源+统计结果）
    print("\n" + "=" * 50)
    print("摄像头运行周期结束，最终统计结果：")
    final_blue = get_final_count(total_blue_best)  # 计算蓝色灯条最终数量
    final_red = get_final_count(total_red_best)    # 计算红色灯条最终数量
    print(f"蓝色灯条最终数量：{final_blue}个")
    print(f"红色灯条最终数量：{final_red}个")
    print("=" * 50)

    # 释放摄像头资源，关闭所有OpenCV窗口
    video.release()
    cv2.destroyAllWindows()