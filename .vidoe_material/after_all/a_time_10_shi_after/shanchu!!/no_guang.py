import cv2
import numpy as np
import time


def main():
    # 初始化摄像头（0为默认摄像头，1为外接摄像头）
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("无法打开摄像头，请检查设备连接或索引是否正确")
        return

    # 设置窗口
    cv2.namedWindow("RoboMaster Armor Detection", cv2.WINDOW_NORMAL)

    # 装甲板参数配置（根据实际场景调整）
    # 1. 黑色范围（HSV）
    lower_black = np.array([0, 0, 0])
    upper_black = np.array([180, 255, 45])

    # 2. 面积范围（过滤过大/过小目标）
    min_armor_area = 10  # 最小面积（像素）
    max_armor_area = 40000  # 最大面积（像素）

    # 3. 正方形宽高比范围
    min_aspect_ratio = 0.9
    max_aspect_ratio = 1.2

    # 4. 内部白色标识阈值（装甲板内部特征）
    inner_white_thresh = 30  # 最小白色像素数

    # 5. 形态学操作核
    kernel = np.ones((5, 5), np.uint8)

    # 新增：跟踪已检测到的装甲板，存储格式：{id: (box, center, life)}
    tracked_armors = {}
    next_armor_id = 0
    # 检测框生命周期（单位：帧），可根据需要调整
    armor_lifetime = 6
    # 距离阈值，用于判断是否为同一装甲板（单位：像素）
    distance_threshold = 150

    try:
        while True:
            # 读取帧
            ret, frame = cap.read()
            if not ret:
                print("无法读取帧，可能是摄像头断开或视频结束")
                break

            # 转换到HSV颜色空间
            hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

            # 1. 提取黑色区域
            mask_black = cv2.inRange(hsv, lower_black, upper_black)

            # 2. 形态学去噪（闭运算连接断裂，开运算去除噪点）
            mask_black = cv2.morphologyEx(mask_black, cv2.MORPH_CLOSE, kernel)
            mask_black = cv2.morphologyEx(mask_black, cv2.MORPH_OPEN, kernel)

            # 3. 查找轮廓
            contours, _ = cv2.findContours(mask_black, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            # 记录当前帧检测到的装甲板
            current_detections = []

            # 遍历轮廓筛选装甲板
            for cnt in contours:
                # 过滤面积不在范围内的目标
                area = cv2.contourArea(cnt)
                if not (min_armor_area <= area <= max_armor_area):
                    continue

                # 获取最小外接矩形
                rect = cv2.minAreaRect(cnt)
                box = cv2.boxPoints(rect).astype(np.int64)  # 矩形顶点
                center = (int(rect[0][0]), int(rect[0][1]))  # 中心点
                width, height = rect[1][0], rect[1][1]

                # 避免除零错误
                if min(width, height) < 1:
                    continue

                # 过滤非正方形（宽高比验证）
                aspect_ratio = max(width, height) / min(width, height)
                if not (min_aspect_ratio <= aspect_ratio <= max_aspect_ratio):
                    continue

                # 4. 验证内部是否有白色标识（装甲板特征）
                # 创建轮廓内部掩码
                mask_roi = np.zeros_like(mask_black)
                cv2.drawContours(mask_roi, [cnt], -1, 255, -1)  # 填充内部

                # 提取内部区域并检测白色
                inner_hsv = cv2.bitwise_and(hsv, hsv, mask=mask_roi)
                lower_white = np.array([0, 0, 190])
                upper_white = np.array([180, 40, 255])
                mask_white = cv2.inRange(inner_hsv, lower_white, upper_white)

                # 统计白色像素数量
                white_count = cv2.countNonZero(mask_white)
                if white_count < inner_white_thresh:
                    continue  # 无足够白色标识，排除

                # 5. 验证是否为四边形（装甲板边缘特征）
                perimeter = cv2.arcLength(cnt, True)
                approx = cv2.approxPolyDP(cnt, 0.03 * perimeter, True)
                if len(approx) != 4:
                    continue  # 非四边形，排除

                # 将检测到的装甲板添加到当前帧列表
                current_detections.append((box, center))

            # 更新跟踪的装甲板：匹配当前检测与已跟踪目标
            updated_ids = set()

            # 遍历当前检测到的装甲板
            for box, center in current_detections:
                matched = False
                # 检查是否与已跟踪的装甲板匹配
                for armor_id in tracked_armors:
                    _, existing_center, _ = tracked_armors[armor_id]
                    # 计算中心点距离
                    distance = np.sqrt(
                        (center[0] - existing_center[0]) ** 2 +
                        (center[1] - existing_center[1]) ** 2
                    )

                    # 如果距离小于阈值，认为是同一装甲板
                    if distance < distance_threshold:
                        # 更新装甲板信息并重置生命周期
                        tracked_armors[armor_id] = (box, center, armor_lifetime)
                        updated_ids.add(armor_id)
                        matched = True
                        break

                # 如果没有匹配到现有装甲板，添加为新目标
                if not matched:
                    tracked_armors[next_armor_id] = (box, center, armor_lifetime)
                    updated_ids.add(next_armor_id)
                    next_armor_id += 1

            # 减少未更新的装甲板的生命周期
            armor_ids_to_remove = []
            for armor_id in tracked_armors:
                if armor_id not in updated_ids:
                    box, center, life = tracked_armors[armor_id]
                    life -= 1
                    if life <= 0:
                        armor_ids_to_remove.append(armor_id)
                    else:
                        tracked_armors[armor_id] = (box, center, life)

            # 移除生命周期结束的装甲板
            for armor_id in armor_ids_to_remove:
                del tracked_armors[armor_id]

            # 绘制所有跟踪中的装甲板
            for armor_id in tracked_armors:
                box, center, _ = tracked_armors[armor_id]
                cv2.drawContours(frame, [box], 0, (0, 255, 0), 2)  # 绿色边框
                cv2.circle(frame, center, 5, (0, 0, 255), -1)  # 红色中心点
                cv2.putText(frame, f"Armor @ {center}",
                            (center[0] + 10, center[1] - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

            # 显示结果
            cv2.imshow("RoboMaster Armor Detection", frame)

            # 调试用：显示掩码（需要时取消注释）
            # cv2.imshow("Black Mask", mask_black)
            # cv2.imshow("Inner White Mask", mask_white)

            # 按'q'退出
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    except KeyboardInterrupt:
        print("\n程序被手动中断")
    finally:
        # 确保资源释放
        cap.release()
        cv2.destroyAllWindows()
        print("资源已释放，程序退出")


if __name__ == "__main__":
    main()
