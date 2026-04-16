import cv2
import numpy as np

# 使用摄像头作为输入源，0表示默认摄像头
video = cv2.VideoCapture(0)

# 检查摄像头是否成功打开
if not video.isOpened():
    print("无法打开摄像头")
    exit()

while True:
    ret, img = video.read()
    # 检查是否成功获取帧
    if not ret:
        print("无法获取视频帧，退出...")
        break

    # 提取红色通道（BGR格式中的第三个通道）
    red = img[:, :, 2]

    # 阈值处理
    ret2, binary = cv2.threshold(red, 180, 255, 0)
    gaussian = cv2.GaussianBlur(binary, (5, 5), 0)  # 高斯滤波

    # 获取图像尺寸
    whole_h, whole_w = binary.shape[:2]

    # 查找轮廓
    contours, hierarchy = cv2.findContours(gaussian, cv2.RETR_TREE, cv2.CHAIN_APPROX_NONE)

    # 关键修复：将轮廓从元组转换为列表（确保可排序）
    contours = list(contours)

    # 按面积排序取前5个轮廓
    contours.sort(key=lambda c: cv2.contourArea(c), reverse=True)
    candidates = []  # 存储符合条件的候选轮廓

    for cont in contours[:5]:
        x, y, w, h = cv2.boundingRect(cont)
        # 避免除零错误，保持原有的形状筛选条件
        if w > 0 and h / w >= 2 and h / whole_h > 0.1 and h > w:
            candidates.append((x, y, w, h))

    # 确保有至少两个候选轮廓才进行处理
    if len(candidates) >= 2:
        min_diff = float('inf')
        best_pair = None

        # 寻找面积最接近的两个轮廓
        for i in range(len(candidates) - 1):
            for j in range(i + 1, len(candidates)):
                area_i = candidates[i][2] * candidates[i][3]
                area_j = candidates[j][2] * candidates[j][3]
                diff = abs(area_i - area_j)
                if diff < min_diff:
                    min_diff = diff
                    best_pair = (i, j)

        if best_pair:
            # 提取两个最佳候选的参数
            x1, y1, w1, h1 = candidates[best_pair[0]]
            x2, y2, w2, h2 = candidates[best_pair[1]]

            # 计算四个顶点
            point1 = [x1 + w1 // 2, y1]
            point2 = [x1 + w1 // 2, y1 + h1]
            point3 = [x2 + w2 // 2, y2]
            point4 = [x2 + w2 // 2, y2 + h2]

            # 绘制多边形
            box = np.array([point1, point2, point4, point3], np.int32).reshape((-1, 1, 2))
            cv2.polylines(img, [box], True, (0, 0, 255), 2)  # 用红色线条标记

    # 显示结果
    cv2.imshow('Red Detection', img)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# 释放资源
video.release()
cv2.destroyAllWindows()
