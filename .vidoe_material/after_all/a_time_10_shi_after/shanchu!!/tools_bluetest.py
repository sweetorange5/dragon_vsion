import cv2
import numpy as np

# 初始化HSV参数（初始值）
h_min, s_min, v_min = 100, 50, 50
h_max, s_max, v_max = 130, 255, 255


# 回调函数：更新HSV参数
def update_hsv_values(x):
    global h_min, s_min, v_min, h_max, s_max, v_max
    h_min = cv2.getTrackbarPos('H Min', 'HSV Tuner')
    s_min = cv2.getTrackbarPos('S Min', 'HSV Tuner')
    v_min = cv2.getTrackbarPos('V Min', 'HSV Tuner')
    h_max = cv2.getTrackbarPos('H Max', 'HSV Tuner')
    s_max = cv2.getTrackbarPos('S Max', 'HSV Tuner')
    v_max = cv2.getTrackbarPos('V Max', 'HSV Tuner')


# 创建窗口
cv2.namedWindow('HSV Tuner')
cv2.namedWindow('Original Image')
cv2.namedWindow('Blue Detection Result')

# 创建滑动条
cv2.createTrackbar('H Min', 'HSV Tuner', h_min, 179, update_hsv_values)
cv2.createTrackbar('H Max', 'HSV Tuner', h_max, 179, update_hsv_values)
cv2.createTrackbar('S Min', 'HSV Tuner', s_min, 255, update_hsv_values)
cv2.createTrackbar('S Max', 'HSV Tuner', s_max, 255, update_hsv_values)
cv2.createTrackbar('V Min', 'HSV Tuner', v_min, 255, update_hsv_values)
cv2.createTrackbar('V Max', 'HSV Tuner', v_max, 255, update_hsv_values)

# 打开摄像头
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("无法打开摄像头")
    exit()

print("使用说明：")
print("1. 调整滑动条，使右侧窗口中只有目标蓝色区域被高亮显示")
print("2. 当得到满意结果时，记录控制台输出的HSV范围值")
print("3. 按 'q' 键退出程序")

while True:
    # 读取摄像头帧
    ret, frame = cap.read()
    if not ret:
        print("无法获取视频帧")
        break

    # 转换到HSV颜色空间
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    # 根据当前滑动条值创建掩码
    lower_blue = np.array([h_min, s_min, v_min])
    upper_blue = np.array([h_max, s_max, v_max])
    mask = cv2.inRange(hsv, lower_blue, upper_blue)

    # 对掩码进行简单处理
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

    # 应用掩码到原始图像
    result = cv2.bitwise_and(frame, frame, mask=mask)

    # 在图像上显示当前HSV范围
    hsv_text = f"HSV范围: H[{h_min}-{h_max}], S[{s_min}-{s_max}], V[{v_min}-{v_max}]"
    cv2.putText(result, hsv_text, (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    # 显示图像
    cv2.imshow('Original Image', frame)
    cv2.imshow('HSV Tuner', hsv)
    cv2.imshow('Blue Detection Result', result)

    # 打印当前参数（控制台）
    print(
        f"\r当前HSV参数: lower_blue = np.array([{h_min}, {s_min}, {v_min}]), upper_blue = np.array([{h_max}, {s_max}, {v_max}])",
        end='')

    # 按q退出
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# 释放资源
cap.release()
cv2.destroyAllWindows()
print("\n程序已退出")
