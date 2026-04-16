import cv2
import numpy as np

# Define all morphological operation types
MORPH_OPERATIONS = {
    0: ("Erode", cv2.MORPH_ERODE),
    1: ("Dilate", cv2.MORPH_DILATE),
    2: ("Opening", cv2.MORPH_OPEN),
    3: ("Closing", cv2.MORPH_CLOSE),
    4: ("Morph Gradient", cv2.MORPH_GRADIENT),
    5: ("Top Hat", cv2.MORPH_TOPHAT),
    6: ("Black Hat", cv2.MORPH_BLACKHAT),
    7: ("Hit Miss", cv2.MORPH_HITMISS)
}

# Define structuring element shapes
STRUCTURING_ELEMENTS = {
    0: ("Rectangle", cv2.MORPH_RECT),
    1: ("Ellipse", cv2.MORPH_ELLIPSE),
    2: ("Cross", cv2.MORPH_CROSS)
}


def main():
    # Read image (replace with your image path)
    image_path = "image.png"
    img = cv2.imread(image_path)
    if img is None:
        print(f"Could not read image: {image_path}")
        return

    # Convert to grayscale and binarize (morphological operations typically use binary images)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, binary = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)

    # Create window
    cv2.namedWindow("Morphology Operations Demo")

    # Define trackbar parameters
    op_type = 0  # Operation type
    kernel_shape = 0  # Structuring element shape
    kernel_size = 3  # Structuring element size
    iterations = 1  # Number of iterations

    # Create trackbar callback function
    def on_trackbar_change(value):
        nonlocal op_type, kernel_shape, kernel_size, iterations
        # Update parameters
        op_type = cv2.getTrackbarPos("Operation Type", "Morphology Operations Demo")
        kernel_shape = cv2.getTrackbarPos("Kernel Shape", "Morphology Operations Demo")
        kernel_size = cv2.getTrackbarPos("Kernel Size", "Morphology Operations Demo")
        iterations = cv2.getTrackbarPos("Iterations", "Morphology Operations Demo")

        # Ensure kernel size is odd
        if kernel_size % 2 == 0:
            kernel_size += 1
        if kernel_size < 3:
            kernel_size = 3

        # Create structuring element
        kernel = cv2.getStructuringElement(
            STRUCTURING_ELEMENTS[kernel_shape][1],
            (kernel_size, kernel_size)
        )

        # Perform morphological operation
        op_name, op_code = MORPH_OPERATIONS[op_type]
        if op_code == cv2.MORPH_HITMISS:
            result = cv2.morphologyEx(binary, op_code, kernel, iterations=iterations)
        else:
            result = cv2.morphologyEx(binary, op_code, kernel, iterations=iterations)

        # ---------------------- 关键修改：转彩色图后画红色文字 ----------------------
        # 1. 拼接单通道灰度图
        combined_gray = np.hstack((binary, result))
        # 2. 单通道转 3 通道彩色图（才能显示彩色文字）
        combined_color = cv2.cvtColor(combined_gray, cv2.COLOR_GRAY2BGR)
        # 3. 绘制红色文字（BGR 格式：(0,0,255) 是红色）
        cv2.putText(combined_color, "Original", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        cv2.putText(combined_color, f"{op_name}", (binary.shape[1] + 10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        # 4. 显示最终彩色结果
        cv2.imshow("Morphology Operations Demo", combined_color)

    # Create trackbars
    cv2.createTrackbar("Operation Type", "Morphology Operations Demo", 0, len(MORPH_OPERATIONS) - 1, on_trackbar_change)
    cv2.createTrackbar("Kernel Shape", "Morphology Operations Demo", 0, len(STRUCTURING_ELEMENTS) - 1,
                       on_trackbar_change)
    cv2.createTrackbar("Kernel Size", "Morphology Operations Demo", 3, 21, on_trackbar_change)  # Max 21x21
    cv2.createTrackbar("Iterations", "Morphology Operations Demo", 1, 5, on_trackbar_change)  # Max 5 iterations

    # Initial display
    on_trackbar_change(0)

    # Wait for key press to exit
    while True:
        key = cv2.waitKey(1) & 0xFF
        if key == 27:  # Press ESC to exit
            break

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
