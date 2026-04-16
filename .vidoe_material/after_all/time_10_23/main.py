import cv2
import numpy as np
import mvsdk

def main():
    # 枚举设备
    device_list = mvsdk.CameraEnumerateDevice()
    if len(device_list) == 0:
        print("未发现摄像头设备！")
        return

    # 选择第一个设备并创建句柄
    device_info = device_list[0]
    handle = mvsdk.CameraInit(device_info, -1, -1)
    if handle < 0:
        print(f"CameraInit 失败，错误码：{handle}")
        return

    # 获取相机特性描述
    cap = mvsdk.CameraGetCapability(handle)

    # 判断是黑白相机还是彩色相机
    monoCamera = (cap.sIspCapacity.bMonoSensor != 0)

    # 设置相机配置
    mvsdk.CameraSetAeState(handle, 1)  # 开启自动曝光
    if monoCamera:
        mvsdk.CameraSetIspOutFormat(handle, mvsdk.CAMERA_MEDIA_TYPE_MONO8)
    else:
        mvsdk.CameraSetIspOutFormat(handle, mvsdk.CAMERA_MEDIA_TYPE_BGR8)

    # 开始取流
    mvsdk.CameraPlay(handle)

    # 计算分辨率
    frame_width = 640
    frame_height = 480
    hCamera = mvsdk.CameraInit(device_info, -1, -1)
    while True:
        # 从相机取一帧图像
        pRawData, frame_size = mvsdk.CameraGetImageBuffer(handle, 200)
        if pRawData == 0:
            continue  # 超时重试

        # 转换为 OpenCV 格式
        pRawData, FrameHead = mvsdk.CameraGetImageBuffer(hCamera, 2000)
        mvsdk.CameraImageProcess(handle, pRawData, FrameHead, frame_width, frame_height)
        mvsdk.CameraReleaseImageBuffer(handle, pRawData)  # 释放缓冲区

        # 转为 numpy 数组并调整形状
        frame = np.frombuffer(frame_data, dtype=np.uint8)
        frame = frame.reshape((frame_height, frame_width, 3))

        # 显示图像
        cv2.imshow("Camera", frame)

        # 按 'q' 退出
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    # 停止取流并关闭相机
    mvsdk.CameraStop(handle)
    mvsdk.CameraUnInit(handle)
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()