import serial
import struct
import time

class ServoTestSender:
    def __init__(self):
        self.ser = None
        self.initialized = False

    def init_serial(self, port="COM6", baudrate=115200):
        """初始化串口，需与Arduino的端口和波特率一致"""
        try:
            self.ser = serial.Serial(
                port=port,
                baudrate=baudrate,
                bytesize=serial.EIGHTBITS,
                stopbits=serial.STOPBITS_ONE,
                parity=serial.PARITY_NONE,
                timeout=0.1
            )
            if self.ser.is_open:
                self.initialized = True
                print(f"串口初始化成功！端口：{port}，波特率：{baudrate}")
            else:
                print(f"串口打开失败：{port}")
        except serial.SerialException as e:
            print(f"串口错误：{e}")
            self.initialized = False

    def send_dx_dy(self, dx: float, dy: float):
        """发送10字节帧：[0xAA, dx(4字节大端), dy(4字节大端), 0x55]"""
        if not self.initialized or not self.ser.is_open:
            print("发送失败：串口未初始化")
            return

        # 1. 打包dx为4字节大端序（与Arduino的bytesToFloat解析匹配）
        dx_bytes = struct.pack('>f', dx)  # '>f'表示大端序float
        # 2. 打包dy为4字节大端序
        dy_bytes = struct.pack('>f', dy)
        # 3. 构造完整帧（10字节）
        frame = bytearray()
        frame.append(0xAA)  # 帧头
        frame.extend(dx_bytes)  # dx的4字节（索引1-4）
        frame.extend(dy_bytes)  # dy的4字节（索引5-8）
        frame.append(0x55)  # 帧尾（索引9）

        # 验证帧长度是否为10字节
        if len(frame) != 10:
            print(f"帧结构错误，实际长度：{len(frame)}字节（应为10字节）")
            return

        # 发送数据
        try:
            sent_len = self.ser.write(frame)
            time.sleep(0.05)  # 短暂延时确保数据发送完成
            if sent_len == 10:
                print(f"发送成功：dx={dx}, dy={dy} | 帧（十六进制）：")
                print(" ".join(f"{b:02X}" for b in frame))
            else:
                print(f"发送不完整：应发10字节，实际发送{sent_len}字节")
        except serial.SerialException as e:
            print(f"发送失败：{e}")

    def close(self):
        """关闭串口"""
        if self.ser and self.ser.is_open:
            self.ser.close()
            print("串口已关闭")


# 测试流程：发送多组dx、dy，观察舵机是否按预期动作
y = 50
dy = 10

x = 50
dx = 10


if __name__ == "__main__":
    sender = ServoTestSender()
    try:
        # 初始化串口（修改为实际端口）
        sender.init_serial(port="COM6", baudrate=115200)

        if sender.initialized:
            # 测试用例1：小偏移量
            sender.send_dx_dy(dx=0, dy=100)
            time.sleep(2)  # 等待舵机动作

            sender.send_dx_dy(dx=100, dy=100)
            time.sleep(2)  # 等待舵机动作
            #等待舵机动作

            # 测试用例4：归零（确保循环前舵机在中位）
            # sender.send_dx_dy(dx=0.0, dy=0.0)
            # time.sleep(1)

            # 循环控制舵机往复运动
            while True:
                sender.send_dx_dy(dx=x, dy=y)
                y += dy  # 更新位置
                x += dx

                # 优化摆动范围（示例：在-280到-120之间往复，相对于-200±80）
                if y >= 100 or y <= -100:
                    dy = -dy  # 反转方向
                if x >= 100 or x <= -100:
                    dx = -dx

                #time.sleep(0.5)  # 延时0.5秒，可根据舵机响应速度调整

    except KeyboardInterrupt:
        print("\n用户终止程序")
    except Exception as e:
        print(f"发生错误：{str(e)}")
    finally:
        # 确保无论是否异常，都关闭串口
        sender.close()
        print("串口已关闭")