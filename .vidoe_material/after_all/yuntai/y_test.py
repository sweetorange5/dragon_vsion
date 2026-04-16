import serial
import serial.tools.list_ports
import time


class GimbalTester:
    def __init__(self, com_port, baud_rate=115200):
        self.com_port = com_port  # 串口端口（如"COM6"）
        self.baud_rate = baud_rate  # 波特率（需与云台控制板一致）
        self.ser = None  # 串口对象
        # 运动参数（根据云台电机类型调整，以下为示例）
        self.yaw_min = -50  # Yaw轴最小输出（如PWM值或角度）
        self.yaw_max = 50  # Yaw轴最大输出
        self.pitch_min = -30  # Pitch轴最小输出
        self.pitch_max = 30  # Pitch轴最大输出
        self.step = 10  # 每次运动的步长（控制转动速度）
        self.delay = 0.5  # 每次运动后的停留时间（秒）

    def connect(self):
        """连接串口，返回是否成功"""
        try:
            # 列出可用串口（方便排查端口问题）
            available_ports = [p.device for p in serial.tools.list_ports.comports()]
            print(f"可用串口列表: {available_ports}")

            # 尝试打开串口
            self.ser = serial.Serial(
                port=self.com_port,
                baudrate=self.baud_rate,
                timeout=0.1,
                parity=serial.PARITY_NONE,
                stopbits=serial.STOPBITS_ONE
            )
            if self.ser.is_open:
                print(f"成功连接到串口 {self.com_port}（波特率：{self.baud_rate}）")
                return True
            else:
                print(f"串口 {self.com_port} 存在，但无法打开")
                return False
        except Exception as e:
            print(f"串口连接失败：{str(e)}")
            return False

    def send_command(self, yaw, pitch):
        """发送Yaw和Pitch轴控制指令（需与云台控制板协议匹配）"""
        if not self.ser or not self.ser.is_open:
            print("串口未连接，无法发送指令")
            return False

        try:
            # 指令格式示例（根据你的云台控制板协议修改！）
            # 这里假设格式为 "GIMBAL,yaw:xxx,pitch:xxx\n"
            cmd = f"GIMBAL,yaw:{yaw},pitch:{pitch}\n"
            self.ser.write(cmd.encode("utf-8"))
            print(f"发送指令：{cmd.strip()}")
            return True
        except Exception as e:
            print(f"指令发送失败：{str(e)}")
            return False

    def test_yaw(self):
        """测试Yaw轴（水平方向）转动：从最小到最大，再回到中间"""
        print("\n===== 开始测试Yaw轴 =====")
        # 向右转动（从0到最大值）
        for yaw in range(0, self.yaw_max + 1, self.step):
            self.send_command(yaw, 0)  # Pitch轴保持0（中间位置）
            time.sleep(self.delay)
        # 向左转动（从最大值回到最小值）
        for yaw in range(self.yaw_max, self.yaw_min - 1, -self.step):
            self.send_command(yaw, 0)
            time.sleep(self.delay)
        # 回到中间位置（0）
        self.send_command(0, 0)
        time.sleep(self.delay)
        print("===== Yaw轴测试结束 =====")

    def test_pitch(self):
        """测试Pitch轴（垂直方向）转动：从最小到最大，再回到中间"""
        print("\n===== 开始测试Pitch轴 =====")
        # 向上转动（从0到最大值）
        for pitch in range(0, self.pitch_max + 1, self.step):
            self.send_command(0, pitch)  # Yaw轴保持0（中间位置）
            time.sleep(self.delay)
        # 向下转动（从最大值回到最小值）
        for pitch in range(self.pitch_max, self.pitch_min - 1, -self.step):
            self.send_command(0, pitch)
            time.sleep(self.delay)
        # 回到中间位置（0）
        self.send_command(0, 0)
        time.sleep(self.delay)
        print("===== Pitch轴测试结束 =====")

    def stop(self):
        """停止云台运动并关闭串口"""
        if self.ser and self.ser.is_open:
            self.send_command(0, 0)  # 发送停止指令
            self.ser.close()
            print("\n串口已关闭，云台已停止")


if __name__ == "__main__":
    # 配置参数（请根据你的硬件修改！）
    COM_PORT = "COM6"  # 替换为你的云台串口（如"/dev/ttyUSB0"，Windows通常是COMx）
    BAUD_RATE = 115200  # 必须与云台控制板的波特率一致

    # 创建测试对象并执行测试
    tester = GimbalTester(COM_PORT, BAUD_RATE)
    if tester.connect():
        try:
            # 先让云台回到中间位置
            tester.send_command(0, 0)
            time.sleep(1)
            # 测试Yaw轴
            tester.test_yaw()
            # 测试Pitch轴
            tester.test_pitch()
            # 测试完成
            print("\n所有测试完成！如果云台按预期转动，说明连接正常。")
        except KeyboardInterrupt:
            print("\n用户中断测试")
        finally:
            tester.stop()
    else:
        print("无法连接到云台，请检查串口端口和波特率是否正确。")