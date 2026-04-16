import serial
import serial.tools.list_ports
import time
import re
from threading import Thread  # 用线程实现串口接收与控制分离，避免阻塞


class PIDController:
    """PID控制器类，独立控制单轴（yaw或pitch）"""

    def __init__(self, kp: float, ki: float, kd: float,
                 output_min: float, output_max: float):
        self.kp = kp  # 比例系数
        self.ki = ki  # 积分系数
        self.kd = kd  # 微分系数
        self.output_min = output_min  # 输出最小值（限制电机输出范围）
        self.output_max = output_max  # 输出最大值
        self.last_error = 0.0  # 上一次误差（用于微分计算）
        self.integral = 0.0  # 积分项（累积误差）
        self.last_time = time.time()  # 上一次计算时间（用于计算时间差）

    def reset(self):
        """重置PID状态（如切换目标时清零积分）"""
        self.last_error = 0.0
        self.integral = 0.0
        self.last_time = time.time()

    def compute(self, target_error: float) -> float:
        """
        计算PID输出
        参数：target_error - 目标误差（如dx对应yaw轴，dy对应pitch轴）
        返回：输出控制量（如电机PWM、角度增量）
        """
        current_time = time.time()
        dt = current_time - self.last_time  # 时间差（秒）
        if dt < 0.001:  # 避免除以零（时间间隔过短）
            return 0.0

        # 1. 比例项：与当前误差成正比
        proportional = self.kp * target_error

        # 2. 积分项：累积误差（消除静态误差）
        # 积分饱和抑制：误差为0时不累积，输出超限后不累积
        if abs(target_error) > 1e-3 and not (
                (proportional + self.integral > self.output_max) or
                (proportional + self.integral < self.output_min)
        ):
            self.integral += self.ki * target_error * dt  # 积分 = 系数×误差×时间

        # 3. 微分项：与误差变化率成正比（抑制超调）
        derivative = self.kd * (target_error - self.last_error) / dt

        # 总输出 = 比例 + 积分 + 微分，并限制范围
        output = proportional + self.integral + derivative
        output = max(self.output_min, min(output, self.output_max))

        # 更新状态变量
        self.last_error = target_error
        self.last_time = current_time
        return output


class GimbalController:
    """云台控制器：接收串口数据+PID控制yaw/pitch轴"""

    def __init__(self, com_port: str, baud_rate: int):
        # 1. 串口配置（与发送端一致）
        self.serial_port = com_port
        self.baud_rate = baud_rate
        self.ser = None  # 串口对象
        self.running = False  # 运行标志位
        self.current_dx = 0.0  # 当前X方向误差
        self.current_dy = 0.0  # 当前Y方向误差

        # 2. PID参数配置（根据云台特性调试，以下为示例值）
        # Yaw轴（水平方向，对应dx误差）
        self.yaw_pid = PIDController(
            kp=0.8, ki=0.05, kd=0.1,
            output_min=-50, output_max=50  # 假设输出范围：-50~50（如PWM值）
        )
        # Pitch轴（垂直方向，对应dy误差）
        self.pitch_pid = PIDController(
            kp=0.7, ki=0.03, kd=0.08,
            output_min=-30, output_max=30  # Pitch轴输出范围通常小于Yaw轴
        )

        # 3. 云台状态
        self.current_aim_id = -999  # 当前瞄准的装甲板ID
        self.last_receive_time = time.time()  # 最后一次接收数据时间（超时判断）
        self.timeout_threshold = 0.5  # 超时阈值（秒）：超过此时长无数据则停止云台

    def init_serial(self) -> bool:
        """初始化接收串口"""
        try:
            # 列出可用串口（调试用）
            available_ports = [p.device for p in serial.tools.list_ports.comports()]
            print(f"[Gimbal] 可用串口：{available_ports}")

            self.ser = serial.Serial(
                port=self.serial_port,
                baudrate=self.baud_rate,
                timeout=0.1,
                parity=serial.PARITY_NONE,
                stopbits=serial.STOPBITS_ONE
            )
            if self.ser.is_open:
                print(f"[Gimbal] 串口接收初始化成功：{self.serial_port}")
                return True
            else:
                print(f"[Gimbal] 串口打开失败")
                return False
        except Exception as e:
            print(f"[Gimbal] 串口初始化异常：{str(e)}")
            return False

    def parse_data(self, data_str: str) -> tuple:
        """
        解析串口数据（格式："AIM,ID:xxx,dx:xxx.1,dy:xxx.1"）
        返回：(aim_id, dx, dy) 或 (None, None, None)（解析失败）
        """
        try:
            # 用正则表达式提取数据（兼容格式微小变动）
            pattern = r"AIM,ID:(\-?\d+),dx:(\-?\d+\.\d+),dy:(\-?\d+\.\d+)"
            match = re.match(pattern, data_str.strip())
            if not match:
                print(f"[Gimbal] 数据格式错误：{data_str}")
                return (None, None, None)

            aim_id = int(match.group(1))
            dx = float(match.group(2))  # Yaw轴误差（X方向）
            dy = float(match.group(3))  # Pitch轴误差（Y方向）
            return (aim_id, dx, dy)
        except Exception as e:
            print(f"[Gimbal] 数据解析失败：{str(e)}（数据：{data_str}）")
            return (None, None, None)

    def control_gimbal(self, yaw_output: float, pitch_output: float):
        """
        控制云台运动（需根据实际硬件修改）
        参数：yaw_output - Yaw轴控制量（如PWM、角度）
              pitch_output - Pitch轴控制量
        """
        # 示例：假设云台通过PWM控制，这里输出控制命令
        # 实际应用中需替换为你的电机驱动代码（如舵机：set_servo_angle；直流电机：set_pwm）
        print(f"[Gimbal] 控制命令 - Yaw: {yaw_output:.2f}, Pitch: {pitch_output:.2f}")

        # 硬件驱动示例（伪代码）：
        # yaw_motor.set_pwm(int(yaw_output))
        # pitch_motor.set_pwm(int(pitch_output))

    def receive_thread(self):
        """串口接收线程：持续读取数据并更新误差"""
        while self.running:
            if self.ser and self.ser.is_open:
                try:
                    # 读取一行数据（以换行符结尾）
                    data = self.ser.readline().decode("utf-8", errors="ignore")
                    if data:
                        self.last_receive_time = time.time()  # 更新接收时间
                        aim_id, dx, dy = self.parse_data(data)
                        if aim_id is not None:
                            self.current_aim_id = aim_id
                            self.current_dx = dx
                            self.current_dy = dy
                            # 打印接收信息（调试用）
                            print(f"[Gimbal] 接收成功 - ID:{aim_id}, dx:{dx:.1f}, dy:{dy:.1f}")
                except serial.SerialException as e:
                    print(f"[Gimbal] 串口接收异常：{str(e)}")
                    time.sleep(0.1)
            else:
                time.sleep(0.1)  # 串口未打开时休眠

    def control_thread(self):
        """控制线程：根据误差计算PID输出并控制云台"""
        while self.running:
            # 检查是否超时（无数据则停止云台）
            if time.time() - self.last_receive_time > self.timeout_threshold:
                if self.current_aim_id != -999:
                    print(f"[Gimbal] 超时无数据，停止云台")
                    self.current_aim_id = -999
                    self.yaw_pid.reset()
                    self.pitch_pid.reset()
                    self.control_gimbal(0, 0)  # 输出0，停止运动
                time.sleep(0.05)
                continue

            # 无目标时停止云台（ID=-999）
            if self.current_aim_id == -999:
                self.yaw_pid.reset()
                self.pitch_pid.reset()
                self.control_gimbal(0, 0)
                time.sleep(0.05)
                continue

            # 有目标时，获取最新误差（dx对应yaw，dy对应pitch）
            # 注意：dx为正表示目标在右，yaw需右转（输出为正）；dy为正表示目标在下，pitch需下转
            # 若方向相反，可在误差前加负号（如：dx = -dx）
            yaw_error = self.current_dx  # 用self.current_dx替代dx
            pitch_error = self.current_dy  # 用self.current_dy替代dy

            # 计算PID输出
            yaw_output = self.yaw_pid.compute(yaw_error)
            pitch_output = self.pitch_pid.compute(pitch_error)

            # 控制云台运动
            self.control_gimbal(yaw_output, pitch_output)

            # 控制频率（约20Hz，根据需要调整）
            time.sleep(0.05)

    def start(self):
        """启动云台控制（初始化+启动线程）"""
        if not self.init_serial():
            return
        self.running = True
        # 启动接收线程和控制线程
        self.recv_thread = Thread(target=self.receive_thread, daemon=True)
        self.ctrl_thread = Thread(target=self.control_thread, daemon=True)
        self.recv_thread.start()
        self.ctrl_thread.start()
        print(f"[Gimbal] 云台控制启动成功")

    def stop(self):
        """停止云台控制"""
        self.running = False
        if self.recv_thread.is_alive():
            self.recv_thread.join()
        if self.ctrl_thread.is_alive():
            self.ctrl_thread.join()
        if self.ser and self.ser.is_open:
            self.ser.close()
        # 停止时复位云台
        self.control_gimbal(0, 0)
        print(f"[Gimbal] 云台控制已停止")


if __name__ == "__main__":
    # 配置参数（根据实际硬件修改）
    COM_PORT = "COM5"  # 接收串口（需与发送端不同，或同一串口需半双工处理）
    BAUD_RATE = 115200  # 必须与发送端一致

    # 创建云台控制器并启动
    gimbal = GimbalController(COM_PORT, BAUD_RATE)
    gimbal.start()

    # 保持程序运行（按Ctrl+C退出）
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        gimbal.stop()
        print("程序已退出")