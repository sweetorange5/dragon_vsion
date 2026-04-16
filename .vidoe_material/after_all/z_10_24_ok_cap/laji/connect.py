import serial
import serial.tools.list_ports

# 全局串口对象（供模块内函数共享）
_serial = None


def init_serial(port: str, baud_rate: int) -> bool:
    """
    初始化串口连接
    参数：
        port: 串口端口（如"COM6"、"/dev/ttyUSB0"）
        baud_rate: 波特率（需与接收端一致）
    返回：
        True: 初始化成功；False: 初始化失败
    """
    global _serial
    try:
        # 列出所有可用串口（方便调试时排查端口问题）
        available_ports = [p.device for p in serial.tools.list_ports.comports()]
        print(f"[Connect] 可用串口列表: {available_ports}")

        # 若已有打开的串口，先关闭再重新初始化
        if _serial and _serial.is_open:
            _serial.close()

        # 尝试创建串口对象
        _serial = serial.Serial(
            port=port,
            baudrate=baud_rate,
            timeout=0.1,  # 超时时间（避免阻塞）
            parity=serial.PARITY_NONE,
            stopbits=serial.STOPBITS_ONE
        )

        if _serial.is_open:
            print(f"[Connect] 串口初始化成功：{port}（波特率：{baud_rate}）")
            return True
        else:
            print(f"[Connect] 串口端口存在，但无法打开：{port}")
            return False

    except Exception as e:
        print(f"[Connect] 串口初始化失败：{str(e)}")
        # 初始化失败时不清除_serial旧对象（可能是临时错误，保留状态供后续重试）
        return False


def send_aim_data(aim_id: int, dx: float, dy: float) -> bool:
    """
    发送瞄准参数到串口
    参数：
        aim_id: 瞄准装甲板的跟踪ID（-1表示无目标）
        dx: 装甲板中心与屏幕中心的X轴差值
        dy: 装甲板中心与屏幕中心的Y轴差值
    返回：
        True: 发送成功；False: 发送失败（不影响模块可用性）
    """
    global _serial
    # 多重检查：串口对象存在且处于打开状态
    if not _serial:
        print(f"[Connect] 串口未初始化，无法发送数据（ID:{aim_id}）")
        return False
    if not _serial.is_open:
        print(f"[Connect] 串口已关闭，无法发送数据（ID:{aim_id}）")
        return False

    try:
        # 格式化数据（格式："AIM,ID:xxx,dx:xxx.1,dy:xxx.1\n"）
        #data_str = f"AIM,ID:{aim_id},dx:{dx:.1f},dy:{dy:.1f}\n"
        data_str = f"dx:{dx:.1f},dy:{dy:.1f}\n"
        # 编码并发送
        _serial.write(data_str.encode("utf-8"))
        print(f"[Connect] 发送成功：{data_str.strip()}")
        return True

    except serial.SerialException as e:
        # 串口特定异常（如连接中断），仅提示不关闭模块
        print(f"[Connect] 串口通信异常：{str(e)}（数据：{data_str.strip()}）")
        return False
    except Exception as e:
        # 其他未知异常，同样仅提示
        print(f"[Connect] 数据发送失败：{str(e)}（数据：{data_str.strip()}）")
        return False


def close_serial() -> None:
    """关闭串口连接（仅主动调用时执行）"""
    global _serial
    if _serial and _serial.is_open:
        _serial.close()
        print(f"[Connect] 串口已关闭")
    # 不提示"未打开"信息，避免主程序频繁调用时的冗余输出


# 测试用（单独运行connect.py时验证功能）
if __name__ == "__main__":
    # 测试步骤：1. 初始化 2. 发送测试数据 3. 模拟异常后再次尝试 4. 关闭
    if init_serial("COM6", 115200):
        send_aim_data(aim_id=2, dx=25.3, dy=-18.1)
        # 模拟串口被意外关闭的情况
        if _serial:
            _serial.close()
        # 尝试发送（应失败但不崩溃）
        send_aim_data(aim_id=3, dx=10.0, dy=5.0)
        # 重新初始化后再次发送
        if init_serial("COM6", 115200):
            send_aim_data(aim_id=4, dx=-3.2, dy=9.7)
        close_serial()
    else:
        print("测试提示：串口初始化未通过，可尝试更换端口后重试")

