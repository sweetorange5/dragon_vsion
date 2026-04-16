import time

import serial
import serial.tools.list_ports
import struct  # 用于float与字节转换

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

        # 尝试创建串口对象（固定8位数据位，1位停止位，无校验）
        _serial = serial.Serial(
            port=port,
            baudrate=baud_rate,
            timeout=0.1,
            bytesize=serial.EIGHTBITS,
            stopbits=serial.STOPBITS_ONE,
            parity=serial.PARITY_NONE
        )

        if _serial.is_open:
            print(f"[Connect] 串口初始化成功：{port}（波特率：{baud_rate}）")
            return True
        else:
            print(f"[Connect] 串口端口存在，但无法打开：{port}")
            return False

    except Exception as e:
        print(f"[Connect] 串口初始化失败：{str(e)}")
        return False


def send_aim_data(aim_id: int, dx: float, dy: float) -> bool:
    """
    发送瞄准参数到串口（10字节格式：帧头0xAA + dx(4字节大端float) + dy(4字节大端float) + 帧尾0x55）
    参数：
        aim_id: 瞄准装甲板的跟踪ID（当前格式未使用，保留参数兼容原有调用）
        dx: 装甲板中心与屏幕中心的X轴差值
        dy: 装甲板中心与屏幕中心的Y轴差值
    返回：
        True: 发送成功；False: 发送失败
    """
    global _serial
    # 串口状态检查
    if not _serial or not _serial.is_open:
        print(f"[Connect] 串口未就绪，无法发送数据（ID:{aim_id}）")
        return False

    try:
        # 1. 打包dx和dy为4字节大端序float（与接收端解析格式匹配）
        dx_bytes = struct.pack('>f', dx)  # '>f'表示大端序（网络字节序）
        dy_bytes = struct.pack('>f', dy)

        # 2. 构造10字节帧：帧头(0xAA) + dx(4字节) + dy(4字节) + 帧尾(0x55)
        frame = bytearray()
        frame.append(0xAA)          # 帧头（1字节）
        frame.extend(dx_bytes)      # dx数据（4字节）
        frame.extend(dy_bytes)      # dy数据（4字节）
        frame.append(0x55)          # 帧尾（1字节）

        # 3. 验证帧长度（必须为10字节）
        if len(frame) != 10:
            print(f"[Connect] 帧结构错误，实际长度：{len(frame)}字节（应为10字节）")
            return False

        # 4. 发送16进制帧数据
        sent_len = _serial.write(frame)
        if sent_len == 10:
            # 打印十六进制格式便于调试
            hex_str = " ".join(f"{b:02X}" for b in frame)
            print(f"[Connect] 发送成功：dx={dx:.1f}, dy={dy:.1f} | 帧：{hex_str}")
            return True
        else:
            print(f"[Connect] 发送不完整：应发10字节，实际发送{sent_len}字节")
            return False

    except serial.SerialException as e:
        print(f"[Connect] 串口通信异常：{str(e)}")
        return False
    except Exception as e:
        print(f"[Connect] 数据发送失败：{str(e)}")
        return False


def close_serial() -> None:
    """关闭串口连接"""
    global _serial
    if _serial and _serial.is_open:
        _serial.close()
        print(f"[Connect] 串口已关闭")


# 测试用（单独运行connect.py时验证功能）
if __name__ == "__main__":
    # 测试步骤：初始化→发送多组数据→关闭
    if init_serial("COM5", 115200):
        # 测试用例1：正向偏移
        send_aim_data(aim_id=2, dx=10.5, dy=20.0)
        # 测试用例2：反向偏移
        send_aim_data(aim_id=3, dx=-5.2, dy=-15.7)
        # 测试用例3：零偏移
        send_aim_data(aim_id=4, dx=0.0, dy=0.0)
        close_serial()
    else:
        print("测试提示：串口初始化未通过，可尝试更换端口后重试")