# 导入第三方库：明确各库在代码中的核心用途，避免功能混淆
import cv2  # OpenCV核心库：负责视频读取、图像预处理（模糊/二值化）、轮廓检测、绘图等核心操作
import numpy as np  # 数值计算库：处理图像像素矩阵（如数组转换、透视变换矩阵计算）
import math  # 数学工具库：用于欧氏距离计算、指数函数（如装甲板尺寸得分计算）
from typing import List, Tuple, Optional, Dict, Any  # 类型提示库：明确函数参数/返回值类型，提升代码可读性与类型检查
import os  # 操作系统库：处理文件路径（如获取视频文件名、判断文件存在性，本代码中辅助视频路径相关操作）


# ---------------------- 核心常量定义：统一数值标识，避免硬编码导致的维护困难 ----------------------
# 颜色类型常量：用于标记装甲板/灯条的颜色，取值固定便于逻辑判断
RED = 1  # 红色标识：代表红色装甲板或红色灯条
BLUE = 0  # 蓝色标识：代表蓝色装甲板或蓝色灯条

# 装甲板类型常量：用于区分装甲板尺寸，适配不同场景的检测需求
BIG_ARMOR = 1  # 大型装甲板标识：如机器人车身侧面的长条形装甲板
SMALL_ARMOR = 0  # 小型装甲板标识：如机器人炮塔的正方形装甲板
UNKNOWN_ARMOR = -1  # 未知装甲板标识：初始化时的默认类型，未完成判定前的临时状态


class LightDescriptor:
    """
    灯条描述符类：专门封装单个装甲板灯条（左右两侧发光条）的几何特征
    核心作用：将灯条的关键信息（尺寸、位置、角度）结构化存储，为后续装甲板配对提供统一数据格式
    """

    def __init__(self):
        """默认构造函数：初始化灯条所有属性为默认值（0或空），用于临时创建对象后动态赋值"""
        self.width = 0.0  # 灯条宽度（短边长度），单位：像素（灯条为长条状，宽度 < 长度）
        self.length = 0.0  # 灯条长度（长边长度），单位：像素
        self.center = (0.0, 0.0)  # 灯条中心坐标，格式：(x轴坐标, y轴坐标)，对应图像坐标系（左上角为原点）
        self.angle = 0.0  # 灯条旋转角度：与图像水平方向的夹角，范围已通过adjust_rec统一为 [-45°, 45°]
        self.area = 0.0  # 灯条近似面积：宽度 × 长度（简化计算，非精确轮廓面积），单位：像素²

    def __init__(self, light: Tuple[Tuple[float, float], Tuple[float, float], float]):
        """
        带参构造函数：通过旋转矩形数据直接初始化灯条属性（OpenCV常用数据格式）
        Args:
            light: 灯条的旋转矩形数据，格式为 (中心坐标, 尺寸, 角度)
                  - 中心坐标：(x, y)，灯条中心点的像素坐标
                  - 尺寸：(width, length)，灯条的宽（短边）和长（长边），单位：像素
                  - 角度：灯条与水平方向的夹角，单位：度
        """
        self.width = light[1][0]  # 从旋转矩形的"尺寸"元组中提取宽度（短边）
        self.length = light[1][1]  # 从旋转矩形的"尺寸"元组中提取长度（长边）
        self.center = light[0]  # 从旋转矩形中提取中心坐标
        self.angle = light[2]  # 从旋转矩形中提取旋转角度
        self.area = self.width * self.length  # 计算灯条近似面积（宽×长）

    def rec(self) -> Tuple[Tuple[float, float], Tuple[float, float], float]:
        """
        格式转换方法：将灯条属性打包为OpenCV兼容的旋转矩形格式
        核心作用：为后续绘图（如cv2.boxPoints计算顶点、cv2.polylines绘制轮廓）提供标准输入
        Returns:
            旋转矩形元组，格式与__init__的light参数一致：( (x, y), (width, length), angle )
        """
        return (self.center, (self.width, self.length), self.angle)


class ArmorParam:
    """
    装甲板检测参数配置类：集中管理所有检测相关的阈值与比例参数
    核心作用：统一参数入口，避免参数散落在代码各处导致的维护困难，便于后续调参优化
    """

    def __init__(self):
        # ---------------------- 1. 颜色与亮度阈值：控制灯条初步提取（区分目标灯条与背景）
        self.brightness_threshold = 90  # 亮度阈值：灰度图中像素值 > 此值时视为"亮区"（可能是灯条）
        self.color_threshold = 40  # 颜色阈值：颜色通道差值（如R-B）需 > 此值，过滤同亮度非目标颜色区域（如白色杂光）
        self.light_color_detect_extend_ratio = 1.1  # 灯条检测区域扩展比例：扩大灯条范围，避免漏检灯条边缘像素

        # ---------------------- 2. 灯条筛选阈值：排除不符合灯条特征的噪声轮廓
        self.light_min_area = 100.0  # 灯条最小面积：轮廓面积 < 此值（像素²）时，视为小噪声（如灰尘、杂光），直接过滤
        self.light_max_angle = 45.0  # 灯条最大角度：旋转角度 > 此值（度）时，不符合灯条"长条状"特征，过滤
        self.light_min_size = 5.0  # 灯条最小尺寸：宽/长比 < 此值时，视为过细轮廓（如发丝），过滤
        self.light_contour_min_solidity = 0.5  # 灯条轮廓紧凑度：轮廓面积/外接矩形面积 < 此值时，为不规则轮廓（如空洞多），过滤
        self.light_max_ratio = 0.25  # 灯条最大宽长比：宽度/长度 > 此值（如0.25即长<4倍宽）时，非长条状，过滤

        # ---------------------- 3. 灯光配对阈值：确保配对的是同一装甲板的左右灯条
        self.light_max_angle_diff_ = 7.0  # 左右灯条最大角度差：角度差 > 此值（度）时，视为不对称，不配对
        self.light_max_height_diff_ratio_ = 0.2  # 左右灯条长度差比例：|长1-长2|/max(长1,长2) > 此值时，尺寸不匹配，不配对
        self.light_max_y_diff_ratio_ = 1  # 左右灯条Y轴偏差比例：|y1-y2|/两灯平均长度 > 此值时，垂直方向不对齐，不配对
        self.light_min_x_diff_ratio_ = 1.5  # 左右灯条X轴间距比例：|x1-x2|/两灯平均长度 < 此值时，水平间距过小，不配对

        # ---------------------- 4. 装甲板类型判定阈值：区分大型/小型装甲板，过滤无效配对
        self.armor_big_armor_ratio = 3.2  # 大型装甲板判定比例：两灯中心距离/两灯平均长度 > 此值时，判定为大型装甲板
        self.armor_small_armor_ratio = 2.0  # 小型装甲板判定比例：两灯中心距离/两灯平均长度 < 此值时，判定为小型装甲板
        self.armor_min_aspect_ratio_ = 1.5  # 装甲板最小宽高比：比值 < 此值时，不符合装甲板宽长特征，过滤
        self.armor_max_aspect_ratio_ = 2.9  # 装甲板最大宽高比：比值 > 此值时，两灯间距过大，过滤

        # ---------------------- 5. 辅助参数：用于得分计算、跟踪等扩展功能
        self.sight_offset_normalized_base = 200.0  # 视野偏移归一化基准：将像素偏移转为统一比例（如瞄准偏差计算）
        self.area_normalized_base = 1000.0  # 面积归一化基准：计算装甲板尺寸得分时，统一不同大小装甲板的得分尺度
        self.enemy_color = BLUE  # 初始敌方颜色：默认敌方为蓝色（可通过ArmorDetector.init修改）
        self.max_track_num = 3000  # 最大跟踪数量：多装甲板跟踪时限制目标数量，避免内存溢出


class KalmanTracker:
    """卡尔曼滤波跟踪器：针对装甲板的位置（x,y）和速度（vx,vy）进行滤波"""

    def __init__(self, init_x, init_y):
        """
        初始化卡尔曼滤波
        Args:
            init_x: 初始x坐标（第一帧检测到的装甲板x）
            init_y: 初始y坐标（第一帧检测到的装甲板y）
        """
        # 1. 初始化卡尔曼滤波器（OpenCV内置实现）
        self.kalman = cv2.KalmanFilter(4, 2)  # 4：状态维度（x,y,vx,vy）；2：观测维度（x,y）

        # 2. 状态转移矩阵 F：描述如何从t-1帧状态预测t帧状态
        # 公式：x_t = x_{t-1} + vx_{t-1}*dt；y_t = y_{t-1} + vy_{t-1}*dt；vx、vy不变（假设短时间匀速）
        # dt=1（每帧时间间隔相同），所以F矩阵如下：
        self.kalman.transitionMatrix = np.array([
            [1, 0, 1, 0],
            [0, 1, 0, 1],
            [0, 0, 1, 0],
            [0, 0, 0, 1]
        ], dtype=np.float32)

        # 3. 观测矩阵 H：描述如何从状态向量中提取观测值（仅取x,y，忽略vx,vy）
        self.kalman.measurementMatrix = np.array([
            [1, 0, 0, 0],
            [0, 1, 0, 0]
        ], dtype=np.float32)

        # 4. 噪声协方差矩阵（关键参数，可根据实际情况调整）
        # 过程噪声 Q：描述运动的不确定性（值越小，认为运动越稳定，预测越可信）
        self.kalman.processNoiseCov = 1e-4 * np.eye(4, dtype=np.float32)
        # 观测噪声 R：描述检测的不确定性（值越小，认为检测越准确，观测越可信）
        self.kalman.measurementNoiseCov = 1e-2 * np.eye(2, dtype=np.float32)

        # 5. 初始化状态向量（第一帧的位置和速度，速度初始为0）
        self.kalman.statePost = np.array([[init_x], [init_y], [0], [0]], dtype=np.float32)

    def predict(self):
        """预测步骤：根据上一帧状态，预测当前帧的理论位置"""
        pred_state = self.kalman.predict()  # 预测的状态向量（x,y,vx,vy）
        return int(pred_state[0][0]), int(pred_state[1][0])  # 返回预测的位置（x,y）

    def update(self, meas_x, meas_y):
        """更新步骤：用当前帧检测到的位置，修正预测值"""
        # 构造观测向量（当前检测到的x,y）
        measurement = np.array([[meas_x], [meas_y]], dtype=np.float32)
        # 用观测值更新卡尔曼滤波，得到最优估计
        self.kalman.correct(measurement)
        # 返回更新后的最优位置
        corrected_state = self.kalman.statePost
        return int(corrected_state[0][0]), int(corrected_state[1][0])



class ArmorDescriptor:
    """
    装甲板描述符类：封装单个装甲板的完整信息（几何、得分、图像）
    核心作用：整合装甲板的所有关键数据，为后续操作（如瞄准、数字识别）提供统一数据结构
    """

    def __init__(self):
        """默认构造函数：初始化所有属性为默认值，用于临时创建对象后动态赋值"""
        self.lightPairs = [None, None]  # 左右灯条配对：存储两个灯条的旋转矩形（[0]=左灯，[1]=右灯）
        self.sizeScore = 0.0  # 尺寸得分：基于装甲板面积的得分（面积越大，得分越高，优先级越高）
        self.distScore = 0.0  # 距离得分：预留参数（用于基于距离的优先级排序，暂未实际使用）
        self.rotationScore = 0.0  # 旋转得分：基于灯条配对偏差的得分（偏差越小，得分越高，越接近标准装甲板）
        self.finalScore = 0.0  # 最终得分：综合尺寸、旋转等得分（暂未使用，可用于多装甲板选最优目标）
        self.vertex = [(0.0, 0.0)] * 4  # 装甲板四个顶点：按顺时针顺序（上左、上右、下右、下左），单位：像素
        self.frontImg = None  # 装甲板正视图：通过透视变换得到的正立矩形图像（用于后续数字识别，如识别装甲板上的"1""2"）
        self.type = UNKNOWN_ARMOR  # 装甲板类型：初始为未知（UNKNOWN_ARMOR），后续判定为BIG_ARMOR/SMALL_ARMOR

    def initialize(self, l_light: LightDescriptor, r_light: LightDescriptor, armor_type: int,
                   gray_img: np.ndarray, rotation_score: float, param: ArmorParam):
        """
        装甲板初始化核心方法：通过左右灯条信息计算装甲板的顶点、类型、得分与正视图
        Args:
            l_light: 左侧灯条描述符（LightDescriptor对象），存储左侧灯条的几何信息
            r_light: 右侧灯条描述符（LightDescriptor对象），存储右侧灯条的几何信息
            armor_type: 装甲板类型（BIG_ARMOR=1 或 SMALL_ARMOR=0），提前判定的类型
            gray_img: 颜色分离后的灰度图（仅保留敌方灯条信息），用于提取装甲板正视图
            rotation_score: 旋转得分（由灯条配对偏差计算得出），反映装甲板的规整程度
            param: 装甲板检测参数配置（ArmorParam对象），用于计算尺寸得分
        """
        # 1. 存储左右灯条的旋转矩形（便于后续绘图或复用灯条数据）
        self.lightPairs[0] = l_light.rec()
        self.lightPairs[1] = r_light.rec()

        # 2. 扩展灯条区域：垂直方向扩展2倍，确保覆盖灯条上下方的装甲板主体（避免仅检测灯条而漏检装甲板）
        ex_l_size = (int(self.lightPairs[0][1][0]), int(self.lightPairs[0][1][1] * 2))  # 左灯扩展后尺寸（宽不变，长×2）
        ex_r_size = (int(self.lightPairs[1][1][0]), int(self.lightPairs[1][1][1] * 2))  # 右灯扩展后尺寸
        ex_l_light = (self.lightPairs[0][0], ex_l_size, self.lightPairs[0][2])  # 左灯扩展后的旋转矩形
        ex_r_light = (self.lightPairs[1][0], ex_r_size, self.lightPairs[1][2])  # 右灯扩展后的旋转矩形

        # 3. 计算扩展灯条的四个顶点：通过旋转矩形顶点确定装甲板的大致范围
        pts_l = self.get_rotated_rect_points(ex_l_light)  # 左灯扩展后的顶点（顺序：左下、右下、右上、左上）
        pts_r = self.get_rotated_rect_points(ex_r_light)  # 右灯扩展后的顶点

        # 4. 确定装甲板四个顶点：按"上左、上右、下右、下左"顺时针排序（符合透视变换的源点要求）
        upper_l = pts_l[2]  # 左灯的"右上顶点" → 装甲板的"上左顶点"
        lower_l = pts_l[3]  # 左灯的"左上顶点" → 装甲板的"下左顶点"
        upper_r = pts_r[1]  # 右灯的"右下顶点" → 装甲板的"上右顶点"
        lower_r = pts_r[0]  # 右灯的"左下顶点" → 装甲板的"下右顶点"
        self.vertex = [upper_l, upper_r, lower_r, lower_l]

        # 5. 存储装甲板类型与旋转得分（直接赋值传入的参数）
        self.type = armor_type
        self.rotationScore = rotation_score

        # 6. 提取装甲板正视图：通过透视变换将倾斜装甲板转为正立矩形（便于后续数字识别）
        self.get_front_img(gray_img)

        # 7. 计算尺寸得分：基于装甲板面积的指数函数（面积越大，得分呈指数增长，优先级越高）
        armor_area = cv2.contourArea(np.array(self.vertex))  # 计算装甲板实际轮廓面积（像素²）
        normalized_area = armor_area / param.area_normalized_base  # 面积归一化（除以基准值，统一得分尺度）
        self.sizeScore = math.exp(normalized_area)  # 指数转换（放大面积差异对得分的影响）

    @staticmethod
    def get_rotated_rect_points(rot_rect: Tuple[Tuple[float, float], Tuple[float, float], float]) -> List[Tuple[float, float]]:
        """
        静态方法：计算旋转矩形的四个顶点坐标（封装OpenCV的boxPoints功能）
        Args:
            rot_rect: 旋转矩形元组，格式：( (x, y), (width, length), angle )
        Returns:
            顶点列表，顺序为 [左下、右下、右上、左上]（OpenCV.boxPoints的默认返回顺序），每个顶点为(x, y)元组
        """
        box = cv2.boxPoints(rot_rect)  # OpenCV内置函数：根据旋转矩形计算四个顶点（返回np.ndarray数组）
        return [(p[0], p[1]) for p in box]  # 转换为Python元组列表，便于后续处理

    def get_front_img(self, gray_img: np.ndarray):
        """
        提取装甲板正视图：通过透视变换将倾斜的四边形装甲板转为正立的标准矩形
        核心目的：正视图可消除倾斜影响，便于后续数字识别（如装甲板上的数字需正立才能准确识别）
        Args:
            gray_img: 颜色分离后的灰度图（仅保留敌方灯条信息），用于提取正视图像素
        """
        # 1. 解包装甲板四个顶点（从initialize方法中计算的self.vertex获取）
        tl, tr, br, bl = self.vertex  # tl=上左, tr=上右, br=下右, bl=下左（透视变换的"源点"）

        # 2. 定义正视图的固定尺寸：根据装甲板类型区分（统一尺寸便于后续数字识别模型输入）
        if self.type == BIG_ARMOR:
            width, height = 92, 50  # 大型装甲板正视图尺寸：宽92像素，高50像素（根据实际装甲板尺寸标定）
        else:
            width, height = 50, 50  # 小型装甲板正视图尺寸：宽50像素，高50像素（正方形适配小型装甲板）

        # 3. 定义透视变换的"源点"与"目标点"
        src = np.float32([tl, tr, br, bl])  # 源点：装甲板在原图像中的倾斜四边形顶点
        dst = np.float32([[0, 0], [width, 0], [width, height], [0, height]])  # 目标点：正视图的标准矩形顶点

        # 4. 执行透视变换：将原图像中的装甲板区域映射到正视图
        persp_mat = cv2.getPerspectiveTransform(src, dst)  # 计算透视变换矩阵（描述源点到目标点的映射关系）
        self.frontImg = cv2.warpPerspective(gray_img, persp_mat, (width, height))  # 应用矩阵得到正视图（灰度图）

    def clear(self):
        """
        重置装甲板属性：将所有属性恢复为默认值
        核心作用：实现对象复用（如多帧检测时，无需重复创建对象，节省内存与时间）
        """
        self.rotationScore = 0
        self.sizeScore = 0
        self.distScore = 0
        self.finalScore = 0
        self.vertex = [(0.0, 0.0)] * 4
        self.type = UNKNOWN_ARMOR


class ArmorDetector:
    """
    装甲板检测器类：整合完整检测流程（从图像输入到装甲板输出）
    核心作用：对外提供统一的检测接口（detect方法），对内封装图像预处理、灯条提取、配对等细节
    """

    def __init__(self):
        """默认构造函数：初始化检测器的核心属性，设置默认值"""
        self._enemy_color = BLUE  # 敌方颜色：默认敌方为蓝色（可通过init方法修改）
        self._self_color = RED  # 己方颜色：默认己方为红色（与敌方颜色互斥）
        self._roi = None  # 感兴趣区域（ROI）：格式(x, y, w, h)，仅在ROI内检测以提高效率
        self._src_img = None  # 原始输入图像：存储完整的BGR格式图像（深拷贝避免原图像被修改）
        self._roi_img = None  # ROI区域图像：原始图像的子区域（排除边缘噪声，检测核心区域）
        self._gray_img = None  # 颜色分离后的灰度图：仅保留敌方灯条的亮度信息，用于后续处理
        self._armors = []  # 检测到的装甲板列表：存储ArmorDescriptor对象，检测成功后可从中获取结果
        self._debug_img = None  # 调试图像：基于ROI图像绘制轮廓、灯条、装甲板标记，用于可视化调试
        self._param = ArmorParam()  # 检测参数配置：关联ArmorParam类，获取所有检测阈值

    def init(self, self_color: int):
        """
        检测器初始化：设置己方颜色，自动推导并设置敌方颜色
        核心作用：避免手动设置敌方颜色导致的配置错误（如己方为红色时，敌方必然为蓝色）
        Args:
            self_color: 己方颜色（RED=1 或 BLUE=0）
        """
        if self_color == RED:
            self._enemy_color = BLUE  # 己方为红色 → 敌方为蓝色
        else:
            self._enemy_color = RED  # 己方为蓝色 → 敌方为红色
        self._self_color = self_color  # 存储己方颜色，便于后续逻辑判断

    def load_img(self, img: np.ndarray):
        """
        加载图像并设置感兴趣区域（ROI）
        核心作用：1. 深拷贝原始图像避免后续修改影响；2. 设置ROI排除边缘噪声，减少计算量
        Args:
            img: 输入图像（BGR格式，OpenCV默认读取格式，如视频帧、摄像头帧）
        """
        self._src_img = img.copy()  # 深拷贝原始图像：防止后续预处理（如裁剪、模糊）修改原图像
        height, width = self._src_img.shape[:2]  # 获取图像尺寸：shape[0]为高（像素），shape[1]为宽（像素）

        # 设置ROI：从图像边缘向内偏移50像素（排除镜头边缘的杂光、暗角等噪声）
        # ROI格式：(x, y, w, h) → x=左边界坐标，y=上边界坐标，w=ROI宽度，h=ROI高度
        self._roi = (50, 50, width - 100, height - 100)  # 左右各偏移50→宽减100，上下各偏移50→高减100
        x, y, w, h = self._roi  # 解包ROI参数
        self._roi_img = self._src_img[y:y + h, x:x + w].copy()  # 裁剪原始图像，提取ROI区域

    def detect(self) -> int:
        """
        核心检测流程：从图像预处理到装甲板生成的完整流程
        流程顺序：颜色分离 → 高斯模糊 → 亮度二值化 → 形态学优化 → 轮廓检测 → 灯条筛选 → 灯光配对 → 装甲板生成
        Returns:
            0：检测成功（至少检测到1个有效装甲板）；-1：检测失败（未检测到灯条或有效装甲板）
        """
        # 1. 颜色分离：突出敌方灯条，过滤其他颜色（如己方颜色、背景色）
        self._gray_img = self.separate_colors()

        # 2. 高斯模糊：降低图像噪声对后续二值化的影响（核尺寸(5,5)为平衡降噪效果与细节保留的常用值）
        self._gray_img = cv2.GaussianBlur(self._gray_img, (5, 5), 0)

        # 3. 亮度二值化：将灰度图转为黑白二值图，仅保留灯条"亮区"（黑色背景，白色灯条）
        _, bin_bright_img = cv2.threshold(
            self._gray_img,  # 输入图像：颜色分离后的灰度图
            90,  # 亮度阈值：像素值>90设为255（白色），否则为0（黑色）
            255,  # 最大值：二值化后白色像素的取值（固定为255）
            cv2.THRESH_BINARY  # 二值化类型：简单阈值（高于阈值为白，低于为黑）
        )

        # 4. 形态学操作：优化二值图，填充灯条空洞、去除小噪声（确保灯条轮廓完整）
        # 4.1 闭运算（先膨胀后腐蚀）：填充灯条内部的小空洞（椭圆核更适配灯条的不规则形状）
        close_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 7))  # 创建5×5椭圆结构核
        bin_bright_img = cv2.morphologyEx(bin_bright_img, cv2.MORPH_CLOSE, close_kernel, iterations=10)
        # 4.2 开运算（先腐蚀后膨胀）：去除图像中的小噪声点（矩形核适合去除细小的点状噪声）
        open_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 6))  # 创建3×3矩形结构核
        bin_bright_img = cv2.morphologyEx(bin_bright_img, cv2.MORPH_OPEN, open_kernel, iterations=1)

        # 5. 轮廓填充：处理闭运算未填充的较大空洞（确保灯条轮廓为实心，避免后续轮廓检测误判）
        contours, _ = cv2.findContours(bin_bright_img.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            # 填充轮廓内部：thickness=-1表示填充整个轮廓区域（非仅绘制边缘）
            cv2.drawContours(bin_bright_img, [cnt], -1, 255, thickness=cv2.FILLED)

        # 6. 腐蚀操作：细化灯条轮廓，去除边缘的毛刺与细小凸起（避免后续轮廓拟合出现不规则形状）
        bin_bright_img = cv2.erode(bin_bright_img, close_kernel, iterations=1)
        #cv2.imshow('bin_bright_img', bin_bright_img)

        # 7. 轮廓检测：从优化后的二值图中提取所有外部轮廓（仅保留最外层轮廓，排除嵌套子轮廓）
        contours, _ = cv2.findContours(
            bin_bright_img.copy(),  # 输入二值图：深拷贝避免原图像被修改
            cv2.RETR_EXTERNAL,  # 轮廓检索模式：只保留外部轮廓
            cv2.CHAIN_APPROX_SIMPLE  # 轮廓逼近方法：简化轮廓点（如水平/垂直线只保留端点），减少计算量
        )

        # 8. 初始化调试图像：基于ROI彩色图像创建，用于绘制检测过程标记（便于观察调试）
        self._debug_img = self._roi_img.copy()
        # 绘制所有检测到的轮廓（绿色，线宽1）：观察轮廓提取效果
        cv2.drawContours(self._debug_img, contours, -1, (0, 255, 0), 1)

        # 9. 灯条筛选：从所有轮廓中筛选出符合灯条特征的轮廓，生成灯条描述符列表
        light_infos = []  # 存储有效灯条的LightDescriptor对象
        self.filter_contours(contours, light_infos)  # 调用筛选方法
        if not light_infos:  # 无有效灯条（列表为空），返回检测失败
            return -1

        # 10. 绘制灯条：在调试图像上绘制有效灯条（黄色旋转矩形，线宽2），观察灯条提取效果
        self.draw_light_info(light_infos)

        # 11. 灯光配对：将有效灯条两两配对，生成符合装甲板结构的装甲板列表
        self._armors = self.match_armor(light_infos)  # 调用配对方法
        if not self._armors:  # 无有效装甲板（列表为空），返回检测失败
            return -1

        # 12. 绘制装甲板：在调试图像上绘制检测到的装甲板（绿色多边形+类型标签），展示最终结果
        for armor in self._armors:
            # 转换顶点格式：转为int32类型（OpenCV绘图要求），调整形状为(4,1,2)（符合多边形绘制格式）
            points = np.array(armor.vertex, np.int32).reshape((-1, 1, 2))
            # 绘制装甲板轮廓（绿色，闭合多边形，线宽2）
            cv2.polylines(self._debug_img, [points], True, (0, 255, 0), 2)
            # 生成装甲板类型标签（大型/小型）
            armor_type = "Big Armor" if armor.type == BIG_ARMOR else "Small Armor"
            # 在装甲板左上角顶点上方10像素处绘制标签（黄色文字，字体大小0.5，线宽2）
            cv2.putText(self._debug_img, armor_type,
                        (int(points[0][0][0]), int(points[0][0][1]) - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)

        # 检测成功：至少有1个有效装甲板，返回0
        return 0

    def separate_colors(self) -> np.ndarray:
        """
        颜色分离：根据敌方颜色，提取对应的颜色通道差值，生成灰度图
        核心原理：敌方灯条的目标颜色在对应通道亮度高（如红色灯条R通道高），其他通道低，通过差值突出目标
        Returns:
            单通道灰度图（uint8类型，像素值0~255），仅保留敌方灯条的亮度信息
        """
        # 拆分ROI图像的B、G、R三通道（OpenCV读取的图像默认是BGR格式，split后顺序为[B, G, R]）
        channels = cv2.split(self._roi_img)
        if self._enemy_color == RED:
            # 敌方为红色：用R通道（索引2）减去B通道（索引0），突出红色区域（红色区域差值大，其他区域差值小）
            gray_img = cv2.subtract(channels[2], channels[0])
        else:
            # 敌方为蓝色：用B通道（索引0）减去R通道（索引2），突出蓝色区域（蓝色区域差值大，其他区域差值小）
            gray_img = cv2.subtract(channels[0], channels[2])
        return gray_img

    def filter_contours(self, contours: List[np.ndarray], light_infos: List[LightDescriptor]):
        """
        轮廓筛选：遍历所有轮廓，排除不符合灯条特征的噪声，保留有效灯条并生成描述符
        筛选逻辑：面积→轮廓点数→旋转矩形拟合→宽长比→紧凑度，多维度过滤确保灯条准确性
        Args:
            contours: 输入轮廓列表（从二值图中检测到的所有外部轮廓）
            light_infos: 输出灯条列表（存储筛选后的有效灯条，LightDescriptor对象）
        """
        for contour in contours:  # 遍历每个轮廓
            # 1. 面积过滤：排除小噪声轮廓（面积 < 灯条最小面积）
            contour_area = cv2.contourArea(contour)  # 计算轮廓的实际面积（像素²）
            if contour_area < self._param.light_min_area:
                continue

            # 2. 轮廓点数过滤：排除点数过少的轮廓（<5个点无法用椭圆拟合旋转矩形）
            if len(contour) < 5:
                continue

            # 3. 拟合旋转矩形：用椭圆拟合轮廓，获取灯条的中心、尺寸、角度（OpenCV适合不规则轮廓的拟合）
            light_rot_rect = cv2.fitEllipse(contour)  # 返回旋转矩形元组：(中心, 尺寸, 角度)
            # 转为列表便于后续修改（元组不可变，列表可变）
            light_rec = [list(light_rot_rect[0]), list(light_rot_rect[1]), light_rot_rect[2]]
            self.adjust_rec(light_rec)  # 调整角度与宽长，统一格式（角度[-45°,45°]，宽<长）

            # 4. 宽长比过滤：排除非长条状轮廓（宽/长 > 灯条最大宽长比）
            width, height = light_rec[1]  # 调整后的宽（短边）和长（长边）
            if width / height > self._param.light_max_ratio:
                continue

            # 5. 紧凑度过滤：排除不规则轮廓（轮廓面积/外接矩形面积 < 最小紧凑度）
            if contour_area / (width * height) < self._param.light_contour_min_solidity:
                continue

            # 6. 扩展灯条区域：按比例扩大灯条尺寸，确保覆盖灯条边缘像素（避免后续配对漏检）
            light_rec[1] = (
                width * self._param.light_color_detect_extend_ratio,  # 宽度×扩展比例
                height * self._param.light_color_detect_extend_ratio   # 长度×扩展比例
            )

            # 7. 生成灯条描述符：将调整后的旋转矩形转为LightDescriptor对象，加入输出列表
            adjusted_rot_rect = (tuple(light_rec[0]), tuple(light_rec[1]), light_rec[2])  # 转回元组格式
            light_infos.append(LightDescriptor(adjusted_rot_rect))

    def draw_light_info(self, light_infos: List[LightDescriptor]):
        """
        绘制灯条：在调试图像上绘制有效灯条的旋转矩形（黄色），用于可视化灯条提取效果
        Args:
            light_infos: 有效灯条列表（LightDescriptor对象），需绘制的灯条
        """
        for light_info in light_infos:  # 遍历每个灯条
            rot_rect = light_info.rec()  # 获取灯条的旋转矩形（标准格式）
            # 计算旋转矩形的四个顶点（转为int32类型，符合OpenCV绘图要求）
            points = cv2.boxPoints(rot_rect).astype(np.int32)
            points = points.reshape((-1, 1, 2))  # 调整形状为(4,1,2)，符合cv2.polylines的输入格式
            # 绘制灯条轮廓（黄色，闭合多边形，线宽2）
            cv2.polylines(self._debug_img, [points], True, (0, 255, 255), 2)

    def match_armor(self, light_infos: List[LightDescriptor]) -> List[ArmorDescriptor]:
        """
        灯光配对：将有效灯条按X坐标排序，两两配对生成装甲板，确保每个灯条仅配对一次
        核心逻辑：基于角度、长度、位置等偏差阈值，筛选出符合装甲板结构的灯条对
        Args:
            light_infos: 有效灯条列表（LightDescriptor对象）
        Returns:
            装甲板列表（ArmorDescriptor对象），存储所有符合条件的装甲板
        """
        armors = []  # 存储最终生成的装甲板
        # 1. 灯条按X坐标排序：确保左侧灯条在左，右侧灯条在右（便于从左到右依次配对）
        light_infos.sort(key=lambda x: x.center[0])
        # 2. 配对状态标记：避免灯条重复配对（True=已配对，False=未配对）
        is_matched = [False] * len(light_infos)

        # 3. 双重循环配对：i为左侧灯条索引，j为右侧灯条索引（j > i，避免重复配对）
        for i in range(len(light_infos)):
            if is_matched[i]:  # 跳过已配对的左侧灯条
                continue
            left_light = light_infos[i]  # 当前未配对的左侧灯条

            for j in range(i + 1, len(light_infos)):
                if is_matched[j]:  # 跳过已配对的右侧灯条
                    continue
                right_light = light_infos[j]  # 当前未配对的右侧灯条

                # 4. 角度差过滤：左右灯条角度差过大（>阈值），视为不对称，不配对
                angle_diff = abs(left_light.angle - right_light.angle)
                if angle_diff > self._param.light_max_angle_diff_:
                    continue

                # 5. 长度差比例过滤：左右灯条长度差异过大（>阈值），视为尺寸不匹配，不配对
                max_len = max(left_light.length, right_light.length)  # 取两灯长度最大值
                len_diff_ratio = abs(left_light.length - right_light.length) / max_len  # 计算长度差比例
                if len_diff_ratio > self._param.light_max_height_diff_ratio_:
                    continue

                # 6. 计算关键距离与比例：用于后续过滤与装甲板类型判定
                # 6.1 两灯中心欧氏距离：衡量两灯的空间间距
                dis = math.hypot(
                    left_light.center[0] - right_light.center[0],  # X轴间距
                    left_light.center[1] - right_light.center[1]   # Y轴间距
                )
                # 6.2 两灯平均长度：统一不同长度灯条的判断尺度
                mean_len = (left_light.length + right_light.length) / 2
                # 6.3 Y轴偏差比例：衡量两灯垂直方向对齐程度（归一化后更通用）
                y_diff = abs(left_light.center[1] - right_light.center[1])
                y_diff_ratio = y_diff / mean_len
                # 6.4 X轴间距比例：衡量两灯水平方向间距合理性（归一化后更通用）
                x_diff = abs(left_light.center[0] - right_light.center[0])
                x_diff_ratio = x_diff / mean_len
                # 6.5 装甲板宽高比：两灯间距/平均长度，用于判定类型与有效性
                ratio = dis / mean_len

                # 7. 位置与比例过滤：排除不符合装甲板结构的配对
                if (y_diff_ratio > self._param.light_max_y_diff_ratio_ or  # 垂直方向不对齐
                        x_diff_ratio < self._param.light_min_x_diff_ratio_ or  # 水平间距过小
                        ratio < self._param.armor_min_aspect_ratio_ or  # 宽高比过小
                        ratio > self._param.armor_max_aspect_ratio_):  # 宽高比过大
                    continue

                # 8. 判定装甲板类型：根据宽高比区分大型/小型
                armor_type = BIG_ARMOR if ratio > self._param.armor_big_armor_ratio else SMALL_ARMOR

                # 9. 计算旋转得分：偏差越小得分越高（负值，越接近0优先级越高）
                if armor_type == BIG_ARMOR:
                    # 大型装甲板：比例偏差 = max(标准比例 - 实际比例, 0)（仅计算低于标准的偏差）
                    rati_off = max(self._param.armor_big_armor_ratio - ratio, 0)
                else:
                    # 小型装甲板：用小型装甲板的标准比例计算偏差
                    rati_off = max(self._param.armor_small_armor_ratio - ratio, 0)
                y_off = y_diff_ratio  # Y轴偏差比例（已归一化）
                rotation_score = -(rati_off ** 2 + y_off ** 2)  # 得分取负（偏差小→得分高）

                # 10. 生成装甲板描述符：初始化对象并加入列表
                armor = ArmorDescriptor()
                armor.initialize(left_light, right_light, armor_type, self._gray_img, rotation_score, self._param)
                armors.append(armor)

                # 11. 标记灯条为已配对：避免当前灯条后续与其他灯条配对
                is_matched[i] = True
                is_matched[j] = True
                break  # 每个左侧灯条仅配对一个右侧灯条（找到第一个符合条件的即退出）

        return armors

    @staticmethod
    def adjust_rec(rot_rect: List[Any]):
        """
        静态方法：调整旋转矩形的角度与宽长，统一格式（角度[-45°,45°]，宽<长）
        核心作用：标准化灯条数据，避免因角度、宽长混淆导致后续筛选/配对误判
        Args:
            rot_rect: 旋转矩形列表（需原地修改），格式：[ [x, y], [width, length], angle ]
        """
        angle = rot_rect[2]  # 当前旋转矩形的角度（度）
        width, height = rot_rect[1]  # 当前旋转矩形的宽和长（像素）

        # 1. 统一角度范围：将角度调整到[-90°, 90°)（避免角度超过90°导致宽长定义混淆）
        while angle >= 90.0:
            angle -= 180.0  # 角度≥90°时减180°（如90°→-90°，120°→-60°）
        while angle < -90.0:
            angle += 180.0  # 角度<-90°时加180°（如-120°→60°，-180°→0°）

        # 2. 调整宽长与角度：确保宽<长（灯条为长条状，宽=短边，长=长边），角度∈[-45°,45°]
        if angle >= 45.0:
            # 角度≥45°：交换宽长（此时原长为短边，原宽为长边），角度减90°（如60°→-30°）
            rot_rect[1] = (height, width)
            angle -= 90.0
        elif angle < -45.0:
            # 角度<-45°：交换宽长，角度加90°（如-60°→30°）
            rot_rect[1] = (height, width)
            angle += 90.0

        # 3. 保存调整后的角度（更新旋转矩形列表）
        rot_rect[2] = angle


# ---------------------- 视频流识别主入口：读取视频文件，执行装甲板检测并对比显示 ----------------------
if __name__ == "__main__":
    video_path = r"C:\Users\瑞\robomaster\.vidoe_material\blue_bluck.mp4"
    detector = ArmorDetector()
    detector.init(self_color=RED)
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"无法打开视频：{video_path}")
        exit()

    # 卡尔曼跟踪器初始化
    kalman_tracker = None
    window_name = "Armor Detection + Kalman Tracking"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, 1280, 485)

    while True:
        ret, frame = cap.read()
        if not ret:
            print("视频结束")
            break
        frame1 = frame.copy()

        # 1. 执行装甲板检测
        detector.load_img(frame)
        detect_status = detector.detect()
        detected_armor = None
        if detect_status == 0 and detector._armors:
            detected_armor = detector._armors[0]
            # 获取装甲板中心位置（四个顶点平均值）
            armor_vertices = np.array(detected_armor.vertex)
            meas_x = np.mean(armor_vertices[:, 0])
            meas_y = np.mean(armor_vertices[:, 1])

        # ---------------------- 卡尔曼滤波逻辑 ----------------------
        if detected_armor:
            # 情况1：检测到装甲板
            if kalman_tracker is None:
                kalman_tracker = KalmanTracker(meas_x, meas_y)
                corrected_x, corrected_y = int(meas_x), int(meas_y)
            else:
                kalman_tracker.predict()
                corrected_x, corrected_y = kalman_tracker.update(meas_x, meas_y)

            # 1. 绘制“检测到的位置”（黄色圆）+ 文本标签
            cv2.circle(frame, (int(meas_x), int(meas_y)), 5, (0, 255, 255), -1)  # 去掉label参数
            cv2.putText(frame, "Detected", (int(meas_x) + 10, int(meas_y) - 10),  # 单独加标签
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)

            # 2. 绘制“滤波后的位置”（红色圆）+ 文本标签
            cv2.circle(frame, (corrected_x, corrected_y), 5, (0, 0, 255), -1)  # 去掉label参数
            cv2.putText(frame, "Kalman Corrected", (corrected_x + 10, corrected_y - 10),  # 单独加标签
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
        else:
            # 情况2：未检测到装甲板，绘制“预测位置”（蓝色圆）+ 文本标签
            if kalman_tracker:
                pred_x, pred_y = kalman_tracker.predict()
                cv2.circle(frame, (pred_x, pred_y), 5, (255, 0, 0), -1)  # 去掉label参数
                cv2.putText(frame, "Kalman Predicted", (pred_x + 10, pred_y - 10),  # 单独加标签
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)

        # 叠加检测结果并显示
        if detector._debug_img is not None:
            x, y, w, h = detector._roi
            frame[y:y + h, x:x + w] = detector._debug_img
        cv2.imshow(window_name, np.hstack((frame1, frame)))

        if cv2.waitKey(int(1000 / cap.get(cv2.CAP_PROP_FPS))) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()