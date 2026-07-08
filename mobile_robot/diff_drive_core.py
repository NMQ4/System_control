import math
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Tuple

import numpy as np


# ============================================================
# 1. THAM SỐ ROBOT VÀ MÔ PHỎNG
# ============================================================
WHEEL_RADIUS = 0.06       # [m]
WHEEL_BASE = 0.36         # [m]
MAX_WHEEL_SPEED = 24.0    # [rad/s]

DT = 0.02                 # [s], 50 Hz
SIM_SPEED = 1.0
START_WITH_OFFSET = False

# ============================================================
# 2. HỆ SỐ PID TRACKING
# ============================================================
KPX = 4.0
KIX = 0.20
KDX = 0.25

KPY = 7.5
KIY = 0.10
KDY = 0.35

KPTH = 5.0
KITH = 0.10
KDTH = 0.20

INT_X_LIM = 1.0
INT_Y_LIM = 1.0
INT_TH_LIM = 0.8

MAX_V_CMD = 1.25          # [m/s]
MAX_OMEGA_CMD = 4.5       # [rad/s]

# ============================================================
# 3. THAM SỐ NHIỄU TRẠNG THÁI
# ============================================================
# Nhiễu được cộng trực tiếp vào trạng thái thực sau bước tích phân:
#     x_{k+1}     = x_{k+1}     + n_x
#     y_{k+1}     = y_{k+1}     + n_y
#     theta_{k+1} = theta_{k+1} + n_theta
# với n_x, n_y, n_theta là nhiễu Gaussian trung bình 0.
# Các sigma dưới đây là độ lệch chuẩn cho mỗi bước DT = 0.02 s.
# Nếu dt thay đổi, sigma sẽ được scale theo sqrt(dt/DT).
DEFAULT_NOISE_LEVEL = 2      # MED: mặc định bật nhiễu để thấy ngay đáp ứng điều khiển
AUTO_KICK_PERIOD_SEC = 3.0  # [s], dùng cho GUI nếu bật nhiễu xung định kỳ

NOISE_LEVELS = {
    0: {"name": "OFF", "sigma_xy": 0.0, "sigma_th": 0.0},
    1: {"name": "LOW", "sigma_xy": 0.0015, "sigma_th": 0.0025},
    2: {"name": "MED", "sigma_xy": 0.0050, "sigma_th": 0.0080},
    3: {"name": "HIGH", "sigma_xy": 0.0120, "sigma_th": 0.0200},
}

# Nhiễu xung tức thời, dùng để xem rõ đáp ứng kéo sai số về quỹ đạo.
KICK_POS_MAX = 0.35              # [m]
KICK_THETA_MAX = math.radians(20.0)  # [rad]


# ============================================================
# 4. KIỂU DỮ LIỆU
# ============================================================
@dataclass
class RefState:
    x: float
    y: float
    theta: float
    v: float
    omega: float


@dataclass
class RobotState:
    x: float
    y: float
    theta: float


@dataclass
class PIDMemory:
    int_x: float = 0.0
    int_y: float = 0.0
    int_th: float = 0.0

    prev_x: float = 0.0
    prev_y: float = 0.0
    prev_th: float = 0.0

    has_prev: bool = False


@dataclass
class StepOutput:
    ref: RefState
    e_x: float = 0.0
    e_y: float = 0.0
    e_th: float = 0.0
    e_pos: float = 0.0
    w_l: float = 0.0
    w_r: float = 0.0
    v_real: float = 0.0
    omega_real: float = 0.0
    saturated: bool = False

    # Nhiễu trạng thái đã cộng vào bước hiện tại.
    noise_dx: float = 0.0
    noise_dy: float = 0.0
    noise_dtheta: float = 0.0
    kick_applied: bool = False


@dataclass
class SimulationData:
    t: float
    state: RobotState
    pid: PIDMemory
    last: StepOutput
    actual_path: List[np.ndarray] = field(default_factory=list)
    pos_hist: List[float] = field(default_factory=list)
    th_hist: List[float] = field(default_factory=list)
    sum_pos2: float = 0.0
    sum_th2: float = 0.0
    n_err: int = 0
    max_pos: float = 0.0
    max_th: float = 0.0
    rng: np.random.Generator = field(default_factory=np.random.default_rng)

    @property
    def rms_pos(self) -> float:
        return math.sqrt(self.sum_pos2 / max(1, self.n_err))

    @property
    def rms_th(self) -> float:
        return math.sqrt(self.sum_th2 / max(1, self.n_err))


# ============================================================
# 4. HÀM TOÁN CƠ BẢN
# ============================================================
def clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


def wrap_pi(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def get_noise_level_name(noise_level: int) -> str:
    level = int(clamp(noise_level, 0, max(NOISE_LEVELS.keys())))
    return NOISE_LEVELS[level]["name"]


def get_noise_sigmas(noise_level: int) -> Tuple[float, float]:
    level = int(clamp(noise_level, 0, max(NOISE_LEVELS.keys())))
    cfg = NOISE_LEVELS[level]
    return float(cfg["sigma_xy"]), float(cfg["sigma_th"])


def apply_state_noise(
    state: RobotState,
    noise_level: int,
    rng: np.random.Generator,
    dt: float,
) -> Tuple[RobotState, float, float, float]:
    """
    Cộng nhiễu Gaussian vào trạng thái thực của robot.

    Mô hình:
        x_noisy     = x     + n_x
        y_noisy     = y     + n_y
        theta_noisy = theta + n_theta

    Trong đó:
        n_x, n_y ~ N(0, sigma_xy^2)
        n_theta  ~ N(0, sigma_th^2)

    Đây là nhiễu trạng thái/process disturbance, không phải nhiễu đo.
    Vì vậy robot thật sự bị lệch khỏi quỹ đạo, sau đó PID phải kéo về.
    """
    sigma_xy, sigma_th = get_noise_sigmas(noise_level)
    if sigma_xy <= 0.0 and sigma_th <= 0.0:
        return state, 0.0, 0.0, 0.0

    scale = math.sqrt(max(dt, 1e-12) / DT)
    dx = float(rng.normal(0.0, sigma_xy * scale))
    dy = float(rng.normal(0.0, sigma_xy * scale))
    dtheta = float(rng.normal(0.0, sigma_th * scale))

    noisy_state = RobotState(
        state.x + dx,
        state.y + dy,
        wrap_pi(state.theta + dtheta),
    )
    return noisy_state, dx, dy, dtheta


def apply_kick_disturbance(
    state: RobotState,
    rng: np.random.Generator,
) -> Tuple[RobotState, float, float, float]:
    """Cộng một nhiễu xung lớn, ngẫu nhiên, để xem đáp ứng quá độ."""
    dx = float(rng.uniform(-KICK_POS_MAX, KICK_POS_MAX))
    dy = float(rng.uniform(-KICK_POS_MAX, KICK_POS_MAX))
    dtheta = float(rng.uniform(-KICK_THETA_MAX, KICK_THETA_MAX))

    disturbed_state = RobotState(
        state.x + dx,
        state.y + dy,
        wrap_pi(state.theta + dtheta),
    )
    return disturbed_state, dx, dy, dtheta


# ============================================================
# 5. ĐỘNG HỌC THUẬN / NGHỊCH ROBOT VI SAI
# ============================================================
def inverse_kinematics(v: float, omega: float) -> Tuple[float, float]:
    """
    Động học nghịch:
        omega_R = (v + omega*L/2)/r
        omega_L = (v - omega*L/2)/r
    """
    w_r = (v + omega * WHEEL_BASE / 2.0) / WHEEL_RADIUS
    w_l = (v - omega * WHEEL_BASE / 2.0) / WHEEL_RADIUS
    return w_l, w_r


def forward_kinematics(w_l: float, w_r: float) -> Tuple[float, float]:
    """
    Động học thuận:
        v     = r/2 * (omega_R + omega_L)
        omega = r/L * (omega_R - omega_L)
    """
    v = WHEEL_RADIUS * 0.5 * (w_r + w_l)
    omega = WHEEL_RADIUS / WHEEL_BASE * (w_r - w_l)
    return v, omega


def saturate_wheels(w_l: float, w_r: float) -> Tuple[float, float, bool]:
    m = max(abs(w_l), abs(w_r))
    if m > MAX_WHEEL_SPEED:
        scale = MAX_WHEEL_SPEED / m
        return w_l * scale, w_r * scale, True
    return w_l, w_r, False


def integrate_unicycle(state: RobotState, v: float, omega: float, dt: float) -> RobotState:
    x = state.x + v * math.cos(state.theta) * dt
    y = state.y + v * math.sin(state.theta) * dt
    theta = wrap_pi(state.theta + omega * dt)
    return RobotState(x, y, theta)


# ============================================================
# 6. QUỸ ĐẠO THAM CHIẾU
# ============================================================
def diff_numeric(func_xy: Callable[[float], np.ndarray], t: float, h: float = 1e-3):
    p0 = func_xy(t)
    pp = func_xy(t + h)
    pm = func_xy(t - h)
    dp = (pp - pm) / (2.0 * h)
    ddp = (pp - 2.0 * p0 + pm) / (h * h)
    return p0, dp, ddp


def make_ref_from_xy(func_xy: Callable[[float], np.ndarray], t: float) -> RefState:
    p, dp, ddp = diff_numeric(func_xy, t)
    dx, dy = float(dp[0]), float(dp[1])
    ddx, ddy = float(ddp[0]), float(ddp[1])

    v = math.hypot(dx, dy)
    theta = math.atan2(dy, dx) if v > 1e-7 else 0.0

    den = dx * dx + dy * dy
    omega = 0.0
    if den > 1e-9:
        omega = (dx * ddy - dy * ddx) / den

    return RefState(float(p[0]), float(p[1]), theta, v, omega)


def circle_xy(t: float) -> np.ndarray:
    R = 2.3
    w = 0.23
    return np.array([R * math.cos(w * t), R * math.sin(w * t)])


def ellipse_xy(t: float) -> np.ndarray:
    a, b = 3.0, 1.6
    w = 0.22
    return np.array([a * math.cos(w * t), b * math.sin(w * t)])


def eight_xy(t: float) -> np.ndarray:
    a = 2.4
    w = 0.24
    return np.array([a * math.sin(w * t), a * math.sin(w * t) * math.cos(w * t)])


def lissajous_xy(t: float) -> np.ndarray:
    A, B = 2.6, 1.9
    w = 0.18
    return np.array([A * math.sin(2.0 * w * t), B * math.sin(3.0 * w * t + math.pi / 3.0)])


def sharp_square_xy(t: float) -> np.ndarray:
    side = 4.4
    speed = 0.65
    perimeter = 4.0 * side
    s = (speed * t) % perimeter
    h = side / 2.0

    if s < side:
        return np.array([-h + s, -h])
    if s < 2 * side:
        return np.array([h, -h + (s - side)])
    if s < 3 * side:
        return np.array([h - (s - 2 * side), h])
    return np.array([-h, h - (s - 3 * side)])


def rounded_square_xy(t: float) -> np.ndarray:
    side = 4.6
    r = 0.55
    speed = 0.68

    h = side / 2.0
    straight = side - 2.0 * r
    arc = 0.5 * math.pi * r
    perimeter = 4.0 * straight + 4.0 * arc
    s = (speed * t) % perimeter

    c_br = np.array([h - r, -h + r])
    c_tr = np.array([h - r, h - r])
    c_tl = np.array([-h + r, h - r])
    c_bl = np.array([-h + r, -h + r])

    if s < straight:
        return np.array([-h + r + s, -h])

    s -= straight
    if s < arc:
        a = -math.pi / 2.0 + s / r
        return c_br + r * np.array([math.cos(a), math.sin(a)])

    s -= arc
    if s < straight:
        return np.array([h, -h + r + s])

    s -= straight
    if s < arc:
        a = s / r
        return c_tr + r * np.array([math.cos(a), math.sin(a)])

    s -= arc
    if s < straight:
        return np.array([h - r - s, h])

    s -= straight
    if s < arc:
        a = math.pi / 2.0 + s / r
        return c_tl + r * np.array([math.cos(a), math.sin(a)])

    s -= arc
    if s < straight:
        return np.array([-h, h - r - s])

    s -= straight
    a = math.pi + s / r
    return c_bl + r * np.array([math.cos(a), math.sin(a)])


TRAJECTORIES: Dict[str, Callable[[float], np.ndarray]] = {
    "circle": circle_xy,
    "ellipse": ellipse_xy,
    "rounded_square": rounded_square_xy,
    "eight": eight_xy,
    "lissajous": lissajous_xy,
    "sharp_square": sharp_square_xy,
}


def sample_reference_path(func_xy: Callable[[float], np.ndarray], duration: float, n: int = 1600) -> List[np.ndarray]:
    ts = np.linspace(0.0, duration, n)
    return [func_xy(float(tt)) for tt in ts]


# ============================================================
# 7. PID TRACKING CONTROLLER
# ============================================================
def tracking_error_body(state: RobotState, ref: RefState) -> Tuple[float, float, float]:
    dx = ref.x - state.x
    dy = ref.y - state.y

    c = math.cos(state.theta)
    s = math.sin(state.theta)

    e_x = c * dx + s * dy
    e_y = -s * dx + c * dy
    e_th = wrap_pi(ref.theta - state.theta)

    return e_x, e_y, e_th


def pid_tracking_controller(
    state: RobotState,
    ref: RefState,
    mem: PIDMemory,
    dt: float,
) -> Tuple[float, float, Tuple[float, float, float]]:
    e_x, e_y, e_th = tracking_error_body(state, ref)

    mem.int_x = clamp(mem.int_x + e_x * dt, -INT_X_LIM, INT_X_LIM)
    mem.int_y = clamp(mem.int_y + e_y * dt, -INT_Y_LIM, INT_Y_LIM)
    mem.int_th = clamp(mem.int_th + e_th * dt, -INT_TH_LIM, INT_TH_LIM)

    if mem.has_prev:
        de_x = (e_x - mem.prev_x) / dt
        de_y = (e_y - mem.prev_y) / dt
        de_th = wrap_pi(e_th - mem.prev_th) / dt
    else:
        de_x = 0.0
        de_y = 0.0
        de_th = 0.0
        mem.has_prev = True

    mem.prev_x = e_x
    mem.prev_y = e_y
    mem.prev_th = e_th

    v_cmd = (
        ref.v * math.cos(e_th)
        + KPX * e_x
        + KIX * mem.int_x
        + KDX * de_x
    )

    omega_cmd = (
        ref.omega
        + KPY * e_y
        + KIY * mem.int_y
        + KDY * de_y
        + KPTH * math.sin(e_th)
        + KITH * mem.int_th
        + KDTH * de_th
    )

    v_cmd = clamp(v_cmd, -MAX_V_CMD, MAX_V_CMD)
    omega_cmd = clamp(omega_cmd, -MAX_OMEGA_CMD, MAX_OMEGA_CMD)

    return v_cmd, omega_cmd, (e_x, e_y, e_th)


# ============================================================
# 8. RESET VÀ CẬP NHẬT MÔ PHỎNG
# ============================================================
def reset_sim(traj_name: str, offset_mode: bool = START_WITH_OFFSET) -> SimulationData:
    if traj_name not in TRAJECTORIES:
        raise ValueError(f"Unknown trajectory: {traj_name}")

    func = TRAJECTORIES[traj_name]
    ref0 = make_ref_from_xy(func, 0.0)

    if offset_mode:
        state = RobotState(ref0.x - 0.75, ref0.y - 0.45, wrap_pi(ref0.theta + 0.65))
    else:
        state = RobotState(ref0.x, ref0.y, ref0.theta)

    return SimulationData(
        t=0.0,
        state=state,
        pid=PIDMemory(),
        last=StepOutput(ref=ref0),
    )


def step_sim(
    data: SimulationData,
    traj_name: str,
    dt: float,
    noise_level: int = 0,
    kick_disturbance: bool = False,
) -> SimulationData:
    """Cập nhật mô phỏng một bước thời gian.

    Thứ tự mô phỏng:
        PID -> động học nghịch -> bão hòa bánh -> động học thuận
        -> tích phân trạng thái -> cộng nhiễu trạng thái -> tính sai số.
    """
    if traj_name not in TRAJECTORIES:
        raise ValueError(f"Unknown trajectory: {traj_name}")

    func_xy = TRAJECTORIES[traj_name]
    t = data.t
    state = data.state

    ref = make_ref_from_xy(func_xy, t)

    # PID -> v, omega.
    v_cmd, omega_cmd, _ = pid_tracking_controller(state, ref, data.pid, dt)

    # Động học nghịch -> tốc độ bánh.
    w_l, w_r = inverse_kinematics(v_cmd, omega_cmd)
    w_l, w_r, saturated = saturate_wheels(w_l, w_r)

    # Động học thuận -> vận tốc thực sau bão hòa bánh.
    v_real, omega_real = forward_kinematics(w_l, w_r)

    # Tích phân trạng thái robot.
    state = integrate_unicycle(state, v_real, omega_real, dt)

    total_noise_dx = 0.0
    total_noise_dy = 0.0
    total_noise_dtheta = 0.0
    kick_applied = False

    # Nhiễu xung: dùng khi bấm phím B, tạo sai lệch rõ ràng để xem đáp ứng quá độ.
    if kick_disturbance:
        state, dx, dy, dtheta = apply_kick_disturbance(state, data.rng)
        total_noise_dx += dx
        total_noise_dy += dy
        total_noise_dtheta = wrap_pi(total_noise_dtheta + dtheta)
        kick_applied = True

    # Nhiễu Gaussian liên tục lên trạng thái thực.
    state, dx, dy, dtheta = apply_state_noise(state, noise_level, data.rng, dt)
    total_noise_dx += dx
    total_noise_dy += dy
    total_noise_dtheta = wrap_pi(total_noise_dtheta + dtheta)

    # Tính sai số sau cập nhật để đồng bộ với khung hình đang hiển thị.
    ref_now = make_ref_from_xy(func_xy, t + dt)
    e_x_now, e_y_now, e_th_now = tracking_error_body(state, ref_now)
    e_pos = math.hypot(ref_now.x - state.x, ref_now.y - state.y)
    e_th_abs = abs(e_th_now)

    data.actual_path.append(np.array([state.x, state.y]))
    data.actual_path = data.actual_path[-4000:]

    data.pos_hist.append(e_pos)
    data.th_hist.append(e_th_abs)
    data.pos_hist = data.pos_hist[-4000:]
    data.th_hist = data.th_hist[-4000:]

    data.sum_pos2 += e_pos * e_pos
    data.sum_th2 += e_th_abs * e_th_abs
    data.n_err += 1
    data.max_pos = max(data.max_pos, e_pos)
    data.max_th = max(data.max_th, e_th_abs)

    data.state = state
    data.t += dt
    data.last = StepOutput(
        ref=ref_now,
        e_x=e_x_now,
        e_y=e_y_now,
        e_th=e_th_now,
        e_pos=e_pos,
        w_l=w_l,
        w_r=w_r,
        v_real=v_real,
        omega_real=omega_real,
        saturated=saturated,
        noise_dx=total_noise_dx,
        noise_dy=total_noise_dy,
        noise_dtheta=total_noise_dtheta,
        kick_applied=kick_applied,
    )
    return data


def update_paused_snapshot(data: SimulationData, traj_name: str) -> SimulationData:
    """Cập nhật thông tin sai số khi đang tạm dừng, không tích phân trạng thái."""
    if traj_name not in TRAJECTORIES:
        raise ValueError(f"Unknown trajectory: {traj_name}")

    func_xy = TRAJECTORIES[traj_name]
    ref = make_ref_from_xy(func_xy, data.t)
    e_x, e_y, e_th = tracking_error_body(data.state, ref)
    e_pos = math.hypot(ref.x - data.state.x, ref.y - data.state.y)

    data.last = StepOutput(
        ref=ref,
        e_x=e_x,
        e_y=e_y,
        e_th=e_th,
        e_pos=e_pos,
        w_l=0.0,
        w_r=0.0,
        v_real=0.0,
        omega_real=0.0,
        saturated=False,
    )
    return data
