"""
Phím:
    1: Circle
    2: Ellipse
    3: Rounded square
    4: Figure eight
    5: Lissajous
    6: Sharp square
    O: bật/tắt khởi tạo lệch ban đầu
    N: bật/tắt nhiễu trạng thái liên tục
    +/-: tăng/giảm mức nhiễu
    B: tạo nhiễu xung tức thời vào trạng thái
    M: bật/tắt nhiễu xung định kỳ mỗi 3 giây
    R: reset
    SPACE: pause
    ESC: quit
"""

import ctypes
import math
import sys
from typing import List, Tuple

import numpy as np
import pygame

from diff_drive_core import (
    DT,
    SIM_SPEED,
    START_WITH_OFFSET,
    TRAJECTORIES,
    NOISE_LEVELS,
    DEFAULT_NOISE_LEVEL,
    AUTO_KICK_PERIOD_SEC,
    get_noise_level_name,
    get_noise_sigmas,
    RefState,
    RobotState,
    SimulationData,
    reset_sim,
    sample_reference_path,
    step_sim,
    update_paused_snapshot,
)


# ============================================================
# 1. CÀI ĐẶT HIỂN THỊ
# ============================================================
try:
    ctypes.windll.shcore.SetProcessDpiAwareness(1)
except Exception:
    try:
        ctypes.windll.user32.SetProcessDPIAware()
    except Exception:
        pass

# Bên trái là vùng mô phỏng, bên phải là panel sai số.
WORLD_W, WORLD_H = 860, 760
PANEL_W = 500
WIDTH, HEIGHT = WORLD_W + PANEL_W, WORLD_H

SCALE = 90.0              # pixel/m
WORLD_CENTER = np.array([WORLD_W // 2, WORLD_H // 2], dtype=float)

GRAPH_WINDOW_SEC = 8.0        # số giây hiển thị trên mỗi đồ thị
GRAPH_SCALE_MEMORY_SEC = 1.5  # scale trục y theo sai số hiện tại + 1.5s gần nhất
MIN_POS_AXIS = 0.02           # [m]
MIN_TH_AXIS = 0.05            # [rad]

# Màu
WHITE = (246, 247, 249)
PANEL_BG = (235, 238, 244)
BLACK = (25, 25, 25)
GRAY = (160, 160, 160)
DARK_GRAY = (90, 90, 90)
LIGHT_GRAY = (222, 224, 228)
GRID_GRAY = (205, 208, 215)
BLUE = (40, 105, 220)
RED = (225, 55, 55)
GREEN = (20, 150, 85)
ORANGE = (235, 145, 40)
PURPLE = (140, 80, 190)

# Một số bản Pygame/keyboard layout có thể khác tên phím +/-.
PLUS_KEYS = tuple(k for k in (pygame.K_EQUALS, getattr(pygame, "K_PLUS", None), pygame.K_KP_PLUS) if k is not None)
MINUS_KEYS = tuple(k for k in (pygame.K_MINUS, pygame.K_KP_MINUS) if k is not None)


# ============================================================
# 2. HÀM CHUYỂN ĐỔI VÀ VẼ CƠ BẢN
# ============================================================
def world_to_screen(p: np.ndarray) -> Tuple[int, int]:
    x = WORLD_CENTER[0] + p[0] * SCALE
    y = WORLD_CENTER[1] - p[1] * SCALE
    return int(x), int(y)


def draw_text(screen, font, text: str, x: int, y: int, color=BLACK):
    screen.blit(font.render(text, True, color), (x, y))


def draw_text_fit(screen, font, text: str, x: int, y: int, max_w: int, color=BLACK):

    if max_w <= 0:
        return
    if font.size(text)[0] <= max_w:
        screen.blit(font.render(text, True, color), (x, y))
        return

    ellipsis = "..."
    clipped = text
    while clipped and font.size(clipped + ellipsis)[0] > max_w:
        clipped = clipped[:-1]
    screen.blit(font.render(clipped + ellipsis, True, color), (x, y))


def draw_grid(screen):
    screen.fill(WHITE)
    pygame.draw.rect(screen, (250, 250, 250), (0, 0, WORLD_W, WORLD_H))

    step = int(SCALE)
    for x in range(0, WORLD_W, step):
        pygame.draw.line(screen, LIGHT_GRAY, (x, 0), (x, WORLD_H), 1)
    for y in range(0, WORLD_H, step):
        pygame.draw.line(screen, LIGHT_GRAY, (0, y), (WORLD_W, y), 1)

    pygame.draw.line(screen, GRAY, (0, int(WORLD_CENTER[1])), (WORLD_W, int(WORLD_CENTER[1])), 2)
    pygame.draw.line(screen, GRAY, (int(WORLD_CENTER[0]), 0), (int(WORLD_CENTER[0]), WORLD_H), 2)


def draw_path(screen, points: List[np.ndarray], color, width=2):
    if len(points) < 2:
        return
    pts = [world_to_screen(p) for p in points]
    pygame.draw.lines(screen, color, False, pts, width)


def draw_robot(screen, state: RobotState):
    p = np.array([state.x, state.y])
    heading = np.array([math.cos(state.theta), math.sin(state.theta)])
    left = np.array([math.cos(state.theta + 2.45), math.sin(state.theta + 2.45)])
    right = np.array([math.cos(state.theta - 2.45), math.sin(state.theta - 2.45)])

    length = 0.36
    p_front = p + length * heading
    p_left = p + 0.24 * left
    p_right = p + 0.24 * right

    poly = [world_to_screen(p_front), world_to_screen(p_left), world_to_screen(p_right)]
    pygame.draw.polygon(screen, BLUE, poly)
    pygame.draw.polygon(screen, BLACK, poly, 2)
    pygame.draw.line(screen, BLACK, world_to_screen(p), world_to_screen(p + 0.55 * heading), 3)


# ============================================================
# 3. VẼ PANEL SAI SỐ
# ============================================================
def nice_axis_limit(value: float, min_limit: float) -> float:

    value = max(abs(value), min_limit)
    exp = math.floor(math.log10(value))
    base = value / (10.0 ** exp)

    if base <= 1.0:
        nice = 1.0
    elif base <= 2.0:
        nice = 2.0
    elif base <= 5.0:
        nice = 5.0
    else:
        nice = 10.0

    return nice * (10.0 ** exp)


def draw_metric_box(screen, font, rect: pygame.Rect, title: str, value: str, color):
    pygame.draw.rect(screen, WHITE, rect, border_radius=8)
    pygame.draw.rect(screen, color, rect, 2, border_radius=8)
    inner_w = rect.w - 20
    draw_text_fit(screen, font, title, rect.x + 10, rect.y + 7, inner_w, DARK_GRAY)
    draw_text_fit(screen, font, value, rect.x + 10, rect.y + 29, inner_w, BLACK)


def draw_error_graph(
    screen,
    font,
    small_font,
    rect: pygame.Rect,
    values: List[float],
    color,
    title: str,
    unit: str,
    min_axis: float,
    current: float,
    rms: float,
    max_value: float,
):

    pygame.draw.rect(screen, WHITE, rect, border_radius=8)
    pygame.draw.rect(screen, BLACK, rect, 2, border_radius=8)

    draw_text(screen, font, title, rect.x + 14, rect.y + 8, BLACK)

    stats = f"Cur {current:.4f} {unit} | RMS {rms:.4f} | Max {max_value:.4f}"
    draw_text_fit(screen, small_font, stats, rect.x + 14, rect.y + 34, rect.w - 28, DARK_GRAY)

    left_margin = 58
    right_margin = 16
    top_margin = 58
    bottom_margin = 30

    plot = pygame.Rect(
        rect.x + left_margin,
        rect.y + top_margin,
        rect.w - left_margin - right_margin,
        rect.h - top_margin - bottom_margin,
    )

    pygame.draw.rect(screen, (252, 252, 252), plot)
    pygame.draw.rect(screen, BLACK, plot, 1)

    if values:
        visible_n = max(2, int(GRAPH_WINDOW_SEC / DT))
        visible = values[-visible_n:]
        abs_values = [abs(v) for v in visible]

        # Scale thích nghi theo sai số hiện tại và vùng sai số gần nhất.
        scale_n = max(5, int(GRAPH_SCALE_MEMORY_SEC / DT))
        scale_values = [abs(v) for v in values[-scale_n:]]

        local_max = max(scale_values + [abs(current)])
        local_rms = math.sqrt(sum(v * v for v in scale_values) / max(1, len(scale_values)))
        raw_max = max(abs(current), local_max, 1.5 * local_rms)
    else:
        abs_values = []
        raw_max = min_axis

    y_max = nice_axis_limit(1.30 * raw_max, min_axis)

    # Lưới ngang + nhãn y.
    for k in range(5):
        ratio = k / 4.0
        y = plot.bottom - int(ratio * plot.h)
        pygame.draw.line(screen, GRID_GRAY, (plot.left, y), (plot.right, y), 1)
        val = ratio * y_max
        label = f"{val:.3g}"
        text = small_font.render(label, True, DARK_GRAY)
        screen.blit(text, (rect.x + 10, y - 8))

    # Lưới dọc + nhãn thời gian.
    for k in range(5):
        ratio = k / 4.0
        x = plot.left + int(ratio * plot.w)
        pygame.draw.line(screen, GRID_GRAY, (x, plot.top), (x, plot.bottom), 1)

    draw_text(screen, small_font, f"-{GRAPH_WINDOW_SEC:.0f}s", plot.left - 4, plot.bottom + 8, DARK_GRAY)
    draw_text(screen, small_font, "now", plot.right - 28, plot.bottom + 8, DARK_GRAY)
    draw_text_fit(screen, small_font, f"auto scale: 0 → {y_max:.3g} {unit}", plot.left + 88, plot.bottom + 7, plot.w - 120, DARK_GRAY)

    if len(abs_values) >= 2:
        pts = []
        for i, val in enumerate(abs_values):
            val_clip = min(val, y_max)
            px = plot.left + int(i / max(1, len(abs_values) - 1) * plot.w)
            py = plot.bottom - int(val_clip / y_max * plot.h)
            pts.append((px, py))

        pygame.draw.lines(screen, color, False, pts, 3)
        pygame.draw.circle(screen, color, pts[-1], 5)

    pygame.draw.line(screen, color, (rect.right - 92, rect.y + 20), (rect.right - 38, rect.y + 20), 4)
    draw_text(screen, small_font, "|error|", rect.right - 88, rect.y + 25, DARK_GRAY)


def draw_panel(
    screen,
    font,
    small_font,
    tiny_font,
    traj_name: str,
    t: float,
    state: RobotState,
    ref: RefState,
    e_x: float,
    e_y: float,
    e_theta: float,
    e_pos: float,
    rms_pos: float,
    max_pos: float,
    rms_th: float,
    max_th: float,
    w_l: float,
    w_r: float,
    v: float,
    omega: float,
    saturated: bool,
    offset_mode: bool,
    noise_level: int,
    noise_dx: float,
    noise_dy: float,
    noise_dtheta: float,
    kick_applied: bool,
    auto_kick: bool,
    pos_hist: List[float],
    th_hist: List[float],
):

    panel = pygame.Rect(WORLD_W, 0, PANEL_W, HEIGHT)
    pygame.draw.rect(screen, PANEL_BG, panel)
    pygame.draw.line(screen, BLACK, (WORLD_W, 0), (WORLD_W, HEIGHT), 2)

    margin = 18
    x0 = WORLD_W + margin
    content_w = PANEL_W - 2 * margin
    col_gap = 12
    col_w = (content_w - col_gap) // 2

    # ---------------- Header ----------------
    y = 12
    draw_text_fit(screen, font, "Differential Drive PID Tracking", x0, y, content_w, BLACK)

    y = 44
    status_rect = pygame.Rect(x0, y, content_w, 66)
    pygame.draw.rect(screen, WHITE, status_rect, border_radius=8)
    pygame.draw.rect(screen, LIGHT_GRAY, status_rect, 1, border_radius=8)

    noise_name = get_noise_level_name(noise_level)
    draw_text_fit(screen, small_font, f"Trajectory: {traj_name}", x0 + 10, y + 8, col_w - 10, BLACK)
    draw_text_fit(screen, small_font, f"Time: {t:.2f} s", x0 + col_w + col_gap + 10, y + 8, col_w - 10, BLACK)
    draw_text_fit(screen, small_font, f"Offset: {'ON' if offset_mode else 'OFF'}", x0 + 10, y + 32, col_w - 10, BLACK)
    draw_text_fit(
        screen,
        small_font,
        f"Noise: {noise_name} | Saturation: {'YES' if saturated else 'NO'}",
        x0 + col_w + col_gap + 10,
        y + 32,
        col_w - 10,
        RED if saturated or noise_level > 0 else GREEN,
    )

    # ---------------- Main metrics ----------------
    y = 122
    box_h = 52
    draw_metric_box(
        screen, small_font,
        pygame.Rect(x0, y, col_w, box_h),
        "Position error",
        f"{e_pos:.4f} m",
        RED,
    )
    draw_metric_box(
        screen, small_font,
        pygame.Rect(x0 + col_w + col_gap, y, col_w, box_h),
        "Heading error",
        f"{abs(e_theta):.4f} rad",
        PURPLE,
    )

    y += box_h + 10
    draw_metric_box(
        screen, small_font,
        pygame.Rect(x0, y, col_w, box_h),
        "RMS / Max pos",
        f"{rms_pos:.4f} / {max_pos:.4f} m",
        RED,
    )
    draw_metric_box(
        screen, small_font,
        pygame.Rect(x0 + col_w + col_gap, y, col_w, box_h),
        "RMS / Max angle",
        f"{rms_th:.4f} / {max_th:.4f} rad",
        PURPLE,
    )

    # ---------------- Robot/noise details ----------------
    y = 246
    info_rect = pygame.Rect(x0, y, content_w, 82)
    pygame.draw.rect(screen, WHITE, info_rect, border_radius=8)
    pygame.draw.rect(screen, LIGHT_GRAY, info_rect, 1, border_radius=8)

    sigma_xy, sigma_th = get_noise_sigmas(noise_level)
    left_lines = [
        f"e_x body: {e_x:+.4f} m",
        f"e_y body: {e_y:+.4f} m",
        f"theta err: {math.degrees(abs(e_theta)):.2f} deg",
    ]
    right_lines = [
        f"v: {v:+.3f} m/s",
        f"omega: {omega:+.3f} rad/s",
        f"wheel L/R: {w_l:+.1f} / {w_r:+.1f}",
    ]

    for i, text in enumerate(left_lines):
        draw_text_fit(screen, tiny_font, text, x0 + 10, y + 8 + i * 17, col_w - 12, BLACK)
    for i, text in enumerate(right_lines):
        draw_text_fit(screen, tiny_font, text, x0 + col_w + col_gap + 10, y + 8 + i * 17, col_w - 12, BLACK)

    # Dòng nhiễu và trạng thái kick đặt riêng ở đáy hộp, không đè lên cột phải/trái.
    noise_color = RED if noise_level > 0 or kick_applied else DARK_GRAY
    kick_text = f"Kick: {'YES' if kick_applied else 'NO'} | Auto: {'ON' if auto_kick else 'OFF'}"
    kick_w = 158
    kick_rect = pygame.Rect(info_rect.right - kick_w - 8, info_rect.y + 56, kick_w, 20)

    noise_line = (
        f"noise σxy/σθ: {sigma_xy:.4f} m/{sigma_th:.4f} rad | "
        f"dx={noise_dx:+.3f}, dy={noise_dy:+.3f}, dθ={math.degrees(noise_dtheta):+.1f}°"
    )
    draw_text_fit(screen, tiny_font, noise_line, x0 + 10, y + 60, content_w - kick_w - 30, noise_color)

    pygame.draw.rect(screen, (255, 242, 242) if kick_applied else (245, 245, 245), kick_rect, border_radius=6)
    pygame.draw.rect(screen, RED if kick_applied else LIGHT_GRAY, kick_rect, 1, border_radius=6)
    draw_text_fit(screen, tiny_font, kick_text, kick_rect.x + 7, kick_rect.y + 2, kick_rect.w - 14, RED if kick_applied else DARK_GRAY)

    # ---------------- Graphs ----------------
    graph_w = content_w
    graph_h = 164
    y_graph1 = 340
    y_graph2 = 520

    draw_error_graph(
        screen=screen,
        font=small_font,
        small_font=tiny_font,
        rect=pygame.Rect(x0, y_graph1, graph_w, graph_h),
        values=pos_hist,
        color=RED,
        title="Position tracking error",
        unit="m",
        min_axis=MIN_POS_AXIS,
        current=e_pos,
        rms=rms_pos,
        max_value=max_pos,
    )

    draw_error_graph(
        screen=screen,
        font=small_font,
        small_font=tiny_font,
        rect=pygame.Rect(x0, y_graph2, graph_w, graph_h),
        values=th_hist,
        color=PURPLE,
        title="Heading tracking error",
        unit="rad",
        min_axis=MIN_TH_AXIS,
        current=abs(e_theta),
        rms=rms_th,
        max_value=max_th,
    )

    # ---------------- Keys ----------------
    y_keys = 696
    key_lines = [
        "Keys: 1 Circle | 2 Ellipse | 3 Rounded square | 4 Eight",
        "      5 Lissajous | 6 Sharp square | N Noise | +/- Level",
        "      B Kick | M Auto-kick | O Offset | R Reset | SPACE Pause | ESC Quit",
    ]
    for i, line in enumerate(key_lines):
        draw_text_fit(screen, tiny_font, line, x0, y_keys + i * 18, content_w, DARK_GRAY)


# ============================================================
# 4. MAIN GUI
# ============================================================
def main():
    pygame.init()
    screen = pygame.display.set_mode((WIDTH, HEIGHT))
    pygame.display.set_caption("Differential Drive Robot - PID Tracking - State Noise V3 - Aligned UI")
    clock = pygame.time.Clock()

    font = pygame.font.SysFont("Arial", 22, bold=True)
    small_font = pygame.font.SysFont("Arial", 16)
    tiny_font = pygame.font.SysFont("Arial", 14)
    legend_font = pygame.font.SysFont("Arial", 18, bold=True)

    traj_name = "circle"
    offset_mode = START_WITH_OFFSET
    data: SimulationData = reset_sim(traj_name, offset_mode)
    paused = False

    # Mặc định bật nhiễu MED để khi chạy là thấy ngay robot bị nhiễu trạng thái.
    noise_level = DEFAULT_NOISE_LEVEL
    previous_noise_level = DEFAULT_NOISE_LEVEL
    kick_request = False
    auto_kick = False
    last_auto_kick_t = 0.0

    ref_paths = {
        name: sample_reference_path(func, duration=85.0, n=1700)
        for name, func in TRAJECTORIES.items()
    }

    key_map = {
        pygame.K_1: "circle",
        pygame.K_2: "ellipse",
        pygame.K_3: "rounded_square",
        pygame.K_4: "eight",
        pygame.K_5: "lissajous",
        pygame.K_6: "sharp_square",
    }

    running = True
    while running:
        dt = DT * SIM_SPEED

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False

            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_SPACE:
                    paused = not paused
                elif event.key == pygame.K_r:
                    data = reset_sim(traj_name, offset_mode)
                elif event.key == pygame.K_o:
                    offset_mode = not offset_mode
                    data = reset_sim(traj_name, offset_mode)
                elif event.key == pygame.K_n:
                    if noise_level == 0:
                        noise_level = previous_noise_level
                    else:
                        previous_noise_level = noise_level
                        noise_level = 0
                elif event.key in PLUS_KEYS:
                    noise_level = min(max(NOISE_LEVELS.keys()), noise_level + 1)
                    if noise_level > 0:
                        previous_noise_level = noise_level
                elif event.key in MINUS_KEYS:
                    noise_level = max(0, noise_level - 1)
                    if noise_level > 0:
                        previous_noise_level = noise_level
                elif event.key == pygame.K_b:
                    kick_request = True
                elif event.key == pygame.K_m:
                    auto_kick = not auto_kick
                    last_auto_kick_t = data.t
                elif event.key in key_map:
                    traj_name = key_map[event.key]
                    data = reset_sim(traj_name, offset_mode)

        if not paused:
            if auto_kick and (data.t - last_auto_kick_t) >= AUTO_KICK_PERIOD_SEC:
                kick_request = True
                last_auto_kick_t = data.t

            data = step_sim(
                data,
                traj_name,
                dt,
                noise_level=noise_level,
                kick_disturbance=kick_request,
            )
            kick_request = False
        else:
            data = update_paused_snapshot(data, traj_name)

        last = data.last

        # Vẽ vùng mô phỏng.
        draw_grid(screen)
        draw_path(screen, ref_paths[traj_name], ORANGE, width=2)
        draw_path(screen, data.actual_path, BLUE, width=3)
        draw_robot(screen, data.state)

        pygame.draw.circle(screen, RED, world_to_screen(np.array([last.ref.x, last.ref.y])), 6)

        draw_text(screen, legend_font, "Orange: reference trajectory", 20, 18, ORANGE)
        draw_text(screen, legend_font, "Blue: actual robot path", 20, 42, BLUE)
        draw_text(screen, legend_font, "Red dot: current reference point", 20, 66, RED)
        draw_text(screen, legend_font, f"Noise: {get_noise_level_name(noise_level)}", 20, 90, RED if noise_level > 0 else GREEN)
        draw_text(screen, legend_font, f"Auto kick: {'ON' if auto_kick else 'OFF'}", 20, 114, RED if auto_kick else GREEN)

        if last.kick_applied:
            draw_text(screen, font, "STATE DISTURBANCE KICK", WORLD_W // 2 - 130, 52, RED)

        if paused:
            draw_text(screen, font, "PAUSED", WORLD_W // 2 - 45, 20, RED)

        draw_panel(
            screen=screen,
            font=font,
            small_font=small_font,
            tiny_font=tiny_font,
            traj_name=traj_name,
            t=data.t,
            state=data.state,
            ref=last.ref,
            e_x=last.e_x,
            e_y=last.e_y,
            e_theta=last.e_th,
            e_pos=last.e_pos,
            rms_pos=data.rms_pos,
            max_pos=data.max_pos,
            rms_th=data.rms_th,
            max_th=data.max_th,
            w_l=last.w_l,
            w_r=last.w_r,
            v=last.v_real,
            omega=last.omega_real,
            saturated=last.saturated,
            offset_mode=offset_mode,
            noise_level=noise_level,
            noise_dx=last.noise_dx,
            noise_dy=last.noise_dy,
            noise_dtheta=last.noise_dtheta,
            kick_applied=last.kick_applied,
            auto_kick=auto_kick,
            pos_hist=data.pos_hist,
            th_hist=data.th_hist,
        )

        pygame.display.flip()
        clock.tick(int(1.0 / DT))

    pygame.quit()
    sys.exit()


if __name__ == "__main__":
    main()
