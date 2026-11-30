import math
from dataclasses import dataclass
from typing import Mapping

from ssl_strategy_api import RobotIntent, WorldState
from ssl_strategy_api.strategies.passing_features import (
    GOAL_LINE_X,
    PASSER_AREA_LEFT,
    PASSER_AREA_RIGHT,
    PASSER_ID,
    STRIKER_AREA_LEFT,
    STRIKER_AREA_RIGHT,
    STRIKER_ID,
    find_interceptor,
)

# Verify against your repo's README / run_rsoccer_exercise3_eval.py
PASSER_AREA = (PASSER_AREA_LEFT, PASSER_AREA_RIGHT, -2.7, 2.7)
STRIKER_AREA = (STRIKER_AREA_LEFT, STRIKER_AREA_RIGHT, -2.7, 2.7)

MAX_MOVE_SPEED_MPS = 1.9
MAX_TURN_SPEED_RAD_S = 3.8


def point_to_segment_dist(
    px: float, py: float, ax: float, ay: float, bx: float, by: float
) -> float:
    abx = bx - ax
    aby = by - ay
    ab_len_sq = abx * abx + aby * aby
    if ab_len_sq <= 1e-12:
        return math.hypot(px - ax, py - ay)
    t = max(0.0, min(1.0, ((px - ax) * abx + (py - ay) * aby) / ab_len_sq))
    cx = ax + t * abx
    cy = ay + t * aby
    return math.hypot(px - cx, py - cy)


def is_in_box(
    x: float, y: float, area: tuple[float, float, float, float], margin: float = 0.0
) -> bool:
    x_min, x_max, y_min, y_max = area
    return (x_min + margin <= x <= x_max - margin) and (
        y_min + margin <= y <= y_max - margin
    )


def clamp_to_box(
    x: float, y: float, area: tuple[float, float, float, float], margin: float = 0.16
) -> tuple[float, float]:
    x_min, x_max, y_min, y_max = area
    return (
        max(x_min + margin, min(x_max - margin, x)),
        max(y_min + margin, min(y_max - margin, y)),
    )


def clip_vel_to_area(
    x: float,
    y: float,
    vx: float,
    vy: float,
    area: tuple[float, float, float, float] = PASSER_AREA,
    stop_margin: float = 0.16,
    recovery_speed: float = 0.65,
) -> tuple[float, float]:
    x_min, x_max, y_min, y_max = area
    if x < x_min + stop_margin:
        vx = max(vx, recovery_speed)
    elif x > x_max - stop_margin:
        vx = min(vx, -recovery_speed)

    if y < y_min + stop_margin:
        vy = max(vy, recovery_speed)
    elif y > y_max - stop_margin:
        vy = min(vy, -recovery_speed)

    return vx, vy


def angle_diff(target: float, current: float) -> float:
    return math.atan2(math.sin(target - current), math.cos(target - current))


def compute_lane_clearance(
    state: WorldState, passer, tx: float, ty: float
) -> tuple[float, float]:
    """
    Estimate pass-lane clearance (m) and catchable pass speed (m/s) to (tx, ty)
    accounting for interceptor current and short-horizon motion.
    """
    interceptor = find_interceptor(state)
    pass_dist = math.hypot(tx - passer.x_m, ty - passer.y_m)
    kick_speed = max(2.3, min(3.5, 1.15 + 0.45 * pass_dist))
    flight_s = min(1.0, pass_dist / max(kick_speed, 1.0))

    if interceptor is None:
        return 2.5, kick_speed

    d_now = point_to_segment_dist(
        interceptor.x_m, interceptor.y_m, passer.x_m, passer.y_m, tx, ty
    )
    d_mid = point_to_segment_dist(
        interceptor.x_m + interceptor.vx_mps * (0.5 * flight_s),
        interceptor.y_m + interceptor.vy_mps * (0.5 * flight_s),
        passer.x_m,
        passer.y_m,
        tx,
        ty,
    )
    d_spot_now = math.hypot(interceptor.x_m - tx, interceptor.y_m - ty)
    d_spot_fut = math.hypot(
        interceptor.x_m + interceptor.vx_mps * flight_s - tx,
        interceptor.y_m + interceptor.vy_mps * flight_s - ty,
    )

    clearance = min(d_now, d_mid, d_spot_now, d_spot_fut)
    return clearance, kick_speed


@dataclass
class PasserExecState:
    phase: str = "APPROACH"
    hold_steps: int = 0
    aligned_steps: int = 0
    had_ball: bool = False
    prev_ball_pos: tuple[float, float] | None = None

    def reset(self) -> None:
        self.phase = "APPROACH"
        self.hold_steps = 0
        self.aligned_steps = 0
        self.had_ball = False
        self.prev_ball_pos = None


def execute_rule_pass_to_target(
    state: WorldState,
    passer_id: int,
    target_x: float,
    target_y: float,
    kick_pref: float,
    exec_state: PasserExecState,
    passer_area: tuple[float, float, float, float] = PASSER_AREA,
    striker_area: tuple[float, float, float, float] = STRIKER_AREA,
) -> tuple[Mapping[int, RobotIntent], bool]:
    """
    Rule-based positioning, aiming, and kicking toward (target_x, target_y).
    Returns (intent_dict, did_kick).
    """
    passer = state.robots_blue.get(passer_id)
    ball = state.ball
    if passer is None or ball is None:
        exec_state.reset()
        return {passer_id: RobotIntent()}, False

    # Detect ball respawn / teleport
    if exec_state.prev_ball_pos is not None:
        if math.hypot(ball.x_m - exec_state.prev_ball_pos[0], ball.y_m - exec_state.prev_ball_pos[1]) > 1.2:
            exec_state.reset()
    exec_state.prev_ball_pos = (ball.x_m, ball.y_m)

    has_ball = bool(passer.infrared)
    if has_ball:
        exec_state.had_ball = True

    ball_dist = math.hypot(ball.x_m - passer.x_m, ball.y_m - passer.y_m)

    if exec_state.phase == "PASS" and not has_ball and ball_dist > 0.30:
        exec_state.phase = "APPROACH"
        exec_state.hold_steps = 0
        exec_state.aligned_steps = 0

    if exec_state.phase == "APPROACH":
        if has_ball:
            exec_state.phase = "PASS"
            exec_state.hold_steps = 0
            exec_state.aligned_steps = 0
        else:
            if is_in_box(ball.x_m, ball.y_m, passer_area, margin=0.05):
                gx, gy = clamp_to_box(ball.x_m, ball.y_m, passer_area, margin=0.16)
                fx, fy = ball.x_m, ball.y_m
            else:
                gx, gy = clamp_to_box(
                    0.5 * (passer_area[0] + passer_area[1]),
                    ball.y_m,
                    passer_area,
                    margin=0.25,
                )
                fx, fy = passer_area[1], passer.y_m

            dx, dy = gx - passer.x_m, gy - passer.y_m
            dist = math.hypot(dx, dy)
            if dist < 0.05:
                vx, vy = 0.0, 0.0
            else:
                spd = min(MAX_MOVE_SPEED_MPS, max(0.35, 3.8 * dist))
                vx, vy = spd * (dx / dist), spd * (dy / dist)

            vx, vy = clip_vel_to_area(passer.x_m, passer.y_m, vx, vy, passer_area)
            ang_err = angle_diff(math.atan2(fy - passer.y_m, fx - passer.x_m), passer.heading_rad)
            turn = max(-MAX_TURN_SPEED_RAD_S, min(MAX_TURN_SPEED_RAD_S, 4.5 * ang_err))
            drib = is_in_box(ball.x_m, ball.y_m, passer_area) and ball_dist < 0.40

            return {
                passer_id: RobotIntent(
                    vx_mps=vx,
                    vy_mps=vy,
                    angular_velocity_rad_s=turn,
                    dribbler=drib,
                    kick_speed_mps=0.0,
                )
            }, False

    # --- PASS PHASE: Rule-based positioning + aiming + gated kick to (target_x, target_y) ---
    exec_state.hold_steps += 1
    tx, ty = clamp_to_box(target_x, target_y, striker_area, margin=0.35)
    clearance, kick_speed = compute_lane_clearance(state, passer, tx, ty)

    vx, vy = 0.0, 0.0
    interceptor = find_interceptor(state)
    if interceptor is not None and clearance < 0.70:
        strafe_dir = -1.0 if interceptor.y_m >= passer.y_m else 1.0
        if passer.y_m > passer_area[3] - 0.45:
            strafe_dir = -1.0
        elif passer.y_m < passer_area[2] + 0.45:
            strafe_dir = 1.0
        vy = 0.85 * strafe_dir

    if passer.x_m > passer_area[1] - 0.25:
        vx = -0.35

    vx, vy = clip_vel_to_area(passer.x_m, passer.y_m, vx, vy, passer_area)

    desired_heading = math.atan2(ty - passer.y_m, tx - passer.x_m)
    aim_err = angle_diff(desired_heading, passer.heading_rad)
    turn_cmd = max(-MAX_TURN_SPEED_RAD_S, min(MAX_TURN_SPEED_RAD_S, 5.5 * aim_err))

    # Damp sideways velocity near alignment so the pass goes straight to (tx, ty)
    if abs(aim_err) < 0.18:
        vx *= 0.25
        vy *= 0.25

    aligned = abs(aim_err) <= 0.075
    if aligned and has_ball:
        exec_state.aligned_steps += 1
    else:
        exec_state.aligned_steps = 0

    min_hold_ok = exec_state.hold_steps >= 8
    lane_ok = clearance >= 0.55
    sac_ready = kick_pref >= 0.45
    timeout_ok = exec_state.hold_steps >= 50 and aligned

    if (
        has_ball
        and min_hold_ok
        and aligned
        and exec_state.aligned_steps >= 2
        and ((lane_ok and (sac_ready or clearance >= 0.75)) or timeout_ok)
    ):
        exec_state.phase = "APPROACH"
        exec_state.hold_steps = 0
        exec_state.aligned_steps = 0
        return {
            passer_id: RobotIntent(
                vx_mps=0.0,
                vy_mps=0.0,
                angular_velocity_rad_s=0.0,
                dribbler=False,
                kick_speed_mps=kick_speed,
            )
        }, True

    return {
        passer_id: RobotIntent(
            vx_mps=vx,
            vy_mps=vy,
            angular_velocity_rad_s=turn_cmd,
            dribbler=True,
            kick_speed_mps=0.0,
        )
    }, False