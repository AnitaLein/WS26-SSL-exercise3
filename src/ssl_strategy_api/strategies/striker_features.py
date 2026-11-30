import math
from typing import Mapping

import numpy as np

from ssl_strategy_api import MAX_KICK_SPEED_MPS
from ssl_strategy_api.models import RobotIntent, WorldState

STRIKER_OBS_DIM = 13
STRIKER_ACT_DIM = 4

MAX_SPEED = 2.0
MAX_ANGULAR_SPEED = 3.0
NEAR_SCALE = 7.5

STRIKER_ID = 1
KEEPER_ID = 0

GOAL_LINE_X = 4.5
GOAL_HALF_WIDTH = 0.65


def _wrap_angle_norm(angle_rad: float) -> float:
    """Wrap angle to [-pi, pi] and normalize to [-1, 1]."""
    return math.atan2(math.sin(angle_rad), math.cos(angle_rad)) / math.pi


def _get_goalkeeper(state: WorldState):
    """Return yellow goalkeeper (KEEPER_ID if present, else rightmost yellow robot)."""
    if not state.robots_yellow:
        return None
    if KEEPER_ID in state.robots_yellow and len(state.robots_yellow) > 1:
        return state.robots_yellow[KEEPER_ID]
    return max(state.robots_yellow.values(), key=lambda r: r.x_m)


def build_striker_obs(
    state: WorldState,
    striker_id: int = STRIKER_ID,
    goal_x: float = GOAL_LINE_X,
    goal_half_width: float = GOAL_HALF_WIDTH,
) -> np.ndarray:
    """Compact 13-feature observation for shooting/finishing on goal."""
    features = np.zeros(STRIKER_OBS_DIM, dtype=np.float32)

    striker = state.robots_blue.get(striker_id)
    ball = state.ball
    if striker is None or ball is None:
        return features

    keeper = _get_goalkeeper(state)

    # 0..3: Striker velocity, angular velocity, and ball possession
    features[0] = striker.vx_mps / MAX_SPEED
    features[1] = striker.vy_mps / MAX_SPEED
    features[2] = striker.angular_velocity_rad_s / MAX_ANGULAR_SPEED
    features[3] = float(bool(striker.infrared))

    # 4..8: Ball relative position, distance, and velocity
    dx_ball = ball.x_m - striker.x_m
    dy_ball = ball.y_m - striker.y_m
    features[4] = dx_ball / NEAR_SCALE
    features[5] = dy_ball / NEAR_SCALE
    features[6] = math.hypot(dx_ball, dy_ball) / NEAR_SCALE
    features[7] = ball.vx_mps / MAX_KICK_SPEED_MPS
    features[8] = ball.vy_mps / MAX_KICK_SPEED_MPS

    # 9..10: Goal center distance and heading-relative angle
    dx_goal = goal_x - striker.x_m
    dy_goal = 0.0 - striker.y_m
    angle_goal = math.atan2(dy_goal, dx_goal)
    features[9] = math.hypot(dx_goal, dy_goal) / NEAR_SCALE
    features[10] = _wrap_angle_norm(angle_goal - striker.heading_rad)

    # 11..12: Goalkeeper distance and heading-relative angle
    if keeper is not None:
        dx_keeper = keeper.x_m - striker.x_m
        dy_keeper = keeper.y_m - striker.y_m
        angle_keeper = math.atan2(dy_keeper, dx_keeper)
        features[11] = math.hypot(dx_keeper, dy_keeper) / NEAR_SCALE
        features[12] = _wrap_angle_norm(angle_keeper - striker.heading_rad)

    return features


def striker_intent(
    action: np.ndarray,
    striker_id: int = STRIKER_ID,
    kick_threshold: float = 0.0,
) -> Mapping[int, RobotIntent]:
    """Map a 4D continuous action [-1, 1]^4 to a striker RobotIntent."""
    kick_raw = float(action[3])
    kick_speed = (
        float(
            np.clip(
                (kick_raw - kick_threshold) / max(1.0 - kick_threshold, 1e-6) * MAX_KICK_SPEED_MPS,
                0.0,
                MAX_KICK_SPEED_MPS,
            )
        )
        if kick_raw > kick_threshold
        else 0.0
    )
    return {
        striker_id: RobotIntent(
            vx_mps=float(np.clip(action[0], -1.0, 1.0)) * MAX_SPEED,
            vy_mps=float(np.clip(action[1], -1.0, 1.0)) * MAX_SPEED,
            angular_velocity_rad_s=float(np.clip(action[2], -1.0, 1.0)) * MAX_ANGULAR_SPEED,
            dribbler=kick_speed == 0.0,
            kick_speed_mps=kick_speed,
        )
    }


def striker_goal_reward(
    state: WorldState,
    prev_has_ball: bool,
    prev_ball_pos: tuple[float, float] | None,
    goal_scored: bool,
    striker_id: int = STRIKER_ID,
    goal_x: float = GOAL_LINE_X,
    goal_half_width: float = GOAL_HALF_WIDTH,
) -> tuple[float, bool, tuple[float, float] | None, bool]:
    """
    Focused striker reward for keeping the ball, aiming away from the goalkeeper, and scoring.
    Returns (reward, has_ball_now, current_ball_pos, goal_scored).
    """
    striker = state.robots_blue.get(striker_id)
    ball = state.ball
    if striker is None or ball is None:
        return 0.0, False, prev_ball_pos, goal_scored

    keeper = _get_goalkeeper(state)
    r = 0.0
    has_ball = bool(getattr(striker, "infrared", False))
    ball_dist = math.hypot(ball.x_m - striker.x_m, ball.y_m - striker.y_m)

    # 1. Keep / hold possession of the ball
    if has_ball:
        r += 0.05
    elif ball_dist < 0.22:
        r += 0.01

    if prev_has_ball and not has_ball:
        r -= 2.0

    # 2. Aim toward the open half of the goal away from the goalkeeper
    if keeper is not None and has_ball:
        open_y = -0.65 * goal_half_width if keeper.y_m >= 0.0 else 0.65 * goal_half_width
        desired_yaw = math.atan2(open_y - striker.y_m, goal_x - striker.x_m)
        yaw_err = abs(_wrap_angle_norm(desired_yaw - striker.heading_rad) * math.pi)
        r += 0.05 * max(0.0, 1.0 - yaw_err / math.pi)

    # 3. Score in the goal (with bonus for beating the goalkeeper)
    if prev_ball_pos is not None:
        px, py = prev_ball_pos
        if px < goal_x <= ball.x_m:
            denom = max(ball.x_m - px, 1e-6)
            t = max(0.0, min(1.0, (goal_x - px) / denom))
            y_cross = py + t * (ball.y_m - py)
            if abs(y_cross) <= goal_half_width and not goal_scored:
                r += 150.0
                if keeper is not None:
                    keeper_gap = min(abs(y_cross - keeper.y_m), 2.0 * goal_half_width)
                    r += 25.0 * (keeper_gap / (2.0 * goal_half_width))
                goal_scored = True

    return float(r), has_ball, (ball.x_m, ball.y_m), goal_scored