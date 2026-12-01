import math
from typing import Mapping

import numpy as np

from ssl_strategy_api import MAX_KICK_SPEED_MPS
from ssl_strategy_api.models import RobotIntent, WorldState

OBS_DIM = 29
ACT_DIM = 3  # (u_x, u_y) -> target in STRIKER_AREA; u_kick -> pass-now preference

MAX_SPEED = 2.0
MAX_ANGULAR_SPEED = 3.0
FIELD_SCALE = 4.5
NEAR_SCALE = 7.5
GOAL_LINE_X = 4.5

PASSER_ID = 0
STRIKER_ID = 1

PASSER_AREA_LEFT = -3.5
PASSER_AREA_RIGHT = -1.5

STRIKER_AREA_LEFT = 1.5
STRIKER_AREA_RIGHT = 3.5

MIN_Y = -3.0
MAX_Y = 3.0


def find_interceptor(state: WorldState):
    """Return the yellow interceptor (non-goalkeeper) regardless of robot ID."""
    if not state.robots_yellow:
        return None
    field_opps = [r for r in state.robots_yellow.values() if r.x_m < GOAL_LINE_X - 0.6]
    if field_opps:
        return min(field_opps, key=lambda r: abs(r.x_m))
    return next(iter(state.robots_yellow.values()))


def action_to_striker_target(
    action: np.ndarray, edge_margin: float = 0.35
) -> tuple[float, float, float]:
    """
    Map SAC action in [-1, 1]^3 to:
      - target_x in STRIKER_AREA (with margin)
      - target_y in [MIN_Y + edge_margin, MAX_Y - edge_margin]
      - kick_pref in [0.0, 1.0] (1.0 = SAC prefers kicking now)
    """
    ax = float(np.clip(action[0], -1.0, 1.0))
    ay = float(np.clip(action[1], -1.0, 1.0))
    ak = float(np.clip(action[2], -1.0, 1.0)) if len(action) >= 3 else 0.0

    x_low = STRIKER_AREA_LEFT + 0.25
    x_high = STRIKER_AREA_RIGHT - 0.35
    y_low = MIN_Y + edge_margin
    y_high = MAX_Y - edge_margin

    tx = x_low + 0.5 * (ax + 1.0) * (x_high - x_low)
    ty = y_low + 0.5 * (ay + 1.0) * (y_high - y_low)
    kick_pref = 0.5 * (ak + 1.0)
    return tx, ty, kick_pref


def build_obs(state: WorldState) -> np.ndarray:
    """Convert a WorldState into the 29-D feature vector with safe None guards."""
    features = np.zeros(OBS_DIM, dtype=np.float32)

    passer = state.robots_blue.get(PASSER_ID)
    striker = state.robots_blue.get(STRIKER_ID)
    ball = state.ball
    interceptor = find_interceptor(state)

    if passer is None or striker is None or ball is None:
        return features

    features[0] = (passer.x_m - PASSER_AREA_LEFT) / FIELD_SCALE
    features[1] = (PASSER_AREA_RIGHT - passer.x_m) / FIELD_SCALE
    features[2] = (MAX_Y - passer.y_m) / FIELD_SCALE
    features[3] = (passer.y_m + MAX_Y) / FIELD_SCALE
    features[4] = passer.vx_mps / MAX_SPEED
    features[5] = passer.vy_mps / MAX_SPEED
    features[6] = passer.angular_velocity_rad_s / MAX_ANGULAR_SPEED

    features[7] = (striker.x_m - STRIKER_AREA_LEFT) / FIELD_SCALE
    features[8] = (STRIKER_AREA_RIGHT - striker.x_m) / FIELD_SCALE
    features[9] = (MAX_Y - striker.y_m) / FIELD_SCALE
    features[10] = (striker.y_m + MAX_Y) / FIELD_SCALE
    features[11] = striker.vx_mps / MAX_SPEED
    features[12] = striker.vy_mps / MAX_SPEED
    features[13] = striker.angular_velocity_rad_s / MAX_ANGULAR_SPEED

    features[14] = float(bool(passer.infrared))
    features[15] = (ball.x_m - striker.x_m) / NEAR_SCALE
    features[16] = (ball.y_m - striker.y_m) / NEAR_SCALE
    features[17] = math.hypot(ball.x_m - striker.x_m, ball.y_m - striker.y_m) / NEAR_SCALE
    features[18] = ball.vx_mps / MAX_KICK_SPEED_MPS
    features[19] = ball.vy_mps / MAX_KICK_SPEED_MPS

    if interceptor is not None:
        dx_interceptor = interceptor.x_m - passer.x_m
        dy_interceptor = interceptor.y_m - passer.y_m
        angle_interceptor = math.atan2(dy_interceptor, dx_interceptor)
        features[20] = math.hypot(dx_interceptor, dy_interceptor) / NEAR_SCALE
        features[21] = (
            math.atan2(
                math.sin(angle_interceptor - passer.heading_rad),
                math.cos(angle_interceptor - passer.heading_rad),
            )
            / math.pi
        )
        features[22] = interceptor.vx_mps / MAX_SPEED
        features[23] = interceptor.vy_mps / MAX_SPEED

    dx_striker = striker.x_m - passer.x_m
    dy_striker = striker.y_m - passer.y_m
    angle_striker = math.atan2(dy_striker, dx_striker)
    features[24] = math.hypot(dx_striker, dy_striker) / NEAR_SCALE
    features[25] = (
        math.atan2(
            math.sin(angle_striker - passer.heading_rad),
            math.cos(angle_striker - passer.heading_rad),
        )
        / math.pi
    )

    dx_striker_ball = ball.x_m - striker.x_m
    dy_striker_ball = ball.y_m - striker.y_m
    angle_striker_ball = math.atan2(dy_striker_ball, dx_striker_ball)
    features[26] = math.hypot(dx_striker_ball, dy_striker_ball) / NEAR_SCALE
    features[27] = (
        math.atan2(
            math.sin(angle_striker_ball - striker.heading_rad),
            math.cos(angle_striker_ball - striker.heading_rad),
        )
        / math.pi
    )
    features[28] = striker.angular_velocity_rad_s / MAX_ANGULAR_SPEED
    return features


def passer_intent(
    action: np.ndarray, kick_threshold: float = 0.15
) -> Mapping[int, RobotIntent]:
    """Compatibility helper if any external script imports passer_intent."""
    _, _, kick_pref = action_to_striker_target(action)
    kick_speed = (0.65 * MAX_KICK_SPEED_MPS) if kick_pref > (0.5 * (1.0 + kick_threshold)) else 0.0
    return {
        PASSER_ID: RobotIntent(
            vx_mps=0.0,
            vy_mps=0.0,
            angular_velocity_rad_s=0.0,
            dribbler=kick_speed == 0.0,
            kick_speed_mps=kick_speed,
        )
    }