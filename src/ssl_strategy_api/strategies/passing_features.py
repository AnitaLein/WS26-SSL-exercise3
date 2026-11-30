from typing import Mapping

import numpy as np
import math

from ssl_strategy_api import MAX_KICK_SPEED_MPS
from ssl_strategy_api.models import WorldState, RobotIntent



OBS_DIM = 29
ACT_DIM = 6
MAX_SPEED = 2.0
MAX_ANGULAR_SPEED = 3.0
FIELD_SCALE = 4.5
NEAR_SCALE = 7.5

PASSER_ID = 0
STRIKER_ID = 1
INTERCEPTOR_ID = 0

PASSER_AREA_LEFT = -3.5
PASSER_AREA_RIGHT = -1.5

STRIKER_AREA_LEFT = 1.5
STRIKER_AREA_RIGHT = 3.5

MIN_Y = -3.0
MAX_Y = 3.0

def build_obs(state: WorldState):
    """ convert a worldstate into the feature vector """

    features = np.zeros(OBS_DIM, dtype=np.float32)

    passer = state.robots_blue.get(PASSER_ID)
    striker = state.robots_blue.get(STRIKER_ID)
    ball = state.ball
    interceptor = state.robots_yellow.get(INTERCEPTOR_ID)

    features[0] = (passer.x_m - PASSER_AREA_LEFT) / FIELD_SCALE  # passer's distance to the left area boundary
    features[1] = (PASSER_AREA_RIGHT - passer.x_m) / FIELD_SCALE  # passer's distance to the right area boundary
    features[2] = (MAX_Y - passer.y_m) / FIELD_SCALE  # passer's distance to the upper area boundary
    features[3] = (passer.y_m + MAX_Y) / FIELD_SCALE  # passer's distance to the lower area boundary
    features[4] = passer.vx_mps / MAX_SPEED
    features[5] = passer.vy_mps / MAX_SPEED
    features[6] = passer.angular_velocity_rad_s / MAX_ANGULAR_SPEED

    features[7] = (striker.x_m - STRIKER_AREA_LEFT) / FIELD_SCALE  # striker's distance to the left area boundary
    features[8] = (STRIKER_AREA_RIGHT - striker.x_m) / FIELD_SCALE  # striker's distance to the right area boundary
    features[9] = (MAX_Y - striker.y_m) / FIELD_SCALE  # striker's distance to the upper area boundary
    features[10] = (striker.y_m + MAX_Y) / FIELD_SCALE  # striker's distance to the lower area boundary
    features[11] = striker.vx_mps / MAX_SPEED
    features[12] = striker.vy_mps / MAX_SPEED
    features[13] = striker.angular_velocity_rad_s / MAX_ANGULAR_SPEED

    features[14] = passer.infrared # passer has ball flag
    features[15] = (ball.x_m - striker.x_m) / NEAR_SCALE # ball's x-position relative to striker
    features[16] = (ball.y_m - striker.y_m) / NEAR_SCALE # ball's y-position relative to striker
    features[17] = math.hypot(ball.x_m - striker.x_m, ball.y_m - striker.y_m) / NEAR_SCALE # ball's distance to striker
    features[18] = ball.vx_mps / MAX_KICK_SPEED_MPS # ball's x-speed
    features[19] = ball.vy_mps / MAX_KICK_SPEED_MPS # ball's y-speed

    dx_interceptor = (interceptor.x_m - passer.x_m)
    dy_interceptor = (interceptor.y_m - passer.y_m)
    angle_interceptor = math.atan2(dy_interceptor, dx_interceptor)
    features[20] = math.hypot(dx_interceptor, dy_interceptor) / NEAR_SCALE
    features[21] = math.atan2(math.sin(angle_interceptor - passer.heading_rad),
                             math.cos(angle_interceptor - passer.heading_rad)) / math.pi # passer angle to interceptor relative to current heading
    features[22] = interceptor.vx_mps / MAX_SPEED
    features[23] = interceptor.vy_mps / MAX_SPEED

    dx_striker = (striker.x_m - passer.x_m)
    dy_striker = (striker.y_m - passer.y_m)
    angle_striker = math.atan2(dy_striker, dx_striker)
    features[24] = math.hypot(dx_striker, dy_striker) / NEAR_SCALE
    features[25] = math.atan2(math.sin(angle_striker - passer.heading_rad),
                             math.cos(angle_striker - passer.heading_rad)) / math.pi # passer angle to striker relative to current heading

    dx_striker_ball = (ball.x_m - striker.x_m)
    dy_striker_ball = (ball.y_m - striker.y_m)
    angle_striker_ball = math.atan2(dy_striker_ball, dx_striker_ball)
    features[26] = math.hypot(dx_striker_ball, dy_striker_ball) / NEAR_SCALE
    features[27] = math.atan2(math.sin(angle_striker_ball - striker.heading_rad),
                              math.cos(
                                  angle_striker_ball - striker.heading_rad)) / math.pi  # striker angle to ball relative to current heading
    features[28] = striker.angular_velocity_rad_s / MAX_ANGULAR_SPEED
    return features

def passer_intent(action: np.ndarray) -> Mapping[int, RobotIntent]:
    return {
        PASSER_ID: RobotIntent(
        vx_mps = float(action[0]) * MAX_SPEED,
        vy_mps = float(action[1]) * MAX_SPEED,
        angular_velocity_rad_s = float(action[2]) * MAX_ANGULAR_SPEED,
        dribbler = float(action[3]) <= -0.1,
        kick_speed_mps = np.clip(float(action[3]) * MAX_KICK_SPEED_MPS, 0, MAX_KICK_SPEED_MPS)
    )}

def striker_intent(action: np.ndarray, state) -> Mapping[int, RobotIntent]:
    return {
        STRIKER_ID: RobotIntent(
        vx_mps = float(action[4]) * MAX_SPEED,
        vy_mps = float(action[5]) * MAX_SPEED,
        angular_velocity_rad_s = striker_ang_v(state),
        dribbler = True
    )}

def striker_ang_v(state: WorldState) -> float:
    striker = state.robots_blue.get(STRIKER_ID)
    ball = state.ball

    dx = ball.x_m - striker.x_m
    dy = ball.y_m - striker.y_m
    target_angle = math.atan2(dy, dx)

    angle_error = math.atan2(
        math.sin(target_angle - striker.heading_rad),
        math.cos(target_angle - striker.heading_rad),
    )
    return float(np.clip(angle_error, -MAX_ANGULAR_SPEED, MAX_ANGULAR_SPEED))