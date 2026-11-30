import math
import numpy as np
from ssl_strategy_api.models import MAX_KICK_SPEED_MPS, RobotIntent, WorldState


ENEMY_FEATURES = 5  # rel_x_to_passer, rel_y_to_passer, vx, vy, dist_to_passer
BASE_OBS_DIM = 21

MAX_SPEED = 2.0
FIELD_SCALE = 4.5
PENALTY_LENGTH = 1.0
PENALTY_WIDTH = 2.0
GOAL_AREA_MARGIN = 0.25

# Adjust these to match your repo's exact Passer Area and Striker Area coordinates
PASSER_AREA_BOUNDS = (-3.5, -0.7, -3.0, 3.0)  # (x_min, x_max, y_min, y_max)
PASSER_X_BOUNDS = (PASSER_AREA_BOUNDS[0], PASSER_AREA_BOUNDS[1])

def _enemy_pass_line_stats(state: WorldState, passer, striker) -> tuple[float, float]:
    """Returns (normalized_perp_dist, proj_t) of interceptor (id 0) for segment passer->striker."""
    interceptor = state.robots_yellow.get(1)
    if passer is None or striker is None or interceptor is None:
        return 1.0, 0.5

    ax, ay = passer.x_m, passer.y_m
    bx, by = striker.x_m, striker.y_m
    abx, aby = bx - ax, by - ay
    ab_len_sq = abx * abx + aby * aby
    if ab_len_sq < 1e-6:
        return 1.0, 0.5

    apx, apy = interceptor.x_m - ax, interceptor.y_m - ay
    t = max(0.0, min(1.0, (apx * abx + apy * aby) / ab_len_sq))
    cx, cy = ax + t * abx, ay + t * aby
    perp = math.hypot(interceptor.x_m - cx, interceptor.y_m - cy)
    return min(perp, FIELD_SCALE) / FIELD_SCALE, float(t)

def build_passer_obs(
    state: WorldState,
    passer_id: int = 0,
    striker_id: int = 1,
    passer_area_bounds: tuple[float, float, float, float] = PASSER_AREA_BOUNDS,
) -> np.ndarray:
    obs = np.zeros(OBS_DIM, dtype=np.float32)
    passer = state.robots_blue.get(passer_id)
    striker = state.robots_blue.get(striker_id)

    if passer is None:
        return obs

    px_min, px_max, py_min, py_max = passer_area_bounds

    # Passer state
    obs[0] = passer.x_m / FIELD_SCALE
    obs[1] = passer.y_m / FIELD_SCALE
    obs[2] = passer.vx_mps / MAX_SPEED
    obs[3] = passer.vy_mps / MAX_SPEED
    obs[4] = math.cos(passer.heading_rad)
    obs[5] = math.sin(passer.heading_rad)
    obs[6] = 1.0 if passer.infrared else 0.0

    # Ball state relative to passer
    if state.ball is not None:
        obs[7] = (state.ball.x_m - passer.x_m) / FIELD_SCALE
        obs[8] = (state.ball.y_m - passer.y_m) / FIELD_SCALE
        obs[9] = state.ball.vx_mps / MAX_SPEED
        obs[10] = state.ball.vy_mps / MAX_SPEED

    # Striker relative position, distance, and velocity
    if striker is not None:
        s_dx = striker.x_m - passer.x_m
        s_dy = striker.y_m - passer.y_m
        s_dist = math.hypot(s_dx, s_dy)

        obs[11] = s_dx / FIELD_SCALE
        obs[12] = s_dy / FIELD_SCALE
        obs[13] = s_dist / FIELD_SCALE
        obs[14] = striker.vx_mps / MAX_SPEED
        obs[15] = striker.vy_mps / MAX_SPEED

    # Clearances to assigned Passer Area borders
    obs[16] = (passer.x_m - px_min) / FIELD_SCALE
    obs[17] = (px_max - passer.x_m) / FIELD_SCALE
    obs[18] = (py_max - passer.y_m) / FIELD_SCALE
    obs[19] = (passer.y_m - py_min) / FIELD_SCALE

    # Pass-line clearance against interceptor (id 0)
    perp_norm, proj_t = _enemy_pass_line_stats(state, passer, striker)
    obs[20] = perp_norm
    obs[21] = proj_t

    # Interceptor (id 0) features in slot 0
    interceptor = state.robots_yellow.get(1)
    if interceptor is not None:
        dx = interceptor.x_m - passer.x_m
        dy = interceptor.y_m - passer.y_m
        dist = math.hypot(dx, dy)
        obs[BASE_OBS_DIM + 0] = dx / FIELD_SCALE
        obs[BASE_OBS_DIM + 1] = dy / FIELD_SCALE
        obs[BASE_OBS_DIM + 2] = interceptor.vx_mps / MAX_SPEED
        obs[BASE_OBS_DIM + 3] = interceptor.vy_mps / MAX_SPEED
        obs[BASE_OBS_DIM + 4] = dist / FIELD_SCALE

    return np.nan_to_num(obs, nan=0.0, posinf=1.0, neginf=-1.0)

def passer_action_to_intent(
    state: WorldState,
    action: np.ndarray,
    passer_id: int = 0,
) -> RobotIntent:
    """Convert SAC positioning action (vx, vy) into a dribbling RobotIntent without kicking."""
    passer = state.robots_blue.get(passer_id)
    vx = float(np.clip(action[0], -1.0, 1.0)) * MAX_SPEED
    vy = float(np.clip(action[1], -1.0, 1.0)) * MAX_SPEED

    dribbler = False
    if passer is not None and state.ball is not None:
        dist = math.hypot(state.ball.x_m - passer.x_m, state.ball.y_m - passer.y_m)
        dribbler = bool(passer.infrared) or (dist < 0.25)

    return RobotIntent(
        vx_mps=vx,
        vy_mps=vy,
        kick_speed_mps=0.0,
        dribbler=dribbler,
    )