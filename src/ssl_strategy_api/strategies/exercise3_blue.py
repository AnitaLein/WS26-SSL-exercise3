from pathlib import Path
import math
from typing import Mapping

import numpy as np
from stable_baselines3 import SAC

from ssl_strategy_api import RobotIntent, TeamConfig, WorldState
from ssl_strategy_api.strategies.passer_rule_executor import (
    PASSER_AREA,
    STRIKER_AREA,
    PasserExecState,
    execute_rule_pass_to_target,
)
from ssl_strategy_api.strategies.passing_features import (
    action_to_striker_target,
    build_obs,
)

TEAM_NAME = "Gradient Defenders"
MODEL_PATH = Path(__file__).parents[0] / "sac_target_passer.zip"


class PasserStrategy:
    """SAC chooses (target_x, target_y, kick_pref); rule controller positions, aims, and kicks."""

    def __init__(self, model_path: Path = MODEL_PATH):
        self.model = SAC.load(model_path)
        self.exec_state = PasserExecState()
        self.prev_obs: np.ndarray | None = None
        self.prev_action: np.ndarray | None = None

    def reset(self, seed=None) -> None:
        self.exec_state.reset()
        self.prev_obs = None
        self.prev_action = None

    def _predict_target_action(self, obs: np.ndarray) -> np.ndarray:
        if self.prev_obs is not None and self.prev_action is not None and np.array_equal(obs, self.prev_obs):
            return self.prev_action
        self.prev_obs = obs
        action, _ = self.model.predict(obs, deterministic=True)
        self.prev_action = np.asarray(action, dtype=np.float32)
        return self.prev_action
    def _point_to_segment_dist_and_proj(
    px: float, py: float, ax: float, ay: float, bx: float, by: float
    ) -> tuple[float, float, float, float]:
        """Return (distance, closest_x, closest_y, t_clamped) from point P to segment AB."""
        abx = bx - ax
        aby = by - ay
        ab_len_sq = abx * abx + aby * aby
        if ab_len_sq <= 1e-12:
            return math.hypot(px - ax, py - ay), ax, ay, 0.0

        t = max(0.0, min(1.0, ((px - ax) * abx + (py - ay) * aby) / ab_len_sq))
        cx = ax + t * abx
        cy = ay + t * aby
        return math.hypot(px - cx, py - cy), cx, cy, t

    def decide(self, state: WorldState, config: TeamConfig) -> Mapping[int, RobotIntent]:
        passer_id = config.controlled_robot_ids[0]
        if passer_id not in state.robots_blue or state.ball is None:
            self.reset()
            return {passer_id: RobotIntent()}

        obs = build_obs(state)
        action = self._predict_target_action(obs)
        tx, ty, kick_pref = action_to_striker_target(action)

        intent_map, _ = execute_rule_pass_to_target(
            state=state,
            passer_id=passer_id,
            target_x=tx,
            target_y=ty,
            kick_pref=kick_pref,
            exec_state=self.exec_state,
            passer_area=PASSER_AREA,
            striker_area=STRIKER_AREA,
        )
        return intent_map

STRIKER_AREA = (0.7, 3.5, -3.0, 3.0)  # Match your repo's Striker Area (x_min, x_max, y_min, y_max)
PASSER_ID = 0
INTERCEPTOR_ID = 1
GOAL_LINE_X = 4.5          # Yellow goal line x-coordinate (matches FIELD_SCALE = 4.5)
GOAL_HALF_WIDTH = 0.5      # Standard SSL goal half-width (1.0m wide goal)
MAX_SHOT_SPEED_MPS = 5.0


class StrikerStrategy:
    """
    Fully rule-based striker:
    1. POSITION: moves to an open spot inside striker_area away from the interceptor.
    2. CATCH: intercepts and traps the ball once it enters striker_area.
    3. SHOOT: aims at the open corner of the yellow goal away from the goalkeeper and fires.
    """

    def __init__(
        self,
        striker_area: tuple[float, float, float, float] = STRIKER_AREA,
        goal_x: float = GOAL_LINE_X,
        goal_half_width: float = GOAL_HALF_WIDTH,
        receive_x_offset_m: float = 0.85,
        max_move_speed_mps: float = 1.8,
        catch_dist_m: float = 0.16,
        shoot_aim_tol_rad: float = 0.08,
        shot_speed_mps: float = MAX_SHOT_SPEED_MPS,
    ):
        self.striker_area = striker_area
        self.goal_x = goal_x
        self.goal_half_width = goal_half_width
        self.receive_x_offset_m = receive_x_offset_m
        self.max_move_speed_mps = max_move_speed_mps
        self.catch_dist_m = catch_dist_m
        self.shoot_aim_tol_rad = shoot_aim_tol_rad
        self.shot_speed_mps = shot_speed_mps
        self.hold_steps = 0

    def reset(self, seed: int | None = None) -> None:
        self.hold_steps = 0

    def decide(self, state: WorldState, config: TeamConfig) -> Mapping[int, RobotIntent]:
        striker_id = config.controlled_robot_ids[0]
        striker = state.robots_blue.get(striker_id)
        if striker is None or state.ball is None:
            self.hold_steps = 0
            return {striker_id: RobotIntent()}

        ball_dist = math.hypot(state.ball.x_m - striker.x_m, state.ball.y_m - striker.y_m)
        has_ball = bool(striker.infrared) or (ball_dist <= self.catch_dist_m)

        if has_ball:
            return self.shoot_goal(state, striker, striker_id)

        self.hold_steps = 0
        if self._ball_in_catch_zone(state):
            return self.approach_ball(state, striker, striker_id)
        return self.position_for_pass(state, striker, striker_id)

    def _get_goalkeeper(self, state: WorldState):
        """Return the yellow robot closest to the yellow goal (the goalkeeper)."""
        if not state.robots_yellow:
            return None
        return max(state.robots_yellow.values(), key=lambda r: r.x_m)

    def _best_goal_target(self, state: WorldState, striker) -> tuple[float, float]:
        """Pick the y-coordinate on the goal line furthest from the goalkeeper."""
        keeper = self._get_goalkeeper(state)
        post_margin = 0.12
        y_low = -self.goal_half_width + post_margin
        y_high = self.goal_half_width - post_margin

        if keeper is None:
            return self.goal_x, 0.0

        num_samples = 11
        best_y = 0.0
        best_score = -math.inf

        for i in range(num_samples):
            frac = i / (num_samples - 1)
            cand_y = y_low + frac * (y_high - y_low)

            # Distance from keeper to the shot segment striker -> (goal_x, cand_y)
            lane_dist, _, _, _ = PasserStrategy._point_to_segment_dist_and_proj(
                keeper.x_m,
                keeper.y_m,
                striker.x_m,
                striker.y_m,
                self.goal_x,
                cand_y,
            )
            keeper_spot_dist = math.hypot(keeper.x_m - self.goal_x, keeper.y_m - cand_y)
            score = 1.5 * lane_dist + 1.0 * keeper_spot_dist
            if score > best_score:
                best_score = score
                best_y = cand_y

        return self.goal_x, best_y

    def shoot_goal(
        self, state: WorldState, striker, striker_id: int
    ) -> Mapping[int, RobotIntent]:
        """Aim at the open side of the goal while controlling the ball, then shoot."""
        self.hold_steps += 1
        gx, gy = self._best_goal_target(state, striker)

        desired_angle = math.atan2(gy - striker.y_m, gx - striker.x_m)
        angle_err = math.atan2(
            math.sin(desired_angle - striker.heading_rad),
            math.cos(desired_angle - striker.heading_rad),
        )
        turn_cmd = max(-4.0, min(4.0, 5.5 * angle_err))

        # Keep inside striker_area while turning to shoot
        vx, vy = 0.0, 0.0
        x_min, x_max, y_min, y_max = self.striker_area
        margin = 0.08
        if striker.x_m < x_min + margin:
            vx = 0.35
        elif striker.x_m > x_max - margin:
            vx = -0.35
        if striker.y_m < y_min + margin:
            vy = 0.35
        elif striker.y_m > y_max - margin:
            vy = -0.35

        # Fire once aligned (or after a short timeout if the keeper is covering the whole angle)
        aligned = abs(angle_err) <= self.shoot_aim_tol_rad
        timed_out = self.hold_steps >= 45

        if aligned or timed_out:
            self.hold_steps = 0
            return {
                striker_id: RobotIntent(
                    vx_mps=0.0,
                    vy_mps=0.0,
                    angular_velocity_rad_s=0.0,
                    kick_speed_mps=self.shot_speed_mps,
                    dribbler=False,
                )
            }

        return {
            striker_id: RobotIntent(
                vx_mps=vx,
                vy_mps=vy,
                angular_velocity_rad_s=turn_cmd,
                kick_speed_mps=0.0,
                dribbler=True,
            )
        }

    def _ball_in_catch_zone(self, state: WorldState) -> bool:
        """True once the ball is inside the striker area (or entering it from a pass)."""
        ball = state.ball
        if ball is None:
            return False
        x_min, x_max, y_min, y_max = self.striker_area
        in_area = (x_min <= ball.x_m <= x_max) and (y_min <= ball.y_m <= y_max)
        entering_area = (ball.x_m >= x_min - 0.15) and (ball.vx_mps > 0.35)
        return in_area or entering_area

    def _best_receiving_spot(self, state: WorldState) -> tuple[float, float]:
        """Pick an open (x, y) inside striker_area with maximum clearance from the interceptor."""
        x_min, x_max, y_min, y_max = self.striker_area
        margin = 0.25
        target_x = max(x_min + margin, min(x_max - margin, x_min + self.receive_x_offset_m))

        passer = state.robots_blue.get(PASSER_ID)
        interceptor = state.robots_yellow.get(INTERCEPTOR_ID)

        num_samples = 17
        best_y = 0.0
        best_score = -math.inf

        for i in range(num_samples):
            frac = i / (num_samples - 1)
            cand_y = (y_min + margin) + frac * ((y_max - margin) - (y_min + margin))

            opp_dist = (
                math.hypot(interceptor.x_m - target_x, interceptor.y_m - cand_y)
                if interceptor is not None
                else 3.0
            )

            if passer is not None and interceptor is not None:
                lane_dist, _, _, _ = PasserStrategy._point_to_segment_dist_and_proj(
                    interceptor.x_m,
                    interceptor.y_m,
                    passer.x_m,
                    passer.y_m,
                    target_x,
                    cand_y,
                )
            else:
                lane_dist = 3.0

            score = 1.5 * min(lane_dist, 2.0) + 1.0 * min(opp_dist, 2.5) - 0.08 * abs(cand_y)
            if score > best_score:
                best_score = score
                best_y = cand_y

        return target_x, best_y

    def position_for_pass(
        self, state: WorldState, striker, striker_id: int
    ) -> Mapping[int, RobotIntent]:
        """Move into the open receiving spot and face the passer."""
        tx, ty = self._best_receiving_spot(state)
        passer = state.robots_blue.get(PASSER_ID)
        face_x = passer.x_m if passer is not None else state.ball.x_m
        face_y = passer.y_m if passer is not None else state.ball.y_m

        return self._drive_and_face(
            striker=striker,
            striker_id=striker_id,
            target_x=tx,
            target_y=ty,
            face_x=face_x,
            face_y=face_y,
            dribbler=False,
        )

    def approach_ball(
        self, state: WorldState, striker, striker_id: int
    ) -> Mapping[int, RobotIntent]:
        """Intercept the ball's path inside the striker zone and trap it with the dribbler."""
        ball = state.ball
        b_speed = math.hypot(ball.vx_mps, ball.vy_mps)

        if b_speed > 0.25:
            ux, uy = ball.vx_mps / b_speed, ball.vy_mps / b_speed
            rx, ry = striker.x_m - ball.x_m, striker.y_m - ball.y_m
            proj = max(0.0, min(2.0, rx * ux + ry * uy))
            tx = ball.x_m + proj * ux
            ty = ball.y_m + proj * uy
        else:
            tx, ty = ball.x_m, ball.y_m

        x_min, x_max, y_min, y_max = self.striker_area
        margin = 0.08
        tx = max(x_min + margin, min(x_max - margin, tx))
        ty = max(y_min + margin, min(y_max - margin, ty))

        return self._drive_and_face(
            striker=striker,
            striker_id=striker_id,
            target_x=tx,
            target_y=ty,
            face_x=ball.x_m,
            face_y=ball.y_m,
            dribbler=True,
        )

    def _drive_and_face(
        self,
        striker,
        striker_id: int,
        target_x: float,
        target_y: float,
        face_x: float,
        face_y: float,
        dribbler: bool,
    ) -> Mapping[int, RobotIntent]:
        dx = target_x - striker.x_m
        dy = target_y - striker.y_m
        dist = math.hypot(dx, dy)

        if dist > 1e-4:
            speed = min(self.max_move_speed_mps, 2.8 * dist)
            vx = speed * (dx / dist)
            vy = speed * (dy / dist)
        else:
            vx, vy = 0.0, 0.0

        x_min, x_max, y_min, y_max = self.striker_area
        margin = 0.06
        if striker.x_m < x_min + margin and vx < 0.0:
            vx = 0.35
        elif striker.x_m > x_max - margin and vx > 0.0:
            vx = -0.35
        if striker.y_m < y_min + margin and vy < 0.0:
            vy = 0.35
        elif striker.y_m > y_max - margin and vy > 0.0:
            vy = -0.35

        desired_angle = math.atan2(face_y - striker.y_m, face_x - striker.x_m)
        angle_err = math.atan2(
            math.sin(desired_angle - striker.heading_rad),
            math.cos(desired_angle - striker.heading_rad),
        )
        turn_cmd = max(-4.0, min(4.0, 5.0 * angle_err))

        return {
            striker_id: RobotIntent(
                vx_mps=vx,
                vy_mps=vy,
                angular_velocity_rad_s=turn_cmd,
                kick_speed_mps=0.0,
                dribbler=dribbler,
            )
        }
    STRIKER_AREA = (0.7, 3.5, -3.0, 3.0)  # Match your repo's Striker Area (x_min, x_max, y_min, y_max)
    PASSER_ID = 0
    INTERCEPTOR_ID = 0
    GOAL_LINE_X = 4.5          # Yellow goal line x-coordinate (matches FIELD_SCALE = 4.5)
    GOAL_HALF_WIDTH = 0.5      # Standard SSL goal half-width (1.0m wide goal)
    MAX_SHOT_SPEED_MPS = 5.0


class StrikerStrategy:
    """
    Fully rule-based striker:
    1. POSITION: moves to an open spot inside striker_area away from the interceptor.
    2. CATCH: intercepts and traps the ball once it enters striker_area, sidestepping an interceptor in front.
    3. SHOOT: aims at the open corner of the yellow goal away from the goalkeeper and fires.
    """

    def __init__(
        self,
        striker_area: tuple[float, float, float, float] = STRIKER_AREA,
        goal_x: float = GOAL_LINE_X,
        goal_half_width: float = GOAL_HALF_WIDTH,
        receive_x_offset_m: float = 0.85,
        max_move_speed_mps: float = 1.8,
        catch_dist_m: float = 0.16,
        shoot_aim_tol_rad: float = 0.08,
        shot_speed_mps: float = MAX_SHOT_SPEED_MPS,
        evade_radius_m: float = 0.85,
    ):
        self.striker_area = striker_area
        self.goal_x = goal_x
        self.goal_half_width = goal_half_width
        self.receive_x_offset_m = receive_x_offset_m
        self.max_move_speed_mps = max_move_speed_mps
        self.catch_dist_m = catch_dist_m
        self.shoot_aim_tol_rad = shoot_aim_tol_rad
        self.shot_speed_mps = shot_speed_mps
        self.evade_radius_m = evade_radius_m
        self.hold_steps = 0

    def reset(self, seed: int | None = None) -> None:
        self.hold_steps = 0

    def decide(self, state: WorldState, config: TeamConfig) -> Mapping[int, RobotIntent]:
        striker_id = config.controlled_robot_ids[0]
        striker = state.robots_blue.get(striker_id)
        if striker is None or state.ball is None:
            self.hold_steps = 0
            return {striker_id: RobotIntent()}

        ball_dist = math.hypot(state.ball.x_m - striker.x_m, state.ball.y_m - striker.y_m)
        has_ball = bool(striker.infrared) or (ball_dist <= self.catch_dist_m)

        if has_ball:
            return self.shoot_goal(state, striker, striker_id)

        self.hold_steps = 0
        if self._ball_in_catch_zone(state):
            return self.approach_ball(state, striker, striker_id)
        return self.position_for_pass(state, striker, striker_id)

    def _get_interceptor(self, state: WorldState):
        """Return interceptor (id 0 if present, otherwise closest non-keeper yellow robot)."""
        if not state.robots_yellow:
            return None
        if INTERCEPTOR_ID in state.robots_yellow:
            return state.robots_yellow[INTERCEPTOR_ID]
        # Fallback if IDs differ: pick yellow robot not sitting on the goal line
        candidates = [r for r in state.robots_yellow.values() if r.x_m < self.goal_x - 0.3]
        if candidates:
            return min(candidates, key=lambda r: abs(r.x_m))
        return next(iter(state.robots_yellow.values()))

    def _get_goalkeeper(self, state: WorldState):
        """Return the yellow robot closest to the yellow goal (the goalkeeper)."""
        if not state.robots_yellow:
            return None
        return max(state.robots_yellow.values(), key=lambda r: r.x_m)

    def _evade_interceptor_vel(
        self, state: WorldState, striker, target_x: float, target_y: float
    ) -> tuple[float, float]:
        """Keep a wide buffer away from the interceptor and sidestep to open space."""
        opp = self._get_interceptor(state)
        if opp is None:
            return 0.0, 0.0

        to_opp_x = opp.x_m - striker.x_m
        to_opp_y = opp.y_m - striker.y_m
        opp_dist = math.hypot(to_opp_x, to_opp_y)
        if opp_dist > self.evade_radius_m or opp_dist < 1e-5:
            return 0.0, 0.0

        # Sidestep up (+y) or down (-y) to get out from behind/in front of the interceptor
        x_min, x_max, y_min, y_max = self.striker_area
        margin = 0.22

        up_y = striker.y_m + 0.5
        down_y = striker.y_m - 0.5
        up_ok = (y_min + margin) <= up_y <= (y_max - margin)
        down_ok = (y_min + margin) <= down_y <= (y_max - margin)

        up_opp_dist = math.hypot(opp.x_m - striker.x_m, opp.y_m - up_y)
        down_opp_dist = math.hypot(opp.x_m - striker.x_m, opp.y_m - down_y)

        # Prefer moving toward the field center/open lane if both directions are valid
        if up_ok and (not down_ok or up_opp_dist >= down_opp_dist):
            lat_x, lat_y = 0.0, 1.0
        elif down_ok:
            lat_x, lat_y = 0.0, -1.0
        else:
            # Near top/bottom border: step inward in x away from interceptor
            lat_x = 1.0 if opp.x_m <= striker.x_m else -1.0
            lat_y = 0.0

        away_x, away_y = -to_opp_x / opp_dist, -to_opp_y / opp_dist
        blend_x = 0.65 * lat_x + 0.35 * away_x
        blend_y = 0.65 * lat_y + 0.35 * away_y
        norm = max(math.hypot(blend_x, blend_y), 1e-6)
        blend_x, blend_y = blend_x / norm, blend_y / norm

        urgency = (self.evade_radius_m - opp_dist) / self.evade_radius_m
        evade_speed = self.max_move_speed_mps * (0.55 + 0.45 * urgency)
        return evade_speed * blend_x, evade_speed * blend_y

    def _best_goal_target(self, state: WorldState, striker) -> tuple[float, float]:
        """Pick the y-coordinate on the goal line furthest from the goalkeeper."""
        keeper = self._get_goalkeeper(state)
        post_margin = 0.12
        y_low = -self.goal_half_width + post_margin
        y_high = self.goal_half_width - post_margin

        if keeper is None:
            return self.goal_x, 0.0

        num_samples = 11
        best_y = 0.0
        best_score = -math.inf

        for i in range(num_samples):
            frac = i / (num_samples - 1)
            cand_y = y_low + frac * (y_high - y_low)

            lane_dist, _, _, _ = PasserStrategy._point_to_segment_dist_and_proj(
                keeper.x_m,
                keeper.y_m,
                striker.x_m,
                striker.y_m,
                self.goal_x,
                cand_y,
            )
            keeper_spot_dist = math.hypot(keeper.x_m - self.goal_x, keeper.y_m - cand_y)
            score = 1.5 * lane_dist + 1.0 * keeper_spot_dist
            if score > best_score:
                best_score = score
                best_y = cand_y

        return self.goal_x, best_y

    def shoot_goal(
        self, state: WorldState, striker, striker_id: int
    ) -> Mapping[int, RobotIntent]:
        """Aim at the open side of the goal while controlling the ball, then shoot."""
        self.hold_steps += 1
        gx, gy = self._best_goal_target(state, striker)

        desired_angle = math.atan2(gy - striker.y_m, gx - striker.x_m)
        angle_err = math.atan2(
            math.sin(desired_angle - striker.heading_rad),
            math.cos(desired_angle - striker.heading_rad),
        )
        turn_cmd = max(-4.0, min(4.0, 5.5 * angle_err))

        # Slight sidestep if the interceptor rushes right in front while aiming
        ev_x, ev_y = self._evade_interceptor_vel(state, striker, gx, gy)
        vx = 0.5 * ev_x
        vy = 0.5 * ev_y

        x_min, x_max, y_min, y_max = self.striker_area
        margin = 0.08
        if striker.x_m < x_min + margin:
            vx = max(vx, 0.35)
        elif striker.x_m > x_max - margin:
            vx = min(vx, -0.35)
        if striker.y_m < y_min + margin:
            vy = max(vy, 0.35)
        elif striker.y_m > y_max - margin:
            vy = min(vy, -0.35)

        aligned = abs(angle_err) <= self.shoot_aim_tol_rad
        timed_out = self.hold_steps >= 45

        if aligned or timed_out:
            self.hold_steps = 0
            return {
                striker_id: RobotIntent(
                    vx_mps=0.0,
                    vy_mps=0.0,
                    angular_velocity_rad_s=0.0,
                    kick_speed_mps=self.shot_speed_mps,
                    dribbler=False,
                )
            }

        return {
            striker_id: RobotIntent(
                vx_mps=vx,
                vy_mps=vy,
                angular_velocity_rad_s=turn_cmd,
                kick_speed_mps=0.0,
                dribbler=True,
            )
        }

    def _ball_in_catch_zone(self, state: WorldState) -> bool:
        """True once the ball is inside the striker area (or entering it from a pass)."""
        ball = state.ball
        if ball is None:
            return False
        x_min, x_max, y_min, y_max = self.striker_area
        in_area = (x_min <= ball.x_m <= x_max) and (y_min <= ball.y_m <= y_max)
        entering_area = (ball.x_m >= x_min - 0.15) and (ball.vx_mps > 0.35)
        return in_area or entering_area

    def _best_receiving_spot(self, state: WorldState) -> tuple[float, float]:
        """Pick an open (x, y) inside striker_area with maximum clearance from the interceptor."""
        x_min, x_max, y_min, y_max = self.striker_area
        margin = 0.25
        target_x = max(x_min + margin, min(x_max - margin, x_min + self.receive_x_offset_m))

        passer = state.robots_blue.get(PASSER_ID)
        interceptor = self._get_interceptor(state)

        num_samples = 17
        best_y = 0.0
        best_score = -math.inf

        for i in range(num_samples):
            frac = i / (num_samples - 1)
            cand_y = (y_min + margin) + frac * ((y_max - margin) - (y_min + margin))

            opp_dist = (
                math.hypot(interceptor.x_m - target_x, interceptor.y_m - cand_y)
                if interceptor is not None
                else 3.0
            )

            if passer is not None and interceptor is not None:
                lane_dist, _, _, _ = PasserStrategy._point_to_segment_dist_and_proj(
                    interceptor.x_m,
                    interceptor.y_m,
                    passer.x_m,
                    passer.y_m,
                    target_x,
                    cand_y,
                )
            else:
                lane_dist = 3.0

            score = 1.5 * min(lane_dist, 2.0) + 1.0 * min(opp_dist, 2.5) - 0.08 * abs(cand_y)
            if score > best_score:
                best_score = score
                best_y = cand_y

        return target_x, best_y

    def position_for_pass(
        self, state: WorldState, striker, striker_id: int
    ) -> Mapping[int, RobotIntent]:
        """Move into the open receiving spot and face the passer."""
        tx, ty = self._best_receiving_spot(state)
        passer = state.robots_blue.get(PASSER_ID)
        face_x = passer.x_m if passer is not None else state.ball.x_m
        face_y = passer.y_m if passer is not None else state.ball.y_m

        return self._drive_and_face(
            striker=striker,
            striker_id=striker_id,
            target_x=tx,
            target_y=ty,
            face_x=face_x,
            face_y=face_y,
            dribbler=False,
        )

    def approach_ball(
        self, state: WorldState, striker, striker_id: int
    ) -> Mapping[int, RobotIntent]:
        """Intercept the ball's path inside the striker zone and trap it with the dribbler."""
        ball = state.ball
        b_speed = math.hypot(ball.vx_mps, ball.vy_mps)

        if b_speed > 0.25:
            ux, uy = ball.vx_mps / b_speed, ball.vy_mps / b_speed
            rx, ry = striker.x_m - ball.x_m, striker.y_m - ball.y_m
            proj = max(0.0, min(2.0, rx * ux + ry * uy))
            tx = ball.x_m + proj * ux
            ty = ball.y_m + proj * uy
        else:
            tx, ty = ball.x_m, ball.y_m

        x_min, x_max, y_min, y_max = self.striker_area
        margin = 0.08
        tx = max(x_min + margin, min(x_max - margin, tx))
        ty = max(y_min + margin, min(y_max - margin, ty))

        return self._drive_and_face(
            striker=striker,
            striker_id=striker_id,
            target_x=tx,
            target_y=ty,
            face_x=ball.x_m,
            face_y=ball.y_m,
            dribbler=True,
        )

    def _drive_and_face(
        self,
        striker,
        striker_id: int,
        target_x: float,
        target_y: float,
        face_x: float,
        face_y: float,
        dribbler: bool,
    ) -> Mapping[int, RobotIntent]:
        dx = target_x - striker.x_m
        dy = target_y - striker.y_m
        dist = math.hypot(dx, dy)

        if dist > 1e-4:
            speed = min(self.max_move_speed_mps, 2.8 * dist)
            vx = speed * (dx / dist)
            vy = speed * (dy / dist)
        else:
            vx, vy = 0.0, 0.0

        ev_x, ev_y = self._evade_interceptor_vel(state_hint := self._last_state, striker, target_x, target_y) if hasattr(self, "_last_state") and self._last_state is not None else (0.0, 0.0)
        vx += ev_x
        vy += ev_y

        # Clamp total speed to max_move_speed_mps
        total_speed = math.hypot(vx, vy)
        if total_speed > self.max_move_speed_mps:
            scale = self.max_move_speed_mps / total_speed
            vx *= scale
            vy *= scale

        x_min, x_max, y_min, y_max = self.striker_area
        margin = 0.06
        if striker.x_m < x_min + margin and vx < 0.0:
            vx = 0.35
        elif striker.x_m > x_max - margin and vx > 0.0:
            vx = -0.35
        if striker.y_m < y_min + margin and vy < 0.0:
            vy = 0.35
        elif striker.y_m > y_max - margin and vy > 0.0:
            vy = -0.35

        desired_angle = math.atan2(face_y - striker.y_m, face_x - striker.x_m)
        angle_err = math.atan2(
            math.sin(desired_angle - striker.heading_rad),
            math.cos(desired_angle - striker.heading_rad),
        )
        turn_cmd = max(-4.0, min(4.0, 5.0 * angle_err))

        return {
            striker_id: RobotIntent(
                vx_mps=vx,
                vy_mps=vy,
                angular_velocity_rad_s=turn_cmd,
                kick_speed_mps=0.0,
                dribbler=dribbler,
            )
        }
