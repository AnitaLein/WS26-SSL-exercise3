import math
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

from stable_baselines3 import SAC

from ssl_strategy_api import RobotIntent, TeamConfig, WorldState
from ssl_strategy_api.strategies.passing_features import build_obs, passer_intent

# Put your team name here. It is shown at the top of the evaluation window.
TEAM_NAME = "Gradient Defenders"
MODEL_PATH = Path(__file__).parents[0] / "sac_with_interceptor9.zip"

STRIKER_AREA = (1.5, 3.5, -3.0, 3.0)  # Match your repo's Striker Area (x_min, x_max, y_min, y_max)
PASSER_AREA = (-3.5, -1.5, -3.0, 3.0)
PASSER_ID = 0
INTERCEPTOR_ID = 1
GOAL_LINE_X = 4.5          # Yellow goal line x-coordinate (matches FIELD_SCALE = 4.5)
GOAL_HALF_WIDTH = 0.5      # Standard SSL goal half-width (1.0m wide goal)
MAX_SHOT_SPEED_MPS = 5.0


def _point_to_segment_dist_and_proj(
    px: float, py: float, ax: float, ay: float, bx: float, by: float
) -> tuple[float, float, float, float]:
    """Return (distance, closest_x, closest_y, t_clamped) from point P to segment AB."""
    abx = bx - ax
    aby = by - ay
    ab_len_sq = abx * abx + aby * aby
    if ab_len_sq <= 1e-12:
        dist = math.hypot(px - ax, py - ay)
        return dist, ax, ay, 0.0

    t = ((px - ax) * abx + (py - ay) * aby) / ab_len_sq
    t_clamped = max(0.0, min(1.0, t))
    cx = ax + t_clamped * abx
    cy = ay + t_clamped * aby
    dist = math.hypot(px - cx, py - cy)
    return dist, cx, cy, t_clamped

FIELD_HALF_LENGTH = GOAL_LINE_X  # 4.5 m
FIELD_HALF_WIDTH = 3.0            # 3.0 m (matches STRIKER_AREA y bounds)


def _clip_vel_to_passer_area(
    x: float,
    y: float,
    vx: float,
    vy: float,
    area: tuple[float, float, float, float] = PASSER_AREA,
    recovery_speed: float = 0.35,
) -> tuple[float, float]:
    """Keep (vx, vy) inside PASSER_AREA and steer back inside if already past a bound."""
    x_min, x_max, y_min, y_max = area

    if x < x_min:
        vx = max(vx, recovery_speed)
    elif x <= x_min and vx < 0.0:
        vx = 0.0
    elif x > x_max:
        vx = min(vx, -recovery_speed)
    elif x >= x_max and vx > 0.0:
        vx = 0.0

    if y < y_min:
        vy = max(vy, recovery_speed)
    elif y <= y_min  and vy < 0.0:
        vy = 0.0
    elif y > y_max:
        vy = min(vy, -recovery_speed)
    elif y >= y_max and vy > 0.0:
        vy = 0.0

    return vx, vy
def _is_in_box(x: float, y: float, area: tuple[float, float, float, float]) -> bool:
    x_min, x_max, y_min, y_max = area
    return (x_min <= x <= x_max) and (y_min <= y <= y_max)


def _clamp_to_box(
    x: float, y: float, area: tuple[float, float, float, float], margin: float = 0.0
) -> tuple[float, float]:
    x_min, x_max, y_min, y_max = area
    cx = max(x_min + margin, min(x_max - margin, x))
    cy = max(y_min + margin, min(y_max - margin, y))
    return cx, cy

@dataclass
class Coordinator:
    phase: str = "APPROACH"
    prev_prediction = None
    model = SAC.load(MODEL_PATH)
    prev_obs = None
    pass_steps = 0

    def reset(self) -> None:
        self.phase = "APPROACH"
        self.prev_obs = None
        self.prev_prediction = None
        self.pass_steps = 0

    def predict(self, obs):
        if self.prev_obs is not None and (obs == self.prev_obs).all():
            return self.prev_prediction
        self.prev_obs = obs
        self.prev_prediction = self.model.predict(obs, deterministic=True)
        return self.prev_prediction


coordinator = Coordinator()


class PasserStrategy:
    """
    Control blue robot 0 and pass to blue robot 1.

    The strategy is divided into 3 phases:
    - APPROACH: rule-based
    - PASS: combined SAC model for passer and striker
    - SHOOT: handled by striker
    """

    def reset(self, seed=None) -> None:
        coordinator.reset()

    def decide(self, state: WorldState, config: TeamConfig) -> Mapping[int, RobotIntent]:
        passer_id = config.controlled_robot_ids[0]
        passer = state.robots_blue.get(passer_id)

        if passer is None or state.ball is None:
            coordinator.reset()
            return self.idle(config)

        distance = math.hypot(
            state.ball.x_m - passer.x_m,
            state.ball.y_m - passer.y_m,
        )

        has_ball = bool(passer.infrared)

        # If we are passing but have lost the ball, approach it again.
        if coordinator.phase == "PASS" and not has_ball and distance > 0.28:
            print("Lost possession -> returning to APPROACH")
            coordinator.reset()

        print(
            f"Phase: {coordinator.phase}, "
            f"Distance: {distance:.3f}, "
            f"Infrared: {has_ball}"
        )

        if coordinator.phase == "APPROACH":
            return self.approach(state, config)

        if coordinator.phase == "PASS":
            return self.passing(state, config)

        return self.idle(config)

    def step(self, state, config):
        robot_id = config.controlled_robot_ids[0]
        robot = state.robots_blue.get(robot_id)

        if robot is None or state.ball is None:
            self.reset()
            return self.idle(config)

        distance = math.hypot(
            state.ball.x_m - robot.x_m,
            state.ball.y_m - robot.y_m,
        )

        # Only switch to positioning when the robot actually catches the ball.
        has_ball = bool(robot.infrared)

        if self.phase == "POSITION_SAC":
            # Return to approach if possession is lost.
            if not has_ball and distance > 0.28:
                self.phase = "APPROACH"
                self.hold_steps = 0
                self.settled_steps = 0
                self.previous_velocity = None
                return self.approach(state, robot, robot_id, False)

            return self.position_and_kick(state, robot, robot_id)

        return self.approach(state, robot, robot_id, has_ball)

    def approach(self, state: WorldState, config: TeamConfig) -> Mapping[int, RobotIntent]:
        passer_id = config.controlled_robot_ids[0]
        passer = state.robots_blue.get(passer_id)
        ball = state.ball
        if passer is None or ball is None:
            return {passer_id: RobotIntent()}

        if passer.infrared:
            coordinator.phase ="PASS"
            return self.passing(state, config)

        # Only chase the ball if it is inside PASSER_AREA; otherwise hold/reposition inside PASSER_AREA
        if _is_in_box(ball.x_m, ball.y_m, PASSER_AREA):
            goal_x, goal_y = ball.x_m, ball.y_m
        else:
            # Stay inside PASSER_AREA aligned roughly with ball's y (clamped)
            goal_x, goal_y = _clamp_to_box(
                (PASSER_AREA[0] + PASSER_AREA[1]) * 0.5,
                ball.y_m,
                PASSER_AREA,
                margin=0.25,
            )

        dx = goal_x - passer.x_m
        dy = goal_y - passer.y_m
        distance = math.hypot(dx, dy)

        face_x = ball.x_m if _is_in_box(ball.x_m, ball.y_m, PASSER_AREA) else PASSER_AREA[1]
        face_y = ball.y_m if _is_in_box(ball.x_m, ball.y_m, PASSER_AREA) else passer.y_m
        target_angle = math.atan2(face_y - passer.y_m, face_x - passer.x_m)
        angle_error = math.atan2(
            math.sin(target_angle - passer.heading_rad),
            math.cos(target_angle - passer.heading_rad),
        )

        speed_approach = 0.0 if distance < 0.08 else min(2.0, max(0.3, 4.0 * distance))
        if distance > 1e-6 and speed_approach > 0.0:
            vx = speed_approach * dx / distance
            vy = speed_approach * dy / distance
        else:
            vx, vy = 0.0, 0.0

        vx, vy = _clip_vel_to_passer_area(passer.x_m, passer.y_m, vx, vy, PASSER_AREA)
        ball_dist = math.hypot(ball.x_m - passer.x_m, ball.y_m - passer.y_m)

        return {
            passer_id: RobotIntent(
                vx_mps=vx,
                vy_mps=vy,
                angular_velocity_rad_s=max(-3.0, min(3.0, 4.0 * angle_error)),
                dribbler=_is_in_box(ball.x_m, ball.y_m, PASSER_AREA) and ball_dist < 0.35,
            )
        }

    def idle(self, config: TeamConfig) -> Mapping[int, RobotIntent]:
        passer_id = config.controlled_robot_ids[0]
        return {passer_id: RobotIntent()}

    def passing(self, state: WorldState, config: TeamConfig) -> Mapping[int, RobotIntent]:
        passer_id = config.controlled_robot_ids[0]
        passer = state.robots_blue.get(passer_id)
        ball = state.ball
        interceptor = (
            state.robots_yellow.get(0)
            if 0 in state.robots_yellow
            else next(iter(state.robots_yellow.values()), None)
        )

        if passer is None or ball is None:
            return {passer_id: RobotIntent()}

        coordinator.pass_steps += 1
        ball_dist = math.hypot(ball.x_m - passer.x_m, ball.y_m - passer.y_m)

        # Return to APPROACH if possession is lost while the ball is still inside PASSER_AREA
        if not passer.infrared and ball_dist > 0.35 and _is_in_box(ball.x_m, ball.y_m, PASSER_AREA):
            coordinator.phase = "APPROACH"
            return self.approach(state, config)

        obs = build_obs(state)
        action, _ = coordinator.predict(obs)
        raw = passer_intent(action)[passer_id]

        vx, vy = _clip_vel_to_passer_area(
            passer.x_m, passer.y_m, raw.vx_mps, raw.vy_mps, PASSER_AREA
        )
        turn_cmd = raw.angular_velocity_rad_s
        kick_speed = raw.kick_speed_mps
        dribbler = raw.dribbler

        # Gate 1: Hold & dribble for the first 12 PASS steps so it doesn't fire immediately
        if coordinator.pass_steps < 12 and ball_dist < 0.35:
            kick_speed = 0.0
            dribbler = True

        # Gate 2: Block kick if holding the ball and the interceptor is directly in front
        if passer.infrared and kick_speed > 0.0 and interceptor is not None:
            fwd_x = math.cos(passer.heading_rad)
            fwd_y = math.sin(passer.heading_rad)
            dx_i = interceptor.x_m - passer.x_m
            dy_i = interceptor.y_m - passer.y_m
            dist_i = math.hypot(dx_i, dy_i)
            if dist_i > 1e-6:
                along_fwd = (dx_i * fwd_x + dy_i * fwd_y) / dist_i
                if dist_i < 0.65 and along_fwd > 0.75:
                    kick_speed = 0.0
                    dribbler = True
                    turn_cmd = max(-3.0, min(3.0, turn_cmd + 1.5))

        return {
            passer_id: RobotIntent(
                vx_mps=vx,
                vy_mps=vy,
                angular_velocity_rad_s=turn_cmd,
                dribbler=dribbler,
                kick_speed_mps=kick_speed,
            )
        }




class StrikerStrategy:
    """
    Rule-based striker:
    1. POSITION: moves to an open spot inside striker_area away from the interceptor.
    2. CATCH: intercepts the ball using time-to-intercept inside striker_area and traps it with the dribbler.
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
        dt: float = 0.05,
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
        self.dt = dt
        self.hold_steps = 0
        self._last_state: WorldState | None = None

    def reset(self, seed: int | None = None) -> None:
        self.hold_steps = 0
        self._last_state = None

    def decide(self, state: WorldState, config: TeamConfig) -> Mapping[int, RobotIntent]:
        self._last_state = state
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
        """Return interceptor by INTERCEPTOR_ID if present, otherwise closest non-keeper yellow robot."""
        if not state.robots_yellow:
            return None
        if INTERCEPTOR_ID in state.robots_yellow:
            return state.robots_yellow[INTERCEPTOR_ID]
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
        self, state: WorldState, striker, target_x: float = 0.0, target_y: float = 0.0
    ) -> tuple[float, float]:
        """Quickly break away laterally and radially from a nearby interceptor."""
        opp = self._get_interceptor(state)
        if opp is None:
            return 0.0, 0.0

        to_opp_x = opp.x_m - striker.x_m
        to_opp_y = opp.y_m - striker.y_m
        opp_dist = math.hypot(to_opp_x, to_opp_y)

        effective_radius = max(self.evade_radius_m, 1.25)
        if opp_dist > effective_radius or opp_dist < 1e-5:
            return 0.0, 0.0

        x_min, x_max, y_min, y_max = self.striker_area
        margin = 0.20

        # Evaluate both up and down sidesteps, picking whichever has more room and more clearance from opp
        best_lat_x, best_lat_y = 0.0, 0.0
        best_lat_score = -math.inf

        for step_y in (0.75, -0.75):
            cand_y = striker.y_m + step_y
            in_y = (y_min + margin) <= cand_y <= (y_max - margin)
            d_opp = math.hypot(opp.x_m - striker.x_m, opp.y_m - cand_y)
            bound_penalty = 0.0 if in_y else -2.0
            score = d_opp + bound_penalty
            if score > best_lat_score:
                best_lat_score = score
                best_lat_x = 0.0
                best_lat_y = 1.0 if step_y > 0 else -1.0

        if best_lat_y == 0.0:
            best_lat_x = 1.0 if opp.x_m <= striker.x_m else -1.0

        away_x = -to_opp_x / opp_dist
        away_y = -to_opp_y / opp_dist

        # Favor lateral escape so the striker clears the interceptor's lane quickly
        blend_x = 0.75 * best_lat_x + 0.25 * away_x
        blend_y = 0.75 * best_lat_y + 0.25 * away_y
        norm = max(math.hypot(blend_x, blend_y), 1e-6)
        blend_x, blend_y = blend_x / norm, blend_y / norm

        urgency = min(1.0, max(0.0, (effective_radius - opp_dist) / effective_radius))
        # Ramp up to full max_move_speed_mps when the interceptor is right on top of the striker
        evade_speed = self.max_move_speed_mps * (0.70 + 0.30 * (urgency ** 0.7))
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

            lane_dist, _, _, _ = _point_to_segment_dist_and_proj(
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
    def _is_ball_kicked_toward_striker(self, state: WorldState, striker) -> bool:
        """True as soon as the ball is kicked with meaningful speed toward the striker/right side."""
        ball = state.ball
        if ball is None:
            return False

        b_speed = math.hypot(ball.vx_mps, ball.vy_mps)
        if b_speed < 0.65:
            return False

        # Ball moving forward toward striker's zone (x >= 0.7)
        if ball.vx_mps > 0.25 and ball.x_m >= -3.5:
            # Estimate where ball will be when reaching striker_area x_min (0.7)
            x_min, _, y_min, y_max = self.striker_area
            if ball.x_m < x_min:
                dt_to_zone = (x_min - ball.x_m) / max(ball.vx_mps, 0.25)
                if dt_to_zone <= 2.2:
                    y_at_entry = ball.y_m + ball.vy_mps * dt_to_zone
                    if (y_min - 0.6) <= y_at_entry <= (y_max + 0.6):
                        return True
            else:
                return True

        return False


    def _compute_intercept_point(self, state: WorldState, striker) -> tuple[float, float]:
        """
        Find the earliest reachable point along the ball's trajectory inside striker_area.
        Falls back to the closest point on the ball's ray if the ball is already passing by.
        """
        ball = state.ball
        x_min, x_max, y_min, y_max = self.striker_area
        margin = 0.08
        bx, by = ball.x_m, ball.y_m
        bvx, bvy = ball.vx_mps, ball.vy_mps
        b_speed = math.hypot(bvx, bvy)

        if b_speed <= 0.20:
            return (
                max(x_min + margin, min(x_max - margin, bx)),
                max(y_min + margin, min(y_max - margin, by)),
            )

        # Effective speed accounts for minor reaction/acceleration lag
        eff_speed = max(0.5, 0.9 * self.max_move_speed_mps)
        best_pt: tuple[float, float] | None = None

        # Search forward in small time steps to find earliest intercept inside striker_area
        for k in range(1, 31):
            t = k * self.dt
            px = bx + bvx * t
            py = by + bvy * t

            if not ((x_min + margin) <= px <= (x_max - margin) and (y_min + margin) <= py <= (y_max - margin)):
                if px > x_max - margin and bvx > 0.0:
                    break
                continue

            robot_dist = math.hypot(px - striker.x_m, py - striker.y_m)
            if robot_dist <= eff_speed * t + 0.04:
                best_pt = (px, py)
                break

        if best_pt is not None:
            return best_pt

        # Fallback: closest point on the ball's forward ray clamped to striker_area
        ux, uy = bvx / b_speed, bvy / b_speed
        proj = max(0.0, min(2.5, (striker.x_m - bx) * ux + (striker.y_m - by) * uy))
        tx = max(x_min + margin, min(x_max - margin, bx + proj * ux))
        ty = max(y_min + margin, min(y_max - margin, by + proj * uy))
        return tx, ty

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
                lane_dist, _, _, _ = _point_to_segment_dist_and_proj(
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
            evade=True,
        )

    def _clip_vel_to_area(
        self,
        x: float,
        y: float,
        vx: float,
        vy: float,
        area: tuple[float, float, float, float],
        stop_margin: float = 0.12,
        recovery_speed: float = 0.65,
    ) -> tuple[float, float]:
        """Keep the striker inside `area` and steer back inside if past a bound."""
        x_min, x_max, y_min, y_max = area

        if x < x_min:
            vx = max(vx, recovery_speed)
        elif x <= x_min + stop_margin and vx < 0.0:
            vx = 0.0
        elif x > x_max:
            vx = min(vx, -recovery_speed)
        elif x >= x_max - stop_margin and vx > 0.0:
            vx = 0.0

        if y < y_min:
            vy = max(vy, recovery_speed)
        elif y <= y_min + stop_margin and vy < 0.0:
            vy = 0.0
        elif y > y_max:
            vy = min(vy, -recovery_speed)
        elif y >= y_max - stop_margin and vy > 0.0:
            vy = 0.0

        return vx, vy

    def _ball_in_catch_zone(self, state: WorldState, striker=None) -> bool:
        """Chase/catch when the ball is in/near STRIKER_AREA or kicked toward it."""
        ball = state.ball
        if ball is None:
            return False

        x_min, x_max, y_min, y_max = self.striker_area
        b_speed = math.hypot(ball.vx_mps, ball.vy_mps)

        in_or_near_area = (x_min - 0.40 <= ball.x_m <= x_max + 0.20) and (
            y_min <= ball.y_m <= y_max
        )
        kicked_forward = (b_speed > 0.45) and (ball.vx_mps > 0.20) and (ball.x_m >= -1.5)
        close_to_striker = (
            striker is not None
            and math.hypot(ball.x_m - striker.x_m, ball.y_m - striker.y_m) < 1.40
        )

        return in_or_near_area or kicked_forward or close_to_striker

    def approach_ball(
        self, state: WorldState, striker, striker_id: int
    ) -> Mapping[int, RobotIntent]:
        """Move briskly to intercept the ball inside STRIKER_AREA and trap it."""
        ball = state.ball
        if ball is None:
            return {striker_id: RobotIntent()}

        x_min, x_max, y_min, y_max = self.striker_area
        target_margin = 0.14

        ball_dist = math.hypot(ball.x_m - striker.x_m, ball.y_m - striker.y_m)
        b_speed = math.hypot(ball.vx_mps, ball.vy_mps)
        kicked_live = b_speed > 0.45 and ball.vx_mps > 0.15

        if kicked_live:
            if ball.x_m < x_min + target_margin:
                t_entry = (x_min + target_margin - ball.x_m) / max(ball.vx_mps, 0.15)
                lookahead_s = min(0.65, max(0.0, t_entry))
            else:
                lookahead_s = min(0.15, ball_dist / max(b_speed, 1.2))

            raw_gx = ball.x_m + ball.vx_mps * lookahead_s
            raw_gy = ball.y_m + ball.vy_mps * lookahead_s
        else:
            raw_gx, raw_gy = ball.x_m, ball.y_m

        goal_x = max(x_min + target_margin, min(x_max - target_margin, raw_gx))
        goal_y = max(y_min + target_margin, min(y_max - target_margin, raw_gy))

        dx = goal_x - striker.x_m
        dy = goal_y - striker.y_m
        distance = math.hypot(dx, dy)

        if distance < 0.03:
            vx, vy = 0.0, 0.0
        else:
            min_speed = 1.25 if kicked_live else 0.70
            gain = 7.5 if kicked_live else 5.0
            speed_approach = min(self.max_move_speed_mps, max(min_speed, gain * distance))
            vx = speed_approach * (dx / distance)
            vy = speed_approach * (dy / distance)

        vx, vy = self._clip_vel_to_area(striker.x_m, striker.y_m, vx, vy, self.striker_area)

        lead_s = 0.0 if ball_dist < 0.30 else 0.05
        face_x = ball.x_m + ball.vx_mps * lead_s
        face_y = ball.y_m + ball.vy_mps * lead_s
        target_angle = math.atan2(face_y - striker.y_m, face_x - striker.x_m)
        angle_error = math.atan2(
            math.sin(target_angle - striker.heading_rad),
            math.cos(target_angle - striker.heading_rad),
        )

        return {
            striker_id: RobotIntent(
                vx_mps=vx,
                vy_mps=vy,
                angular_velocity_rad_s=max(-4.5, min(4.5, 5.5 * angle_error)),
                kick_speed_mps=0.0,
                dribbler=True,
            )
        }

    def _drive_and_face(
        self,
        striker,
        striker_id: int,
        target_x: float,
        target_y: float,
        face_x: float,
        face_y: float,
        dribbler: bool,
        evade: bool = True,
    ) -> Mapping[int, RobotIntent]:
        dx = target_x - striker.x_m
        dy = target_y - striker.y_m
        dist = math.hypot(dx, dy)

        if dist > 1e-4:
            # Push full max_move_speed_mps when chasing a live ball; ease in when positioning
            gain = 6.0 if not evade else 2.8
            speed = min(self.max_move_speed_mps, gain * dist)
            vx = speed * (dx / dist)
            vy = speed * (dy / dist)
        else:
            vx, vy = 0.0, 0.0

        if evade and self._last_state is not None:
            ev_x, ev_y = self._evade_interceptor_vel(self._last_state, striker, target_x, target_y)
            vx += ev_x
            vy += ev_y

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
        turn_cmd = max(-6.0, min(6.0, 7.0 * angle_err))

        return {
            striker_id: RobotIntent(
                vx_mps=vx,
                vy_mps=vy,
                angular_velocity_rad_s=turn_cmd,
                kick_speed_mps=0.0,
                dribbler=dribbler,
            )
        }