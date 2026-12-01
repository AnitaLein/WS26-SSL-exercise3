from dataclasses import dataclass
import math
from typing import Mapping

from ssl_strategy_api import RobotIntent, TeamConfig, WorldState

TEAM_NAME = "Gradient Defenders"
PASSER_ID = 0
STRIKER_ID = 1

PASSER_AREA_LEFT = -3.5
PASSER_AREA_RIGHT = -1.5

STRIKER_AREA_LEFT = 1.5
STRIKER_AREA_RIGHT = 3.5

PASSER_AREA = (PASSER_AREA_LEFT, PASSER_AREA_RIGHT, -3.0, 3.0)
STRIKER_AREA = (STRIKER_AREA_LEFT, STRIKER_AREA_RIGHT, -3.0, 3.0)

FIELD_HALF_WIDTH = 3.0

MAX_MOVE_SPEED = 5.0
MAX_TURN_SPEED = 3.8
MAX_PASS_ANGLE = 0.48
TARGET_Y_MARGIN = 1.05
POS_Y_MARGIN = 0.90
MIN_PASS_SPEED = 3.8
MAX_PASS_SPEED = 4.6
INTERCEPTOR_MIN_X = -1.5
INTERCEPTOR_MAX_X = 1.5

MIN_ALIGNED_STEPS = 6 # must be at least 6 to avoid shooting while still turning
MIN_HOLD_STEPS_AIMED = 35 #onces aimed and after holding the ball for this many steps, shoot even if not aligned with striker
MIN_HOLD_STEPS_FORCED = 50 #doesnt wait for alignment, just shoots after this many steps of holding the ball

MAX_STRIKER_SPEED = 5.0
MAX_STRIKER_TURN = 7.5
GOAL_X = 4.5
GOAL_HALF_WIDTH = 0.45
STRIKER_KICK_SPEED = 5.0
STRIKER_AIM_TOL = 0.10
STRIKER_AIM_STEPS = 4


@dataclass
class ExecState:
    phase: str = "APPROACH"  # "APPROACH" -> get ball, "PASS" -> reposition, aim & kick
    aligned_steps: int = 0
    hold_steps: int = 0
    prev_ball: tuple[float, float] | None = None

    def reset(self) -> None:
        self.phase = "APPROACH"
        self.aligned_steps = 0
        self.hold_steps = 0
        self.prev_ball = None


def clamp(val: float, low: float, high: float) -> float:
    return max(low, min(high, val))


def wrap_angle(rad: float) -> float:
    return math.atan2(math.sin(rad), math.cos(rad))


def seg_dist(
    px: float, py: float, ax: float, ay: float, bx: float, by: float
) -> float:
    """Closest distance from point P to line segment AB."""
    abx, aby = bx - ax, by - ay
    ab_sq = abx * abx + aby * aby
    if ab_sq <= 1e-12:
        return math.hypot(px - ax, py - ay)
    t = clamp(((px - ax) * abx + (py - ay) * aby) / ab_sq, 0.0, 1.0)
    return math.hypot(px - (ax + t * abx), py - (ay + t * aby))


def guard_area(
    x: float,
    y: float,
    vx: float,
    vy: float,
    area: tuple[float, float, float, float],
    margin: float = 0.25,
    push: float = 1.2,
) -> tuple[float, float]:
    """Keep (x, y) inside `area` using a single inner margin and a recovery push if outside."""
    x0, x1, y0, y1 = area

    if x < x0:
        vx = max(vx, push)
    elif x < x0 + margin and vx < 0.0:
        vx = 0.0

    if x > x1:
        vx = min(vx, -push)
    elif x > x1 - margin and vx > 0.0:
        vx = 0.0

    if y < y0:
        vy = max(vy, push)
    elif y < y0 + margin and vy < 0.0:
        vy = 0.0

    if y > y1:
        vy = min(vy, -push)
    elif y > y1 - margin and vy > 0.0:
        vy = 0.0

    return vx, vy


class PasserStrategy:
    """Aims opposite the interceptor relative to striker, repositions, scales pass speed, and kicks."""

    def __init__(
        self,
        passer_area: tuple[float, float, float, float] = PASSER_AREA,
        striker_area: tuple[float, float, float, float] = STRIKER_AREA,
        min_pass_speed: float = MIN_PASS_SPEED,
        max_pass_speed: float = MAX_PASS_SPEED,
    ):
        self.passer_area = passer_area
        self.striker_area = striker_area
        self.min_pass_speed = min_pass_speed
        self.max_pass_speed = max_pass_speed
        self.state = ExecState()

    def reset(self, seed=None) -> None:
        self.state.reset()

    def _compute_pass_speed(
        self, state: WorldState, passer, tx: float, ty: float
    ) -> float:
        """Scale pass kick speed based on the striker's distance to target (tx, ty)."""
        striker = state.robots_blue.get(STRIKER_ID)
        target = striker if striker is not None else passer
        striker_to_target_dist = math.hypot(tx - target.x_m, ty - target.y_m)

        near_dist = 0.6
        far_dist = 2.8
        if striker_to_target_dist <= near_dist:
            return self.max_pass_speed
        if striker_to_target_dist >= far_dist:
            return self.min_pass_speed

        frac = (striker_to_target_dist - near_dist) / (far_dist - near_dist)
        return self.min_pass_speed + frac * (self.max_pass_speed - self.min_pass_speed)

    def _kick_reaches_striker_area(
        self,
        passer,
        kick_speed_mps: float,
        heading_rad: float,
        tx: float | None = None,
        y_margin: float = 0.85,
    ) -> bool:
        """Return True if a kick stays clear of edges and reaches deep into striker_area."""
        if kick_speed_mps <= 0.0:
            return False

        vx = kick_speed_mps * math.cos(heading_rad)
        vy = kick_speed_mps * math.sin(heading_rad)
        if vx <= 0.20:
            return False

        sx0, sx1, sy0, sy1 = self.striker_area
        if passer.x_m >= sx0:
            return False

        end_x = tx if tx is not None else (sx1 - 0.30)
        # Check if the kick reaches the striker area within a reasonable time frame
        t_to_end = (end_x - passer.x_m) / vx
        if t_to_end <= 0.0 or t_to_end > 2.5:
            return False

        num_checks = 25
        for i in range(1, num_checks + 1):
            t = t_to_end * (i / num_checks)
            px = passer.x_m + vx * t
            py = passer.y_m + vy * t

            if abs(py) >= FIELD_HALF_WIDTH - 0.55:
                return False

            if (
                INTERCEPTOR_MIN_X <= px <= INTERCEPTOR_MAX_X
                and abs(py) >= FIELD_HALF_WIDTH - 0.65
            ):
                return False

            if px >= sx0 and not (
                (sy0 + y_margin * 0.75) <= py <= (sy1 - y_margin * 0.75)
            ):
                return False

        y_at_entry = passer.y_m + vy * ((sx0 - passer.x_m) / vx)
        y_at_back = passer.y_m + vy * t_to_end
        return (sy0 + y_margin) <= y_at_entry <= (sy1 - y_margin) and (
            sy0 + y_margin * 0.75
        ) <= y_at_back <= (sy1 - y_margin * 0.75)

    def _pick_target(self, state: WorldState) -> tuple[float, float, bool]:
        """Pick a target in striker_area on the opposite y-side of the interceptor relative to striker."""
        sx0, sx1, sy0, sy1 = self.striker_area
        tx = clamp(sx0 + 0.85, sx0 + 0.50, sx1 - 0.45)
        min_ty = sy0 + TARGET_Y_MARGIN
        max_ty = sy1 - TARGET_Y_MARGIN

        striker = state.robots_blue.get(STRIKER_ID)
        ball = state.ball
        interceptor = state.robots_yellow.get(1)

        if interceptor is not None and striker is not None:
            # Interceptor below striker -> shoot above (+y); interceptor above -> shoot below (-y)
            ty = max_ty if interceptor.y_m < striker.y_m else min_ty
        elif interceptor is not None:
            ty = min_ty if interceptor.y_m >= 0.0 else max_ty
        else:
            ty = striker.y_m if striker is not None else 0.0

        ty = clamp(ty, min_ty, max_ty)

        start_x = (
            ball.x_m
            if ball is not None
            else 0.5 * (self.passer_area[0] + self.passer_area[1])
        )
        start_y = ball.y_m if ball is not None else ty
        #check how close the interceptor is to the line from passer to target
        clearance = (
            seg_dist(interceptor.x_m, interceptor.y_m, start_x, start_y, tx, ty)
            if interceptor is not None
            else 3.0
        )
        return tx, ty, clearance >= 0.50

    def decide(self, state: WorldState, config: TeamConfig) -> Mapping[int, RobotIntent]:
        pid = config.controlled_robot_ids[0]
        passer = state.robots_blue.get(pid)
        ball = state.ball
        if passer is None or ball is None:
            self.reset()
            return {pid: RobotIntent()}

        if self.state.prev_ball is not None:
            if (
                math.hypot(
                    ball.x_m - self.state.prev_ball[0],
                    ball.y_m - self.state.prev_ball[1],
                )
                > 0.7
            ):
                self.state.reset()
        self.state.prev_ball = (ball.x_m, ball.y_m)

        has_ball = bool(passer.infrared)
        ball_dist = math.hypot(ball.x_m - passer.x_m, ball.y_m - passer.y_m)

        if self.state.phase == "PASS" and not has_ball and ball_dist > 0.30:
            self.state.phase = "APPROACH"
            self.state.aligned_steps = 0
            self.state.hold_steps = 0
        elif self.state.phase == "APPROACH" and has_ball:
            self.state.phase = "PASS"
            self.state.aligned_steps = 0
            self.state.hold_steps = 0

        # --- 1. APPROACH ---
        if self.state.phase == "APPROACH":
            px0, px1, py0, py1 = self.passer_area
            in_area = (px0 <= ball.x_m <= px1) and (py0 <= ball.y_m <= py1)
            gx = clamp(ball.x_m, px0, px1) if in_area else 0.5 * (px0 + px1)
            gy = clamp(ball.y_m, py0, py1)

            dx, dy = gx - passer.x_m, gy - passer.y_m
            dist = math.hypot(dx, dy)
            spd = 0.0 if dist < 0.05 else clamp(3.8 * dist, 0.35, MAX_MOVE_SPEED)
            vx, vy = (spd * dx / dist, spd * dy / dist) if dist >= 0.05 else (0.0, 0.0)
            vx, vy = guard_area(passer.x_m, passer.y_m, vx, vy, self.passer_area)

            turn = clamp(
                4.5
                * wrap_angle(
                    math.atan2(ball.y_m - passer.y_m, ball.x_m - passer.x_m)
                    - passer.heading_rad
                ),
                -MAX_TURN_SPEED,
                MAX_TURN_SPEED,
            )
            return {
                pid: RobotIntent(
                    vx_mps=vx,
                    vy_mps=vy,
                    angular_velocity_rad_s=turn,
                    dribbler=True,
                    kick_speed_mps=0.0,
                )
            }

        # --- 2. PASS ---
        self.state.hold_steps += 1
        tx, ty, lane_safe = self._pick_target(state)

        px0, px1, py0, py1 = self.passer_area
        target_y = clamp(ty, py0 + POS_Y_MARGIN, py1 - POS_Y_MARGIN)
        target_x = clamp(px1 - 0.20, px0 + 0.35, px1 - 0.14)

        dx = target_x - passer.x_m
        dy = target_y - passer.y_m
        raw_angle = math.atan2(ty - passer.y_m, max(0.2, tx - passer.x_m))
        low_angle = abs(raw_angle) <= MAX_PASS_ANGLE

        vx = clamp(2.6 * dx, -1.0, 2.0) if abs(dx) > 0.04 else 0.0
        vy = clamp(3.0 * dy, -1.5, 1.5) if abs(dy) > 0.05 else 0.0

        aim_angle = math.atan2(ty - passer.y_m, tx - passer.x_m)
        aim_err = wrap_angle(aim_angle - passer.heading_rad)
        # 1) Translate continuously toward (target_x, target_y) without waiting on heading
        dist_to_pos = math.hypot(dx, dy)
        if dist_to_pos < 0.05:
            vx, vy = 0.0, 0.0
        else:
            move_spd = clamp(3.2 * dist_to_pos, 0.25, MAX_MOVE_SPEED * 0.65)
            # Gently ease translation only right before pulling the trigger so the ball isn't yanked off-line
            if abs(aim_err) < 0.14 and lane_safe:
                move_spd *= 0.35
            vx = move_spd * dx / dist_to_pos
            vy = move_spd * dy / dist_to_pos

        vx, vy = guard_area(passer.x_m, passer.y_m, vx, vy, self.passer_area)
        turn = clamp(5.5 * aim_err, -MAX_TURN_SPEED, MAX_TURN_SPEED)

        if low_angle and abs(aim_err) < 0.20:
            vx *= 0.25
            vy *= 0.25

        vx, vy = guard_area(passer.x_m, passer.y_m, vx, vy, self.passer_area)

        aimed = abs(aim_err) <= 0.08
        self.state.aligned_steps = (
            self.state.aligned_steps + 1 if (has_ball and aimed and low_angle) else 0
        )
        near_right_edge = abs(target_x - passer.x_m) <= 0.15

        ready_to_shoot = (
            self.state.aligned_steps >= MIN_ALIGNED_STEPS and low_angle and near_right_edge
        ) or (aimed and self.state.hold_steps >= MIN_HOLD_STEPS_AIMED)

        if (
            has_ball
            and ready_to_shoot
            and (lane_safe or self.state.hold_steps >= MIN_HOLD_STEPS_FORCED)
        ):
            kick_spd = self._compute_pass_speed(state, passer, tx, ty)
            if self._kick_reaches_striker_area(passer, kick_spd, passer.heading_rad, tx=tx):
                self.state.phase = "APPROACH"
                self.state.aligned_steps = 0
                self.state.hold_steps = 0
                return {
                    pid: RobotIntent(
                        vx_mps=0.0,
                        vy_mps=0.0,
                        angular_velocity_rad_s=0.0,
                        dribbler=False,
                        kick_speed_mps=kick_spd,
                    )
                }
            self.state.aligned_steps = 0

        return {
            pid: RobotIntent(
                vx_mps=vx,
                vy_mps=vy,
                angular_velocity_rad_s=turn,
                dribbler=True,
                kick_speed_mps=0.0,
            )
        }


class StrikerStrategy:
    """Stages, intercepts/approaches ball in striker_area, catches, repositions, and shoots."""

    def __init__(self, striker_area: tuple[float, float, float, float] = STRIKER_AREA):
        self.striker_area = striker_area
        self.aim_steps = 0

    def reset(self, seed=None) -> None:
        self.aim_steps = 0

    def _pick_goal_target(self, state: WorldState) -> tuple[float, float]:
        max_gy = max(0.05, GOAL_HALF_WIDTH - 0.12)
        for opp in state.robots_yellow.values():
            if opp.x_m > GOAL_X - 1.2 and abs(opp.y_m) <= GOAL_HALF_WIDTH + 0.4:
                return GOAL_X, clamp(-max_gy if opp.y_m >= 0.0 else max_gy, -max_gy, max_gy)
        return GOAL_X, 0.0

    def decide(self, state: WorldState, config: TeamConfig) -> Mapping[int, RobotIntent]:
        sid = config.controlled_robot_ids[0]
        r = state.robots_blue.get(sid)
        b = state.ball
        if r is None or b is None:
            self.reset()
            return {sid: RobotIntent()}

        x0, x1, y0, y1 = self.striker_area
        dist = math.hypot(b.x_m - r.x_m, b.y_m - r.y_m)
        ball_speed = math.hypot(b.vx_mps, b.vy_mps)
        ball_in_striker_area = (x0 <= b.x_m <= x1) and (y0 <= b.y_m <= y1)
        has_ball = bool(r.infrared) or (dist < 0.21 and ball_in_striker_area)

        # 1. Caught / holding ball: reposition inside striker_area while aiming at goal, then shoot
        if has_ball:
            return { sid: RobotIntent(
                    vx_mps=0.0,
                    vy_mps=0.0,
                    angular_velocity_rad_s=0.0,
                    dribbler=True,
                    kick_speed_mps=0.0,
                )
            }

        self.aim_steps = 0

        # 2. Ball moving right toward / through striker_area: cut to projected crossing point
        if ball_speed > 0.45 and b.vx_mps > 0.25:
            rec_x = clamp(x0 + 0.75, x0 + 0.40, x1 - 0.45)
            if b.x_m < rec_x:
                t_cross = clamp((rec_x - b.x_m) / b.vx_mps, 0.02, 0.85)
                gx = clamp(b.x_m + b.vx_mps * t_cross, x0 + 0.30, x1 - 0.30)
                gy = clamp(b.y_m + b.vy_mps * t_cross, y0 + 0.30, y1 - 0.30)
            else:
                lead = clamp(0.10 + 0.015 * ball_speed, 0.10, 0.20)
                gx = clamp(b.x_m + b.vx_mps * lead, x0 + 0.30, x1 - 0.30)
                gy = clamp(b.y_m + b.vy_mps * lead, y0 + 0.30, y1 - 0.30)
        # 3. Ball inside striker_area and slow/loose: approach directly inside safe bounds
        elif ball_in_striker_area:
            lead = 0.05 if ball_speed > 0.25 else 0.0
            gx = clamp(b.x_m + b.vx_mps * lead, x0 + 0.30, x1 - 0.30)
            gy = clamp(b.y_m + b.vy_mps * lead, y0 + 0.30, y1 - 0.30)
        # 4. Before pass arrives: stage on side of striker_area away from interceptor
        else:
            opp = state.robots_yellow.get(1)
            gx = clamp(x0 + 0.75, x0 + 0.45, x1 - 0.45)
            if opp is not None:
                gy = (y0 + 0.95) if opp.y_m >= 0.0 else (y1 - 0.95)
            else:
                gy = 0.0
            gy = clamp(gy, y0 + 0.55, y1 - 0.55)

        dx, dy = gx - r.x_m, gy - r.y_m
        d = math.hypot(dx, dy)
        if d < 0.02:
            vx, vy = 0.0, 0.0
        else:
            gain = 4.2 if d < 0.25 else 8.5
            spd = clamp(gain * d, 0.55, MAX_STRIKER_SPEED)
            vx, vy = spd * (dx / d), spd * (dy / d)

        vx, vy = guard_area(r.x_m, r.y_m, vx, vy, self.striker_area)

        face = math.atan2(b.y_m - r.y_m, b.x_m - r.x_m)
        turn = clamp(
            9.0 * wrap_angle(face - r.heading_rad), -MAX_STRIKER_TURN, MAX_STRIKER_TURN
        )

        return {
            sid: RobotIntent(
                vx_mps=vx,
                vy_mps=vy,
                angular_velocity_rad_s=turn,
                dribbler=True,
                kick_speed_mps=0.0,
            )
        }