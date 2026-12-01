import math
from dataclasses import dataclass
from typing import Mapping

from ssl_strategy_api import RobotIntent, TeamConfig, WorldState
from ssl_strategy_api.strategies.passing_features import (
    PASSER_AREA_LEFT,
    PASSER_AREA_RIGHT,
    STRIKER_AREA_LEFT,
    STRIKER_AREA_RIGHT,
    find_interceptor,
)

TEAM_NAME = "Gradient Defenders"

PASSER_AREA = (PASSER_AREA_LEFT, PASSER_AREA_RIGHT, -3.0, 3.0)
STRIKER_AREA = (STRIKER_AREA_LEFT, STRIKER_AREA_RIGHT, -3.0, 3.0)
FIELD_HALF_WIDTH = 3.0

MAX_MOVE_SPEED = 5.0
MAX_TURN_SPEED = 3.8
MAX_PASS_ANGLE = 0.48  # ~26 deg so off-center targets when interceptor is central can still be kicked
TARGET_Y_MARGIN = 1.05
POS_Y_MARGIN = 0.90
MIN_PASS_SPEED =4.5
MAX_PASS_SPEED = 5.0
INTERCEPTOR_MIN_X = -1.5
INTERCEPTOR_MAX_X = 1.5
MAX_STRIKER_DIST = 5.8

# Wait a little longer before kicking so the passer gets closer and settles aim
MIN_ALIGNED_STEPS = 10
MIN_HOLD_STEPS_AIMED = 55
MIN_HOLD_STEPS_FORCED = 75

MAX_STRIKER_SPEED = 5.0
MAX_STRIKER_TURN = 6.2
MAX_SPEED = 5.0
MAX_TURN = 6.5
PASS_TRIGGER_SPEED_MPS = 0.65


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


def seg_dist(px: float, py: float, ax: float, ay: float, bx: float, by: float) -> float:
    """Closest distance from point P to line segment AB."""
    abx, aby = bx - ax, by - ay
    ab_sq = abx * abx + aby * aby
    #if too close then only point A
    if ab_sq <= 1e-12:
        return math.hypot(px - ax, py - ay)
    #projected onto normalized AB, and clamped
    t = clamp(((px - ax) * abx + (py - ay) * aby) / ab_sq, 0.0, 1.0)
    return math.hypot(px - (ax + t * abx), py - (ay + t * aby))

def guard_area(
    x: float, y: float, vx: float, vy: float, area: tuple[float, float, float, float]
) -> tuple[float, float]:
    """Push velocity inward near `area` edges to stay inside the assigned zone."""
    x0, x1, y0, y1 = area
    margin, push = 0.05, 0.65
    if x < x0 + margin:
        vx = max(vx, push)
    elif x > x1 - margin:
        vx = min(vx, -push)
    if y < y0 + margin:
        vy = max(vy, push)
    elif y > y1 - margin:
        vy = min(vy, -push)
    return vx, vy


class PasserStrategy:
    """Picks a target away from interceptor, repositions, adjusts pass speed to distance, and kicks."""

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

    def _compute_pass_speed(self, state: WorldState, passer, tx: float, ty: float) -> float:
        """Scale pass kick speed based on the striker's distance to target (tx, ty)."""
        striker = state.robots_blue.get(1)
        if striker is not None:
            striker_to_target_dist = math.hypot(tx - striker.x_m, ty - striker.y_m)
        else:
            striker_to_target_dist = math.hypot(tx - passer.x_m, ty - passer.y_m)

        near_dist = 0.6   # striker already close to target -> hard pass
        far_dist = 2.8    # striker far from target -> soft pass
        if striker_to_target_dist <= near_dist:
            return self.max_pass_speed
        if striker_to_target_dist >= far_dist:
            return self.min_pass_speed

        frac = (striker_to_target_dist - near_dist) / (far_dist - near_dist)
        return self.min_pass_speed + frac * (self.max_pass_speed - self.min_pass_speed)
    
    def _passer_striker_too_far(self, state: WorldState, passer_x: float, passer_y: float) -> bool:
        """True if passer and striker are too far apart to make a reliable pass."""
        striker = state.robots_blue.get(1)
        if striker is None:
            return False
        dist = math.hypot(striker.x_m - passer_x, striker.y_m - passer_y)
        return dist > MAX_STRIKER_DIST
    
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

        end_x = tx if tx is not None else (sx1 - 0.25)
        t_to_end = (end_x - passer.x_m) / vx
        if t_to_end <= 0.0 or t_to_end > 2.5:
            return False

        num_checks = 25
        for i in range(1, num_checks + 1):
            t = t_to_end * (i / num_checks)
            px = passer.x_m + vx * t
            py = passer.y_m + vy * t

            if abs(py) >= FIELD_HALF_WIDTH - 0.60:
                return False

            if INTERCEPTOR_MIN_X <= px <= INTERCEPTOR_MAX_X and abs(py) >= FIELD_HALF_WIDTH - 0.70:
                return False

            if px >= sx0 and not ((sy0 + y_margin * 0.75) <= py <= (sy1 - y_margin * 0.75)):
                return False

        y_at_entry = passer.y_m + vy * ((sx0 - passer.x_m) / vx)
        y_at_back = passer.y_m + vy * t_to_end
        return (
            (sy0 + y_margin) <= y_at_entry <= (sy1 - y_margin)
            and (sy0 + y_margin * 0.75) <= y_at_back <= (sy1 - y_margin * 0.75)
        )

    def _pick_target(self, state: WorldState) -> tuple[float, float, bool]:
        """Pick a target in striker_area on the opposite y-side of the interceptor relative to the striker."""
        sx0, sx1, sy0, sy1 = self.striker_area
        tx = clamp(sx1 - 0.55, sx0 + 0.50, sx1 - 0.35)
        min_ty = sy0 + TARGET_Y_MARGIN
        max_ty = sy1 - TARGET_Y_MARGIN

        opp = find_interceptor(state)
        striker = state.robots_blue.get(1)
        ball = state.ball

        if opp is not None and striker is not None:
            # Interceptor is below striker -> shoot above (+y); interceptor is above -> shoot below (-y)
            ty = max_ty if opp.y_m < striker.y_m else min_ty
        elif opp is not None:
            ty = min_ty if opp.y_m >= 0.0 else max_ty
        else:
            ty = striker.y_m if striker is not None else 0.0

        ty = clamp(ty, min_ty, max_ty)

        start_x = (
            ball.x_m
            if ball is not None
            else 0.5 * (self.passer_area[0] + self.passer_area[1])
        )
        start_y = ball.y_m if ball is not None else ty
        clearance = (
            seg_dist(opp.x_m, opp.y_m, start_x, start_y, tx, ty)
            if opp is not None
            else 3.0
        )
        return tx, ty, clearance >= 0.55
    def decide(self, state: WorldState, config: TeamConfig) -> Mapping[int, RobotIntent]:
        pid = config.controlled_robot_ids[0]
        passer = state.robots_blue.get(pid)
        ball = state.ball
        if passer is None or ball is None:
            self.reset()
            return {pid: RobotIntent()}

        # Reset if ball respawns/teleports
        if self.state.prev_ball is not None:
            if (
                math.hypot(ball.x_m - self.state.prev_ball[0], ball.y_m - self.state.prev_ball[1])
                > 0.7
            ):
                self.state.reset()
        self.state.prev_ball = (ball.x_m, ball.y_m)

        has_ball = bool(passer.infrared)
        ball_dist = math.hypot(ball.x_m - passer.x_m, ball.y_m - passer.y_m)
        #print(self.state.phase)

        # pahse between APPROACH and PASS
        if self.state.phase == "PASS" and not has_ball and ball_dist > 0.30:
            self.state.phase = "APPROACH"
            self.state.aligned_steps = 0
            self.state.hold_steps = 0
        elif self.state.phase == "APPROACH" and has_ball:
            self.state.phase = "PASS"
            self.state.aligned_steps = 0
            self.state.hold_steps = 0

        # --- 1. APPROACH: move to ball inside passer_area with dribbler on ---
        if self.state.phase == "APPROACH":
            px0, px1, py0, py1 = self.passer_area
            in_area = (px0  <= ball.x_m <= px1) and (
                py0 <= ball.y_m <= py1 
            )
            #check if ball is inside passer area
            gx = clamp(ball.x_m, px0 , px1 ) if in_area else 0.5 * (px0 + px1)
            gy = clamp(ball.y_m, py0, py1)


            #linear velocity  towards the ball
            dx, dy = gx - passer.x_m, gy - passer.y_m
            dist = math.hypot(dx, dy)
            spd = 0.0 if dist < 0.05 else clamp(3.8 * dist, 0.35, MAX_MOVE_SPEED)
            vx, vy = (spd * dx / dist, spd * dy / dist) if dist >= 0.05 else (0.0, 0.0)
            vx, vy = guard_area(passer.x_m, passer.y_m, vx, vy, self.passer_area)

            turn = clamp(
                4.5
                * wrap_angle(
                    math.atan2(ball.y_m - passer.y_m, ball.x_m - passer.x_m) - passer.heading_rad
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

        # --- 2. PASS: move closer to right side of passer_area & wait a bit longer before kicking ---
        self.state.hold_steps += 1
        tx, ty, lane_safe = self._pick_target(state)

        px0, px1, py0, py1 = self.passer_area
        target_y = clamp(ty, py0 + POS_Y_MARGIN, py1 - POS_Y_MARGIN)
        target_x = clamp(px1 - 0.18, px0 + 0.35, px1 - 0.12)

        dx = target_x - passer.x_m
        dy = target_y - passer.y_m
        raw_angle = math.atan2(ty - passer.y_m, max(0.2, tx - passer.x_m))
        low_angle = abs(raw_angle) <= MAX_PASS_ANGLE

        # Advance toward right side of passer_area so the shot distance stays short
        vx = clamp(2.6 * dx, -1.0, 2.0) if abs(dx) > 0.04 else 0.0
        vy = clamp(3.0 * dy, -1.5, 1.5) if abs(dy) > 0.05 else 0.0

        aim_angle = math.atan2(ty - passer.y_m, tx - passer.x_m)
        aim_err = wrap_angle(aim_angle - passer.heading_rad)
        turn = clamp(5.5 * aim_err, -MAX_TURN_SPEED, MAX_TURN_SPEED)

        if has_ball and self._passer_striker_too_far(state, passer.x_m, passer.y_m):
            self.state.aligned_steps = 0
            vx, vy = guard_area(passer.x_m, passer.y_m, 0.0, 0.0, self.passer_area)
            return {
                pid: RobotIntent(
                    vx_mps=vx,
                    vy_mps=vy,
                    angular_velocity_rad_s=turn,
                    dribbler=True,
                    kick_speed_mps=0.0,
                )
            }

        if low_angle and abs(aim_err) < 0.20:
            vx *= 0.25
            vy *= 0.25

        vx, vy = guard_area(passer.x_m, passer.y_m, vx, vy, self.passer_area)

        aimed = abs(aim_err) <= 0.08
        self.state.aligned_steps = (
            self.state.aligned_steps + 1 if (has_ball and aimed and low_angle) else 0
        )

        ready_to_shoot = (self.state.aligned_steps >= MIN_ALIGNED_STEPS and low_angle) or (
            aimed and self.state.hold_steps >= MIN_HOLD_STEPS_AIMED
        )

        if has_ball and ready_to_shoot and (lane_safe or self.state.hold_steps >= MIN_HOLD_STEPS_FORCED):
            kick_spd = self._compute_pass_speed(state, passer, tx, ty)

            if self._kick_reaches_striker_area(passer, kick_spd, passer.heading_rad):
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
    """Intercepts incoming passes, approaches loose balls in striker_area, and traps with dribbler."""

    def __init__(self, striker_area: tuple[float, float, float, float] = STRIKER_AREA):
        self.striker_area = striker_area

    def reset(self, seed=None) -> None:
        pass

    def decide(self, state: WorldState, config: TeamConfig) -> Mapping[int, RobotIntent]:
        sid = config.controlled_robot_ids[0]
        r = state.robots_blue.get(sid)
        b = state.ball
        if r is None or b is None:
            return {sid: RobotIntent()}

        x0, x1, y0, y1 = self.striker_area
        dist = math.hypot(b.x_m - r.x_m, b.y_m - r.y_m)
        ball_speed = math.hypot(b.vx_mps, b.vy_mps)
        ball_in_striker_area = (x0 <= b.x_m <= x1) and (y0 <= b.y_m <= y1)

        # 1. Caught / holding ball: keep dribbler on and hold safely inside striker_area
        if bool(r.infrared) or dist < 0.20:
            vx, vy = guard_area(r.x_m, r.y_m, 0.0, 0.0, self.striker_area)
            return {sid: RobotIntent(vx_mps=vx, vy_mps=vy, dribbler=True)}

        # 2. Ball is inside striker_area: approach the ball directly (with small lead if moving)
        if ball_in_striker_area:
            lead = 0.06 if ball_speed > 0.3 else 0.0
            gx = clamp(b.x_m + b.vx_mps * lead, x0 + 0.14, x1 - 0.14)
            gy = clamp(b.y_m + b.vy_mps * lead, y0 + 0.14, y1 - 0.14)
        # 3. Ball moving toward striker_area: intercept its projected path
        elif ball_speed > 0.5 and b.vx_mps > 0.2:
            target_x = clamp(x0 + 0.75, x0 + 0.35, x1 - 0.35)
            if b.x_m < target_x:
                t_cross = clamp((target_x - b.x_m) / b.vx_mps, 0.02, 0.90)
                gx = clamp(b.x_m + b.vx_mps * t_cross, x0 + 0.18, x1 - 0.18)
                gy = clamp(b.y_m + b.vy_mps * t_cross, y0 + 0.18, y1 - 0.18)
            else:
                lead = clamp(0.14 + 0.02 * ball_speed, 0.14, 0.25)
                gx = clamp(b.x_m + b.vx_mps * lead, x0 + 0.18, x1 - 0.18)
                gy = clamp(b.y_m + b.vy_mps * lead, y0 + 0.18, y1 - 0.18)
        # 4. Pre-position on open side away from interceptor while waiting for pass
        else:
            opp = find_interceptor(state)
            gx = clamp(x0 + 0.80, x0 + 0.45, x1 - 0.45)
            if opp is not None:
                gy = (y0 + 0.95) if opp.y_m >= 0.0 else (y1 - 0.95)
            else:
                gy = 0.0
            gy = clamp(gy, y0 + 0.50, y1 - 0.50)

        dx, dy = gx - r.x_m, gy - r.y_m
        d = math.hypot(dx, dy)
        if d < 0.02:
            vx, vy = 0.0, 0.0
        else:
            gain = 5.0 if (ball_in_striker_area and d < 0.25) else 8.5
            spd = clamp(gain * d, 0.65, MAX_STRIKER_SPEED)
            vx, vy = spd * (dx / d), spd * (dy / d)

        vx, vy = guard_area(r.x_m, r.y_m, vx, vy, self.striker_area)

        face = math.atan2(b.y_m - r.y_m, b.x_m - r.x_m)
        turn = clamp(
            9.5 * wrap_angle(face - r.heading_rad), -MAX_STRIKER_TURN, MAX_STRIKER_TURN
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
       