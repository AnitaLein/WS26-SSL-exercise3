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
MAX_PASS_ANGLE = 0.15  # ~26 deg so off-center targets when interceptor is central can still be kicked
TARGET_Y_MARGIN = 1.05
POS_Y_MARGIN = 0.90
MIN_PASS_SPEED =4.0
MAX_PASS_SPEED = 5.0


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
    
    def _kick_reaches_striker_area(
        self,
        passer,
        kick_speed_mps: float,
        heading_rad: float,
        y_margin: float = 0.85,
    ) -> bool:
        """Return True if a kick along `heading_rad` stays well clear of edges and reaches striker_area."""
        if kick_speed_mps <= 0.0:
            return False
        #constant velocity kick approximation to field coordinates
        vx = kick_speed_mps * math.cos(heading_rad)
        vy = kick_speed_mps * math.sin(heading_rad)
        #if its too slow reject
        if vx <= 0.15:
            return False

        sx0, _, sy0, sy1 = self.striker_area

        if passer.x_m >= sx0:
            return False

        #time required for ball to reach x
        t_to_striker = (sx0 - passer.x_m) / vx
        if t_to_striker <= 0.0 or t_to_striker > 2.5:
            return False

        # samples 10 points along the path to striker_area
        num_checks = 10
        for i in range(1, num_checks + 1):
            t = t_to_striker * (i / num_checks)
            px = passer.x_m + vx * t
            py = passer.y_m + vy * t
            #reject if too close to top or bottom
            if abs(py) >= FIELD_HALF_WIDTH - 0.55:
                return False
            
            if px >= -1.5 and not ((sy0 + y_margin) <= py <= (sy1 - y_margin)):
                return False

        y_at_entry = passer.y_m + vy * t_to_striker
        return (sy0 + y_margin) <= y_at_entry <= (sy1 - y_margin)

    def _pick_target(self, state: WorldState) -> tuple[float, float, bool]:
        """Pick (tx, ty, lane_clear) inside striker_area away from interceptor and top/bottom edges."""
        sx0, sx1, sy0, sy1 = self.striker_area
        #chose x inside striker area
        tx = clamp(sx0 + 0.85, sx0 + 0.55, sx1 - 0.55)
        #safety top margin
        min_ty = sy0 + TARGET_Y_MARGIN
        max_ty = sy1 - TARGET_Y_MARGIN

        opp = find_interceptor(state)
        if opp is not None:
            #pick negavtive it interceptor in upper half
            ty = (sy0 + 1.65) if opp.y_m >= 0.0 else (sy1 - 1.65)
        else:
            ty = 0.0
        ty = clamp(ty, min_ty, max_ty)

        clearance = (
            seg_dist(
                opp.x_m,
                opp.y_m,
                0.5 * (self.passer_area[0] + self.passer_area[1]),
                ty,
                tx,
                ty,
            )
            if opp is not None
            else 3.0
        )
        # passing lane safe is clearance is abive 0.45
        return tx, ty, clearance >= 0.45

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
        print(self.state.phase)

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

        # --- 2. PASS: reposition laterally, aim at target, adjust speed to distance & kick ---
        self.state.hold_steps += 1
        tx, ty, lane_safe = self._pick_target(state)

        px0, px1, py0, py1 = self.passer_area
        target_y = clamp(ty, py0 + POS_Y_MARGIN, py1 - POS_Y_MARGIN)
        target_x = clamp(px1 - 0.45, px0 + 0.35, px1 - 0.30)

        #angle from passer to target
        dx = target_x - passer.x_m
        dy = target_y - passer.y_m
        raw_angle = math.atan2(ty - passer.y_m, max(0.2, tx - passer.x_m))
        low_angle = abs(raw_angle) <= MAX_PASS_ANGLE
        #move towards low angle
        if low_angle and abs(dy) < 0.10:
            vx, vy = 0.0, 0.0
        else:
            vy = clamp(3.2 * dy, -1.5, 1.5) if abs(dy) > 0.05 else 0.0
            vx = clamp(1.8 * dx, -0.8, 0.8) if (low_angle and abs(dx) > 0.10) else 0.0

        # reduce angle_error
        aim_angle = math.atan2(ty - passer.y_m, tx - passer.x_m)
        aim_err = wrap_angle(aim_angle - passer.heading_rad)
        turn = clamp(5.5 * aim_err, -MAX_TURN_SPEED, MAX_TURN_SPEED)
        # slows down once at low angle
        if low_angle and abs(aim_err) < 0.20:
            vx *= 0.25
            vy *= 0.25
        #keep inside area
        vx, vy = guard_area(passer.x_m, passer.y_m, vx, vy, self.passer_area)
        #keep track of aligned steps
        aimed = abs(aim_err) <= 0.09
        self.state.aligned_steps = (
            self.state.aligned_steps + 1 if (has_ball and aimed and low_angle) else 0
        )
        # after 2 aligned steps ready to shoot
        ready_to_shoot = (self.state.aligned_steps >= 2 and low_angle) or (
            aimed and self.state.hold_steps >= 35
        )

        if has_ball and ready_to_shoot and (lane_safe or self.state.hold_steps >= 45):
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
    """Idle striker while testing passer behavior."""

    def reset(self, seed=None) -> None:
        pass

    def decide(self, state: WorldState, config: TeamConfig) -> Mapping[int, RobotIntent]:
        return {config.controlled_robot_ids[0]: RobotIntent()}