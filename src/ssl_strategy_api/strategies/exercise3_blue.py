from dataclasses import dataclass
import math
from typing import Mapping

from ssl_strategy_api import RobotIntent, TeamConfig, WorldState

TEAM_NAME = "Gradient Defenders"
PASSER_ID = 0
STRIKER_ID = 1

PASSER_AREA_LEFT = -3.5
PASSER_AREA_RIGHT = -1.5

INTERCEPTOR_AREA_LEFT = -1.5
INTERCEPTOR_AREA_RIGHT = 1.5

STRIKER_AREA_LEFT = 1.5
STRIKER_AREA_RIGHT = 3.5

PASSER_AREA = (PASSER_AREA_LEFT, PASSER_AREA_RIGHT, -3.0, 3.0)
STRIKER_AREA = (STRIKER_AREA_LEFT, STRIKER_AREA_RIGHT, -3.0, 3.0)

FIELD_HALF_WIDTH = 3.0

MAX_MOVE_SPEED = 5.0
MAX_TURN_SPEED = 3.0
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
goal_x = 4.5

CANDIDATE_TARGETS: list[tuple[float, float]] = [
    # Front-mid pocket (x = 2.1)
    (2.1, -1.6),
    (2.1, -1.25),
    (2.1, -0.9),
    (2.1, -0.55),
    (2.1, -0.25),
    (2.1,  0.0),
    (2.1,  0.25),
    (2.1,  0.55),
    (2.1,  0.9),
    (2.1,  1.25),
    (2.1,  1.6),
    # Mid-deep pocket (x = 2.65)
    (2.65, -1.6),
    (2.65, -1.25),
    (2.65, -0.9),
    (2.65, -0.55),
    (2.65, -0.25),
    (2.65,  0.0),
    (2.65,  0.25),
    (2.65,  0.55),
    (2.65,  0.9),
    (2.65,  1.25),
    (2.65,  1.6),
]

@dataclass
class ExecState:
    phase: str = "APPROACH"  # "APPROACH" -> get ball, "PASS" -> reposition, aim & kick
    aligned_steps: int = 0
    hold_steps: int = 0
    last_target: tuple[float, float] | None = None

    def reset(self) -> None:
        self.phase = "APPROACH"
        self.aligned_steps = 0
        self.hold_steps = 0
        self.prev_ball = None
        self.last_target = None  # Reset last_target when resetting the state


def clamp(val: float, low: float, high: float) -> float:
    # Clamp `val` to the range [low, high].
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
    margin: float = 0.1,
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

    def _score_target(
        self,
        state: WorldState,
        passer,
        tx: float,
        ty: float,
        kick_spd: float,
        prev_target: tuple[float, float] | None,
    ) -> float:
        sx0, sx1, sy0, sy1 = self.striker_area
        striker = state.robots_blue.get(STRIKER_ID)
        interceptor = state.robots_yellow.get(1)

        dist_pass = math.hypot(tx - passer.x_m, ty - passer.y_m)
        # estimated time for ball to reach target
        t_ball = dist_pass / max(kick_spd, 0.5) # no division by zero

        # 1. Lane clearance: check interceptor now and after t_ball
        d_lane = 3.0 # default wide clreance
        if interceptor is not None:
            ix, iy = interceptor.x_m, interceptor.y_m
            # interceptor velocity
            ivx = getattr(interceptor, "vx_mps", 0.0) or 0.0
            ivy = getattr(interceptor, "vy_mps", 0.0) or 0.0
            ix_pred = clamp(ix + ivx * t_ball, INTERCEPTOR_MIN_X + 0.25, INTERCEPTOR_MAX_X - 0.25)
            iy_pred = clamp(iy + ivy * t_ball, -3.0 + 0.25, 3.0 - 0.25)

            #current distance from interceptor to line from passer to target
            d_now = seg_dist(ix, iy, passer.x_m, passer.y_m, tx, ty)
            #predicted distance from interceptor to line from passer to target after t_ball
            d_pred = seg_dist(ix_pred, iy_pred, passer.x_m, passer.y_m, tx, ty)
            #use tightest clearance of the two
            d_lane = min(d_now, d_pred)

        # 0.0 when <= 0.35 m clearance, 1.0 when >= 1.25 m clearance
        s_lane = clamp((d_lane - 0.35) / (1.25 - 0.35), 0.0, 1.0) #normalized score for lane clearance

        # 2. Striker reachability: can striker get near (tx, ty) in ~t_ball?
        if striker is not None:
            svx = getattr(striker, "vx_mps", 0.0) or 0.0
            svy = getattr(striker, "vy_mps", 0.0) or 0.0
            # Predict striker's position after half the ball travel time, then clamp to striker_area
            sx_pred = clamp(striker.x_m + 0.5 * svx * t_ball, sx0 + 0.30, sx1 - 0.25)
            sy_pred = clamp(striker.y_m + 0.5 * svy * t_ball, sy0 + 0.35, sy1 - 0.35)

            striker_dist = math.hypot(tx - sx_pred, ty - sy_pred)
            # minimum time for striker to reach target at max speed
            t_striker = striker_dist / MAX_STRIKER_SPEED
            # if positive the striker is too late
            dt_slack = t_striker - t_ball
            # score 1.0 if on time 
            s_reach = 1.0 if dt_slack <= 0.0 else clamp(1.0 - dt_slack / 0.65, 0.0, 1.0)
        else:
            s_reach = 0.5

        # 3. Pass angle comfort relative to MAX_PASS_ANGLE
        pass_angle = abs(math.atan2(ty - passer.y_m, max(0.1, tx - passer.x_m)))
        if pass_angle <= MAX_PASS_ANGLE:
            # linear decay from 1.0 to 0.35 as pass_angle goes from 0 to MAX_PASS_ANGLE
            s_angle = 1.0 - 0.35 * (pass_angle / MAX_PASS_ANGLE)
        else:
            # penalty for exceeding MAX_PASS_ANGLE, decaying to 0.0 at 1.2 * MAX_PASS_ANGLE
            s_angle = max(0.0, 0.35 - 1.2 * (pass_angle - MAX_PASS_ANGLE))

        # 4. Target position quality: slightly favor center/mid lanes over far edges
        mid_y = 0.5 * (sy0 + sy1) #mid of striker area
        half_span = max(0.5, 0.5 * (sy1 - sy0) - TARGET_Y_MARGIN)
        s_pos = clamp(1.0 - 0.35 * (abs(ty - mid_y) / half_span), 0.25, 1.0)

        # 5. Stickiness bonus so denser y points don't cause rapid target jitter
        s_sticky = 0.0
        if prev_target is not None:
            if math.hypot(tx - prev_target[0], ty - prev_target[1]) <= 0.40:
                s_sticky = 0.04

        return (
            0.5 * s_lane
            + 0.25 * s_reach
            + 0.15 * s_angle
            + 0.10 * s_pos
            + s_sticky
        )
    
    def _pick_target(self, state: WorldState) -> tuple[float, float, bool]:
        pid = getattr(self, "_current_pid", PASSER_ID)
        passer = state.robots_blue.get(pid)
        if passer is None:
            return 2.3, 0.0, False

        best_target = CANDIDATE_TARGETS[0]
        best_score = float("-inf")
        best_lane_safe = False

        for tx, ty in CANDIDATE_TARGETS:
            kick_spd = self._compute_pass_speed(state, passer, tx, ty)
            score = self._score_target(
                state,
                passer,
                tx,
                ty,
                kick_spd,
                self.state.last_target,
            )
            pass_angle = abs(math.atan2(ty - passer.y_m, max(0.1, tx - passer.x_m)))
            lane_safe = (score >= 0.45) and (pass_angle <= MAX_PASS_ANGLE)

            if score > best_score:
                best_score = score
                best_target = (tx, ty)
                best_lane_safe = lane_safe

        self.state.last_target = best_target
        print(f"Best target: {best_target}, lane_safe: {best_lane_safe}, score: {best_score:.3f}")
        return best_target[0], best_target[1], best_lane_safe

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
            x0, x1, y0, y1 = self.passer_area
            in_area = (x0 <= ball.x_m <= x1) and (y0 <= ball.y_m <= y1)
            gx = clamp(ball.x_m, x0, x1) if in_area else 0.5 * (x0 + x1)
            gy = clamp(ball.y_m, y0, y1)

            dx = gx - passer.x_m
            dy = gy - passer.y_m
            distance = math.hypot(dx, dy)

            if distance < 1e-4:
                vx, vy = 0.0, 0.0
            else:
                speed_approach = min(2.0, max(0.3, 4.0 * distance))
                vx = speed_approach * dx / distance
                vy = speed_approach * dy / distance

            vx, vy = guard_area(passer.x_m, passer.y_m, vx, vy, self.passer_area)

            target_angle = math.atan2(ball.y_m - passer.y_m, ball.x_m - passer.x_m)
            angle_error = wrap_angle(target_angle - passer.heading_rad)
            turn = clamp(4.0 * angle_error, -3.0, 3.0)

            intent = RobotIntent(
                vx_mps=vx,
                vy_mps=vy,
                angular_velocity_rad_s=turn,
                dribbler=distance < 0.3 or bool(passer.infrared),
                kick_speed_mps=0.0,
            )
            return {pid: intent}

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
        self.pass_attempted = False
        self.phase = "MOVE_TO_FREE_AREA"
        self.steady_steps = 0
        self.distance_reposition = 1.0
        self.aim_y = 0.0

    def reset(self, seed=None) -> None:
        self.aim_steps = 0
        self.phase = "MOVE_TO_FREE_AREA"
        self.pass_attempted = False
        self.steady_steps = 0
        self.distance_reposition = 1.0
        self.aim_y = 0.0

    def _move_to_point(
        self,
        r,
        gx: float,
        gy: float,
        face_x: float,
        face_y: float,
        max_move_cap: float | None = None,
    ) -> RobotIntent:
        x0, x1, y0, y1 = self.striker_area
        gx = clamp(gx, x0 + 0.30, x1 - 0.25)
        gy = clamp(gy, y0 + 0.35, y1 - 0.35)

        dx, dy = gx - r.x_m, gy - r.y_m
        dist = math.hypot(dx, dy)
        if dist < 0.03:
            vx, vy = 0.0, 0.0
        else:
            gain = 4.2 if dist < 0.25 else 7.5
            cap = MAX_STRIKER_SPEED if max_move_cap is None else min(MAX_STRIKER_SPEED, max_move_cap)
            spd = clamp(gain * dist, 0.35, cap)
            vx, vy = spd * (dx / dist), spd * (dy / dist)

        vx, vy = guard_area(r.x_m, r.y_m, vx, vy, self.striker_area)

        target_angle = math.atan2(face_y - r.y_m, face_x - r.x_m)
        angle_err = wrap_angle(target_angle - r.heading_rad)
        turn = clamp(7.5 * angle_err, -MAX_STRIKER_TURN, MAX_STRIKER_TURN)

        return RobotIntent(
            vx_mps=vx,
            vy_mps=vy,
            angular_velocity_rad_s=turn,
            dribbler=True,
            kick_speed_mps=0.0,
        )

    def decide(self, state: WorldState, config: TeamConfig) -> Mapping[int, RobotIntent]:
        sid = config.controlled_robot_ids[0]
        striker = state.robots_blue.get(sid)
        b = state.ball
        if striker is None or b is None:
            self.reset()
            return {sid: RobotIntent()}

        x0, x1, y0, y1 = self.striker_area
        ball_speed = math.hypot(b.vx_mps, b.vy_mps)
        ball_in_striker_area = (x0 <= b.x_m <= x1) and (y0 <= b.y_m <= y1)
        has_ball = bool(striker.infrared)
        pass_shot_incoming = (ball_speed > 0.70) and (b.vx_mps > 0.35) and (b.x_m >= -1.6)
        if pass_shot_incoming or has_ball:
            self.pass_attempted = True

        if striker.infrared:
            self.phase = "CARRY"
            if self.distance_reposition < 0.4 and self.phase == "CARRY":
                self.phase = "TURNING"
            if self.steady_steps >= 2:
                self.phase = "SHOOTING"
        else:
            if ball_in_striker_area:
                self.phase = "APPROACH"
            else:
                if self.pass_attempted:
                    self.phase = "POSITION_TO_CATCH"
                else:
                # Pass has already been attempted and is no longer a fast incoming shot -> approach/recover
                    self.phase = "MOVE_TO_FREE_AREA" 
        #print(f"Striker phase: {self.phase}, has_ball: {has_ball}, ball_in_striker_area: {ball_in_striker_area}, pass_shot_incoming: {pass_shot_incoming}")

        self.aim_steps = 0

        # 1. Move to free area (only before pass is attempted)
        if self.phase == "MOVE_TO_FREE_AREA":
            interceptor = state.robots_yellow.get(1)
            gx = clamp(x0 + 0.75, x0 + 0.45, x1 - 0.45)
            if interceptor is not None:
                gy = (y0 + 1.5) if interceptor.y_m >= 0.0 else (y1 - 1.5) #go to the opposite side of the interceptor
            else:
                gy = 0.0
            return {sid: self._move_to_point(striker, gx, gy, b.x_m, b.y_m)}
        
        if self.phase == "APPROACH":
            dx = state.ball.x_m - striker.x_m
            dy = state.ball.y_m - striker.y_m
            distance = (dx * dx + dy * dy) ** 0.5                                   # calc the euclidian distance to the ball position
            target_angle = math.atan2(dy, dx)                                       # calc the direction vector to the ball
            angle_error = target_angle - striker.heading_rad                          # calc the difference in the direction vector and robo's heading
            angle_error = math.atan2(math.sin(angle_error), math.cos(angle_error))  # choosing the smallest error
            speed_approach = min(2.0, max(0.3, 4.0 * distance))

            intent = RobotIntent(
            vx_mps = speed_approach * dx / distance,
            vy_mps = speed_approach * dy / distance,
            angular_velocity_rad_s = max(-3, min(3, 4 * angle_error)),
            dribbler = distance < 0.3)

            if striker.infrared:
                self.phase = "SHOOT_BALL"
            return {sid: intent}

        if self.phase == "POSITION_TO_CATCH":
            gx = clamp(x0 + 1.0, x0 + 0.40, x1 - 0.45)
            if abs(b.vx_mps) > 0.25 and b.x_m < gx:
                # t_ctross time of crossing
                t_cross = clamp((gx - b.x_m) / b.vx_mps, 0.02, 0.85)
                target_y = b.y_m + b.vy_mps * t_cross
            else:
                target_y = b.y_m
            gy = clamp(target_y, y0 + 0.35, y1 - 0.35)
            return {sid: self._move_to_point(striker, gx, gy, b.x_m, b.y_m)}

        if self.phase == "CARRY":
            goalie = state.robots_yellow.get(0)
            dx_reposition = 3 - striker.x_m
            dy_reposition = 0 - striker.y_m
            dx_goal = goal_x - striker.x_m
            dy_goal = 0 - striker.y_m
            self.distance_reposition = (dx_reposition * dx_reposition + dy_reposition * dy_reposition) ** 0.5 # calc the euclidian distance to the shooting position
            speed_reposition = min(2.0, max(0.3, 4.0 * self.distance_reposition))
            target_angle_goal = math.atan2(dy_goal, dx_goal)
            angle_to_goal = target_angle_goal - striker.heading_rad
            angle_to_goal = math.atan2(math.sin(angle_to_goal), math.cos(angle_to_goal)) # choosing the smallest error

            intent = RobotIntent(
                vx_mps = speed_reposition * dx_reposition / self.distance_reposition,
                vy_mps = speed_reposition * dy_reposition / self.distance_reposition,
                angular_velocity_rad_s = max(-3, min(3, 8 * angle_to_goal)),
                dribbler = True
                )
            
            if self.distance_reposition < 0.4:
                if abs(goalie.y_m) > 1.0:
                    self.aim_y = 0.0
                elif goalie.y_m < 0:
                    self.aim_y = 0.35
                else:
                    self.aim_y = -0.35
            return {sid: intent}
    
        if self.phase == "TURNING":
            dx_goal = 4.5 - striker.x_m
            dy_goal = self.aim_y - striker.y_m
            target_angle_goal = math.atan2(dy_goal, dx_goal)
            angle_to_goal = target_angle_goal - striker.heading_rad
            angle_to_goal = math.atan2(math.sin(angle_to_goal), math.cos(angle_to_goal)) # choosing the smallest error
            speed = math.hypot(striker.vx_mps or 0.0, striker.vy_mps or 0.0)
            turning = abs(striker.angular_velocity_rad_s or 0.0)
            aligned = abs(angle_to_goal) < 0.075
            calm = speed < 0.075 and turning < 0.15

            intent = RobotIntent(
                angular_velocity_rad_s = max(-3, min(3, 8 * angle_to_goal)),
                dribbler=True
                )

            if aligned and calm:
                self.steady_steps += 1
            else:
                self.steady_steps = 0
            return {sid: intent}
                

        if self.phase == "SHOOTING":
            self.steady_steps = 0
            self.distance_reposition = 1.0
            intent = RobotIntent(
                vx_mps=0.0,
                vy_mps=0.0,
                angular_velocity_rad_s=0.0,
                kick_speed_mps=STRIKER_KICK_SPEED,
                dribbler=False,
            )
            return {sid: intent}


    