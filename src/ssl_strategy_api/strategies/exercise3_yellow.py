"""Yellow team strategies for Exercise 3: the goalkeeper and the interceptor."""

from typing import Mapping

from ssl_strategy_api import RobotIntent, TeamConfig, WorldState
from ssl_strategy_api import RobotIntent, TeamColor, TeamConfig, WorldState
#from ssl_strategy_api import GoalkeeperStrategy

import math
import numpy as np

# Put your team name here. It is shown at the top of the evaluation window.
TEAM_NAME = "Gradient Defenders"

# --- Interceptor zone and field (centre coordinates, metres) ---
INTERCEPTOR_ZONE_MIN_X = -1.5
INTERCEPTOR_ZONE_MAX_X = 1.5
FIELD_HALF_WIDTH = 3.0
ZONE_SAFETY_MARGIN = 0.2          # keep the robot centre this far inside the zone border

# Vertical line (parallel to the y-axis) close to the striker where we block passes
BLOCKING_LINE_X = INTERCEPTOR_ZONE_MAX_X - ZONE_SAFETY_MARGIN

# --- Motion control ---
POSITION_GAIN = 3.0               # P-controller gain: commanded speed per metre of position error
MAX_SPEED = 2.0                   # m/s, the upper limit allowed by MotionLimits
POSITION_TOLERANCE = 0.02         # m, closer than this counts as "arrived"

# --- Ball state detection ---
BALL_MOVING_MIN_SPEED = 0.5       # m/s, above this the ball counts as moving
BALL_MOVING_CONFIRM_FRAMES = 3    # frames above the threshold before we trust the ball velocity
MIN_DIRECTION_X = 0.1             # x-part of a unit direction; below this the path is almost parallel to the y-axis

# --- Interception point search ---
TRAJECTORY_SAMPLE_DISTANCE = 0.05 # m between two sampled points on the ball path
ROBOT_REACTION_TIME = 0.2         # s, extra time the robot needs to accelerate and settle
USE_PASSER_HEADING = False
SLOW_BALL_MAX_SPEED = 1.5
USE_PASSER_HEADING = False                 # read the kick direction from the passer's heading
WAIT_IN_MIDDLE_OF_PASSING_LANES = True     # False = old behaviour: wait on the ball-striker line
KICK_READY_MAX_DISTANCE = 0.15            # m, ball centre this close to the passer centre = at the kicker
KICK_READY_MAX_ANGLE = math.radians(20)   # ball must lie within this angle in front of the passer
LINE_REACH = 0.12      # m, a slow ball this far behind our zone line can still be won from inside
LINE_MARGIN = 0.07     # m, closest distance of the robot centre to the zone line while grabbing

# little helpers:
def clamp_to_interceptor_zone(target_x, target_y):
    """Keep a target point inside the interceptor zone, with a safety margin to the border."""
    clamped_x = float(np.clip(target_x,
                              INTERCEPTOR_ZONE_MIN_X + ZONE_SAFETY_MARGIN,
                              INTERCEPTOR_ZONE_MAX_X - ZONE_SAFETY_MARGIN))
    clamped_y = float(np.clip(target_y,
                              -FIELD_HALF_WIDTH + ZONE_SAFETY_MARGIN,
                              FIELD_HALF_WIDTH - ZONE_SAFETY_MARGIN))
    return clamped_x, clamped_y

def ray_crossing_y(origin_x, origin_y, direction_x, direction_y, line_x):
    """Return the y-value where the ray  origin + s * direction  (s >= 0) crosses x = line_x.

    Returns None if the ray points away from the striker side, runs almost parallel
    to the line, or the line lies behind the origin.
    """
    direction_length = math.hypot(direction_x, direction_y)
    if direction_length == 0:
        return None
    unit_direction_x = direction_x / direction_length
    unit_direction_y = direction_y / direction_length
    if unit_direction_x < MIN_DIRECTION_X:
        return None   # pointing backwards or almost straight up/down

    distance_along_ray = (line_x - origin_x) / unit_direction_x
    if distance_along_ray < 0:
        return None   # the line is behind the origin
    return origin_y + distance_along_ray * unit_direction_y

def passer_ready_to_kick(passer, ball):
    """True if the ball sits at the passer's kicker, so its heading shows the kick direction."""
    if passer.infrared is not None:
        return passer.infrared
    # fallback without the sensor: ball close to the passer and in front of it
    distance_passer_to_ball = math.hypot(ball.x_m - passer.x_m, ball.y_m - passer.y_m)
    angle_passer_to_ball = math.atan2(ball.y_m - passer.y_m, ball.x_m - passer.x_m)
    heading_error = (angle_passer_to_ball - passer.heading_rad + math.pi) % (2 * math.pi) - math.pi
    return distance_passer_to_ball < KICK_READY_MAX_DISTANCE and abs(heading_error) < KICK_READY_MAX_ANGLE

# the different phases:
def target_on_passer_heading(passer, ball):
    """Ball still at the passer: block the line the passer is facing, i.e. where it would kick."""
    if passer.heading_rad is None:
        return None
    if not passer_ready_to_kick(passer, ball):
        return None   # the ball is not at the kicker, so the heading does not show the kick direction

    crossing_y = ray_crossing_y(passer.x_m, passer.y_m,
                                math.cos(passer.heading_rad), math.sin(passer.heading_rad),
                                BLOCKING_LINE_X)
    if crossing_y is None:
        return None
    return clamp_to_interceptor_zone(BLOCKING_LINE_X, crossing_y)

def target_on_ball_striker_line(ball, striker):
    """Block the straight line from the ball to the striker (your second test)."""
    crossing_y = ray_crossing_y(ball.x_m, ball.y_m,
                                striker.x_m - ball.x_m, striker.y_m - ball.y_m,
                                BLOCKING_LINE_X)
    if crossing_y is None:
        return None
    return clamp_to_interceptor_zone(BLOCKING_LINE_X, crossing_y)

def target_in_middle_of_passing_lanes(ball, striker):
    """Wait halfway between the two most extreme passing lanes.

    The passer can play to any y on the striker's x-line. The top and bottom lanes
    cross our blocking line at two points, and we wait in the middle between them.
    """
    extreme_receiving_y = FIELD_HALF_WIDTH - ZONE_SAFETY_MARGIN
    crossing_of_top_lane = ray_crossing_y(ball.x_m, ball.y_m,
                                          striker.x_m - ball.x_m, extreme_receiving_y - ball.y_m,
                                          BLOCKING_LINE_X)
    crossing_of_bottom_lane = ray_crossing_y(ball.x_m, ball.y_m,
                                             striker.x_m - ball.x_m, -extreme_receiving_y - ball.y_m,
                                             BLOCKING_LINE_X)
    if crossing_of_top_lane is None or crossing_of_bottom_lane is None:
        return target_on_ball_striker_line(ball, striker)   # fallback: old behaviour
    middle_y = 0.5 * (crossing_of_top_lane + crossing_of_bottom_lane)
    return clamp_to_interceptor_zone(BLOCKING_LINE_X, middle_y)

DIRECT_LANE_WEIGHT = 0.75   # share of the direct lane ball -> striker (rest: middle of all lanes)
HEADING_WEIGHT = 0.5        # share of the passer heading while the passer holds the ball

def target_while_waiting(ball, passer, striker):
    """Wait mostly on the direct lane ball -> striker, pulled a bit towards the middle of all lanes.

    While the passer holds the ball and turns slowly, its heading shows where the pass will go,
    so we also pull the target towards the point where the heading ray crosses our line.
    """
    direct_lane_target = target_on_ball_striker_line(ball, striker)
    middle_target = target_in_middle_of_passing_lanes(ball, striker)
    if direct_lane_target is None:
        return middle_target
    if middle_target is None:
        middle_target = direct_lane_target
    wait_y = DIRECT_LANE_WEIGHT * direct_lane_target[1] + (1.0 - DIRECT_LANE_WEIGHT) * middle_target[1]

    if passer is not None and passer.heading_rad is not None and passer_ready_to_kick(passer, ball):
        heading_crossing_y = ray_crossing_y(passer.x_m, passer.y_m,
                                            math.cos(passer.heading_rad), math.sin(passer.heading_rad),
                                            BLOCKING_LINE_X)
        passer_turns_slowly = abs(passer.angular_velocity_rad_s or 0.0) < 1.0
        if heading_crossing_y is not None and passer_turns_slowly:
            wait_y = HEADING_WEIGHT * heading_crossing_y + (1.0 - HEADING_WEIGHT) * wait_y
    return clamp_to_interceptor_zone(BLOCKING_LINE_X, wait_y)

def target_on_ball_trajectory(ball, robot):
    """Ball is rolling: find the point on its path that the robot reaches before the ball.

    Among all reachable points we take the one closest to the striker, because the ball
    is slowest there and we have the most time. If no point is reachable we take the one
    where we arrive least late.
    """
    ball_speed = math.hypot(ball.vx_mps, ball.vy_mps)
    unit_direction_x = ball.vx_mps / ball_speed
    unit_direction_y = ball.vy_mps / ball_speed
    if unit_direction_x < MIN_DIRECTION_X:
        return None

    # distance along the ball path until the ball reaches the blocking line
    distance_to_blocking_line = (BLOCKING_LINE_X - ball.x_m) / unit_direction_x
    if distance_to_blocking_line <= 0:
        return None   # the ball has already passed the blocking line

    furthest_reachable_point = None
    least_late_point = None
    least_lateness = math.inf

    for distance_along_path in np.arange(0.0, distance_to_blocking_line, TRAJECTORY_SAMPLE_DISTANCE):
        point_x = ball.x_m + distance_along_path * unit_direction_x
        point_y = ball.y_m + distance_along_path * unit_direction_y

        if point_x < INTERCEPTOR_ZONE_MIN_X + ZONE_SAFETY_MARGIN:
            continue   # this part of the path is not inside our zone yet
        if abs(point_y) > FIELD_HALF_WIDTH - ZONE_SAFETY_MARGIN:
            break      # the ball leaves the field here, later points are out as well

        # constant ball speed is assumed: friction makes the real ball slower,
        # so the real ball_time is longer and this estimate is on the safe side
        ball_time = distance_along_path / ball_speed
        distance_robot_to_point = math.hypot(point_x - robot.x_m, point_y - robot.y_m)
        robot_time = distance_robot_to_point / MAX_SPEED + ROBOT_REACTION_TIME
        lateness = robot_time - ball_time   # negative = robot is there first

        if lateness <= 0:
            furthest_reachable_point = (point_x, point_y)   # overwritten on purpose: keeps the furthest one
        if lateness < least_lateness:
            least_lateness = lateness
            least_late_point = (point_x, point_y)

    chosen_point = furthest_reachable_point or least_late_point
    if chosen_point is None:
        return None
    return clamp_to_interceptor_zone(*chosen_point)

# moving the robot
def velocity_towards(robot, target_x, target_y):
    """P-controller in 2D: speed grows with the distance, capped at MAX_SPEED.

    The cap is applied to the length of the velocity vector, not to each axis,
    so the robot drives in a straight line towards the target.
    """
    error_x = target_x - robot.x_m
    error_y = target_y - robot.y_m
    distance_to_target = math.hypot(error_x, error_y)
    if distance_to_target < POSITION_TOLERANCE:
        return 0.0, 0.0
    speed = min(POSITION_GAIN * distance_to_target, MAX_SPEED)
    return speed * error_x / distance_to_target, speed * error_y / distance_to_target

AREA_BRAKE_MARGIN = 0.06          # m, the robot centre may get this close to the zone border
AREA_BRAKE_DECELERATION = 2.5     # m/s^2, braking we can rely on (the simulated robot reaches about 3)

def limit_axis_velocity(position, measured_velocity, commanded_velocity, low, high):
    """Cap the velocity on one axis so that the robot can always stop before low / high."""
    room_to_high = high - position
    room_to_low = position - low
    if room_to_high <= 0.0:
        return min(commanded_velocity, -0.5)      # already past the soft border: push back inside
    if room_to_low <= 0.0:
        return max(commanded_velocity, 0.5)
    # braking distance v^2 / (2a) must fit into the remaining room
    max_speed_to_high = math.sqrt(2.0 * AREA_BRAKE_DECELERATION * room_to_high)
    max_speed_to_low = math.sqrt(2.0 * AREA_BRAKE_DECELERATION * room_to_low)
    commanded_velocity = min(max(commanded_velocity, -max_speed_to_low), max_speed_to_high)
    # the robot already moves faster than it can brake (e.g. it slides sideways while turning): brake hard
    if measured_velocity is not None and measured_velocity > max_speed_to_high:
        commanded_velocity = -MAX_SPEED
    if measured_velocity is not None and measured_velocity < -max_speed_to_low:
        commanded_velocity = MAX_SPEED
    return commanded_velocity

def keep_inside_zone(robot, velocity_x, velocity_y):
    """Applied to every move command: the robot can always brake before it leaves its zone."""
    velocity_x = limit_axis_velocity(robot.x_m, robot.vx_mps, velocity_x,
                                     INTERCEPTOR_ZONE_MIN_X + AREA_BRAKE_MARGIN,
                                     INTERCEPTOR_ZONE_MAX_X - AREA_BRAKE_MARGIN)
    velocity_y = limit_axis_velocity(robot.y_m, robot.vy_mps, velocity_y,
                                     -FIELD_HALF_WIDTH + AREA_BRAKE_MARGIN,
                                     FIELD_HALF_WIDTH - AREA_BRAKE_MARGIN)
    return velocity_x, velocity_y

# turning the robot
def rad_towards(robot, ball):
    """ helping function to calculate the heading direction for the interceptor """
    TOLERANCE = math.radians(3)
    K_P = 4.0 # parameter to set how much an error angle should be corrected
    MAX_W = 3.0 
    dx = ball.x_m - robot.x_m
    dy = ball.y_m - robot.y_m
    target_angle = math.atan2(dy, dx)
    err = target_angle - robot.heading_rad
    err_wrapped_to_pi = (err + math.pi) % (2 * math.pi) - math.pi

    if abs(err_wrapped_to_pi) < TOLERANCE: 
        return 0.0
    else:
        return max(-MAX_W, min(MAX_W, K_P * err_wrapped_to_pi))
    

class InterceptorStrategy:
    """Control yellow robot 1 and intercept the pass."""

    def __init__(self):
        self.reset()

    def reset(self, seed=None) -> None:
        # counts how many frames in a row the ball has been rolling towards the striker side
        self.ball_moving_frames = 0

    def decide(self, state: WorldState, config: TeamConfig) -> Mapping[int, RobotIntent]:
        if not config.controlled_robot_ids:
            return {}

        robot_id = config.controlled_robot_ids[0]
        robot = state.robots_yellow.get(robot_id)
        if robot is None:
            return {}

        ball = state.ball
        if ball is None or ball.vx_mps is None:
            return {robot_id: RobotIntent()}   # no ball information: stand still

        ball_speed = math.hypot(ball.vx_mps, ball.vy_mps)
        self.update_ball_moving_frames(ball)
        # The interception rule only checks the distance robot centre <-> ball centre (< 0.15 m),
        # so a slow ball lying just behind our zone line can still be won from inside the zone.
        ball_reachable = INTERCEPTOR_ZONE_MIN_X - LINE_REACH < ball.x_m < INTERCEPTOR_ZONE_MAX_X + LINE_REACH
        if ball_speed < SLOW_BALL_MAX_SPEED and ball_reachable: # drive towards ball when slowed down
            ball_x = float(np.clip(ball.x_m, INTERCEPTOR_ZONE_MIN_X + LINE_MARGIN, INTERCEPTOR_ZONE_MAX_X - LINE_MARGIN))
            ball_y = float(np.clip(ball.y_m, -FIELD_HALF_WIDTH + LINE_MARGIN, FIELD_HALF_WIDTH - LINE_MARGIN))
            vx, vy = velocity_towards(robot, ball_x, ball_y)
            vx, vy = keep_inside_zone(robot, vx, vy)
            angular_velocity = rad_towards(robot, ball)
            return {robot_id: RobotIntent(
                vx_mps = vx,
                vy_mps = vy,
                angular_velocity_rad_s=angular_velocity,
                dribbler = True
            )}

        passer = state.robots_blue.get(0)
        striker = state.robots_blue.get(1)

        target = self.choose_target(ball, robot, passer, striker)
        if target is None:
            # fallback, e.g. the ball has already passed us: follow the ball's y inside the zone
            target = clamp_to_interceptor_zone(robot.x_m, ball.y_m)

        velocity_x, velocity_y = velocity_towards(robot, *target)
        velocity_x, velocity_y = keep_inside_zone(robot, velocity_x, velocity_y)
        angular_velocity = rad_towards(robot, ball)
        return {robot_id: RobotIntent(vx_mps=velocity_x, vy_mps=velocity_y, angular_velocity_rad_s=angular_velocity, dribbler=True)}

    def update_ball_moving_frames(self, ball):
        """Count consecutive frames in which the ball rolls towards the striker side."""
        ball_speed = math.hypot(ball.vx_mps, ball.vy_mps)
        rolling_towards_striker = ball_speed > BALL_MOVING_MIN_SPEED and ball.vx_mps > 0
        if rolling_towards_striker:
            self.ball_moving_frames += 1
        else:
            self.ball_moving_frames = 0

    def choose_target(self, ball, robot, passer, striker):
        """Pick the target point. The first phase that gives a valid target wins."""
        # Phase 2: the ball is clearly rolling -> its measured velocity is the best information
        if self.ball_moving_frames >= BALL_MOVING_CONFIRM_FRAMES:
            target = target_on_ball_trajectory(ball, robot)
            if target is not None:
                return target
        
        if striker is not None:
            return target_while_waiting(ball, passer, striker)

        return None

# =====================================================================
# Dynamic Angle-Narrowing & Striker-Reading Goalkeeper (Yellow 0)
# =====================================================================

GK_MAX_SPEED = 2.0                # m/s, full MotionLimits linear speed
GK_MAX_OMEGA = 3.0                # rad/s, full MotionLimits angular speed
GK_CLEAR_KICK_SPEED = 5.0         # m/s, punch rebounds / loose balls out of the box

GK_KP_POSITION = 5.8              # PD proportional gain for smooth guard positioning
GK_KD_POSITION = 0.30             # PD derivative damping against overshoot
GK_KP_REFLEX = 8.5                # High-urgency gain when an active shot is flying
GK_KD_REFLEX = 0.22
GK_DEADBAND_M = 0.015             # m, position tolerance (1.5 cm)

# Safe box bounds relative to goal_x = +4.5 m (GOALKEEPER_AREA is 3.5 < x < 4.7)
GK_MIN_OFFSET_FROM_GOAL_M = 0.16  # x <= 4.34 m -> never clips goalposts at (4.50, +/-0.50)
GK_MAX_ADVANCE_FROM_GOAL_M = 0.78 # x >= 3.72 m -> 22 cm inside x = 3.50 (0 Out-of-Area!)
GK_STANDBY_OFFSET_M = 0.22        # x = 4.28 m when ball is still in left half
GK_MIN_BALL_STANDOFF_M = 0.55     # base reaction cushion against stationary striker (m)
GK_CHARGE_STANDOFF_GAIN = 0.32    # extra retreat cushion per m/s of charging striker speed!
GK_MAX_Y_OUT_M = 1.05             # max lateral reach when stepped out in front of goalposts

# Shot, sweep & striker-reading thresholds
GK_SHOT_MIN_VX_MPS = 0.65         # m/s toward goal when ball is free from striker
GK_RELEASED_SHOT_SPEED = 2.15     # m/s (> max robot speed 2.0 -> guaranteed real kick, not dribble!)
GK_DRIBBLE_ATTACH_DIST_M = 0.24   # m, closer than this & <= 2.15 m/s = striker still dribbling
GK_SHOT_GOAL_MARGIN_M = 0.22      # m extra margin around goal posts for shot detection
GK_SWEEP_MAX_BALL_SPEED = 1.10    # m/s, slow ball inside box (not rolling away) -> sweep clear
GK_STRIKER_READ_DIST_M = 0.38     # m, max striker-to-ball distance to trust striker heading
GK_MAX_AIM_BLEND = 0.45           # max weight shifted toward striker's aiming ray

def _wrap_pi(angle: float) -> float:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def _find_closest_attacker(state: WorldState, config: TeamConfig, ball_x: float, ball_y: float):
    """Return the opposing robot closest to the ball (typically Blue 1 Striker)."""
    opponents = (
        state.robots_blue if config.team == TeamColor.YELLOW else state.robots_yellow
    )
    if not opponents:
        return None
    return min(
        opponents.values(),
        key=lambda r: math.hypot(r.x_m - ball_x, r.y_m - ball_y),
    )


def _clamp_goalie_pose(
    tx: float, ty: float, goal_x: float, half_goal_w: float
) -> tuple[float, float]:
    """Clamp canonical target (goal at +goal_x) strictly inside safe goalkeeper bounds."""
    min_x = goal_x - GK_MAX_ADVANCE_FROM_GOAL_M   # 3.72 m (safe margin to 3.50 m border)
    max_x = goal_x - GK_MIN_OFFSET_FROM_GOAL_M    # 4.34 m (safe margin to 4.50 m goalposts)
    clamped_x = float(np.clip(tx, min_x, max_x))

    near_line = clamped_x > (goal_x - 0.20)
    max_y = (half_goal_w - 0.04) if near_line else GK_MAX_Y_OUT_M
    clamped_y = float(np.clip(ty, -max_y, max_y))
    return clamped_x, clamped_y


def _apply_goalie_zone_shield(
    rx: float, ry: float, vx_canon: float, vy_canon: float, goal_x: float, half_wid: float
) -> tuple[float, float]:
    """Kinematic braking shield: guarantees inertia never carries Goalie across x=3.5 or y=+/-3.0."""
    # Front border is at canonical x = goal_x - 1.0 (= 3.50 m). Start braking smoothly before 3.60 m.
    front_stop_line = goal_x - 0.90  # 3.60 m (10 cm inside the 3.50 m foul line)
    if vx_canon < 0.0:
        dist_front = rx - front_stop_line
        if dist_front <= 0.0:
            vx_canon = 2.5 * (-dist_front)  # Active gentle push back inside if drifted past 3.60 m
        else:
            max_out_speed = math.sqrt(2.0 * 3.2 * dist_front)
            vx_canon = max(vx_canon, -max_out_speed)

    # Back border near goal line / posts (canonical x = 4.36 m)
    back_stop_line = goal_x - 0.14  # 4.36 m
    if vx_canon > 0.0:
        dist_back = back_stop_line - rx
        if dist_back <= 0.0:
            vx_canon = -2.5 * (-dist_back)
        else:
            max_back_speed = math.sqrt(2.0 * 3.2 * dist_back)
            vx_canon = min(vx_canon, max_back_speed)

    # Top / bottom field borders (|y| < 3.0 m, keep inside |y| <= 2.80 m)
    y_limit = half_wid - 0.20
    if ry > y_limit - 0.30 and vy_canon > 0.0:
        dist_top = max(0.0, y_limit - ry)
        vy_canon = min(vy_canon, math.sqrt(2.0 * 3.2 * dist_top))
    elif ry < -(y_limit - 0.30) and vy_canon < 0.0:
        dist_bot = max(0.0, ry + y_limit)
        vy_canon = max(vy_canon, -math.sqrt(2.0 * 3.2 * dist_bot))

    return vx_canon, vy_canon


def _cone_bisector_target(
    bx: float,
    by: float,
    goal_x: float,
    half_goal_w: float,
    striker_approach_vx: float = 0.0,
) -> tuple[float, float, float, float]:
    """Compute angle-narrowing position that retreats smoothly if a striker charges too close."""
    dx = max(goal_x - bx, 0.08)
    dy1 = -half_goal_w - by
    dy2 = half_goal_w - by
    d1 = math.hypot(dx, dy1)
    d2 = math.hypot(dx, dy2)

    u1x, u1y = dx / d1, dy1 / d1
    u2x, u2y = dx / d2, dy2 / d2

    bis_x, bis_y = u1x + u2x, u1y + u2y
    bis_norm = max(math.hypot(bis_x, bis_y), 1e-6)
    bis_x /= bis_norm
    bis_y /= bis_norm

    s_goal = dx / max(bis_x, 1e-6)
    anchor_y = float(np.clip(by + s_goal * bis_y, -half_goal_w, half_goal_w))

    # Step out when threat enters zone, BUT keep dynamic reaction cushion as striker closes in!
    threat = float(np.clip((bx - 0.8) / (3.2 - 0.8), 0.0, 1.0))
    desired_depth = 0.20 + 0.56 * threat

    dynamic_standoff = GK_MIN_BALL_STANDOFF_M + GK_CHARGE_STANDOFF_GAIN * max(
        0.0, striker_approach_vx
    )
    max_safe_depth = max(GK_MIN_OFFSET_FROM_GOAL_M, s_goal - dynamic_standoff)
    depth = min(desired_depth, max_safe_depth)

    cone_x = goal_x - depth * bis_x
    cone_y = anchor_y - depth * bis_y
    cone_x, cone_y = _clamp_goalie_pose(cone_x, cone_y, goal_x, half_goal_w)

    frac = float(np.clip((cone_x - bx) / dx, 0.0, 1.0))
    low_y = by + frac * (-half_goal_w - by)
    high_y = by + frac * (half_goal_w - by)
    return cone_x, cone_y, min(low_y, high_y), max(low_y, high_y)

def _blend_striker_heading(
    cone_x: float,
    cone_y: float,
    low_cone_y: float,
    high_cone_y: float,
    bx: float,
    by: float,
    striker_x: float,
    striker_y: float,
    striker_dir_x: float,
    striker_dir_y: float,
    striker_infrared: bool,
    goal_x: float,
    half_goal_w: float,
) -> float:
    """Shift target y toward where the striker's front kicker is pointing before the shot."""
    dist_sb = math.hypot(bx - striker_x, by - striker_y)
    if dist_sb > GK_STRIKER_READ_DIST_M or striker_dir_x <= 0.20:
        return cone_y

    y_aim_goal = by + ((goal_x - bx) / striker_dir_x) * striker_dir_y
    if abs(y_aim_goal) > half_goal_w + 0.25:
        return cone_y

    y_aim_plane = by + ((cone_x - bx) / striker_dir_x) * striker_dir_y
    margin = 0.04
    clamped_aim_y = float(
        np.clip(y_aim_plane, low_cone_y + margin, high_cone_y - margin)
        if (high_cone_y - low_cone_y) > 2 * margin
        else cone_y
    )

    proximity = float(
        np.clip(1.0 - (dist_sb - 0.11) / (GK_STRIKER_READ_DIST_M - 0.11), 0.0, 1.0)
    )
    weight = GK_MAX_AIM_BLEND * proximity
    if striker_infrared:
        weight = min(0.52, weight + 0.10)

    return (1.0 - weight) * cone_y + weight * clamped_aim_y


def _shot_intercept_target(
    rx: float,
    ry: float,
    bx: float,
    by: float,
    bvx: float,
    bvy: float,
    goal_x: float,
    half_goal_w: float,
) -> tuple[float, float]:
    """Compute shortest perpendicular intercept on an incoming shot ray inside safe bounds."""
    b_speed = math.hypot(bvx, bvy)
    ux, uy = bvx / b_speed, bvy / b_speed

    s = (rx - bx) * ux + (ry - by) * uy
    if s > 0.04:
        px = bx + s * ux
        py = by + s * uy
        min_x = goal_x - GK_MAX_ADVANCE_FROM_GOAL_M
        max_x = goal_x - GK_MIN_OFFSET_FROM_GOAL_M
        if min_x <= px <= max_x and abs(py) <= GK_MAX_Y_OUT_M:
            return _clamp_goalie_pose(px, py, goal_x, half_goal_w)

    line_x = goal_x - GK_MIN_OFFSET_FROM_GOAL_M
    t_line = (line_x - bx) / max(bvx, 1e-6)
    pred_y = by + bvy * max(0.0, t_line)
    return _clamp_goalie_pose(
        line_x,
        float(np.clip(pred_y, -(half_goal_w - 0.03), half_goal_w - 0.03)),
        goal_x,
        half_goal_w,
    )

""" 
class GoalkeeperStrategy: 
    #Dynamic cone-bisector, striker-reading, backpedaling, and zone-safe goalkeeper.

    def reset(self, seed=None) -> None:
        pass

    def decide(self, state: WorldState, config: TeamConfig) -> Mapping[int, RobotIntent]:
        if not config.controlled_robot_ids:
            return {}

        robot_id = config.controlled_robot_ids[0]
        robots = (
            state.robots_yellow
            if config.team == TeamColor.YELLOW
            else state.robots_blue
        )
        robot = robots.get(robot_id)
        ball = state.ball
        if robot is None or ball is None:
            return {robot_id: RobotIntent()}

        def_dir = -config.attack_direction_x  # +1 for Yellow (right goal), -1 for Blue
        goal_x = state.field.length_m / 2.0
        half_wid = state.field.width_m / 2.0
        half_goal_w = state.field.goal_width_m / 2.0

        rx = def_dir * robot.x_m
        ry = robot.y_m
        rvx = def_dir * (robot.vx_mps or 0.0)
        rvy = robot.vy_mps or 0.0

        bx = def_dir * ball.x_m
        by = ball.y_m
        bvx = def_dir * (ball.vx_mps or 0.0)
        bvy = ball.vy_mps or 0.0
        b_speed = math.hypot(bvx, bvy)

        striker = _find_closest_attacker(state, config, ball.x_m, ball.y_m)
        dist_striker_ball = (
            math.hypot(ball.x_m - striker.x_m, ball.y_m - striker.y_m)
            if striker is not None
            else math.inf
        )
        striker_vx_canon = (
            def_dir * (striker.vx_mps or 0.0) if striker is not None else 0.0
        )

        # Distinguish a real released shot from a striker still dribbling the ball!
        striker_dribbling = (
            dist_striker_ball <= GK_DRIBBLE_ATTACH_DIST_M
            and b_speed <= GK_RELEASED_SHOT_SPEED
        )

        urgent_reflex = False

        # --- Mode 1: Released shot flying toward our goal ---
        shot_on_goal = False
        if not striker_dribbling and bvx > GK_SHOT_MIN_VX_MPS and bx < goal_x:
            t_goal = (goal_x - bx) / bvx
            y_at_goal = by + bvy * t_goal
            if t_goal > 0.0 and abs(y_at_goal) <= half_goal_w + GK_SHOT_GOAL_MARGIN_M:
                shot_on_goal = True

        if shot_on_goal:
            tx, ty = _shot_intercept_target(
                rx, ry, bx, by, bvx, bvy, goal_x, half_goal_w
            )
            urgent_reflex = True

        # --- Mode 2: Slow free ball inside our safe box AND NOT rolling away ---
        elif (
            not striker_dribbling
            and (goal_x - GK_MAX_ADVANCE_FROM_GOAL_M + 0.04) < bx < (goal_x - 0.24)
            and abs(by) < 1.05
            and b_speed < GK_SWEEP_MAX_BALL_SPEED
            and bvx >= -0.10
        ):
            clear_dir_y = 0.45 if by >= 0.0 else -0.45
            if rx > bx + 0.05 and abs(ry - by) < 0.16:
                tx, ty = _clamp_goalie_pose(
                    bx - 0.04, by + 0.05 * clear_dir_y, goal_x, half_goal_w
                )
                urgent_reflex = True
            else:
                tx, ty = _clamp_goalie_pose(
                    bx + 0.16, by - 0.05 * clear_dir_y, goal_x, half_goal_w
                )

        # --- Mode 3: Cone Bisector + Retreat Cushion + Striker Heading Fusion ---
        elif bx >= 0.5:
            approach_speed = max(0.0, striker_vx_canon) if dist_striker_ball < 0.45 else 0.0
            cone_x, cone_y, low_y, high_y = _cone_bisector_target(
                bx, by, goal_x, half_goal_w, striker_approach_vx=approach_speed
            )
            if bvx < -0.25 and not striker_dribbling:
                cone_x = max(cone_x, goal_x - 0.35)

            if striker is not None and striker.heading_rad is not None and bvx >= -0.15:
                s_dir_x = def_dir * math.cos(striker.heading_rad)
                s_dir_y = math.sin(striker.heading_rad)
                ty_blended = _blend_striker_heading(
                    cone_x,
                    cone_y,
                    low_y,
                    high_y,
                    bx,
                    by,
                    def_dir * striker.x_m,
                    striker.y_m,
                    s_dir_x,
                    s_dir_y,
                    bool(striker.infrared),
                    goal_x,
                    half_goal_w,
                )
                tx, ty = _clamp_goalie_pose(cone_x, ty_blended, goal_x, half_goal_w)
            else:
                tx, ty = _clamp_goalie_pose(cone_x, cone_y, goal_x, half_goal_w)

        # --- Mode 4: Ball far away in left half -> calm deep standby ---
        else:
            standby_x = goal_x - GK_STANDBY_OFFSET_M
            standby_y = float(np.clip(by * 0.12, -0.32, 0.32))
            tx, ty = _clamp_goalie_pose(standby_x, standby_y, goal_x, half_goal_w)

        # --- PD Linear Velocity Control + Kinematic Zone Shield ---
        err_x = tx - rx
        err_y = ty - ry
        dist = math.hypot(err_x, err_y)
        if dist < GK_DEADBAND_M and math.hypot(rvx, rvy) < 0.15:
            vx_canon, vy_canon = 0.0, 0.0
        else:
            kp = GK_KP_REFLEX if urgent_reflex else GK_KP_POSITION
            kd = GK_KD_REFLEX if urgent_reflex else GK_KD_POSITION
            vx_canon = kp * err_x - kd * rvx
            vy_canon = kp * err_y - kd * rvy
            spd = math.hypot(vx_canon, vy_canon)
            if spd > GK_MAX_SPEED:
                scale = GK_MAX_SPEED / spd
                vx_canon *= scale
                vy_canon *= scale

        vx_canon, vy_canon = _apply_goalie_zone_shield(
            rx, ry, vx_canon, vy_canon, goal_x, half_wid
        )
        vx_world = def_dir * vx_canon
        vy_world = vy_canon

        # --- Ball-Facing Heading Control ---
        raw_ball_angle = math.atan2(by - ry, bx - rx)
        clamped_canon_angle = math.pi + float(
            np.clip(_wrap_pi(raw_ball_angle - math.pi), -1.25, 1.25)
        )
        desired_world_heading = (
            clamped_canon_angle
            if def_dir > 0
            else _wrap_pi(math.pi - clamped_canon_angle)
        )

        omega = 0.0
        if robot.heading_rad is not None:
            head_err = _wrap_pi(desired_world_heading - robot.heading_rad)
            omega = (
                0.0
                if abs(head_err) < math.radians(2.5)
                else float(np.clip(5.0 * head_err, -GK_MAX_OMEGA, GK_MAX_OMEGA))
            )

        # --- Safe Active Punch / Clear Kick ---
        facing_field = (
            robot.heading_rad is not None
            and (def_dir * math.cos(robot.heading_rad)) < -0.25
        )
        ball_in_front = bx < (rx - 0.02)
        dist_rb = math.hypot(bx - rx, by - ry)
        touching_front = bool(robot.infrared) or (
            dist_rb < 0.125
            and robot.heading_rad is not None
            and abs(
                _wrap_pi(
                    math.atan2(ball.y_m - robot.y_m, ball.x_m - robot.x_m)
                    - robot.heading_rad
                )
            )
            < math.radians(22)
        )
        kick_speed = (
            GK_CLEAR_KICK_SPEED
            if (facing_field and ball_in_front and touching_front)
            else 0.0
        )

        return {
            robot_id: RobotIntent(
                vx_mps=vx_world,
                vy_mps=vy_world,
                angular_velocity_rad_s=omega,
                kick_speed_mps=kick_speed,
                dribbler=False,
            )
        }
        """