"""Yellow team strategies for Exercise 3: the goalkeeper and the interceptor."""

from typing import Mapping

from ssl_strategy_api import RobotIntent, TeamConfig, WorldState
from ssl_strategy_api.strategies.goalkeeper import GoalkeeperStrategy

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
USE_PASSER_HEADING = True                 # read the kick direction from the passer's heading
WAIT_IN_MIDDLE_OF_PASSING_LANES = True     # False = old behaviour: wait on the ball-striker line
KICK_READY_MAX_DISTANCE = 0.15            # m, ball centre this close to the passer centre = at the kicker
KICK_READY_MAX_ANGLE = math.radians(20)   # ball must lie within this angle in front of the passer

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


""" class GoalkeeperStrategy:
    #Control yellow robot 0 and defend the goal.

    def reset(self, seed=None) -> None:
        pass

    def decide(self, state: WorldState, config: TeamConfig) -> Mapping[int, RobotIntent]:
        return {robot_id: RobotIntent() for robot_id in config.controlled_robot_ids} """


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
        ball_inside_zone = INTERCEPTOR_ZONE_MIN_X < ball.x_m < INTERCEPTOR_ZONE_MAX_X
        if ball_speed < SLOW_BALL_MAX_SPEED and ball_inside_zone: # drive towards ball when slowed down
            ball_x, ball_y = clamp_to_interceptor_zone(ball.x_m, ball.y_m)
            vx, vy = velocity_towards(robot, ball_x, ball_y)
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

        # Phase 1a: the ball is still at the passer -> anticipate the kick from its heading
        if USE_PASSER_HEADING and passer is not None:
            target = target_on_passer_heading(passer, ball)
            if target is not None:
                return target
        
        # Phase 1b: kick direction not known yet -> wait in a good spot
        if striker is not None:
            if WAIT_IN_MIDDLE_OF_PASSING_LANES:
                return target_in_middle_of_passing_lanes(ball, striker)
            return target_on_ball_striker_line(ball, striker)

        return None


class GoalkeeperStrategy:
    """Control yellow robot 0 and defend the goal."""

    def reset(self, seed=None) -> None:
        pass

    def decide(self, state: WorldState, config: TeamConfig) -> Mapping[int, RobotIntent]:
        return {robot_id: RobotIntent() for robot_id in config.controlled_robot_ids}


