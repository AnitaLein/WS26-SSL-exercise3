"""Automated benchmark suite for Yellow 1 (InterceptorStrategy) with physical Blue robots.

Usage:
    python -m ssl_strategy_api.testing.run_test_interceptor [OPTIONS]

Options:
    --scenario {all,straight,diagonal,fake_dribble,lead_pass,cross_lead,quick_snap,sideline_razor}
        Test scenario to run (default: all).
        - straight       : Passer approaches behind ball and plays a straight pass (similar y).
        - diagonal       : Passer turns WITH ball on dribbler to a random steep angle and shoots immediately.
        - fake_dribble   : Passer dribbles >= 1.15 m upward (+y) at MAX SPEED (2.0 m/s), stops, turns, shoots.
        - lead_pass      : Passer passes ahead into space; Striker sprints there and stops at target spot.
        - cross_lead     : Passer & Striker move parallel in the same y-direction, then cross-field lead pass.
        - quick_snap     : Immediate fast snap pass (~0.4 s) while Interceptor starts offset.
        - sideline_razor : Tight pass right along the y = +/-2.80 m sideline border.
        - all            : Runs all 7 scenarios in sequence.

    --interceptor-strategy MODULE:CLASS
        Optional override for Yellow 1 strategy
        (default: ssl_strategy_api.strategies.exercise3_yellow:InterceptorStrategy).

    --episodes INT
        Number of trials per scenario (default: 100).

    --seed INT
        Base random seed for reproducibility; episode i uses seed + i (default: 42).

    --render
        Open the rSoccer visualization window in 1x real-time (default: off).

Output Metrics:
    Attempt : Ball physically kicked out of PASSER_AREA (x > -1.5 m).
    Intrcpt : Official interceptions (<0.15 m & <=0.4 m/s rel. speed for 10 steps).
    Deflect : Touched the ball (<0.18 m) and prevented crossing x = 1.5 m (without 10-step hold).
    Through : Ball crossed x = 1.5 m into STRIKER_AREA.
    OoA     : Yellow 1 out-of-area entries (|x| >= 1.5 m or |y| >= 3.0 m).
    Crash   : Collisions caused by Yellow (>1.5 m/s projected impact).
    Avg T   : Mean time from physical pass release to official interception.

Examples:
    # Full headless benchmark (100 trials per scenario)
    python -m ssl_strategy_api.testing.run_test_interceptor --scenario all --episodes 100

    # Watch 5 fake_dribble trials live in real-time
    python -m ssl_strategy_api.testing.run_test_interceptor --scenario fake_dribble --episodes 5 --render

    # Watch 5 diagonal dribbler-turn trials live
    python -m ssl_strategy_api.testing.run_test_interceptor --scenario diagonal --episodes 5 --render
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import math
import time

import numpy as np

from ssl_strategy_api.adapters.rsoccer import to_rsoccer_commands
from ssl_strategy_api.helpers import CrashFoulTracker
from ssl_strategy_api.models import RobotIntent, RobotState, TeamColor, TeamConfig, WorldState
from ssl_strategy_api.run_demos.run_rsoccer_exercise1 import _load_strategy
from ssl_strategy_api.run_demos.run_rsoccer_exercise3 import (
    INTERCEPTOR_AREA,
    PASSER_AREA,
    POSSESSION_DISTANCE_M,
    POSSESSION_RELATIVE_SPEED_MPS,
    POSSESSION_STEPS,
    STEP_SECONDS,
    STRIKER_AREA,
    Exercise3Env,
    inside_area,
)
from ssl_strategy_api.strategies.exercise3_yellow import InterceptorStrategy
from ssl_strategy_api.testing.benchmark_logger import BenchmarkRecord, log_benchmark

DT = STEP_SECONDS  # 0.025 s (40 Hz)
MAX_EPISODE_STEPS = int(9.0 / DT)  # 9.0 s max per trial
MAX_ROBOT_SPEED = 2.0
TOUCH_DIST_M = 0.18

PASSER_CFG = TeamConfig(TeamColor.BLUE, (0,), 1)
STRIKER_CFG = TeamConfig(TeamColor.BLUE, (1,), 1)
GOALIE_CFG = TeamConfig(TeamColor.YELLOW, (0,), -1)
INTERCEPTOR_CFG = TeamConfig(TeamColor.YELLOW, (1,), -1)

ALL_SCENARIOS = [
    "straight",
    "diagonal",
    "fake_dribble",
    "lead_pass",
    "cross_lead",
    "quick_snap",
    "sideline_razor",
]


@dataclass
class ScenarioStats:
    trials: int = 0
    pass_attempted: int = 0
    official_interceptions: int = 0
    deflected_only: int = 0
    passed_through: int = 0
    oob_sideline: int = 0
    oob_endline: int = 0
    yellow_ooa_events: int = 0
    yellow_crash_fouls: int = 0
    blue_crash_fouls: int = 0
    intercept_times_s: list[float] = field(default_factory=list)

    def summary_row(self, name: str) -> str:
        n = max(self.trials, 1)
        avg_t = (
            f"{np.mean(self.intercept_times_s):.2f}s"
            if self.intercept_times_s
            else "  -  "
        )
        return (
            f"{name:<15} | {self.trials:>4} | "
            f"{100 * self.pass_attempted / n:>6.1f}% | "
            f"{100 * self.official_interceptions / n:>6.1f}% | "
            f"{100 * self.deflected_only / n:>6.1f}% | "
            f"{100 * self.passed_through / n:>6.1f}% | "
            f"{self.yellow_ooa_events:>4} | "
            f"{self.yellow_crash_fouls:>5} | {avg_t:>6}"
        )


def _wrap_angle(angle: float) -> float:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def _get_rsim(env: Exercise3Env):
    sim = getattr(env, "rsim", None) or getattr(env.unwrapped, "rsim", None)
    if sim is None:
        raise RuntimeError("Could not access rsim on Exercise3Env.")
    return sim


def _sync_world_state(env: Exercise3Env) -> WorldState:
    sim = _get_rsim(env)
    env.last_frame = None
    env.frame = sim.get_frame()
    return env._frame_to_observations()


def _set_ball(
    env: Exercise3Env, x: float, y: float, vx: float = 0.0, vy: float = 0.0
) -> WorldState:
    sim = _get_rsim(env)
    frame = sim.get_frame()
    frame.ball.x = float(x)
    frame.ball.y = float(y)
    frame.ball.v_x = float(vx)
    frame.ball.v_y = float(vy)
    sim.reset(frame)
    return _sync_world_state(env)


def _set_robot(
    env: Exercise3Env,
    is_blue: bool,
    robot_id: int,
    x: float,
    y: float,
    theta_deg: float = 0.0,
) -> WorldState:
    sim = _get_rsim(env)
    frame = sim.get_frame()
    robots = frame.robots_blue if is_blue else frame.robots_yellow
    if robot_id in robots:
        r = robots[robot_id]
        r.x = float(x)
        r.y = float(y)
        r.theta = float(theta_deg)
        r.v_x = 0.0
        r.v_y = 0.0
        r.v_theta = 0.0
        sim.reset(frame)
    return _sync_world_state(env)


def _clamp_passer_vel(robot: RobotState, vx: float, vy: float) -> tuple[float, float]:
    """Keep Blue 0 safely inside PASSER_AREA (-3.5 < x < -1.5, -3.0 < y < 3.0)."""
    if robot.x_m <= PASSER_AREA[0] + 0.12 and vx < 0:
        vx = 0.0
    elif robot.x_m >= PASSER_AREA[1] - 0.12 and vx > 0:
        vx = 0.0
    if robot.y_m <= PASSER_AREA[2] + 0.12 and vy < 0:
        vy = 0.0
    elif robot.y_m >= PASSER_AREA[3] - 0.12 and vy > 0:
        vy = 0.0
    return vx, vy


class _ScriptedBluePlay:
    """Physical controller for Blue 0 (Passer) and Blue 1 (Striker) per test scenario."""

    def __init__(
        self,
        scenario: str,
        target_x: float,
        target_y: float,
        pass_speed: float,
        dribble_stop_y: float = 0.0,
        run_dir: float = 1.0,
        striker_start_delay_steps: int = 0,
    ) -> None:
        self.scenario = scenario
        self.target_x = target_x
        self.target_y = target_y
        self.pass_speed = pass_speed
        self.dribble_stop_y = dribble_stop_y
        self.run_dir = run_dir
        self.striker_start_delay_steps = striker_start_delay_steps

        if scenario in ("fake_dribble", "cross_lead"):
            self.phase = "dribble_run"
        elif scenario == "diagonal":
            self.phase = "dribbler_turn"
        else:
            self.phase = "approach_and_shoot"

        self.brake_counter = 0
        self.grip_steps = 0
        self.shot_completed = False

    def _dribbler_turn_and_shoot(
        self, b0: RobotState, ball_x: float, ball_y: float, ball_speed: float
    ) -> RobotIntent:
        """Carry ball on dribbler while rotating to target angle, then fire immediately."""
        heading = b0.heading_rad or 0.0
        dx_t = self.target_x - ball_x
        dy_t = self.target_y - ball_y
        aim_angle = math.atan2(dy_t, dx_t)
        head_err = _wrap_angle(aim_angle - heading)

        rbx = ball_x - b0.x_m
        rby = ball_y - b0.y_m
        dist_rb = math.hypot(rbx, rby)
        ball_angle_err = _wrap_angle(math.atan2(rby, rbx) - heading)

        # Brief grip lock before spinning so ball stays attached to dribbler
        if self.grip_steps < 6:
            self.grip_steps += 1
            vx = 0.30 * math.cos(heading)
            vy = 0.30 * math.sin(heading)
            vx, vy = _clamp_passer_vel(b0, vx, vy)
            return RobotIntent(vx_mps=vx, vy_mps=vy, dribbler=True)

        # If ball slipped off the front face, fall back to clean behind-ball approach
        if dist_rb > 0.17 or abs(ball_angle_err) > 0.55:
            self.phase = "approach_and_shoot"
            return self._approach_and_shoot(b0, ball_x, ball_y)

        # Aligned -> shoot immediately!
        if abs(head_err) < 0.065 and (b0.infrared or dist_rb < 0.135):
            vx = 0.75 * math.cos(aim_angle)
            vy = 0.75 * math.sin(aim_angle)
            vx, vy = _clamp_passer_vel(b0, vx, vy)
            return RobotIntent(
                vx_mps=vx,
                vy_mps=vy,
                angular_velocity_rad_s=float(np.clip(5.0 * head_err, -2.0, 2.0)),
                kick_speed_mps=self.pass_speed,
                dribbler=False,
            )

        # Rotate smoothly while pushing gently into ball so dribbler carries it around
        omega = float(np.clip(3.2 * head_err, -1.8, 1.8))
        vx = 0.24 * math.cos(heading) + 1.5 * (rbx - 0.105 * math.cos(heading))
        vy = 0.24 * math.sin(heading) + 1.5 * (rby - 0.105 * math.sin(heading))
        vx, vy = _clamp_passer_vel(b0, vx, vy)
        return RobotIntent(
            vx_mps=vx,
            vy_mps=vy,
            angular_velocity_rad_s=omega,
            dribbler=True,
        )

    def _approach_and_shoot(
        self, b0: RobotState, ball_x: float, ball_y: float
    ) -> RobotIntent:
        """Arc cleanly behind ball along (Ball -> Target) line, align, and kick."""
        heading = b0.heading_rad or 0.0
        dx_t = self.target_x - ball_x
        dy_t = self.target_y - ball_y
        dist_bt = max(math.hypot(dx_t, dy_t), 1e-6)
        ux, uy = dx_t / dist_bt, dy_t / dist_bt
        aim_angle = math.atan2(uy, ux)

        rbx = ball_x - b0.x_m
        rby = ball_y - b0.y_m
        dist_rb = max(math.hypot(rbx, rby), 1e-6)

        pos_err = _wrap_angle(math.atan2(rby, rbx) - aim_angle)
        head_err = _wrap_angle(aim_angle - heading)
        omega = float(np.clip(6.0 * head_err, -3.0, 3.0))

        # Behind ball & aligned -> step into ball and trigger kick
        if abs(pos_err) < 0.24 and abs(head_err) < 0.085 and dist_rb < 0.30:
            vx = 1.05 * ux + 2.0 * (rbx - 0.095 * ux)
            vy = 1.05 * uy + 2.0 * (rby - 0.095 * uy)
            vx, vy = _clamp_passer_vel(b0, vx, vy)
            can_kick = bool(b0.infrared) or dist_rb < 0.13
            return RobotIntent(
                vx_mps=vx,
                vy_mps=vy,
                angular_velocity_rad_s=omega,
                kick_speed_mps=self.pass_speed if can_kick else 0.0,
                dribbler=False,
            )

        # Move to standoff point 0.22 m behind the ball (with lateral detour if in front)
        standoff = 0.22
        ax = ball_x - standoff * ux
        ay = ball_y - standoff * uy
        if dist_rb < 0.27 and abs(pos_err) >= 0.24:
            side_sign = -1.0 if pos_err > 0 else 1.0
            ax += side_sign * (-uy) * 0.24
            ay += side_sign * ux * 0.24

        ax = float(np.clip(ax, PASSER_AREA[0] + 0.12, PASSER_AREA[1] - 0.14))
        ay = float(np.clip(ay, PASSER_AREA[2] + 0.12, PASSER_AREA[3] - 0.12))

        dx_a = ax - b0.x_m
        dy_a = ay - b0.y_m
        dist_a = math.hypot(dx_a, dy_a)
        spd = min(1.9, 4.5 * dist_a) if dist_a > 0.01 else 0.0
        vx = spd * dx_a / max(dist_a, 1e-6)
        vy = spd * dy_a / max(dist_a, 1e-6)
        vx, vy = _clamp_passer_vel(b0, vx, vy)
        return RobotIntent(vx_mps=vx, vy_mps=vy, angular_velocity_rad_s=omega)

    def passer_intent(self, state: WorldState) -> RobotIntent:
        b0 = state.robots_blue.get(0)
        ball = state.ball
        if b0 is None or ball is None or self.shot_completed:
            return RobotIntent()

        ball_speed = math.hypot(ball.vx_mps or 0.0, ball.vy_mps or 0.0)
        dist_rb = math.hypot(ball.x_m - b0.x_m, ball.y_m - b0.y_m)

        # Once ball has been kicked away toward midfield, Passer stops cleanly
        if (ball.x_m > PASSER_AREA[1] and (ball.vx_mps or 0.0) > 0.5) or (
            ball_speed > 1.8 and dist_rb > 0.22 and (ball.vx_mps or 0.0) > 0.6
        ):
            self.shot_completed = True
            return RobotIntent()

        if self.phase == "dribble_run":
            reached = (
                b0.y_m >= self.dribble_stop_y
                if self.run_dir > 0
                else b0.y_m <= self.dribble_stop_y
            )
            if reached:
                self.phase = "brake"
                self.brake_counter = 0
            else:
                desired_heading = (math.pi / 2.0) if self.run_dir > 0 else (-math.pi / 2.0)
                head_err = _wrap_angle(desired_heading - (b0.heading_rad or 0.0))
                vx = float(np.clip(3.0 * (ball.x_m - b0.x_m), -0.6, 0.6))
                vy = MAX_ROBOT_SPEED * self.run_dir  # Full 2.0 m/s vertical dribble!
                vx, vy = _clamp_passer_vel(b0, vx, vy)
                return RobotIntent(
                    vx_mps=vx,
                    vy_mps=vy,
                    angular_velocity_rad_s=float(np.clip(5.0 * head_err, -3.0, 3.0)),
                    dribbler=True,
                )

        if self.phase == "brake":
            self.brake_counter += 1
            if self.brake_counter >= 12:
                self.phase = (
                    "dribbler_turn" if dist_rb < 0.15 else "approach_and_shoot"
                )
            return RobotIntent(vx_mps=0.0, vy_mps=0.0, dribbler=True)

        if self.phase == "dribbler_turn":
            return self._dribbler_turn_and_shoot(b0, ball.x_m, ball.y_m, ball_speed)

        return self._approach_and_shoot(b0, ball.x_m, ball.y_m)

    def striker_intent(self, state: WorldState, step: int) -> RobotIntent:
        """Move Blue 1 to (target_x, target_y) and stop cleanly at the reception spot."""
        b1 = state.robots_blue.get(1)
        ball = state.ball
        if b1 is None or ball is None:
            return RobotIntent()

        desired_heading = math.pi
        if ball is not None:
            desired_heading = math.atan2(ball.y_m - b1.y_m, ball.x_m - b1.x_m)
        omega = float(
            np.clip(4.0 * _wrap_angle(desired_heading - (b1.heading_rad or math.pi)), -3.0, 3.0)
        )

        if step < self.striker_start_delay_steps:
            return RobotIntent(angular_velocity_rad_s=omega)

        dx = self.target_x - b1.x_m
        dy = self.target_y - b1.y_m
        dist = math.hypot(dx, dy)
        if dist < 0.03:
            # Stopped cleanly at the target reception point!
            return RobotIntent(vx_mps=0.0, vy_mps=0.0, angular_velocity_rad_s=omega, dribbler=True)

        max_v = 1.65 if self.scenario in ("lead_pass", "cross_lead") else 1.4
        spd = min(max_v, 3.5 * dist)
        return RobotIntent(
            vx_mps=spd * dx / dist,
            vy_mps=spd * dy / dist,
            angular_velocity_rad_s=omega,
            dribbler=dist < 0.25,
        )


def _setup_trial(
    env: Exercise3Env, rng: np.random.Generator, scenario: str
) -> tuple[WorldState, _ScriptedBluePlay]:
    """Configure initial poses and scripted Blue play for the requested scenario."""
    ix = float(rng.uniform(-0.8, 0.8))
    iy = float(rng.uniform(-1.6, 1.6))

    if scenario == "straight":
        y_base = float(rng.uniform(-2.0, 2.0))
        bx = float(rng.uniform(-2.7, -1.9))
        by = y_base
        px = bx - float(rng.uniform(0.45, 0.70))
        py = float(np.clip(y_base + rng.uniform(-0.35, 0.35), -2.6, 2.6))
        p_theta = 0.0
        sx = float(rng.uniform(2.0, 3.0))
        sy = float(np.clip(y_base + rng.uniform(-0.25, 0.25), -2.5, 2.5))
        tx, ty = sx, sy
        pass_speed = float(rng.uniform(3.2, 4.2))
        play = _ScriptedBluePlay(scenario, tx, ty, pass_speed)

    elif scenario == "diagonal":
        px = float(rng.uniform(-2.9, -2.1))
        py = float(rng.uniform(-1.8, 1.8))
        p_theta = 0.0
        # Ball starts right in front of Blue 0's dribbler
        bx, by = px + 0.115, py
        tx = float(rng.uniform(2.0, 3.0))
        # Random steep diagonal target on the opposite side of the field
        if py >= 0.2:
            ty = float(rng.uniform(-2.4, py - 1.4))
        elif py <= -0.2:
            ty = float(rng.uniform(py + 1.4, 2.4))
        else:
            side = 1.0 if rng.random() < 0.5 else -1.0
            ty = side * float(rng.uniform(1.4, 2.4))
        sx, sy = tx, ty
        pass_speed = float(rng.uniform(4.2, 4.8))
        play = _ScriptedBluePlay(scenario, tx, ty, pass_speed)

    elif scenario == "fake_dribble":
        px = float(rng.uniform(-2.9, -2.1))
        py = float(rng.uniform(-2.2, 0.2))  # Lower half so >= 1.15 m upward (+y) always fits
        p_theta = 90.0  # Facing +y (upward)
        bx, by = px, py + 0.115
        dribble_dist = float(rng.uniform(1.15, 1.65))  # >= 1.0 m upward at max speed!
        stop_y = py + dribble_dist
        sx = float(rng.uniform(2.0, 3.0))
        sy = float(rng.uniform(-2.2, 1.2))
        tx, ty = sx, sy
        pass_speed = float(rng.uniform(4.0, 4.7))
        play = _ScriptedBluePlay(
            scenario, tx, ty, pass_speed, dribble_stop_y=stop_y, run_dir=1.0
        )

    elif scenario == "lead_pass":
        bx = float(rng.uniform(-2.7, -1.9))
        by = float(rng.uniform(-1.8, 1.8))
        px = bx - 0.35
        py = by + float(rng.uniform(-0.2, 0.2))
        p_theta = 0.0
        sx = float(rng.uniform(2.0, 3.0))
        run_dir = 1.0 if rng.random() < 0.5 else -1.0
        if run_dir > 0:
            sy = float(rng.uniform(-2.3, -0.4))
            ty = float(np.clip(sy + rng.uniform(1.5, 2.2), -2.4, 2.4))
        else:
            sy = float(rng.uniform(0.4, 2.3))
            ty = float(np.clip(sy - rng.uniform(1.5, 2.2), -2.4, 2.4))
        tx = sx
        pass_speed = float(rng.uniform(3.6, 4.4))
        play = _ScriptedBluePlay(
            scenario, tx, ty, pass_speed, striker_start_delay_steps=4
        )

    elif scenario == "cross_lead":
        # Passer and Striker run parallel in the SAME vertical direction!
        run_dir = 1.0 if rng.random() < 0.5 else -1.0
        px = float(rng.uniform(-2.9, -2.1))
        sx = float(rng.uniform(2.0, 3.0))
        if run_dir > 0:
            py = float(rng.uniform(-2.2, -0.7))
            sy = float(np.clip(py + rng.uniform(-0.4, 0.4), -2.3, -0.5))
            p_theta = 90.0
            bx, by = px, py + 0.115
            stop_y = py + float(rng.uniform(0.95, 1.35))
            ty = float(np.clip(sy + rng.uniform(1.6, 2.4), -2.4, 2.5))
        else:
            py = float(rng.uniform(0.7, 2.2))
            sy = float(np.clip(py + rng.uniform(-0.4, 0.4), 0.5, 2.3))
            p_theta = -90.0
            bx, by = px, py - 0.115
            stop_y = py - float(rng.uniform(0.95, 1.35))
            ty = float(np.clip(sy - rng.uniform(1.6, 2.4), -2.5, 2.4))
        tx = sx
        pass_speed = float(rng.uniform(4.0, 4.7))
        play = _ScriptedBluePlay(
            scenario, tx, ty, pass_speed, dribble_stop_y=stop_y, run_dir=run_dir
        )

    elif scenario == "quick_snap":
        y_base = float(rng.uniform(-1.8, 1.8))
        bx = float(rng.uniform(-2.4, -1.8))
        by = y_base
        sx = float(rng.uniform(2.0, 2.9))
        sy = float(np.clip(y_base + rng.uniform(-0.6, 0.6), -2.3, 2.3))
        tx, ty = sx, sy
        aim_rad = math.atan2(ty - by, tx - bx)
        px = bx - 0.19 * math.cos(aim_rad)
        py = by - 0.19 * math.sin(aim_rad)
        p_theta = math.degrees(aim_rad)
        # Interceptor starts noticeably offset from the snap-pass corridor
        offset_side = -1.0 if y_base > 0 else 1.0
        iy = float(np.clip(y_base + offset_side * rng.uniform(1.0, 1.8), -2.4, 2.4))
        pass_speed = float(rng.uniform(4.0, 4.8))
        play = _ScriptedBluePlay(scenario, tx, ty, pass_speed)

    elif scenario == "sideline_razor":
        side = 1.0 if rng.random() < 0.5 else -1.0
        y_edge = side * 2.80
        bx = float(rng.uniform(-2.6, -1.9))
        by = y_edge
        px = bx - 0.28
        py = y_edge
        p_theta = 0.0
        sx = float(rng.uniform(2.0, 3.0))
        sy = y_edge
        tx, ty = sx, sy
        iy = side * float(rng.uniform(0.8, 2.1))
        pass_speed = float(rng.uniform(4.0, 4.6))
        play = _ScriptedBluePlay(scenario, tx, ty, pass_speed)

    else:
        raise ValueError(f"Unknown scenario: {scenario}")

    _set_robot(env, True, 0, px, py, theta_deg=p_theta)
    _set_robot(env, True, 1, sx, sy, theta_deg=180.0)
    _set_robot(env, False, 0, 4.3, 0.0, theta_deg=180.0)
    _set_robot(env, False, 1, ix, iy, theta_deg=180.0)
    state = _set_ball(env, bx, by, 0.0, 0.0)
    return state, play


def run_scenario(
    env: Exercise3Env,
    interceptor,
    scenario: str,
    episodes: int,
    base_seed: int,
    render_realtime: bool = False,
) -> ScenarioStats:
    stats = ScenarioStats()
    half_len = env.field.length / 2.0
    half_wid = env.field.width / 2.0

    for ep in range(episodes):
        ep_seed = int(base_seed + ep)
        rng = np.random.default_rng(ep_seed)
        env.reset(seed=ep_seed)
        interceptor.reset(seed=ep_seed)
        crashes = CrashFoulTracker(DT)

        state, play = _setup_trial(env, rng, scenario)

        was_yellow_out = False
        touched = False
        hold_steps = 0
        pass_release_step: int | None = None
        outcome = "timeout"

        for step in range(MAX_EPISODE_STEPS):
            t0 = time.monotonic() if render_realtime else 0.0

            p_intent = play.passer_intent(state)
            s_intent = play.striker_intent(state, step)
            i_intents = interceptor.decide(state, INTERCEPTOR_CFG)

            commands = []
            commands.extend(to_rsoccer_commands(state, PASSER_CFG, {0: p_intent}))
            commands.extend(to_rsoccer_commands(state, STRIKER_CFG, {1: s_intent}))
            commands.extend(to_rsoccer_commands(state, GOALIE_CFG, {0: RobotIntent()}))
            commands.extend(to_rsoccer_commands(state, INTERCEPTOR_CFG, i_intents))

            state, _, _, _, _ = env.step(commands)
            if render_realtime:
                rem = DT - (time.monotonic() - t0)
                if rem > 0:
                    time.sleep(rem)

            b0 = state.robots_blue.get(0)
            y1 = state.robots_yellow.get(1)
            ball = state.ball
            if b0 is None or y1 is None or ball is None:
                continue

            blue_crashes, yellow_crashes = crashes.update(state)
            stats.blue_crash_fouls += blue_crashes
            stats.yellow_crash_fouls += yellow_crashes

            yellow_out_now = not inside_area(y1.x_m, y1.y_m, INTERCEPTOR_AREA)
            if yellow_out_now and not was_yellow_out:
                stats.yellow_ooa_events += 1
            was_yellow_out = yellow_out_now

            # Detect physical pass release
            if pass_release_step is None:
                dist_b0 = math.hypot(ball.x_m - b0.x_m, ball.y_m - b0.y_m)
                if ball.x_m > PASSER_AREA[1] or (
                    (ball.vx_mps or 0.0) > 1.2 and dist_b0 > 0.18
                ):
                    pass_release_step = step

            dist_y1 = math.hypot(ball.x_m - y1.x_m, ball.y_m - y1.y_m)
            rel_v_y1 = math.hypot(
                (ball.vx_mps or 0.0) - (y1.vx_mps or 0.0),
                (ball.vy_mps or 0.0) - (y1.vy_mps or 0.0),
            )

            if dist_y1 < TOUCH_DIST_M:
                touched = True
            if dist_y1 < POSSESSION_DISTANCE_M and rel_v_y1 <= POSSESSION_RELATIVE_SPEED_MPS:
                hold_steps += 1
            else:
                hold_steps = 0

            if hold_steps >= POSSESSION_STEPS:
                outcome = "intercepted"
                ref_step = pass_release_step if pass_release_step is not None else 0
                stats.intercept_times_s.append(max(0, step - ref_step) * DT)
                break

            if ball.x_m >= STRIKER_AREA[0] and abs(ball.y_m) < half_wid:
                outcome = "through"
                break

            if abs(ball.y_m) >= half_wid:
                outcome = "oob_sideline"
                break

            if abs(ball.x_m) >= half_len:
                outcome = "oob_endline"
                break

        stats.trials += 1
        if pass_release_step is not None:
            stats.pass_attempted += 1

        if outcome == "intercepted":
            stats.official_interceptions += 1
        elif outcome == "through":
            stats.passed_through += 1
        elif touched:
            stats.deflected_only += 1
        elif outcome == "oob_sideline":
            stats.oob_sideline += 1
        elif outcome == "oob_endline":
            stats.oob_endline += 1

    return stats


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Benchmark Yellow 1 InterceptorStrategy with physical Blue Passer & Striker."
    )
    parser.add_argument(
        "--scenario",
        choices=["all", *ALL_SCENARIOS],
        default="all",
    )
    parser.add_argument(
        "--interceptor-strategy",
        default=None,
        help="Optional module:ClassName override (default: exercise3_yellow:InterceptorStrategy).",
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=100,
        help="Number of trials per scenario.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--render", action="store_true")
    parser.add_argument(
        "--tag", type=str, default="baseline", help="Model/version label for CSV logging."
    )
    parser.add_argument(
        "--out-csv",
        type=str,
        default="results/benchmark_log.csv",
        help="Path to shared CSV log.",
    )

    args = parser.parse_args()

    env = Exercise3Env(
        render_mode="human" if args.render else None,
        stop_on_blue_goal_area=False,
    )
    interceptor = (
        _load_strategy(args.interceptor_strategy)
        if args.interceptor_strategy
        else InterceptorStrategy()
    )

    scenarios = ALL_SCENARIOS if args.scenario == "all" else [args.scenario]

    header = (
        f"{'Scenario':<15} | {'N':>4} | {'Attempt':>7} | {'Intrcpt':>7} | "
        f"{'Deflect':>7} | {'Through':>7} | {'OoA':>4} | {'Crash':>5} | {'Avg T':>6}"
    )
    print(header)
    print("-" * len(header))

    try:
        for sc in scenarios:
            stats = run_scenario(
                env,
                interceptor,
                sc,
                args.episodes,
                args.seed,
                render_realtime=args.render,
            )
            print(stats.summary_row(sc))

            n = max(stats.trials, 1)
            log_benchmark(
                BenchmarkRecord(
                    test_suite="interceptor",
                    scenario=sc,
                    model_tag=args.tag,
                    seed=args.seed,
                    trials=stats.trials,
                    pass_attempted_pct=round(100 * stats.pass_attempted / n, 2),
                    pass_through_pct=round(100 * stats.passed_through / n, 2),
                    official_intercept_pct=round(
                        100 * stats.official_interceptions / n, 2
                    ),
                    deflected_only_pct=round(100 * stats.deflected_only / n, 2),
                    avg_intercept_time_s=(
                        round(float(np.mean(stats.intercept_times_s)), 3)
                        if stats.intercept_times_s
                        else None
                    ),
                    oob_sideline_pct=round(100 * stats.oob_sideline / n, 2),
                    oob_endline_pct=round(100 * stats.oob_endline / n, 2),
                    yellow_ooa_count=stats.yellow_ooa_events,
                    blue_crash_fouls=stats.blue_crash_fouls,
                    yellow_crash_fouls=stats.yellow_crash_fouls,
                ),
                csv_path=args.out_csv,
            )
    finally:
        env.close()


if __name__ == "__main__":
    main()