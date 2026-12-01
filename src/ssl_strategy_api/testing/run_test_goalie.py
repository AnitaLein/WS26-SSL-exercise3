"""Automated benchmark suite for Yellow 0 (GoalkeeperStrategy) in Exercise 3.

Usage:
    python -m ssl_strategy_api.testing.run_test_goalie [OPTIONS]

Options:
    --scenario {all,point_blank_05s,charge_and_shoot,spin_and_snipe,steep_flank}
        Test scenario to run (default: all).
        - point_blank_05s  : Striker spawns near penalty line (x ~ 3.0-3.2 m) at random angles,
                             holds aim for 0.5 s, then blasts 4.5-5.0 m/s unconditionally.
        - charge_and_shoot : Striker sprints with ball from deep (x ~ 1.8 m) toward box,
                             angles to the open corner on the run, and fires before x = 3.5 m.
        - spin_and_snipe   : Striker starts facing away, whips around with ball, shoots immediately.
        - steep_flank      : Sharp-angle run-up shot from wide wing (|y| in 1.65..2.55 m).
        - all              : Runs all 4 scenarios in sequence.

    --goalie {ex3,baseline,qtable,idle,all_compare}
        Which goalkeeper implementation to benchmark (default: ex3).
        - ex3         : Your new GoalkeeperStrategy from exercise3_yellow.py.
        - baseline    : Provided rule-based GoalkeeperStrategy from goalkeeper.py.
        - qtable      : Provided QTableGoalkeeperStrategy from goalkeeper_rl.py.
        - idle        : Stationary goalkeeper at (4.34, 0.0).
        - all_compare : Runs idle, qtable, baseline, and ex3 back-to-back on identical seeds!

    --goalie-strategy MODULE:CLASS
        Optional custom module:ClassName override for Yellow 0.

    --episodes INT
        Number of trials per scenario (default: 100).

    --seed INT
        Base random seed for reproducibility; episode i uses seed + i (default: 42).

    --render
        Open the rSoccer visualization window in 1x real-time (default: off).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import math
import time

import numpy as np

from ssl_strategy_api.adapters.rsoccer import to_rsoccer_commands
from ssl_strategy_api.helpers import CrashFoulTracker
from ssl_strategy_api.models import RobotIntent, RobotState, TeamColor, TeamConfig, WorldState
from ssl_strategy_api.run_demos import run_rsoccer_exercise3 as _ex3_mod
from ssl_strategy_api.run_demos.run_rsoccer_exercise1 import _load_strategy
from ssl_strategy_api.run_demos.run_rsoccer_exercise3 import (
    STEP_SECONDS,
    STRIKER_AREA,
    Exercise3Env,
    inside_area,
)
from ssl_strategy_api.strategies.exercise3_yellow import (
    GoalkeeperStrategy as Ex3GoalkeeperStrategy,
)
from ssl_strategy_api.strategies.goalkeeper import (
    GoalkeeperStrategy as BaselineGoalkeeperStrategy,
)
from ssl_strategy_api.strategies.goalkeeper_rl import QTableGoalkeeperStrategy
from ssl_strategy_api.testing.benchmark_logger import BenchmarkRecord, log_benchmark

DT = STEP_SECONDS  # 0.025 s (40 Hz)
MAX_EPISODE_STEPS = int(4.5 / DT)  # Snappy 4.5 s cap per shot drill
GOALKEEPER_AREA = getattr(_ex3_mod, "GOALKEEPER_AREA", (3.5, 4.7, -3.0, 3.0))

MAX_ROBOT_SPEED = 2.0
MAX_OMEGA = 3.0
TOUCH_DIST_M = 0.185

PASSER_CFG = TeamConfig(TeamColor.BLUE, (0,), 1)
STRIKER_CFG = TeamConfig(TeamColor.BLUE, (1,), 1)
GOALIE_CFG = TeamConfig(TeamColor.YELLOW, (0,), -1)
INTERCEPTOR_CFG = TeamConfig(TeamColor.YELLOW, (1,), -1)

ALL_SCENARIOS = [
    "point_blank_05s",
    "charge_and_shoot",
    "spin_and_snipe",
    "steep_flank",
]


@dataclass
class GoalieScenarioStats:
    trials: int = 0
    threats: int = 0
    saves: int = 0
    cleared_out: int = 0
    goals_conceded: int = 0
    wide_or_missed: int = 0
    oob_sideline: int = 0
    oob_endline: int = 0
    stuck_or_timeout: int = 0
    yellow_ooa_events: int = 0
    yellow_crash_fouls: int = 0
    blue_crash_fouls: int = 0

    def summary_row(self, label: str) -> str:
        n = max(self.trials, 1)
        return (
            f"{label:<18} | {self.trials:>4} | "
            f"{100 * self.saves / n:>6.1f}% | "
            f"{100 * self.cleared_out / n:>6.1f}% | "
            f"{100 * self.goals_conceded / n:>6.1f}% | "
            f"{100 * self.wide_or_missed / n:>6.1f}% | "
            f"{self.yellow_ooa_events:>4} | "
            f"{self.yellow_crash_fouls:>5}"
        )


class _IdleGoalkeeper:
    def reset(self, seed=None) -> None:
        pass

    def decide(self, state: WorldState, config: TeamConfig) -> dict[int, RobotIntent]:
        return {0: RobotIntent()}


def _build_goalie(mode: str):
    if mode == "ex3":
        return Ex3GoalkeeperStrategy()
    if mode == "baseline":
        return BaselineGoalkeeperStrategy()
    if mode == "qtable":
        return QTableGoalkeeperStrategy()
    if mode == "idle":
        return _IdleGoalkeeper()
    raise ValueError(f"Unknown goalie mode: {mode}")


def _wrap_pi(angle: float) -> float:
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


def _clamp_striker_vel(robot: RobotState, vx: float, vy: float) -> tuple[float, float]:
    """Keep Blue 1 strictly inside STRIKER_AREA (1.5 < x < 3.5, -3.0 < y < 3.0)."""
    if robot.x_m <= STRIKER_AREA[0] + 0.10 and vx < 0:
        vx = 0.0
    elif robot.x_m >= STRIKER_AREA[1] - 0.08 and vx > 0:
        vx = 0.0
    if robot.y_m <= STRIKER_AREA[2] + 0.10 and vy < 0:
        vy = 0.0
    elif robot.y_m >= STRIKER_AREA[3] - 0.10 and vy > 0:
        vy = 0.0
    return vx, vy


class _ScriptedStrikerDrill:
    """Decisive physical Blue 1 striker that never freezes."""

    def __init__(
        self,
        scenario: str,
        goal_x: float,
        goal_target_y: float,
        shot_speed: float,
        wait_steps: int = 0,
        release_x: float = 2.95,
        release_y: float = 0.0,
        pick_open_corner: bool = False,
    ) -> None:
        self.scenario = scenario
        self.goal_x = goal_x
        self.goal_target_y = goal_target_y
        self.shot_speed = shot_speed
        self.wait_steps = wait_steps
        self.release_x = release_x
        self.release_y = release_y
        self.pick_open_corner = pick_open_corner
        self.shot_fired = False
        self.corner_locked = False

        if scenario == "point_blank_05s":
            self.phase = "hold_and_blast"
        elif scenario == "charge_and_shoot":
            self.phase = "charge_and_blast"
        elif scenario == "spin_and_snipe":
            self.phase = "dribbler_spin"
        else:
            self.phase = "runup_and_blast"

    def _choose_open_corner(self, state: WorldState) -> float:
        y0 = state.robots_yellow.get(0)
        if y0 is None:
            return self.goal_target_y
        return -0.41 if y0.y_m >= 0.0 else 0.41

    def _runup_and_blast(self, b1: RobotState, bx: float, by: float) -> RobotIntent:
        """Align precisely behind the ball first, then strike straight onto target."""
        heading = b1.heading_rad or 0.0
        dx = self.goal_x - bx
        dy = self.goal_target_y - by
        dist_bt = max(math.hypot(dx, dy), 1e-6)
        ux, uy = dx / dist_bt, dy / dist_bt
        aim_angle = math.atan2(uy, ux)

        rbx = bx - b1.x_m
        rby = by - b1.y_m
        dist_rb = max(math.hypot(rbx, rby), 1e-6)
        pos_err = _wrap_pi(math.atan2(rby, rbx) - aim_angle)
        head_err = _wrap_pi(aim_angle - heading)
        omega = float(np.clip(10.0 * head_err, -MAX_OMEGA, MAX_OMEGA))

        # Only lunge into the ball once BOTH position and heading are tightly aligned (< 2.5 deg)!
        if abs(pos_err) < 0.16 and abs(head_err) < 0.045:
            vx = MAX_ROBOT_SPEED * ux + 2.5 * (rbx - 0.095 * ux)
            vy = MAX_ROBOT_SPEED * uy + 2.5 * (rby - 0.095 * uy)
            vx, vy = _clamp_striker_vel(b1, vx, vy)
            can_kick = bool(b1.infrared) or dist_rb < 0.135
            return RobotIntent(
                vx_mps=vx,
                vy_mps=vy,
                angular_velocity_rad_s=omega,
                kick_speed_mps=self.shot_speed if can_kick else 0.0,
                dribbler=False,
            )

        # Hold standoff 0.24 m behind ball until aligned so we never kick wide mid-turn!
        ax = float(np.clip(bx - 0.24 * ux, STRIKER_AREA[0] + 0.10, STRIKER_AREA[1] - 0.14))
        ay = float(np.clip(by - 0.24 * uy, STRIKER_AREA[2] + 0.10, STRIKER_AREA[3] - 0.10))
        dx_a, dy_a = ax - b1.x_m, ay - b1.y_m
        dist_a = max(math.hypot(dx_a, dy_a), 1e-6)
        spd = min(MAX_ROBOT_SPEED, 6.5 * dist_a) if dist_a > 0.015 else 0.0
        vx, vy = _clamp_striker_vel(b1, spd * dx_a / dist_a, spd * dy_a / dist_a)
        return RobotIntent(vx_mps=vx, vy_mps=vy, angular_velocity_rad_s=omega)

    def striker_intent(self, state: WorldState, step: int) -> RobotIntent:
        b1 = state.robots_blue.get(1)
        ball = state.ball
        if b1 is None or ball is None or self.shot_fired:
            return RobotIntent()

        bvx = ball.vx_mps or 0.0
        bvy = ball.vy_mps or 0.0
        ball_spd = math.hypot(bvx, bvy)
        dist_rb = math.hypot(ball.x_m - b1.x_m, ball.y_m - b1.y_m)

        if (ball_spd > 2.3 and dist_rb > 0.20) or ball.x_m > 3.56:
            self.shot_fired = True
            return RobotIntent()

        # 1) point_blank_05s: hold aim for 0.5 s, then BLAST!
        if self.phase == "hold_and_blast":
            aim_angle = math.atan2(self.goal_target_y - ball.y_m, self.goal_x - ball.x_m)
            head_err = _wrap_pi(aim_angle - (b1.heading_rad or 0.0))
            omega = float(np.clip(10.0 * head_err, -MAX_OMEGA, MAX_OMEGA))
            if step < self.wait_steps:
                return RobotIntent(
                    vx_mps=0.0, vy_mps=0.0, angular_velocity_rad_s=omega, dribbler=True
                )
            ux = (ball.x_m - b1.x_m) / max(dist_rb, 1e-6)
            uy = (ball.y_m - b1.y_m) / max(dist_rb, 1e-6)
            vx, vy = _clamp_striker_vel(b1, MAX_ROBOT_SPEED * ux, MAX_ROBOT_SPEED * uy)
            return RobotIntent(
                vx_mps=vx,
                vy_mps=vy,
                angular_velocity_rad_s=omega,
                kick_speed_mps=self.shot_speed,
                dribbler=False,
            )

        # 2) charge_and_shoot: sprint in, angle toward open corner on the run, smash!
        if self.phase == "charge_and_blast":
            if not self.corner_locked and b1.x_m >= self.release_x - 0.35:
                if self.pick_open_corner:
                    self.goal_target_y = self._choose_open_corner(state)
                self.corner_locked = True

            if b1.x_m >= self.release_x or ball.x_m >= 3.22:
                aim_angle = math.atan2(
                    self.goal_target_y - ball.y_m, self.goal_x - ball.x_m
                )
                head_err = _wrap_pi(aim_angle - (b1.heading_rad or 0.0))
                omega = float(np.clip(10.0 * head_err, -MAX_OMEGA, MAX_OMEGA))
                if abs(head_err) < 0.22 or ball.x_m >= 3.32:
                    ux = (ball.x_m - b1.x_m) / max(dist_rb, 1e-6)
                    uy = (ball.y_m - b1.y_m) / max(dist_rb, 1e-6)
                    vx, vy = _clamp_striker_vel(
                        b1, MAX_ROBOT_SPEED * ux, MAX_ROBOT_SPEED * uy
                    )
                    return RobotIntent(
                        vx_mps=vx,
                        vy_mps=vy,
                        angular_velocity_rad_s=omega,
                        kick_speed_mps=self.shot_speed,
                        dribbler=False,
                    )
                self.phase = "dribbler_spin"
            else:
                if self.corner_locked:
                    aim_angle = math.atan2(
                        self.goal_target_y - ball.y_m, self.goal_x - ball.x_m
                    )
                else:
                    aim_angle = math.atan2(
                        self.release_y - b1.y_m, self.release_x - b1.x_m
                    )
                head_err = _wrap_pi(aim_angle - (b1.heading_rad or 0.0))
                carry_angle = math.atan2(
                    self.release_y - b1.y_m, self.release_x - b1.x_m
                )
                vx = 1.80 * math.cos(carry_angle) + 2.2 * (
                    ball.x_m - b1.x_m - 0.105 * math.cos(b1.heading_rad or carry_angle)
                )
                vy = 1.80 * math.sin(carry_angle) + 2.2 * (
                    ball.y_m - b1.y_m - 0.105 * math.sin(b1.heading_rad or carry_angle)
                )
                vx, vy = _clamp_striker_vel(b1, vx, vy)
                return RobotIntent(
                    vx_mps=vx,
                    vy_mps=vy,
                    angular_velocity_rad_s=float(
                        np.clip(8.5 * head_err, -MAX_OMEGA, MAX_OMEGA)
                    ),
                    dribbler=True,
                )

        # 3) spin_and_snipe
        if self.phase == "dribbler_spin":
            heading = b1.heading_rad or 0.0
            aim_angle = math.atan2(self.goal_target_y - ball.y_m, self.goal_x - ball.x_m)
            head_err = _wrap_pi(aim_angle - heading)
            ball_angle_err = _wrap_pi(
                math.atan2(ball.y_m - b1.y_m, ball.x_m - b1.x_m) - heading
            )

            if dist_rb > 0.175 or abs(ball_angle_err) > 0.65:
                self.phase = "runup_and_blast"
                return self._runup_and_blast(b1, ball.x_m, ball.y_m)

            if (abs(head_err) < 0.14 or ball.x_m >= 3.30) and (
                b1.infrared or dist_rb < 0.145
            ):
                vx, vy = _clamp_striker_vel(
                    b1, 1.8 * math.cos(aim_angle), 1.8 * math.sin(aim_angle)
                )
                return RobotIntent(
                    vx_mps=vx,
                    vy_mps=vy,
                    angular_velocity_rad_s=float(
                        np.clip(9.0 * head_err, -MAX_OMEGA, MAX_OMEGA)
                    ),
                    kick_speed_mps=self.shot_speed,
                    dribbler=False,
                )

            omega = float(np.clip(8.0 * head_err, -2.7, 2.7))
            vx = 0.22 * math.cos(heading) + 2.4 * (
                ball.x_m - b1.x_m - 0.10 * math.cos(heading)
            )
            vy = 0.22 * math.sin(heading) + 2.4 * (
                ball.y_m - b1.y_m - 0.10 * math.sin(heading)
            )
            vx, vy = _clamp_striker_vel(b1, vx, vy)
            return RobotIntent(
                vx_mps=vx,
                vy_mps=vy,
                angular_velocity_rad_s=omega,
                dribbler=True,
            )

        return self._runup_and_blast(b1, ball.x_m, ball.y_m)


def _setup_goalie_trial(
    env: Exercise3Env, rng: np.random.Generator, scenario: str
) -> tuple[WorldState, _ScriptedStrikerDrill]:
    goal_x = env.field.length / 2.0  # +4.5 m
    px, py = -2.8, 0.0
    ix, iy = 0.0, -2.85
    gx, gy = 4.32, 0.0

    corner_sign = 1.0 if rng.random() < 0.5 else -1.0
    goal_target_y = corner_sign * float(rng.uniform(0.18, 0.43))

    if scenario == "point_blank_05s":
        sx = float(rng.uniform(2.95, 3.20))
        sy = float(rng.uniform(-2.1, 2.1))
        if abs(sy) > 0.35 and rng.random() < 0.7:
            goal_target_y = (-1.0 if sy > 0 else 1.0) * float(rng.uniform(0.22, 0.43))
        aim_rad = math.atan2(goal_target_y - sy, goal_x - sx)
        bx = sx + 0.108 * math.cos(aim_rad)
        by = sy + 0.108 * math.sin(aim_rad)
        s_theta = math.degrees(aim_rad)
        shot_speed = float(rng.uniform(4.5, 5.0))
        drill = _ScriptedStrikerDrill(
            scenario, goal_x, goal_target_y, shot_speed, wait_steps=int(0.5 / DT)
        )

    elif scenario == "charge_and_shoot":
        sx = float(rng.uniform(1.65, 2.00))
        sy = float(rng.uniform(-2.1, 2.1))
        rel_x = float(rng.uniform(2.80, 3.08))
        rel_y = float(np.clip(sy * 0.45 + rng.uniform(-0.35, 0.35), -1.3, 1.3))
        carry_rad = math.atan2(rel_y - sy, rel_x - sx)
        bx = sx + 0.11 * math.cos(carry_rad)
        by = sy + 0.11 * math.sin(carry_rad)
        s_theta = math.degrees(carry_rad)
        shot_speed = float(rng.uniform(4.5, 5.0))
        drill = _ScriptedStrikerDrill(
            scenario,
            goal_x,
            goal_target_y,
            shot_speed,
            release_x=rel_x,
            release_y=rel_y,
            pick_open_corner=True,
        )

    elif scenario == "spin_and_snipe":
        sx = float(rng.uniform(2.50, 3.05))
        sy = float(rng.uniform(-1.6, 1.6))
        s_theta = float(rng.choice([115.0, -115.0, 155.0, -155.0]))
        init_rad = math.radians(s_theta)
        bx = sx + 0.11 * math.cos(init_rad)
        by = sy + 0.11 * math.sin(init_rad)
        shot_speed = float(rng.uniform(4.5, 5.0))
        drill = _ScriptedStrikerDrill(scenario, goal_x, goal_target_y, shot_speed)

    elif scenario == "steep_flank":
        side = 1.0 if rng.random() < 0.5 else -1.0
        bx = float(rng.uniform(2.80, 3.22))
        by = side * float(rng.uniform(1.55, 2.35))
        goal_target_y = float(rng.uniform(-0.32, 0.32))
        aim_rad = math.atan2(goal_target_y - by, goal_x - bx)
        sx = float(np.clip(bx - 0.34 * math.cos(aim_rad), STRIKER_AREA[0] + 0.12, STRIKER_AREA[1] - 0.15))
        sy = float(np.clip(by - 0.34 * math.sin(aim_rad), -2.80, 2.80))
        # Starts ~30 deg off-angle, rotates onto exact line at standoff, then fires cleanly on target!
        s_theta = math.degrees(aim_rad) + side * 30.0
        shot_speed = float(rng.uniform(4.6, 5.0))
        drill = _ScriptedStrikerDrill(scenario, goal_x, goal_target_y, shot_speed)

    else:
        raise ValueError(f"Unknown scenario: {scenario}")

    _set_robot(env, True, 0, px, py, theta_deg=0.0)
    _set_robot(env, True, 1, sx, sy, theta_deg=s_theta)
    _set_robot(env, False, 0, gx, gy, theta_deg=180.0)
    _set_robot(env, False, 1, ix, iy, theta_deg=180.0)
    state = _set_ball(env, bx, by, 0.0, 0.0)
    return state, drill


def run_goalie_scenario(
    env: Exercise3Env,
    goalie,
    scenario: str,
    episodes: int,
    base_seed: int,
    render_realtime: bool = False,
) -> GoalieScenarioStats:
    stats = GoalieScenarioStats()
    half_len = env.field.length / 2.0
    half_wid = env.field.width / 2.0
    half_goal = env.field.goal_width / 2.0

    for ep in range(episodes):
        ep_seed = int(base_seed + ep)
        rng = np.random.default_rng(ep_seed)
        env.reset(seed=ep_seed)
        goalie.reset(seed=ep_seed)
        crashes = CrashFoulTracker(DT)

        state, drill = _setup_goalie_trial(env, rng, scenario)

        was_yellow_out = False
        goalie_touched = False
        entered_threat_zone = False
        cleared = False
        post_save_steps = 0
        outcome = "timeout"

        for step in range(MAX_EPISODE_STEPS):
            t0 = time.monotonic() if render_realtime else 0.0

            s_intent = drill.striker_intent(state, step)
            g_intents = goalie.decide(state, GOALIE_CFG)

            commands = []
            commands.extend(to_rsoccer_commands(state, PASSER_CFG, {0: RobotIntent()}))
            commands.extend(to_rsoccer_commands(state, STRIKER_CFG, {1: s_intent}))
            commands.extend(to_rsoccer_commands(state, GOALIE_CFG, g_intents))
            commands.extend(to_rsoccer_commands(state, INTERCEPTOR_CFG, {1: RobotIntent()}))

            state, _, _, _, _ = env.step(commands)
            if render_realtime:
                rem = DT - (time.monotonic() - t0)
                if rem > 0:
                    time.sleep(rem)

            b1 = state.robots_blue.get(1)
            y0 = state.robots_yellow.get(0)
            ball = state.ball
            if b1 is None or y0 is None or ball is None:
                continue

            blue_crashes, yellow_crashes = crashes.update(state)
            stats.blue_crash_fouls += blue_crashes
            stats.yellow_crash_fouls += yellow_crashes

            yellow_out_now = not inside_area(y0.x_m, y0.y_m, GOALKEEPER_AREA)
            if yellow_out_now and not was_yellow_out:
                stats.yellow_ooa_events += 1
            was_yellow_out = yellow_out_now

            if ball.x_m > 3.45 or (ball.vx_mps or 0.0) > 2.0:
                entered_threat_zone = True

            if math.hypot(ball.x_m - y0.x_m, ball.y_m - y0.y_m) < TOUCH_DIST_M:
                goalie_touched = True

            if ball.x_m >= half_len and abs(ball.y_m) <= half_goal:
                outcome = "goal"
                break

            if goalie_touched and ball.x_m < 3.45 and (ball.vx_mps or 0.0) < -0.15:
                cleared = True
                outcome = "cleared"
                break

            if abs(ball.y_m) >= half_wid:
                outcome = "oob_sideline"
                break

            if abs(ball.x_m) >= half_len:
                outcome = "oob_endline"
                break

            if goalie_touched or drill.shot_fired:
                post_save_steps += 1
                b_spd = math.hypot(ball.vx_mps or 0.0, ball.vy_mps or 0.0)
                if (b_spd < 0.15 and ball.x_m < half_len - 0.10) or (
                    (ball.vx_mps or 0.0) <= 0.0 and post_save_steps > int(0.8 / DT)
                ):
                    outcome = "saved_stopped" if goalie_touched else "missed_stopped"
                    break

        stats.trials += 1
        if entered_threat_zone:
            stats.threats += 1

        if outcome == "goal":
            stats.goals_conceded += 1
        elif goalie_touched:
            stats.saves += 1
            if cleared or (
                outcome in ("oob_sideline", "cleared") and (ball.vx_mps or 0.0) <= 0.2
            ):
                stats.cleared_out += 1
            if outcome == "oob_sideline":
                stats.oob_sideline += 1
            elif outcome == "oob_endline":
                stats.oob_endline += 1
        else:
            stats.wide_or_missed += 1
            if outcome == "oob_sideline":
                stats.oob_sideline += 1
            elif outcome == "oob_endline":
                stats.oob_endline += 1
            else:
                stats.stuck_or_timeout += 1

    return stats


def _log_goalie_record(
    scenario: str,
    tag: str,
    seed: int,
    stats: GoalieScenarioStats,
    csv_path: str,
) -> None:
    n = max(stats.trials, 1)
    log_benchmark(
        BenchmarkRecord(
            test_suite="goalie",
            scenario=scenario,
            model_tag=tag,
            seed=seed,
            trials=stats.trials,
            pass_attempted_pct=round(100 * stats.threats / n, 2),
            goal_pct=round(100 * stats.goals_conceded / n, 2),
            goalie_save_pct=round(100 * stats.saves / n, 2),
            oob_sideline_pct=round(100 * stats.oob_sideline / n, 2),
            oob_endline_pct=round(100 * stats.oob_endline / n, 2),
            stationary_pct=round(100 * stats.stuck_or_timeout / n, 2),
            yellow_ooa_count=stats.yellow_ooa_events,
            blue_crash_fouls=stats.blue_crash_fouls,
            yellow_crash_fouls=stats.yellow_crash_fouls,
        ),
        csv_path=csv_path,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Yellow 0 GoalkeeperStrategy.")
    parser.add_argument(
        "--scenario",
        choices=["all", *ALL_SCENARIOS],
        default="all",
    )
    parser.add_argument(
        "--goalie",
        choices=["ex3", "baseline", "qtable", "idle", "all_compare"],
        default="ex3",
        help="Goalkeeper to evaluate, or 'all_compare' to run all 4 on identical seeds.",
    )
    parser.add_argument(
        "--goalie-strategy",
        default=None,
        help="Optional custom module:ClassName override for Yellow 0.",
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=100,
        help="Trials per scenario (default: 100).",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--render", action="store_true")
    parser.add_argument(
        "--tag",
        type=str,
        default=None,
        help="Model/version label for CSV logging (defaults to goalie_<mode>).",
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

    scenarios = ALL_SCENARIOS if args.scenario == "all" else [args.scenario]
    modes = (
        ["idle", "qtable", "baseline", "ex3"]
        if args.goalie == "all_compare" and not args.goalie_strategy
        else [args.goalie]
    )

    header = (
        f"{'Scenario / Mode':<18} | {'N':>4} | {'Saved':>7} | {'Clear':>7} | "
        f"{'Goal':>7} | {'Wide':>7} | {'OoA':>4} | {'Crash':>5}"
    )

    try:
        for mode in modes:
            goalie = (
                _load_strategy(args.goalie_strategy)
                if args.goalie_strategy
                else _build_goalie(mode)
            )
            tag = args.tag if args.tag else f"goalie_{mode}"

            if len(modes) > 1:
                print(f"\n=== Goalkeeper Mode: {mode} (tag: {tag}) ===")
            print(header)
            print("-" * len(header))

            for sc in scenarios:
                stats = run_goalie_scenario(
                    env,
                    goalie,
                    sc,
                    args.episodes,
                    args.seed,
                    render_realtime=args.render,
                )
                print(stats.summary_row(sc))
                _log_goalie_record(sc, tag, args.seed, stats, args.out_csv)
    finally:
        env.close()


if __name__ == "__main__":
    main()