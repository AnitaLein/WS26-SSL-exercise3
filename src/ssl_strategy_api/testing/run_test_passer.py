"""Automated benchmark suite for Blue 0 (PasserStrategy) in Exercise 3.

Usage:
    python -m ssl_strategy_api.testing.run_test_passer [OPTIONS]

Options:
    --scenario {all,open_target,static_cone,patrol_gate,moving_receiver,anton_interceptor,endurance_60s}
        Test scenario to run (default: all).
        - open_target       : Midfield clear; tests ball approach (<=0.3 m spawn) and accurate pass.
        - static_cone       : Stationary Yellow 1 placed directly on the Ball->Striker line.
        - patrol_gate       : Yellow 1 patrols x = 0 vertically (+/-1.1 m/s); tests pass timing.
        - moving_receiver   : Slow shadow blocker (0.7 m/s) + vertically moving dummy striker.
        - anton_interceptor : Runs against the real InterceptorStrategy from exercise3_yellow.py.
        - endurance_60s     : 60 s continuous run vs. InterceptorStrategy without robot/state reset.
        - all               : Runs all 6 scenarios in sequence.

    --striker-mode {dummy,ex3}
        How Blue 1 behaves during passer tests (default: dummy).
        - dummy : Scripted target receiver in STRIKER_AREA (isolates Passer evaluation).
        - ex3   : Real StrikerStrategy from exercise3_blue.py (useful for joint SAC models).

    --interceptor-strategy MODULE:CLASS
        Optional override for the interceptor used in anton_interceptor & endurance_60s
        (default: ssl_strategy_api.strategies.exercise3_yellow:InterceptorStrategy).

    --episodes INT
        Number of trials per scenario (default: 100).
        For endurance_60s, this is the number of 60 s matches (capped at 10).

    --seed INT
        Base random seed for reproducibility; episode i uses seed + i (default: 42).

    --render
        Open the rSoccer visualization window to watch trials live (default: off).

Output Metrics:
    Through : Ball crossed x = 1.5 m into STRIKER_AREA without being intercepted.
    Catchbl : Pass crossed x = 1.5 m at controllable speed (1.2-4.5 m/s) and reachable for Blue 1.
    Intrcpt : Official interceptions by Yellow 1 (<0.15 m & <=0.4 m/s rel. speed for 10 steps).
    Blocked : Deflected/touched by Yellow 1 (<0.18 m) and failed to reach x = 1.5 m.
    Fail    : Out of bounds, stuck (< -3.5 m for 2 s), or timed out before crossing x = 1.5 m.
    OoA     : Blue 0 out-of-area entries (outside -3.5 < x < -1.5 or |y| < 3.0).
    Crash   : Crash fouls committed by Blue (>1.5 m/s projected impact).
    AvgTP   : Mean time (s) from trial start until pass crosses x = 1.5 m.

Examples:
    # Full headless progression benchmark (Levels 1-5 + 60s endurance)
    python -m ssl_strategy_api.testing.run_test_passer --scenario all --episodes 100

    # Watch Passer vs. Anton's Interceptor live
    python -m ssl_strategy_api.testing.run_test_passer --scenario anton_interceptor --episodes 5 --render

    # Test joint SAC model (Passer + Striker active together) across all obstacle levels
    python -m ssl_strategy_api.testing.run_test_passer --striker-mode ex3 --scenario all --episodes 100
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import math
import time

import numpy as np

from ssl_strategy_api.adapters.rsoccer import to_rsoccer_commands
from ssl_strategy_api.helpers import CrashFoulTracker
from ssl_strategy_api.models import RobotIntent, TeamColor, TeamConfig, WorldState
from ssl_strategy_api.run_demos.run_rsoccer_exercise1 import _load_strategy
from ssl_strategy_api.run_demos.run_rsoccer_exercise3 import (
    BALL_MAX_DISTANCE_M,
    INTERCEPTOR_AREA,
    PASSER_AREA,
    POSSESSION_DISTANCE_M,
    POSSESSION_RELATIVE_SPEED_MPS,
    POSSESSION_STEPS,
    STATIONARY_X_LIMIT,
    STEP_SECONDS,
    STRIKER_AREA,
    STUCK_SECONDS,
    STUCK_SPEED_MPS,
    Exercise3Env,
    inside_area,
)
from ssl_strategy_api.strategies.exercise3_blue import PasserStrategy, StrikerStrategy
from ssl_strategy_api.strategies.exercise3_yellow import InterceptorStrategy
from ssl_strategy_api.testing.benchmark_logger import BenchmarkRecord, log_benchmark

DT = STEP_SECONDS  # 0.025 s (40 Hz)
MAX_EPISODE_STEPS = int(8.0 / DT)  # 8.0 s max per single-pass trial
ENDURANCE_STEPS = int(60.0 / DT)  # 60.0 s continuous endurance run
STUCK_MAX_STEPS = math.ceil(STUCK_SECONDS / DT)

TOUCH_DIST_M = 0.18
MIN_PASS_SPEED_MPS = 1.2
MAX_PASS_SPEED_MPS = 4.5
RECEIVER_MAX_SPEED_MPS = 1.8

PASSER_CFG = TeamConfig(TeamColor.BLUE, (0,), 1)
STRIKER_CFG = TeamConfig(TeamColor.BLUE, (1,), 1)
GOALIE_CFG = TeamConfig(TeamColor.YELLOW, (0,), -1)
INTERCEPTOR_CFG = TeamConfig(TeamColor.YELLOW, (1,), -1)


@dataclass
class PasserScenarioStats:
    trials: int = 0
    pass_attempted: int = 0
    passed_through: int = 0
    catchable_passes: int = 0
    official_interceptions: int = 0
    blocked_or_deflected: int = 0
    failed_oob_or_timeout: int = 0
    oob_sideline: int = 0
    oob_endline: int = 0
    stuck_or_timeout_count: int = 0
    blue_ooa_events: int = 0
    yellow_ooa_events: int = 0
    blue_crash_fouls: int = 0
    yellow_crash_fouls: int = 0
    pass_times_s: list[float] = field(default_factory=list)
    intercept_times_s: list[float] = field(default_factory=list)

    def summary_row(self, name: str) -> str:
        n = max(self.trials, 1)
        avg_tp = (
            f"{np.mean(self.pass_times_s):.2f}s"
            if self.pass_times_s
            else "  -  "
        )
        return (
            f"{name:<17} | {self.trials:>4} | "
            f"{100 * self.passed_through / n:>6.1f}% | "
            f"{100 * self.catchable_passes / n:>6.1f}% | "
            f"{100 * self.official_interceptions / n:>6.1f}% | "
            f"{100 * self.blocked_or_deflected / n:>6.1f}% | "
            f"{100 * self.failed_oob_or_timeout / n:>6.1f}% | "
            f"{self.blue_ooa_events:>4} | "
            f"{self.blue_crash_fouls:>5} | {avg_tp:>6}"
        )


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


def _sample_ball_around_passer(
    rng: np.random.Generator,
    px: float,
    py: float,
    robots_xy: list[tuple[float, float]],
    clearance: float = 0.125,
) -> tuple[float, float]:
    """Spawn ball at a random angle within 0.30 m of Blue 0 inside PASSER_AREA."""
    for _ in range(500):
        angle = float(rng.uniform(-math.pi, math.pi))
        dist = float(rng.uniform(clearance, BALL_MAX_DISTANCE_M))
        bx = px + dist * math.cos(angle)
        by = py + dist * math.sin(angle)
        if inside_area(bx, by, PASSER_AREA) and all(
            math.hypot(bx - rx, by - ry) >= clearance for rx, ry in robots_xy
        ):
            return bx, by
    return float(np.clip(px + 0.16, PASSER_AREA[0] + 0.05, PASSER_AREA[1] - 0.05)), py


def _is_pass_catchable(state: WorldState) -> bool:
    """Evaluate at x = 1.5 m whether the pass has good speed and is reachable by Blue 1."""
    ball = state.ball
    b1 = state.robots_blue.get(1)
    if ball is None or b1 is None or ball.vx_mps is None or ball.vy_mps is None:
        return False

    speed = math.hypot(ball.vx_mps, ball.vy_mps)
    if not (MIN_PASS_SPEED_MPS <= speed <= MAX_PASS_SPEED_MPS) or ball.vx_mps <= 0.4:
        return False

    target_x = float(np.clip(b1.x_m, 1.7, 3.3))
    t_ball = (target_x - ball.x_m) / ball.vx_mps
    if t_ball < 0.0:
        return math.hypot(ball.x_m - b1.x_m, ball.y_m - b1.y_m) < 0.35

    pred_y = ball.y_m + ball.vy_mps * t_ball
    if abs(pred_y) > 2.85:
        return False

    dy_needed = max(0.0, abs(pred_y - b1.y_m) - 0.18)
    t_striker = dy_needed / RECEIVER_MAX_SPEED_MPS
    return t_striker <= t_ball + 0.25


def _scripted_interceptor_intent(
    scenario: str, state: WorldState, patrol_dir: float
) -> tuple[RobotIntent, float]:
    """Built-in curriculum obstacle behaviors for Levels 1-4."""
    y1 = state.robots_yellow.get(1)
    ball = state.ball
    if y1 is None or ball is None:
        return RobotIntent(), patrol_dir

    if scenario in ("open_target", "static_cone"):
        return RobotIntent(), patrol_dir

    if scenario == "patrol_gate":
        if y1.y_m >= 2.35:
            patrol_dir = -1.0
        elif y1.y_m <= -2.35:
            patrol_dir = 1.0
        vx = float(np.clip(-2.0 * y1.x_m, -1.0, 1.0))
        return RobotIntent(vx_mps=vx, vy_mps=1.1 * patrol_dir), patrol_dir

    if scenario == "moving_receiver":
        vx = float(np.clip(-2.0 * y1.x_m, -1.0, 1.0))
        dy = ball.y_m - y1.y_m
        vy = 0.0 if abs(dy) < 0.03 else float(np.clip(2.0 * dy, -0.7, 0.7))
        return RobotIntent(vx_mps=vx, vy_mps=vy), patrol_dir

    return RobotIntent(), patrol_dir


def _scripted_striker_intent(
    scenario: str, state: WorldState, striker_dir: float
) -> tuple[RobotIntent, float]:
    """Dummy Blue 1 behavior when --striker-mode dummy is active."""
    b1 = state.robots_blue.get(1)
    ball = state.ball
    if b1 is None or ball is None:
        return RobotIntent(), striker_dir

    if ball.vx_mps is not None and ball.vx_mps > 0.6 and ball.x_m > -1.0:
        t = (b1.x_m - ball.x_m) / ball.vx_mps
        if t > 0:
            pred_y = float(np.clip(ball.y_m + ball.vy_mps * t, -2.7, 2.7))
            vy = float(np.clip(3.0 * (pred_y - b1.y_m), -1.8, 1.8))
            return RobotIntent(vx_mps=0.0, vy_mps=vy, dribbler=True), striker_dir

    if scenario == "moving_receiver":
        if b1.y_m >= 2.2:
            striker_dir = -1.0
        elif b1.y_m <= -2.2:
            striker_dir = 1.0
        vx = float(np.clip(2.0 * (2.5 - b1.x_m), -0.8, 0.8))
        return RobotIntent(vx_mps=vx, vy_mps=1.0 * striker_dir), striker_dir

    return RobotIntent(), striker_dir


def _log_passer_record(
    scenario: str,
    tag: str,
    seed: int,
    stats: PasserScenarioStats,
    csv_path: str,
) -> None:
    """Log PasserScenarioStats using exact BenchmarkRecord column names."""
    n = max(stats.trials, 1)
    log_benchmark(
        BenchmarkRecord(
            test_suite="passer",
            scenario=scenario,
            model_tag=tag,
            seed=seed,
            trials=stats.trials,
            pass_attempted_pct=round(100 * stats.pass_attempted / n, 2),
            pass_through_pct=round(100 * stats.passed_through / n, 2),
            pass_received_pct=round(100 * stats.catchable_passes / n, 2),
            avg_time_to_pass_s=(
                round(float(np.mean(stats.pass_times_s)), 3)
                if stats.pass_times_s
                else None
            ),
            official_intercept_pct=round(100 * stats.official_interceptions / n, 2),
            deflected_only_pct=round(100 * stats.blocked_or_deflected / n, 2),
            avg_intercept_time_s=(
                round(float(np.mean(stats.intercept_times_s)), 3)
                if stats.intercept_times_s
                else None
            ),
            oob_sideline_pct=round(100 * stats.oob_sideline / n, 2),
            oob_endline_pct=round(100 * stats.oob_endline / n, 2),
            stationary_pct=round(100 * stats.stuck_or_timeout_count / n, 2),
            blue_ooa_count=stats.blue_ooa_events,
            yellow_ooa_count=stats.yellow_ooa_events,
            blue_crash_fouls=stats.blue_crash_fouls,
            yellow_crash_fouls=stats.yellow_crash_fouls,
        ),
        csv_path=csv_path,
    )


def run_single_pass_scenario(
    env: Exercise3Env,
    passer,
    striker_or_none,
    anton_interceptor,
    scenario: str,
    episodes: int,
    base_seed: int,
    render_realtime: bool = False,
) -> PasserScenarioStats:
    stats = PasserScenarioStats()
    half_len = env.field.length / 2.0
    half_wid = env.field.width / 2.0

    for ep in range(episodes):
        ep_seed = int(base_seed + ep)
        rng = np.random.default_rng(ep_seed)
        env.reset(seed=ep_seed)
        passer.reset(seed=ep_seed)
        if striker_or_none is not None:
            striker_or_none.reset(seed=ep_seed)
        if scenario == "anton_interceptor":
            anton_interceptor.reset(seed=ep_seed)

        crashes = CrashFoulTracker(DT)

        px = float(rng.uniform(-3.2, -1.8))
        py = float(rng.uniform(-2.3, 2.3))
        sx = float(rng.uniform(2.0, 3.1))
        sy = float(rng.uniform(-2.2, 2.2))

        if scenario == "open_target":
            ix, iy = 0.0, -2.85
        elif scenario == "static_cone":
            ix, iy = 0.0, 0.0
        elif scenario in ("patrol_gate", "moving_receiver"):
            ix = 0.0
            iy = float(rng.uniform(-1.8, 1.8))
        elif scenario == "anton_interceptor":
            ix = float(rng.uniform(INTERCEPTOR_AREA[0] + 0.2, INTERCEPTOR_AREA[1] - 0.2))
            iy = float(rng.uniform(-2.4, 2.4))
        else:
            raise ValueError(f"Unknown scenario: {scenario}")

        robots_xy = [(px, py), (sx, sy), (4.3, 0.0), (ix, iy)]
        bx, by = _sample_ball_around_passer(rng, px, py, robots_xy)

        if scenario == "static_cone":
            t_mid = (0.0 - bx) / (sx - bx)
            iy = float(np.clip(by + t_mid * (sy - by), -2.5, 2.5))

        _set_robot(env, True, 0, px, py, theta_deg=0.0)
        _set_robot(env, True, 1, sx, sy, theta_deg=0.0)
        _set_robot(env, False, 0, 4.3, 0.0, theta_deg=180.0)
        _set_robot(env, False, 1, ix, iy, theta_deg=180.0)
        state = _set_ball(env, bx, by, 0.0, 0.0)

        patrol_dir = 1.0 if rng.random() < 0.5 else -1.0
        striker_dir = 1.0 if rng.random() < 0.5 else -1.0

        was_blue_out = False
        was_yellow_out = False
        attempted = False
        touched_by_y1 = False
        hold_steps = 0
        stuck_steps = 0
        outcome = "timeout"
        was_catchable = False

        for step in range(MAX_EPISODE_STEPS):
            t0 = time.monotonic() if render_realtime else 0.0

            p_intents = passer.decide(state, PASSER_CFG)
            if striker_or_none is not None:
                s_intents = striker_or_none.decide(state, STRIKER_CFG)
            else:
                s_intent, striker_dir = _scripted_striker_intent(scenario, state, striker_dir)
                s_intents = {1: s_intent}

            if scenario == "anton_interceptor":
                i_intents = anton_interceptor.decide(state, INTERCEPTOR_CFG)
            else:
                i_intent, patrol_dir = _scripted_interceptor_intent(
                    scenario, state, patrol_dir
                )
                i_intents = {1: i_intent}

            commands = []
            commands.extend(to_rsoccer_commands(state, PASSER_CFG, p_intents))
            commands.extend(to_rsoccer_commands(state, STRIKER_CFG, s_intents))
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

            blue_out_now = not inside_area(b0.x_m, b0.y_m, PASSER_AREA)
            if blue_out_now and not was_blue_out:
                stats.blue_ooa_events += 1
            was_blue_out = blue_out_now

            if scenario == "anton_interceptor":
                yellow_out_now = not inside_area(y1.x_m, y1.y_m, INTERCEPTOR_AREA)
                if yellow_out_now and not was_yellow_out:
                    stats.yellow_ooa_events += 1
                was_yellow_out = yellow_out_now

            if ball.x_m > PASSER_AREA[1]:
                attempted = True

            dist_y1 = math.hypot(ball.x_m - y1.x_m, ball.y_m - y1.y_m)
            rel_v_y1 = math.hypot(ball.vx_mps - y1.vx_mps, ball.vy_mps - y1.vy_mps)
            if dist_y1 < TOUCH_DIST_M:
                touched_by_y1 = True
            if dist_y1 < POSSESSION_DISTANCE_M and rel_v_y1 <= POSSESSION_RELATIVE_SPEED_MPS:
                hold_steps += 1
            else:
                hold_steps = 0

            if hold_steps >= POSSESSION_STEPS:
                outcome = "intercepted"
                stats.intercept_times_s.append((step + 1) * DT)
                break

            if ball.x_m >= STRIKER_AREA[0] and abs(ball.y_m) < half_wid:
                outcome = "through"
                was_catchable = _is_pass_catchable(state)
                stats.pass_times_s.append((step + 1) * DT)
                break

            if abs(ball.y_m) >= half_wid:
                outcome = "oob_sideline"
                break

            if abs(ball.x_m) >= half_len:
                outcome = "oob_endline"
                break

            if ball.x_m < -STATIONARY_X_LIMIT and math.hypot(ball.vx_mps, ball.vy_mps) < STUCK_SPEED_MPS:
                stuck_steps += 1
                if stuck_steps >= STUCK_MAX_STEPS:
                    outcome = "stuck"
                    break
            else:
                stuck_steps = 0

        stats.trials += 1
        if attempted:
            stats.pass_attempted += 1

        if outcome == "through":
            stats.passed_through += 1
            if was_catchable:
                stats.catchable_passes += 1
        elif outcome == "intercepted":
            stats.official_interceptions += 1
        elif touched_by_y1:
            stats.blocked_or_deflected += 1
        else:
            stats.failed_oob_or_timeout += 1
            if outcome == "oob_sideline":
                stats.oob_sideline += 1
            elif outcome == "oob_endline":
                stats.oob_endline += 1
            else:
                stats.stuck_or_timeout_count += 1

    return stats


def run_endurance_60s(
    env: Exercise3Env,
    passer,
    striker_or_none,
    anton_interceptor,
    episodes: int,
    base_seed: int,
    render_realtime: bool = False,
) -> PasserScenarioStats:
    """60 s continuous run vs. InterceptorStrategy without robot or strategy resets."""
    stats = PasserScenarioStats()
    half_len = env.field.length / 2.0
    half_wid = env.field.width / 2.0

    for ep in range(episodes):
        ep_seed = int(base_seed + ep)
        rng = np.random.default_rng(ep_seed)
        state, _ = env.reset(seed=ep_seed)
        passer.reset(seed=ep_seed)
        if striker_or_none is not None:
            striker_or_none.reset(seed=ep_seed)
        anton_interceptor.reset(seed=ep_seed)
        crashes = CrashFoulTracker(DT)

        was_blue_out = False
        was_yellow_out = False
        attempted = False
        touched_by_y1 = False
        hold_steps = 0
        stuck_steps = 0
        steps_since_spawn = 0
        striker_dir = 1.0

        def respawn_near_passer() -> None:
            nonlocal state, attempted, touched_by_y1, hold_steps, stuck_steps, steps_since_spawn
            b0 = state.robots_blue.get(0)
            robots_xy = [
                (r.x_m, r.y_m)
                for r in list(state.robots_blue.values()) + list(state.robots_yellow.values())
            ]
            if b0 is not None and inside_area(b0.x_m, b0.y_m, PASSER_AREA):
                bx, by = _sample_ball_around_passer(rng, b0.x_m, b0.y_m, robots_xy)
            else:
                bx = float(rng.uniform(PASSER_AREA[0] + 0.25, PASSER_AREA[1] - 0.25))
                by = float(rng.uniform(-2.4, 2.4))
            for r_id, r in state.robots_blue.items():
                _set_robot(
                    env,
                    True,
                    r_id,
                    r.x_m,
                    r.y_m,
                    math.degrees(r.heading_rad or 0.0),
                )
            for r_id, r in state.robots_yellow.items():
                _set_robot(
                    env,
                    False,
                    r_id,
                    r.x_m,
                    r.y_m,
                    math.degrees(r.heading_rad or math.pi),
                )
            state = _set_ball(env, bx, by, 0.0, 0.0)
            attempted = False
            touched_by_y1 = False
            hold_steps = 0
            stuck_steps = 0
            steps_since_spawn = 0

        respawn_near_passer()

        for _ in range(ENDURANCE_STEPS):
            t0 = time.monotonic() if render_realtime else 0.0

            p_intents = passer.decide(state, PASSER_CFG)
            if striker_or_none is not None:
                s_intents = striker_or_none.decide(state, STRIKER_CFG)
            else:
                s_intent, striker_dir = _scripted_striker_intent(
                    "moving_receiver", state, striker_dir
                )
                s_intents = {1: s_intent}
            i_intents = anton_interceptor.decide(state, INTERCEPTOR_CFG)

            commands = []
            commands.extend(to_rsoccer_commands(state, PASSER_CFG, p_intents))
            commands.extend(to_rsoccer_commands(state, STRIKER_CFG, s_intents))
            commands.extend(to_rsoccer_commands(state, GOALIE_CFG, {0: RobotIntent()}))
            commands.extend(to_rsoccer_commands(state, INTERCEPTOR_CFG, i_intents))

            state, _, _, _, _ = env.step(commands)
            steps_since_spawn += 1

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

            blue_out_now = not inside_area(b0.x_m, b0.y_m, PASSER_AREA)
            if blue_out_now and not was_blue_out:
                stats.blue_ooa_events += 1
            was_blue_out = blue_out_now

            yellow_out_now = not inside_area(y1.x_m, y1.y_m, INTERCEPTOR_AREA)
            if yellow_out_now and not was_yellow_out:
                stats.yellow_ooa_events += 1
            was_yellow_out = yellow_out_now

            if ball.x_m > PASSER_AREA[1]:
                attempted = True

            dist_y1 = math.hypot(ball.x_m - y1.x_m, ball.y_m - y1.y_m)
            rel_v_y1 = math.hypot(ball.vx_mps - y1.vx_mps, ball.vy_mps - y1.vy_mps)
            if dist_y1 < TOUCH_DIST_M:
                touched_by_y1 = True
            if dist_y1 < POSSESSION_DISTANCE_M and rel_v_y1 <= POSSESSION_RELATIVE_SPEED_MPS:
                hold_steps += 1
            else:
                hold_steps = 0

            finished = None
            was_catchable = False
            if hold_steps >= POSSESSION_STEPS:
                finished = "intercepted"
                stats.intercept_times_s.append(steps_since_spawn * DT)
            elif ball.x_m >= STRIKER_AREA[0] and abs(ball.y_m) < half_wid:
                finished = "through"
                was_catchable = _is_pass_catchable(state)
                stats.pass_times_s.append(steps_since_spawn * DT)
            elif abs(ball.y_m) >= half_wid:
                finished = "oob_sideline"
            elif abs(ball.x_m) >= half_len:
                finished = "oob_endline"
            else:
                if (
                    ball.x_m < -STATIONARY_X_LIMIT
                    and math.hypot(ball.vx_mps, ball.vy_mps) < STUCK_SPEED_MPS
                ):
                    stuck_steps += 1
                else:
                    stuck_steps = 0
                if stuck_steps >= STUCK_MAX_STEPS or steps_since_spawn >= MAX_EPISODE_STEPS:
                    finished = "stuck"

            if finished is not None:
                stats.trials += 1
                if attempted:
                    stats.pass_attempted += 1
                if finished == "through":
                    stats.passed_through += 1
                    if was_catchable:
                        stats.catchable_passes += 1
                elif finished == "intercepted":
                    stats.official_interceptions += 1
                elif touched_by_y1:
                    stats.blocked_or_deflected += 1
                else:
                    stats.failed_oob_or_timeout += 1
                    if finished == "oob_sideline":
                        stats.oob_sideline += 1
                    elif finished == "oob_endline":
                        stats.oob_endline += 1
                    else:
                        stats.stuck_or_timeout_count += 1
                respawn_near_passer()

    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Blue 0 PasserStrategy.")
    parser.add_argument(
        "--scenario",
        choices=[
            "all",
            "open_target",
            "static_cone",
            "patrol_gate",
            "moving_receiver",
            "anton_interceptor",
            "endurance_60s",
        ],
        default="all",
    )
    parser.add_argument(
        "--passer-strategy",
        default=None,
        help="Optional module:ClassName override (default: exercise3_blue:PasserStrategy).",
    )
    parser.add_argument(
        "--striker-mode",
        choices=["dummy", "ex3"],
        default="dummy",
        help="Use scripted target receiver ('dummy') or exercise3_blue:StrikerStrategy ('ex3').",
    )
    parser.add_argument(
        "--interceptor-strategy",
        default=None,
        help="Optional module:ClassName override for anton_interceptor & endurance_60s.",
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=100,
        help="Trials per scenario (or 60s matches for endurance).",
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
    passer = (
        _load_strategy(args.passer_strategy)
        if args.passer_strategy
        else PasserStrategy()
    )
    striker_or_none = StrikerStrategy() if args.striker_mode == "ex3" else None
    anton_interceptor = (
        _load_strategy(args.interceptor_strategy)
        if args.interceptor_strategy
        else InterceptorStrategy()
    )

    scenarios = (
        [
            "open_target",
            "static_cone",
            "patrol_gate",
            "moving_receiver",
            "anton_interceptor",
            "endurance_60s",
        ]
        if args.scenario == "all"
        else [args.scenario]
    )

    header = (
        f"{'Scenario':<17} | {'N':>4} | {'Through':>7} | {'Catchbl':>7} | "
        f"{'Intrcpt':>7} | {'Blocked':>7} | {'Fail':>7} | {'OoA':>4} | {'Crash':>5} | {'AvgTP':>6}"
    )
    print(header)
    print("-" * len(header))

    try:
        for sc in scenarios:
            if sc == "endurance_60s":
                n_matches = max(1, min(args.episodes, 10))
                stats = run_endurance_60s(
                    env,
                    passer,
                    striker_or_none,
                    anton_interceptor,
                    n_matches,
                    args.seed,
                    render_realtime=args.render,
                )
            else:
                stats = run_single_pass_scenario(
                    env,
                    passer,
                    striker_or_none,
                    anton_interceptor,
                    sc,
                    args.episodes,
                    args.seed,
                    render_realtime=args.render,
                )
            print(stats.summary_row(sc))
            _log_passer_record(sc, args.tag, args.seed, stats, args.out_csv)
    finally:
        env.close()


if __name__ == "__main__":
    main()