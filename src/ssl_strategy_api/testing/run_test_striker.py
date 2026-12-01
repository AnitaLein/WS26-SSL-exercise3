"""Automated benchmark suite for Blue 1 (StrikerStrategy) in Exercise 3.

Usage:
    python -m ssl_strategy_api.testing.run_test_striker [OPTIONS]

Options:
    --scenario {all,stationary,gentle_pass,diagonal_pass,fast_pass,open_space,endurance_60s}
        Test scenario to run (default: all).
        - stationary    : Ball spawns stationary inside STRIKER_AREA; tests far-shot (x < 3.5).
        - gentle_pass   : Straight 2.5-3.2 m/s pass after 1.5 s prep window.
        - diagonal_pass : Cross-field 3.5-4.2 m/s diagonal pass after 1.5 s prep window.
        - fast_pass     : Hard 4.3-5.0 m/s laser pass; tests soft trapping before x = 3.5.
        - open_space    : Interceptor blocks initial lane for 2.5 s; rewards off-ball unmarking.
        - endurance_60s : 60 s continuous run with ball respawns and no robot/strategy reset.
        - all           : Runs all 6 scenarios in sequence.

    --goalie {active,idle,ex3}
        Goalkeeper opponent to test shooting against (default: active).
        - active : Standard rule-based GoalkeeperStrategy from exercise 1 (goalkeeper.py).
        - idle   : Stationary goalkeeper at (4.3, 0.0) for isolated reception/aim checks.
        - ex3    : Custom GoalkeeperStrategy from exercise3_yellow.py.

    --episodes INT
        Number of trials per scenario (default: 100).
        For endurance_60s, this is the number of 60 s matches (capped at 10).

    --seed INT
        Base random seed for reproducibility; episode i uses seed + i (default: 42).

    --render
        Open the rSoccer visualization window to watch trials live (default: off).

Output Metrics:
    Recv    : Striker touched/controlled the ball (<0.18 m) inside STRIKER_AREA.
    Goal    : Valid goals scored without entering opponent penalty area.
    Saved   : Shots touched/blocked by the goalkeeper that did not score.
    OOB     : Ball went out of bounds (missed pass or wide shot).
    Dead    : Ball got stuck stationary (<0.06 m/s for 2 s) beyond x = 3.5 m.
    OoA     : Blue 1 out-of-area entries (outside 1.5 < x < 3.5 or |y| < 3.0).
    Crash   : Crash fouls committed by Blue (>1.5 m/s projected impact).
    AvgTG   : Mean time from pass release (or start in stationary) to goal.

Examples:
    # Full headless benchmark against active goalkeeper (100 trials per scenario)
    python -m ssl_strategy_api.testing.run_test_striker --scenario all --episodes 100

    # Debug pass reception & aiming with an idle goalkeeper
    python -m ssl_strategy_api.testing.run_test_striker --scenario fast_pass --goalie idle --episodes 5 --render

    # Run 1 tournament endurance match live
    python -m ssl_strategy_api.testing.run_test_striker --scenario endurance_60s --episodes 1 --render
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field, fields
import math
import time

import numpy as np

from ssl_strategy_api.adapters.rsoccer import to_rsoccer_commands
from ssl_strategy_api.helpers import CrashFoulTracker, is_in_opponent_goal_area
from ssl_strategy_api.models import RobotIntent, TeamColor, TeamConfig, WorldState
from ssl_strategy_api.run_demos.run_rsoccer_exercise1 import _load_strategy
from ssl_strategy_api.run_demos.run_rsoccer_exercise3 import (
    PASSER_AREA,
    STATIONARY_X_LIMIT,
    STEP_SECONDS,
    STRIKER_AREA,
    STUCK_SECONDS,
    STUCK_SPEED_MPS,
    Exercise3Env,
    inside_area,
)
from ssl_strategy_api.strategies.exercise3_blue import StrikerStrategy
from ssl_strategy_api.strategies.exercise3_yellow import (
    GoalkeeperStrategy as Ex3GoalkeeperStrategy,
)
from ssl_strategy_api.strategies.goalkeeper import (
    GoalkeeperStrategy as BaselineGoalkeeperStrategy,
)
from ssl_strategy_api.testing.benchmark_logger import BenchmarkRecord, log_benchmark

DT = STEP_SECONDS  # 0.025 s (40 Hz)
MAX_EPISODE_STEPS = int(10.0 / DT)  # 10.0 s per single-pass + shot trial
ENDURANCE_STEPS = int(60.0 / DT)  # 60.0 s tournament-style endurance test
STUCK_MAX_STEPS = math.ceil(STUCK_SECONDS / DT)

TOUCH_DIST_M = 0.18
UNMARK_CLEARANCE_M = 0.35

PASSER_CFG = TeamConfig(TeamColor.BLUE, (0,), 1)
STRIKER_CFG = TeamConfig(TeamColor.BLUE, (1,), 1)
GOALIE_CFG = TeamConfig(TeamColor.YELLOW, (0,), -1)
INTERCEPTOR_CFG = TeamConfig(TeamColor.YELLOW, (1,), -1)


@dataclass
class StrikerScenarioStats:
    trials: int = 0
    received: int = 0
    goals: int = 0
    saved_by_goalie: int = 0
    out_of_bounds: int = 0
    oob_sideline: int = 0
    oob_goal_line: int = 0
    dead_balls: int = 0
    goal_area_fouls: int = 0
    out_of_area_events: int = 0
    crash_fouls: int = 0
    receive_times_s: list[float] = field(default_factory=list)
    goal_times_s: list[float] = field(default_factory=list)

    def summary_row(self, name: str) -> str:
        n = max(self.trials, 1)
        avg_tg = (
            f"{np.mean(self.goal_times_s):.2f}s"
            if self.goal_times_s
            else "  -  "
        )
        return (
            f"{name:<15} | {self.trials:>4} | "
            f"{100 * self.received / n:>6.1f}% | "
            f"{100 * self.goals / n:>6.1f}% | "
            f"{100 * self.saved_by_goalie / n:>6.1f}% | "
            f"{100 * self.out_of_bounds / n:>6.1f}% | "
            f"{100 * self.dead_balls / n:>6.1f}% | "
            f"{self.out_of_area_events:>4} | "
            f"{self.crash_fouls:>5} | {avg_tg:>6}"
        )


class _IdleGoalkeeper:
    def reset(self, seed=None) -> None:
        pass

    def decide(self, state: WorldState, config: TeamConfig) -> dict[int, RobotIntent]:
        return {0: RobotIntent()}


def _build_goalie(mode: str):
    if mode == "active":
        return BaselineGoalkeeperStrategy()
    if mode == "ex3":
        return Ex3GoalkeeperStrategy()
    if mode == "idle":
        return _IdleGoalkeeper()
    raise ValueError(f"Unknown goalie mode: {mode}")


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
    """Place the ball and set its velocity via RSimSSL frame reset."""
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
    """Place a robot at a specific pose (theta_deg in degrees for rSoccer Frame)."""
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


def _compute_pass_velocity(
    bx: float, by: float, tx: float, ty: float, speed: float
) -> tuple[float, float]:
    dx, dy = tx - bx, ty - by
    dist = max(math.hypot(dx, dy), 1e-6)
    return speed * dx / dist, speed * dy / dist


def _point_to_segment_dist(
    px: float, py: float, ax: float, ay: float, bx: float, by: float
) -> float:
    abx, aby = bx - ax, by - ay
    denom = abx * abx + aby * aby
    if denom < 1e-9:
        return math.hypot(px - ax, py - ay)
    t = max(0.0, min(1.0, ((px - ax) * abx + (py - ay) * aby) / denom))
    proj_x = ax + t * abx
    proj_y = ay + t * aby
    return math.hypot(px - proj_x, py - proj_y)


def _step_env(
    env: Exercise3Env,
    state: WorldState,
    striker,
    goalie,
    render_realtime: bool = False,
) -> WorldState:
    """Advance one 40 Hz step with Blue 1 (Striker) and Yellow 0 (Goalie) active."""
    t0 = time.monotonic() if render_realtime else 0.0
    commands = []
    commands.extend(to_rsoccer_commands(state, PASSER_CFG, {0: RobotIntent()}))
    commands.extend(
        to_rsoccer_commands(state, STRIKER_CFG, striker.decide(state, STRIKER_CFG))
    )
    commands.extend(
        to_rsoccer_commands(state, GOALIE_CFG, goalie.decide(state, GOALIE_CFG))
    )
    commands.extend(to_rsoccer_commands(state, INTERCEPTOR_CFG, {1: RobotIntent()}))

    next_state, _, _, _, _ = env.step(commands)
    if render_realtime:
        rem = DT - (time.monotonic() - t0)
        if rem > 0:
            time.sleep(rem)
    return next_state


def _log_striker_record(
    scenario: str,
    tag: str,
    seed: int,
    stats: StrikerScenarioStats,
    csv_path: str,
) -> None:
    n = max(stats.trials, 1)
    log_benchmark(
        BenchmarkRecord(
            test_suite="striker",
            scenario=scenario,
            model_tag=tag,
            seed=seed,
            trials=stats.trials,
            pass_received_pct=round(100 * stats.received / n, 2),
            goal_pct=round(100 * stats.goals / n, 2),
            avg_time_to_receive_s=(
                round(float(np.mean(stats.receive_times_s)), 3)
                if stats.receive_times_s
                else None
            ),
            avg_time_to_goal_s=(
                round(float(np.mean(stats.goal_times_s)), 3)
                if stats.goal_times_s
                else None
            ),
            goalie_save_pct=round(100 * stats.saved_by_goalie / n, 2),
            oob_sideline_pct=round(100 * stats.oob_sideline / n, 2),
            oob_endline_pct=round(100 * stats.oob_goal_line / n, 2),
            stationary_pct=round(100 * stats.dead_balls / n, 2),
            blue_ooa_count=stats.out_of_area_events,
            blue_crash_fouls=stats.crash_fouls,
        ),
        csv_path=csv_path,
    )

def run_single_trial_scenario(
    env: Exercise3Env,
    striker,
    goalie,
    scenario: str,
    episodes: int,
    base_seed: int,
    render_realtime: bool = False,
) -> StrikerScenarioStats:
    stats = StrikerScenarioStats()
    half_len = env.field.length / 2.0
    half_wid = env.field.width / 2.0
    half_goal = env.field.goal_width / 2.0

    for ep in range(episodes):
        ep_seed = int(base_seed + ep)
        rng = np.random.default_rng(ep_seed)
        env.reset(seed=ep_seed)
        striker.reset(seed=ep_seed)
        goalie.reset(seed=ep_seed)
        crashes = CrashFoulTracker(DT)

        passer_x = float(rng.uniform(-3.0, -1.9))
        passer_y = float(rng.uniform(-2.0, 2.0))
        striker_x = float(rng.uniform(1.9, 3.1))
        striker_y = float(rng.uniform(-2.0, 2.0))
        interceptor_x, interceptor_y = 0.0, -2.85  # Parked near bottom border by default

        pass_step = int(1.5 / DT)
        pass_speed = 3.0
        target_x, target_y = striker_x, striker_y

        if scenario == "stationary":
            pass_step = -1  # Ball already inside STRIKER_AREA
            bx = float(rng.uniform(1.8, 3.1))
            by = float(rng.uniform(-2.0, 2.0))
            while math.hypot(bx - striker_x, by - striker_y) < 0.30:
                bx = float(rng.uniform(1.8, 3.1))
                by = float(rng.uniform(-2.0, 2.0))
        elif scenario == "gentle_pass":
            y_base = float(rng.uniform(-1.8, 1.8))
            passer_y = y_base
            striker_y = float(np.clip(y_base + rng.uniform(-0.3, 0.3), -2.3, 2.3))
            target_x = float(rng.uniform(2.0, 2.9))
            target_y = float(np.clip(striker_y + rng.uniform(-0.25, 0.25), -2.4, 2.4))
            pass_speed = float(rng.uniform(2.5, 3.2))
            bx, by = passer_x + 0.15, passer_y
        elif scenario == "diagonal_pass":
            side = 1.0 if rng.random() < 0.5 else -1.0
            passer_y = side * float(rng.uniform(1.4, 2.4))
            striker_y = -side * float(rng.uniform(0.5, 2.0))
            target_x = float(rng.uniform(2.1, 3.0))
            target_y = -side * float(rng.uniform(1.0, 2.3))
            pass_speed = float(rng.uniform(3.5, 4.2))
            bx, by = passer_x + 0.15, passer_y
        elif scenario == "fast_pass":
            passer_y = float(rng.uniform(-1.8, 1.8))
            striker_y = float(rng.uniform(-1.8, 1.8))
            target_x = float(rng.uniform(2.2, 3.0))
            target_y = float(np.clip(striker_y + rng.uniform(-0.4, 0.4), -2.3, 2.3))
            pass_speed = float(rng.uniform(4.3, 5.0))
            bx, by = passer_x + 0.15, passer_y
        elif scenario == "open_space":
            pass_step = int(2.5 / DT)
            passer_y = float(rng.uniform(-1.5, 1.5))
            striker_y = float(rng.uniform(-1.5, 1.5))
            bx, by = passer_x + 0.15, passer_y
            # Place Yellow 1 directly on the initial pass line at x = 0.0
            t_mid = (0.0 - bx) / (striker_x - bx)
            interceptor_x = 0.0
            interceptor_y = float(np.clip(by + t_mid * (striker_y - by), -2.5, 2.5))
            pass_speed = float(rng.uniform(3.3, 4.0))
        else:
            raise ValueError(f"Unknown scenario: {scenario}")

        _set_robot(env, True, 0, passer_x, passer_y, theta_deg=0.0)
        _set_robot(env, True, 1, striker_x, striker_y, theta_deg=0.0)
        _set_robot(env, False, 0, 4.3, 0.0, theta_deg=180.0)
        _set_robot(env, False, 1, interceptor_x, interceptor_y, theta_deg=180.0)
        state = _set_ball(env, bx, by, 0.0, 0.0)

        was_out = False
        has_received = False
        goalie_touched = False
        stuck_steps = 0
        release_step = 0 if scenario == "stationary" else pass_step
        outcome = "timeout"

        for step in range(MAX_EPISODE_STEPS):
            if step == pass_step:
                cur_b1 = state.robots_blue.get(1)
                cur_y1 = state.robots_yellow.get(1)
                if scenario == "open_space" and cur_b1 is not None and cur_y1 is not None:
                    clearance = _point_to_segment_dist(
                        cur_y1.x_m,
                        cur_y1.y_m,
                        state.ball.x_m,
                        state.ball.y_m,
                        cur_b1.x_m,
                        cur_b1.y_m,
                    )
                    if clearance >= UNMARK_CLEARANCE_M and inside_area(
                        cur_b1.x_m, cur_b1.y_m, STRIKER_AREA
                    ):
                        # Reward good off-ball movement with a direct pass to Blue 1
                        target_x, target_y = cur_b1.x_m, cur_b1.y_m
                    else:
                        # Pass into the open side away from the blocker
                        open_side = -1.0 if cur_y1.y_m >= 0.0 else 1.0
                        target_x = 2.5
                        target_y = open_side * 1.9

                vx, vy = _compute_pass_velocity(
                    state.ball.x_m, state.ball.y_m, target_x, target_y, pass_speed
                )
                state = _set_ball(env, state.ball.x_m, state.ball.y_m, vx, vy)

            state = _step_env(env, state, striker, goalie, render_realtime=render_realtime)

            b1 = state.robots_blue.get(1)
            y0 = state.robots_yellow.get(0)
            ball = state.ball
            if b1 is None or ball is None:
                continue

            blue_crashes, _ = crashes.update(state)
            stats.crash_fouls += blue_crashes

            out_now = not inside_area(b1.x_m, b1.y_m, STRIKER_AREA)
            if out_now and not was_out:
                stats.out_of_area_events += 1
            was_out = out_now

            if (
                not has_received
                and inside_area(ball.x_m, ball.y_m, STRIKER_AREA)
                and math.hypot(ball.x_m - b1.x_m, ball.y_m - b1.y_m) < TOUCH_DIST_M
            ):
                has_received = True
                stats.receive_times_s.append(max(0, step - release_step) * DT)

            if y0 is not None and math.hypot(ball.x_m - y0.x_m, ball.y_m - y0.y_m) < TOUCH_DIST_M:
                goalie_touched = True

            if is_in_opponent_goal_area(b1.x_m, b1.y_m, env.field, 1):
                outcome = "goal_area_foul"
                break

            if ball.x_m >= half_len and abs(ball.y_m) <= half_goal:
                outcome = "goal"
                stats.goal_times_s.append(max(0, step - release_step) * DT)
                break

            if abs(ball.y_m) >= half_wid:
                outcome = "oob_sideline"
                break

            if abs(ball.x_m) >= half_len:
                outcome = "oob_goal_line"
                break

            if ball.x_m > STATIONARY_X_LIMIT and math.hypot(ball.vx_mps, ball.vy_mps) < STUCK_SPEED_MPS:
                stuck_steps += 1
                if stuck_steps >= STUCK_MAX_STEPS:
                    outcome = "dead"
                    break
            else:
                stuck_steps = 0

        stats.trials += 1
        if has_received:
            stats.received += 1

        if outcome == "goal":
            stats.goals += 1
        elif outcome == "goal_area_foul":
            stats.goal_area_fouls += 1
        elif goalie_touched and has_received:
            stats.saved_by_goalie += 1
        elif outcome == "oob_sideline":
            stats.out_of_bounds += 1
            stats.oob_sideline += 1
        elif outcome == "oob_goal_line":
            stats.out_of_bounds += 1
            stats.oob_goal_line += 1
        elif outcome in ("dead", "timeout"):
            stats.dead_balls += 1

    return stats


def run_endurance_60s(
    env: Exercise3Env,
    striker,
    goalie,
    episodes: int,
    base_seed: int,
    render_realtime: bool = False,
) -> StrikerScenarioStats:
    """60 s continuous run: ball respawns without resetting robot poses or strategy state."""
    stats = StrikerScenarioStats()
    half_len = env.field.length / 2.0
    half_wid = env.field.width / 2.0
    half_goal = env.field.goal_width / 2.0
    prep_steps = int(1.2 / DT)

    for ep in range(episodes):
        ep_seed = int(base_seed + ep)
        rng = np.random.default_rng(ep_seed)
        env.reset(seed=ep_seed)
        striker.reset(seed=ep_seed)
        goalie.reset(seed=ep_seed)
        crashes = CrashFoulTracker(DT)

        _set_robot(env, True, 0, -2.8, 0.0, theta_deg=0.0)
        _set_robot(env, True, 1, 2.5, 0.0, theta_deg=0.0)
        _set_robot(env, False, 0, 4.3, 0.0, theta_deg=180.0)
        state = _set_robot(env, False, 1, 0.0, -2.85, theta_deg=180.0)

        was_out = False
        has_received = False
        goalie_touched = False
        stuck_steps = 0
        steps_since_spawn = 0

        def spawn_next_pass() -> None:
            nonlocal state, has_received, goalie_touched, stuck_steps, steps_since_spawn
            bx = float(rng.uniform(PASSER_AREA[0] + 0.3, PASSER_AREA[1] - 0.3))
            by = float(rng.uniform(-2.2, 2.2))
            state = _set_ball(env, bx, by, 0.0, 0.0)
            has_received = False
            goalie_touched = False
            stuck_steps = 0
            steps_since_spawn = 0

        spawn_next_pass()

        for _ in range(ENDURANCE_STEPS):
            if steps_since_spawn == prep_steps:
                tx = float(rng.uniform(2.0, 3.0))
                ty = float(rng.uniform(-2.1, 2.1))
                spd = float(rng.uniform(2.8, 4.3))
                vx, vy = _compute_pass_velocity(
                    state.ball.x_m, state.ball.y_m, tx, ty, spd
                )
                state = _set_ball(env, state.ball.x_m, state.ball.y_m, vx, vy)

            state = _step_env(env, state, striker, goalie, render_realtime=render_realtime)
            steps_since_spawn += 1

            b1 = state.robots_blue.get(1)
            y0 = state.robots_yellow.get(0)
            ball = state.ball
            if b1 is None or ball is None:
                continue

            blue_crashes, _ = crashes.update(state)
            stats.crash_fouls += blue_crashes

            out_now = not inside_area(b1.x_m, b1.y_m, STRIKER_AREA)
            if out_now and not was_out:
                stats.out_of_area_events += 1
            was_out = out_now

            if (
                not has_received
                and inside_area(ball.x_m, ball.y_m, STRIKER_AREA)
                and math.hypot(ball.x_m - b1.x_m, ball.y_m - b1.y_m) < TOUCH_DIST_M
            ):
                has_received = True
                stats.receive_times_s.append(max(0, steps_since_spawn - prep_steps) * DT)

            if y0 is not None and math.hypot(ball.x_m - y0.x_m, ball.y_m - y0.y_m) < TOUCH_DIST_M:
                goalie_touched = True

            finished_reason = None
            if ball.x_m >= half_len and abs(ball.y_m) <= half_goal:
                finished_reason = "goal"
                stats.goal_times_s.append(max(0, steps_since_spawn - prep_steps) * DT)
            elif abs(ball.y_m) >= half_wid:
                finished_reason = "oob_sideline"
            elif abs(ball.x_m) >= half_len:
                finished_reason = "oob_goal_line"
            else:
                if (
                    ball.x_m > STATIONARY_X_LIMIT
                    and math.hypot(ball.vx_mps, ball.vy_mps) < STUCK_SPEED_MPS
                ):
                    stuck_steps += 1
                else:
                    stuck_steps = 0
                if stuck_steps >= STUCK_MAX_STEPS or steps_since_spawn >= int(8.0 / DT):
                    finished_reason = "dead"

            if finished_reason is not None:
                stats.trials += 1
                if has_received:
                    stats.received += 1
                if finished_reason == "goal":
                    stats.goals += 1
                elif goalie_touched and has_received:
                    stats.saved_by_goalie += 1
                elif finished_reason == "oob_sideline":
                    stats.out_of_bounds += 1
                    stats.oob_sideline += 1
                elif finished_reason == "oob_goal_line":
                    stats.out_of_bounds += 1
                    stats.oob_goal_line += 1
                else:
                    stats.dead_balls += 1
                spawn_next_pass()

    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Blue 1 StrikerStrategy.")
    parser.add_argument(
        "--scenario",
        choices=[
            "all",
            "stationary",
            "gentle_pass",
            "diagonal_pass",
            "fast_pass",
            "open_space",
            "endurance_60s",
        ],
        default="all",
    )
    parser.add_argument(
        "--striker-strategy",
        default=None,
        help="Optional module:ClassName override (default: exercise3_blue:StrikerStrategy).",
    )
    parser.add_argument(
        "--goalie",
        choices=["active", "idle", "ex3"],
        default="active",
        help="Goalkeeper opponent mode (default: active).",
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
    striker = (
        _load_strategy(args.striker_strategy)
        if args.striker_strategy
        else StrikerStrategy()
    )
    goalie = _build_goalie(args.goalie)

    scenarios = (
        [
            "stationary",
            "gentle_pass",
            "diagonal_pass",
            "fast_pass",
            "open_space",
            "endurance_60s",
        ]
        if args.scenario == "all"
        else [args.scenario]
    )

    header = (
        f"{'Scenario':<15} | {'N':>4} | {'Recv':>7} | {'Goal':>7} | "
        f"{'Saved':>7} | {'OOB':>7} | {'Dead':>7} | {'OoA':>4} | {'Crash':>5} | {'AvgTG':>6}"
    )
    print(header)
    print("-" * len(header))

    try:
        for sc in scenarios:
            if sc == "endurance_60s":
                n_matches = max(1, min(args.episodes, 10))
                stats = run_endurance_60s(
                    env, striker, goalie, n_matches, args.seed, render_realtime=args.render
                )
            else:
                stats = run_single_trial_scenario(
                    env,
                    striker,
                    goalie,
                    sc,
                    args.episodes,
                    args.seed,
                    render_realtime=args.render,
                )
            print(stats.summary_row(sc))
            _log_striker_record(sc, args.tag, args.seed, stats, args.out_csv)
    finally:
        env.close()


if __name__ == "__main__":
    main()