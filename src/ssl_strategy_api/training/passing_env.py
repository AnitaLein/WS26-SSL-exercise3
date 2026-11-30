import math

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from ssl_strategy_api.adapters.rsoccer import to_rsoccer_commands
from ssl_strategy_api.run_demos.run_rsoccer_exercise3 import Exercise3Env
from ssl_strategy_api.strategies.passer_rule_executor import (
    PASSER_AREA,
    STRIKER_AREA,
    PasserExecState,
    compute_lane_clearance,
    execute_rule_pass_to_target,
)
from ssl_strategy_api.strategies.passing_features import (
    ACT_DIM,
    MAX_Y,
    MIN_Y,
    OBS_DIM,
    PASSER_AREA_LEFT,
    PASSER_AREA_RIGHT,
    PASSER_ID,
    STRIKER_AREA_LEFT,
    STRIKER_AREA_RIGHT,
    STRIKER_ID,
    action_to_striker_target,
    build_obs,
    find_interceptor,
)

PASS_COMPLETED_REASON = "PASS COMPLETED"


class PassingEnv(gym.Env):
    """SAC chooses (target_x, target_y, kick_pref); rule controller positions, aims, and kicks."""

    def __init__(self, yellow_strategy, action_repeat=1, render_mode=None):
        super().__init__()
        self.inner = Exercise3Env(render_mode=render_mode)
        self.yellow = yellow_strategy
        self.action_space = spaces.Box(-1.0, 1.0, shape=(ACT_DIM,), dtype=np.float32)
        self.observation_space = spaces.Box(-math.inf, math.inf, shape=(OBS_DIM,), dtype=np.float32)
        self.max_steps = 250
        self.action_repeat = action_repeat
        self.exec_state = PasserExecState()
        self._init_episode_trackers()

    def _init_episode_trackers(self):
        self.steps = 0
        self.episode_reward = 0.0
        self.exec_state.reset()
        self.ball_kicked = False
        self.last_target: tuple[float, float] | None = None
        self.prev_ball_to_target = None
        self.min_interceptor_dist = float("inf")
        self.out_of_bounds_penalized = False
        self.intercept_penalized = False
        self.stalled_in_interceptor_penalized = False
        self.good_pass_zone_rewarded = False
        self.good_pass_prox_rewarded = False

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        state, _ = self.inner.reset(seed=seed)
        self.yellow.reset()
        self.state = state
        self._init_episode_trackers()
        return build_obs(state), {}

    def _sim_step(self, action):
        self.steps += 1
        tx, ty, kick_pref = action_to_striker_target(action)
        self.last_target = (tx, ty)

        passer_intent_map, did_kick = execute_rule_pass_to_target(
            state=self.state,
            passer_id=PASSER_ID,
            target_x=tx,
            target_y=ty,
            kick_pref=kick_pref,
            exec_state=self.exec_state,
            passer_area=PASSER_AREA,
            striker_area=STRIKER_AREA,
        )
        if did_kick:
            self.ball_kicked = True

        interceptor_intent = self.yellow.decide(self.state, self.inner.interceptor_config)
        commands = to_rsoccer_commands(self.state, self.inner.passer_config, passer_intent_map)
        commands += to_rsoccer_commands(self.state, self.inner.interceptor_config, interceptor_intent)

        state, _, done, _, _ = self.inner.step(commands)
        reason = self.inner.reason
        terminated = done
        truncated = not done and self.steps >= self.max_steps

        striker = state.robots_blue.get(STRIKER_ID)
        if striker and striker.infrared:
            terminated = True
            truncated = False
            reason = PASS_COMPLETED_REASON

        reward = self._reward(state, terminated, truncated, reason, tx, ty, did_kick)
        self.state = state
        return reward, terminated, truncated, reason

    def step(self, action):
        total_reward = 0.0
        terminated = False
        truncated = False
        reason = None

        for _ in range(self.action_repeat):
            reward, terminated, truncated, reason = self._sim_step(action)
            total_reward += reward
            if terminated or truncated:
                break

        self.episode_reward += total_reward
        info = {"is_success": reason == PASS_COMPLETED_REASON}

        if terminated or truncated:
            print(
                f"[PassingEnv] step={self.steps:03d} | "
                f"reason={reason or ('TRUNCATED' if truncated else 'DONE')} | "
                f"ep_reward={self.episode_reward:7.2f} | "
                f"success={info['is_success']}"
            )
            self.episode_reward = 0.0

        return build_obs(self.state), total_reward, terminated, truncated, info

    def _out_of_area_penalty(self, robot) -> float:
        x_min, x_max, y_min, y_max = PASSER_AREA
        dx = max(0.0, x_min - robot.x_m, robot.x_m - x_max)
        dy = max(0.0, y_min - robot.y_m, robot.y_m - y_max)
        dist_outside = math.hypot(dx, dy)
        if dist_outside <= 0.0:
            return 0.0
        return 2.5 + 10.0 * dist_outside + 15.0 * (dist_outside ** 2)

    def _out_of_bounds_penalty(self, ball, field_half_length: float = 4.5) -> float:
        if self.out_of_bounds_penalized:
            return 0.0
        left_oob = max(0.0, (-field_half_length) - ball.x_m)
        top_oob = max(0.0, ball.y_m - MAX_Y)
        bottom_oob = max(0.0, MIN_Y - ball.y_m)
        if left_oob > 0.0 or top_oob > 0.0 or bottom_oob > 0.0:
            self.out_of_bounds_penalized = True
            excess = left_oob + top_oob + bottom_oob
            return 30.0 + 10.0 * min(excess, 2.0)
        return 0.0

    def _reward(
        self,
        state,
        terminated: bool,
        truncated: bool,
        reason,
        tx: float,
        ty: float,
        did_kick: bool,
    ) -> float:
        passer = state.robots_blue.get(PASSER_ID)
        striker = state.robots_blue.get(STRIKER_ID)
        interceptor = find_interceptor(state)
        ball = state.ball

        if passer is None or striker is None or ball is None:
            return 0.0

        reward = -0.02
        reward -= self._out_of_area_penalty(passer)

        clearance, _ = compute_lane_clearance(state, passer, tx, ty)
        striker_to_target = math.hypot(striker.x_m - tx, striker.y_m - ty)
        reach_score = max(0.0, 1.0 - striker_to_target / 2.2)
        clear_score = max(0.0, min(1.0, (clearance - 0.35) / 1.15))

        # 1. Reward SAC for selecting a clear, reachable target inside STRIKER_AREA
        if bool(passer.infrared):
            reward += 0.20 * clear_score + 0.15 * reach_score
            if self.exec_state.hold_steps > 25:
                reward -= 0.04 * (self.exec_state.hold_steps - 25)

        if did_kick:
            reward += 10.0 * clear_score + 8.0 * reach_score

        # 2. In-flight progress toward chosen target & striker
        ball_speed = math.hypot(ball.vx_mps, ball.vy_mps)
        ball_to_target = math.hypot(tx - ball.x_m, ty - ball.y_m)
        if self.ball_kicked and self.prev_ball_to_target is not None:
            reward += 4.0 * (self.prev_ball_to_target - ball_to_target)
        self.prev_ball_to_target = ball_to_target

        if self.ball_kicked and interceptor is not None:
            ball_to_int = math.hypot(ball.x_m - interceptor.x_m, ball.y_m - interceptor.y_m)
            self.min_interceptor_dist = min(self.min_interceptor_dist, ball_to_int)
            if ball_to_int < 0.70:
                reward -= 0.08 * (1.0 - ball_to_int / 0.70)

        in_interceptor_zone = PASSER_AREA_RIGHT < ball.x_m < STRIKER_AREA_LEFT
        if (
            self.ball_kicked
            and in_interceptor_zone
            and ball_speed < 0.85
            and not self.stalled_in_interceptor_penalized
        ):
            self.stalled_in_interceptor_penalized = True
            reward -= 18.0

        in_striker_area = (
            STRIKER_AREA_LEFT <= ball.x_m <= STRIKER_AREA_RIGHT
            and MIN_Y <= ball.y_m <= MAX_Y
        )
        if self.ball_kicked and in_striker_area and not self.good_pass_zone_rewarded:
            self.good_pass_zone_rewarded = True
            reward += 35.0 + 4.0 * min(self.min_interceptor_dist, 1.5)

        ball_to_striker = math.hypot(striker.x_m - ball.x_m, striker.y_m - ball.y_m)
        if self.ball_kicked and ball_to_striker < 0.45 and not self.good_pass_prox_rewarded:
            self.good_pass_prox_rewarded = True
            reward += 35.0 * (0.5 + 0.5 * max(0.0, 1.0 - ball_to_striker / 0.45))

        reward -= self._out_of_bounds_penalty(ball)

        if interceptor is not None and not self.intercept_penalized:
            int_dist = math.hypot(interceptor.x_m - ball.x_m, interceptor.y_m - ball.y_m)
            if bool(getattr(interceptor, "infrared", False)) or (self.ball_kicked and int_dist < 0.20):
                self.intercept_penalized = True
                reward -= 35.0

        if striker.infrared:
            reward += 160.0 + 15.0 * min(self.min_interceptor_dist, 1.5)
        elif terminated or truncated:
            reward -= 60.0 if not self.ball_kicked else 10.0

        return float(reward)

    def close(self):
        self.inner.close()