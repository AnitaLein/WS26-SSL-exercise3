import math
from dataclasses import replace

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from ssl_strategy_api.adapters.rsoccer import to_rsoccer_commands
from ssl_strategy_api.models import RobotIntent, WorldState
from ssl_strategy_api.run_demos.run_rsoccer_exercise3 import Exercise3Env
from ssl_strategy_api.strategies.striker_features import (
    GOAL_HALF_WIDTH,
    GOAL_LINE_X,
    STRIKER_ACT_DIM,
    STRIKER_ID,
    STRIKER_OBS_DIM,
    build_striker_obs,
    striker_goal_reward,
    striker_intent,
)

STRIKER_AREA = (1.5, 3.5, -3.0, 3.0)


class StrikerEnv(gym.Env):
    """
    Pure shooting environment for the striker SAC policy:
    - Begins with randomized ball/striker positions inside `striker_area` and `infrared=True`.
    - SAC controls the striker from step 0 to keep control, aim past the
      goalkeeper, and shoot into the goal.
    """

    def __init__(
        self,
        yellow_strategy=None,
        striker_area: tuple[float, float, float, float] = STRIKER_AREA,
        dribbler_offset_m: float = 0.09,
        action_repeat: int = 1,
        max_steps: int = 60,
        render_mode: str | None = None,
        debug: bool = False,
    ):
        super().__init__()
        self.inner = Exercise3Env(render_mode=render_mode)
        self.yellow_strategy = yellow_strategy
        self.striker_area = striker_area
        self.dribbler_offset_m = dribbler_offset_m
        self.debug = debug

        self.action_space = spaces.Box(-1.0, 1.0, shape=(STRIKER_ACT_DIM,), dtype=np.float32)
        self.observation_space = spaces.Box(
            -math.inf, math.inf, shape=(STRIKER_OBS_DIM,), dtype=np.float32
        )

        self.action_repeat = action_repeat
        self.max_steps = max_steps
        self.rng = np.random.default_rng()
        self.state: WorldState | None = None
        self.steps = 0
        self.prev_has_ball = True
        self.prev_ball_pos: tuple[float, float] | None = None
        self.goal_scored = False
        self.shot_taken = False
        self.shot_step: int | None = None
        self.last_fail_reason: str | None = None

    def _spawn_ball_with_striker(self, state: WorldState) -> WorldState:
        x_min, x_max, y_min, y_max = self.striker_area
        margin = 0.25

        bx = float(self.rng.uniform(x_min + margin, x_max - margin))
        by = float(self.rng.uniform(y_min + margin, y_max - margin))
        yaw = float(self.rng.uniform(-0.85, 0.85))

        sx = bx - self.dribbler_offset_m * math.cos(yaw)
        sy = by - self.dribbler_offset_m * math.sin(yaw)

        robots_blue = dict(state.robots_blue)
        striker = robots_blue.get(STRIKER_ID)
        if striker is not None:
            robots_blue[STRIKER_ID] = replace(
                striker,
                x_m=sx,
                y_m=sy,
                heading_rad=yaw,
                vx_mps=0.0,
                vy_mps=0.0,
                angular_velocity_rad_s=0.0,
                infrared=True,
            )

        ball = state.ball
        if ball is not None:
            ball = replace(
                ball,
                x_m=bx,
                y_m=by,
                vx_mps=0.0,
                vy_mps=0.0,
            )

        return replace(
            state,
            robots_blue=robots_blue,
            ball=ball,
        )

    def reset(self, *, seed: int | None = None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self.rng = np.random.default_rng(seed)

        state, _ = self.inner.reset(seed=seed)
        if self.yellow_strategy is not None and hasattr(self.yellow_strategy, "reset"):
            self.yellow_strategy.reset()

        state = self._spawn_ball_with_striker(state)
        self.state = state
        self.steps = 0
        self.prev_has_ball = True
        self.prev_ball_pos = (state.ball.x_m, state.ball.y_m) if state.ball is not None else None
        self.goal_scored = False
        self.shot_taken = False
        self.shot_step = None
        self.last_fail_reason = None
        return build_striker_obs(state), {}

    def _sim_step(self, action: np.ndarray):
        self.steps += 1

        s_intent = striker_intent(action, striker_id=STRIKER_ID)
        if s_intent[STRIKER_ID].kick_speed_mps > 0.0 and not self.shot_taken:
            self.shot_taken = True
            self.shot_step = self.steps

        passer_cmd = {
            0: RobotIntent(
                vx_mps=0.0,
                vy_mps=0.0,
                angular_velocity_rad_s=0.0,
                dribbler=False,
                kick_speed_mps=0.0,
            )
        }
        yellow_cmd = (
            self.yellow_strategy.decide(self.state, self.inner.interceptor_config)
            if self.yellow_strategy is not None
            else {}
        )

        commands = to_rsoccer_commands(self.state, self.inner.passer_config, passer_cmd)
        commands += to_rsoccer_commands(self.state, self.inner.striker_config, s_intent)
        if yellow_cmd:
            commands += to_rsoccer_commands(self.state, self.inner.interceptor_config, yellow_cmd)

        next_state, _, done, _, _ = self.inner.step(commands)

        reward, self.prev_has_ball, self.prev_ball_pos, self.goal_scored = striker_goal_reward(
            state=next_state,
            prev_has_ball=self.prev_has_ball,
            prev_ball_pos=self.prev_ball_pos,
            goal_scored=self.goal_scored,
            striker_id=STRIKER_ID,
            goal_x=GOAL_LINE_X,
            goal_half_width=GOAL_HALF_WIDTH,
        )

        reward -= 0.01

        ball = next_state.ball
        failed = False
        fail_reason = None
        if ball is not None:
            ball_speed = math.hypot(ball.vx_mps, ball.vy_mps)
            steps_since_shot = (self.steps - self.shot_step) if self.shot_step is not None else 0

            if self.shot_taken and not self.goal_scored:
                if ball.x_m >= GOAL_LINE_X:
                    reward -= 5.0
                    failed = True
                    fail_reason = "missed_goal_x"
                elif abs(ball.y_m) > 3.0:
                    reward -= 5.0
                    failed = True
                    fail_reason = "ball_out_y"
                elif steps_since_shot > 4 and ball_speed < 0.15:
                    reward -= 5.0
                    failed = True
                    fail_reason = "shot_stalled"
            elif not self.shot_taken and not self.prev_has_ball and ball_speed < 0.25 and self.steps > 3:
                reward -= 3.0
                failed = True
                fail_reason = "lost_ball_stalled"

        if done and not fail_reason:
            fail_reason = f"inner_done:{getattr(self.inner, 'reason', None)}"

        self.last_fail_reason = fail_reason
        terminated = bool(done or self.goal_scored or failed)
        truncated = (not terminated) and (self.steps >= self.max_steps)

        if self.debug and (terminated or truncated):
            b_info = (
                f"ball=({ball.x_m:.2f}, {ball.y_m:.2f}) v={math.hypot(ball.vx_mps, ball.vy_mps):.2f}"
                if ball is not None
                else "ball=None"
            )
            print(
                f"[StrikerEnv] step={self.steps} term={terminated} trunc={truncated} "
                f"goal={self.goal_scored} fail={failed} reason={fail_reason} {b_info}"
            )

        self.state = next_state
        return reward, terminated, truncated

    def step(self, action: np.ndarray):
        total_reward = 0.0
        terminated = False
        truncated = False
        for _ in range(self.action_repeat):
            r, terminated, truncated = self._sim_step(action)
            total_reward += r
            if terminated or truncated:
                break
        info = {
            "is_success": self.goal_scored,
            "fail_reason": self.last_fail_reason,
        }
        return build_striker_obs(self.state), total_reward, terminated, truncated, info

    def close(self):
        self.inner.close()