import argparse
import math
from typing import Mapping

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import CheckpointCallback, EvalCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.monitor import Monitor

from ssl_strategy_api import MAX_KICK_SPEED_MPS
from ssl_strategy_api.adapters.rsoccer import to_rsoccer_commands
from ssl_strategy_api.models import RobotIntent, WorldState
from ssl_strategy_api.run_demos.run_rsoccer_exercise3 import Exercise3Env
from ssl_strategy_api.strategies.striker_features import *

STRIKER_OBS_DIM = 13
STRIKER_ACT_DIM = 4

MAX_SPEED = 2.0
MAX_ANGULAR_SPEED = 3.0
NEAR_SCALE = 7.5

STRIKER_ID = 1
KEEPER_ID = 0

GOAL_LINE_X = 4.5
GOAL_HALF_WIDTH = 0.65
STRIKER_AREA = (1.5, 3.5, -3.0, 3.0)

class StrikerShootingEnv(gym.Env):
    """
    Pure shooting environment for the striker SAC policy:
    - Every episode begins after the striker has already approached the ball,
      with randomized ball/striker positions inside `striker_area` and `infrared=True`.
    - SAC controls the striker from step 0 solely to keep control, aim past the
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
    ):
        super().__init__()
        self.inner = Exercise3Env(render_mode=render_mode)
        self.yellow_strategy = yellow_strategy
        self.striker_area = striker_area
        self.dribbler_offset_m = dribbler_offset_m

        self.action_space = spaces.Box(-1.0, 1.0, shape=(STRIKER_ACT_DIM,), dtype=np.float32)
        self.observation_space = spaces.Box(-math.inf, math.inf, shape=(STRIKER_OBS_DIM,), dtype=np.float32)

        self.action_repeat = action_repeat
        self.max_steps = max_steps
        self.rng = np.random.default_rng()
        self.state: WorldState | None = None
        self.steps = 0
        self.prev_has_ball = True
        self.prev_ball_pos: tuple[float, float] | None = None
        self.goal_scored = False
        self.shot_taken = False

    def _spawn_ball_with_striker(self, state: WorldState) -> WorldState:
        """
        Sample a random ball position in `striker_area`, place the striker right behind
        the ball at a randomized heading, and set `infrared = True`.
        """
        x_min, x_max, y_min, y_max = self.striker_area
        margin = 0.25

        bx = float(self.rng.uniform(x_min + margin, x_max - margin))
        by = float(self.rng.uniform(y_min + margin, y_max - margin))
        yaw = float(self.rng.uniform(-0.85, 0.85))

        sx = bx - self.dribbler_offset_m * math.cos(yaw)
        sy = by - self.dribbler_offset_m * math.sin(yaw)

        striker = state.robots_blue.get(STRIKER_ID)
        if striker is not None:
            striker.x_m = sx
            striker.y_m = sy
            striker.heading_rad = yaw
            striker.vx_mps = 0.0
            striker.vy_mps = 0.0
            striker.angular_velocity_rad_s = 0.0
            striker.infrared = True

        if state.ball is not None:
            state.ball.x_m = bx
            state.ball.y_m = by
            state.ball.vx_mps = 0.0
            state.ball.vy_mps = 0.0

        # Sync underlying simulator state if exposed
        raw_env = getattr(self.inner, "env", None) or getattr(self.inner, "unwrapped", None)
        if raw_env is not None and hasattr(raw_env, "state"):
            sim_state = raw_env.state
            if hasattr(sim_state, "robots_blue") and STRIKER_ID in sim_state.robots_blue:
                r = sim_state.robots_blue[STRIKER_ID]
                r.x_m, r.y_m, r.heading_rad = sx, sy, yaw
                r.vx_mps = r.vy_mps = r.angular_velocity_rad_s = 0.0
                r.infrared = True
            if hasattr(sim_state, "ball") and sim_state.ball is not None:
                sim_state.ball.x_m = bx
                sim_state.ball.y_m = by
                sim_state.ball.vx_mps = 0.0
                sim_state.ball.vy_mps = 0.0

        return state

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
        return build_striker_obs(state), {}

    def _sim_step(self, action: np.ndarray):
        self.steps += 1

        # SAC controls the striker directly for shooting
        s_intent = striker_intent(action, striker_id=STRIKER_ID)
        if s_intent[STRIKER_ID].kick_speed_mps > 0.0:
            self.shot_taken = True

        # Keep passer idle and run yellow goalkeeper/defense if provided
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

        # Small per-step penalty to encourage timely shooting
        reward -= 0.01

        # End episode on miss, out-of-bounds, stopped ball after kick, or losing possession without kicking
        ball = next_state.ball
        failed = False
        if ball is not None:
            ball_speed = math.hypot(ball.vx_mps, ball.vy_mps)
            if self.shot_taken and not self.goal_scored:
                if ball.x_m >= GOAL_LINE_X or abs(ball.y_m) > 3.0 or ball_speed < 0.15:
                    reward -= 5.0
                    failed = True
            elif not self.shot_taken and not self.prev_has_ball and ball_speed < 0.25:
                # Dropped the ball without taking a shot
                reward -= 3.0
                failed = True

        terminated = bool(done or self.goal_scored or failed)
        truncated = (not terminated) and (self.steps >= self.max_steps)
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
        info = {"is_success": self.goal_scored}
        return build_striker_obs(self.state), total_reward, terminated, truncated, info

    def close(self):
        self.inner.close()


def make_env(yellow_strategy_fn=None, action_repeat: int = 1, max_steps: int = 60, seed: int = 0):
    def _init():
        env = StrikerShootingEnv(
            yellow_strategy=yellow_strategy_fn() if yellow_strategy_fn is not None else None,
            action_repeat=action_repeat,
            max_steps=max_steps,
        )
        env = Monitor(env)
        env.reset(seed=seed)
        return env

    return _init


def train_striker(
    yellow_strategy_fn=None,
    total_timesteps: int = 100_000,
    n_envs: int = 4,
    action_repeat: int = 1,
    max_steps: int = 60,
    save_path: str = "sac_striker_shooter",
    log_dir: str = "logs/sac_striker",
    seed: int = 42,
):
    vec_env = make_vec_env(
        make_env(yellow_strategy_fn=yellow_strategy_fn, action_repeat=action_repeat, max_steps=max_steps, seed=seed),
        n_envs=n_envs,
        seed=seed,
    )
    eval_env = make_env(
        yellow_strategy_fn=yellow_strategy_fn,
        action_repeat=action_repeat,
        max_steps=max_steps,
        seed=seed + 100,
    )()

    callbacks = [
        CheckpointCallback(save_freq=25_000 // max(n_envs, 1), save_path="models/checkpoints", name_prefix="sac_striker"),
        EvalCallback(
            eval_env,
            best_model_save_path="models/best_striker",
            log_path=log_dir,
            eval_freq=10_000 // max(n_envs, 1),
            n_eval_episodes=20,
            deterministic=True,
        ),
    ]

    model = SAC(
        policy="MlpPolicy",
        env=vec_env,
        learning_rate=3e-4,
        buffer_size=200_000,
        learning_starts=5_000,
        batch_size=256,
        tau=0.005,
        gamma=0.99,
        train_freq=1,
        gradient_steps=1,
        ent_coef="auto",
        policy_kwargs=dict(net_arch=[256, 256]),
        tensorboard_log=log_dir,
        verbose=1,
        seed=seed,
    )
    model.learn(total_timesteps=total_timesteps, callback=callbacks)
    model.save(save_path)
    vec_env.close()
    eval_env.close()
    return model


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train SAC shooting-only striker policy")
    parser.add_argument("--timesteps", type=int, default=200_000)
    parser.add_argument("--n-envs", type=int, default=4)
    parser.add_argument("--action-repeat", type=int, default=1)
    parser.add_argument("--max-steps", type=int, default=60)
    parser.add_argument("--save-path", type=str, default="models/sac_striker_shooter")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    train_striker(
        yellow_strategy_fn=None,
        total_timesteps=args.timesteps,
        n_envs=args.n_envs,
        action_repeat=args.action_repeat,
        max_steps=args.max_steps,
        save_path=args.save_path,
        seed=args.seed,
    )