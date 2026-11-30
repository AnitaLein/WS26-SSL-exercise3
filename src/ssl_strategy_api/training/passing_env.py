import math
import gymnasium as gym
import numpy as np
from gymnasium import spaces

from ssl_strategy_api import RobotIntent
from ssl_strategy_api.adapters.rsoccer import to_rsoccer_commands
from ssl_strategy_api.run_demos.run_rsoccer_exercise3 import (
    EPISODE_SECONDS,
    PASSER_AREA,
    STEP_SECONDS,
    Exercise3Env,
)
from ssl_strategy_api.strategies.passing_features import (
    OBS_DIM,
    build_passer_obs,
    passer_action_to_intent,
)

PASSER_ID = 0
STRIKER_ID = 1
GOALKEEPER_ID = 0
INTERCEPTOR_ID = 1
PASSER_AREA_BOUNDS = (-3.5, -0.7, -3.0, 3.0)
ZONE_START_M = 0.35
CONTACT_M = 0.18
FIELD_SCALE = 4.5

class PassingEnv(gym.Env):
    """Gymnasium wrapper around Exercise3Env for training a passer SAC policy
    without an active interceptor."""

    def __init__(
        self,
        yellow_strategy,
        action_repeat=4,
        failure_penalty=10.0,
        enemy_zone_penalty=0.0,
        out_of_area_penalty=2.0,
        pass_bonus=10.0,
        crash_penalty=10.0,
        disable_interceptor=True,
        render_mode=None,
    ):
        super().__init__()
        self.inner = Exercise3Env(
            render_mode=render_mode,
            stop_on_blue_goal_area=True,
            episode_timeout=True,
        )
        self.yellow = yellow_strategy
        self.disable_interceptor = disable_interceptor
        self.action_space = spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float32)
        self.observation_space = spaces.Box(-math.inf, math.inf, shape=(OBS_DIM,), dtype=np.float32)
        self.max_steps = 2400  # 60s / 0.025s = 2400 sim steps
        self.action_repeat = action_repeat
        self.failure_penalty = failure_penalty
        self.enemy_zone_penalty = enemy_zone_penalty
        self.out_of_area_penalty = out_of_area_penalty
        self.pass_bonus = pass_bonus
        self.crash_penalty = crash_penalty
        self.prev_clearance_m: float | None = None

        self.state = None
        self.steps = 0
        self.prev_ball_to_striker = 0.0
        self.pass_completed = False

    def _ball_to_striker_dist(self, state) -> float:
        striker = state.robots_blue.get(STRIKER_ID)
        if striker is None or state.ball is None:
            return 0.0
        return math.hypot(striker.x_m - state.ball.x_m, striker.y_m - state.ball.y_m)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        state, _ = self.inner.reset(seed=seed)
        self.state = state
        self.yellow.reset()
        self.steps = 0
        self.prev_ball_to_striker = self._ball_to_striker_dist(state)
        self.pass_completed = False
        self.prev_clearance_m = None
        obs = build_passer_obs(
            state,
            passer_id=PASSER_ID,
            striker_id=STRIKER_ID,
            passer_area_bounds=PASSER_AREA,
        )
        return obs, {}

    def _build_all_commands(self, action):
        passer_intent = passer_action_to_intent(self.state, action, passer_id=PASSER_ID)
        interceptor_intent = self._get_interceptor_intent()

        commands = []
        commands.extend(
            to_rsoccer_commands(self.state, self.inner.passer_config, {PASSER_ID: passer_intent})
        )
        commands.extend(
            to_rsoccer_commands(self.state, self.inner.striker_config, {STRIKER_ID: RobotIntent()})
        )
        commands.extend(
            to_rsoccer_commands(
                self.state, self.inner.goalkeeper_config, {GOALKEEPER_ID: RobotIntent()}
            )
        )
        commands.extend(
            to_rsoccer_commands(
                self.state, self.inner.interceptor_config, {INTERCEPTOR_ID: interceptor_intent}
            )
        )
        return commands

    
    def _sim_step(self, action):
        self.steps += 1

        # SAC controls the passer.
        passer_intent = {
            PASSER_ID: passer_action_to_intent(
                self.state,
                action,
                passer_id=PASSER_ID,
            )
        }

        # Keep the striker stationary for now.
        striker_intent = {
            STRIKER_ID: RobotIntent()
        }

        # Either disable the interceptor or let its strategy control it.
        if self.disable_interceptor:
            interceptor_intent = {
                INTERCEPTOR_ID: RobotIntent()
            }
        else:
            raw_yellow = self.yellow.decide(
                self.state,
                self.inner.interceptor_config,
            )

            if isinstance(raw_yellow, RobotIntent):
                interceptor_intent = {
                    INTERCEPTOR_ID: raw_yellow
                }
            else:
                interceptor_intent = {
                    INTERCEPTOR_ID: raw_yellow.get(
                        INTERCEPTOR_ID,
                        RobotIntent(),
                    )
                }

        # Convert intents into simulator commands.
        commands = to_rsoccer_commands(
            self.state,
            self.inner.passer_config,
            passer_intent,
        )

        commands += to_rsoccer_commands(
            self.state,
            self.inner.striker_config,
            striker_intent,
        )

        commands += to_rsoccer_commands(
            self.state,
            self.inner.interceptor_config,
            interceptor_intent,
        )

        # Advance simulation.
        state, _, terminated, truncated, info = self.inner.step(commands)

        reason = info.get("reason")

        reward, self.prev_clearance_m = self._reward_passing(
            state,
            reason=reason,
            prev_clearance_m=self.prev_clearance_m,
        )

        is_trunc = truncated or (
            not terminated and self.steps >= self.max_steps
        )

        self.state = state

        return float(reward), terminated, is_trunc, reason

    
    def step(self, action):
        total_reward = 0.0
        reason = None
        terminated = False
        truncated = False
        for _ in range(self.action_repeat):
            reward, terminated, truncated, reason = self._sim_step(action)
            total_reward += reward
            if terminated or truncated:
                break
        info = {
            "reason": reason,
            "is_success": self.pass_completed or reason == "goal",
        }
        obs = build_passer_obs(
            self.state,
            passer_id=PASSER_ID,
            striker_id=STRIKER_ID,
            passer_area_bounds=PASSER_AREA,
        )
        return obs, total_reward, terminated, truncated, info

    
    def _enemy_pass_line_stats(self,state, passer, striker) -> tuple[float, float]:
        """Returns (normalized_perp_dist, proj_t) of interceptor (id 0) for segment passer->striker."""
        interceptor = state.robots_yellow.get(1)
        if passer is None or striker is None or interceptor is None:
            return 1.0, 0.5

        ax, ay = passer.x_m, passer.y_m
        bx, by = striker.x_m, striker.y_m
        abx, aby = bx - ax, by - ay
        ab_len_sq = abx * abx + aby * aby
        if ab_len_sq < 1e-6:
            return 1.0, 0.5

        apx, apy = interceptor.x_m - ax, interceptor.y_m - ay
        t = max(0.0, min(1.0, (apx * abx + apy * aby) / ab_len_sq))
        cx, cy = ax + t * abx, ay + t * aby
        perp = math.hypot(interceptor.x_m - cx, interceptor.y_m - cy)
        return min(perp, FIELD_SCALE) / FIELD_SCALE, float(t)
    
    # Auszug aus _reward_passing in passing_env.py (ersetzt das bisherige ungerichtete Wegstoßen)
    def _reward_passing(
            self,
    state,
    passer_id: int = 0,
    striker_id: int = 1,
    reason = None,
    passer_area_bounds: tuple[float, float, float, float] = PASSER_AREA_BOUNDS,
    prev_clearance_m: float | None = None,
    catch_radius_m: float = 0.55,
) -> tuple[float, float | None]:
        """
        Compute SAC positioning reward (no ball-approach distance reward).
        Alignment rewards aiming close enough to the striker (within catch_radius_m)
        rather than requiring pinpoint accuracy.
        Returns (reward, updated_prev_clearance_m).
        """
        passer = state.robots_blue.get(passer_id)
        striker = state.robots_blue.get(striker_id)
        interceptor = state.robots_yellow.get(1)
        if passer is None:
            return -0.02, prev_clearance_m

        # 1. Time penalty every step
        reward = -0.02

        # 2. Zone check (inside passer_area_bounds vs near/outside border)
        px_min, px_max, py_min, py_max = passer_area_bounds
        in_zone = (px_min <= passer.x_m <= px_max) and (py_min <= passer.y_m <= py_max)

        margin = 0.12
        inner_deficit = (
            max(0.0, (px_min + margin) - passer.x_m)
            + max(0.0, passer.x_m - (px_max - margin))
            + max(0.0, (py_min + margin) - passer.y_m)
            + max(0.0, passer.y_m - (py_max - margin))
        )
        outside_excess = (
            max(0.0, px_min - passer.x_m)
            + max(0.0, passer.x_m - px_max)
            + max(0.0, py_min - passer.y_m)
            + max(0.0, passer.y_m - py_max)
        )

        if in_zone:
            reward += 0.05
        else:
            reward -= 0.40 + 3.0 * outside_excess
        reward -= 1.2 * inner_deficit

        # 3. Ball possession / losing-the-ball penalty
        p2b = (
            math.hypot(state.ball.x_m - passer.x_m, state.ball.y_m - passer.y_m)
            if state.ball is not None
            else math.inf
        )
        has_ball = bool(passer.infrared) or (p2b < 0.22)

        if not has_ball:
            reward -= 0.50
            return float(reward), None

        reward += 0.08  # Controlling the ball on dribbler

            # 4. Free position relative to interceptor (id 0)
        interceptor = state.robots_yellow.get(1)
        opp_dist = (
            math.hypot(interceptor.x_m - passer.x_m, interceptor.y_m - passer.y_m)
            if interceptor is not None
            else 2.0
        )
        perp_norm, _ = self._enemy_pass_line_stats(state, passer, striker)
        perp_m = perp_norm * FIELD_SCALE
        free_score = min(min(perp_m, 1.2) / 1.2, min(opp_dist, 1.2) / 1.2)

        if prev_clearance_m is not None:
            reward += 0.40 * (free_score - prev_clearance_m)

        reward += 0.20 * free_score

        # 5. Forgiving alignment toward striker ("close enough" gets full credit)
        if striker is not None:
            dx = striker.x_m - passer.x_m
            dy = striker.y_m - passer.y_m
            dist_to_striker = max(math.hypot(dx, dy), 0.3)
            aim_angle = math.atan2(dy, dx)
            angle_err = abs(
                math.atan2(
                    math.sin(aim_angle - passer.heading_rad),
                    math.cos(aim_angle - passer.heading_rad),
                )
            )
            tol_rad = max(0.20, min(0.50, math.atan2(catch_radius_m, dist_to_striker)))
            if angle_err <= tol_rad:
                align_score = 1.0
            else:
                align_score = max(0.0, math.cos(angle_err - tol_rad))
            reward += 0.20 * align_score

        return float(reward), free_score

    def close(self):
        self.inner.close()