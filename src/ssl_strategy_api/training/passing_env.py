import math

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from ssl_strategy_api.adapters.rsoccer import to_rsoccer_commands
from ssl_strategy_api.run_demos.run_rsoccer_exercise3 import Exercise3Env
from ssl_strategy_api.strategies.passing_features import OBS_DIM, build_obs, ACT_DIM, \
    STRIKER_AREA_LEFT, STRIKER_AREA_RIGHT, MAX_Y, MIN_Y, PASSER_AREA_RIGHT, PASSER_AREA_LEFT, PASSER_ID, INTERCEPTOR_ID, \
    passer_intent, striker_intent

ZONE_START_M = 0.35     # penalty starts below this distance between robot centres
CONTACT_M = 0.18        # collision distance
STRIKER_ID = 1
PASS_COMPLETED_REASON = "PASS COMPLETED"

class PassingEnv(gym.Env):
    """ translates between SB3 (gymnasium) and Exercise3Env """

    def __init__(self,
                 yellow_strategy,
                 action_repeat=1,
                 render_mode=None
                ):
        self.inner = Exercise3Env(render_mode=render_mode)

        self.yellow = yellow_strategy
        self.action_space = spaces.Box(-1.0, 1.0, shape=(ACT_DIM,), dtype=np.float32)
        self.observation_space = spaces.Box(-math.inf, math.inf, shape=(OBS_DIM,), dtype=np.float32)
        self.max_steps = 250
        self.action_repeat = action_repeat
        self.prev_ball_to_striker = None
        self.prev_ball_x = None
        self.ball_area = "PASSER"

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        state, _ = self.inner.reset(seed=seed)
        self.yellow.reset()
        self.state = state
        self.steps = 0
        self.prev_ball_to_striker = None
        self.prev_ball_x = None
        self.ball_area = "PASSER"
        return build_obs(state), {}

    def _sim_step(self, action):
        self.steps += 1
        interceptor_intent = self.yellow.decide(self.state, self.inner.interceptor_config)
        commands = to_rsoccer_commands(self.state, self.inner.passer_config, passer_intent(action))
        commands += to_rsoccer_commands(self.state, self.inner.striker_config, striker_intent(action, self.state))
        commands += (to_rsoccer_commands(self.state, self.inner.interceptor_config, interceptor_intent))
        state, _, done, _, _ = self.inner.step(commands)
        reason = self.inner.reason
        terminated = done
        truncated = not done and self.steps >= self.max_steps
        striker = state.robots_blue.get(STRIKER_ID)
        pass_completed = bool(striker and striker.infrared)
        if pass_completed:
            terminated = True
            truncated = False
            reason = PASS_COMPLETED_REASON
        info = {"is_success": reason == PASS_COMPLETED_REASON}
        reward = self._reward(state, terminated, truncated, info)
        self.state = state

        return reward, terminated, truncated, reason

    def step(self, action):
        """ one decision of the agent: hold the action for several simulation steps """
        total_reward = 0.0
        terminated = False
        truncated = False
        reason = None
        for _ in range(self.action_repeat):
            reward, terminated, truncated, reason = self._sim_step(action)
            total_reward += reward
            if terminated or truncated:      # episode over
                break
        info = {"is_success": reason == PASS_COMPLETED_REASON}
        return build_obs(self.state), total_reward, terminated, truncated, info

    def _out_of_area_penalty(self, robot, x_min: float, x_max: float, y_min: float, y_max: float) -> float:
        """Smooth quadratic penalty proportional to how far a robot exceeds its assigned area."""
        dx = max(0.0, x_min - robot.x_m, robot.x_m - x_max)
        dy = max(0.0, y_min - robot.y_m, robot.y_m - y_max)
        dist_outside = math.hypot(dx, dy)
        if dist_outside == 0.0:
            return 0.0
        return 0.5 + 2.0 * dist_outside  # immediate step penalty + distance gradient back inside

    def _reward(self, state, terminated: bool, truncated: bool, inner_info: dict) -> float:
        passer = state.robots_blue.get(PASSER_ID)
        striker = state.robots_blue.get(STRIKER_ID)
        interceptor = state.robots_yellow.get(INTERCEPTOR_ID)
        ball = state.ball

        reward = -0.01  # small step penalty to encourage fast execution

        # 1. Ball-to-striker progress shaping (main dense signal)
        ball_to_striker = math.hypot(striker.x_m - ball.x_m, striker.y_m - ball.y_m)
        progress = self.prev_ball_to_striker - ball_to_striker if self.prev_ball_to_striker is not None else 0.0
        self.prev_ball_to_striker = ball_to_striker
        reward += 5.0 * progress

        ball_x_progress = self.prev_ball_x - ball.x_m if self.prev_ball_x is not None else 0.0
        self.prev_ball_x = ball.x_m
        reward += 5.0 * ball_x_progress

        # 2. Aiming & lane-clearance shaping while passer holds the ball
        if passer.infrared:
            dx_s = striker.x_m - passer.x_m
            dy_s = striker.y_m - passer.y_m
            dist_s = max(math.hypot(dx_s, dy_s), 1e-6)

            # Penalize kicking directly into a blocked passing lane
            dx_i = interceptor.x_m - passer.x_m
            dy_i = interceptor.y_m - passer.y_m
            t = np.clip((dx_i * dx_s + dy_i * dy_s) / (dist_s ** 2), 0.0, 1.0)
            lane_dist = math.hypot(dx_i - t * dx_s, dy_i - t * dy_s)
            if lane_dist < 0.35:
                reward -= 0.03 * (1.0 - lane_dist / 0.35)

        # 3. Zone & Foul penalties (per simulation step, matching scoreboard rules)
        reward -= self._out_of_area_penalty(passer, PASSER_AREA_LEFT, PASSER_AREA_RIGHT, MIN_Y, MAX_Y)
        reward -= self._out_of_area_penalty(striker, STRIKER_AREA_LEFT, STRIKER_AREA_RIGHT, MIN_Y, MAX_Y)

        # 4. ball leaves passer area & enters striker area
        if ball.x_m > PASSER_AREA_RIGHT and self.ball_area == "PASSER":
            reward += 8.0 * ball.vx_mps
            self.ball_area = "INTERCEPTOR"
            print("interceptor")
        elif ball.x_m > STRIKER_AREA_LEFT and self.ball_area == "INTERCEPTOR":
            reward += 20.0 * ball.vx_mps
            self.ball_area = "STRIKER"
            print("striker")

        # 5. Terminal rewards & penalties
        if striker.infrared:
            # Pass completed! (Episode ends as soon as striker gains possession)
            reward += 100.0
        elif terminated:
            # Intercepted, ball left field, entered goal area, ball stalled, or timeout
            reward -= 0.0

        return float(reward)

    def close(self):
        self.inner.close()