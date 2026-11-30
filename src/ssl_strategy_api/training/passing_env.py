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
        self.max_steps = 300
        self.action_repeat = action_repeat
        self.prev_ball_to_striker = None
        self.prev_ball_x = None
        self.min_interceptor_dist = float("inf")
        self.ball_area = "PASSER"

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        state, _ = self.inner.reset(seed=seed)
        self.yellow.reset()
        self.state = state
        self.steps = 0
        self.prev_ball_to_striker = None
        self.prev_ball_x = None
        self.min_interceptor_dist = float("inf")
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
        reward = self._reward(state, terminated, truncated, reason)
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
                print(reason)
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
        return 2.0 + 2.0 * dist_outside  # immediate step penalty + distance gradient back inside

    def _reward(self, state, terminated: bool, truncated: bool, reason) -> float:
        passer = state.robots_blue.get(PASSER_ID)
        striker = state.robots_blue.get(STRIKER_ID)
        interceptor = state.robots_yellow.get(INTERCEPTOR_ID)
        ball = state.ball

        reward = -0.02  # stronger step penalty so waiting is costly

        # Track whether passer has ever possessed the ball
        if passer.infrared:
            self.hold_steps += 1
        else:
            self.hold_steps = 0

        # 1. Escalating penalty if passer holds the ball too long (> 25 sim steps = 0.6s)
        if passer.infrared and self.hold_steps > 25:
            reward -= 0.05 * (self.hold_steps - 25)

        # 2. One-time KICK BONUS: passer released the ball with forward speed inside Passer Area
        if (
                not passer.infrared
                and self.ball_area == "PASSER"
                and passer.x_m <= PASSER_AREA_RIGHT
                and ball.vx_mps > 1.5
        ):
            reward += 35.0 + 3.0 * min(ball.vx_mps, 4.0)
            self.ball_area = "KICKED"

        # 3. Ball-to-striker progress shaping (only active AFTER the ball is kicked)
        ball_to_striker = math.hypot(striker.x_m - ball.x_m, striker.y_m - ball.y_m)
        if self.ball_area != "PASSER":
            progress = (self.prev_ball_to_striker - ball_to_striker) if self.prev_ball_to_striker is not None else 0.0
            reward += 4.0 * progress
        self.prev_ball_to_striker = ball_to_striker

        # 4. Pre-pass aiming while holding the ball
        if passer.infrared:
            dx_s = striker.x_m - passer.x_m
            dy_s = striker.y_m - passer.y_m
            aim_angle = math.atan2(dy_s, dx_s)
            heading_err = abs(math.atan2(
                math.sin(aim_angle - passer.heading_rad),
                math.cos(aim_angle - passer.heading_rad),
            ))
            reward += 0.02 * math.cos(heading_err)

        # 5. Interceptor clearance while ball is in flight
        if not passer.infrared and interceptor is not None:
            ball_to_interceptor = math.hypot(ball.x_m - interceptor.x_m, ball.y_m - interceptor.y_m)
            self.min_interceptor_dist = min(self.min_interceptor_dist, ball_to_interceptor)
            if ball_to_interceptor < 0.8:
                reward -= 0.08 * (1.0 - ball_to_interceptor / 0.8)

        # 6. Striker receiving shaping after kick
        if self.ball_area != "PASSER" and ball.x_m > PASSER_AREA_RIGHT:
            if ball_to_striker < 1.2:
                reward += 0.08 * (1.0 - ball_to_striker / 1.2)
            if ball.x_m > striker.x_m + 0.15:
                reward -= 0.15

        # 7. Zone penalties (passer & striker must stay inside their areas)
        reward -= self._out_of_area_penalty(passer, PASSER_AREA_LEFT, PASSER_AREA_RIGHT, MIN_Y, MAX_Y)
        reward -= self._out_of_area_penalty(striker, STRIKER_AREA_LEFT, STRIKER_AREA_RIGHT, MIN_Y, MAX_Y)

        # 8. Striker Area entry milestone (only if ball was actually kicked)
        if ball.x_m > STRIKER_AREA_LEFT and self.ball_area == "KICKED":
            clearance_bonus = 5.0 * min(self.min_interceptor_dist, 1.5)
            reward += 40.0 + clearance_bonus
            self.ball_area = "STRIKER"

        # 9. Terminal rewards & penalties
        if striker.infrared:
            clearance_bonus = 20.0 * min(self.min_interceptor_dist, 1.5)
            reward += 200.0 + clearance_bonus
        elif terminated or truncated:
            if reason == "blue_in_opponent_goal_area":
                reward -= 100.0
            elif self.ball_area == "PASSER":
                # Never kicked the ball -> severe penalty
                reward -= 80.0
            else:
                # Kicked, but missed/intercepted -> mild penalty so kicking still beats holding
                reward -= 10.0

        return float(reward)

    def close(self):
        self.inner.close()