import math

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from ssl_strategy_api.adapters.rsoccer import to_rsoccer_commands
from ssl_strategy_api.run_demos.run_rsoccer_exercise3 import Exercise3Env
from ssl_strategy_api.strategies.passing_features import OBS_DIM, build_obs, ACT_DIM, \
    STRIKER_AREA_LEFT, STRIKER_AREA_RIGHT, MAX_Y, MIN_Y, PASSER_AREA_RIGHT, PASSER_AREA_LEFT, PASSER_ID, INTERCEPTOR_ID, \
    passer_intent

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
        self.prev_passer_has_ball = False
        self.prev_ball_x = None
        self.ball_area = "PASSER"
        self.intercept_penalized = False
        return build_obs(state), {}

    def _sim_step(self, action):
        self.steps += 1
        interceptor_intent = self.yellow.decide(self.state, self.inner.interceptor_config)
        commands = to_rsoccer_commands(self.state, self.inner.passer_config, passer_intent(action))
        #commands += to_rsoccer_commands(self.state, self.inner.striker_config, striker_intent(action, self.state))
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
    
    def _kick_openness_score(
        self,
        passer,
        striker,
        interceptor,
        ball,
    ) -> tuple[float, float]:
        """
        Return (openness_score in [-1, 1], downfield_score in [0, 1]) for the current ball velocity.
        Higher openness_score means the kick direction avoids the interceptor and opens up space.
        """
        speed = math.hypot(ball.vx_mps, ball.vy_mps)
        if speed < 0.25:
            return -1.0, 0.0

        dir_x = ball.vx_mps / speed
        dir_y = ball.vy_mps / speed

        # Must travel downfield toward striker's x-zone
        downfield = max(0.0, min(1.0, dir_x))

        # Check clearance from interceptor along a ~2.5m forward ray
        if interceptor is not None:
            dx_i = interceptor.x_m - passer.x_m
            dy_i = interceptor.y_m - passer.y_m
            ray_len = 2.5
            t = max(0.0, min(ray_len, dx_i * dir_x + dy_i * dir_y))
            closest_x = passer.x_m + t * dir_x
            closest_y = passer.y_m + t * dir_y
            lane_clearance = math.hypot(interceptor.x_m - closest_x, interceptor.y_m - closest_y)
            # > 0.9m clearance is great; < 0.35m is risky
            clearance_norm = max(-1.0, min(1.0, (lane_clearance - 0.55) / 0.55))
        else:
            clearance_norm = 1.0

        # Mild preference not to kick straight into out-of-bounds sidelines
        projected_y_2m = passer.y_m + 2.0 * dir_y
        in_bounds_bonus = 1.0 if abs(projected_y_2m) <= (MAX_Y - 0.25) else -0.5

        openness = 0.75 * clearance_norm + 0.25 * in_bounds_bonus
        return openness, downfield
    
    def _best_free_spot_near_striker(
        self, passer, striker, interceptor, flight_s: float = 0.75
    ) -> tuple[float, float, float]:
        """
        Account for striker velocity over `flight_s` seconds, then pick a spot near the
        striker's predicted position that is clear of `interceptor` and reachable.
        Returns (tx, ty, spot_free_score in [0, 1]).
        """
        pred_x = max(
            STRIKER_AREA_LEFT + 0.15,
            min(STRIKER_AREA_RIGHT - 0.15, striker.x_m + striker.vx_mps * flight_s),
        )
        pred_y = max(
            MIN_Y + 0.25,
            min(MAX_Y - 0.25, striker.y_m + striker.vy_mps * flight_s),
        )

        # Offsets around the striker's *predicted* spot so the striker meets the ball naturally
        offsets = [
            (0.0, 0.0),
            (0.40, 0.45),
            (0.40, -0.45),
            (-0.40, 0.45),
            (-0.40, -0.45),
            (0.0, 0.65),
            (0.0, -0.65),
            (0.55, 0.0),
            (-0.45, 0.0),
        ]

        best_score = -math.inf
        best_tx, best_ty = pred_x, pred_y
        best_free_ok = 0.5

        for ox, oy in offsets:
            tx = max(STRIKER_AREA_LEFT + 0.15, min(STRIKER_AREA_RIGHT - 0.15, pred_x + ox))
            ty = max(MIN_Y + 0.25, min(MAX_Y - 0.25, pred_y + oy))

            # Distance from *predicted* striker position (must be easy to reach on arrival)
            d_pred = math.hypot(tx - pred_x, ty - pred_y)
            reach_score = max(0.0, 1.0 - d_pred / 1.1)

            if interceptor is not None:
                # Clearance at the target spot itself
                d_int_spot = math.hypot(interceptor.x_m - tx, interceptor.y_m - ty)

                # Clearance along the pass segment from passer -> (tx, ty)
                abx = tx - passer.x_m
                aby = ty - passer.y_m
                ab_len_sq = max(abx * abx + aby * aby, 1e-6)
                t = max(
                    0.0,
                    min(
                        1.0,
                        ((interceptor.x_m - passer.x_m) * abx + (interceptor.y_m - passer.y_m) * aby)
                        / ab_len_sq,
                    ),
                )
                proj_x = passer.x_m + t * abx
                proj_y = passer.y_m + t * aby
                d_int_lane = math.hypot(interceptor.x_m - proj_x, interceptor.y_m - proj_y)

                clearance = min(d_int_spot, d_int_lane)
                free_score = max(0.0, min(1.0, (clearance - 0.40) / 0.65))
                if d_int_spot < 0.65:
                    free_score *= 0.25
            else:
                free_score = 1.0

            score = 0.65 * free_score + 0.35 * reach_score
            if score > best_score:
                best_score = score
                best_tx, best_ty = tx, ty
                best_free_ok = free_score

        return best_tx, best_ty, best_free_ok

    def _reward(self, state, terminated: bool, truncated: bool, inner_info: dict) -> float:
        passer = state.robots_blue.get(PASSER_ID)
        striker = state.robots_blue.get(STRIKER_ID)
        interceptor = (
            state.robots_yellow.get(INTERCEPTOR_ID)
            if INTERCEPTOR_ID in state.robots_yellow
            else next(iter(state.robots_yellow.values()), None)
        )
        ball = state.ball

        if passer is None or striker is None or ball is None:
            return 0.0

        reward = -0.02  # Per-step penalty to encourage decisive execution

        # 1. Heavy area boundary penalties (keeps passer strictly inside PASSER_AREA)
        passer_oob_pen = self._out_of_area_penalty(
            passer, PASSER_AREA_LEFT, PASSER_AREA_RIGHT, MIN_Y, MAX_Y
        )
        reward -= passer_oob_pen

        # 2. Aim-before-kick shaping toward a free spot close to the striker
        has_ball_now = bool(passer.infrared)
        spot_x, spot_y, spot_free_ok = self._best_free_spot_near_striker(
            passer, striker, interceptor
        )
        dx_spot = spot_x - passer.x_m
        dy_spot = spot_y - passer.y_m
        dist_spot = max(math.hypot(dx_spot, dy_spot), 1e-6)
        desired_angle = math.atan2(dy_spot, dx_spot)
        aim_err = abs(
            math.atan2(
                math.sin(desired_angle - passer.heading_rad),
                math.cos(desired_angle - passer.heading_rad),
            )
        )

        if has_ball_now:
            # Reward facing the open spot near the striker (scaled by how free that spot is)
            reward += 0.10 * spot_free_ok * max(0.0, 1.0 - aim_err / (math.pi / 2.0))

        # 3. Evaluate kick quality toward the free spot near the striker
        if self.prev_passer_has_ball and not has_ball_now:
            ball_speed = math.hypot(ball.vx_mps, ball.vy_mps)
            if ball_speed > 0.5:
                spot_cos = (ball.vx_mps * dx_spot + ball.vy_mps * dy_spot) / (ball_speed * dist_spot)

                # Also check interceptor proximity along the kicked ball's line of travel
                int_near_kick = False
                if interceptor is not None:
                    vx_dir = ball.vx_mps / ball_speed
                    vy_dir = ball.vy_mps / ball_speed
                    dx_i = interceptor.x_m - passer.x_m
                    dy_i = interceptor.y_m - passer.y_m
                    t_proj = max(0.0, min(dist_spot + 0.5, dx_i * vx_dir + dy_i * vy_dir))
                    d_int_ray = math.hypot(
                        interceptor.x_m - (passer.x_m + t_proj * vx_dir),
                        interceptor.y_m - (passer.y_m + t_proj * vy_dir),
                    )
                    int_near_kick = d_int_ray < 0.55

                if spot_cos > 0.80 and spot_free_ok > 0.35 and not int_near_kick:
                    reward += 28.0 * spot_cos * spot_free_ok * min(ball_speed / 4.0, 1.5)
                else:
                    reward -= 12.0 * (1.0 - max(spot_cos, -1.0))
            else:
                reward -= 5.0
        self.prev_passer_has_ball = has_ball_now

        # 4. Dense ball progress toward the striker (only after ball leaves passer)
        ball_to_striker = math.hypot(striker.x_m - ball.x_m, striker.y_m - ball.y_m)
        if not has_ball_now and self.prev_ball_to_striker is not None:
            reward += 5.0 * (self.prev_ball_to_striker - ball_to_striker)
        self.prev_ball_to_striker = ball_to_striker

        if not has_ball_now and self.prev_ball_x is not None:
            reward += 4.0 * (ball.x_m - self.prev_ball_x)
        self.prev_ball_x = ball.x_m

        # 5. Passing-lane clearance shaping while passer holds the ball
        if has_ball_now and interceptor is not None:
            dist_s_sq = max(dx_spot * dx_spot + dy_spot * dy_spot, 1e-6)
            dx_i = interceptor.x_m - passer.x_m
            dy_i = interceptor.y_m - passer.y_m
            t = np.clip((dx_i * dx_spot + dy_i * dy_spot) / dist_s_sq, 0.0, 1.0)
            lane_dist = math.hypot(dx_i - t * dx_spot, dy_i - t * dy_spot)
            if lane_dist < 0.55:
                reward -= 0.08 * (1.0 - lane_dist / 0.55)

        # 6. Zone-crossing bonuses
        if ball.x_m > PASSER_AREA_RIGHT and self.ball_area == "PASSER":
            reward += 15.0 + 6.0 * max(ball.vx_mps, 0.0)
            self.ball_area = "INTERCEPTOR"
        elif ball.x_m > STRIKER_AREA_LEFT and self.ball_area == "INTERCEPTOR":
            reward += 25.0 + 12.0 * max(ball.vx_mps, 0.0)
            self.ball_area = "STRIKER"

        # 7. Punish if the interceptor gains control / intercepts the ball
        if interceptor is not None and not self.intercept_penalized:
            interceptor_dist = math.hypot(interceptor.x_m - ball.x_m, interceptor.y_m - ball.y_m)
            interceptor_has_ball = bool(getattr(interceptor, "infrared", False)) or (
                self.ball_area in ("INTERCEPTOR", "STRIKER") and interceptor_dist < 0.20
            )
            if interceptor_has_ball:
                reward -= 35.0
                self.intercept_penalized = True

        # 8. Terminal pass-completion reward
        if striker.infrared:
            reward += 150.0

        return float(reward)
    def _striker_reward(
        self,
        state,
        striker,
        ball,
        keeper=None,
        goal_x: float = 4.5,
        goal_half_width: float = 0.65,
        prev_ball_pos: tuple[float, float] | None = None,
    ) -> float:
        """
        Striker reward focused on:
        1. Keeping/trapping possession of the ball
        2. Looking at/aiming away from the goalkeeper
        3. Scoring in the goal
        """
        if striker is None or ball is None:
            return 0.0

        r = 0.0
        has_ball = bool(getattr(striker, "infrared", False))
        ball_dist = math.hypot(ball.x_m - striker.x_m, ball.y_m - striker.y_m)

        # 1. Keep / hold the ball
        if has_ball:
            r += 0.05
        elif ball_dist < 0.22:
            r += 0.01

        if getattr(self, "prev_striker_has_ball", False) and not has_ball:
            r -= 2.0
        self.prev_striker_has_ball = has_ball

        # 2. Look at goalkeeper & reward aiming toward the open goal side
        if keeper is not None and has_ball:
            # Pick goal target y on the opposite side of the goalkeeper
            open_y = (
                -0.65 * goal_half_width
                if keeper.y_m >= 0.0
                else 0.65 * goal_half_width
            )
            desired_yaw = math.atan2(open_y - striker.y_m, goal_x - striker.x_m)
            yaw_err = abs(
                math.atan2(
                    math.sin(desired_yaw - striker.heading_rad),
                    math.cos(desired_yaw - striker.heading_rad),
                )
            )
            # Small shaping bonus [0, 0.05] for facing the open side away from the keeper
            r += 0.05 * max(0.0, 1.0 - yaw_err / math.pi)

        # 3. Hit / score in the goal (with bonus for beating the goalkeeper)
        if prev_ball_pos is not None:
            px, py = prev_ball_pos
            if px < goal_x <= ball.x_m:
                denom = max(ball.x_m - px, 1e-6)
                t = max(0.0, min(1.0, (goal_x - px) / denom))
                y_cross = py + t * (ball.y_m - py)
                if abs(y_cross) <= goal_half_width and not getattr(self, "goal_scored", False):
                    r += 150.0
                    if keeper is not None:
                        # Extra credit when the shot beats the keeper's y position
                        keeper_gap = min(abs(y_cross - keeper.y_m), 2.0 * goal_half_width)
                        r += 25.0 * (keeper_gap / (2.0 * goal_half_width))
                    self.goal_scored = True

        return r

    def close(self):
        self.inner.close()