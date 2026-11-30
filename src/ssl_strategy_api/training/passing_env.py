import math

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from ssl_strategy_api.adapters.rsoccer import to_rsoccer_commands
from ssl_strategy_api.run_demos.run_rsoccer_exercise3 import Exercise3Env
from ssl_strategy_api.strategies.passing_features import (
    OBS_DIM,
    build_obs,
    ACT_DIM,
    STRIKER_AREA_LEFT,
    STRIKER_AREA_RIGHT,
    MAX_Y,
    MIN_Y,
    PASSER_AREA_RIGHT,
    PASSER_AREA_LEFT,
    PASSER_ID,
    INTERCEPTOR_ID,
    passer_intent,
)

STRIKER_ID = 1
PASS_COMPLETED_REASON = "PASS COMPLETED"


class PassingEnv(gym.Env):
    """Translates between SB3 (gymnasium) and Exercise3Env for passer-only training."""

    def __init__(self, yellow_strategy, action_repeat=1, render_mode=None):
        self.inner = Exercise3Env(render_mode=render_mode)
        self.yellow = yellow_strategy
        self.action_space = spaces.Box(-1.0, 1.0, shape=(ACT_DIM,), dtype=np.float32)
        self.observation_space = spaces.Box(-math.inf, math.inf, shape=(OBS_DIM,), dtype=np.float32)
        self.max_steps = 250
        self.action_repeat = action_repeat

        self._init_episode_trackers()

    def _init_episode_trackers(self):
        self.steps = 0
        self.episode_reward = 0.0
        self.hold_steps = 0
        self.ball_area = "PASSER"  # "PASSER" -> "KICKED" -> "STRIKER"
        self.prev_ball_to_striker = None
        self.prev_spot_free_ok = None
        self.last_kick_spot_cos = None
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
        interceptor_intent = self.yellow.decide(self.state, self.inner.interceptor_config)
        commands = to_rsoccer_commands(self.state, self.inner.passer_config, passer_intent(action))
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

        reward = self._reward(state, terminated, truncated, reason)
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

    def _out_of_area_penalty(self, robot, x_min: float, x_max: float, y_min: float, y_max: float) -> float:
        """Keep the passer inside PASSER_AREA and push back if it advances into interceptor space."""
        dx = max(0.0, x_min - robot.x_m, robot.x_m - x_max)
        dy = max(0.0, y_min - robot.y_m, robot.y_m - y_max)
        dist_outside = math.hypot(dx, dy)

        pen = 0.0
        if dist_outside > 0.0:
            pen += 2.5 + 10.0 * dist_outside + 15.0 * (dist_outside ** 2)

        if robot.x_m > x_max:
            pen += 1.5 + 8.0 * (robot.x_m - x_max)

        return pen

    def _best_free_spot_near_striker(
        self, passer, striker, interceptor, flight_s: float = 0.75
    ) -> tuple[float, float, float]:
        """Pick an open, reachable target spot near the striker's predicted position inside safe sidelines."""
        y_low = MIN_Y + 0.60
        y_high = MAX_Y - 0.60
        x_low = STRIKER_AREA_LEFT + 0.15
        x_high = STRIKER_AREA_RIGHT - 0.15

        pred_x = max(x_low, min(x_high, striker.x_m + striker.vx_mps * flight_s))
        pred_y = max(y_low, min(y_high, striker.y_m + striker.vy_mps * flight_s))

        offsets = [
            (0.0, 0.0),
            (0.35, 0.30),
            (0.35, -0.30),
            (-0.35, 0.30),
            (-0.35, -0.30),
            (0.0, 0.40),
            (0.0, -0.40),
            (0.45, 0.0),
            (-0.35, 0.0),
        ]

        best_score = -math.inf
        best_tx, best_ty = pred_x, pred_y
        best_free_ok = 0.5

        for ox, oy in offsets:
            tx = max(x_low, min(x_high, pred_x + ox))
            ty = max(y_low, min(y_high, pred_y + oy))

            d_pred = math.hypot(tx - pred_x, ty - pred_y)
            reach_score = max(0.0, 1.0 - d_pred / 1.0)
            y_pull_pen = 0.25 * abs(ty - pred_y)

            if interceptor is not None:
                d_int_spot = math.hypot(interceptor.x_m - tx, interceptor.y_m - ty)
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

            score = 0.60 * free_score + 0.40 * reach_score - y_pull_pen
            if score > best_score:
                best_score = score
                best_tx, best_ty = tx, ty
                best_free_ok = free_score

        return best_tx, best_ty, best_free_ok

    def _ideal_pass_speed(self, dist_m: float) -> float:
        """Target a catchable pass speed (~1.8 to 3.2 m/s) scaled by pass distance."""
        return max(1.8, min(3.2, 1.0 + 0.65 * dist_m))

    def _out_of_bounds_penalty(self, ball, field_half_length: float = 4.5) -> float:
        """One-time penalty when the ball exits left (-x), top (+y), or bottom (-y) bounds."""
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

    def _catchable_pass_reward(self, striker, ball) -> float:
        """One-time dense bonuses when a kicked pass reaches STRIKER_AREA / striker at catchable speed."""
        r = 0.0
        ball_speed = math.hypot(ball.vx_mps, ball.vy_mps)
        in_catchable_speed = 1.5 <= ball_speed <= 4.5

        in_striker_area = (
            STRIKER_AREA_LEFT <= ball.x_m <= STRIKER_AREA_RIGHT
            and MIN_Y <= ball.y_m <= MAX_Y
        )
        if in_striker_area and in_catchable_speed and not self.good_pass_zone_rewarded:
            self.good_pass_zone_rewarded = True
            clearance_bonus = 4.0 * min(self.min_interceptor_dist, 1.5)
            r += 35.0 + clearance_bonus

        ball_to_striker = math.hypot(striker.x_m - ball.x_m, striker.y_m - ball.y_m)
        if ball_to_striker < 0.45 and in_catchable_speed and not self.good_pass_prox_rewarded:
            self.good_pass_prox_rewarded = True
            closeness = max(0.0, 1.0 - ball_to_striker / 0.45)
            r += 35.0 * (0.5 + 0.5 * closeness)

        return r

    def _reward(self, state, terminated: bool, truncated: bool, reason) -> float:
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

        reward = -0.01  # Gentle step cost so waiting forever is discouraged

        # 1. Keep passer inside PASSER_AREA and out of interceptor space
        reward -= self._out_of_area_penalty(
            passer, PASSER_AREA_LEFT, PASSER_AREA_RIGHT, MIN_Y, MAX_Y
        )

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
        aim_align = max(0.0, 1.0 - aim_err / (math.pi / 4.0))

        # 2. Dribbling & aiming setup while holding the ball (with hold-duration limit)
        if has_ball_now:
            self.hold_steps += 1
            if self.hold_steps > 25:
                reward -= 0.04 * (self.hold_steps - 25)

            if self.prev_spot_free_ok is not None:
                reward += 1.5 * (spot_free_ok - self.prev_spot_free_ok)

            if interceptor is not None:
                dist_s_sq = max(dx_spot * dx_spot + dy_spot * dy_spot, 1e-6)
                dx_i = interceptor.x_m - passer.x_m
                dy_i = interceptor.y_m - passer.y_m
                t = np.clip((dx_i * dx_spot + dy_i * dy_spot) / dist_s_sq, 0.0, 1.0)
                lane_dist = math.hypot(dx_i - t * dx_spot, dy_i - t * dy_spot)
                if lane_dist < 0.60:
                    reward -= 0.10 * (1.0 - lane_dist / 0.60)

            reward += 0.12 * spot_free_ok * aim_align
            self.prev_spot_free_ok = spot_free_ok
        else:
            self.hold_steps = 0
            self.prev_spot_free_ok = None

        # 3. One-time kick release evaluation (must be released inside PASSER_AREA with forward pace)
        ball_speed = math.hypot(ball.vx_mps, ball.vy_mps)
        if not has_ball_now and self.ball_area == "PASSER":
            self.ball_area = "KICKED"
            target_speed = self._ideal_pass_speed(dist_spot)
            in_passer_zone = (
                PASSER_AREA_LEFT <= passer.x_m <= PASSER_AREA_RIGHT
                and MIN_Y <= passer.y_m <= MAX_Y
            )

            if ball_speed < 1.2 or ball.vx_mps < 0.8 or not in_passer_zone:
                self.last_kick_spot_cos = -1.0
                reward -= 12.0
            else:
                vx_dir = ball.vx_mps / ball_speed
                vy_dir = ball.vy_mps / ball_speed
                spot_cos = (vx_dir * dx_spot + vy_dir * dy_spot) / dist_spot
                self.last_kick_spot_cos = spot_cos

                blocked = False
                if interceptor is not None:
                    dx_i = interceptor.x_m - passer.x_m
                    dy_i = interceptor.y_m - passer.y_m
                    t_proj = max(0.0, min(dist_spot, dx_i * vx_dir + dy_i * vy_dir))
                    d_int = math.hypot(
                        interceptor.x_m - (passer.x_m + t_proj * vx_dir),
                        interceptor.y_m - (passer.y_m + t_proj * vy_dir),
                    )
                    blocked = d_int < 0.55

                speed_score = max(0.0, 1.0 - abs(ball_speed - target_speed) / max(target_speed, 1.0))

                if spot_cos > 0.85 and not blocked:
                    reward += 30.0 * spot_cos * (0.4 + 0.6 * speed_score)
                else:
                    reward -= 15.0 * (1.0 - max(spot_cos, -1.0)) + (8.0 if blocked else 0.0)

        # 4. In-flight shaping & interceptor clearance tracking (only after a valid kick)
        ball_to_striker = math.hypot(striker.x_m - ball.x_m, striker.y_m - ball.y_m)
        on_target_flight = (
            self.ball_area != "PASSER"
            and self.last_kick_spot_cos is not None
            and self.last_kick_spot_cos > 0.5
        )

        if self.ball_area != "PASSER" and interceptor is not None:
            ball_to_int = math.hypot(ball.x_m - interceptor.x_m, ball.y_m - interceptor.y_m)
            self.min_interceptor_dist = min(self.min_interceptor_dist, ball_to_int)
            if ball_to_int < 0.70:
                reward -= 0.08 * (1.0 - ball_to_int / 0.70)

        if on_target_flight and self.prev_ball_to_striker is not None:
            reward += 4.5 * (self.prev_ball_to_striker - ball_to_striker)
        self.prev_ball_to_striker = ball_to_striker

        # 5. Penalize stalling in interceptor zone; reward catchable pass reaching STRIKER_AREA
        in_interceptor_zone = PASSER_AREA_RIGHT < ball.x_m < STRIKER_AREA_LEFT
        if (
            self.ball_area != "PASSER"
            and in_interceptor_zone
            and ball_speed < 0.85
            and not self.stalled_in_interceptor_penalized
        ):
            self.stalled_in_interceptor_penalized = True
            reward -= 18.0

        if ball.x_m >= STRIKER_AREA_LEFT and self.ball_area == "KICKED":
            self.ball_area = "STRIKER"

        if on_target_flight:
            reward += self._catchable_pass_reward(striker, ball)

        # 6. Out-of-bounds penalty (left / top / bottom)
        reward -= self._out_of_bounds_penalty(ball, field_half_length=4.5)

        # 7. Interceptor possession penalty
        if interceptor is not None and not self.intercept_penalized:
            interceptor_dist = math.hypot(interceptor.x_m - ball.x_m, interceptor.y_m - ball.y_m)
            interceptor_has_ball = bool(getattr(interceptor, "infrared", False)) or (
                self.ball_area != "PASSER" and interceptor_dist < 0.20
            )
            if interceptor_has_ball:
                reward -= 35.0
                self.intercept_penalized = True

        # 8. Terminal rewards & asymmetric penalties (never kicked vs. kicked and missed)
        if striker.infrared:
            clearance_bonus = 15.0 * min(self.min_interceptor_dist, 1.5)
            reward += 160.0 + clearance_bonus
        elif terminated or truncated:
            if self.ball_area == "PASSER":
                reward -= 60.0  # Held until episode end without ever kicking
            else:
                reward -= 10.0  # Attempted pass that didn't connect

        return float(reward)

    def close(self):
        self.inner.close()