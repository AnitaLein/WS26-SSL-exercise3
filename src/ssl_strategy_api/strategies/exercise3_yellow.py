"""Yellow team strategies for Exercise 3: the goalkeeper and the interceptor."""

from typing import Mapping

from ssl_strategy_api import RobotIntent, TeamConfig, WorldState

import math
import numpy as np

# Put your team name here. It is shown at the top of the evaluation window.
TEAM_NAME = "Yellow Team"

K_P = 3.0          # Verstärkung, ausprobieren
MAX_V = 1.5        # m/s
DEADBAND = 0.02    # 2 cm

class GoalkeeperStrategy:
    """Control yellow robot 0 and defend the goal."""

    def reset(self, seed=None) -> None:
        pass

    def decide(self, state: WorldState, config: TeamConfig) -> Mapping[int, RobotIntent]:
        return {robot_id: RobotIntent() for robot_id in config.controlled_robot_ids}


class InterceptorStrategy(GoalkeeperStrategy):
    """Control yellow robot 1 and intercept the pass."""
    
    def decide(self, state: WorldState, config: TeamConfig) -> Mapping[int, RobotIntent]:
        if not config.controlled_robot_ids:
                return {}

        robot_id = config.controlled_robot_ids[0]
        robots = state.robots_yellow
        robot = robots.get(robot_id)
        ball = state.ball
        

        if robot is None:
            print("Robot not found")
            return {}

        # Simple motion example: move the robot in a small random-like direction.
        # Replace this with your own strategy logic.
        
        # first test: anticipate the ball's y position when shot and move there
        
        """ target_y = ball.y_m
        if ball.vx_mps is not None and abs(ball.vx_mps) > 0.1:
            t = (robot.x_m - ball.x_m) / ball.vx_mps
            if t > 0:
                target_y = ball.y_m + ball.vy_mps * t
        target_y = float(np.clip(target_y, -2.9, 2.9))
        dy = target_y - robot.y_m
        vy = 0.0 if abs(dy) < DEADBAND else float(np.clip(K_P * dy, -MAX_V, MAX_V)) """
        # results:
        """
        Scenario        			|    N | Intrcpt | Deflect | Through |  OoA | Crash |  Avg T
        ----------------------------------------------------------------------------
        straight        	|  100 |   99.0% |    1.0% |    0.0% |    0 |     0 |  1.19s
        diagonal        	|  100 |    0.0% |    0.0% |  100.0% |    0 |     0 |    -  
        fake_dribble   		|  100 |   37.0% |   20.0% |   43.0% |    0 |     0 |  1.35s
        lead_pass       	|  100 |   51.0% |   15.0% |   34.0% |    0 |     0 |  1.34s
        endurance_60s   	|  170 |   53.5% |    9.4% |   32.9% |    0 |     0 |    -  
        """

        # second test: calculate the line between the ball and the striker and position on it
        
        # ball bei (x: - 2 & y: 0)
        # striker bei (x: 2 & y: 1)
        # robot bei (x: 0 & y: 0)
        # dx = 2 - (-2) = 4
        # dy = 1 - 0 = 1
        # s = (1.3 - (-2)) / 4 = 3.3/4 = 0.825
        # target_x = (-2) + 0.825 * 4 = 1.3
        # target_y = 0 + 0.825 * 1 = 0.825
        # vx = 0 - 1.3 = -1.3
        # vy = 0 - 0.825 = -0.825
        
        striker = state.robots_blue.get(1)
        dx = striker.x_m - ball.x_m
        dy = striker.y_m - ball.y_m

        s = (1.3 - ball.x_m) / dx

        target_x = ball.x_m + s * dx
        target_y = ball.y_m + s * dy

        vx = target_x - robot.x_m
        vy = target_y - robot.y_m

        # achse ausrechnen
        # schnittpunkt der achse mit vertikaler achse auf x-level kurz vor ende der zone ausrechnen
        # dort hinpositionieren

        return {
            robot_id: RobotIntent(
                vx_mps = vx,
                vy_mps = vy,
                angular_velocity_rad_s=0.0,
            )
        }
