from pathlib import Path

from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.vec_env import VecMonitor, SubprocVecEnv

from ssl_strategy_api.strategies.exercise3_yellow import InterceptorStrategy
from ssl_strategy_api.strategies.exercise3_yellow_new import InterceptorStrategyNew
from ssl_strategy_api.strategies.exercise3_yellow_sophisticated import InterceptorStrategySophisticated
from ssl_strategy_api.training.passing_env import PassingEnv

RUN_NAME = "passing_sac"
TOTAL_TIMESTEPS = 2_000_000
MODEL_PATH = Path(__file__).parents[1] / "strategies" / RUN_NAME
ENV_CONFIGS = [
    dict(yellow_strategy=InterceptorStrategy(), action_repeat=3),
    dict(yellow_strategy=InterceptorStrategyNew(), action_repeat=3),
    dict(yellow_strategy=InterceptorStrategyNew(), action_repeat=3),
    dict(yellow_strategy=InterceptorStrategySophisticated(), action_repeat=3),
    dict(yellow_strategy=InterceptorStrategySophisticated(), action_repeat=3),
    dict(yellow_strategy=InterceptorStrategySophisticated(), action_repeat=3),
    dict(yellow_strategy=InterceptorStrategySophisticated(), action_repeat=3),
    dict(yellow_strategy=InterceptorStrategySophisticated(), action_repeat=3),
]

def make_env(config):
    def _init():
        return PassingEnv(**config)
    return _init

def main():
    """build 8 copies and lets them run after each other in the same process"""

    vec_env = VecMonitor(SubprocVecEnv([make_env(c) for c in ENV_CONFIGS]))

    model = SAC(
        "MlpPolicy",
        vec_env,
        buffer_size=500_000,
        learning_starts=50_000,
        train_freq=1,
        gradient_steps=8,
        use_sde=True,
        tensorboard_log="runs",
        verbose=1
    )

    # every 50k steps it saves a checkpoint, if it get's worse after
    # save_freq counts steps per copy, thats why it's divided by 8
    checkpoints = CheckpointCallback(
        save_freq=50_000 // len(ENV_CONFIGS),
        save_path=f"checkpoints/{RUN_NAME}",
    )

    model.learn(total_timesteps=TOTAL_TIMESTEPS, callback=checkpoints, tb_log_name=RUN_NAME)
    model.save(MODEL_PATH)
    vec_env.close()

if __name__ == "__main__":
    main()