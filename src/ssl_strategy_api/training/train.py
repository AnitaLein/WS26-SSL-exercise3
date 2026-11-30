from pathlib import Path

from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.vec_env import DummyVecEnv, VecMonitor

from ssl_strategy_api.training.passing_env import PassingEnv

from ssl_strategy_api.strategies.exercise3_yellow import InterceptorStrategy

RUN_NAME = "sac_positioning_with_interceptor"
TOTAL_TIMESTEPS = 300_000
FAILURE_PENALTY = 10.0
ENEMY_ZONE_PENALTY = 0.0
OUT_OF_AREA_PENALTY = 2.0
PASS_BONUS = 10.0
CRASH_PENALTY = 10.0
ACTION_REPEAT = 4

MODEL_PATH = Path(__file__).parents[1] / "strategies" / RUN_NAME
TENSORBOARD_DIR = Path(__file__).parents[1] / "tensorboard" / RUN_NAME
CHECKPOINT_DIR = Path(__file__).parents[1] / "checkpoints" / RUN_NAME

ENV_CONFIGS = [
    dict(yellow_strategy=InterceptorStrategy()),
    dict(yellow_strategy=InterceptorStrategy()),
    dict(yellow_strategy=InterceptorStrategy()),
    dict(yellow_strategy=InterceptorStrategy()),

]


def make_env(config: dict):
    def _init():
        return PassingEnv(
            **config,
            action_repeat=ACTION_REPEAT,
            failure_penalty=FAILURE_PENALTY,
            enemy_zone_penalty=ENEMY_ZONE_PENALTY,
            out_of_area_penalty=OUT_OF_AREA_PENALTY,
            crash_penalty=CRASH_PENALTY,
        )

    return _init

def main():
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

    vec_env = VecMonitor(DummyVecEnv([make_env(c) for c in ENV_CONFIGS]))

    model = SAC(
        "MlpPolicy",
        vec_env,
        verbose=1,
        tensorboard_log=str(TENSORBOARD_DIR),
        learning_rate=3e-4,
        buffer_size=300_000,
        learning_starts=10_000,
        batch_size=256,
        gamma=0.98,
        tau=0.005,
        policy_kwargs=dict(
            net_arch=dict(
                pi=[256, 256],
                qf=[256, 256],
            )
        ),
    )

    checkpoints = CheckpointCallback(
        save_freq=max(1, 200_000 // len(ENV_CONFIGS)),
        save_path=str(CHECKPOINT_DIR),
        name_prefix=RUN_NAME,
    )

    model.learn(
        total_timesteps=TOTAL_TIMESTEPS,
        callback=checkpoints,
        tb_log_name=RUN_NAME,
    )
    model.save(MODEL_PATH)
    
    vec_env.close()


if __name__ == "__main__":
    main()