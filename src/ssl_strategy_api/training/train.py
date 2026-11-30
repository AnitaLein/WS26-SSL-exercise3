from pathlib import Path

from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.vec_env import DummyVecEnv, VecMonitor

from ssl_strategy_api.strategies.exercise3_yellow import InterceptorStrategy
from ssl_strategy_api.training.passing_env import PassingEnv

RUN_NAME = "sac_with_interceptor10"
TOTAL_TIMESTEPS = 100_000
ACTION_REPEAT = 1
NUM_ENVS = 4

MODEL_PATH = Path(__file__).parents[1] / "strategies" / RUN_NAME
TENSORBOARD_DIR = Path(__file__).parents[1] / "tensorboard" / RUN_NAME
CHECKPOINT_DIR = Path(__file__).parents[1] / "checkpoints" / RUN_NAME


def make_env(action_repeat: int = 1):
    def _init():
        return PassingEnv(
            yellow_strategy=InterceptorStrategy(),
            action_repeat=action_repeat,
        )

    return _init


def main():
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

    vec_env = VecMonitor(
        DummyVecEnv([make_env(ACTION_REPEAT) for _ in range(NUM_ENVS)])
    )

    model = SAC(
        "MlpPolicy",
        vec_env,
        verbose=1,
        tensorboard_log=str(TENSORBOARD_DIR),
        learning_rate=3e-4,
        buffer_size=300_000,
        learning_starts=5_000,
        batch_size=256,
        gamma=0.99,
        tau=0.005,
        ent_coef="auto",
        policy_kwargs=dict(
            net_arch=dict(
                pi=[256, 256],
                qf=[256, 256],
            )
        ),
    )

    checkpoints = CheckpointCallback(
        save_freq=10_000,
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