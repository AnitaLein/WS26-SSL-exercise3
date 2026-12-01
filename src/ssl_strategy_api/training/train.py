from pathlib import Path

from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.vec_env import DummyVecEnv, VecMonitor

from ssl_strategy_api.strategies.exercise3_yellow import InterceptorStrategy
from ssl_strategy_api.training.passing_env import PassingEnv

RUN_NAME = "sac_target_passer"
TOTAL_TIMESTEPS = 100_000
ACTION_REPEAT = 4
NUM_ENVS = 4

MODEL_PATH = Path(__file__).parents[1] / "strategies" / RUN_NAME
TENSORBOARD_DIR = Path(__file__).parents[1] / "tensorboard" / RUN_NAME
CHECKPOINT_DIR = Path(__file__).parents[1] / "checkpoints" / RUN_NAME


def make_env(rank: int):
    def _init():
        env = PassingEnv(
            yellow_strategy=InterceptorStrategy(),
            action_repeat=ACTION_REPEAT,
            render_mode=None,
        )
        env.reset(seed=rank)
        return env

    return _init


def main() -> None:
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    TENSORBOARD_DIR.mkdir(parents=True, exist_ok=True)

    vec_env = VecMonitor(DummyVecEnv([make_env(i) for i in range(NUM_ENVS)]))

    try:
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

        checkpoint_callback = CheckpointCallback(
            save_freq=max(1, 100_000 // NUM_ENVS),
            save_path=str(CHECKPOINT_DIR),
            name_prefix=RUN_NAME,
        )

        model.learn(
            total_timesteps=TOTAL_TIMESTEPS,
            callback=checkpoint_callback,
            tb_log_name=RUN_NAME,
        )
        model.save(str(MODEL_PATH))
    finally:
        vec_env.close()


if __name__ == "__main__":
    main()