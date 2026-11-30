import argparse
import time

from stable_baselines3 import SAC
from striker_env import StrikerEnv
from pathlib import Path

DEFAULT_MODEL_PATH = (
    Path(__file__).resolve().parents[1] / "strategies" / "sac_striker_shooter.zip"
)

def watch(
    model_path: str = "sac_striker_shooter.zip",
    episodes: int = 10,
    fps: float = 30.0,
    max_steps: int = 60,
    seed: int = 0,
) -> None:
    env = StrikerEnv(
        yellow_strategy=None,
        action_repeat=1,
        max_steps=max_steps,
        render_mode="human",
    )
    model = SAC.load(model_path, env=env)
    step_delay = (1.0 / fps) if fps > 0 else 0.0

    goals = 0
    for ep in range(1, episodes + 1):
        obs, _ = env.reset(seed=seed + ep)
        ep_reward = 0.0
        done = False
        steps = 0

        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            ep_reward += float(reward)
            steps += 1
            done = bool(terminated or truncated)

            if hasattr(env.inner, "render"):
                env.inner.render()
            if step_delay > 0.0:
                time.sleep(step_delay)

        scored = bool(info.get("is_success", False))
        goals += int(scored)
        outcome = "GOAL" if scored else "MISS / TIMEOUT"
        print(f"Episode {ep:02d}/{episodes:02d} | {outcome:<14} | steps={steps:02d} | reward={ep_reward:7.2f}")

    print(f"\nFinished {episodes} episodes: {goals}/{episodes} goals ({100.0 * goals / max(episodes, 1):.1f}%)")
    env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Watch the trained SAC striker shoot with a spawned ball")
    parser.add_argument(
    "--model",
    type=str,
    default=str(DEFAULT_MODEL_PATH),
    help="Path to trained SAC model",
)
    parser.add_argument("--episodes", type=int, default=10, help="Number of episodes to watch")
    parser.add_argument("--fps", type=float, default=30.0, help="Playback frame rate (0 for uncapped)")
    parser.add_argument("--max-steps", type=int, default=60, help="Max steps per episode")
    parser.add_argument("--seed", type=int, default=0, help="Base random seed")
    args = parser.parse_args()

    watch(
        model_path=args.model,
        episodes=args.episodes,
        fps=args.fps,
        max_steps=args.max_steps,
        seed=args.seed,
    )