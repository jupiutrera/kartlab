"""Record what Stable-Baselines3 computes, for the Rust learner to be checked against it.

    uv run python crates/kart-train/tests/golden/generate.py

One batch of experience from the real environment and the update that follows it, with every
number that goes in and comes out. The episodes are cut short so that a small batch has
finished episodes of every kind.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from stable_baselines3.common.callbacks import BaseCallback

from kartlab.train.config import TrainConfig
from kartlab.train.policyfile import policy_dict
from kartlab.train.train import build_model, build_vec_env

OUT = Path(__file__).parent / "ppo.json"
CONFIG = {
    "name": "golden",
    "seed": 3,
    "n_envs": 4,
    "vec_env": "dummy",
    "env": {"max_seconds": 1.2, "start_heading": 1.5, "start_lateral": 0.9, "start_speed": 20.0},
    # An entropy bonus and a batch size that does not divide the 128 samples: neither is in
    # the real configurations, and both have to be right too.
    "ppo": {
        "n_steps": 32,
        "batch_size": 48,
        "n_epochs": 3,
        "learning_rate": 0.003,
        "ent_coef": 0.01,
        "net_arch": [16, 12],
    },
}


class Recorder(BaseCallback):
    def __init__(self) -> None:
        super().__init__()
        self.rewards, self.dones, self.cuts = [], [], []

    def _on_step(self) -> bool:
        self.rewards.append(self.training_env.get_original_reward().tolist())
        self.dones.append(self.locals["dones"].tolist())
        for env, info in enumerate(self.locals["infos"]):
            if info.get("TimeLimit.truncated"):
                seen = info["terminal_observation"].tolist()
                self.cuts.append({"step": self.n_calls - 1, "env": env, "observation": seen})
        return True


def main() -> None:
    torch.set_num_threads(1)
    config = TrainConfig.from_dict(CONFIG)
    vec = build_vec_env(config)
    model = build_model(config, vec, None)
    steps = config.ppo.n_steps * config.n_envs
    recorder = Recorder()
    before = policy_dict(model)

    orders = []
    permutation = np.random.permutation

    def recorded(count):
        order = permutation(count)
        orders.append(order.tolist())
        return order

    np.random.permutation = recorded
    model.learn(steps, callback=recorder)
    np.random.permutation = permutation

    buffer = model.rollout_buffer  # already flattened: one env after another

    def flat(values):
        return np.asarray(values).reshape(steps, -1).squeeze().tolist()

    last = torch.as_tensor(model._last_obs)
    logged = model.logger.name_to_value
    data = {
        "ppo": CONFIG["ppo"],
        "before": before,
        "after": policy_dict(model),
        "rewards": recorder.rewards,
        "dones": recorder.dones,
        "cuts": recorder.cuts,
        "observations": flat(buffer.observations),
        "last_observations": last.tolist(),
        "actions": flat(buffer.actions),
        "values": flat(buffer.values),
        "log_probs": flat(buffer.log_probs),
        "advantages": flat(buffer.advantages),
        "returns": flat(buffer.returns),
        "orders": orders,
        "stats": {
            # SB3 logs the divergence of the last pass only.
            "clip_fraction": float(logged["train/clip_fraction"]),
            "value_loss": float(logged["train/value_loss"]),
            "explained_variance": float(logged["train/explained_variance"]),
        },
    }
    assert recorder.cuts and np.sum(recorder.dones) > len(recorder.cuts), "episodes of each kind"
    with open(OUT, "w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(data) + "\n")
    print(f"{OUT.name}: {OUT.stat().st_size / 1024:.0f} KB, {len(recorder.cuts)} cut episodes")


if __name__ == "__main__":
    main()
