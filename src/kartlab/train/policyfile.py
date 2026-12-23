"""Policies as JSON files, the format of the Rust version (``crates/kart-train/src/policy.rs``).

``policy_dict`` turns a Stable-Baselines3 model into one, and ``load_policy`` reads it back
as plain numpy, so that the viewer can show what the Rust version trains.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from kartlab.common.io import write_text_atomic
from kartlab.train.run import RUNS_DIR, RunPaths

FORMAT = 1
Layers = list[tuple[np.ndarray, np.ndarray]]


@dataclass(frozen=True)
class PolicyFile:
    steps: int
    actor: Layers
    critic: Layers
    value_scale: float  # from the critic's units to those of the reward

    def predict(self, obs: np.ndarray) -> np.ndarray:
        """The actions for a batch of observations, without exploring."""
        return np.clip(_forward(self.actor, obs), -1.0, 1.0)

    def value(self, obs: np.ndarray) -> np.ndarray:
        return _forward(self.critic, obs)[:, 0] * self.value_scale


def _forward(layers: Layers, x: np.ndarray) -> np.ndarray:
    for weights, biases in layers[:-1]:
        x = np.tanh(x @ weights + biases)
    weights, biases = layers[-1]
    return x @ weights + biases


def load_policy(path: Path) -> PolicyFile:
    data = json.loads(path.read_text(encoding="utf-8"))
    if data["format"] != FORMAT:
        raise ValueError(f"{path}: formato {data['format']} desconocido")

    def layers(items) -> Layers:
        return [
            (np.array(x["weights"], np.float32).T, np.array(x["biases"], np.float32)) for x in items
        ]

    scale = data["reward_scale"]
    return PolicyFile(
        steps=int(data["steps"]),
        actor=layers(data["actor"]),
        critic=layers(data["critic"]),
        value_scale=1.0 if scale is None else math.sqrt(scale["var"] + 1e-8),
    )


def policy_dict(model, stats=None) -> dict:
    """A Stable-Baselines3 model as the contents of a policy file.

    ``stats`` is its VecNormalize; by default, the one of the environment it is training on.
    """
    stats = stats if stats is not None else model.get_vec_normalize_env()
    if stats is not None and stats.norm_obs:
        raise ValueError("normalize_obs is not in the Rust version")
    state = {k: v.numpy() for k, v in model.policy.state_dict().items()}

    def layers(hidden: str, last: str) -> list[dict]:
        names = [k[: -len(".weight")] for k in state if k.startswith(hidden) and "weight" in k]
        return [
            {"weights": _exact(state[f"{x}.weight"]), "biases": _exact(state[f"{x}.bias"])}
            for x in [*names, last]
        ]

    scale = None
    if stats is not None and stats.norm_reward:
        rms = stats.ret_rms
        scale = {"mean": float(rms.mean), "var": float(rms.var), "count": float(rms.count)}
    return {
        "format": FORMAT,
        "steps": int(model.num_timesteps),
        "log_std": _exact(state["log_std"]),
        "actor": layers("mlp_extractor.policy_net", "action_net"),
        "critic": layers("mlp_extractor.value_net", "value_net"),
        "reward_scale": scale,
    }


def _exact(values: np.ndarray):
    """Nested lists with the shortest text that gives back each 32-bit number."""
    if values.ndim > 1:
        return [_exact(row) for row in values]
    return [float(str(x)) for x in values]


def convert_run(run: RunPaths) -> int:
    """Write a policy file next to every Stable-Baselines3 model of ``run`` that lacks one."""
    import pickle

    from stable_baselines3 import PPO

    models = [(run.root / "best_model.zip", run.root / "best_vecnormalize.pkl")]
    for path in sorted(run.checkpoints.glob("model_*.zip")):
        name = path.name.replace("model_", "vecnormalize_").replace(".zip", ".pkl")
        models.append((path, path.with_name(name)))
    converted = 0
    for path, stats_path in models:
        target = path.with_suffix(".json")
        if target.exists() or not path.exists():
            continue
        stats = None
        if stats_path.exists():
            with open(stats_path, "rb") as f:
                stats = pickle.load(f)
        data = policy_dict(PPO.load(path, device="cpu"), stats)
        write_text_atomic(target, json.dumps(data))
        converted += 1
    return converted


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Convierte los modelos entrenados con Python para usarlos en Rust. "
        "Los originales se quedan como están."
    )
    parser.add_argument("runs", nargs="*", type=Path, help="carpetas de runs (por defecto, todas)")
    args = parser.parse_args(argv)
    folders = args.runs or sorted(p.parent for p in RUNS_DIR.glob("*/config.yaml"))
    for folder in folders:
        print(f"{folder.name}: {convert_run(RunPaths(folder))} modelos convertidos", flush=True)
