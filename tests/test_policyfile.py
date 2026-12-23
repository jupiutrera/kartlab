"""Policy files, the format shared with the Rust version."""

import shutil

import numpy as np
import pytest

from kartlab.show.drivers import load_version
from kartlab.show.versions import load_best_version
from kartlab.train.config import TrainConfig
from kartlab.train.policyfile import convert_run
from kartlab.train.run import RunPaths
from kartlab.train.train import train


@pytest.fixture(scope="module")
def run(tmp_path_factory) -> RunPaths:
    config = TrainConfig.from_dict(
        {
            "name": "tiny",
            "total_steps": 256,
            "n_envs": 2,
            "vec_env": "dummy",
            "ppo": {"n_steps": 64, "batch_size": 32, "n_epochs": 2, "net_arch": [16, 12]},
            "checkpoint_every": 128,
            "eval_every": 128,
            "eval_tracks": ["harbor"],
            "eval_laps": 1,
        }
    )
    return train(config, tmp_path_factory.mktemp("runs"), verbose=0)


@pytest.mark.smoke
def test_a_converted_run_drives_exactly_like_the_original(run, tmp_path):
    copy = RunPaths(tmp_path / run.root.name)
    shutil.copytree(run.root, copy.root)
    assert convert_run(copy) == len(run.list_checkpoints()) + 1
    assert convert_run(copy) == 0  # nothing left to convert
    # With both formats side by side the original is the one in use.
    assert copy.best_model.suffix == ".zip"
    assert [c.model.suffix for c in copy.list_checkpoints()] == [".zip"] * 3

    for path in [*copy.root.rglob("*.zip"), *copy.root.rglob("*.pkl")]:
        path.unlink()
    assert [c.steps for c in copy.list_checkpoints()] == [0, 128, 256]
    obs = np.random.default_rng(0).uniform(-1, 1, (50, 18)).astype(np.float32)
    pairs = [(load_best_version(run), load_best_version(copy))]
    for ours, theirs in zip(copy.list_checkpoints(), run.list_checkpoints(), strict=True):
        pairs.append((load_version(theirs), load_version(ours)))
    for original, converted in pairs:
        assert converted.steps == original.steps
        assert converted.value_in_reward_units and original.value_in_reward_units
        np.testing.assert_allclose(converted.predict(obs), original.predict(obs), atol=1e-6)
        np.testing.assert_allclose(converted.value(obs), original.value(obs), rtol=1e-4, atol=1e-5)


def test_normalised_observations_are_refused():
    from types import SimpleNamespace

    from kartlab.train.policyfile import policy_dict

    with pytest.raises(ValueError, match="normalize_obs"):
        policy_dict(None, SimpleNamespace(norm_obs=True))
