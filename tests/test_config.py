import argparse
from pathlib import Path

import pytest

from ur7e_tower.config import TowerConfig, from_dict, parse_args

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def test_unknown_field_is_an_error():
    with pytest.raises(TypeError):
        from_dict(TowerConfig, {"no_such_field": 1})


@pytest.mark.parametrize("path", sorted(CONFIGS.glob("*.yaml")), ids=lambda p: p.stem)
def test_published_configs_name_real_fields(path):
    yaml = pytest.importorskip("yaml")
    doc = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert set(doc) <= {"train", "env"}
    from_dict(TowerConfig, doc.get("env", {}))


def test_flags_override_the_config_file(tmp_path, monkeypatch):
    pytest.importorskip("yaml")

    def parse(text, *flags):
        (tmp_path / "c.yaml").write_text(text)
        monkeypatch.setattr("sys.argv", ["train", "--config", str(tmp_path / "c.yaml"), *flags])
        ap = argparse.ArgumentParser()
        ap.add_argument("--n-envs", type=int, default=1)
        ap.add_argument("--seed", type=int, default=0)
        return parse_args(ap)

    args = parse("train: {n_envs: 8, seed: 3}\nenv: {time_in_obs: true}\n", "--seed", "4")
    assert (args.n_envs, args.seed, args.env) == (8, 4, {"time_in_obs": True})
    with pytest.raises(SystemExit):  # a typo does not go unnoticed
        parse("train: {n_env: 8}\n")
