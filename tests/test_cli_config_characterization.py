"""CLI / config 当前行为特征测试（任务 #3，AC-3/AC-5）。

CLI 的已知缺陷在本轮不改实现，只按当前行为锁定为特征：
- S-07：``--seed 0`` 被 ``args.seed or config.get('seed')`` 当作"未提供"；
- S-07：``simulation.seed`` 没有被读取，只读顶层 ``seed``；
- S-09：config 里的 ``leach.*`` / ``data_size`` 等参数没有传给 Network/模拟；
- S-08：``main.py`` 硬编码 ``seed=42``。

这些测试只断言 HEAD 可绿的行为，不写未来修复断言；修复时同步更新本文件。
"""

from __future__ import annotations

import ast
import json
import sys
from pathlib import Path
from typing import Any

import pytest

import cli

REPO_ROOT = Path(__file__).resolve().parents[1]

CONFIG_TOP_LEVEL_KEYS = (
    "network",
    "energy_model",
    "simulation",
    "protocol",
    "leach",
    "leach_c",
    "leach_ee",
    "leach_m",
    "ai",
    "output",
)


def _write_config(path: Path, text: str) -> Path:
    path.write_text(text, encoding="utf-8")
    return path


class _BombPlotter:
    def __init__(self) -> None:
        raise AssertionError("--no-plot 时不应实例化 MetricsPlotter")


class _FakeNetwork:
    def __init__(self, **kwargs: Any) -> None:
        self.init_kwargs = kwargs
        self.sim_kwargs: dict[str, Any] = {}

    def simulate_network(self, **kwargs: Any) -> dict[str, Any]:
        self.sim_kwargs = kwargs
        n_nodes = self.init_kwargs["n_nodes"]
        return {
            "rounds": [0],
            "alive_nodes": [n_nodes],
            "dead_nodes": [0],
            "total_energy": [2.5],
            "cluster_heads": [1],
            "first_dead_round": 1,
            "half_dead_round": 1,
            "total_rounds_simulated": 1,
            "network_lifetime": 1,
            "half_network_lifetime": 1,
            "final_energy": 2.5,
        }


def _use_fake_network(monkeypatch: pytest.MonkeyPatch) -> list[_FakeNetwork]:
    created: list[_FakeNetwork] = []

    def factory(**kwargs: Any) -> _FakeNetwork:
        instance = _FakeNetwork(**kwargs)
        created.append(instance)
        return instance

    monkeypatch.setattr(cli, "Network", factory)
    monkeypatch.setattr(cli, "MetricsPlotter", _BombPlotter)
    return created


def _run_cli(monkeypatch: pytest.MonkeyPatch, output_dir: Path, extra_args: list[str]) -> None:
    argv = ["cli.py", *extra_args, "--output", str(output_dir), "--no-plot"]
    monkeypatch.setattr(sys, "argv", argv)
    cli.main()


def test_config_yaml_is_loadable_and_keeps_current_keys() -> None:
    config = cli.load_config(str(REPO_ROOT / "config" / "config.yaml"))
    assert isinstance(config, dict)
    for key in CONFIG_TOP_LEVEL_KEYS:
        assert key in config, f"config/config.yaml 缺少顶层键 {key}"

    network = config["network"]
    assert network["n_nodes"] == 100
    assert network["area"] == [0, 100, 0, 100]
    assert network["base_station_pos"] == [50, 50]
    assert network["initial_energy"] == 0.5

    energy_model = config["energy_model"]
    # 当前事实：PyYAML 按 YAML 1.1 解析，不带小数点的科学计数法会变成字符串，
    # 而 cli.py 把它们原样传给 FirstOrderRadioModel；后续修复时同步更新此断言。
    assert energy_model["E_elec"] == "50e-9"
    assert energy_model["epsilon_fs"] == "10e-12"
    assert energy_model["epsilon_mp"] == 0.0013e-12
    assert energy_model["d_threshold"] == 87.0
    assert energy_model["E_da"] == "5e-9"

    simulation = config["simulation"]
    assert simulation["rounds"] == 5000
    assert simulation["data_size"] == 4000
    assert simulation["seed"] == 42

    assert config["protocol"] == "leach"
    assert config["leach"]["p"] == 0.05
    assert config["leach_ee"]["energy_threshold"] == 0.3
    assert config["leach_ee"]["density_weight"] == 0.3
    assert config["leach_m"]["mobility_speed_range"] == [0, 1.0]
    assert config["ai"]["model_type"] == "sklearn"
    assert config["output"]["directory"] == "./results"


def test_real_cli_run_writes_eight_key_results_json(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    config_path = _write_config(
        tmp_path / "config.yaml",
        """
network:
  n_nodes: 5
  area: [0, 10, 0, 10]
  base_station_pos: [5, 5]
  initial_energy: 0.5
energy_model: {}
simulation:
  rounds: 1
protocol: leach
""",
    )
    monkeypatch.setattr(cli, "MetricsPlotter", _BombPlotter)
    monkeypatch.setattr(
        sys,
        "argv",
        ["cli.py", "--config", str(config_path), "--output", str(tmp_path), "--no-plot"],
    )

    cli.main()

    payload: dict[str, Any] = json.loads((tmp_path / "results.json").read_text(encoding="utf-8"))
    assert set(payload) == {
        "rounds",
        "alive_nodes",
        "dead_nodes",
        "total_energy",
        "cluster_heads",
        "first_dead_round",
        "half_dead_round",
        "total_rounds_simulated",
    }
    assert payload["rounds"] == [0]
    assert len(payload["alive_nodes"]) == 1
    assert len(payload["dead_nodes"]) == 1
    assert len(payload["total_energy"]) == 1
    assert len(payload["cluster_heads"]) == 1
    assert isinstance(payload["total_energy"][0], float)
    assert isinstance(payload["first_dead_round"], int)
    assert isinstance(payload["half_dead_round"], int)
    assert payload["total_rounds_simulated"] == 1

    out = capsys.readouterr().out
    assert "Protocol: leach" in out
    assert "Nodes: 5" in out
    assert "Rounds: 1" in out
    assert "Results saved to" in out


@pytest.mark.parametrize(
    ("seed_args", "expected_seed"),
    [
        ([], None),
        (["--seed", "0"], None),  # S-07：0 被 or 当作未提供
        (["--seed", "1"], 1),
    ],
)
def test_cli_defaults_and_seed_zero_characterization(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    seed_args: list[str],
    expected_seed: int | None,
) -> None:
    created = _use_fake_network(monkeypatch)
    _run_cli(monkeypatch, tmp_path, seed_args)

    assert len(created) == 1
    instance = created[0]
    init_kwargs = instance.init_kwargs
    sim_kwargs = instance.sim_kwargs

    assert init_kwargs["n_nodes"] == 100
    assert init_kwargs["area"] == (0, 100, 0, 100)
    assert init_kwargs["base_station_pos"] == (50, 50)
    assert init_kwargs["initial_energy"] == 0.5
    assert init_kwargs["seed"] == expected_seed
    assert sim_kwargs["rounds"] == 1000
    assert sim_kwargs["protocol_name"] == "leach"

    for forbidden in (
        "p",
        "data_size",
        "energy_threshold",
        "density_weight",
        "mobility_speed_range",
        "leach",
        "protocol",
    ):
        assert forbidden not in init_kwargs
        assert forbidden not in sim_kwargs


def test_cli_reads_top_level_seed_and_ignores_simulation_seed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    config_path = _write_config(
        tmp_path / "config.yaml",
        """
network:
  n_nodes: 5
  area: [0, 10, 0, 10]
  base_station_pos: [5, 5]
  initial_energy: 0.5
energy_model: {}
simulation:
  rounds: 1
  seed: 99
protocol: leach
seed: 7
""",
    )
    created = _use_fake_network(monkeypatch)

    # 显式 --seed 0 被 or 吞掉，落到顶层 seed 7；没有 --seed 时也是 7。
    _run_cli(
        monkeypatch,
        tmp_path / "with-seed-zero",
        ["--config", str(config_path), "--seed", "0"],
    )
    _run_cli(monkeypatch, tmp_path / "without-seed", ["--config", str(config_path)])

    assert [instance.init_kwargs["seed"] for instance in created] == [7, 7]
    for instance in created:
        assert instance.sim_kwargs["rounds"] == 1
        assert instance.sim_kwargs["protocol_name"] == "leach"


def test_config_leach_parameters_and_data_size_are_not_passed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """S-09：config 的 leach.* / data_size 当前被忽略，只读 rounds/protocol。"""
    config_path = _write_config(
        tmp_path / "config.yaml",
        """
network:
  n_nodes: 5
  area: [0, 10, 0, 10]
  base_station_pos: [5, 5]
  initial_energy: 0.5
energy_model: {}
simulation:
  rounds: 1
  data_size: 1234
  seed: 99
protocol: leach_c
leach:
  p: 0.2
leach_c:
  p: 0.2
leach_ee:
  p: 0.2
  energy_threshold: 0.4
  density_weight: 0.4
leach_m:
  p: 0.2
  mobility_speed_range: [0, 2.0]
""",
    )
    created = _use_fake_network(monkeypatch)
    _run_cli(monkeypatch, tmp_path, ["--config", str(config_path)])

    assert len(created) == 1
    instance = created[0]
    init_kwargs = instance.init_kwargs
    sim_kwargs = instance.sim_kwargs

    # simulation.seed 不被读取，且没有顶层 seed
    assert init_kwargs["seed"] is None
    assert sim_kwargs["rounds"] == 1
    assert sim_kwargs["protocol_name"] == "leach_c"
    for forbidden in (
        "p",
        "data_size",
        "energy_threshold",
        "density_weight",
        "mobility_speed_range",
        "leach",
        "leach_c",
        "leach_ee",
        "leach_m",
        "protocol",
    ):
        assert forbidden not in init_kwargs
        assert forbidden not in sim_kwargs


def test_main_hardcodes_seed_42() -> None:
    """S-08：main.py 当前硬编码 seed=42，不读取 config。"""
    tree = ast.parse((REPO_ROOT / "main.py").read_text(encoding="utf-8"))
    network_calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "Network"
    ]
    assert len(network_calls) == 1, "main.py 应当只有一处 Network(...) 调用"
    seed_keywords = [kw for kw in network_calls[0].keywords if kw.arg == "seed"]
    assert len(seed_keywords) == 1
    seed_value = seed_keywords[0].value
    assert isinstance(seed_value, ast.Constant)
    assert seed_value.value == 42
