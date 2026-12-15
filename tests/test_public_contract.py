"""公开契约快照（任务 #3，AC-3）。

这个文件只锁定 HEAD 已经存在且 AC-3 要求保持的公开表面：
导出、签名/默认值、返回键、注册表与工厂行为。已知缺陷按当前行为锁定为特征，
二阶段修复项在对应测试的注释里标明，不在本文件提前写未来断言。

依赖方向、导入隔离与 E1 例外见 ``tests/test_module_boundaries.py``。
"""

from __future__ import annotations

import argparse
import ast
import importlib
import importlib.util
import inspect
import tomllib
import types
from pathlib import Path
from typing import Any, Sequence

import pytest

import cli
from src.energy.models import (
    AdaptiveEnergyModel,
    EnergyModel,
    EnergyModelFactory,
    FirstOrderRadioModel,
    Mica2Model,
    RssiBasedModel,
)
from src.leach import LEACHC, LEACHEE, LEACHM, ClassicLEACH, LEACHProtocol, LEACHRegistry
from src.models import Network, NetworkMetrics
from src.simulation import (
    BatchSimulator,
    ParallelSimulationEngine,
    SimulationConfig,
    SimulationResult,
)
from src.visualization import ComparisonPlotter, MetricsPlotter

REPO_ROOT = Path(__file__).resolve().parents[1]

# 一个参数不存在默认值时的哨兵；不能用 None，因为 None 本身是合法默认值。
REQUIRED = object()

_ROOT_EXPORTS = (
    "Node",
    "Network",
    "BaseStation",
    "ClassicLEACH",
    "LEACHC",
    "LEACHEE",
    "LEACHM",
    "FirstOrderRadioModel",
    "AIClusterSelector",
    "ParallelSimulationEngine",
)

PACKAGE_EXPORTS: dict[str, tuple[str, ...]] = {
    "src.models": (
        "Node",
        "NodeRole",
        "BaseStation",
        "ClusterHead",
        "Network",
        "NetworkMetrics",
    ),
    "src.simulation": (
        "ParallelSimulationEngine",
        "BatchSimulator",
        "SimulationConfig",
        "SimulationResult",
    ),
    "src.leach": (
        "LEACHProtocol",
        "ClassicLEACH",
        "LEACHC",
        "LEACHEE",
        "LEACHM",
        "LEACHRegistry",
    ),
    "src.ai": (
        "AIClusterSelector",
        "EnsembleClusterSelector",
        "SklearnClusterSelector",
        "PyTorchClusterSelector",
        "AdvancedFeatureExtractor",
        "FeatureSelector",
        "AITrainer",
    ),
    "src.visualization": (
        "MetricsPlotter",
        "ComparisonPlotter",
    ),
    "src.energy": ("FirstOrderRadioModel",),
}

DEFAULT_PROTOCOL_ALIASES: dict[str, type[LEACHProtocol]] = {
    "leach": ClassicLEACH,
    "classic": ClassicLEACH,
    "leach-c": LEACHC,
    "leach_c": LEACHC,
    "leach-ee": LEACHEE,
    "leach_ee": LEACHEE,
    "leach-m": LEACHM,
    "leach_m": LEACHM,
}

EXPECTED_MODEL_NAMES = {
    "first_order": FirstOrderRadioModel,
    "mica2": Mica2Model,
    "rssi": RssiBasedModel,
    "adaptive": AdaptiveEnergyModel,
}


def _load_root_module() -> types.ModuleType:
    spec = importlib.util.spec_from_file_location("_repo_root_contract", REPO_ROOT / "__init__.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


ROOT = _load_root_module()


def _missing_exports(expected: Sequence[str], actual: Sequence[str]) -> list[str]:
    actual_set = set(actual)
    return [name for name in expected if name not in actual_set]


def _root_all() -> tuple[str, ...]:
    raw: Any = getattr(ROOT, "__all__")
    return tuple(raw)


# --- 导出快照 ----------------------------------------------------------------------------


def test_root_init_exports_and_version_snapshot() -> None:
    version: Any = getattr(ROOT, "__version__")
    assert version == "1.0.0"
    assert _missing_exports(_ROOT_EXPORTS, _root_all()) == []
    for name in _ROOT_EXPORTS:
        assert getattr(ROOT, name) is not None


@pytest.mark.parametrize("package_name", sorted(PACKAGE_EXPORTS))
def test_package_exports_snapshot(package_name: str) -> None:
    package = importlib.import_module(package_name)
    exported: list[str] = list(getattr(package, "__all__"))
    expected = PACKAGE_EXPORTS[package_name]
    assert _missing_exports(expected, exported) == []
    for name in expected:
        assert getattr(package, name) is not None


def test_ai_optional_exports_are_classes_when_torch_is_installed() -> None:
    """torch 在 CI 的 test matrix 里必装；缺 torch 时这两个名字按设计降级为 None。"""
    if importlib.util.find_spec("torch") is None:
        pytest.skip("当前解释器没有 torch，跳过可选导出类型断言")
    package = importlib.import_module("src.ai")
    for name in ("PyTorchClusterSelector", "AITrainer"):
        assert getattr(package, name) is not None


# --- 签名/默认值快照（ADR §1.4 比较器） -----------------------------------------------------


def _default_value(node: ast.expr | None) -> Any:
    if node is None:
        return REQUIRED
    return ast.literal_eval(node)


def _parse_spec(spec: str) -> list[tuple[str, str, Any]]:
    """把与 Python 形参同形的字符串解析成 (名称, 种类, 默认值) 列表。

    只比较名称、位置/关键字种类、是否有默认值以及默认值本身，不比较注解。
    """
    tree = ast.parse(f"def _probe({spec}):\n    pass\n")
    function = tree.body[0]
    assert isinstance(function, ast.FunctionDef)
    arguments = function.args

    positional = [*arguments.posonlyargs, *arguments.args]
    defaults: list[ast.expr | None] = [None] * (len(positional) - len(arguments.defaults))
    defaults += list(arguments.defaults)
    posonly_defaults = defaults[: len(arguments.posonlyargs)]
    positional_defaults = defaults[len(arguments.posonlyargs) :]

    parsed: list[tuple[str, str, Any]] = []
    for node, default in zip(arguments.posonlyargs, posonly_defaults):
        parsed.append((node.arg, "posonly", _default_value(default)))
    for node, default in zip(arguments.args, positional_defaults):
        parsed.append((node.arg, "pos", _default_value(default)))
    if arguments.vararg is not None:
        parsed.append((arguments.vararg.arg, "vararg", REQUIRED))
    for node, default in zip(arguments.kwonlyargs, arguments.kw_defaults):
        parsed.append((node.arg, "kwonly", _default_value(default)))
    if arguments.kwarg is not None:
        parsed.append((arguments.kwarg.arg, "kwarg", REQUIRED))
    return parsed


_KIND_NAMES = {
    inspect.Parameter.POSITIONAL_ONLY: "posonly",
    inspect.Parameter.POSITIONAL_OR_KEYWORD: "pos",
    inspect.Parameter.VAR_POSITIONAL: "vararg",
    inspect.Parameter.KEYWORD_ONLY: "kwonly",
    inspect.Parameter.VAR_KEYWORD: "kwarg",
}


def _signature_violations(
    signature: inspect.Signature, expected: list[tuple[str, str, Any]]
) -> list[str]:
    """按 ADR §1.4 比较签名；返回违规列表，空列表表示兼容。"""
    parameters = list(signature.parameters.values())
    if parameters and parameters[0].name in ("self", "cls"):
        parameters = parameters[1:]

    violations: list[str] = []
    actual_by_name = {
        parameter.name: (index, parameter) for index, parameter in enumerate(parameters)
    }
    positions: list[int] = []
    expected_names = {name for name, _, _ in expected}

    for name, expected_kind, expected_default in expected:
        if name not in actual_by_name:
            violations.append(f"missing parameter '{name}'")
            continue
        index, parameter = actual_by_name[name]
        positions.append(index)

        actual_kind = _KIND_NAMES[parameter.kind]
        if actual_kind != expected_kind:
            violations.append(f"parameter '{name}' kind changed: {expected_kind} -> {actual_kind}")

        actual_default = (
            REQUIRED if parameter.default is inspect.Parameter.empty else parameter.default
        )
        if actual_default is REQUIRED and expected_default is not REQUIRED:
            violations.append(f"parameter '{name}' lost default {expected_default!r}")
        elif actual_default is not REQUIRED and expected_default is REQUIRED:
            violations.append(f"parameter '{name}' gained default {actual_default!r}")
        elif expected_default is not REQUIRED and actual_default != expected_default:
            violations.append(
                f"parameter '{name}' default changed: {expected_default!r} -> {actual_default!r}"
            )

    if len(positions) == len(expected) and positions != sorted(positions):
        violations.append("relative order of existing parameters changed")

    for parameter in parameters:
        if parameter.name in expected_names:
            continue
        if (
            parameter.kind is inspect.Parameter.KEYWORD_ONLY
            and parameter.default is not inspect.Parameter.empty
        ):
            continue
        violations.append(
            f"new parameter '{parameter.name}' is {_KIND_NAMES[parameter.kind]}"
            " and is not an optional keyword-only parameter"
        )

    return violations


def _assert_signature_compatible(target: Any, spec: str) -> None:
    violations = _signature_violations(inspect.signature(target), _parse_spec(spec))
    name = getattr(target, "__qualname__", repr(target))
    assert violations == [], f"{name}: {violations}"


_CLASS_TARGETS: dict[str, Any] = {
    "Network": Network,
    "LEACHProtocol": LEACHProtocol,
    "ClassicLEACH": ClassicLEACH,
    "LEACHC": LEACHC,
    "LEACHEE": LEACHEE,
    "LEACHM": LEACHM,
    "LEACHRegistry": LEACHRegistry,
    "EnergyModel": EnergyModel,
    "FirstOrderRadioModel": FirstOrderRadioModel,
    "Mica2Model": Mica2Model,
    "RssiBasedModel": RssiBasedModel,
    "AdaptiveEnergyModel": AdaptiveEnergyModel,
    "EnergyModelFactory": EnergyModelFactory,
    "SimulationConfig": SimulationConfig,
    "SimulationResult": SimulationResult,
    "ParallelSimulationEngine": ParallelSimulationEngine,
    "BatchSimulator": BatchSimulator,
    "MetricsPlotter": MetricsPlotter,
    "ComparisonPlotter": ComparisonPlotter,
}

SIGNATURE_SPECS: dict[str, dict[str, str]] = {
    "Network": {
        "__init__": (
            "n_nodes, area, base_station_pos, energy_model=None, " "initial_energy=0.5, seed=None"
        ),
        "get_neighbors": "node, threshold_distance",
        "get_neighbors_vectorized": "threshold_distance",
        "reset_nodes": "",
        "setup_phase": "protocol_name='leach', **kwargs",
        "steady_phase": "data_size=4000",
        "steady_phase_original": "data_size=4000",
        "simulate_round": "protocol_name='leach', **kwargs",
        "simulate_network": "rounds, protocol_name='leach', stop_condition=None, **kwargs",
        "reset": "",
        "get_node": "node_id",
    },
    "LEACHProtocol": {
        "__init__": "p=0.05",
        "select_cluster_heads": "network, **kwargs",
        "get_threshold": "n_iterations",
        "reset": "",
    },
    "ClassicLEACH": {
        "__init__": "p=0.05",
        "select_cluster_heads": "network, **kwargs",
    },
    "LEACHC": {
        "__init__": "p=0.05",
        "select_cluster_heads": "network, **kwargs",
    },
    "LEACHEE": {
        "__init__": "p=0.05, energy_threshold=0.3, density_weight=0.3",
        "select_cluster_heads": "network, **kwargs",
    },
    "LEACHM": {
        "__init__": "p=0.05, mobility_speed_range=(0, 1.0)",
        "update_positions": "network",
        "predict_next_position": "node",
        "select_cluster_heads": "network, **kwargs",
    },
    "LEACHRegistry": {
        "register": "name, protocol_class",
        "get": "name",
        "list_protocols": "",
    },
    "EnergyModel": {
        "calc_transmit_energy": "distance, message_size",
        "calc_receive_energy": "message_size",
        "get_transmission_mode": "distance",
    },
    "FirstOrderRadioModel": {
        "__init__": (
            "E_elec=50e-9, epsilon_fs=10e-12, epsilon_mp=0.0013e-12, " "d_threshold=87.0, E_da=5e-9"
        ),
        "calc_transmit_energy": "distance, message_size",
        "calc_receive_energy": "message_size",
        "get_transmission_mode": "distance",
        "calc_aggregation_energy": "message_size",
        "calc_total_communication_energy": "tx_distance, rx_distance, message_size",
        "estimate_network_energy_budget": ("n_nodes, n_rounds, avg_cluster_size, message_size"),
        "to_dict": "",
        "from_dict": "data",
    },
    "Mica2Model": {
        "__init__": (
            "Eelec_tx=6e-8, Eelec_rx=4.5e-8, Efs=1e-11, Emp=1.3e-15, " "d0=87.0, E_da=5e-9"
        ),
        "calc_transmit_energy": "distance, message_size",
        "calc_receive_energy": "message_size",
        "get_transmission_mode": "distance",
    },
    "RssiBasedModel": {
        "__init__": (
            "E_elec=5e-8, E_da=5e-9, reference_rssi=-30.0, "
            "path_loss_exponent=2.0, noise_floor=-100.0"
        ),
        "calc_transmit_energy": "distance, message_size",
        "calc_receive_energy": "message_size",
        "get_transmission_mode": "distance",
        "estimate_distance_from_rssi": "rssi",
    },
    "AdaptiveEnergyModel": {
        "__init__": "base_model=None, energy_factor=1.0, adapt_threshold=0.2",
        "update_adapt_factor": "avg_energy_ratio",
        "calc_transmit_energy": "distance, message_size",
        "calc_receive_energy": "message_size",
        "get_transmission_mode": "distance",
        "reset": "",
    },
    "EnergyModelFactory": {
        "register": "name, model_class",
        "create": "model_name, **kwargs",
        "list_models": "",
    },
    "SimulationConfig": {
        "__init__": (
            "n_nodes=100, area=(0, 100, 0, 100), base_station_pos=(50, 50), "
            "initial_energy=0.5, rounds=1000, protocol_name='leach', seed=None"
        ),
    },
    "SimulationResult": {
        "__init__": "config, run_id, results, execution_time",
    },
    "ParallelSimulationEngine": {
        "__init__": "n_workers=None, use_threads=False",
        "run_parameter_sweep": "base_config, param_grid, n_runs=5, aggregate=True",
        "run_parallel_experiments": "configs, show_progress=True",
    },
    "BatchSimulator": {
        "__init__": "engine=None",
        "compare_protocols": (
            "n_nodes=100, area=(0, 100, 0, 100), rounds=1000, protocols=None, n_runs=10"
        ),
        "save_results": "results, output_path",
        "load_results": "input_path",
    },
    "MetricsPlotter": {
        "__init__": "style='seaborn-v0_8-darkgrid'",
        "plot_network_lifetime": "results, save_path=None, show=True",
        "plot_energy_consumption": "results, save_path=None, show=True",
        "plot_cluster_distribution": "results, save_path=None, show=True",
        "plot_all_metrics": "results, output_dir, show=False",
    },
    "ComparisonPlotter": {
        "__init__": "",
        "compare_protocols": "results_list, protocol_names, save_path=None, show=True",
        "generate_comparison_report": "results_list, protocol_names, output_dir",
    },
}

PROPERTY_SPECS: dict[str, tuple[str, ...]] = {
    "Network": ("alive_nodes", "dead_nodes", "n_alive", "total_energy"),
    "EnergyModel": ("E_da",),
    "FirstOrderRadioModel": ("E_da",),
    "Mica2Model": ("E_da",),
    "RssiBasedModel": ("E_da",),
    "AdaptiveEnergyModel": ("E_da",),
}

BENCHMARK_FUNCTION_SPECS: dict[str, str] = {
    "run_serial": "n_nodes, rounds, repeats",
    "run_pool": "n_nodes, rounds, repeats, workers, use_threads",
    "benchmark": "node_counts=(50, 100, 200), rounds=20, repeats=4, workers=2",
    "format_table": "results",
    "main": "argv=None",
}


@pytest.mark.parametrize("class_name", sorted(SIGNATURE_SPECS))
def test_public_class_signature_snapshot(class_name: str) -> None:
    target_class = _CLASS_TARGETS[class_name]
    for method_name, spec in SIGNATURE_SPECS[class_name].items():
        method: Any = getattr(target_class, method_name)
        _assert_signature_compatible(method, spec)


@pytest.mark.parametrize("func_name", sorted(BENCHMARK_FUNCTION_SPECS))
def test_benchmark_public_function_signature_snapshot(func_name: str) -> None:
    from src import benchmark

    function: Any = getattr(benchmark, func_name)
    assert callable(function)
    _assert_signature_compatible(function, BENCHMARK_FUNCTION_SPECS[func_name])


def test_benchmark_public_constants_snapshot() -> None:
    from src import benchmark

    assert benchmark.DEFAULT_NODE_COUNTS == (50, 100, 200)
    assert benchmark.DEFAULT_ROUNDS == 20
    assert benchmark.AREA == (0.0, 100.0, 0.0, 100.0)
    assert benchmark.BASE_STATION == (50.0, 175.0)


@pytest.mark.parametrize("class_name", sorted(PROPERTY_SPECS))
def test_public_properties_are_properties(class_name: str) -> None:
    target_class = _CLASS_TARGETS[class_name]
    for property_name in PROPERTY_SPECS[class_name]:
        descriptor = inspect.getattr_static(target_class, property_name)
        assert isinstance(descriptor, property), f"{class_name}.{property_name} 不是 property"


# --- Network / 指标 / 协议 / 能量模型行为快照 -----------------------------------------------


NETWORK_PUBLIC_ATTRIBUTES = (
    "n_nodes",
    "area",
    "initial_energy",
    "energy_model",
    "base_station",
    "nodes",
    "cluster_heads",
    "current_round",
    "metrics_history",
)

NETWORK_PUBLIC_METHODS = (
    "get_neighbors",
    "get_neighbors_vectorized",
    "reset_nodes",
    "setup_phase",
    "steady_phase",
    "steady_phase_original",
    "simulate_round",
    "simulate_network",
    "reset",
    "get_node",
)

EXPECTED_SIMULATION_KEYS = {
    "rounds",
    "alive_nodes",
    "dead_nodes",
    "total_energy",
    "cluster_heads",
    "network_lifetime",
    "half_network_lifetime",
    "total_rounds_simulated",
    "final_energy",
    "first_dead_round",
    "half_dead_round",
}

EXPECTED_METRICS_KEYS = {
    "round",
    "alive",
    "dead",
    "cluster_heads",
    "total_energy",
    "avg_energy",
    "energy_std",
    "cluster_distribution",
}


def test_network_public_surface_snapshot() -> None:
    network = Network(4, (0, 10, 0, 10), (5, 5), seed=42)
    for attribute in NETWORK_PUBLIC_ATTRIBUTES:
        assert hasattr(network, attribute), f"Network 缺少公开属性 {attribute}"
    for method in NETWORK_PUBLIC_METHODS:
        assert callable(getattr(network, method)), f"Network 缺少公开方法 {method}"
    for property_name in PROPERTY_SPECS["Network"]:
        assert isinstance(inspect.getattr_static(Network, property_name), property)


def test_simulate_network_returns_eleven_keys_and_types() -> None:
    network = Network(10, (0, 100, 0, 100), (50, 50), seed=42)
    results: dict[str, Any] = network.simulate_network(rounds=1)
    assert set(results) == EXPECTED_SIMULATION_KEYS

    for key in ("rounds", "alive_nodes", "dead_nodes", "total_energy", "cluster_heads"):
        assert isinstance(results[key], list), f"{key} 必须是逐轮列表"
        assert len(results[key]) == 1
    assert results["rounds"] == [0]
    assert results["total_rounds_simulated"] == 1
    for key in (
        "network_lifetime",
        "half_network_lifetime",
        "final_energy",
        "first_dead_round",
        "half_dead_round",
        "total_rounds_simulated",
    ):
        assert isinstance(results[key], (int, float)), f"{key} 必须是数值"


def test_simulate_network_zero_rounds_boundary() -> None:
    """轮数为 0 的边界按 HEAD 行为：空逐轮列表与默认汇总值。"""
    network = Network(3, (0, 10, 0, 10), (5, 5), seed=42)
    results: dict[str, Any] = network.simulate_network(rounds=0)
    assert set(results) == EXPECTED_SIMULATION_KEYS
    for key in ("rounds", "alive_nodes", "dead_nodes", "total_energy", "cluster_heads"):
        assert results[key] == []
    assert results["total_rounds_simulated"] == 0
    assert results["first_dead_round"] == 0
    assert results["half_dead_round"] == 0
    assert results["network_lifetime"] == 0
    assert results["half_network_lifetime"] == 0
    assert results["final_energy"] == 0


def test_network_metrics_to_dict_has_eight_keys() -> None:
    distribution = {0: 3, 1: 4}
    metrics = NetworkMetrics(
        round_number=3,
        alive_nodes=8,
        dead_nodes=2,
        n_cluster_heads=2,
        total_energy=3.5,
        average_energy=0.35,
        energy_std=0.1,
        cluster_size_distribution=distribution,
    )
    data = metrics.to_dict()
    assert set(data) == EXPECTED_METRICS_KEYS
    assert data == {
        "round": 3,
        "alive": 8,
        "dead": 2,
        "cluster_heads": 2,
        "total_energy": 3.5,
        "avg_energy": 0.35,
        "energy_std": 0.1,
        "cluster_distribution": distribution,
    }


@pytest.fixture
def isolated_registries(monkeypatch: pytest.MonkeyPatch) -> None:
    """给注册表测试一份独立副本，测试里的注册不会污染同一进程里的其他用例。"""
    monkeypatch.setattr(LEACHRegistry, "_protocols", dict(LEACHRegistry._protocols))
    monkeypatch.setattr(EnergyModelFactory, "_models", dict(EnergyModelFactory._models))


class _FakeRegisteredProtocol(LEACHProtocol):
    def select_cluster_heads(self, network: Any, **kwargs: Any) -> list[Any]:
        return []


def test_leach_registry_default_aliases_and_behavior(isolated_registries: None) -> None:
    protocols = LEACHRegistry.list_protocols()
    assert set(protocols) == set(DEFAULT_PROTOCOL_ALIASES)
    for alias, expected_class in DEFAULT_PROTOCOL_ALIASES.items():
        first = LEACHRegistry.get(alias)
        second = LEACHRegistry.get(alias)
        assert isinstance(first, expected_class)
        assert first is not second, "get 每次必须返回新实例"
    assert isinstance(LEACHRegistry.get("LEACH"), ClassicLEACH)

    with pytest.raises(ValueError) as exc_info:
        LEACHRegistry.get("leach_ai")
    message = str(exc_info.value)
    assert message.startswith("Unknown protocol: leach_ai. Available: ")
    assert "leach" in message

    LEACHRegistry.register("TEST-PROTO", _FakeRegisteredProtocol)
    assert "test-proto" in LEACHRegistry.list_protocols()
    assert isinstance(LEACHRegistry.get("Test-Proto"), _FakeRegisteredProtocol)


def test_energy_model_factory_default_models_and_errors(
    isolated_registries: None,
) -> None:
    assert set(EnergyModelFactory.list_models()) == set(EXPECTED_MODEL_NAMES)
    for name, expected_class in EXPECTED_MODEL_NAMES.items():
        model = EnergyModelFactory.create(name)
        assert isinstance(model, expected_class)
        assert isinstance(model, EnergyModel)

    with pytest.raises(ValueError) as exc_info:
        EnergyModelFactory.create("no_such_model")
    assert str(exc_info.value).startswith("Unknown model: no_such_model. Available: ")

    not_a_model: Any = object
    with pytest.raises(TypeError, match="must be subclass of EnergyModel"):
        EnergyModelFactory.register("not_a_model", not_a_model)
    assert "not_a_model" not in EnergyModelFactory.list_models()

    EnergyModelFactory.register("first_order_alias", FirstOrderRadioModel)
    assert isinstance(EnergyModelFactory.create("first_order_alias"), FirstOrderRadioModel)


def test_energy_model_family_default_construction() -> None:
    for model_class in (FirstOrderRadioModel, Mica2Model, RssiBasedModel, AdaptiveEnergyModel):
        model = model_class()
        assert isinstance(model, EnergyModel)


# --- 入口与 CLI 参数快照 -------------------------------------------------------------------


def test_pyproject_entry_points_snapshot() -> None:
    with open(REPO_ROOT / "pyproject.toml", "rb") as handle:
        data: dict[str, Any] = tomllib.load(handle)
    scripts = data["project"]["scripts"]
    assert scripts["leach-sim"] == "main:main"
    assert scripts["leach-cli"] == "cli:main"


class _StopParse(Exception):
    pass


def _capture_cli_parser(monkeypatch: pytest.MonkeyPatch) -> argparse.ArgumentParser:
    captured: list[argparse.ArgumentParser] = []

    def fake_parse_args(
        self: argparse.ArgumentParser, args: Any = None, namespace: Any = None
    ) -> Any:
        captured.append(self)
        raise _StopParse

    monkeypatch.setattr(cli.argparse.ArgumentParser, "parse_args", fake_parse_args)
    with pytest.raises(_StopParse):
        cli.main()
    assert captured
    return captured[0]


def test_cli_argument_defaults_snapshot(monkeypatch: pytest.MonkeyPatch) -> None:
    parser = _capture_cli_parser(monkeypatch)
    actions = {action.dest: action for action in parser._actions if action.option_strings}

    expected: dict[str, dict[str, Any]] = {
        "config": {
            "flags": ("--config", "-c"),
            "default": None,
            "type": str,
            "choices": None,
            "action": "_StoreAction",
            "required": False,
        },
        "output": {
            "flags": ("--output", "-o"),
            "default": "./output",
            "type": str,
            "choices": None,
            "action": "_StoreAction",
            "required": False,
        },
        "protocol": {
            "flags": ("--protocol", "-p"),
            "default": "leach",
            "type": str,
            "choices": ("leach", "leach_c", "leach_ee", "leach_m"),
            "action": "_StoreAction",
            "required": False,
        },
        "rounds": {
            "flags": ("--rounds", "-r"),
            "default": 1000,
            "type": int,
            "choices": None,
            "action": "_StoreAction",
            "required": False,
        },
        "nodes": {
            "flags": ("--nodes", "-n"),
            "default": 100,
            "type": int,
            "choices": None,
            "action": "_StoreAction",
            "required": False,
        },
        "seed": {
            "flags": ("--seed", "-s"),
            "default": None,
            "type": int,
            "choices": None,
            "action": "_StoreAction",
            "required": False,
        },
        "no_plot": {
            "flags": ("--no-plot",),
            "default": False,
            "type": None,
            "choices": None,
            "action": "_StoreTrueAction",
            "required": False,
        },
    }

    for dest, spec in expected.items():
        assert dest in actions, f"CLI 缺少参数 {dest}"
        action = actions[dest]
        assert set(spec["flags"]) <= set(action.option_strings), f"{dest} 缺少旧选项名"
        assert action.default == spec["default"], f"{dest} 默认值变化"
        assert action.type is spec["type"], f"{dest} 类型变化"
        actual_choices = tuple(action.choices) if action.choices is not None else None
        assert actual_choices == spec["choices"], f"{dest} choices 变化"
        assert type(action).__name__ == spec["action"], f"{dest} action 类型变化"
        assert action.required is spec["required"], f"{dest} required 状态变化"


# --- 负控：契约检查本身必须能变红 ----------------------------------------------------------


def _f_required(a: int) -> None:
    pass


def _f_changed_default(a: int = 2) -> None:
    pass


def _f_extra_optional_positional(a: int, b: int = 1) -> None:
    pass


def _f_extra_required_positional(a: int, b: int) -> None:
    pass


def _f_extra_required_kwonly(a: int, *, b: int) -> None:
    pass


def _f_extra_optional_kwonly(a: int, *, b: int = 1) -> None:
    pass


def _f_positional_to_kwonly(*, a: int) -> None:
    pass


def _f_removed(a: int) -> None:
    pass


def test_export_negative_control_detects_removed_export() -> None:
    actual = _root_all()
    assert _missing_exports(_ROOT_EXPORTS, actual) == []
    simulated_removal = tuple(name for name in actual if name != "Network")
    assert _missing_exports(_ROOT_EXPORTS, simulated_removal) == ["Network"]


def test_signature_negative_controls() -> None:
    # 删除旧参数
    assert _signature_violations(inspect.signature(_f_removed), _parse_spec("a, b"))
    # 改默认值
    assert _signature_violations(inspect.signature(_f_changed_default), _parse_spec("a=1"))
    # 必填参数变成有默认值、或原来有默认值变成必填，都不算兼容
    assert _signature_violations(inspect.signature(_f_changed_default), _parse_spec("a"))
    assert _signature_violations(inspect.signature(_f_required), _parse_spec("a=1"))
    # 新增必填位置参数、新增可选位置参数都不允许
    assert _signature_violations(inspect.signature(_f_extra_required_positional), _parse_spec("a"))
    assert _signature_violations(inspect.signature(_f_extra_optional_positional), _parse_spec("a"))
    # 旧参数从位置参数改成 keyword-only
    assert _signature_violations(inspect.signature(_f_positional_to_kwonly), _parse_spec("a"))
    # 新增必填 keyword-only 不允许；新增可选 keyword-only 才允许
    assert _signature_violations(inspect.signature(_f_extra_required_kwonly), _parse_spec("a"))
    assert (
        _signature_violations(inspect.signature(_f_extra_optional_kwonly), _parse_spec("a")) == []
    )


def test_real_contract_negative_controls_turn_red() -> None:
    # 真实 Network.__init__ 的默认值/新增位置参数若是被改，快照必须报违规
    changed_default = _parse_spec(
        "n_nodes, area, base_station_pos, energy_model=None, initial_energy=0.25, seed=None"
    )
    violations = _signature_violations(inspect.signature(Network.__init__), changed_default)
    assert any("initial_energy" in violation for violation in violations)

    without_seed = _parse_spec(
        "n_nodes, area, base_station_pos, energy_model=None, initial_energy=0.5"
    )
    violations = _signature_violations(inspect.signature(Network.__init__), without_seed)
    assert any("seed" in violation for violation in violations)
