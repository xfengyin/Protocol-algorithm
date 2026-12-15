"""RNG 注入接缝特征测试（ADR §4.3 / §5 / §7.3）。"""

from __future__ import annotations

import inspect
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pytest

from src.leach.leach_m import LEACHM
from src.models.network import Network
from src.models.node import Node, NodeRole
from src.models.rng import RandomSource
from tests import golden_baseline as golden


@pytest.fixture(autouse=True)
def _restore_global_random_state():
    state = np.random.get_state()
    yield
    np.random.set_state(state)


def _state_equal(left: Tuple[Any, ...], right: Tuple[Any, ...]) -> bool:
    """逐位比较 np.random.get_state() 返回值。"""
    return left[0] == right[0] and np.array_equal(left[1], right[1]) and left[2:] == right[2:]


def _node_snapshot(node: Node) -> Dict[str, Any]:
    return {
        "id": int(node.id),
        "x": float(node.x),
        "y": float(node.y),
        "energy": float(node.energy),
        "alive": bool(node.is_alive),
        "role": node.role.value,
        "round_dead": node.round_dead,
    }


def _collect_snapshot(
    protocol: str,
    *,
    seed: Optional[int] = None,
    rng: Optional[RandomSource] = None,
    n_nodes: int = golden.N_NODES,
    rounds: int = golden.ROUNDS,
) -> Dict[str, Any]:
    """按黄金基线的字段口径采集一次运行，供注入/seed 路径逐值对比。"""
    network = Network(
        n_nodes=n_nodes,
        area=golden.AREA,
        base_station_pos=golden.BASE_STATION_POS,
        initial_energy=golden.INITIAL_ENERGY,
        seed=seed,
        rng=rng,
    )
    initial_nodes = [_node_snapshot(node) for node in network.nodes]
    results = network.simulate_network(rounds=rounds, protocol_name=protocol)
    head_history = [
        [int(cluster_id) for cluster_id in ids]
        for ids in network.base_station.cluster_heads_history
    ]
    per_round = {
        "rounds": [int(r) for r in results["rounds"]],
        "alive_nodes": [int(v) for v in results["alive_nodes"]],
        "dead_nodes": [int(v) for v in results["dead_nodes"]],
        "total_energy": [float(v) for v in results["total_energy"]],
        "cluster_heads": [int(v) for v in results["cluster_heads"]],
        "cluster_head_ids": head_history,
    }
    summary = {key: results[key] for key in golden.SUMMARY_KEYS}
    final_nodes = [_node_snapshot(node) for node in network.nodes]
    return {
        "protocol": protocol,
        "initial_nodes": initial_nodes,
        "per_round": per_round,
        "summary": summary,
        "final_nodes": final_nodes,
    }


def _expected_nodes(n_nodes: int, seed: int) -> List[Tuple[float, float]]:
    expected = np.random.RandomState(seed)
    return [(expected.uniform(0.0, 10.0), expected.uniform(0.0, 10.0)) for _ in range(n_nodes)]


def _motion_protocol_and_node() -> Tuple[LEACHM, Node]:
    protocol = LEACHM()
    node = Node(id=0, x=1.0, y=2.0, initial_energy=0.5, energy=0.5)
    protocol.previous_positions[0] = (1.0, 2.0)
    protocol.node_speeds[0] = 2.0
    return protocol, node


def _predicted_position(angle: float) -> Tuple[float, float]:
    return (
        1.0 + 2.0 * float(np.cos(angle)),
        2.0 + 2.0 * float(np.sin(angle)),
    )


class _RecordingRandomSource:
    """按调用顺序记录 shuffle/random/uniform 的鸭子类型随机源。"""

    def __init__(self, seed: int) -> None:
        self._inner = np.random.RandomState(seed)
        self.calls: List[str] = []

    def shuffle(self, x: Any) -> None:
        self.calls.append("shuffle")
        self._inner.shuffle(x)

    def random(self) -> float:
        self.calls.append("random")
        return float(self._inner.random())

    def uniform(self, low: float, high: float) -> float:
        self.calls.append("uniform")
        return float(self._inner.uniform(low, high))


def test_default_rng_adapter_delegates_to_global_np_random() -> None:
    network = Network(2, (0.0, 10.0, 0.0, 10.0), (5.0, 5.0))
    assert isinstance(network.rng, RandomSource)

    np.random.seed(321)
    expected = np.random.RandomState(321)
    assert network.rng.random() == expected.random()
    assert network.rng.uniform(-1.5, 2.5) == expected.uniform(-1.5, 2.5)

    values = [0, 1, 2, 3, 4]
    expected_values = list(values)
    expected.shuffle(expected_values)
    network.rng.shuffle(values)
    assert values == expected_values


def test_seed_none_consumes_global_without_seeding() -> None:
    np.random.seed(123)
    expected = np.random.RandomState(123)
    network = Network(3, (0.0, 10.0, 0.0, 10.0), (5.0, 5.0), seed=None)

    expected_coords = [(expected.uniform(0.0, 10.0), expected.uniform(0.0, 10.0)) for _ in range(3)]
    assert [(node.x, node.y) for node in network.nodes] == expected_coords
    assert _state_equal(np.random.get_state(), expected.get_state())


@pytest.mark.parametrize("seed", [42, 0])
def test_seed_seeds_global_random_state(seed: int) -> None:
    np.random.seed(999)
    network = Network(4, (0.0, 10.0, 0.0, 10.0), (5.0, 5.0), seed=seed)

    assert [(node.x, node.y) for node in network.nodes] == _expected_nodes(4, seed)
    expected = np.random.RandomState(seed)
    for _ in range(4):
        expected.uniform(0.0, 10.0)
        expected.uniform(0.0, 10.0)
    assert _state_equal(np.random.get_state(), expected.get_state())
    assert np.random.random() == expected.random()


@pytest.mark.parametrize("seed", [42, 0])
def test_seed_and_rng_are_mutually_exclusive(seed: int) -> None:
    np.random.seed(123)
    global_state_before = np.random.get_state()
    injected = np.random.RandomState(42)
    injected_state_before = injected.get_state()

    with pytest.raises(ValueError):
        Network(
            3,
            (0.0, 10.0, 0.0, 10.0),
            (5.0, 5.0),
            seed=seed,
            rng=injected,
        )

    assert _state_equal(np.random.get_state(), global_state_before)
    assert _state_equal(injected.get_state(), injected_state_before)


def test_injected_random_state_isolates_global_state() -> None:
    np.random.seed(777)
    global_state_before = np.random.get_state()
    injected = np.random.RandomState(42)
    expected = np.random.RandomState(42)
    network = Network(5, (0.0, 10.0, 0.0, 10.0), (5.0, 5.0), rng=injected)

    assert network.rng is injected
    assert [(node.x, node.y) for node in network.nodes] == _expected_nodes(5, 42)
    for _ in range(5):
        expected.uniform(0.0, 10.0)
        expected.uniform(0.0, 10.0)
    assert _state_equal(injected.get_state(), expected.get_state())
    assert _state_equal(np.random.get_state(), global_state_before)

    network.simulate_network(rounds=3, protocol_name="leach_m")
    assert network.rng is injected
    assert _state_equal(np.random.get_state(), global_state_before)


@pytest.mark.parametrize("protocol", golden.PROTOCOLS)
def test_injected_random_state_matches_seed_path(protocol: str) -> None:
    seed_snapshot = _collect_snapshot(protocol, seed=42)

    np.random.seed(777)
    global_state_before = np.random.get_state()
    injected = np.random.RandomState(42)
    injected_snapshot = _collect_snapshot(protocol, rng=injected)

    assert _state_equal(np.random.get_state(), global_state_before)
    mismatches = golden.compare_snapshots(seed_snapshot, injected_snapshot, tol=golden.FLOAT_TOL)
    assert not mismatches, f"注入随机源与 seed 路径不一致 ({protocol})：\n" + "\n".join(
        mismatches[:50]
    )


@pytest.mark.parametrize("protocol", golden.PROTOCOLS)
def test_independent_injected_random_state_reproduces_results(protocol: str) -> None:
    first = _collect_snapshot(
        protocol,
        rng=np.random.RandomState(42),
        n_nodes=20,
        rounds=5,
    )
    second = _collect_snapshot(
        protocol,
        rng=np.random.RandomState(42),
        n_nodes=20,
        rounds=5,
    )

    assert golden.compare_snapshots(first, second) == []


@pytest.mark.parametrize("protocol", ["leach", "leach_ee", "leach_m"])
def test_protocol_sampling_uses_injected_rng_in_order(protocol: str) -> None:
    np.random.seed(2024)
    global_state_before = np.random.get_state()
    recording = _RecordingRandomSource(42)
    network = Network(20, (0.0, 10.0, 0.0, 10.0), (5.0, 5.0), rng=recording)

    assert isinstance(recording, RandomSource)
    assert network.rng is recording
    assert recording.calls == ["uniform"] * 40
    assert _state_equal(np.random.get_state(), global_state_before)

    recording.calls.clear()
    network.simulate_round(protocol_name=protocol)

    if protocol == "leach_m":
        assert recording.calls[:40] == ["uniform"] * 40
        assert recording.calls[40] == "shuffle"
        assert recording.calls[41:]
        assert all(call == "random" for call in recording.calls[41:])
    else:
        assert recording.calls[0] == "shuffle"
        assert recording.calls[1:]
        assert all(call == "random" for call in recording.calls[1:])
    assert _state_equal(np.random.get_state(), global_state_before)


def test_reset_preserves_positions_rng_and_does_not_call_protocol_reset(monkeypatch) -> None:
    np.random.seed(7)
    network = Network(10, (0.0, 10.0, 0.0, 10.0), (5.0, 5.0))
    network.simulate_round(protocol_name="leach_m")
    rng_before = network.rng

    # 人为设置一个与初始坐标不同的位置，确保 reset 不是把坐标恢复到初始值。
    network.nodes[0].x = 123.0
    network.nodes[0].y = 456.0
    positions_before = [(node.x, node.y) for node in network.nodes]
    global_state_before = np.random.get_state()

    reset_calls: List[LEACHM] = []
    monkeypatch.setattr(LEACHM, "reset", lambda self: reset_calls.append(self))
    network.reset()

    assert [(node.x, node.y) for node in network.nodes] == positions_before
    assert _state_equal(np.random.get_state(), global_state_before)
    assert network.rng is rng_before
    assert reset_calls == []
    assert network.current_round == 0
    assert network.cluster_heads == []
    assert network.metrics_history == []
    assert network.base_station.cluster_heads_history == []
    assert all(node.energy == network.initial_energy for node in network.nodes)
    assert all(node.role is NodeRole.NORMAL for node in network.nodes)
    assert all(node.round_dead is None for node in network.nodes)
    assert all(node.energy_history == [network.initial_energy] for node in network.nodes)


def test_reset_does_not_reset_injected_rng() -> None:
    injected = np.random.RandomState(7)
    network = Network(10, (0.0, 10.0, 0.0, 10.0), (5.0, 5.0), rng=injected)
    network.simulate_round(protocol_name="leach_m")

    positions_before = [(node.x, node.y) for node in network.nodes]
    injected_state_before = injected.get_state()
    network.reset()

    assert [(node.x, node.y) for node in network.nodes] == positions_before
    assert _state_equal(injected.get_state(), injected_state_before)
    assert network.rng is injected


def test_steady_phase_does_not_consume_randomness() -> None:
    np.random.seed(11)
    network = Network(8, (0.0, 10.0, 0.0, 10.0), (5.0, 5.0))
    network.setup_phase("leach")

    global_state_before = np.random.get_state()
    network.steady_phase()
    assert _state_equal(np.random.get_state(), global_state_before)


def test_predict_next_position_defaults_to_global_rng() -> None:
    protocol, node = _motion_protocol_and_node()
    np.random.seed(123)
    expected = np.random.RandomState(123)
    angle = expected.uniform(0.0, 2 * np.pi)

    assert protocol.predict_next_position(node) == _predicted_position(angle)
    assert _state_equal(np.random.get_state(), expected.get_state())


def test_predict_next_position_explicit_none_uses_global_rng() -> None:
    protocol, node = _motion_protocol_and_node()
    np.random.seed(456)
    expected = np.random.RandomState(456)
    angle = expected.uniform(0.0, 2 * np.pi)

    assert protocol.predict_next_position(node, rng=None) == _predicted_position(angle)
    assert _state_equal(np.random.get_state(), expected.get_state())


def test_predict_next_position_uses_injected_rng_without_touching_global() -> None:
    protocol, node = _motion_protocol_and_node()
    np.random.seed(777)
    global_state_before = np.random.get_state()
    injected = np.random.RandomState(123)
    expected = np.random.RandomState(123)
    angle = expected.uniform(0.0, 2 * np.pi)

    assert protocol.predict_next_position(node, rng=injected) == _predicted_position(angle)
    assert _state_equal(np.random.get_state(), global_state_before)
    assert _state_equal(injected.get_state(), expected.get_state())


def test_predict_next_position_rng_is_keyword_only() -> None:
    protocol, node = _motion_protocol_and_node()
    parameter = inspect.signature(LEACHM.predict_next_position).parameters["rng"]
    assert parameter.kind is inspect.Parameter.KEYWORD_ONLY
    assert parameter.default is None

    with pytest.raises(TypeError):
        getattr(protocol, "predict_next_position")(node, np.random.RandomState(1))


def test_network_rng_parameter_is_keyword_only_optional() -> None:
    parameter = inspect.signature(Network.__init__).parameters["rng"]
    assert parameter.kind is inspect.Parameter.KEYWORD_ONLY
    assert parameter.default is None
