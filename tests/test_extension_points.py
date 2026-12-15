"""扩展点与 AI 适配验证（任务 #7，ADR §4.4、§5、§7.4）。

只用公开的注册/构造/注入接口证明扩展不需要改核心代码：
- 临时注册 fake protocol + 工厂注册 fake energy model + 注入 fake RandomSource；
- 用 ``LEACHProtocol`` 适配器包装现有 ``AIClusterSelector``，分别走临时别名
  和 ``protocol_resolver`` 两条接入路径；
- 默认仿真路径不导入 ``src.ai``，注册表默认仍没有 ``leach_ai``。

临时注册由 fixture 恢复；临时别名只用于本文件，不改变生产默认值。
"""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import pytest

from src.energy.models import EnergyModel, EnergyModelFactory
from src.leach import LEACHProtocol, LEACHRegistry
from src.models import ClusterHead, Network

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def isolated_extension_registries(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """测试里的协议/能量模型注册不污染同一进程中的其他用例。"""
    monkeypatch.setattr(LEACHRegistry, "_protocols", dict(LEACHRegistry._protocols))
    monkeypatch.setattr(EnergyModelFactory, "_models", dict(EnergyModelFactory._models))
    yield


class _DeterministicRandomSource:
    """完全不调用 numpy 全局 RNG 的测试随机源。"""

    def __init__(self, seed: int = 12345) -> None:
        self._state = seed
        self.uniform_calls: list[tuple[float, float]] = []
        self.shuffle_calls = 0
        self.random_calls = 0

    def shuffle(self, x: Any) -> None:
        self.shuffle_calls += 1
        x.reverse()

    def random(self) -> float:
        self.random_calls += 1
        return self._next_value()

    def uniform(self, low: float, high: float) -> float:
        self.uniform_calls.append((low, high))
        return low + (high - low) * self._next_value()

    def _next_value(self) -> float:
        self._state = (self._state * 1103515245 + 12345) % (2**31)
        return self._state / float(2**31)


class _RngAwareFakeProtocol(LEACHProtocol):
    """自定义协议只通过公开的 ``network.rng`` 取随机数。"""

    def __init__(self, p: float = 0.05) -> None:
        super().__init__(p=p)

    def select_cluster_heads(self, network: Network, **kwargs: Any) -> list[ClusterHead]:
        alive = list(network.alive_nodes)
        network.rng.shuffle(alive)
        network.rng.uniform(0.0, 1.0)
        network.rng.random()
        if not alive:
            return []
        node = alive[0]
        node.become_cluster_head(0)
        return [ClusterHead(node=node, cluster_id=0)]


class _DeterministicEnergyModel(EnergyModel):
    """注册到工厂的 fake 能量模型。"""

    def __init__(
        self,
        transmit_energy: float = 0.001,
        receive_energy: float = 0.0005,
        aggregation_energy: float = 0.0001,
    ) -> None:
        self._transmit_energy = transmit_energy
        self._receive_energy = receive_energy
        self._aggregation_energy = aggregation_energy
        self.transmit_calls = 0
        self.receive_calls = 0
        self.e_da_reads = 0

    def calc_transmit_energy(self, distance: float, message_size: int) -> float:
        self.transmit_calls += 1
        return self._transmit_energy

    def calc_receive_energy(self, message_size: int) -> float:
        self.receive_calls += 1
        return self._receive_energy

    def get_transmission_mode(self, distance: float) -> str:
        return "deterministic"

    @property
    def E_da(self) -> float:
        self.e_da_reads += 1
        return self._aggregation_energy


class _AIProtocolAdapter(LEACHProtocol):
    """把现有 ``AIClusterSelector`` 接到协议接口上的最小测试适配器。"""

    def __init__(self, selector: Any, p: float = 0.05) -> None:
        super().__init__(p=p)
        self.selector = selector
        self.select_kwargs: list[dict[str, Any]] = []

    def select_cluster_heads(self, network: Network, **kwargs: Any) -> list[ClusterHead]:
        self.select_kwargs.append(dict(kwargs))
        result: list[ClusterHead] = self.selector.select_cluster_heads(network, **kwargs)
        return result


def _make_sklearn_selector() -> Any:
    """构造现有 sklearn 选择器；缺少可选重依赖时按现有方式 skip。"""
    if importlib.util.find_spec("sklearn") is None:
        pytest.skip("当前解释器没有 scikit-learn，跳过 AI 适配器测试")
    from src.ai.sklearn_selector import SklearnClusterSelector

    return SklearnClusterSelector(estimator="rf", n_estimators=5)


def _run_python(code: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-c", code],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )


def _probe_result(result: subprocess.CompletedProcess[str]) -> Any:
    marker = "RESULT="
    lines = [line for line in result.stdout.splitlines() if line.startswith(marker)]
    assert lines, f"探针没有输出 {marker}，stdout={result.stdout!r} stderr={result.stderr!r}"
    return json.loads(lines[-1][len(marker) :])


def test_fake_protocol_factory_energy_and_custom_rng_compose(
    monkeypatch: pytest.MonkeyPatch, isolated_extension_registries: None
) -> None:
    """三条公开扩展点组合使用，且整个扩展路径不触碰 numpy 全局 RNG。"""

    def forbidden_random(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("扩展点注入路径不应调用 numpy 全局随机数")

    for name in ("seed", "uniform", "random", "shuffle"):
        monkeypatch.setattr(np.random, name, forbidden_random)

    EnergyModelFactory.register("test-fake-energy", _DeterministicEnergyModel)
    LEACHRegistry.register("test-fake-protocol", _RngAwareFakeProtocol)
    assert "leach_ai" not in LEACHRegistry.list_protocols()

    runs: list[tuple[dict[str, Any], list[tuple[float, float]]]] = []
    for _ in range(2):
        energy = EnergyModelFactory.create("test-fake-energy")
        assert isinstance(energy, _DeterministicEnergyModel)
        rng = _DeterministicRandomSource()
        network = Network(
            n_nodes=4,
            area=(0.0, 10.0, 0.0, 10.0),
            base_station_pos=(5.0, 5.0),
            energy_model=energy,
            rng=rng,
        )

        metrics = network.simulate_round("test-fake-protocol")

        assert network.rng is rng
        assert rng.shuffle_calls == 1
        assert rng.random_calls == 1
        assert len(rng.uniform_calls) == 2 * 4 + 1
        assert metrics.n_cluster_heads == 1
        assert energy.transmit_calls > 0
        assert energy.receive_calls > 0
        assert energy.e_da_reads > 0
        runs.append(
            (
                metrics.to_dict(),
                [(node.x, node.y) for node in network.alive_nodes],
            )
        )

    assert runs[0][0] == runs[1][0]
    assert runs[0][1] == runs[1][1]


def test_ai_adapter_uses_temporary_alias_through_default_resolver(
    isolated_extension_registries: None,
) -> None:
    """临时注册测试别名后，默认解析器可以构造并调用 AI 协议适配器。"""
    selector = _make_sklearn_selector()
    instances: list[_AIProtocolAdapter] = []

    class _RegisteredAIProtocol(_AIProtocolAdapter):
        def __init__(self, p: float = 0.05) -> None:
            super().__init__(selector, p=p)
            instances.append(self)

    assert "test-ai" not in LEACHRegistry.list_protocols()
    LEACHRegistry.register("test-ai", _RegisteredAIProtocol)
    assert "leach_ai" not in LEACHRegistry.list_protocols()

    network = Network(
        n_nodes=12,
        area=(0.0, 100.0, 0.0, 100.0),
        base_station_pos=(50.0, 50.0),
        rng=_DeterministicRandomSource(),
    )
    metrics = network.simulate_round("test-ai", n_clusters=3)

    assert len(instances) == 1
    adapter = instances[0]
    assert isinstance(adapter, LEACHProtocol)
    assert adapter.selector is selector
    assert adapter.select_kwargs == [{"n_clusters": 3}]
    assert metrics.n_cluster_heads == 3
    assert len(network.cluster_heads) == 3


def test_ai_adapter_uses_protocol_resolver_without_registration(
    isolated_extension_registries: None,
) -> None:
    """自定义解析器无需注册表即可接入 AI 适配器，不改变默认注册表。"""
    selector = _make_sklearn_selector()
    resolved_names: list[str] = []
    adapters: list[_AIProtocolAdapter] = []
    registered_before = set(LEACHRegistry.list_protocols())

    def resolver(name: str) -> _AIProtocolAdapter:
        resolved_names.append(name)
        adapter = _AIProtocolAdapter(selector)
        adapters.append(adapter)
        return adapter

    network = Network(
        n_nodes=12,
        area=(0.0, 100.0, 0.0, 100.0),
        base_station_pos=(50.0, 50.0),
        rng=_DeterministicRandomSource(),
        protocol_resolver=resolver,
    )
    metrics = network.simulate_round("unregistered-ai", n_clusters=2)

    assert resolved_names == ["unregistered-ai"]
    assert len(adapters) == 1
    assert adapters[0].selector is selector
    assert adapters[0].select_kwargs == [{"n_clusters": 2}]
    assert metrics.n_cluster_heads == 2
    assert set(LEACHRegistry.list_protocols()) == registered_before
    assert "leach_ai" not in LEACHRegistry.list_protocols()


def test_default_simulation_does_not_load_ai_package() -> None:
    """默认协议路径只走核心模块，不导入 src.ai，也不注册 leach_ai。"""
    probe = (
        "import json\n"
        "import sys\n"
        "from src.leach import LEACHRegistry\n"
        "from src.models import Network\n"
        "network = Network(5, (0, 10, 0, 10), (5, 5), seed=7)\n"
        "network.simulate_round('leach')\n"
        "loaded = sorted(\n"
        "    name for name in sys.modules\n"
        "    if name == 'src.ai' or name.startswith('src.ai.')\n"
        ")\n"
        "print('RESULT=' + json.dumps({\n"
        "    'ai_modules': loaded,\n"
        "    'leach_ai_registered': 'leach_ai' in LEACHRegistry.list_protocols(),\n"
        "}))\n"
    )
    result = _run_python(probe)
    assert result.returncode == 0, result.stderr
    assert _probe_result(result) == {
        "ai_modules": [],
        "leach_ai_registered": False,
    }
