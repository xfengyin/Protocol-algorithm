"""EnergyModel 唯一契约测试（任务 #4，ADR §3、§7、§8）。

锁定：
- 整个 src 中名为 EnergyModel 的类定义恰好一个，位于 src/energy/models.py；
- src.models.network.EnergyModel 是指向同一个 ABC 的兼容别名（旧导入路径可用）；
- 工厂仍只接受 ABC 子类，未知模型抛 ValueError；
- Network 对 energy_model 不做运行时类型检查，结构化鸭子对象仍可用（S-14）。
"""

from __future__ import annotations

import ast
from abc import ABC
from pathlib import Path
from typing import Any

import pytest

from src.energy.models import EnergyModel as CanonicalEnergyModel
from src.models.network import EnergyModel as LegacyEnergyModel

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"


def _energy_model_class_defs() -> list[Path]:
    """返回 src 下所有名为 EnergyModel 的类定义所在文件（相对仓库根）。"""
    found: list[Path] = []
    for path in sorted(SRC_DIR.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef) and node.name == "EnergyModel":
                found.append(path.relative_to(REPO_ROOT))
    return found


class _DuckEnergyModel:
    """只实现 Network 实际调用的三个成员，不继承 EnergyModel。"""

    def __init__(self) -> None:
        self.transmit_calls = 0
        self.receive_calls = 0
        self.e_da_reads = 0

    def calc_transmit_energy(self, distance: float, message_size: int) -> float:
        self.transmit_calls += 1
        return 0.0

    def calc_receive_energy(self, message_size: int) -> float:
        self.receive_calls += 1
        return 0.0

    @property
    def E_da(self) -> float:
        self.e_da_reads += 1
        return 0.0


def test_only_one_energy_model_definition_in_src() -> None:
    assert _energy_model_class_defs() == [Path("src/energy/models.py")]


def test_legacy_and_canonical_energy_model_are_same_object() -> None:
    assert LegacyEnergyModel is CanonicalEnergyModel


def test_legacy_name_is_the_abc_not_an_instantiable_protocol() -> None:
    # ADR §3.2：旧名字原是可运行时 structural isinstance 的 Protocol，
    # 唯一化后语义收窄为 ABC 子类检查；抽象基类本身不可实例化。
    assert issubclass(LegacyEnergyModel, ABC)
    legacy_cls: Any = LegacyEnergyModel
    with pytest.raises(TypeError):
        legacy_cls()
    assert not isinstance(object(), LegacyEnergyModel)


def test_first_order_radio_model_identity_across_export_paths() -> None:
    from src.energy import models as energy_models
    from src.energy import radio_model

    assert energy_models.FirstOrderRadioModel is radio_model.FirstOrderRadioModel


def test_factory_still_rejects_non_abc_subclasses_and_unknown_models(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.energy.models import EnergyModelFactory

    monkeypatch.setattr(EnergyModelFactory, "_models", dict(EnergyModelFactory._models))

    with pytest.raises(ValueError, match="Unknown model: no_such_model"):
        EnergyModelFactory.create("no_such_model")

    class NotAModel:
        pass

    not_a_model: Any = NotAModel
    with pytest.raises(TypeError, match="must be subclass of EnergyModel"):
        EnergyModelFactory.register("not_a_model", not_a_model)
    assert "not_a_model" not in EnergyModelFactory.list_models()

    duck: Any = _DuckEnergyModel()
    with pytest.raises(TypeError, match="must be subclass of EnergyModel"):
        EnergyModelFactory.register("duck_model", type(duck))
    assert "duck_model" not in EnergyModelFactory.list_models()


def test_network_accepts_duck_typed_energy_model_without_runtime_check(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.leach import LEACHProtocol, LEACHRegistry
    from src.models.cluster_head import ClusterHead
    from src.models.network import Network

    class _OneClusterProtocol(LEACHProtocol):
        """确定性选出一个簇头，保证稳定阶段真正调用能量模型。"""

        def select_cluster_heads(self, network: Any, **kwargs: Any) -> list[Any]:
            node = network.alive_nodes[0]
            node.become_cluster_head(0)
            return [ClusterHead(node=node, cluster_id=0)]

    monkeypatch.setattr(LEACHRegistry, "_protocols", dict(LEACHRegistry._protocols))
    LEACHRegistry.register("duck_fake", _OneClusterProtocol)

    duck: Any = _DuckEnergyModel()
    assert not isinstance(duck, LegacyEnergyModel)

    network = Network(3, (0, 10, 0, 10), (5, 5), energy_model=duck, seed=7)
    assert network.energy_model is duck

    metrics = network.simulate_round("duck_fake")

    assert metrics.alive_nodes == 3
    assert metrics.n_cluster_heads == 1
    assert duck.transmit_calls > 0
    assert duck.receive_calls > 0
    assert duck.e_da_reads > 0
