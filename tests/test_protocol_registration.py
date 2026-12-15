"""协议注册与解析扩展点测试（任务 #5，ADR §4.1、§4.2、§5、§7）。

钉住当前语义：默认注册表 8 别名、``create`` 转发构造参数、``get`` 每次新建、
E1 仍唯一；默认解析器每轮新建协议实例、协议 ``current_round`` 恒为 0，
``**kwargs`` 只转给 ``select_cluster_heads`` 而不进入协议构造。
"""

from __future__ import annotations

import ast
import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Iterator

import pytest

from src.leach import LEACHC, LEACHEE, LEACHM, ClassicLEACH, LEACHProtocol, LEACHRegistry
from src.models import ClusterHead, Network

REPO_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_ALIASES = {
    "leach": ClassicLEACH,
    "classic": ClassicLEACH,
    "leach-c": LEACHC,
    "leach_c": LEACHC,
    "leach-ee": LEACHEE,
    "leach_ee": LEACHEE,
    "leach-m": LEACHM,
    "leach_m": LEACHM,
}


@pytest.fixture
def isolated_registry(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setattr(LEACHRegistry, "_protocols", dict(LEACHRegistry._protocols))
    yield


class _ProbeProtocol(LEACHProtocol):
    instances: list["_ProbeProtocol"] = []

    def __init__(self, p: float = 0.05, marker: str = "default") -> None:
        super().__init__(p=p)
        self.marker = marker
        self.current_round_at_select: list[int] = []
        self.kwargs_seen: list[dict[str, Any]] = []
        _ProbeProtocol.instances.append(self)

    def select_cluster_heads(self, network: Any, **kwargs: Any) -> list[ClusterHead]:
        self.current_round_at_select.append(self.current_round)
        self.kwargs_seen.append(dict(kwargs))
        node = network.alive_nodes[0]
        node.become_cluster_head(0)
        return [ClusterHead(node=node, cluster_id=0)]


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


def test_default_registry_has_eight_aliases() -> None:
    probe = (
        "import json\n"
        "from src.leach import LEACHRegistry\n"
        "aliases = {name: LEACHRegistry._protocols[name].__name__\n"
        "           for name in LEACHRegistry.list_protocols()}\n"
        "first = LEACHRegistry.get('leach')\n"
        "second = LEACHRegistry.get('leach')\n"
        "error = None\n"
        "try:\n"
        "    LEACHRegistry.create('leach_ai')\n"
        "except ValueError as exc:\n"
        "    error = str(exc)\n"
        "print('RESULT=' + json.dumps({\n"
        "    'aliases': aliases,\n"
        "    'fresh_each_get': first is not second,\n"
        "    'error': error,\n"
        "}))\n"
    )
    result = _run_python(probe)
    assert result.returncode == 0, result.stderr
    data = _probe_result(result)

    assert data["aliases"] == {name: cls.__name__ for name, cls in DEFAULT_ALIASES.items()}
    assert data["fresh_each_get"] is True
    assert data["error"] is not None
    assert data["error"].startswith("Unknown protocol: leach_ai. Available: ")


def test_create_forwards_constructor_params_and_returns_new_instances(
    isolated_registry: None,
) -> None:
    _ProbeProtocol.instances.clear()
    LEACHRegistry.register("Probe-X", _ProbeProtocol)

    first = LEACHRegistry.create("PROBE-x", p=0.2, marker="first")
    second = LEACHRegistry.create("probe-x", p=0.3, marker="second")

    assert isinstance(first, _ProbeProtocol)
    assert isinstance(second, _ProbeProtocol)
    assert first is not second
    assert (first.p, first.marker) == (0.2, "first")
    assert (second.p, second.marker) == (0.3, "second")
    assert _ProbeProtocol.instances == [first, second]


def test_get_creates_new_instance_each_call(isolated_registry: None) -> None:
    _ProbeProtocol.instances.clear()
    LEACHRegistry.register("probe", _ProbeProtocol)
    first = LEACHRegistry.get("probe")
    second = LEACHRegistry.get("PROBE")
    assert isinstance(first, _ProbeProtocol)
    assert isinstance(second, _ProbeProtocol)
    assert first is not second
    assert first.p == 0.05
    assert _ProbeProtocol.instances == [first, second]


@pytest.mark.parametrize("method_name", ["create", "get"])
def test_unknown_protocol_raises_valueerror(isolated_registry: None, method_name: str) -> None:
    method = getattr(LEACHRegistry, method_name)
    with pytest.raises(ValueError) as exc_info:
        method("No-Such-Protocol")
    message = str(exc_info.value)
    assert message.startswith("Unknown protocol: No-Such-Protocol. Available: ")
    assert "leach" in message


def test_e1_is_still_the_only_models_to_leach_import() -> None:
    candidates: list[tuple[str, ast.AST, bool]] = []
    for path in sorted((REPO_ROOT / "src/models").rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        parents: dict[ast.AST, ast.AST] = {}
        for parent in ast.walk(tree):
            for child in ast.iter_child_nodes(parent):
                parents[child] = parent
        for node in ast.walk(tree):
            target = None
            if isinstance(node, ast.ImportFrom):
                module = node.module or ""
                if node.level >= 2 and module.split(".")[0] == "leach":
                    target = module
            elif isinstance(node, ast.Import):
                if any(alias.name.split(".")[:2] == ["src", "leach"] for alias in node.names):
                    target = "src.leach"
            if target is None:
                continue
            in_function = False
            current = parents.get(node)
            while current is not None:
                if isinstance(current, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    in_function = True
                    break
                current = parents.get(current)
            candidates.append((path.relative_to(REPO_ROOT).as_posix(), node, in_function))

    assert len(candidates) == 1, f"expected exactly one E1 import, found: {candidates!r}"
    file_name, node, in_function = candidates[0]
    assert file_name == "src/models/network.py"
    assert isinstance(node, ast.ImportFrom)
    assert node.module == "leach.variants"
    assert [alias.name for alias in node.names] == ["LEACHRegistry"]
    assert in_function is True


def test_default_resolver_creates_new_protocol_instance_each_round(
    isolated_registry: None,
) -> None:
    _ProbeProtocol.instances.clear()
    LEACHRegistry.register("probe", _ProbeProtocol)
    network = Network(4, (0, 10, 0, 10), (5, 5), seed=7)

    first_metrics = network.simulate_round("probe")
    second_metrics = network.simulate_round("probe")

    assert len(_ProbeProtocol.instances) == 2
    first, second = _ProbeProtocol.instances
    assert first is not second
    assert first.current_round_at_select == [0]
    assert second.current_round_at_select == [0]
    assert first.current_round == 0
    assert second.current_round == 0
    assert network.current_round == 2
    assert first_metrics.n_cluster_heads == 1
    assert second_metrics.n_cluster_heads == 1


def test_kwargs_go_to_select_cluster_heads_not_protocol_constructor(
    isolated_registry: None,
) -> None:
    _ProbeProtocol.instances.clear()
    LEACHRegistry.register("probe", _ProbeProtocol)
    network = Network(4, (0, 10, 0, 10), (5, 5), seed=7)

    network.simulate_round("probe", test_kwarg=42)

    assert len(_ProbeProtocol.instances) == 1
    protocol = _ProbeProtocol.instances[0]
    assert protocol.p == 0.05
    assert protocol.marker == "default"
    assert protocol.kwargs_seen == [{"test_kwarg": 42}]


def test_custom_resolver_is_called_once_per_round_and_without_caching() -> None:
    _ProbeProtocol.instances.clear()
    shared = _ProbeProtocol(p=0.2, marker="shared")
    calls: list[str] = []

    def resolver(name: str) -> _ProbeProtocol:
        calls.append(name)
        return shared

    network = Network(4, (0, 10, 0, 10), (5, 5), seed=7, protocol_resolver=resolver)
    network.simulate_round("first")
    network.simulate_round("second")

    assert calls == ["first", "second"]
    assert _ProbeProtocol.instances == [shared]
    assert shared.kwargs_seen == [{}, {}]


def test_custom_resolver_path_does_not_import_src_leach() -> None:
    probe = (
        "import json, sys\n"
        "from src.models.network import Network\n"
        "class _Protocol:\n"
        "    def select_cluster_heads(self, network, **kwargs):\n"
        "        return []\n"
        "def resolver(name):\n"
        "    return _Protocol()\n"
        "network = Network(3, (0, 10, 0, 10), (5, 5), seed=7,\n"
        "                  protocol_resolver=resolver)\n"
        "metrics = network.simulate_round('custom')\n"
        "loaded = sorted(name for name in sys.modules\n"
        "                if name == 'src.leach' or name.startswith('src.leach.'))\n"
        "print('RESULT=' + json.dumps({'leach': loaded, 'round': network.current_round,\n"
        "                             'cluster_heads': metrics.n_cluster_heads}))\n"
    )
    result = _run_python(probe)
    assert result.returncode == 0, result.stderr
    data = _probe_result(result)
    assert data["leach"] == []
    assert data["round"] == 1
    assert data["cluster_heads"] == 0


def test_default_resolver_propagates_unknown_protocol_error() -> None:
    network = Network(3, (0, 10, 0, 10), (5, 5), seed=7)
    with pytest.raises(ValueError, match="Unknown protocol: no_such_protocol"):
        network.setup_phase("no_such_protocol")


def test_custom_resolver_error_propagates_unwrapped() -> None:
    class _Boom(Exception):
        pass

    def resolver(name: str) -> _ProbeProtocol:
        raise _Boom(name)

    network = Network(3, (0, 10, 0, 10), (5, 5), seed=7, protocol_resolver=resolver)
    with pytest.raises(_Boom, match="missing"):
        network.setup_phase("missing")
