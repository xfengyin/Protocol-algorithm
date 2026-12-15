"""模块边界与依赖方向测试（任务 #3，AC-3/ADR §2.4、§7.2、§11）。

这里只断言 HEAD 当前的边界事实：依赖白名单、models→leach 的 E1 例外、导入顺序、
重库隔离，以及可注入的 fake protocol / energy model。新的注入接口（如 RNG）归
后续任务（#4–#7），不在本文件提前写未来断言，也不使用 xfail。
"""

from __future__ import annotations

import ast
import json
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

import pytest

from src.energy.models import EnergyModel
from src.leach import LEACHProtocol, LEACHRegistry
from src.models import ClusterHead, Network

REPO_ROOT = Path(__file__).resolve().parents[1]

# ADR §2.2 的允许依赖表。src.models 对 src.leach 的唯一例外由 E1 单独校验。
ALLOWED_DEPENDENCIES: dict[str, frozenset[str]] = {
    "src": frozenset(),
    "src.energy": frozenset({"src.energy"}),
    "src.models": frozenset({"src.models", "src.energy"}),
    "src.leach": frozenset({"src.leach", "src.models", "src.energy"}),
    "src.simulation": frozenset({"src.simulation", "src.models", "src.energy", "src.leach"}),
    "src.ai": frozenset({"src.ai", "src.models", "src.energy"}),
    "src.visualization": frozenset(
        {"src.visualization", "src.models", "src.energy", "src.leach", "src.simulation"}
    ),
    "src.benchmark": frozenset({"src.models", "src.energy", "src.leach", "src.simulation"}),
}

CORE_MODULES = (
    "src.models.network",
    "src.leach.classic",
    "src.energy.radio_model",
    "src.simulation.engine",
)

E1_FILE = "src/models/network.py"
E1_TARGET_PACKAGE = "src.leach"
E1_SYMBOL = "LEACHRegistry"


@dataclass(frozen=True)
class ImportRecord:
    file: str
    module: str
    target: str
    names: tuple[str, ...]
    in_function: bool


def _module_name_for(path: Path) -> str:
    relative = path.relative_to(REPO_ROOT / "src")
    parts = list(relative.with_suffix("").parts)
    if parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(["src", *parts])


def _is_package_file(path: Path) -> bool:
    return path.name == "__init__.py"


def _package_of(module_name: str) -> str:
    parts = module_name.split(".")
    if len(parts) <= 1:
        return module_name
    return ".".join(parts[:2])


def _current_package(module_name: str, is_package: bool) -> str:
    if is_package:
        return module_name
    if "." not in module_name:
        return ""
    return module_name.rsplit(".", 1)[0]


def _resolve_relative(package: str, level: int, module: str | None) -> str:
    parts = package.split(".") if package else []
    keep = len(parts) - (level - 1)
    if keep < 0:
        return ""
    resolved = parts[:keep]
    if module:
        resolved += module.split(".")
    return ".".join(resolved)


def _has_function_ancestor(node: ast.AST, parents: dict[ast.AST, ast.AST]) -> bool:
    current = parents.get(node)
    while current is not None:
        if isinstance(current, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            return True
        current = parents.get(current)
    return False


def _scan_tree(
    tree: ast.AST, file: str, module_name: str, is_package: bool = False
) -> list[ImportRecord]:
    """扫描一棵 AST 中的全部 Import/ImportFrom，包括 TYPE_CHECKING 与函数内导入。"""
    package = _current_package(module_name, is_package)
    parents: dict[ast.AST, ast.AST] = {}
    for parent in ast.walk(tree):
        for child in ast.iter_child_nodes(parent):
            parents[child] = parent

    records: list[ImportRecord] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            names = tuple(alias.name for alias in node.names)
            in_function = _has_function_ancestor(node, parents)
            if node.level > 0:
                base = _resolve_relative(package, node.level, node.module)
                if node.module is None:
                    targets = [f"{base}.{name}" if base else name for name in names]
                else:
                    targets = [base]
            else:
                absolute = node.module or ""
                if absolute == "src" or absolute.startswith("src."):
                    targets = [absolute]
                else:
                    continue
            for target in targets:
                if not target:
                    continue
                if target == "src" or target.startswith("src."):
                    records.append(
                        ImportRecord(
                            file=file,
                            module=module_name,
                            target=target,
                            names=names,
                            in_function=in_function,
                        )
                    )
        elif isinstance(node, ast.Import):
            in_function = _has_function_ancestor(node, parents)
            for alias in node.names:
                target = alias.name
                if target == "src" or target.startswith("src."):
                    records.append(
                        ImportRecord(
                            file=file,
                            module=module_name,
                            target=target,
                            names=("<import>",),
                            in_function=in_function,
                        )
                    )
    return records


def _scan_source(
    source: str, file: str, module_name: str, is_package: bool = False
) -> list[ImportRecord]:
    return _scan_tree(ast.parse(source), file, module_name, is_package)


def _scan_repository() -> list[ImportRecord]:
    records: list[ImportRecord] = []
    for path in sorted((REPO_ROOT / "src").rglob("*.py")):
        source = path.read_text(encoding="utf-8")
        records.extend(
            _scan_tree(
                ast.parse(source, filename=str(path)),
                path.relative_to(REPO_ROOT).as_posix(),
                _module_name_for(path),
                _is_package_file(path),
            )
        )
    return records


def _is_e1_import(record: ImportRecord) -> bool:
    return (
        record.file == E1_FILE
        and _package_of(record.target) == E1_TARGET_PACKAGE
        and record.names == (E1_SYMBOL,)
        and record.in_function
    )


def _dependency_violations(records: list[ImportRecord]) -> list[str]:
    violations: list[str] = []
    for record in records:
        source = _package_of(record.module)
        target = _package_of(record.target)
        allowed = ALLOWED_DEPENDENCIES.get(source)
        if allowed is None:
            violations.append(
                f"{record.file}: source package {source!r} is not in the dependency table"
            )
            continue
        if target in allowed:
            continue
        if source == "src.models" and target == "src.leach" and _is_e1_import(record):
            continue
        violations.append(
            f"{record.file}: forbidden dependency {source} -> {target}"
            f" ({', '.join(record.names)})"
        )
    return violations


def _e1_violations(records: list[ImportRecord]) -> list[str]:
    candidates = [
        record
        for record in records
        if _package_of(record.module) == "src.models" and _package_of(record.target) == "src.leach"
    ]
    violations: list[str] = []
    if len(candidates) != 1:
        violations.append(
            f"expected exactly one models->leach import (E1), found {len(candidates)}: "
            f"{candidates!r}"
        )
    for record in candidates:
        if not _is_e1_import(record):
            violations.append(
                f"E1 must be {E1_FILE} function-scoped import of {E1_SYMBOL}, found "
                f"{record.file} names={record.names} in_function={record.in_function}"
            )
    return violations


# --- 静态依赖方向 -------------------------------------------------------------------------


def test_all_src_packages_are_in_dependency_table() -> None:
    packages = {_package_of(_module_name_for(path)) for path in (REPO_ROOT / "src").rglob("*.py")}
    assert packages <= set(ALLOWED_DEPENDENCIES)


def test_src_dependency_graph_has_no_forbidden_edges() -> None:
    records = _scan_repository()
    assert records, "扫描没有发现任何 src 内部导入，静态检测器可能失效"
    assert _dependency_violations(records) == []


def test_benchmark_is_not_imported_by_src_packages() -> None:
    records = _scan_repository()
    offenders = sorted(
        {
            record.file
            for record in records
            if _package_of(record.target) == "src.benchmark" and record.file != "src/benchmark.py"
        }
    )
    assert offenders == []


def test_models_to_leach_is_exactly_e1() -> None:
    assert _e1_violations(_scan_repository()) == []


def test_static_scanner_detects_models_to_leach_at_module_scope() -> None:
    records = _scan_source(
        "from ..leach.variants import LEACHRegistry\n",
        "src/models/network.py",
        "src.models.network",
    )
    assert _e1_violations(records), "模块级 models->leach 必须被判为 E1 违规"
    assert _dependency_violations(records), "模块级 models->leach 必须被判为禁止边"


def test_static_scanner_detects_e1_in_wrong_file_or_wrong_symbol() -> None:
    wrong_file = _scan_source(
        "def setup():\n    from ..leach.variants import LEACHRegistry\n",
        "src/models/other.py",
        "src.models.other",
    )
    assert _e1_violations(wrong_file)
    assert _dependency_violations(wrong_file)

    wrong_symbol = _scan_source(
        "def setup():\n    from ..leach.variants import LEACHM\n",
        "src/models/network.py",
        "src.models.network",
    )
    assert _e1_violations(wrong_symbol)
    assert _dependency_violations(wrong_symbol)


def test_static_scanner_detects_second_e1_import() -> None:
    records = _scan_source(
        "def setup():\n"
        "    from ..leach.variants import LEACHRegistry\n"
        "    from ..leach.variants import LEACHRegistry\n",
        "src/models/network.py",
        "src.models.network",
    )
    assert _e1_violations(records), "第二次 models->leach 导入必须让 E1 检查变红"


def test_static_scanner_detects_module_import_of_leach() -> None:
    records = _scan_source(
        "def setup():\n    import src.leach.variants\n",
        "src/models/network.py",
        "src.models.network",
    )
    assert _e1_violations(records)
    assert _dependency_violations(records)


def test_static_scanner_detects_energy_importing_models() -> None:
    records = _scan_source(
        "from typing import TYPE_CHECKING\n"
        "if TYPE_CHECKING:\n"
        "    from ..models.network import Network\n",
        "src/energy/models.py",
        "src.energy.models",
    )
    assert _dependency_violations(records), "src.energy 禁止依赖 models，含 TYPE_CHECKING"


def test_static_scanner_detects_simulation_importing_ai() -> None:
    records = _scan_source(
        "from ..ai.selector import AIClusterSelector\n",
        "src/simulation/engine.py",
        "src.simulation.engine",
    )
    assert _dependency_violations(records)


def test_static_scanner_detects_models_importing_benchmark() -> None:
    records = _scan_source(
        "from ..benchmark import format_table\n",
        "src/models/network.py",
        "src.models.network",
    )
    assert _dependency_violations(records)


def test_static_scanner_resolves_relative_imports() -> None:
    records = _scan_source(
        "from ..models.network import Network\n",
        "src/simulation/engine.py",
        "src.simulation.engine",
    )
    assert records
    assert records[0].target == "src.models.network"
    assert records[0].module == "src.simulation.engine"
    assert not records[0].in_function


# --- 全新解释器导入行为 -------------------------------------------------------------------


def _run_python(code: str, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-c", code, *args],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )


def _json_probe_result(result: subprocess.CompletedProcess[str]) -> Any:
    marker = "RESULT="
    lines = [line for line in result.stdout.splitlines() if line.startswith(marker)]
    assert lines, f"探针没有输出 {marker}，stdout={result.stdout!r} stderr={result.stderr!r}"
    return json.loads(lines[-1][len(marker) :])


@pytest.mark.parametrize(
    "order",
    [
        ("src.leach.classic", "src.models.network"),
        ("src.models.network", "src.leach.classic"),
    ],
)
def test_import_order_has_no_importerror(order: tuple[str, str]) -> None:
    probe = (
        "import sys\n"
        "for name in sys.argv[1:]:\n"
        "    __import__(name)\n"
        "print('RESULT=' + 'ok')\n"
    )
    result = _run_python(probe, *order)
    assert result.returncode == 0, f"导入顺序 {order} 失败：{result.stderr}"


def test_importing_src_energy_does_not_load_other_src_packages() -> None:
    probe = (
        "import json, sys\n"
        "import src.energy\n"
        "blocked = ('src.models', 'src.leach', 'src.ai', "
        "'src.simulation', 'src.visualization')\n"
        "leaked = sorted(\n"
        "    name for name in sys.modules\n"
        "    if any(name == p or name.startswith(p + '.') for p in blocked)\n"
        ")\n"
        "print('RESULT=' + json.dumps(leaked))\n"
    )
    result = _run_python(probe)
    assert result.returncode == 0, result.stderr
    assert _json_probe_result(result) == []


_HEAVY_PROBE = (
    "import json, sys\n"
    "module_name = sys.argv[1]\n"
    "__import__(module_name)\n"
    "heavy = sorted(\n"
    "    name for name in sys.modules\n"
    "    if name.split('.', 1)[0] in {'matplotlib', 'torch', 'sklearn'}\n"
    ")\n"
    "print('RESULT=' + json.dumps(heavy))\n"
)


@pytest.mark.parametrize("module_name", CORE_MODULES)
def test_core_modules_do_not_import_heavy_optional_libs(module_name: str) -> None:
    result = _run_python(_HEAVY_PROBE, module_name)
    assert result.returncode == 0, result.stderr
    assert _json_probe_result(result) == [], f"{module_name} 拉入了重库"


def test_heavy_import_negative_control_reports_matplotlib() -> None:
    result = _run_python(_HEAVY_PROBE, "src.visualization.comparison")
    assert result.returncode == 0, result.stderr
    leaked = _json_probe_result(result)
    assert any(
        name == "matplotlib" or name.startswith("matplotlib.") for name in leaked
    ), f"负控导入 src.visualization.comparison 未报告 matplotlib：{leaked}"


def test_fresh_process_default_registry_has_eight_aliases_and_rejects_unknown() -> None:
    probe = (
        "import json\n"
        "from src.leach import LEACHRegistry\n"
        "aliases = {\n"
        "    name: type(LEACHRegistry.get(name)).__name__\n"
        "    for name in LEACHRegistry.list_protocols()\n"
        "}\n"
        "first = LEACHRegistry.get('leach')\n"
        "second = LEACHRegistry.get('leach')\n"
        "try:\n"
        "    LEACHRegistry.get('leach_ai')\n"
        "except ValueError as exc:\n"
        "    error = str(exc)\n"
        "else:\n"
        "    error = None\n"
        "print('RESULT=' + json.dumps({\n"
        "    'aliases': aliases,\n"
        "    'fresh_each_get': first is not second,\n"
        "    'error': error,\n"
        "}))\n"
    )
    result = _run_python(probe)
    assert result.returncode == 0, result.stderr
    data = _json_probe_result(result)
    assert set(data["aliases"]) == {
        "leach",
        "classic",
        "leach-c",
        "leach_c",
        "leach-ee",
        "leach_ee",
        "leach-m",
        "leach_m",
    }
    assert data["aliases"]["leach"] == "ClassicLEACH"
    assert data["aliases"]["leach_c"] == "LEACHC"
    assert data["aliases"]["leach_ee"] == "LEACHEE"
    assert data["aliases"]["leach_m"] == "LEACHM"
    assert data["fresh_each_get"] is True
    assert data["error"] is not None
    assert data["error"].startswith("Unknown protocol: leach_ai. Available: ")


# --- 可注入性（当前核心已经支持的 registry / energy_model 注入口） ----------------------------


@pytest.fixture
def isolated_registries(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setattr(LEACHRegistry, "_protocols", dict(LEACHRegistry._protocols))
    yield


class _FakeProtocol(LEACHProtocol):
    def select_cluster_heads(self, network: Any, **kwargs: Any) -> list[Any]:
        node = network.alive_nodes[0]
        node.become_cluster_head(0)
        return [ClusterHead(node=node, cluster_id=0)]


class _RecordingEnergyModel(EnergyModel):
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

    def get_transmission_mode(self, distance: float) -> str:
        return "test"

    @property
    def E_da(self) -> float:
        self.e_da_reads += 1
        return 0.0


def test_fake_protocol_and_energy_model_can_be_injected(
    isolated_registries: None,
) -> None:
    LEACHRegistry.register("fake", _FakeProtocol)
    energy_model = _RecordingEnergyModel()
    network = Network(3, (0, 10, 0, 10), (5, 5), energy_model=energy_model, seed=7)

    metrics = network.simulate_round("fake")

    assert metrics.alive_nodes == 3
    assert metrics.n_cluster_heads == 1
    assert energy_model.transmit_calls > 0
    assert energy_model.receive_calls > 0
    assert energy_model.e_da_reads > 0
    assert network.total_energy == pytest.approx(3 * 0.5)
