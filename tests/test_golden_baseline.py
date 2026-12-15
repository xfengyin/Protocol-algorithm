"""黄金基线测试：比对已提交基线 JSON，附负控（改一个值必红）。"""

import json
from pathlib import Path
from typing import Any, Dict

import pytest

from tests.golden_baseline import collect_all, compare_snapshots

GOLDEN_PATH = Path(__file__).with_name("golden") / "protocol_algorithm_baseline.json"

# source_commit / versions 是追溯元数据：commit 是每次 run 的 merge sha（必然变化），
# 版本是环境快照（升级依赖不应触发数值红）。比对只针对数值段 matrix+configs。
NUMERIC_KEYS = ("matrix", "configs")


def _numeric(data: Dict[str, Any]) -> Dict[str, Any]:
    return {key: data[key] for key in NUMERIC_KEYS if key in data}


def test_golden_baseline_matches_committed() -> None:
    """当前 src 重新采集的结果必须与已提交基线逐值一致。"""
    if not GOLDEN_PATH.exists():
        pytest.skip("golden 基线尚未提交：先跑 generate 流程取 artifact 并提交")
    golden = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))
    snapshot = collect_all()
    mismatches = compare_snapshots(_numeric(golden), _numeric(snapshot))
    assert not mismatches, "黄金基线不一致：\n" + "\n".join(mismatches[:50])


def test_compare_negative_control() -> None:
    """比对本身必须能红：篡改一个值（整数/浮点/列表）都要被检出。"""
    golden = {"a": 1, "b": [1.0, 2.0], "c": [10, 20]}
    assert compare_snapshots(golden, {"a": 1, "b": [1.0, 2.0], "c": [10, 20]}) == []
    assert compare_snapshots(golden, {"a": 2, "b": [1.0, 2.0], "c": [10, 20]}) != []
    assert compare_snapshots(golden, {"a": 1, "b": [1.0, 2.5], "c": [10, 20]}) != []
    assert compare_snapshots(golden, {"a": 1, "b": [1.0, 2.0], "c": [10, 21]}) != []
    assert compare_snapshots(golden, {"a": 1, "b": [1.0], "c": [10, 20]}) != []
    assert compare_snapshots(golden, {"a": 1, "b": [1.0, 2.0]}) != []
