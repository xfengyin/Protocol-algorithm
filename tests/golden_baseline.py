"""黄金基线采集与比对工具。

在 CI 中生成重构前 Protocol-algorithm 的数值基线快照（JSON），
供后续重构 PR 用同一工具重采并比对，保证行为等价。

用法：
    python -m tests.golden_baseline generate --out snapshot.json
    python -m tests.golden_baseline compare --golden a.json --snapshot b.json
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import scipy

from src.models.network import Network

PROTOCOLS = ["leach", "leach_c", "leach_ee", "leach_m"]
SEEDS = [42, 0]
N_NODES = 60
AREA: Tuple[float, float, float, float] = (0.0, 100.0, 0.0, 100.0)
BASE_STATION_POS: Tuple[float, float] = (50.0, 50.0)
INITIAL_ENERGY = 0.5
ROUNDS = 30
FLOAT_TOL = 1e-9

SUMMARY_KEYS = [
    "network_lifetime",
    "half_network_lifetime",
    "total_rounds_simulated",
    "final_energy",
    "first_dead_round",
    "half_dead_round",
]


def _git_head() -> str:
    """返回当前检出 commit（CI 里是源提交；取不到时返回 unknown）。"""
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        )
        return out.stdout.strip()
    except Exception:
        return "unknown"


def _node_snapshot(node: Any) -> Dict[str, Any]:
    """把节点序列化成可 JSON 的字典（坐标/能量/存活/角色/死亡轮次）。"""
    return {
        "id": int(node.id),
        "x": float(node.x),
        "y": float(node.y),
        "energy": float(node.energy),
        "alive": bool(node.is_alive),
        "role": node.role.value,
        "round_dead": node.round_dead,
    }


def collect_config(protocol: str, seed: int) -> Dict[str, Any]:
    """跑一个 (协议, seed) 组合，返回初始/逐轮/汇总/终局四段数据。"""
    network = Network(
        n_nodes=N_NODES,
        area=AREA,
        base_station_pos=BASE_STATION_POS,
        initial_energy=INITIAL_ENERGY,
        seed=seed,
    )
    initial_nodes = [_node_snapshot(n) for n in network.nodes]

    results = network.simulate_network(rounds=ROUNDS, protocol_name=protocol)

    head_history: List[List[int]] = []
    for ids in network.base_station.cluster_heads_history:
        head_history.append([int(cid) for cid in ids])

    per_round: Dict[str, Any] = {
        "rounds": [int(r) for r in results["rounds"]],
        "alive_nodes": [int(v) for v in results["alive_nodes"]],
        "dead_nodes": [int(v) for v in results["dead_nodes"]],
        "total_energy": [float(v) for v in results["total_energy"]],
        "cluster_heads": [int(v) for v in results["cluster_heads"]],
        "cluster_head_ids": head_history,
    }
    summary: Dict[str, Any] = {key: results[key] for key in SUMMARY_KEYS}
    final_nodes = [_node_snapshot(n) for n in network.nodes]

    return {
        "protocol": protocol,
        "seed": seed,
        "initial_nodes": initial_nodes,
        "per_round": per_round,
        "summary": summary,
        "final_nodes": final_nodes,
    }


def collect_all() -> Dict[str, Any]:
    """采集整个协议矩阵，附 source_commit 与运行环境版本。"""
    configs = [collect_config(protocol, seed) for protocol in PROTOCOLS for seed in SEEDS]
    return {
        "schema_version": 1,
        "source_commit": _git_head(),
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
        },
        "matrix": {
            "protocols": PROTOCOLS,
            "seeds": SEEDS,
            "n_nodes": N_NODES,
            "area": list(AREA),
            "base_station_pos": list(BASE_STATION_POS),
            "initial_energy": INITIAL_ENERGY,
            "rounds": ROUNDS,
        },
        "configs": configs,
    }


def _values_close(left: Any, right: Any, tol: float) -> bool:
    """逐值比较：整数/布尔精确，浮点用 isclose，其他按相等。"""
    if isinstance(left, bool) or isinstance(right, bool):
        return left is right
    if isinstance(left, int) and isinstance(right, int):
        return left == right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return math.isclose(float(left), float(right), rel_tol=tol, abs_tol=tol)
    if left is None or right is None:
        return left is right
    if isinstance(left, str) and isinstance(right, str):
        return left == right
    return bool(left == right)


def compare_snapshots(
    golden: Dict[str, Any], snapshot: Dict[str, Any], tol: float = FLOAT_TOL
) -> List[str]:
    """递归比对两份快照，返回差异路径列表；空列表 = 一致。"""
    mismatches: List[str] = []

    def walk(gold: Any, snap: Any, path: str) -> None:
        if isinstance(gold, dict) and isinstance(snap, dict):
            for key in sorted(set(gold) | set(snap)):
                child = f"{path}.{key}"
                if key not in gold:
                    mismatches.append(f"{child}: 缺失于 golden")
                elif key not in snap:
                    mismatches.append(f"{child}: 缺失于 snapshot")
                else:
                    walk(gold[key], snap[key], child)
        elif isinstance(gold, list) and isinstance(snap, list):
            if len(gold) != len(snap):
                mismatches.append(f"{path}: 长度 {len(gold)} != {len(snap)}")
            for i, (gold_item, snap_item) in enumerate(zip(gold, snap)):
                walk(gold_item, snap_item, f"{path}[{i}]")
        elif not _values_close(gold, snap, tol):
            mismatches.append(f"{path}: {gold!r} != {snap!r}")

    walk(golden, snapshot, "root")
    return mismatches


def main(argv: Optional[List[str]] = None) -> None:
    """命令行入口。"""
    parser = argparse.ArgumentParser(description="Protocol-algorithm 黄金基线工具")
    sub = parser.add_subparsers(dest="command", required=True)

    gen = sub.add_parser("generate", help="采集并写出基线快照 JSON")
    gen.add_argument("--out", required=True, help="输出 JSON 路径")

    cmp = sub.add_parser("compare", help="比对 golden 与 snapshot")
    cmp.add_argument("--golden", required=True, help="golden JSON 路径")
    cmp.add_argument("--snapshot", required=True, help="snapshot JSON 路径")
    cmp.add_argument("--tol", type=float, default=FLOAT_TOL, help="浮点容差")

    args = parser.parse_args(argv)

    if args.command == "generate":
        data = collect_all()
        Path(args.out).write_text(
            json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        print(f"基线快照已写出：{args.out}（{len(data['configs'])} 个配置）")
        return

    golden = json.loads(Path(args.golden).read_text(encoding="utf-8"))
    snapshot = json.loads(Path(args.snapshot).read_text(encoding="utf-8"))
    mismatches = compare_snapshots(golden, snapshot, tol=args.tol)
    if mismatches:
        print("基线不一致，共 %d 处差异：" % len(mismatches))
        print("\n".join(mismatches[:100]))
        raise SystemExit(1)
    print("基线一致：golden 与 snapshot 数值等价（容差 %.1e）" % args.tol)


if __name__ == "__main__":
    main()
