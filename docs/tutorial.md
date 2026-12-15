# Protocol-algorithm 使用教程

> **WSN LEACH 协议仿真平台 - 完整教程**

## 目录

1. [项目概述](#1-项目概述)
2. [环境安装](#2-环境安装)
3. [快速入门](#3-快速入门)
4. [核心概念](#4-核心概念)
5. [使用场景](#5-使用场景)
6. [性能调优](#6-性能调优)
7. [常见问题](#7-常见问题)

---

## 1. 项目概述

### 1.1 项目简介

Protocol-algorithm 是一个面向无线传感器网络（WSN）的仿真与实验平台，专注于 LEACH 及其变体协议的仿真、分析与扩展验证。

### 1.2 核心特性

| 特性 | 说明 |
|------|------|
| 多协议支持 | LEACH, LEACH-C, LEACH-EE, LEACH-M |
| AI 增强 | 基于 ML 的簇头选择器（sklearn / PyTorch，可选依赖；默认未接入仿真） |
| 高性能 | NumPy 向量化 + KD-Tree 空间索引 |
| 并行仿真 | 多进程参数扫描与批量实验 |
| 可扩展 | 协议注册表 / `protocol_resolver`、能量模型工厂、RNG 注入 |
| 可观测 | 全链路指标采集 + 可视化图表 |

### 1.3 项目结构

```
protocol-algorithm/
├── src/                         # 源代码
│   ├── models/                  # 数据模型
│   │   ├── node.py              # 节点模型
│   │   ├── base_station.py      # 基站模型
│   │   ├── cluster_head.py      # 簇头模型
│   │   ├── network.py           # 网络核心引擎
│   │   └── rng.py               # RandomSource 协议与全局 RNG 适配器
│   ├── leach/                   # 协议实现
│   │   ├── base.py              # 协议基类
│   │   ├── classic.py           # 经典 LEACH
│   │   ├── leach_c.py           # LEACH-C
│   │   ├── leach_ee.py          # LEACH-EE
│   │   ├── leach_m.py           # LEACH-M
│   │   └── variants.py          # 协议注册表
│   ├── energy/                  # 能量模型
│   │   ├── models.py            # EnergyModel ABC、4 种能量模型与工厂
│   │   └── radio_model.py       # 兼容导出（指向同一个 FirstOrderRadioModel）
│   ├── ai/                      # AI 簇头选择
│   │   ├── selector.py          # AI 选择器基类
│   │   ├── sklearn_selector.py  # scikit-learn 实现
│   │   ├── pytorch_selector.py  # PyTorch 实现
│   │   ├── feature_engineering.py # 特征工程
│   │   └── trainer.py           # 训练器
│   ├── simulation/              # 仿真引擎
│   │   └── engine.py            # 并行仿真引擎
│   ├── visualization/           # 可视化
│   │   ├── metrics_plots.py     # 指标图表
│   │   └── comparison.py        # 对比图表
│   └── benchmark.py             # 串行 / 线程 / 进程基准
├── config/                      # 配置文件
│   ├── config.yaml              # 默认配置（注意 S-20）
│   └── leach_ai.yaml            # AI 配置（protocol: leach_ai 未注册）
├── examples/                    # 示例代码
├── tests/                       # 测试用例
├── docs/                        # 文档
├── cli.py                       # 命令行工具
├── main.py                      # 入口脚本
├── .github/workflows/ci.yml     # 当前 CI（GitHub Actions，5 个 job）
└── .gitea/workflows/ci.yml      # 历史 Gitea CI，已不再是验收依据
```

---

## 2. 环境安装

### 2.1 系统要求

- Python 3.11+（`pyproject.toml` 的 `requires-python = ">=3.11"`；`matplotlib>=3.11` 本身也要求 3.11+）
- 操作系统：Linux / macOS / Windows

### 2.2 创建虚拟环境

```bash
# 使用 venv
python -m venv venv
source venv/bin/activate  # Linux/macOS
# 或 venv\Scripts\activate  # Windows

# 或使用 conda
conda create -n leach python=3.11
conda activate leach
```

### 2.3 安装依赖

```bash
# 安装核心依赖
pip install -r requirements.txt

# 或使用 pyproject.toml
pip install -e .
```

### 2.4 验证安装

```bash
python -c "from src.models.network import Network; print('Installation OK')"
```

### 2.5 依赖说明

| 包 | 用途 | 声明状态 |
|----|------|----------|
| numpy | 数值计算与向量化 | 直接依赖 |
| pandas | 结果表处理 | 直接依赖（`src/` 中少量使用） |
| scipy | KD-Tree 空间索引（`src/models/network.py` 用 `scipy.spatial.cKDTree`） | 2026-10-15 起**已显式声明**（此前只靠 scikit-learn 传递带入） |
| matplotlib | 图表绘制 | 直接依赖 |
| ~~seaborn~~ | 统计可视化 | **2026-10-15 已从依赖清单删除**：零 import（`seaborn-v0_8-darkgrid` 是 matplotlib 自带的样式名，不需要 seaborn 包） |
| scikit-learn | ML 簇头选择 | 直接依赖 |
| torch | PyTorch 簇头选择 | `[ai]` extra，仅 `src/ai/pytorch_selector.py` 用；CI 装 CPU 轮子 |
| ~~lightgbm / shap~~ | AI 扩展 | **2026-10-15 已从依赖清单删除**：全仓零 import（`shap` 的命中全是 `.shape[..]`，`lightgbm` 只有一处校验字符串） |
| ~~tqdm~~ | 进度条 | **已删除**：零 import |
| ~~simpy~~ | 「事件驱动」 | **已删除**：零 import；仿真按轮执行，不是事件驱动，当前没有事件队列 |
| ~~jupyter / ipykernel~~ | Notebook | **已删除**：零 import；jupyter 一项就带约 80 个传递依赖，把 CI 安装阶段拖到 20 分钟量级 |
| pyyaml | 配置文件解析 | 直接依赖 |

---

## 3. 快速入门

### 3.1 最简仿真（5 行代码）

```python
from src.models.network import Network

network = Network(n_nodes=100, area=(0, 100, 0, 100), base_station_pos=(50, 50))
results = network.simulate_network(rounds=1000)

print(f"网络生命周期: {results['network_lifetime']} 轮")
print(f"半网络生命周期: {results['half_network_lifetime']} 轮")
```

### 3.2 完整仿真流程

```python
from src.models.network import Network
from src.energy.radio_model import FirstOrderRadioModel
from src.visualization.metrics_plots import MetricsPlotter

# 1. 创建能量模型
radio_model = FirstOrderRadioModel(
    E_elec=50e-9,
    epsilon_fs=10e-12,
    epsilon_mp=0.0013e-12,
    d_threshold=87.0,
    E_da=5e-9
)

# 2. 创建网络
network = Network(
    n_nodes=100,
    area=(0, 100, 0, 100),
    base_station_pos=(50, 50),
    energy_model=radio_model,
    initial_energy=0.5,
    seed=42
)

# 3. 运行仿真
results = network.simulate_network(
    rounds=5000,
    protocol_name='leach'
)

# 4. 查看结果
print(f"网络生命周期: {results['network_lifetime']} 轮")
print(f"仿真总轮数: {results['total_rounds_simulated']} 轮")
print(f"最终剩余能量: {results['final_energy']:.4f} J")

# 5. 生成图表
plotter = MetricsPlotter()
plotter.plot_all_metrics(results, output_dir='results/plots', show=False)
```

### 3.3 对比不同协议

```python
from src.simulation.engine import BatchSimulator

simulator = BatchSimulator()

comparison = simulator.compare_protocols(
    n_nodes=100,
    area=(0, 100, 0, 100),
    rounds=5000,
    protocols=['leach', 'leach-c', 'leach-ee', 'leach-m'],
    n_runs=5
)

print(f"最优协议: {comparison['summary']['best_protocol']}")
for proto, lifetime in comparison['summary']['lifetimes'].items():
    print(f"  {proto}: {lifetime:.0f} 轮")
# lifetimes 是每个协议「所有运行」的 network_lifetime 均值（n_runs 次取平均），
# best_protocol 就是 lifetimes 里最大的那个协议名。
# 2026-10-15 修：此前这两个值都是退化值（lifetimes 全为 0、best_protocol 恒等于列表第一个），
# 因为 _aggregate_results 里 aggregated["summary"] 初始化成 {} 之后从未被填充，
# 而这里读的正是 summary["network_lifetime"]。现在 summary 会被真实填充，
# 并由 tests/test_batch_simulator.py 断言「best_protocol 必须是较优的那个」。
# 注意 examples/compare_variants.py 不走这条路径，它用自己的 _compute_summary()。
```

### 3.4 使用命令行

```bash
# 运行经典 LEACH
python cli.py --rounds 5000 --nodes 100 --output results/leach/

# 指定协议：--protocol 的合法取值是 leach / leach_c / leach_ee / leach_m（下划线形式）
python cli.py --protocol leach_ee --rounds 5000 --nodes 100

# 不画图，只写 results.json
python cli.py --rounds 1000 --no-plot
```

> ⚠️ **已知限制**（第一阶段按行为等价保留，未修）：当前
> `python cli.py --config config/config.yaml` 会在仿真阶段失败（S-20：能量模型参数被
> PyYAML 1.1 读成字符串）；`--seed 0` 会被当成未提供；CLI 不读取 `simulation.seed`，
> 也不把 `leach.*` / `simulation.data_size` 传入仿真。
> 完整清单见 README 的「已知限制与二阶段」。
>
> ⚠️ 不要照抄 `python cli.py --config config/leach_ai.yaml`：该配置里的 `protocol: leach_ai`
> 没有注册进 `LEACHRegistry`，会抛 `Unknown protocol: leach_ai`。
> AI 簇头选择的可用入口是 `examples/run_ai_leach.py`（手动逐轮用模型选簇头）。

---

## 4. 核心概念

### 4.1 网络拓扑

```
         ┌──────────────────────────────────┐
         │         100m × 100m 区域          │
         │                                  │
         │    .  .    . .  .  .    . .      │
         │   .  . CH1 .  .  . CH2 .  .      │
         │  .  /  |  \ . .  / |  \ .  .     │
         │ .  /   |   \ .  /  |   \  .      │
         │ . N1   N2   N3 N4  N5   N6 .     │
         │                                  │
         │            BS (50, 50)           │
         │              *                   │
         └──────────────────────────────────┘
```

- **区域**：默认 100m × 100m 的正方形区域
- **节点**：随机均匀分布在区域内
- **基站**：固定在区域中心 (50, 50)

### 4.2 生命周期阶段

```
Round 0         Round 1         Round 2         ...
┌─────┐        ┌─────┐         ┌─────┐
│Setup│        │Setup│         │Setup│
│Steady│──────►│Steady│───────►│Steady│───────► ...
└─────┘        └─────┘         └─────┘

每轮包含:
  Setup  → 簇头选举 + 簇形成
  Steady → 数据传输 + 能量消耗
```

### 4.3 簇头轮换机制

LEACH 的核心思想是**公平轮换**簇头角色：

```
节点 1:  [普通] [普通] [普通] [CH*]  [普通] [普通] [普通] [CH*]
节点 2:  [CH*]  [普通] [普通] [普通] [普通] [普通] [CH*]  [普通]
节点 3:  [普通] [CH*]  [普通] [普通] [普通] [CH*]  [普通] [普通]
         └──── 1/p = 20 轮 ────┘

每 1/p 轮（默认 20 轮），每个节点恰好成为一次簇头
```

### 4.4 能量消耗模型

```
成员节点:
  发送数据 → E_tx(d, k) = E_elec × k + ε × k × dⁿ

簇头:
  接收数据 → ΣE_rx(k) = Σ(E_elec × k)
  数据聚合 → ΣE_da(k) = Σ(E_DA × k)
  发送到BS → E_tx(d_BS, k_total)
```

### 4.5 配置文件结构

```yaml
# config/config.yaml
network:
  n_nodes: 100          # 节点数量
  area: [0, 100, 0, 100] # 区域范围 (m)
  base_station_pos: [50, 50]
  initial_energy: 0.5   # 初始能量 (J)

energy_model:
  E_elec: 50e-9         # 电路能耗 (J/bit)
  epsilon_fs: 10e-12    # 自由空间系数
  epsilon_mp: 0.0013e-12 # 多径衰落系数
  d_threshold: 87.0     # 距离阈值 (m)
  E_da: 5e-9           # 数据聚合能耗 (J/bit)

simulation:
  rounds: 5000          # 最大轮数
  data_size: 4000       # 数据包大小 (bits)
  seed: 42              # 随机种子

protocol: leach         # 协议选择

leach:
  p: 0.05              # 簇头概率
```

> ⚠️ 上面的配置结构只用于说明字段；当前 CLI 只消费 `network`、`energy_model`、
> `simulation.rounds`、`protocol` 等部分键，`simulation.seed`、`leach.*`、
> `simulation.data_size` 没有传入仿真。并且 S-20 会让默认配置中的科学计数法参数
> 以字符串形式传给能量模型，直接用 `--config config/config.yaml` 跑仿真会 `TypeError`。
> 该问题留待二阶段 P2-03 修复（见 README「已知限制与二阶段」）。

---

## 5. 使用场景

### 5.1 场景 1：基准测试 - 经典 LEACH

```python
from src.models.network import Network

network = Network(n_nodes=100, area=(0, 100, 0, 100), base_station_pos=(50, 50), seed=42)
results = network.simulate_network(rounds=5000, protocol_name='leach')

print(f"网络生命周期: {results['network_lifetime']} 轮")
print(f"半网络生命周期: {results['half_network_lifetime']} 轮")
```

### 5.2 场景 2：能量均衡对比

```python
from src.models.network import Network

# 测试不同协议
protocols = ['leach', 'leach-c', 'leach-ee', 'leach-m']

for proto in protocols:
    network = Network(
        n_nodes=100,
        area=(0, 100, 0, 100),
        base_station_pos=(50, 50),
        seed=42
    )
    results = network.simulate_network(rounds=5000, protocol_name=proto)
    print(f"{proto:>10}: Lifetime={results['network_lifetime']}, "
          f"HalfLife={results['half_network_lifetime']}, "
          f"FinalEnergy={results['final_energy']:.4f}J")
```

### 5.3 场景 3：参数扫描实验

```python
from src.simulation.engine import ParallelSimulationEngine, SimulationConfig

engine = ParallelSimulationEngine(n_workers=4)

base_config = SimulationConfig(
    n_nodes=100,
    area=(0, 100, 0, 100),
    base_station_pos=(50, 50),
    initial_energy=0.5,
    rounds=5000,
    protocol_name='leach',
    seed=42
)

results = engine.run_parameter_sweep(
    base_config=base_config,
    param_grid={
        'n_nodes': [50, 100, 200],
        'initial_energy': [0.3, 0.5, 1.0],
    },
    n_runs=5
)

# 查看聚合结果
for params, data in results['by_params'].items():
    lt = data['network_lifetime']
    print(f"{params}: mean={lt['mean']:.0f}, std={lt['std']:.0f}")
```

### 5.4 场景 4：自定义协议

```python
from src.leach.base import LEACHProtocol
from src.leach.variants import LEACHRegistry
from src.models.network import Network
from src.models.cluster_head import ClusterHead

class MyLEACH(LEACHProtocol):
    def select_cluster_heads(self, network, **kwargs):
        # 自定义逻辑：选择距离基站最近的节点作为簇头
        alive = network.alive_nodes
        bs_pos = network.base_station.position
        n_clusters = max(1, int(len(alive) * self.p))

        # 按到基站距离排序
        sorted_nodes = sorted(alive, key=lambda n: n.distance_to(bs_pos))

        cluster_heads = []
        for i, node in enumerate(sorted_nodes[:n_clusters]):
            node.become_cluster_head(i)
            cluster_heads.append(ClusterHead(node=node, cluster_id=i))

        self.current_round += 1
        return cluster_heads

# 注册协议
LEACHRegistry.register('my_leach', MyLEACH)

# 使用自定义协议
network = Network(n_nodes=100, area=(0, 100, 0, 100), base_station_pos=(50, 50))
results = network.simulate_network(rounds=5000, protocol_name='my_leach')
```

### 5.5 场景 5：自定义能量模型

```python
from src.energy.models import EnergyModel, EnergyModelFactory

class CustomEnergyModel(EnergyModel):
    def __init__(self, E_elec=50e-9, E_da=5e-9):
        self.E_elec = E_elec
        self._E_da = E_da

    @property
    def E_da(self):
        return self._E_da

    def calc_transmit_energy(self, distance, message_size):
        # 自定义能耗公式
        return self.E_elec * message_size * (1 + distance / 100)

    def calc_receive_energy(self, message_size):
        return self.E_elec * message_size

    def get_transmission_mode(self, distance):
        return 'custom'

# 注册模型
EnergyModelFactory.register('custom', CustomEnergyModel)

# 使用自定义模型
radio = EnergyModelFactory.create('custom')
network = Network(
    n_nodes=100,
    area=(0, 100, 0, 100),
    base_station_pos=(50, 50),
    energy_model=radio
)
```

### 5.6 场景 6：AI 增强簇头选择

```python
import numpy as np
from src.ai.feature_engineering import AdvancedFeatureExtractor
from src.ai.trainer import AITrainer
from src.ai.sklearn_selector import SklearnClusterSelector
from src.leach.base import LEACHProtocol
from src.models.network import Network

def generate_training_data_19d(n_nodes=100, training_rounds=300, seed=42):
    """用与 select_cluster_heads 完全同源的特征构造训练集。"""
    network = Network(
        n_nodes=n_nodes,
        area=(0, 100, 0, 100),
        base_station_pos=(50, 50),
        initial_energy=0.5,
        seed=seed,
    )
    X_list, y_list = [], []
    for _ in range(training_rounds):
        # 每轮先用经典 LEACH 选出簇头；setup_phase 内部会 reset_nodes 并使空间索引失效
        cluster_heads = network.setup_phase('leach')
        alive = network.alive_nodes
        if not alive:
            break

        # 与 AIClusterSelector._extract_features 相同：19 维 + 逐批 zscore 归一化
        extractor = AdvancedFeatureExtractor(network)
        features = extractor.normalize_features(
            extractor.extract_batch(alive), method='zscore'
        )
        ch_ids = {ch.node.id for ch in cluster_heads}
        labels = np.array([1 if node.id in ch_ids else 0 for node in alive])

        X_list.append(features)
        y_list.append(labels)

        network.steady_phase()
        network.current_round += 1

    return np.vstack(X_list), np.concatenate(y_list)

# 1. 生成 19 维训练数据
X, y = generate_training_data_19d(n_nodes=100, training_rounds=300, seed=42)

# 2. 划分并训练
trainer = AITrainer(model_type='sklearn', n_estimators=100)
X_train, X_test, y_train, y_test = trainer.prepare_data(X, y, test_size=0.2, random_state=42)
trainer.train(X_train, y_train)

# 3. 评估模型（evaluate 返回 accuracy / precision / recall / f1）
metrics = trainer.evaluate(X_test, y_test)
print(f"Accuracy: {metrics['accuracy']:.3f}")
print(f"F1 Score: {metrics['f1']:.3f}")

# 4. 保存模型
trainer.save('models/ai_selector.pkl')

# 5. 用同一模型做推理
selector = SklearnClusterSelector(model_path='models/ai_selector.pkl')
selector.load()

# 6. 通过协议适配器接入仿真（默认不注册 leach_ai，核心也不导入 src.ai）
class AISelectorProtocol(LEACHProtocol):
    def __init__(self, selector, p=0.05):
        super().__init__(p=p)
        self.selector = selector

    def select_cluster_heads(self, network, **kwargs):
        return self.selector.select_cluster_heads(network, **kwargs)

# protocol_resolver 每轮都会调用，返回一个新的协议实例
network = Network(
    n_nodes=100,
    area=(0, 100, 0, 100),
    base_station_pos=(50, 50),
    seed=42,
    protocol_resolver=lambda name: AISelectorProtocol(selector),
)
results = network.simulate_network(rounds=100, protocol_name='ai_selector', n_clusters=5)
```

> `select_cluster_heads` 内部通过 `AdvancedFeatureExtractor` 提取 **19 维**特征，并对每个
> 批次做 zscore 归一化；所以训练集必须用同一提取器构造（上面的
> `generate_training_data_19d` 就是这样做）。如果沿用 `examples/run_ai_leach.py` 的 9 维
> `generate_training_data`，再把该模型交给适配器，会报
> `X has 19 features ... expecting 9 features`。
>
> 如果确实想用 9 维特征训练，推理时也要自己拼 9 维向量并调用 `selector.predict(X)`，
> 不要走 `select_cluster_heads`。
>
> `explain_prediction` 会按模型的实际宽度选特征，宽度既不是 7 也不是 19 时直接报错
> 说明原因，不会把一个宽度不对的向量丢给模型。

### 5.7 场景 7：生成可视化图表

```python
from src.models.network import Network
from src.visualization.metrics_plots import MetricsPlotter
from src.visualization.comparison import ComparisonPlotter

# 运行要对比的协议，得到 results 列表
protocol_names = ['leach', 'leach_c']
results_list = []
for name in protocol_names:
    network = Network(n_nodes=100, area=(0, 100, 0, 100), base_station_pos=(50, 50), seed=42)
    results_list.append(network.simulate_network(rounds=5000, protocol_name=name))

# 生成单个结果的指标图
plotter = MetricsPlotter()
plotter.plot_all_metrics(results_list[0], output_dir='results/plots', show=False)

# 生成多协议对比图；compare_protocols 接收 results 列表与协议名列表
comparison = ComparisonPlotter()
comparison.compare_protocols(
    results_list=results_list,
    protocol_names=protocol_names,
    save_path='results/comparison/comparison.png',
    show=False,
)

# 也可一次生成对比图 + Markdown 报告
# comparison.generate_comparison_report(results_list, protocol_names, 'results/comparison')
```

---

## 6. 性能调优

### 6.1 仿真速度优化

| 优化项 | 方法 | 效果 |
|--------|------|------|
| 向量化计算 | 使用 `steady_phase()`（默认） | 3-5x 加速 |
| 空间索引 | KD-Tree 邻居查询 | 2-3x 加速 |
| 随机种子 | 固定 seed 保证可重复 | 调试友好 |
| 并行仿真 | `ParallelSimulationEngine` | N 倍加速（N=CPU 核数） |

```python
# 使用向量化版本（默认）
network.steady_phase()  # 向量化，快速

# 原始版本（用于验证）
network.steady_phase_original()  # 逐节点计算，慢但易调试
```

### 6.2 内存优化

```python
# 减少能量历史记录
from src.models.network import Network, NetworkMetrics

class NetworkOptimized(Network):
    def _collect_metrics(self):
        # NetworkMetrics 的必填字段都要给出；这里只计算轻量的能量均值/标准差，
        # 不保留完整能量历史
        energies = [n.energy for n in self.alive_nodes]
        average_energy = sum(energies) / len(energies) if energies else 0.0
        energy_std = (
            (sum((e - average_energy) ** 2 for e in energies) / len(energies)) ** 0.5
            if energies
            else 0.0
        )
        return NetworkMetrics(
            round_number=self.current_round,
            alive_nodes=len(self.alive_nodes),
            dead_nodes=len(self.dead_nodes),
            n_cluster_heads=len(self.cluster_heads),
            total_energy=self.total_energy,
            average_energy=average_energy,
            energy_std=energy_std,
        )
```

### 6.3 参数调优建议

| 参数 | 推荐范围 | 影响 |
|------|----------|------|
| `p`（簇头概率） | 0.03 - 0.10 | 越小簇越大，簇头能耗越高 |
| `n_nodes` | 50 - 500 | 节点越多，仿真越慢 |
| `initial_energy` | 0.3 - 2.0 J | 影响网络生命周期 |
| `data_size` | 2000 - 8000 bits | 影响每轮能耗 |
| `rounds` | 1000 - 10000 | 影响仿真时间 |

### 6.4 协议选择指南

| 场景 | 推荐协议 | 理由 |
|------|----------|------|
| 基准对比 | LEACH | 标准参考 |
| 能量敏感 | LEACH-EE | 能量均衡最优 |
| 集中控制 | LEACH-C | 全局优化 |
| 移动节点 | LEACH-M | 移动性感知 |
| 学习型选择 | AI 选择器（需适配器/`protocol_resolver` 接入） | 默认未注册为协议 |

### 6.5 并行配置

```python
# 根据 CPU 核心数自动配置
engine = ParallelSimulationEngine()

# 手动指定
engine = ParallelSimulationEngine(n_workers=4, use_threads=False)

# 使用线程（适合 I/O 密集型）
engine = ParallelSimulationEngine(use_threads=True)
```

---

## 7. 常见问题

### 7.1 安装问题

**Q: `scipy` 安装失败怎么办？**

A: 使用预编译包：
```bash
pip install scipy --only-binary=all
```

**Q: 缺少 `matplotlib` 后端？**

A: 服务器环境使用非交互式后端：
```python
import matplotlib
matplotlib.use('Agg')  # 在 import pyplot 之前设置
```

### 7.2 仿真问题

**Q: 为什么网络生命周期很短？**

A: 可能原因：
1. `initial_energy` 设置过低（建议 ≥ 0.5 J）
2. 基站位置过远（增加 `d_threshold` 或移动基站）
3. `data_size` 过大（减少到 2000-4000 bits）
4. 节点数过多导致簇头频繁死亡

**Q: 簇头数量不稳定？**

A: 检查 `p` 参数。`p=0.05` 时，100 个节点期望簇头数为 5。随机性会导致波动，这是正常的。

**Q: 仿真速度太慢？**

A:
1. 确认使用的是 `steady_phase()` 而非 `steady_phase_original()`
2. 减少 `rounds` 或 `n_nodes`
3. 使用并行仿真引擎
4. 检查是否有大量 print 语句（I/O 是瓶颈）

### 7.3 协议问题

**Q: LEACH-C 和 LEACH 有什么区别？**

A: LEACH 是分布式随机选择，LEACH-C 由基站集中选择能量最高的节点。LEACH-C 通常有更长的网络生命周期，但需要全局信息。

**Q: LEACH-EE 的能量阈值怎么设置？**

A: `energy_threshold` 默认 0.3。设置过高会减少候选簇头数量，设置过低则失去能量感知效果。建议 0.2-0.4 范围内测试。

**Q: 如何添加自定义协议？**

A: 继承 `LEACHProtocol` 基类，实现 `select_cluster_heads` 方法，然后注册：
```python
from src.leach.base import LEACHProtocol
from src.leach.variants import LEACHRegistry

class MyProtocol(LEACHProtocol):
    def select_cluster_heads(self, network, **kwargs):
        # 实现簇头选择逻辑
        ...

LEACHRegistry.register('my_protocol', MyProtocol)
```

### 7.4 AI 问题

**Q: AI 模型训练数据从哪里来？**

A: 用传统 LEACH 仿真跑出「这一轮该选谁当簇头」的标注，再拿去训练。
真实实现是 `examples/run_ai_leach.py::generate_training_data`：
```python
from examples.run_ai_leach import generate_training_data
X, y = generate_training_data(n_nodes=100, training_rounds=500, seed=42)
```

注意：`generate_training_data` 产出的是 **9 维**特征（配合手动 `selector.predict(X)` 使用）；
若要走适配器 / `select_cluster_heads`，请按 §5.6 用 `AdvancedFeatureExtractor` 的 19 维特征训练。

**Q: sklearn 和 PyTorch 该选哪个？**

A:
- **sklearn**：快速训练，适合小数据集，推荐初学者
- **PyTorch**：适合大数据集，支持深度学习，需要 GPU 加速

### 7.5 可视化问题

**Q: 图表中文乱码？**

A: 设置中文字体：
```python
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False
```

**Q: 如何导出高清图片？**

A: 使用高 DPI 设置：
```python
plotter.plot_network_lifetime(results, save_path='plot.png', show=False)
# 默认 DPI=150，可在方法中调整
```

---

## 附录：快速参考卡片

```
╔═══════════════════════════════════════════════════════════╗
║                    快速参考                               ║
╠═══════════════════════════════════════════════════════════╣
║ 创建网络: Network(n_nodes=100, area=(0,100,0,100), ...)  ║
║ 运行仿真: network.simulate_network(rounds=5000)           ║
║ 协议切换: protocol_name='leach-c' / 'leach-ee' / 'leach-m'║
║ 可视化: MetricsPlotter().plot_all_metrics(results, dir)  ║
║ 并行: ParallelSimulationEngine().run_parameter_sweep()   ║
║ 自定义: LEACHRegistry.register('name', ProtocolClass)    ║
╚═══════════════════════════════════════════════════════════╝
```
