> ⚠️ **归档记录 / Archived (2026-11-13)**
> 前身 `xfengyin/LEACH` 在 GitHub 上已归档（原说明中写作 `admin/LEACH`）；原归档说明称本仓将由 Go 版 `admin/protocol-algorithm-go` 接替。
> 该 Go 仓库目前在 GitHub 与 Gitea 上均无法找到，因此不再提供链接。
> 本仓的 GitHub 仓库为 `xfengyin/Protocol-algorithm`，是当前的唯一真相源。

> **当前状态（2026-12）**：用户决定继续维护本仓并推进重构。第一阶段是**行为等价重构**
> （测试与契约固化、CI 迁移、能量模型统一、协议注册解耦、RNG 注入、扩展点验证与文档对齐，见 CHANGELOG），本轮未发版、未打新 tag，包版本号仍为 `1.0.0`。
> 上面的归档记录仅作历史保留；当前维护状态以本段为准。

# Protocol-algorithm - LEACH 协议仿真与扩展实验平台

无线传感器网络（WSN）中 LEACH 及其变体协议的仿真、分析与扩展实验平台。

## 功能特性

- **多 LEACH 变体**：经典 LEACH、LEACH-C、LEACH-EE、LEACH-M
- **能量模型**：默认 `FirstOrderRadioModel`；`Mica2Model` / `RssiBasedModel` /
  `AdaptiveEnergyModel` 通过 `EnergyModelFactory` 注册，统一契约是 `src/energy/models.py`
  的 `EnergyModel` ABC
- **AI 簇头选择器**：sklearn / PyTorch 选择器（PyTorch 为可选依赖）；默认未接入仿真，
  需通过 `LEACHProtocol` 适配器或 `protocol_resolver` 接入
- **轮式仿真**：每轮依次执行 setup / steady 阶段；不是事件驱动，没有事件队列
- **并行实验**：多参数组并行 + 自动汇总
- **静态可视化**：生命周期 / 能耗 / 簇分布 / 多协议对比图（matplotlib，无动画）
- **配置与 CLI**：`config/*.yaml` 提供参数，但 CLI 只消费其中一部分键（见「已知限制与二阶段」）

## 项目架构可视化

> 以下图片生成于早期版本，仅作历史参考；若与当前代码不一致，以正文与源码为准。

### 架构组织图

![项目架构图](docs/diagrams/architecture.jpg)

### 功能思维导图

![功能思维导图](docs/diagrams/mindmap.jpg)

### 仿真流程图

![仿真流程图](docs/diagrams/flowchart.jpg)

### 项目质量雷达图

![质量雷达图](docs/diagrams/radar.jpg)

### 技术栈构成

![技术栈饼图](docs/diagrams/techstack.jpg)

## 安装

```bash
pip install -e ".[all]"  # 全部依赖（= 基础依赖 + torch + 测试工具）
pip install -e ".[ai]"   # 只加 AI 依赖（torch）
pip install -e ".[dev]"  # 只加开发工具（pytest / black / isort / mypy）
```

> 依赖清单只保留有真实 import 使用者的包（`requirements.txt` 顶部写了判据与删除记录）。
> `jupyter` / `ipykernel` / `tqdm` / `simpy` / `shap` / `seaborn` / `lightgbm` 于 2026-10-15 删除，
> 原先的 `.[simulation]` extra 也一并删除（它唯一的成员就是没被 import 的 `simpy`）。
> 图形/并行仿真所需的库都在基础依赖里（numpy / pandas / matplotlib / scipy）；
> 当前没有动画，`matplotlib.animation` 不再使用。

## 快速开始

```python
from src.models.network import Network
from src.energy.radio_model import FirstOrderRadioModel

# 初始化能量模型
energy_model = FirstOrderRadioModel()

# 创建网络
network = Network(
    n_nodes=100,
    area=(0, 100, 0, 100),
    base_station_pos=(50, 50),
    energy_model=energy_model
)

# 运行仿真：协议实现按 protocol_name 从 LEACHRegistry 取（"leach" -> ClassicLEACH(p=0.05)），
# 不需要先造一个协议实例；要换簇头概率就改注册表里的实现，见 examples/advanced_usage.py
results = network.simulate_network(rounds=5000, protocol_name="leach")

# 查看结果
print(f"网络生命周期: {results['network_lifetime']} 轮")
print(f"最终剩余能量: {results['final_energy']:.4f} J")
# 注意 results['total_energy'] 是「每轮」剩余能量的列表，不是标量：末轮总能量 = final_energy
print(f"逐轮记录条数: {len(results['total_energy'])}")
```

## 命令行使用

```bash
# 最小示例：main.py 不接收任何命令行参数（100 节点 / 1000 轮 / 种子 42，硬编码在文件里）
python main.py

# 完整命令行接口在 cli.py：--config --output --protocol --rounds --nodes --seed --no-plot
python cli.py --protocol leach_ee --rounds 5000 --nodes 100   # 协议名用下划线形式
python cli.py --rounds 1000 --no-plot                        # 不画图，只存 results.json

# 注意：`python cli.py --config config/config.yaml` 当前会在仿真阶段失败
# （S-20：能量模型参数被 PyYAML 1.1 读成字符串），详见「已知限制与二阶段」；
# 该问题在第一阶段按行为等价保留，未修复。
# 另：`--seed 0` 会被当成未提供，CLI 也不读取 `simulation.seed`（见已知限制）。

# 注意 config/leach_ai.yaml 里的 protocol: leach_ai 目前没有注册进 LEACHRegistry，
# `python cli.py --config config/leach_ai.yaml` 会报 Unknown protocol（可用
# python -c "from src.leach.variants import LEACHRegistry; print(LEACHRegistry.list_protocols())"
# 查看已注册的协议名）。AI 簇头选择的可用入口是 examples/run_ai_leach.py。

# 对比实验
python examples/compare_variants.py --output results/comparison/
```

## 示例脚本

`examples/` 下的每个脚本都可以直接 `python examples/<name>.py` 运行（脚本自己把项目根加进 `sys.path`）：

| 脚本 | 行数 | 演示内容 |
|------|------|----------|
| `run_classic_leach.py` | 177 | 最小可用路径：建网 -> 跑经典 LEACH -> 画指标图 -> 存结果，适合第一次上手 |
| `run_ai_leach.py` | 369 | 用经典 LEACH 生成训练集 -> 训练 sklearn 选择器 -> 手动逐轮用模型选簇头，并与经典 LEACH 对比（不依赖注册表里存在 AI 协议） |
| `compare_variants.py` | 387 | 四种变体（LEACH / C / EE / M）多次重复实验 -> 汇总统计、排名、对比图表 |
| `reproduce.py` | 488 | 复现 Heinzelman 2000 论文：生命周期曲线、能量消耗趋势、簇头概率 p 参数扫描 + Markdown 报告 |
| `advanced_usage.py` | 608 | 高级用法：并行仿真、参数扫描、自定义协议注册、批量实验、能量模型调参 |

`examples/` 与 `main.py` / `cli.py` 都在 CI 的 lint（black / isort / flake8）与 mypy 范围内。

## 项目结构

```
Protocol-algorithm/
├── src/
│   ├── leach/          # LEACH 协议变体（classic / c / ee / m + 注册表 LEACHRegistry）
│   ├── models/         # 数据模型（node / cluster_head / base_station / network / rng）
│   ├── energy/         # 能量模型（含 radio_model.py 兼容层）
│   ├── ai/             # AI 簇头选择（选择器基类 + sklearn / PyTorch 实现 + trainer）
│   ├── simulation/     # 仿真引擎（并行 / 批量 / 参数扫描）
│   ├── visualization/  # 可视化（指标图 / 对比图，静态图表）
│   └── benchmark.py    # 串行 / 线程 / 进程三种执行方式的基准
├── config/             # 运行配置（config.yaml / leach_ai.yaml；见「已知限制与二阶段」）
├── examples/           # 5 个可直接运行的示例（见上一节表格）
├── tests/              # 单元测试（pytest）
├── docs/               # 教程 / 算法说明 / API 参考
├── main.py             # 零参数最小示例
├── cli.py              # 命令行接口
├── requirements.txt    # CI 安装的依赖清单
├── pyproject.toml      # 打包元数据 / extras / black / isort / mypy 配置
├── .flake8             # flake8 规则（唯一真相源，CI 与 pre-commit 都读它）
├── .github/workflows/ci.yml  # 当前 CI 门禁定义（GitHub Actions，5 个 job）
└── .gitea/workflows/ci.yml   # 历史 Gitea CI 定义，已不再是验收依据
```

## 算法变体

| 算法 | 描述 |
|------|------|
| LEACH | 经典轮式簇头选择 |
| LEACH-C | 集中式簇头选择（基站优化） |
| LEACH-EE | 能量均衡分簇 |
| LEACH-M | 移动节点支持 |

## 公开扩展点

- **协议**：继承 `LEACHProtocol` 实现 `select_cluster_heads`；用
  `LEACHRegistry.register(name, cls)` 注册，或通过 `Network(..., protocol_resolver=...)`
  传入自己的解析器（每轮调用，返回协议实例）。`LEACHRegistry.create(name, **params)`
  按注册名新建实例，未知协议抛 `ValueError`。
- **能量模型**：实现 `src/energy/models.py` 的 `EnergyModel` ABC，再用
  `EnergyModelFactory.register(name, cls)` 注册；工厂提供 `create` / `list_models`。
- **随机源**：`Network` 的 keyword-only 参数 `rng`（需提供 `shuffle` / `random` /
  `uniform`，如 `np.random.RandomState`）。`seed` 与 `rng` 互斥，同时传入抛 `ValueError`；
  不传 `rng` 时默认委托全局 `np.random`（`_GlobalRandomSource`）。
- **默认协议解析**：不传 `protocol_resolver` 时使用 `LEACHRegistry.get`，
  每轮 `setup_phase` 都会新建一个协议实例（第一阶段按行为等价保留）。
- **AI 选择器**：默认注册表**没有** `leach_ai`，默认仿真路径也**不导入** `src/ai`。
  接入方式是用 `LEACHProtocol` 适配器包装 `AIClusterSelector`，再通过临时注册别名或
  `protocol_resolver` 使用；完整示例见 `docs/api_reference.md` §9.4。

```python
import numpy as np
from src.leach.base import LEACHProtocol
from src.models.network import Network


class MyProtocol(LEACHProtocol):
    def select_cluster_heads(self, network, **kwargs):
        ...


network = Network(
    n_nodes=100,
    area=(0, 100, 0, 100),
    base_station_pos=(50, 50),
    protocol_resolver=lambda name: MyProtocol(),  # 每轮调用，返回协议实例
    rng=np.random.RandomState(42),                # 与 seed 互斥
)
```

## 已知限制与二阶段

第一阶段的目标是**行为等价**，以下已知问题按现状保留、**未修复**：

- **S-20 / P2-03（配置默认路径失败）**：`config/config.yaml` 里的 `E_elec`、`epsilon_fs`、
  `E_da`（如 `50e-9`）会被 PyYAML 1.1 加载成字符串；`cli.py` 原样传给
  `FirstOrderRadioModel`，用默认配置走到仿真会抛 `TypeError`。二阶段随 P2-03 一起修。
- **CLI/config 只接通一部分**：`--seed 0` 被写成「未提供」；`simulation.seed` 不被读取；
  `leach.*`、`simulation.data_size`、`ai` 等配置键没有传入仿真（S-07 / S-09）。
- **`leach_ai` 未注册**：`config/leach_ai.yaml` 的 `protocol: leach_ai` 会报
  `Unknown protocol`；AI 只能按上面的适配器方式接入（P2-06）。
- **历史行为特征**：默认解析器每轮新建协议实例（S-01）；`Network(seed=...)` 写全局
  `np.random`（S-05）；`reset()` 不恢复节点坐标/随机源（S-04）；空间索引存在潜在映射
  错位（S-11，仅记录）；没有 async 执行路径（S-19）。

二阶段修复清单：

| 编号 | 内容 |
|------|------|
| P2-01 | 协议生命周期：协议实例复用、`current_round` 递增、LEACH-M 状态跨轮保持 |
| P2-02 | RNG 归属：去掉 `Network(seed)` 全局副作用、默认独立 RNG、`reset()` 恢复随机源与坐标 |
| P2-03 | config/CLI：读取 `simulation.seed`、修复 `--seed 0`、接通 `leach.*`/`data_size`，修复 S-20 |
| P2-04 | LEACH-M：`reset()`、移动状态与预测 RNG、位置恢复 |
| P2-05 | 空间索引：修正索引映射、死亡/重生时失效与重建 |
| P2-06 | AI 接入：别名协议/配置、默认注册策略与可选依赖策略 |
| P2-07 | 注册表：实例级/线程安全注册、注销、类型校验 |
| P2-08 | 消除 `models` 对 `leach` 的默认导入依赖（移到组合根/中性解析接口） |
| P2-09 | 统一/精简 `EnergyModel` 兼容别名与旧协议使用方 |
| P2-10 | 示例改用注入 RNG、文档二次校准 |
| P2-11 | 协议注册参数与 `protocol_resolver` 接入 `SimulationConfig`/`ParallelSimulationEngine` |
| P2-12 | 性能/异步评估（当前无 async） |

> P2-01 可能改变「每轮新建协议实例」带来的数值结果；是否接受结果变化需要在二阶段单独确认。

## 功能与定位摘要

本仓库聚焦 LEACH 及其变体的可复现仿真、静态图表输出，以及协议 / 能量模型 / 随机源的
扩展接缝验证；不宣称「生产级」「企业级」或插件化平台能力。当前能力边界以上述功能特性和
已知限制为准。

## 可借鉴的开源项目

本项目从以下优秀开源项目中借鉴了设计理念和功能特性：

### 1. WSN-Clustering-Benchmark
**GitHub**: https://github.com/Hzz-Git/WSN-Clustering-Benchmark

**借鉴内容**:
- 多协议对比实验设计
- YAML配置驱动实验参数
- 一键复现论文结果的脚本
- 完整的docs文档结构

**集成方式**: 在 `examples/` 目录添加了 `reproduce.py` 风格的复现脚本

### 2. wsn-cluster-routing-ml
**GitHub**: https://github.com/apturner19/wsn-cluster-routing-ml

**借鉴内容**:
- 使用WSN-DS公开数据集进行模型验证
- 多ML模型对比实验（Neural Network, Random Forest, SVM, Logistic Regression）
- 完善的性能评估指标（Accuracy, Precision, Recall, F1-score）
- 数据预处理流程标准化

**集成方式**: 在 `src/ai/` 目录实现了特征工程（`feature_engineering.py`）与训练器（`trainer.py`）；数据集与评估指标本身没有落地（README 的未来扩展里保留了 WSN-DS 数据集一项）

### 3. WSN-Scheduling-with-Reinforcement-Learning
**GitHub**: https://github.com/AliAmini93/WSN-Scheduling-with-Reinforcement-Learning

**借鉴内容（仅列为未来方向，当前未实现）**:
- DQN强化学习算法思想
- Stable Baselines3集成
- 智能调度优化策略

**集成方式**: **未集成**。当前 `src/ai/` 不包含强化学习接口，也没有 DQN/PPO 实现；
强化学习只出现在下面的「未来扩展方向」清单中。

### 4. 其他项目借鉴

- **Slipstream-Max/wsn**: 简单直观的可视化设计
- **Nachi28/WSN_LEACH**: 结果保存思路（本项目落成 `results.json` + 图表，**没有** Excel/xlsx 导出）
- **LEACH-PY**: 经典协议实现的参考

## 未来扩展方向

基于借鉴内容，计划添加以下功能：

- [ ] 支持WSN-DS公开数据集训练AI模型
- [ ] 添加PDR(包投递率)、E2E延迟等网络性能指标
- [ ] 集成强化学习模块(DQN/PPO)用于智能调度
- [ ] 支持多基站部署场景
- [ ] 添加异构节点能量模型
- [ ] 完善交互式Jupyter Notebook演示
- [ ] 添加更多对比基准协议(HEED, PEGASIS等)

## 可视化结果示例

### 网络生命周期曲线

运行仿真后自动生成存活节点数随时间变化的曲线图：

```python
from src.visualization.metrics_plots import MetricsPlotter

plotter = MetricsPlotter()
plotter.plot_network_lifetime(results)
```

### 能量消耗分析

生成的能量消耗分布图，包含总能耗和每轮能耗变化率。

### 簇分布统计

每轮簇头数量分布和簇大小分布的统计图表。

## 质量门禁（CI）

当前 CI 的真相源是 GitHub Actions：`.github/workflows/ci.yml`。仓库里仍保留
`.gitea/workflows/ci.yml`，但它已不是验收依据，不代表 Gitea CI 仍在运行。
CI 共 5 个 job：`Code Quality Check`、`Security Scan`、`Test (Python 3.11)`、
`Test (Python 3.12)`、`CI Summary`。每个检查都按「能红也能绿」设计，并带负对照：

| 检查 | 判据 | 负对照 |
|------|------|--------|
| black / isort / flake8 | `src/ tests/ examples/ main.py cli.py __init__.py` 全部无差异；规则只有 `.flake8` 一份 | 格式门禁靠 diff 自证 |
| mypy | 上述范围 **0 错误** | 植入必然出错的类型赋值，断言 mypy 非零退出 |
| bandit | `src/` 上 `--severity-level=medium --confidence-level=medium` 无未登记告警 | 植入 `eval()` / `shell=True`，断言非零退出 |
| pip-audit | 审计 CI 实际安装的依赖集，无未登记漏洞 | 审计 `pyyaml==5.3.1`，断言非零退出 |
| pytest | Python 3.11 / 3.12 两个矩阵腿全绿；当前 **204 个测试** | 测试断言；Python 3.11 腿另做覆盖率与打包校验 |
| 覆盖率 | `--cov-fail-under=44`；当前约 **73.62%**（最近一次 master 运行） | 单跑一个测试文件 + 阈值 90，断言因「覆盖率未达标」而失败 |
| 黄金基线 | `tests/golden/protocol_algorithm_baseline.json`：4 协议 × seed{42, 0} × n=60 × 30 轮（8 组配置），由 `tests/test_golden_baseline.py` 比对 | `test_compare_negative_control` 验证改动结果会被基线检查发现 |
| CI Summary | 汇总 Code Quality Check / Security Scan / Test 两个矩阵腿；任一失败则整个 run 失败 | —— |

覆盖率的 44% 是当前的地板，不是达标线：只有覆盖率跌破 44% 才会让 job 变红；
当前实测约 73.62%，高于地板，但新增未测代码会持续消耗余量。抬高阈值需先补测试。
Python 3.11 腿会生成并上传覆盖率报告与黄金基线产物，并校验构建出的 wheel 可在非仓库目录导入；
Python 3.12 腿只跑测试（无覆盖率）。

## License

MIT License
