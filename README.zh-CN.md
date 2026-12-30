[English](README.md) | **中文**

# 家庭能量管理的自触发强化学习

论文 *Learning the Timing and Content of Device Commands: Self-Triggered Hybrid-Action Reinforcement Learning for Home Energy
Management*（X. Du, F. Luo, W. Zhou, J. Wen, Y. Fu）的代码、训练好的策略和结果。本仓库包含论文报告的结果，以及得到这些结果的程序。

- 代码：<https://github.com/Hycent-duxiao/self-triggered-home-energy>
- 数据：<https://doi.org/10.5281/zenodo.25475364>

设备在收到新命令前持续执行当前命令，因此家庭能量控制器需要同时决定何时发送新命令、发送什么命令。ST-MHSAC（自触发掩码混合软演员–评论家）在同一策略中学习
这两类决策：先选择到下一次决策的间隔，再在该间隔下为每台设备保持当前命令，或选择新的运行模式与功率。

## 快速开始

Python 3.11。测试之前的各步合计只需几分钟。

```bash
python -m venv venv && . venv/bin/activate
pip install -r requirements.txt
python unpack.py                                # archives/ -> runs/（275 MB）

python -m paper.results                         # 表 6–8 和正文的全部数字 -> paper/results/
python -m paper.household                       # 表 2、表 9 -> paper/results/
python -m paper.figures                         # 图 4–12 -> paper/figures/（需要 LuaLaTeX 和 STIX Two 字体）

# 把一个已存的策略在四个测试周上重新评估，指标与 runs/home1-st_mhsac-d0.03-s0 一致（数秒）
python -m pipeline.evaluate runs/home1-st_mhsac-d0.03-s0 --output again
python -m pytest -q tests                       # 测试（约六分钟）
```

已存的评估结果来自几种不同的处理器。换一种处理器重新评估时，ST-MHSAC 及其全部变体的回报与已存结果相差不超过 0.01。如果某个基线对两个动作的
评分几乎相等，舍入误差就可能改变它的决策，这一周其余时间也随之不同。在 Apple 处理器上重新评估全部 350 个策略时，有 36 个策略的回报变化
超过 0.01，其中 19 个属于 Trigger SAC：单个策略最多相差 61，各种子的均值最多相差 6.4。论文中没有任何一项比较的显著性因此改变。

## 主要结果

主要房屋，四个测试周，十个种子的均值；回报越高越好。

| 控制器 | 回报 | 每日命令数 | 每日决策数 | 电费（美分/小时） |
|---|---|---|---|---|
| ST-MHSAC | −1434 | 47 | 69 | 28.0 |
| 最强学习类基线（Hybrid SAC-36，DB） | −1625 | 137 | 288 | 28.3 |
| 开关式温控器 | −1585 | 65 | 288 | 36.7 |
| MPC | −1127 | 49 | 288 | 28.5 |

全部控制器、变体和房屋的全部指标见 [`paper/results/RESULTS.md`](paper/results/RESULTS.md)，全部统计比较见 `paper/results/tests.csv`。

## 内容

| 文件夹 | 内容 |
|---|---|
| `hem_world/` | 家庭仿真：建筑、热泵、热水器、洗衣机、光伏、电表 |
| `hem/` | 命令接口、决策时机、死区、奖励、指标；开关式温控器和 MPC |
| `hybrid_space/` | 掩码混合动作空间 |
| `agents/` | ST-MHSAC（`st_mhsac.py`）和学习类基线（`sac.py`、`taac.py`、`hybrid_sac.py`、`da_ac.py`） |
| `pipeline/` | 训练、评估、全部实验的清单，以及对每条评估轨迹的独立核对（`audit.py`） |
| `configs/` | 全部设置：`methods.yaml`（方法与变体）、`experiment.yaml`（各周、奖励、训练、实验清单）、`references.yaml`（温控器、MPC）、`homes/`（五套房屋） |
| `data/` | 五套房屋的输入数据 |
| `archives/`、`runs/` | 训练好的策略和结果，打包的和解包后的 |
| `paper/` | 论文的表、数字和图 |
| `tests/` | 仿真、算法、流程和已存结果的测试 |

每次实验的名称为 `<房屋>-<方法>[-d<死区>]-s<种子>`；`d0.03` 表示死区为额定功率的 3 %。文件夹内有设置（`run.json`）、训练过程中的验证回报
（`validation.json`）、选出的策略（`policy.npz`）和测试周上的指标（`test_metrics.json`）。图和第 6.1–6.4 节文字用到的实验还附有测试周的
轨迹（`test_trace.csv.gz`，每个五分钟步的全部状态和命令）；其他实验的轨迹可由 `pipeline.evaluate` 生成。

| `configs/methods.yaml` 中的名称 | 论文中的名称 |
|---|---|
| `st_mhsac` | ST-MHSAC；`d0` 和 `d0.1` 是死区为 0 和 10 % 的版本 |
| `fixed_5`、`fixed_15`、`fixed_30`、`fixed_60` | Fixed 5、15、30、60 min |
| `independent_commands`、`no_decision_cost` | Interval-independent commands、No decision cost |
| `unweighted_entropy`、`equal_entropy` | Unweighted entropy、Equal entropy weight |
| `no_retention`、`fixed_15_no_retention`、`propose_then_filter` | No retention、Fixed 15 min（无保持）、Propose-then-filter |
| `every_step_sac`、`trigger_sac`、`taac`、`hybrid_sac`、`da_ac` | Every-step SAC、Trigger SAC、TAAC-HEM、Hybrid SAC-36、DA-AC-36；带 `d0.03` 的是 “DB” 版本 |
| `hybrid_sac_15min`、`hybrid_sac_each_step` | 最强基线的两个对照 “15 min” 和 “4× updates” |
| `st_mhsac_command_<权重>`、`hybrid_sac_command_<权重>` | 用其他命令成本权重训练的两种控制器（其余实验均为 0.1） |

## 每张图和表的来源

| 论文 | 程序 | 读取 |
|---|---|---|
| 图 1–3（示意图） | `paper/schematics/fig01_control.py`、`fig02_environment.py`、`fig03_architecture.py`（需要 Google Chrome、poppler 和 TeX Live） | 无 |
| 表 2、表 9 | `paper/household.py` | `configs/homes/`、`data/` |
| 表 3、表 4 | `configs/methods.yaml`、`configs/experiment.yaml` | 设置 |
| 图 4、表 6 | `paper/figures.py overall`、`paper/results.py` | `home1` 的指标，`main` 和 `controls` 两批 |
| 图 5、表 7 | `paper/figures.py effects`、`paper/results.py` | `home1` 的指标，`variants` 一批 |
| 图 6 | `paper/figures.py intervals` | `st_mhsac` 的轨迹、`test_each_interval.csv.gz` |
| 图 7 | `paper/figures.py adjustments` | `st_mhsac` 和 `propose_then_filter` 的轨迹 |
| 图 8、图 9、表 8 | `paper/figures.py day calendar`、`paper/conditions.py`（由 `paper/results.py` 调用） | `st_mhsac`、`hybrid_sac-d0.03` 和温控器的轨迹 |
| 图 10 | `paper/figures.py command_cost` | `home1` 的指标，`command_cost` 一批 |
| 图 11 | `paper/figures.py homes` | 五套房屋的指标 |
| 图 12 | `paper/figures.py curves` | `main` 一批的 `validation.json` |
| 正文的每个数字 | `paper/results.py` | 逐条列在 `paper/results/NUMBERS.md` |

各批实验见 `configs/experiment.yaml`。图的名称写在 `--only` 之后，例如 `python -m paper.figures --only overall effects`。

## 从头训练和评估

```bash
python -m pipeline.train --method st_mhsac --seed 0 --runs new_runs      # 一次训练
python -m pipeline.evaluate new_runs/home1-st_mhsac-d0.03-s0             # 它在测试周上的结果
python -m pipeline.references mpc --runs new_runs                        # 不学习的控制器
python -m pipeline.campaign --runs new_runs --jobs 8                     # 全部：350 次训练，11 次不学习控制器的评估
python -m paper.results --runs new_runs --out new_results
```

一次训练为 300 万个五分钟步，用一个处理器核或一部分 GPU 约需两到八小时。论文中的训练一部分在处理器上完成，一部分在 GPU 上完成。同一种子得到的策略
与硬件和 PyTorch 版本有关，因此重做整套实验时，与论文一致的是统计结果，而不是每一次训练。

## 数据

仿真只读取 `data/` 中的输入。数据集 <https://doi.org/10.5281/zenodo.25475364> 含有相同的天气和电价文件、各房屋的特征，以及获取原始文件的方法；
运行代码不需要下载它。

| 输入 | 文件 | 来源 |
|---|---|---|
| 2016 年天气 | `weather_merced_2016_1min.csv.gz` | 实测，NOAA 美国气候基准网，加利福尼亚州 Merced 站；见数据集的 `hems-ca-inputs_v1.2.0_core.zip` |
| 2016 年电价 | `tariff_pge_etou_b_2016_1min.csv.gz` | PG&E 电价表，E-TOU Option B；同上 |
| 房屋 | `configs/homes/` | NREL ResStock 2025 Release 1；即 `hems-ca-inputs_v1.2.0_multiyear.zip` 中 `households_1000/homes.csv` 的第 692、798、547、475、37 户；热参数由各房屋的仿真拟合得到 |
| 基础负荷 | `base_load_2018_15min.csv` | ResStock 中的相同房屋（2018 年天气），不含供暖、制冷、热水和洗衣机；按整天平移到 2016 年的星期 |
| 居住者 | `behavior_2016_daily.csv` | 占用取自 ResStock 中的相同房屋；目标温度和洗衣任务用固定随机种子生成 |
| 热水 | `hot_water_2016.csv` | 按 IEA SHC Task 26 的统计生成 |

各房屋的设备类型相同，容量按房屋确定。没有使用真实家庭的实测数据。

## 许可证

代码：MIT（`LICENSE`）。输入、结果和训练好的策略：CC BY 4.0；使用房屋和基础负荷数据时还需注明来源 NREL。
