# Adaptive Cache MEC

## 正式运行入口

在项目根目录使用 `adaptive_cache_mec` 环境。正式程序入口为 `simulation_runner.py`，默认读取 `config/project_config.json`。正式 UAV 搜索策略显式登记为 `full`，保留原主配置的默认行为。历史区域候选快版的结果及检查点不变。

[Windows 环境锁定清单](environment.lock.json)记录 Python、Conda 包的归档 SHA256 和 pip 安装清单的 SHA256。正式预检要求使用清单登记的 Conda 环境名称和包身份。训练检查点、Worker 启动和正式策略发布及加载都校验对应的环境摘要。

### 从头训练

正式训练前应确认 `validate --for-mode train` 显示 `ready=true`。预检核对冻结数据集、轨迹和划分身份；A1 的 `development_candidate` 来源说明随运行保留。当前有 6 个 RSU、2 架 UAV，RSU 覆盖半径为 300 m，上行带宽分别为 10/8 MHz。缓存采用节点—服务级剩余需求缺口 EMA 触发。[当前 v8 校准清单](results/model2/A1_10h/calibration/published_v8_node_service_unmet_demand_300m/calibration_manifest.json)。

```powershell
conda activate adaptive_cache_mec
python -B -u -X utf8 simulation_runner.py train --config config/project_config.json --rollout-workers 2
```

以上命令从冻结计划的第一回合初始化。正式训练执行 496 个 TRAIN 回合，每 4 回合采集同一版本策略的经验并调用一次现有 PPO 更新，共 124 次更新机会；每 8 回合保存完整的 `batches/batch-XXXXXX/training_checkpoint.pt`，共 62 个周期性检查点。无有效缓存经验时跳过梯度更新，但周期检查点仍保存完整状态。各 4 回合批次日志独立提交；两个周期检查点之间的批次另存 `recovery_checkpoint.pt`，使用同一恢复载荷，避免重新执行已经提交的 4 个回合。训练期间不执行 DEV 评价或模型选择。显式提供 `--resume-train-checkpoint` 才进入训练恢复。运行输出保存在 `results/model2/A1_10h/<run_id>/`。

训练默认保存回合汇总、紧凑时隙指标、任务与求解快照摘要、PPO 更新和批次边界。全部 496 回合完成后保存唯一正式策略 `mappo_formal/cache_policy_final.pt`，并自动生成训练曲线。绘图失败不会影响已保存的模型和检查点。`--auto-plot` 可额外在每个已提交批次后刷新曲线。需要完整求解输入、求解阶段、链路、缓存事件或 UAV 候选记录时，加 `--diagnostics`。也可独立运行 `plot-training-results --run-dir results/model2/A1_10h/<run_id>`。图保存于运行目录的 `figures/`，原始值、尾随算术平均及窗口说明保存于 `plot_data/`；默认窗口为 20 个 Episode 和 5 次实际 PPO 更新。

### 独立评价

先运行只读预检。

```powershell
python -B -X utf8 simulation_runner.py validate --for-mode evaluate --policy-checkpoint results/model2/A1_10h/<run_id>/mappo_formal/cache_policy_final.pt
```

独立评价需明确指定最终策略。当前 `runtime.policy.checkpoint_path` 为空；`evaluate` 的 `--policy-checkpoint` 指向已完成训练运行的 `mappo_formal/cache_policy_final.pt`，同目录有 `metadata.json`。

正式策略加载核对训练参数、冻结回合计划、训练源码、Informer 制品、训练环境和模型结构。发布时的原始配置 SHA256 用于追溯来源。登记策略路径时，训练参数身份保持一致。缺少身份字段的早期发布物无法通过此校验。

冻结计划只包含 496 个 TRAIN 回合和 20 个独立 EVALUATE 回合。独立最终评价默认保留任务分配、通信与计算时延、CPU 分配和命中率，可用 `--diagnostics` 完整记录。

对应预检显示 `ready=true` 后，使用以下命令。

```powershell
python -B -u -X utf8 simulation_runner.py evaluate --policy-checkpoint results/model2/A1_10h/<run_id>/mappo_formal/cache_policy_final.pt
```

### 源码目录

| 目录 | 职责 |
| --- | --- |
| `core/` | 项目配置解析、正式预检、拓扑及任务参考参数初始化 |
| `experiments/` | 正式系统构造、完整回合执行、TRAIN 批次编排、日志和运行制品 |
| `training/` | Actor/Critic、PPO 更新、Worker、批次状态与检查点 |
| `simulation/` | 真实环境、联合时隙调度、轨迹回放、任务生成与请求历史 |
| `network/` | 拓扑、上行链路、城市传播和协同特征 |
| `optimization/` | GA、边缘/Cloud KKT、求解快照 |
| `uav/` | 移动控制、候选筛选、目标优化、贪心前瞻与代理评分 |
| `informer/` | 模型推理、训练及训练样本制备 |
| `preparation/` | 训练制品准备、冻结到达构建和 A1 轨迹校验 |
| `tools/` | 训练曲线绘图 |

本项目由 `simulation_runner.py` 统一解析命令和执行准入，`experiments/execution.py` 分派已准入的实验，`experiments/system.py` 构造每个回合。TRAIN 和 EVALUATE 共用 `experiments/episode.py` 的回合执行，再由 `experiments/joint_slot.py` 协调缓存、UAV、实际卸载与环境提交。训练批次和最终策略保存由 `experiments/training.py` 编排，日志和可追溯制品由 `experiments/artifacts.py` 管理。

## 3×3 场景配置

主配置 `config/project_config.json` 集中保存场景参数。程序通过 `core.project_configuration.read_project_config` 读取配置，按组展开节点资源。使用 `core.parameter_initialization.build_baseline_environment_kwargs` 获取含初始服务部署的拓扑，无需加载城市建筑或启动训练。

| 配置位置 | 内容 |
|---|---|
| `network.coordinate_system`、`network.step_length_s` | 米制范围、SUMO 到模型坐标的平移量、基础时隙秒数 |
| `model2_baseline` | 服务编号和统一的服务实例大小，单位 bit |
| `network.node_groups.rsu.shared`、`network.node_groups.uav.shared` | 同类节点的 CPU、缓存、通信、初始部署策略与缓存更新参数，UAV 另含移动和能耗参数 |
| `network.node_groups.*.nodes` | 节点标识、启用状态及边缘节点位置，Cloud 的共享上传和计算资源 |
| `network.node_groups.uav.constraints` | UAV 最小水平间距 |
| `network.vehicle_uplink`、`runtime.communication` | 车辆发射功率、传播模型、噪声谱密度及城市资产来源 |

公共资源不能在单个节点上重复声明。服务实例大小用于缓存容量约束，车辆任务输入量由任务生成模块单独计算。初始部署沿用 Zipf 背包算法。城市信道仿真需要配置中指定的场景与建筑文件。

### 通信链路与上传时延

- `network/communication_model.py` 读取当前时隙的覆盖状态和传播距离，计算信道增益、独占速率及候选分配下的实际速率。RSU 按水平距离判断覆盖，UAV 按三维距离判断覆盖。
- `network/urban_propagation.py` 计算建筑遮挡和城市路径损耗。正式城市模式继续校验场景与建筑文件的指纹，文件缺失时停止加载。
- `network/uplink.py` 统一计算噪声功率、信噪比、正交上行速率和上传时延。接入质量判定使用全带宽，V2R 和 V2U 的实际传输按接收节点等分带宽。
- `optimization/cloud_kkt.py` 对同一时隙的全部上云任务联合分配共享上传速率和 CPU。V2C 复用分配结果。三类链路都以任务输入量（bit）除以实际速率（bit/s）得到上传时延（s）。

### 3×3 核心仿真回放

在项目根目录使用以下入口读取已经生成的车辆和任务数据。

```python
from experiments.system import open_grid3_simulation

with open_grid3_simulation(".") as (environment, communication):
    slot = environment.step()
    rates = communication.potential_solo_rates(slot)
```

每次 `step()` 推进一秒，按车辆编号匹配当秒冻结任务，返回当前车辆、位置历史、覆盖关系与缓存快照。原 CSV 未提供速度，回放保留空值。此入口不自动执行缓存决策、UAV 移动、卸载优化或训练。

缓存动作通过 `preview_cache_event` 预览，确认采用后再通过 `apply_cache_event` 提交。局部卸载评价中，通信与 CPU 分配通过 `EnvironmentSlot.edge_view` 选择相同节点和任务。正式训练仍使用已登记的数据划分和回合计划。

## 统一命令入口

| 类别 | 入口 |
| --- | --- |
| 正式实验 | `train` 负责固定 TRAIN 批次，`evaluate` 负责独立评价 |
| 预检与诊断 | `validate` 只读检查，`ga-snapshot` 用于静态初始缓存基准，`joint-trial` 用于完整诊断且无 PPO 更新 |
| 离线制备 | `prepare-run-inputs`、`prepare-task-arrivals`、`verify-a1`、`prepare-informer-data`、`train-informer`、`generate-grid3-vehicles` |
| 离线结果分析 | `plot-training-results` |

从项目根目录查看参数。

```powershell
python -B -u -X utf8 simulation_runner.py prepare-run-inputs --help
python -B -u -X utf8 simulation_runner.py prepare-task-arrivals --help
python -B -u -X utf8 simulation_runner.py verify-a1 --help
python -B -u -X utf8 simulation_runner.py prepare-informer-data --help
python -B -u -X utf8 simulation_runner.py train-informer --help
python -B -u -X utf8 simulation_runner.py plot-training-results --help
python -B -u -X utf8 simulation_runner.py generate-grid3-vehicles --help
```

使用 `python -B -X utf8 simulation_runner.py prepare-task-arrivals` 从 `data/sumo/data/3-3-grid/10h/vehicle_simulation.csv` 生成 10 小时任务。任务种子读取 `experiment.task_arrivals.task_seed`。按秒对在线车辆 ID 做字典序排序，每车独立抽取一个任务。生成器读取同目录的 `generation.json` 核验总量，输出目录已存在时拒绝覆盖。

`data/tasks/3-3-grid/10h/task_records.jsonl` 每行对应一秒，行内每条记录依次为 `task_id, vehicle_id, slot, service_type, data_bits, cpu_cycles`。第 1 行对应第 1 秒，车辆坐标按时隙和车辆编号回查原轨迹。使用 `preparation.prepare_task_arrivals.open_task_source(root)` 打开并校验文件，从第 1 秒起依次调用 `read_slot(slot, source_time_s, vehicles)`，结束时调用 `close()`。

离线准备的 `reference-candidate --output <新候选文件>` 写出待审核的候选清单和当前来源指纹。`cache-statistics --output <新统计文件>` 写出 `statistics_by_node` 和 `provenance`，并在标准输出显示源码 SHA256 和服务顺序。两个入口保留已有制品。

新校准候选使用内部 `schema_version=3`，整份配置的 SHA256 用于记录生成来源，有效性由校准参数摘要、计算源码和冻结输入决定。策略路径、回合编排和输出目录的变更不影响候选可用性。历史候选和已发布参考制品继续按原登记口径校验。

城市参考值发布使用唯一正式配置 `config/project_config.json`。审批后执行 `prepare-run-inputs reference-calibration --publish-urban`，同时传入 `--approved-candidate-sha256` 和 `--cache-trigger-policy`。触发策略可选 `hit-level`（命中率水平触发）或 `hit-or-gap-rising-edge`（命中率或供给缺口的联合上升沿）。发布直接读取通过身份核验的候选数值，保存批准记录和发布时配置快照。

训练边界检查点严格绑定源码、输入、冻结计划及运行环境。

新运行每 4 回合把已结算日志及恢复状态发布到 `batches/batch-<累计训练回合数>/`，每第 2 个批次写入正式完整检查点。目录中的 `commit.json` 记录提交边界、策略指纹和文件哈希。正式曲线读取已提交批次；续训从最近已提交的周期检查点或中间恢复状态继续，可把运行目录或该状态文件路径传给 `--resume-train-checkpoint`。中断的候选批次保留在 `*.pending`，不作为续训入口。

`reports/archive/checkpoint_compat/` 中的文件记录历史实验的一次性迁移，仅供追溯。当前续训要求检查点身份与本次训练身份一致。

## 正式车辆轨迹与冻结任务

唯一正式轨迹为 `data/sumo/data/3-3-grid/10h/vehicle_simulation.csv`。路网、路线和生成记录见[车辆数据说明](data/sumo/data/3-3-grid/README.md)。已有 10 小时的数据无需重新生成。复现入口 `simulation_runner.py generate-grid3-vehicles --output <新目录>` 会运行 SUMO，只接受不存在的目标数据目录。任务归档在 `data/tasks/3-3-grid/10h/`。

核心仿真可用 `experiments.system.open_grid3_simulation(root, start_time_s=1201, end_time_s=1260, history_start_time_s=1200)` 读取指定源秒窗口。窗口内运行时槽从 1 开始，运行时任务 ID 前缀映射为局部槽，后缀保留归档全局序号；源秒单独保留。可选历史起点不越过调用方声明的边界，最多预载前 31 秒的位置，不预载历史任务。轨迹和任务的秒级文件索引在同一进程内复用，不为每回合重复扫描整份文件。

### 尚待迁移的旧 A1 调用

| 调用点 | 剩余依赖 |
| --- | --- |
| `core/system_configuration.py`、`experiments/system.py`、`simulation/simulation_environment.py` | 正式训练、联调、独立评估和有冻结任务的 GA 快照仍通过旧准入和回放读取 A1 元数据、轨迹、逐秒计数、旧划分和回合计划 |
| `preparation/prepare_run_inputs.py`、`preparation/ga_snapshots.py`、`preparation/verify_a1.py` | 旧参考时延和缓存统计校准、GA 快照数据身份及归档验证 |
| `informer/prepare_informer_data.py`、`informer/informer_training.py` | 旧划分、坐标标准化与 Informer 制品 |
| `training/mappo_checkpoint.py`、`tools/reproduce_frozen_a1_manifests.py` | 历史检查点输入指纹和旧冻结清单复现 |

这些路径仅为尚未迁移的下游依赖，不是新的正式数据源。正式 MAPPO 和 Informer 训练未迁移。本轮不补旧文件、不创建划分、不启动训练。
