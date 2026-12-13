# Adaptive Cache MEC

## 正式运行入口（3×3）

在项目根目录使用 `conda activate adaptive_cache_mec`。唯一正式配置为 `config/project_config.json`，正式数据身份为 `grid3_10h_dde29196619e`。轨迹、任务 JSONL、任务清单及生成记录的 SHA256 一同登记。UAV 搜索仍用主配置的 `full`，GA-B 和 CPU/Cloud KKT 的算法与优化目标未改。

`validate --for-mode train`、`validate --for-mode evaluate` 与 `validate --for-mode ga` 均报告实际读取的数据身份；没有适用的 Grid3 制品时 `ready=false`，不回退到旧 A1。

### MAPPO 回合和评价

- 由实验设计者在主配置指定的 Grid3 `split_manifest.json` 声明 MAPPO 范围。清单须包含 `dataset_id`、`scene_id`（`scenario_A_3x3/3-3-grid/10h`）、`coordinate_frame`（`model2_xy_m`）、`sample_interval_s=1`、预检返回的 `source_files_sha256` 和 `splits` 列表。每项写 `id, role, start_time_s, end_time_s`，仅 `train/evaluate`、闭区间且互不重叠。
- 由现有配置和冻结 `episode_plan.json` 明确回合数、长度和源秒。计划需包含 `schema_version=1`、`dataset_id`、实际分区清单的 `split_manifest_sha256`、主配置的 `master_seed`、`episodes_by_mode.train/evaluate`。每个回合写 `split_id, window_time_s, task_seed, torch_seed`，可指定同分区内的 `history_start_time_s`。任务已冻结，任务种子不重采样任务；原回合随机身份仍保留。
- 训练窗和独立评价窗共用相同的 Grid3 轨迹/任务装配。按历史边界可加载前 31 秒车辆位置，不使用未来位置。评价、联调的 RSU 需求预热改读同一边界内的**真实冻结历史请求**，不合成历史任务；训练仍从该回合的首个请求开始统计。
- 正式训练还需批准的参考时延、带 Grid3 数据和 TRAIN 窗口身份的特征统计，以及匹配的已训练 Grid3 Informer。缓存特征统计需先声明训练统计窗口、训练分区及审批口径，以 `prepare-run-inputs cache-statistics --output <Grid3结果路径>` 制备，再把制品 SHA256 和统计 ID 固定到正式配置。评价另需该计划的 Grid3 最终策略。历史 A1 策略、预热与边界检查点均不得续用，不关闭严格的模型/输入/归一化/边界检验。

### GA 快照与参考时延

- `ga-snapshot --snapshot-slot <源秒>` 使用冻结的当期车辆和任务。晚于第 1 秒仍需显式 `--static-initial-cache`。没有有效的 Grid3 参考时延时不求解。
- `prepare-run-inputs calibration-support --window START END` 只统计显式窗口的冻结任务，不生成任务。候选入口 `reference-candidate --window START END --output <配置中的候选路径>` 保持原三种聚合及固定点计算；候选支持显式源时段，不建立固定校准分区，不允许与已声明的评价窗重叠。
- 将候选内容核对并批准后，`prepare-run-inputs reference-calibration --approved-candidate-sha256 <SHA256>` 只登记参考时延，不调整 UAV 或缓存触发阈值；旧 A1 校准数值不进入现行配置。
- 尚未建立正式 MAPPO 数据分区或回合计划，也未训练 MAPPO 或发布 Grid3 参考时延。

### UAV 前瞻和实际时隙结算

唯一正式搜索为 `full`：比较当前位置、可行的上一目标与预测需求候选，通过有限轮次逐节点协调；并非连续空间的全局最优。首槽尝试初始搜索，后续依据上一槽实际边缘负载的最大值减均值触发。Informer 只在请求搜索时调用；没有完整的因果预测窗时保留可行旧目标或悬停。预测任务由同一控制时刻的共同随机场景生成，不读取未来实际任务。每场景跨预测步按任务等权平均，再对场景等权。

同一正式执行器供训练、评价和联调共用：当期冻结任务 → 缓存提案与提交 → UAV 速度决策 → 用**当前位置和有效部署**执行实际 GA-KKT → 结算任务奖励 → 提交下一槽位置。终止槽只结算上个移动区间，不创建新移动。缓存试算与最后实际快照的运动元数据不同，保留各自的结果身份核验；移动和部署成本只单独记录。评价/联调的真实历史请求预热与训练的冷启动仍不同。

`decision_compute_budget_s=900` 目前只由训练准入读取为离线预算字段，未传给搜索器，不是墙钟截断条件。搜索仍按协调轮数和无改进终止；1 秒是仿真的物理时隙，并非已验证的实际计算时限。

### Informer 数据、训练和独立测试

唯一原始轨迹是 `data/sumo/data/3-3-grid/10h/vehicle_simulation.csv`，与同目录 `generation.json` 的指纹一起绑定到 `grid3_10h_dde29196619e`。`Grid3TrajectoryReplay` 统一转换成 `model2_xy_m`，样本由同一辆车连续 32 秒历史和 8 秒标签组成。训练、验证、测试和在线预测都用同一套归一化；Decoder 用历史最后 16 秒加 8 个零位置，不读取未来坐标。

```powershell
conda activate adaptive_cache_mec
python -B -X utf8 simulation_runner.py prepare-informer-data
python -B -X utf8 simulation_runner.py train-informer validate
# 以下两条只在开始正式训练和独立测试时分别执行
python -B -X utf8 simulation_runner.py train-informer train --device cuda
python -B -X utf8 simulation_runner.py train-informer test --device cuda
```

数据位于 `data/model2_preparation/grid3_10h/informer/`。`train.npz` 用于更新权重，`validate.npz` 用于每轮验证和选择模型，`test.npz` 只用于固定模型的独立测试。通过累计有效样本数找约 70/10/20 的时间分界，剔除跨界窗口，不打乱对应关系，不将该划分用于 MAPPO。`training_xy_statistics.json` 只使用训练时间内去重的车辆—源秒坐标；`preparation_manifest.json` 记录范围、数量、原始输入和产物 SHA256。NPZ 按现有 Git 规则仅保存在本地，新检出可按上面命令复现；本地完整有效时直接复用。

训练目标仍是归一化位置 MSE。训练正常完成后才发布验证集 MSE 最低的 `results/model2/grid3_10h/informer/informer_best.pt` 及其 `.sha256.json` 校验文件；相同 MSE 时选择较早轮。模型中的最优 Epoch 与总完成 Epoch 分开记录。测试只输出归一化 MSE/MAE（标准化坐标单位）和 ADE/FDE（米），不会更新参数，也不用于选模型。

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
| 离线制备 | `prepare-run-inputs`、`prepare-task-arrivals`、`prepare-informer-data`、`train-informer`、`generate-grid3-vehicles` |
| 离线结果分析 | `plot-training-results` |

从项目根目录查看参数。

```powershell
python -B -u -X utf8 simulation_runner.py prepare-run-inputs --help
python -B -u -X utf8 simulation_runner.py prepare-task-arrivals --help
python -B -u -X utf8 simulation_runner.py prepare-informer-data --help
python -B -u -X utf8 simulation_runner.py train-informer --help
python -B -u -X utf8 simulation_runner.py plot-training-results --help
python -B -u -X utf8 simulation_runner.py generate-grid3-vehicles --help
```

使用 `python -B -X utf8 simulation_runner.py prepare-task-arrivals` 从 `data/sumo/data/3-3-grid/10h/vehicle_simulation.csv` 生成 10 小时任务。任务种子读取 `experiment.task_arrivals.task_seed`。按秒对在线车辆 ID 做字典序排序，每车独立抽取一个任务。生成器读取同目录的 `generation.json` 核验总量，输出目录已存在时拒绝覆盖。

`data/tasks/3-3-grid/10h/task_records.jsonl` 每行对应一秒，行内每条记录依次为 `task_id, vehicle_id, slot, service_type, data_bits, cpu_cycles`。第 1 行对应第 1 秒，车辆坐标按时隙和车辆编号回查原轨迹。使用 `preparation.prepare_task_arrivals.open_task_source(root)` 打开并校验文件，从第 1 秒起依次调用 `read_slot(slot, source_time_s, vehicles)`，结束时调用 `close()`。

离线准备的 `reference-candidate --output <新候选文件>` 写出待审核的候选清单和当前来源指纹。`cache-statistics --output <新统计文件>` 写出 `statistics_by_node` 和 `provenance`，并在标准输出显示源码 SHA256 和服务顺序。两个入口保留已有制品。

新校准候选使用内部 `schema_version=3`，整份配置的 SHA256 用于记录生成来源，有效性由校准参数摘要、计算源码和冻结输入决定。策略路径、回合编排和输出目录的变更不影响候选可用性。历史候选和已发布参考制品继续按原登记口径校验。


训练边界检查点严格绑定源码、输入、冻结计划及运行环境。

新运行每 4 回合把已结算日志及恢复状态发布到 `batches/batch-<累计训练回合数>/`，每第 2 个批次写入正式完整检查点。目录中的 `commit.json` 记录提交边界、策略指纹和文件哈希。正式曲线读取已提交批次；续训从最近已提交的周期检查点或中间恢复状态继续，可把运行目录或该状态文件路径传给 `--resume-train-checkpoint`。中断的候选批次保留在 `*.pending`，不作为续训入口。

`reports/archive/checkpoint_compat/` 中的文件记录历史实验的一次性迁移，仅供追溯。当前续训要求检查点身份与本次训练身份一致。

## MAPPO 正式运行准备与入口

在项目目录执行，统一使用 `config/project_config.json`。以下是入口说明，不代表已批准回合数量或已经可以开训。

```powershell
conda activate adaptive_cache_mec
python -B -u -X utf8 simulation_runner.py validate --for-mode ga
python -B -u -X utf8 simulation_runner.py validate --for-mode train
python -B -u -X utf8 simulation_runner.py validate --for-mode evaluate
```

- 静态 GA：`ga-snapshot --snapshot-slot <已选源秒>`；第 1 秒之外显式加 `--static-initial-cache`，需要已批准的逐服务参考时延，不依赖 MAPPO 权重。
- 实验制备：`prepare-run-inputs reference-candidate --window START END --output <配置登记的候选文件>`，核对后用 `reference-calibration --approved-candidate-sha256 <SHA256>` 登记。仅计算和发布逐服务参考时延，不计算或启用独立缓存供给缺口阈值。`prepare-run-inputs cache-statistics --output <正式统计文件>` 只接受显式批准的 TRAIN 源秒窗口及其方案，不拟合评价窗口。
- 联调：`joint-trial` 使用已准入 TRAIN 计划中的首个完整回合，不再固定 60 时隙，不更新 PPO，不等同于独立评价。训练为冷启动，评价和联调可读取同一边界内的冻结历史请求；正式实验仍须决定是否统一口径。
- 正式训练：`train` 使用批准的完整冻结计划。`--max-train-batches N` 仅于原计划的完整批次边界暂停，不把短前缀发布为正式策略。`--resume-train-checkpoint <原运行目录或最新已提交检查点>` 同时恢复参数、优化器和随机状态，要求数据、配置、源码、计划和运行身份一致。没有旧 A1 续训或热启动入口。
- 独立评价：`evaluate --policy-checkpoint <mappo_formal/cache_policy_final.pt>`，核对该权重、同目录 `metadata.json` 及完整 TRAIN 身份，不做 PPO 更新。
- 结果位于 `results/model2/grid3_10h/<运行ID>/`。批次以 `commit.json` 为准；绘图用 `plot-training-results --run-dir <运行目录>`（具体参数见 `--help`）。JSON、JSONL、状态枚举及检查点字段保留英文；中文进度不作为机器接口。

## 正式车辆轨迹与冻结任务

唯一正式轨迹为 `data/sumo/data/3-3-grid/10h/vehicle_simulation.csv`。路网、路线和生成记录见[车辆数据说明](data/sumo/data/3-3-grid/README.md)。已有 10 小时的数据无需重新生成。复现入口 `simulation_runner.py generate-grid3-vehicles --output <新目录>` 会运行 SUMO，只接受不存在的目标数据目录。任务归档在 `data/tasks/3-3-grid/10h/`。

核心仿真可用 `experiments.system.open_grid3_simulation(root, start_time_s=1201, end_time_s=1260, history_start_time_s=1200)` 读取指定源秒窗口。窗口内运行时槽从 1 开始，运行时任务 ID 前缀映射为局部槽，后缀保留归档全局序号；源秒单独保留。可选历史起点不越过调用方声明的边界，最多预载前 31 秒的位置，不预载历史任务。轨迹和任务的秒级文件索引在同一进程内复用，不为每回合重复扫描整份文件。

### 历史 A1

历史报告、模型和检查点保留。旧 A1 回放、快照格式校验和核验脚本只供历史取证，不是正式入口。需要重跑历史实验时使用当时的 Git 提交及对应封存资产，不将旧产物放入 3×3 路径。
