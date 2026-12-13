# Adaptive Cache MEC

## 正式运行入口

在项目根目录使用 `adaptive_cache_mec` 环境。正式程序入口为 `simulation_runner.py`，默认读取 `config/project_config.json`。区域搜索入口 `config/model2_region_shortlist_v1.json` 只指定搜索策略和输出目录。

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
| 离线制备 | `prepare-run-inputs`、`prepare-task-arrivals`、`verify-a1`、`prepare-informer-data`、`train-informer`、`generate-network`、`generate-a1-demand`、`generate-a1-10h` |
| 离线结果分析 | `plot-training-results` |

从项目根目录查看参数。

```powershell
python -B -u -X utf8 simulation_runner.py prepare-run-inputs --help
python -B -u -X utf8 simulation_runner.py prepare-task-arrivals --help
python -B -u -X utf8 simulation_runner.py verify-a1 --help
python -B -u -X utf8 simulation_runner.py prepare-informer-data --help
python -B -u -X utf8 simulation_runner.py train-informer --help
python -B -u -X utf8 simulation_runner.py plot-training-results --help
python -B -u -X utf8 simulation_runner.py generate-network --help
python -B -u -X utf8 simulation_runner.py generate-a1-demand --help
python -B -u -X utf8 simulation_runner.py generate-a1-10h --help
```

使用 `python -B -X utf8 simulation_runner.py prepare-task-arrivals` 从 `data/sumo/data/3-3-grid/10h/vehicle_simulation.csv` 生成 10 小时任务。任务种子读取 `experiment.task_arrivals.task_seed`。按秒对在线车辆 ID 做字典序排序，每车独立抽取一个任务。生成器读取同目录的 `generation.json` 核验总量，输出目录已存在时拒绝覆盖。

`data/tasks/3-3-grid/10h/task_records.jsonl` 每行对应一秒，行内每条记录依次为 `task_id, vehicle_id, slot, service_type, data_bits, cpu_cycles`。第 1 行对应第 1 秒，车辆坐标按时隙和车辆编号回查原轨迹。使用 `preparation.prepare_task_arrivals.open_task_source(root)` 打开并校验文件，从第 1 秒起依次调用 `read_slot(slot, source_time_s, vehicles)`，结束时调用 `close()`。

离线准备的 `reference-candidate --output <新候选文件>` 写出待审核的候选清单和当前来源指纹。`cache-statistics --output <新统计文件>` 写出 `statistics_by_node` 和 `provenance`，并在标准输出显示源码 SHA256 和服务顺序。两个入口保留已有制品。

新校准候选使用内部 `schema_version=3`，整份配置的 SHA256 用于记录生成来源，有效性由校准参数摘要、计算源码和冻结输入决定。策略路径、回合编排和输出目录的变更不影响候选可用性。历史候选和已发布参考制品继续按原登记口径校验。

城市参考值发布使用唯一正式配置 `config/project_config.json`。审批后执行 `prepare-run-inputs reference-calibration --publish-urban`，同时传入 `--approved-candidate-sha256` 和 `--cache-trigger-policy`。触发策略可选 `hit-level`（命中率水平触发）或 `hit-or-gap-rising-edge`（命中率或供给缺口的联合上升沿）。发布直接读取通过身份核验的候选数值，保存批准记录和发布时配置快照。

当前前瞻求解模式为 `adaptive_greedy_kkt`。`full_ga` 留作独立对照。训练边界检查点严格绑定源码、输入、冻结计划及运行环境。

新运行每 4 回合把已结算日志及恢复状态发布到 `batches/batch-<累计训练回合数>/`，每第 2 个批次写入正式完整检查点。目录中的 `commit.json` 记录提交边界、策略指纹和文件哈希。正式曲线读取已提交批次；续训从最近已提交的周期检查点或中间恢复状态继续，可把运行目录或该状态文件路径传给 `--resume-train-checkpoint`。中断的候选批次保留在 `*.pending`，不作为续训入口。

`reports/archive/checkpoint_compat/` 中的文件记录历史实验的一次性迁移，仅供追溯。当前续训要求检查点身份与本次训练身份一致。

## 外置数据与制品

从研究者处取得与 [冻结包清单](data/a1_10h_frozen_bundle_manifest.json) 匹配的 A1_10h ZIP。当前包保存在 `C:\Users\tangning\Desktop\code\adaptive_cache_mec_artifacts\`，尚待登记经批准的远程存储地址。包名包含数据集 ID 和轨迹 SHA256。ZIP 的 SHA256 为 `7c024c247fe6a81a248c8153209e5be28c003868d92ea0eefab24559b902b43c`。

在项目根目录运行以下 PowerShell。脚本先核验 ZIP 和工作区已有文件，再按清单中的归档成员名把缺失制品提取到现行路径。登记为 `git` 的文件以当前 Git 版本为准。

```powershell
$assetDirectory = 'C:\Users\tangning\Desktop\code\adaptive_cache_mec_artifacts'
$manifest = Get-Content -Raw -Encoding utf8 data/a1_10h_frozen_bundle_manifest.json | ConvertFrom-Json
$archivePath = Join-Path $assetDirectory ($manifest.dataset_id + '__' + $manifest.trajectory_sha256 + '.zip')
$expectedHash = '7c024c247fe6a81a248c8153209e5be28c003868d92ea0eefab24559b902b43c'
if ((Get-FileHash -LiteralPath $archivePath -Algorithm SHA256).Hash -ine $expectedHash) { throw 'Frozen ZIP SHA256 mismatch' }
$projectRoot = (Get-Location).Path
foreach ($asset in $manifest.files) {
    $target = Join-Path $projectRoot $asset.path
    if ((Test-Path -LiteralPath $target) -and
        ((Get-FileHash -LiteralPath $target -Algorithm SHA256).Hash -ine $asset.sha256)) {
        throw "Existing file differs from the frozen version: $($asset.path)"
    }
}
$archive = [System.IO.Compression.ZipFile]::OpenRead($archivePath)
try {
    foreach ($asset in $manifest.files) {
        $target = Join-Path $projectRoot $asset.path
        if (-not (Test-Path -LiteralPath $target)) {
            if ($asset.distribution -eq 'git') { throw "Checkout required Git file: $($asset.path)" }
            $entryName = if ($asset.archive_path) { $asset.archive_path } else { $asset.path }
            $entry = $archive.GetEntry($entryName)
            if ($null -eq $entry -or $entry.Length -ne $asset.size_bytes) { throw "ZIP entry mismatch: $($asset.path)" }
            New-Item -ItemType Directory -Force -Path (Split-Path -Parent $target) | Out-Null
            [System.IO.Compression.ZipFileExtensions]::ExtractToFile($entry, $target)
        }
        if ((Get-FileHash -LiteralPath $target -Algorithm SHA256).Hash -ine $asset.sha256) { throw "SHA256 mismatch: $($asset.path)" }
    }
} finally {
    $archive.Dispose()
}
```

| 制品 | 用途和获取方式 |
| --- | --- |
| A1_10h 轨迹与逐秒车辆计数 | MAPPO、Informer 样本制备和 GA 快照共用。恢复到 `data/sumo/scenario_A_3x3/traffic/A1_10h/trajectories/vehicle_trajectories_10h.csv` 与 `statistics/vehicle_count_per_second.csv`（相对于同一个 `A1_10h` 目录）。对应 `run_metadata.json` 已随仓库提供。重新采集仅用于新的实验，流程见下节。 |
| 冻结划分、回合计划、校准任务与缓存统计 | 回合计划位于 `results/model2/A1_10h/mappo/episode_plan.json`。冻结校准任务、历史阈值来源及 10/8 MHz 候选统一位于 `results/model2/A1_10h/calibration/`。候选参考时延、阈值与训练统计须经审核并正式发布。 |
| Informer XY 统计和权重 | MAPPO 推理需要 `data/model2_preparation/A1_10h_stage6/informer/training_xy_statistics.json` 与 `results/model2/A1_10h/informer/informer_best.pt`，权重须和 `informer_best.pt.sha256.json` 匹配。正式权重优先从冻结制品包获取。独立实验的重训入口见 `simulation_runner.py train-informer --help`。 |
| Informer NPZ | 仅保留 `train.npz` 供 Informer 重训和训练输入检查。正式推理读取冻结 XY 统计与预训练权重，不读取 NPZ。样本准备入口见 `simulation_runner.py prepare-informer-data --help`。 |
| 车辆任务 JSONL | `data/tasks/3-3-grid/10h/` 保存全时段任务和来源清单。旧 A1 的 GA 快照仍按原归档规则只读校验。MAPPO 在线任务沿用回合种子，参考时延校准使用独立校准批次。 |

恢复制品后，在项目根目录和 `adaptive_cache_mec` 环境运行只读预检。根据用途选对应命令。

```powershell
python -B -X utf8 simulation_runner.py validate --config config/project_config.json --for-mode train
python -B -X utf8 simulation_runner.py validate --config config/project_config.json --for-mode ga
```

检查输出中的 `ready`、`issues` 和 `warnings`。预检读取已登记的输入与摘要，不训练、不生成数据、不执行 GA 搜索。A1_10h 当前仍标记为开发候选数据。

### A1 轨迹生成依赖与冻结回放

`generate-network` 从场景 A 的 `network_config.json` 合成路网。`generate-a1-demand` 提供稳定流预览和定点校准。其 `preview_files` 只登记 `A1_od_summary.csv`。这份表是预览输出，也是校准和 10 小时路线制备共用的 132 对 OD 输入。预览路线 `A1_preview.rou.xml` 由稳定流配置的 `demand_route_output` 登记，供 `A1.sumocfg` 使用。预览和校准会写入来源目录，应在独立实验副本内运行。

10 小时候选采集由 `generate-a1-10h` 负责。该入口读取场景路网、`A1_stable` 需求模块、交通及 SUMO 配置、OD 表、预览路线和诊断配置。外置来源包可通过 `--a1-stable-dir` 指定，其交通配置须指向同一场景路网。以下命令只读核对数据输入、工具版本及需求模块的语法和固定参数。

```powershell
python -B -u -X utf8 simulation_runner.py generate-a1-10h --check-inputs
```

只读检查核对实际数据输入的 SHA256，并给出两份当前维护源码的 SHA256。历史源码摘要随冻结制品留作来源记录。交通配置只有已登记的预览清单迁移可以按语义一致通过。A1_10h 的使用范围为固定冻结回放和开发候选用途，训练研究准入单独审核。

`--prepare-only` 在独立实验副本制备配置、trips 和路线，将路线制备摘要登记在 `run_metadata.json`。`--run` 消费已制备的路线并输出轨迹与逐秒计数。新生成的元数据在制备和采集阶段分别登记实际脚本 SHA256 与各自所在检出的 Git HEAD。脱离 Git 工作区的脚本仍记录实际文件 SHA256，Git 字段为空。已有冻结制品受防覆盖检查保护。使用 `verify-a1` 核验冻结轨迹和计数。训练、任务制备、Informer 和仿真按 `config/project_config.json` 读取冻结划分和回合计划。

下面的来源核验入口使用恢复的划分与回合生成规则，只在自动清理的临时目录重建划分、Informer 离线数组和回合计划，并与正式文件的 SHA256 比较。

```powershell
python -B -X utf8 -m tools.reproduce_frozen_a1_manifests
```
