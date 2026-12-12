# Adaptive Cache MEC

## 正式运行入口

在项目根目录使用 `adaptive_cache_mec` 环境。正式程序入口为 `simulation_runner.py`，唯一运行配置为 `config/project_config.json`。省略 `--config` 时使用同一文件。

[Windows 环境锁定清单](environment.lock.json)记录 Python、Conda 包的归档 SHA256 和 pip 安装清单的 SHA256。正式预检要求使用清单登记的 Conda 环境名称和包身份。训练检查点、Worker 启动和正式策略发布及加载都校验对应的环境摘要。

### 从头训练

正式训练前应确认 `validate --for-mode train` 显示 `ready=true`。预检核对冻结数据集、轨迹和划分身份；A1 的 `development_candidate` 来源说明随运行保留。当前有 6 个 RSU、2 架 UAV，RSU 覆盖半径为 300 m，上行带宽分别为 10/8 MHz。缓存采用节点—服务级剩余需求缺口 EMA 触发。[当前 v8 校准清单](results/model2/A1_10h/calibration/published_v8_node_service_unmet_demand_300m/calibration_manifest.json)。

```powershell
conda activate adaptive_cache_mec
python -B -u -X utf8 simulation_runner.py train --config config/project_config.json --rollout-workers 2
```

以上命令从冻结计划的第一回合初始化。正式训练执行 496 个 TRAIN 回合，每 4 回合采集同一版本策略的经验并调用一次现有 PPO 更新，共 124 次更新机会；每 8 回合保存完整的 `batches/batch-XXXXXX/training_checkpoint.pt`，共 62 个周期性检查点。无有效缓存经验时跳过梯度更新，但周期检查点仍保存完整状态。各 4 回合批次日志独立提交；中断恢复从最近的 8 回合检查点进入新运行目录，中间已提交但无检查点的批次不进入续训谱系。每 128 个 TRAIN 回合及最终回合，使用冻结的 20 个 DEV 回合确定性评价，以平均归一化时延选出最佳策略；该评价不更新网络，也不使用独立 EVALUATE 数据。显式提供 `--resume-train-checkpoint` 才进入训练恢复。运行输出保存在 `results/model2/A1_10h/<run_id>/`。

训练默认保存回合汇总、紧凑时隙指标、任务与求解快照摘要、PPO 更新和批次边界。最佳 DEV 策略保存在 `mappo_selection/best-episode-*/cache_policy_best.pt`，`mappo_selection/best.json` 指向当前最优；完成全部训练后仍保存 `mappo_formal/cache_policy_final.pt`，并自动生成训练曲线。绘图失败不会影响已保存的模型和检查点。`--auto-plot` 可额外在每个已提交批次后刷新曲线。需要完整求解输入、求解阶段、链路、缓存事件或 UAV 候选记录时，加 `--diagnostics`。也可独立运行 `plot-training-results --run-dir results/model2/A1_10h/<run_id>`。图保存于运行目录的 `figures/`，原始值、尾随算术平均及窗口说明保存于 `plot_data/`；默认窗口为 20 个 Episode 和 5 次实际 PPO 更新。

### 开发回放与独立评价

先运行只读预检。

```powershell
python -B -X utf8 simulation_runner.py validate --for-mode run
python -B -X utf8 simulation_runner.py validate --for-mode evaluate --policy-checkpoint results/model2/A1_10h/<run_id>/mappo_formal/cache_policy_final.pt
```

独立评价需明确指定策略。当前 `runtime.policy.checkpoint_path` 为空；`evaluate` 可用 `--policy-checkpoint` 指向已完成训练运行的最终策略，或 `mappo_selection/best.json` 所指的最佳 DEV 策略。两者均配有同目录的 `metadata.json`。开发回放 `run` 使用正式配置中的策略路径。

正式策略加载核对训练参数、冻结回合计划、训练源码、Informer 制品、训练环境和模型结构。发布时的原始配置 SHA256 用于追溯来源。登记策略路径和开发回合时，训练参数身份保持一致。缺少身份字段的早期发布物无法通过此校验。

`run` 从 `runtime.execution.episodes_by_mode.run` 读取冻结开发任务归档的前 60 秒（22201–22260 s），任务和 Torch 种子均登记为 20261203。冻结计划中的 `selection` 20 个回合仅用于训练期间的固定 DEV 选模；独立最终评价使用 `evaluate` 的 20 个回合。两种回放默认保留任务分配、通信与计算时延、CPU 分配和命中率，均可用 `--diagnostics` 完整记录。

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
| `informer/` | 模型推理、训练、样本制备及选样诊断 |
| `preparation/` | 训练制品准备、冻结到达构建和 A1 轨迹校验 |
| `tools/` | 训练曲线绘图 |

参考项目以 `ChannelManager.run_simulation()` 组织帧循环，单独安排资源策略训练和结果输出。本项目由 `simulation_runner.py` 统一解析命令和执行准入，`experiments/execution.py` 分派已准入的实验，`experiments/system.py` 构造每个回合。TRAIN、RUN 和 EVALUATE 共用 `experiments/episode.py` 的回合执行，再由 `experiments/joint_slot.py` 协调缓存、UAV、实际卸载与环境提交。训练批次和最终策略保存由 `experiments/training.py` 编排，日志和可追溯制品由 `experiments/artifacts.py` 管理。

## 统一命令入口

| 类别 | 入口 |
| --- | --- |
| 正式实验 | `train` 负责固定 TRAIN 批次，`run` 负责开发回放，`evaluate` 负责独立评价 |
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

离线准备的 `reference-candidate --output <新候选文件>` 写出待审核的候选清单和当前来源指纹。`cache-statistics --output <新统计文件>` 写出 `statistics_by_node` 和 `provenance`，并在标准输出显示源码 SHA256 和服务顺序。两个入口保留已有制品。

新校准候选使用内部 `schema_version=3`，整份配置的 SHA256 用于记录生成来源，有效性由校准参数摘要、计算源码和冻结输入决定。策略路径、回合编排和输出目录的变更不影响候选可用性。历史候选和已发布参考制品继续按原登记口径校验。

城市参考值发布使用唯一正式配置 `config/project_config.json`。审批后执行 `prepare-run-inputs reference-calibration --publish-urban`，同时传入 `--approved-candidate-sha256` 和 `--cache-trigger-policy`。触发策略可选 `hit-level`（命中率水平触发）或 `hit-or-gap-rising-edge`（命中率或供给缺口的联合上升沿）。发布直接读取通过身份核验的候选数值，保存批准记录和发布时配置快照。

当前前瞻求解模式为 `adaptive_greedy_kkt`。`full_ga` 留作独立对照。训练边界检查点严格绑定源码、输入、冻结计划及运行环境。

新运行每 4 回合把已结算日志发布到 `batches/batch-<累计训练回合数>/`，每第 2 个批次再写入完整检查点。目录中的 `commit.json` 记录提交边界、策略指纹和文件哈希。正式曲线读取已提交批次；续训从最近完整检查点恢复，可把运行目录或该检查点路径传给 `--resume-train-checkpoint`。中断的候选批次保留在 `*.pending`，不作为续训入口。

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
| Informer NPZ | `train.npz` 和 `development.npz` 供 Informer 重训与离线样本检查。MAPPO 使用清单的样本摘要和已训练权重。独立实验的样本准备入口见 `simulation_runner.py prepare-informer-data --help`。 |
| 冻结任务 JSONL | `data/model2_preparation/task_arrivals/model2_a1_gaB_20261203_v1/` 中的 `task_records.jsonl` 与 `dataset_manifest.json` 用于登记的 GA 快照复验和开发回放。正式 MAPPO 训练按回合计划使用轨迹与冻结随机种子生成当槽任务。参考时延重校准使用另行登记的校准任务批次。 |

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
