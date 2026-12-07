# Adaptive Cache MEC

## 正式 MAPPO 训练

在项目根目录运行。

```powershell
conda activate adaptive_cache_mec
python -B -u -X utf8 simulation_runner.py train --config config/project_config.final_candidate.json --rollout-workers 2
```

`simulation_runner.py` 管理训练入口和运行目录，正式配置在 `config/`，数据在 `data/`，输出保存在 `results/model2/A1_10h/`。

| 目录 | 职责 |
| --- | --- |
| `core/` | 项目配置解析、正式预检、拓扑及任务参考参数初始化 |
| `training/` | Actor/Critic、PPO 回合和更新、Worker、批次状态及实时监控 |
| `simulation/` | 时隙环境、轨迹回放、任务生成与请求历史 |
| `network/` | 拓扑、上行链路、城市传播和协同特征 |
| `optimization/` | GA、边缘/Cloud KKT、求解快照 |
| `uav/` | 移动控制、候选筛选、目标优化、贪心前瞻与代理评分 |
| `informer/` | 模型推理、训练、样本制备及选样诊断 |
| `preparation/` | 训练制品准备、冻结到达构建和 A1 轨迹校验 |
| `tools/` | 训练与开发集绘图 |

## 离线工具入口

从项目根目录查看参数。

```powershell
python -B -m preparation.prepare_run_inputs --help
python -B -m preparation.prepare_task_arrivals --help
python -B -m preparation.verify_a1 --help
python -B -m informer.prepare_informer_data --help
python -B -m informer.informer_training --help
python -B -m tools.plot_training_results --help
```

正式训练省略 `--config` 时默认使用 `config/project_config.final_candidate.json`。运行配置会记录 `adaptive_greedy_kkt`。`full_ga` 留作独立对照。训练边界检查点严格绑定源码、输入、冻结计划及运行环境，源码版本或配置不同需要通过原有兼容性核验。

新运行把已结算日志和训练检查点发布到 `batches/batch-<累计训练回合数>/`。该目录的 `commit.json` 记录提交边界、策略指纹和文件哈希。正式曲线只读取这些批次，历史运行仍按原边界文件统计。续训可把新运行目录或具体批次内的 `training_checkpoint.pt` 传给 `--resume-train-checkpoint`。中断的候选批次保留在 `*.pending`，相应 DEV 策略独立保存在 `evaluation_strategies/`。这两类文件均不作为续训入口。

## 外置数据与制品

GitHub 仓库不包含全部大型实验制品。从实验人员保存的冻结制品包恢复到项目对应路径，按 [制品清单](data/artifact_inventory.json) 核对文件相对路径、大小和 SHA256。清单覆盖主要轨迹和模型制品，其他配置指定的依赖以对应清单、权重侧车或正式预检为准。

| 制品 | 用途和获取方式 |
| --- | --- |
| A1_10h 轨迹与逐秒车辆计数 | MAPPO、Informer 样本制备和 GA 快照共用。恢复到 `data/sumo/scenario_A_3x3/traffic/A1_10h/trajectories/vehicle_trajectories_10h.csv` 与 `statistics/vehicle_count_per_second.csv`（相对于同一个 `A1_10h` 目录）。对应 `run_metadata.json` 已随仓库提供。重新采集仅用于新的实验，流程见下节。 |
| 冻结划分、回合计划、缓存统计和校准制品 | 正式 MAPPO 需要 `split_manifest.json`、`results/model2/A1_10h/mappo_preparation/episode_plan.json`，以及 `results/model2/A1_10h/urban_calibration/` 内的 `cache_statistics.json`、`service_reference_delays.json`、`calibration_manifest.json` 和 `calibration_task_manifest.json`。按当前正式配置恢复对应版本。 |
| Informer XY 统计和权重 | MAPPO 推理需要 `data/model2_preparation/A1_10h_stage6/informer/training_xy_statistics.json` 与 `results/model2/A1_10h/informer_v1/informer_best.pt`，权重须和 `informer_best.pt.sha256.json` 匹配。正式权重优先从冻结制品包获取。确需重训时，用 `python -B -m informer.informer_training train --config <新实验配置>`，配置必须关联对应的样本和新输出目录。 |
| Informer NPZ | `train.npz` 和 `development.npz` 供 Informer 重训与离线样本检查。MAPPO 读取清单的样本摘要和已训练权重，不读取 NPZ 本体。生成新样本用 `python -B -m informer.prepare_informer_data --manifest <新实验的划分清单>`，制品与清单保存在同一父目录。 |
| 冻结任务 JSONL | `data/model2_preparation/task_arrivals/model2_a1_gaB_20261203_v1/` 中的 `task_records.jsonl` 与 `dataset_manifest.json` 用于登记的 GA 快照复验及消费该归档的开发运行。正式 MAPPO 训练和开发选模按回合计划使用轨迹与冻结随机种子生成当槽任务。参考时延重校准用的是另行登记的校准任务批次。新 GA 到达批次可用 `python -B -m preparation.prepare_task_arrivals --config <新实验配置>` 生成，要求不同的任务数据集 ID。 |

恢复制品后，在项目根目录和 `adaptive_cache_mec` 环境运行只读预检。根据用途选对应命令。

```powershell
python -B -X utf8 simulation_runner.py validate --config config/project_config.final_candidate.json --for-mode train
python -B -X utf8 simulation_runner.py validate --config config/project_config.final_candidate.json --for-mode ga
```

检查输出中的 `ready`、`issues` 和 `warnings`。预检读取已登记的输入与摘要，不训练、不生成数据、不执行 GA 搜索。A1_10h 当前仍标记为开发候选数据。

### A1 轨迹生成依赖

训练回放读取冻结的 A1 轨迹。准备或重新生成 SUMO 轨迹需要原始 `A1_stable` 来源包，包含需求生成器、交通及 SUMO 配置、OD 预览、路线预览和诊断配置。该来源包由实验人员提供。默认路径为场景的 `traffic/A1_stable`。外置来源包可通过 `--a1-stable-dir` 指定，其交通配置应指向项目使用的场景路网。以下入口只读核对路径、内容和版本，外部生成器仅作静态检查。

```powershell
python -B data/sumo/scenario_A_3x3/traffic/A1_10h/scripts/generate_A1_10h.py --check-inputs
```

`--prepare-only` 生成配置及路线，`--run` 消费已准备的路线并输出轨迹和逐秒计数。两个入口沿用冻结来源核验及防覆盖检查。已有冻结轨迹、NPZ、权重和任务 JSONL 需要恢复原始版本，新的制备结果应使用独立路径。
