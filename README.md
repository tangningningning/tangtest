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

### A1 轨迹生成依赖

训练回放读取冻结的 A1 轨迹。只有准备或重新生成 SUMO 轨迹时，才需要原始 `A1_stable` 来源包，包含需求生成器、交通及 SUMO 配置、OD 预览、路线预览和诊断配置。该来源包由实验人员提供。默认路径为场景的 `traffic/A1_stable`。外置来源包可通过 `--a1-stable-dir` 指定，其交通配置应指向项目使用的场景路网。以下检查只列出输入及缺失项，不启动 SUMO。

```powershell
python -B data/sumo/scenario_A_3x3/traffic/A1_10h/scripts/generate_A1_10h.py --check-inputs
```

`--prepare-only` 生成配置及路线，`--run` 消费已准备的路线并输出轨迹。两个入口沿用冻结来源核验及防覆盖检查。
