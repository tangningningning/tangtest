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

SUMO 场景的三个数据生产脚本保留在原数据子目录。训练边界检查点继续严格绑定源码、输入、冻结计划及运行环境。目录迁移改变了部分源码摘要，旧训练检查点需满足原身份校验条件才能续训。
