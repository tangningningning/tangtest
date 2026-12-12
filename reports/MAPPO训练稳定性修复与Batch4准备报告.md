# MAPPO 训练稳定性修复与 Batch4 准备

## 范围与原始证据

本轮只分析已有 `results/model2/A1_10h/20261211T145318Z-8db106a4/` 的 Batch=2 运行，读取 248 个 `training.jsonl`、496 个 `episodes.jsonl`、对应 `slots.jsonl` 和第 496 回合完整检查点；未启动训练、DEV 仿真或 EVALUATE。历史检查点为 schema 2，记录 496 回合、248 次实际 PPO 更新、8 个 Actor 优化器、Critic 优化器和 Python/NumPy/Torch 随机状态。最终策略元数据标注 `formal_final`、Batch=2、496 回合、248 更新。旧 Actor/Critic 学习率均为 0.0003，最大 PPO Epoch=10，梯度裁剪阈值 0.5，GAE λ=1；旧 Actor Loss 确实是有效项求和后除以 Episode 数。旧 KL 是每个 Epoch 的 Actor 更新前概率统计，并非更新后停止依据。

旧日志全部 2,480 个 Epoch 的全局 ApproxKL 均值 0.00973、P95 0.03329、最大 0.26064；按 Epoch 取最大 Actor KL，1,034 个 Epoch 超过 0.02。全局 Clip Fraction 均值 0.05452、P95 0.15278；Actor 梯度范数为裁剪前值，多个节点远超 0.5，源码已调用 `clip_grad_norm_`。前 62 次更新的最大 Actor KL 均值 0.00925、超阈值 85/620；末 62 次分别为 0.09241、415/620。Actor KL 的历史 P95/最大值：

| Actor | KL P95 | KL 最大 | Clip Fraction P95 | 梯度范数 P95 |
|---|---:|---:|---:|---:|
| RSU:R00 | 0.0568 | 0.6286 | 0.2294 | 306.52 |
| RSU:R01 | 0.0136 | 1.1166 | 0.1964 | 119.54 |
| RSU:R02 | 0.0880 | 1.0621 | 0.1880 | 206.43 |
| RSU:R20 | 0.0239 | 0.2303 | 0.2091 | 146.07 |
| RSU:R21 | 0.0268 | 0.2406 | 0.3077 | 171.25 |
| RSU:R22 | 0.0098 | 0.0308 | 0.1565 | 85.19 |
| UAV:U0 | 0.0436 | 0.8823 | 0.1947 | 257.72 |
| UAV:U1 | 0.0265 | 0.8302 | 0.1852 | 123.17 |

## 实际修改

| 文件 | 修改与原因 |
|---|---|
| `training/cache_mappo_training.py` | Actor 样本仅计可行配置数大于 1、实际动作前缀掩码有分叉、旧动作对数概率小于 0 的事件；各 Actor 损失对自己的有效样本取均值。团队 GAE 原值不变，只对至少一个 Actor 有效的事件统一估计均值/标准差，近零方差时将策略优势置零；Critic 目标不归一化。每个 Epoch 更新后按原观测序列和原动作重放 LSTM，逐 Actor 计算 KL、比率最大/P95、Clip Fraction；任一有效 Actor 的 KL 大于 0.02 即停止后续 Epoch。新增优势原始/归一化统计、实际 Epoch、Explained Variance、非有限损失/梯度保护。 |
| `config/project_config.json` | 唯一 Batch 参数从 2 调为 4；Actor LR 从 0.0003 调为 0.0001；Critic LR 保持 0.0003；新增 `target_kl=0.02` 和固定 DEV 间隔 128 回合。496 回合、60 时隙、PPO 最大 10 Epoch、Clip=0.2、梯度裁剪 0.5、8 回合检查点间隔均未改。 |
| `core/system_configuration.py` | 冻结计划必须有独立 `selection` 列表并匹配数据划分清单；选模回合必须属于 `development`，与 TRAIN 分离，种子/窗口合法。正式策略加载现在接受同样严格校验的 `formal_best_dev`。 |
| `experiments/system.py`、`experiments/training.py` | DEV 回合按冻结 20 个任务和固定种子执行确定性缓存策略，不回传梯度、不进入 PPO 经验。第 128、256、384、496 回合在完整检查点后各评价一次；唯一选模目标为全 DEV 时隙平均归一化任务时延，另记系统效用、实际命中率、Cloud 比例、缓存更新、UAV 移动成本。改进时保存带训练/数据/策略指纹及批次信息的 `cache_policy_best.pt` 和 sidecar；`best.json` 指向当前最优。最终完整检查点及 `cache_policy_final.pt` 仍独立保留。恢复训练时读取已有 Best 指针，若检查点边界的 DEV 评价尚未完成则补做。 |
| `training/mappo_checkpoint.py`、`training/mappo_monitoring.py` | 将固定 DEV 清单与频率纳入训练身份；复用现有缓存与 UAV 监控，补足服务部署节点时隙频率、节点配置直方图、每次配置变化的增删数、候选被效用拒绝数、UAV 预测/控制状态及无有效预测回退次数。 |
| `README.md`、`tests/test_targeted_regressions.py` | 同步 Batch4/DEV 选模说明，并将已废弃的终止检查点测试更新为不支持的阶段校验。工作区原有的 `experiments/execution.py`、`training/batch_results.py`、`tools/plot_training_results.py` 的 Batch2 周期检查点改动也随代码提交保留；本轮未改算法。 |

有效 Actor 样本口径以**已采集策略**的可行集合、动作前缀掩码及概率为准；单一可行配置和数值上概率为 1 的确定性动作不产生 Actor 梯度。Critic 仍使用所有缓存事件。`ApproxKL` 使用更新后同批次、同动作的 `mean(exp(logπ_new−logπ_old)−1−(logπ_new−logπ_old))`，只计有效 Actor 样本；达到阈值的本轮更新已完成，停止的是剩余 Epoch。

## 历史 Cache、UAV 与运行效率

旧运行共 27,949 次缓存触发，其中 8,749 次提交、17,379 次候选因效用未改善被拒绝、1,821 次策略保持缓存；在实际提交/拒绝的提案中拒绝比例 66.51%。现有回合监控累计 31,299 次节点配置变化、37,923 次服务新增、44,368 次删除、32,396 次 8 秒内反向服务变化、44,487 次 20 秒内反向变化。这些服务变化计数不等于全局配置更新数。旧训练紧凑时隙日志没有完整逐节点缓存向量，因此旧运行的各服务部署频率、节点配置分布和每次变更的精确增删数无法可靠重建；新监控会直接从本回合已结算内存行记录。

UAV 控制触发 29 次，29 个区间有非零移动，总距离 370.28 m，累计移动成本 24.69；有实际移动的下个时隙效用差值均值 −0.0843，仅 5/29 为正。记录到 524 个预测增益值，均值 0.0052，其中 27 个为正；旧日志没有逐次预测状态/回退分类，不能据此认定每次触发都得到有效预测。UAV 仍由独立预测控制器负责，不是 MAPPO 的直接移动动作；本轮未改其成本和搜索。

496 回合墙钟耗时合计约 6.20 小时，平均每回合 45.0 秒，P95 约 94.2 秒。最长 10 个回合如下；`uav_lookahead` 已包含在 `uav_control` 中，不应二次累加：

| 历史回合 | 墙钟秒 | 主要阶段（秒） |
|---|---:|---|
| batch-38-episode-2 | 261.4 | cache 131.5；actual_ga_kkt 76.0；uav_control 52.7 |
| batch-37-episode-2 | 257.9 | uav_control 198.4；cache 37.7 |
| batch-39-episode-1 | 203.0 | cache 79.8；uav_control 79.3 |
| batch-40-episode-1 | 179.6 | uav_control 75.6；cache 66.8 |
| batch-41-episode-1 | 170.3 | cache 77.2；uav_control 47.4 |
| batch-39-episode-2 | 170.2 | uav_control 66.2；cache 65.6 |
| batch-227-episode-2 | 169.8 | uav_control 139.1；cache 18.7 |
| batch-38-episode-1 | 169.7 | cache 86.2；actual_ga_kkt 47.0 |
| batch-7-episode-2 | 163.9 | uav_control 87.1；cache 45.2 |
| batch-8-episode-1 | 155.8 | cache 63.0；uav_control 50.6 |

全程主要阶段累计：`uav_control` 8,989 秒、`cache` 8,178 秒、`actual_ga_kkt` 4,925 秒，通信/环境读取远低于这些阶段。长尾主要落在 UAV 前瞻搜索和缓存候选效用评价；本轮未重构求解器。20 个固定 DEV 回合按旧平均 45 秒估算约 15 分钟/次，四次约 1 小时，约为旧 TRAIN 回合仿真时长的 16%；实际新训练耗时需以后续运行记录为准。

## 定向验收与剩余事项

- `validate --for-mode train --train-episodes 496`：`ready=true`、`issues=[]`；冻结计划仍为 496 个 TRAIN、20 个 DEV、20 个独立 EVALUATE 回合。Batch4 对应 124 次外层 PPO 更新机会、62 次周期性完整检查点。
- 构造的非退化双回合 PPO 样本：有效数 2、优势归一化标准差约 1，更新后单 Actor KL 超过极小验证阈值时实际执行 1 个 Epoch；单一可行配置样本有效数 0、Actor 梯度步数 0、Critic 仍可更新。
- 临时目录内的完整训练检查点保存/恢复保留回合数和 PPO 计数；第 128 回合 Best DEV 策略经现有 `load_policy(require_formal=True)` 严格加载且网络指纹一致。临时目录自动清除。相关现有单测 1 项通过；修改文件导入检查及 `git diff --check` 通过。
- 未运行任何正式 DEV 回合或正式训练，因此 Best 文件的完整仿真生成路径尚待下一轮训练实际验证。历史紧凑日志无法补回逐节点缓存配置和预测回退明细。准入仍提示原始交通数据标记为 `development_candidate`，这是既有数据来源声明，并非本轮新错误。
- 当前分支 `main` 的代码提交 `b1e4cc8` 已推送到 `origin/main`；本报告亦随本轮交付同步。未提交训练数据或模型产物，历史 Batch2 目录保留供研究复核。
