# MAPPO 正式训练最终收尾报告

## 正式流程与参数

正式调用链现为 `TRAIN → 每 4 回合一次 PPO 外层更新机会 → 每 8 回合正式完整检查点 → 496 回合结束保存 cache_policy_final.pt → 另行运行独立 EVALUATE`。已删除 `experiments/training.py` 中固定 DEV 执行、每 128 回合选模、Best 指针/策略生成、恢复时补做 DEV 等代码；`core/system_configuration.py` 的训练准入不再要求冻结计划有 `selection` 列表，正式策略加载只接受 `formal_final`。独立开发回放 `run` 也已退出正式命令及环境构造入口。历史 20 个 selection 样本和开发数据文件保留，不进入 TRAIN。正式训练源码不存在 `cache_policy_best.pt`、`best.json` 或 `formal_best_dev` 的生成/加载路径。Informer 自身验证未改。

`config/project_config.json` 的唯一 MAPPO Batch 参数是 **4**；冻结计划 **496 回合 × 60 时隙**，因此有 **124 次 PPO 外层更新机会**。Actor/Critic 学习率为 `0.0001/0.0003`，最大 PPO Epoch 10、PPO Clip 0.2、梯度裁剪 0.5、Target KL 0.02、GAE λ 1.0、正式检查点间隔 8 回合。Advantage 归一化开启，Return/Value 目标保持原尺度；本轮未改奖励权重或其他系统/求解参数。

每个 4 回合批次均原子提交日志、网络/优化器/随机状态。第 8、16、…、496 回合生成 `training_checkpoint.pt`，共 **62 个周期检查点**；中间的第 4、12、…、492 回合保存同一恢复载荷为 `recovery_checkpoint.pt`。这是避免重新执行已提交 4 回合的必要恢复状态，并非选模策略。恢复读取最新已提交状态并校验批次日志哈希、网络指纹、Episode/PPO 计数；Actor、Critic、各优化器、Python/NumPy/Torch RNG 均在载荷中。LSTM 每个 Episode 从零隐藏状态开始，长期状态由网络参数及随机状态恢复，不跨 Episode 保存隐状态。第 496 回合只发布 `mappo_formal/cache_policy_final.pt` 及元数据，独立 EVALUATE 必须显式指定这一文件。

## PPO 稳定性

每个 Actor 的有效策略样本须同时满足：可行缓存配置数大于 1、已采集动作的前缀掩码有真实分叉、旧对数概率小于 0。Actor 损失对各自有效样本取均值；无有效样本的 Actor 不更新。Critic 使用全部已结算缓存事件，损失除以有效事件数。团队事件 GAE 原公式不变，仅用至少一个 Actor 有效的事件估计统一 Advantage 均值/标准差；近零方差置零，原始 Critic 价值目标不归一化。结构化日志记录归一化前后统计、逐 Actor 有效样本及梯度步数、Explained Variance、比率最大/P95、Clip Fraction、Entropy 和实际 Epoch。

每个 Epoch 的 Actor 和 Critic 均先执行 `clip_grad_norm_` 再调用各自优化器的 `step()`，非有限损失/梯度会明确报错。更新后对同一观测序列、原动作及掩码重新计算 LSTM 策略概率和逐 Actor ApproxKL。停止条件保留目标 **0.02**，同时要求该 Actor 至少 **30 个真正有效事件**、覆盖 **2 个独立 Episode**，且各有有效样本的 Episode 的平均 KL 均超过目标；不足时记录 `kl_insufficient_samples_by_node`，不凭极少样本中止全部 Actor。30 是保守的大样本诊断门槛，不改变目标 KL，也不影响 Actor 梯度资格。没有额外熵奖励。

按历史 Batch=2 原始 `training.jsonl` 两两合并为 124 个 Batch=4 窗口，旧口径每 Actor 的最小样本数为 RSU:R00/01/02/20/21/22 = **65/93/35/109/166/102**，UAV:U0/U1 = **91/58**。这些是旧版“有触发即计数”指标，会包含退化动作，**不能**当作新口径的真实样本数；下一轮将直接记录新口径及不足状态。定向构造样本检验：2 个有效事件时不触发全局 KL 停止并记样本不足；4 个 Episode 合计 40 个有效事件时，更新后 KL 超验证阈值可在第 1 个 Epoch 停止；单一可行动作不产生 Actor 梯度。

## Reward 与研究目标

实际每时隙团队效用为 `0.5 × 预期缓存命中率 − 0.5 × 平均归一化任务时延 − 0.005 × 缓存更新成本 − 0.1 × 上一时隙实际 UAV 移动成本`，所有 Actor 使用同一团队奖励和事件 GAE。历史 496 回合、29,760 时隙原始日志重算的四项累计贡献依次为 **+12,828.496、−10,549.000、−189.615、−2.469**，合计效用 **2,087.412**；逐时隙公式重构残差为 0。缓存成本只在实际更新时产生，移动成本作为下一时隙的上一实际移动成本计入，没有发现代码层面的重复扣罚或时延奖励方向错误。

历史 Episode Reward 与平均归一化时延的 Pearson 相关系数为 **−0.9678**，方向一致；相邻 Episode 中有 34 次两者同时下降，但场景/任务不同，不能据此判定同一策略下的目标矛盾。正式研究目标强调归一化时延，而当前数学效用还奖励预期命中率并惩罚缓存/UAV 成本；这些项可能使 Reward 排序与单独时延排序不同。这是既定目标权衡，不属于实现错误，本轮未调整公式或权重。Episode 日志新增四项 Reward 分量及求和一致性检查。

## UAV、Cache 与耗时

历史日志显示 UAV 控制触发 29 次、非零移动 29 次、距离 370.28 m、累计移动成本 24.685；有实际移动的下一时隙效用差均值 −0.0843，仅 5/29 为正。记录的 524 个预测增益均值 0.0052。旧紧凑日志未存每次预测状态/回退原因，无法准确补算无有效预测及回退次数；新回合监控已记录这些状态。相邻时隙效用差不是移动因果收益，缺少同任务/信道条件下的**无移动反事实对照**，本轮不据此改 UAV 控制器。

历史缓存候选中 8,749 次提交、17,379 次因效用不改善被拒绝、1,821 次保持原配置；实际提案的效用拒绝比例为 66.51%。服务级反向变化在 8/20 秒内分别累计 32,396/44,487 次。旧紧凑日志没有逐节点缓存配置向量，不能可靠重建历史节点—服务部署分布或逐次增删。新监控直接从已结算时隙记录各节点服务频率、配置直方图、每次变更增删数、服务驻留时间与终点截尾段、反向变化及候选效用拒绝比例；未改条件二元动作空间、掩码或效用函数。

历史平均 Episode 耗时约 45 秒，最慢 261.4 秒；累计 `uav_control` 8,988.7 秒、`cache` 8,177.9 秒、`actual_ga_kkt` 4,925.2 秒，是主要耗时位置。`uav_lookahead` 包含在 `uav_control` 内，不能重复加总。未发现足以安全删除的同输入重复求解，本轮未重构求解器。

## 独立评价、绘图与验证

EVALUATE 只能加载覆盖完整 496 回合的 `formal_final` 策略，使用冻结的 20 个 `evaluate_2h` 回合，不进行梯度更新或选模。输出补齐：按时隙平均的归一化时延和普通任务时延、按全部任务加权的平均完成时延、从全部任务实际完成时延计算的 P95、命中率、Cloud 比例、系统效用、缓存更新、UAV 距离/成本及按时隙平均的节点 CPU/边缘带宽/Cloud 上传利用率。每 Episode 的归一化时延仍取实际 GA-KKT 目标值，未重定义数学口径。本轮未运行 EVALUATE。

绘图入口仍为 `python simulation_runner.py plot-training-results --run-dir <训练运行目录>`。前 7 类系统性能图以 Episode 为横轴，Actor/Critic Loss、ApproxKL、Clip Fraction、Entropy、有效 Actor 样本、实际 PPO Epoch、Explained Variance 共 8 类以实际 PPO Update 为横轴；共 15 类，原始线和平滑线同时保留，无 DEV 图。绘图失败不影响训练检查点或最终模型。

定向检查：Conda `adaptive_cache_mec` 下源码导入通过；`validate --for-mode train --train-episodes 496` 返回 **`ready=true`、`issues=[]`**；CLI 对 `run` 开发回放命令给出无效模式错误；移除 `selection` 列表的临时冻结计划仍可被训练计划读取器接受；无效/少样本/足量样本 KL 检查通过；临时目录内第 4/8 回合恢复状态均能还原计数和网络；最终模型经现有 `load_policy(require_formal=True)` 严格加载；现有相关单测、缓存监控接口、绘图字段/入口及 `git diff --check` 通过。所有临时目录自动清除；未运行训练、DEV 或完整 EVALUATE。准入仍提示历史交通数据来源标记为 `development_candidate`，该声明未被改写。

本轮修改涉及 `README.md`、`config/project_config.json`、`core/system_configuration.py`、`simulation_runner.py`、`experiments/{episode,execution,system,training}.py`、`training/{batch_results,cache_mappo_training,mappo_checkpoint,mappo_monitoring}.py`、`tools/plot_training_results.py`。代码提交 **`cba358f`** 与批次恢复提交 **`0e33f00`** 已推送 `origin/main`；本报告及独立开发入口清理随本轮交付同步。历史 Batch=2 运行、模型和冻结 DEV 数据均未删除或提交。
