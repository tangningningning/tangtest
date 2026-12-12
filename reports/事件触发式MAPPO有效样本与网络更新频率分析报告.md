# 事件触发式 MAPPO 有效样本与网络更新频率分析报告

**分析时间：** 2026-12-11 23:04（中国标准时间）
**项目：** adaptive_cache_mec，Model 2 / A1_10h
**训练运行：** results/model2/A1_10h/20261211T132413Z-8e83fb6d
**证据标记：** 【实测】完整提交批次的日志或检查点；【源码推导】当前训练代码的调用关系；【估算】按当前计划外推，未来运行结果可能变化。

## 摘要结论

1. 【实测】本次分析使用 6 个已原子提交的批次，覆盖 Episode 1—48、2,880 个时隙。Episode 49—56 所在的 batch-000056.pending 未读取。
2. 【实测】48 个 Episode 共产生 2,773 个全局缓存事件，因此 Critic 有 2,773 个有效样本。8 个 Actor 合计有 16,842 个有效策略样本；每个已触发事件都会为 8 个 Actor 调用一次动作配置，但没有本地可选服务的 Actor 只得到确定性“保持原配置”动作，不形成策略损失样本。
3. 【实测】当前运行的 Batch=8 每个更新批次中，各 Actor 有效样本最少 275、最多 435；6 个批次均有 8 个 Actor 的有效样本。每个 Critic 批次有 456—467 个事件样本。
4. 【源码推导 + 检查点核实】每次外层 PPO Update 执行 10 个 Epoch；每个 Epoch 中每个 Actor 和 Critic 各调用一次 optimizer.step()。截至 Episode 48，8 个 Actor 和 Critic 各已实际更新 60 步。若 496 回合按 Batch=8 完成，计划为 62 次外层更新、每个网络 620 步。
5. 【实测】末轮 ApproxKL 在 0.00192—0.00305，ClipFraction 为 1.23%—3.44%。KL 和 ClipFraction 会被无效 Actor 动作的零变化稀释，且代码没有 KL 提前停止。因此目前没有证据能把“小 KL”归因于 Batch=8。
6. 【离线分组】在 48 回合历史数据上重分组，Batch=4 时每个 Actor 每批样本最少 123、Critic 最少 224；Batch=2 最少分别为 38 和 108；Batch=1 最少分别为 10 和 49。三种分组均未出现零样本 Actor 批次或零样本 Critic 批次。它们只能说明历史样本规模和接口可运行性，不能代表策略按这些频率训练后的效果。
7. 建议 Batch=8 运行继续完成；已有的独立 Batch=2 运行也继续按计划收集。两个设置目前都没有空 Actor 批次证据，最终性能仍待完整运行结果。若完成这两个运行后仍需控制变量比较，Batch=4 是合理的下一候选。现有证据不足以确定最优 Batch。
8. 本报告形成时，工作树的未提交配置已显示 Batch=2、checkpoint_interval_episodes=8；但 Episode 48 检查点身份仍是 Batch=8、训练计划 496 回合。工作树配置的当前值不改变已启动运行的批次口径。
9. 【实测】另一个独立运行的快照为 Batch=2、496 回合；截至 23:04 已完成 Episode 1—8 的四个 PPO 更新，每个 Actor 实测 48—115 个样本、Critic 实测 113—118 个样本，没有空 Actor。它是早期可行性证据，不能据此比较两次运行最终性能。

## 1. 数据范围和运行状态

主要分析的 Batch=8 训练结果根目录为 results/model2/A1_10h/20261211T132413Z-8e83fb6d。只统计包含 commit.json 的完整批次目录：batch-000008、batch-000016、batch-000024、batch-000032、batch-000040 和 batch-000048。batch-000056.pending 是未完成批次，未打开其内容。另对独立 Batch=2 运行 results/model2/A1_10h/20261211T145318Z-8db106a4 的 batch-000002、000004、000006、000008 补充只读统计；batch-000010.pending 未读取。

批次发布协议在完整写入、同步和检查点校验后发布正式批次目录；本报告只用已发布目录中的 episodes.jsonl、slots.jsonl、training.jsonl 和 training_checkpoint.pt。提交与发布逻辑见 [batch_results.py](../training/batch_results.py#L39-L54) 和 [training.py](../experiments/training.py#L169-L217)。

工作树在报告撰写期间出现未提交差异；本分析没有编辑这些文件。除配置及身份字段外，训练边界、批次发布、监控和训练结果图表模块也有未提交修改：

- config/project_config.json：complete_episodes_per_batch 当前为 2，并新增 checkpoint_interval_episodes=8。
- core/system_configuration.py：增加检查点间隔必须为正数且为 Batch 大小整数倍的验证。
- experiments/training.py、training/batch_results.py、training/mappo_checkpoint.py：分离 PPO 批次更新边界与每 8 回合的检查点边界，并把检查点间隔纳入身份。
- training/cache_mappo_training.py：新增每 Actor/Critic 有效样本数、零样本 Actor 数和梯度步数计数；当前版本的 active-node 集合仍由相同的有效节点样本掩码确定。
- training/mappo_monitoring.py：调整 Actor Loss 的显示格式。
- README.md、experiments/execution.py、tools/plot_training_results.py：存在其他未提交修改。

这些差异涉及配置、批次发布和监控。核对的训练损失、动作掩码和每 Epoch 优化调用没有变化。Episode 48 的已提交检查点 identity.batch_size=8，identity.schedule.max_episodes=496；batch-000048 的配置快照也标识为 batch-6。故 Batch=8 实测仍对应已启动运行，不能将当前工作树 Batch=2 当成该运行已经切换为 2。当前工作树训练计划字段仍为 500 回合；活动运行检查点身份为 496 回合。独立 Batch=2 运行的快照记录 complete_episodes_per_batch=2、max_episodes=496，且使用新批次指标字段。

## 2. 经验收集和训练掩码

### 2.1 每个时隙与缓存事件的区别

【源码推导】每个时隙都会为 8 个节点运行 Actor 的 LSTM 编码器并记录本地输入和隐藏状态。没有全局缓存事件时，不采样缓存配置动作，也不向 Actor 或 Critic 添加事件级策略样本。LSTM 编码发生在 [cache_mappo_training.py](../training/cache_mappo_training.py#L133-L158)。

满足“未满足需求、本地 EMA 大于零、服务尚未缓存、服务可放入容量”等条件的节点形成本地候选集合。只要至少一个节点有可行动作，就发生一个全局缓存事件。事件发生时会为所有 8 个 Actor 生成配置动作：

- 有本地可行服务的节点至少有当前配置和一个可添加服务的配置，动作有随机策略概率，进入该 Actor 的有效样本掩码。
- 没有本地可行服务的节点只有一个候选配置，策略动作确定为当前配置，log-probability 为零，不形成 Actor 有效样本。
- 有效动作后来被效用门拒绝，或 Actor 选择保持当前缓存配置，仍保留已采样动作、旧 log-probability 和掩码，照常进入 Actor 损失。

事件动作和“已应用 / utility 拒绝 / 保持缓存”结果在 [cache_mappo_training.py](../training/cache_mappo_training.py#L161-L210) 中记录。Actor 的统计采用 slots.jsonl 中 cache_signal.eligible 的节点数，并与该实现的候选动作掩码定义核对；没有用 Cache 配置变化次数代替 Actor 样本。

### 2.2 Critic、LSTM 序列和同策略数据

【源码推导】每个全局缓存事件记录一个集中式 Critic 的全局状态和旧价值，因此 Critic 事件样本数等于全局缓存事件数。Critic 不使用全部 60 个时隙。全局 Critic 和各节点独立 LSTM Actor 的结构见 [cache_lstm_mappo.py](../training/cache_lstm_mappo.py#L49-L88) 和 [cache_lstm_mappo.py](../training/cache_lstm_mappo.py#L114-L153)。

每个 Episode 开始时 8 个 LSTM 隐藏状态初始化为零；Episode 结束即重置，不跨 Episode 延续。更新时每个完整 Episode 从序列起点重放 60 个时隙，再在事件位置计算策略 log-probability，见 [cache_mappo_training.py](../training/cache_mappo_training.py#L117-L131)、[cache_mappo_training.py](../training/cache_mappo_training.py#L296-L326)。Episode 不切成短序列。当前没有 Mini-batch 切分。

【源码推导】一个收集批次内所有 Episode 使用同一冻结策略指纹；批次结束后做一次 PPO 更新，随后策略版本改变。没有从旧批次经验回放。批次收集与更新边界见 [training.py](../experiments/training.py#L26-L78)。

### 2.3 奖励间隔和边界

GAE 在缓存事件序列上计算，事件间时隙奖励累积到对应事件转移；代码未使用可配置折扣因子 gamma，下一事件价值按系数 1 进入 TD 残差，相当于事件时间步 gamma=1；lambda_gae=1。相关逻辑见 [cache_mappo_training.py](../training/cache_mappo_training.py#L212-L248) 和 [cache_mappo_training.py](../training/cache_mappo_training.py#L261-L286)。

代码会记录首次缓存事件之前的 initial_reward，但事件 GAE 目标从事件区间奖励构造；首个事件之前的时隙奖励没有进入事件目标。这是当前目标构造的边界，报告不把它归因于 Batch 大小，也没有据此作额外训练结论。

## 3. 实际 PPO 参数

| 参数 | 已启动运行的实际值 | 训练中的作用与证据 |
| --- | --- | --- |
| 训练 Episode | 496 | 检查点训练计划 identity.schedule.max_episodes=496；运行快照覆盖正式启动参数。 |
| 每 Episode 时隙 | 60 | 每个 LSTM 序列保留完整 60 时隙。 |
| Batch Size | 8 个完整 Episode | 本运行快照和已提交检查点均为 8；当前工作树配置后来显示为 2。 |
| PPO Epochs | 10 | CachePPOTrainer 每次外层更新完整遍历当前批次 10 次。 |
| Mini-batch | 无 | 每轮按完整当前批次计算梯度；每个 Actor 和 Critic 各一次 optimizer.step()。 |
| Actor 数量 | 8 个独立 Actor | RSU:R00、R01、R02、R20、R21、R22，UAV:U0、U1。 |
| Actor LSTM 隐藏维度 | 128 | 当前网络参数 LSTM hidden size=128。 |
| Critic 隐藏维度 | 128 | 集中式 Critic 的 MLP 隐藏层 128。 |
| Actor / Critic 学习率 | 0.0003 / 0.0003 | 当前 PPO 参数和实际日志学习率均为 0.0003。 |
| Clip ratio | 0.2 | PPO 概率比裁剪 epsilon=0.2。 |
| 折扣因子 gamma | 无显式配置；事件转移中等价于 1 | TD 残差没有 gamma 系数。 |
| GAE lambda | 1.0 | 事件序列 GAE 使用 lambda=1。 |
| Entropy coefficient | 未使用 | 熵有日志统计，但不加入 Actor 优化损失。 |
| Value loss coefficient | 无联合损失系数 | Critic 单独优化；损失为平方误差总和除以 2×事件数，即 0.5×MSE。 |
| Max gradient norm | 0.5 | Actor 与 Critic 分别调用 clip_grad_norm_。日志中的返回值是裁剪前总范数。 |
| Advantage normalization | 无 | Actor 目标直接使用事件优势。 |
| Return / value normalization | 无 | 没有价值目标归一化。 |
| 学习率调度 | 无 | 6 个已完成批次学习率均保持 0.0003。 |
| KL 限制或提前停止 | 无 | ApproxKL 只记录；每个批次实际完成全部 10 Epoch。 |

项目配置中网络维度、PPO 参数和 Batch 字段可见 [project_config.json](../config/project_config.json#L427-L453) 与 [project_config.json](../config/project_config.json#L469-L474)。表中 Batch=8 和 496 回合优先取活动运行的快照与检查点身份；工作树当前配置行已变为 Batch=2。

## 4. 有效样本统计

本节 Episode 1—48 和 6 个 PPO Update 均指 Batch=8 运行；独立 Batch=2 运行的 Episode 1—8 在第 9 节单列。

### 4.1 48 回合汇总

| 指标 | Episode 1—48 实测值 |
| --- | ---: |
| 完整 Episode / 时隙 | 48 / 2,880 |
| 全局缓存触发事件 | 2,773 |
| Critic 有效事件样本 | 2,773 |
| 8 Actor 有效策略样本总数 | 16,842 |
| 触发事件的 Actor 动作生成调用数 | 22,184 (= 2,773×8) |
| 无本地可行动作的单候选 Actor 调用 | 5,342 |
| 实际缓存配置变更事件 | 744 |
| 效用检查拒绝候选动作 | 2,022 |
| 策略保持原配置 | 7 |
| 没有有效样本的 Actor 数 | 0（48 个 Episode 和 6 个完整 Batch 均为 0） |

每个全局事件都提供一个 Critic 样本。有效 Actor 样本率为 16,842 / 22,184 = 75.9%；其余 5,342 个 Actor 调用没有随机策略动作。实际配置变更只有 744 次，不能用它作为 Actor 样本计数。上述 event outcome 总数满足 744+2,022+7=2,773。

### 4.2 Episode 级样本

每个节点列为该 Episode 中实际进入 Actor 损失的有效动作数；Actor 合计为 8 个节点相加；Critic 为该 Episode 的全局事件样本数。

| Episode | R00 | R01 | R02 | R20 | R21 | R22 | U0 | U1 | Actor合计 | Critic |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 46 | 54 | 41 | 54 | 58 | 51 | 51 | 48 | 403 | 59 |
| 2 | 44 | 56 | 48 | 56 | 57 | 55 | 56 | 51 | 423 | 59 |
| 3 | 29 | 38 | 27 | 27 | 42 | 24 | 36 | 28 | 251 | 54 |
| 4 | 42 | 52 | 43 | 52 | 57 | 53 | 52 | 44 | 395 | 59 |
| 5 | 30 | 43 | 38 | 37 | 45 | 36 | 31 | 41 | 301 | 56 |
| 6 | 42 | 51 | 49 | 52 | 57 | 54 | 42 | 48 | 395 | 59 |
| 7 | 30 | 48 | 31 | 36 | 50 | 39 | 46 | 42 | 322 | 56 |
| 8 | 44 | 52 | 29 | 57 | 58 | 56 | 52 | 46 | 394 | 59 |
| 9 | 47 | 56 | 48 | 49 | 49 | 51 | 54 | 50 | 404 | 58 |
| 10 | 42 | 49 | 40 | 38 | 53 | 39 | 48 | 43 | 352 | 59 |
| 11 | 46 | 55 | 50 | 44 | 57 | 50 | 51 | 55 | 408 | 59 |
| 12 | 52 | 54 | 36 | 44 | 55 | 46 | 54 | 42 | 383 | 58 |
| 13 | 31 | 34 | 22 | 42 | 49 | 38 | 34 | 28 | 278 | 56 |
| 14 | 31 | 58 | 41 | 33 | 58 | 28 | 48 | 57 | 354 | 59 |
| 15 | 35 | 59 | 38 | 51 | 59 | 43 | 54 | 53 | 392 | 59 |
| 16 | 28 | 53 | 45 | 45 | 55 | 46 | 37 | 53 | 362 | 59 |
| 17 | 25 | 46 | 38 | 45 | 56 | 46 | 35 | 50 | 341 | 57 |
| 18 | 46 | 56 | 42 | 55 | 55 | 44 | 54 | 53 | 405 | 59 |
| 19 | 37 | 50 | 41 | 46 | 54 | 48 | 39 | 47 | 362 | 59 |
| 20 | 23 | 35 | 15 | 25 | 40 | 32 | 30 | 27 | 227 | 49 |
| 21 | 48 | 54 | 34 | 45 | 53 | 42 | 54 | 48 | 378 | 57 |
| 22 | 44 | 58 | 48 | 37 | 59 | 51 | 51 | 54 | 402 | 59 |
| 23 | 13 | 48 | 33 | 38 | 48 | 32 | 38 | 39 | 289 | 58 |
| 24 | 39 | 55 | 38 | 35 | 54 | 45 | 50 | 51 | 367 | 58 |
| 25 | 42 | 43 | 31 | 50 | 45 | 17 | 41 | 34 | 303 | 59 |
| 26 | 50 | 55 | 54 | 44 | 56 | 49 | 51 | 55 | 414 | 59 |
| 27 | 38 | 44 | 39 | 34 | 49 | 45 | 44 | 39 | 332 | 58 |
| 28 | 48 | 53 | 38 | 43 | 53 | 42 | 53 | 44 | 374 | 59 |
| 29 | 16 | 38 | 32 | 14 | 42 | 43 | 27 | 35 | 247 | 53 |
| 30 | 28 | 45 | 29 | 24 | 47 | 35 | 36 | 36 | 280 | 57 |
| 31 | 38 | 43 | 45 | 51 | 55 | 53 | 46 | 47 | 378 | 58 |
| 32 | 51 | 45 | 31 | 51 | 49 | 43 | 51 | 33 | 354 | 59 |
| 33 | 24 | 37 | 29 | 40 | 46 | 31 | 36 | 28 | 271 | 57 |
| 34 | 31 | 55 | 42 | 40 | 58 | 47 | 47 | 50 | 370 | 59 |
| 35 | 43 | 55 | 48 | 51 | 56 | 41 | 47 | 53 | 394 | 58 |
| 36 | 25 | 47 | 37 | 46 | 57 | 52 | 35 | 47 | 346 | 59 |
| 37 | 52 | 52 | 44 | 54 | 53 | 51 | 52 | 41 | 399 | 59 |
| 38 | 40 | 39 | 24 | 34 | 47 | 39 | 43 | 28 | 294 | 58 |
| 39 | 27 | 41 | 30 | 46 | 50 | 35 | 39 | 40 | 308 | 56 |
| 40 | 40 | 53 | 41 | 47 | 55 | 46 | 48 | 45 | 375 | 59 |
| 41 | 51 | 54 | 49 | 56 | 51 | 47 | 48 | 52 | 408 | 59 |
| 42 | 48 | 56 | 44 | 48 | 53 | 45 | 56 | 47 | 397 | 58 |
| 43 | 51 | 56 | 50 | 43 | 57 | 50 | 53 | 52 | 412 | 59 |
| 44 | 22 | 36 | 10 | 44 | 52 | 36 | 34 | 16 | 250 | 58 |
| 45 | 56 | 52 | 30 | 39 | 52 | 45 | 56 | 31 | 361 | 59 |
| 46 | 27 | 41 | 37 | 38 | 50 | 33 | 30 | 40 | 296 | 55 |
| 47 | 27 | 43 | 34 | 41 | 48 | 35 | 31 | 39 | 298 | 55 |
| 48 | 36 | 58 | 31 | 52 | 59 | 54 | 54 | 49 | 393 | 59 |

### 4.3 各 Actor 跨 48 回合分布

P10 使用 nearest-rank（升序第 ceil(0.1n) 个样本）。有效率以该节点的 2,773 次全局事件调用为分母；总量占比以 16,842 个 Actor 样本为分母。

| Actor | 样本总数 | 每回合均值 | 中位数 | P10 | 最小—最大 | 标准差 | 全局事件有效率 | Actor样本占比 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| RSU:R00 | 1,805 | 37.60 | 39.5 | 24 | 13—56 | 10.40 | 65.1% | 10.7% |
| RSU:R01 | 2,355 | 49.06 | 52.0 | 38 | 34—59 | 7.04 | 84.9% | 14.0% |
| RSU:R02 | 1,794 | 37.38 | 38.0 | 27 | 10—54 | 9.11 | 64.7% | 10.7% |
| RSU:R20 | 2,073 | 43.19 | 44.0 | 33 | 14—57 | 9.05 | 74.8% | 12.3% |
| RSU:R21 | 2,518 | 52.46 | 53.0 | 45 | 40—59 | 4.89 | 90.8% | 14.9% |
| RSU:R22 | 2,063 | 42.98 | 45.0 | 32 | 17—56 | 8.48 | 74.4% | 12.2% |
| UAV:U0 | 2,155 | 44.90 | 47.5 | 31 | 27—56 | 8.47 | 77.7% | 12.8% |
| UAV:U1 | 2,079 | 43.31 | 45.5 | 28 | 16—57 | 9.16 | 75.0% | 12.3% |

RSU 合计 12,608 个样本，平均每个 RSU 2,101.3；UAV 合计 4,234，平均每个 UAV 2,117。两类节点的单 Actor 均值相差约 0.75%，没有明显的 RSU/UAV 总体样本失衡。节点间仍有差异：R21 的总样本为 R02 的约 1.40 倍，主要来自不同节点触发本地可行动作的频率。

### 4.4 六个已完成 Batch 的有效样本与事件结果

| PPO Update | Episode | 触发 / Critic | 配置变更 | 效用拒绝 | 保持缓存 | 每 Actor 样本最少 / 均值 / 最多 | Actor合计 |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1—8 | 461 | 146 | 314 | 1 | 306 / 360.50 / 424 | 2,884 |
| 2 | 9—16 | 467 | 108 | 358 | 1 | 312 / 366.63 / 435 | 2,933 |
| 3 | 17—24 | 456 | 148 | 307 | 1 | 275 / 346.38 / 419 | 2,771 |
| 4 | 25—32 | 462 | 105 | 354 | 3 | 299 / 335.25 / 396 | 2,682 |
| 5 | 33—40 | 465 | 103 | 361 | 1 | 282 / 344.63 / 422 | 2,757 |
| 6 | 41—48 | 462 | 134 | 328 | 0 | 285 / 351.88 / 422 | 2,815 |

每一行的 8 个 Actor 都有正样本。Episode 20 的全局事件数较低，为 49；Episode 44 的 R02 有效样本最低，为 10，但这没有造成该 Episode 所属 Batch 的 Actor 缺样。

## 5. 实际网络更新步数

【源码推导】CachePPOTrainer.update 每个 Epoch 先重放当前批次全部 Episode，再对 8 个 Actor 各做一次策略更新，并对 Critic 做一次价值更新，最后进入下一 Epoch；每个批次固定 10 Epoch。Actor 与 Critic 的 optimizer.step() 位于 [cache_mappo_training.py](../training/cache_mappo_training.py#L366-L466)。

| PPO Update | Episode | 外层更新是否跳过 | 每个 Actor 实际步数 | Critic 实际步数 | 累计步数 / 网络 |
| ---: | --- | --- | ---: | ---: | ---: |
| 1 | 1—8 | 否 | 10 | 10 | 10 |
| 2 | 9—16 | 否 | 10 | 10 | 20 |
| 3 | 17—24 | 否 | 10 | 10 | 30 |
| 4 | 25—32 | 否 | 10 | 10 | 40 |
| 5 | 33—40 | 否 | 10 | 10 | 50 |
| 6 | 41—48 | 否 | 10 | 10 | 60 |

检查点中的 Adam 参数状态步数与源码调用吻合：Episode 40 检查点中每个 Actor 和 Critic 参数步数为 50；Episode 48 检查点为 60。Adam 的 step 是参数状态计数，本身不等于一个网络的调用数；这里还用源码中每 Epoch 一次 optimizer.step() 的调用关系交叉核验。

监控字段 Applied Updates 计数成功完成的外层 PPO Update。它当前为 6，不能解读为每个网络只有 6 次梯度步。监控输出的含义见 [mappo_monitoring.py](../training/mappo_monitoring.py#L150-L167)。

### 5.1 496 回合的计划步数

假设每批都有至少一个缓存事件、没有批次被跳过，Episode 总数固定为 496：

| 每批完整 Episode | 总时隙 | 外层 PPO Update 机会 | 每个 Actor optimizer.step() 计划数 | Critic optimizer.step() 计划数 |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 29,760 | 496 | 4,960 | 4,960 |
| 2 | 29,760 | 248 | 2,480 | 2,480 |
| 4 | 29,760 | 124 | 1,240 | 1,240 |
| 8 | 29,760 | 62 | 620 | 620 |

这是网络级计划步数，不含 8 个 Actor 合并后的总和。Batch=8 的前 48 回合已经实测到 6 次外层更新、每网络 60 步。若后续批次都含事件，剩余 56 回合再增加 70 步，完成时为每网络 620 步。

## 6. 策略更新幅度与 Critic 证据

下表的 Actor Loss 为最后一轮监控方式：8 个节点 Actor Loss 的均值。首末值分别是该 PPO Update 的 Epoch 1 和 Epoch 10；ApproxKL、ClipFraction、Entropy 和梯度范数取 Epoch 10。时间为该批次网络更新耗时。

| Update | Actor Loss 1→10 | Critic Loss 1→10 | Entropy | ApproxKL | ClipFraction | Actor/Critic GradNorm | PPO秒数 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 127.911 → 120.195 | 16.1285 → 15.5510 | 2.6609 | 0.002863 | 2.09% | 33.267 / 19.741 | 177.18 |
| 2 | 120.187 → 115.863 | 7.2554 → 6.8082 | 2.7779 | 0.002998 | 2.52% | 30.280 / 15.413 | 188.55 |
| 3 | -3.082 → -5.463 | 5.0969 → 5.0659 | 2.4466 | 0.001920 | 1.23% | 21.699 / 2.779 | 167.04 |
| 4 | -16.931 → -20.051 | 6.8387 → 6.7777 | 2.4677 | 0.002393 | 1.65% | 28.015 / 3.419 | 194.35 |
| 5 | -22.886 → -26.481 | 8.2606 → 8.1926 | 2.5671 | 0.002692 | 2.23% | 33.344 / 3.124 | 205.59 |
| 6 | -27.698 → -30.305 | 5.3768 → 5.2799 | 2.5261 | 0.003052 | 3.44% | 23.483 / 3.597 | 193.39 |

Actor GradNorm 是最后一轮 8 个 Actor 的平均值。6 个 Batch 内记录的 480 个 Actor 范数均高于 0.5；60 个 Critic 范数也全部高于 0.5。记录的范围分别为 Actor 14.79—60.42，Critic 2.71—21.57。PyTorch clip_grad_norm_ 返回裁剪前的总范数，同时对梯度原位裁剪，因此 Max gradient norm=0.5 在这些记录点均起作用；API 语义见 [PyTorch 文档](https://docs.pytorch.org/docs/stable/generated/torch.nn.utils.clip_grad_norm_.html)。这说明梯度范数超过阈值，不足以单独说明 Adam 更新量或策略 KL 会怎样变化。

需要这样解读日志：

- ApproxKL 按节点汇总事件级 log-ratio，公式为 mean(exp(logratio)−1−logratio)，再对 8 个 Actor 汇总。无本地可行动作的事件 log-ratio 为零，也被计入该统计，因此数值相对稀疏动作掩码会被稀释。
- ClipFraction 依据 |exp(logratio)−1| 是否超过 clip epsilon；无效动作对应零比例差，也进入聚合。Entropy 统计可行缓存配置分布，确定性单候选事件熵为零，也被汇总。
- Actor Loss 使用原始事件优势，按 Episode 数归一化，不按 Actor 有效样本数归一化；优势没有标准化。Loss 正负会随原始优势分布变化，不能单独当作策略好坏或更新幅度指标。
- Critic Loss 是事件状态上的半均方误差。6 个批次损失不是单调下降，且每批策略和状态分布会变。训练日志和检查点没有保存批次 Critic 的价值预测与目标序列，因此 Explained Variance 无法计算。不能仅凭 Critic Loss 判定拟合或收敛。
- 六批末轮 ApproxKL 较小，且没有 KL 提前停止；全部完成 10 Epoch。没有同一初始化、相同数据条件下的 Batch 对照，因而不能证明 Batch=8 导致策略更新幅度小。

日志聚合与损失计算位置见 [cache_mappo_training.py](../training/cache_mappo_training.py#L400-L466) 和 [mappo_monitoring.py](../training/mappo_monitoring.py#L150-L167)。

## 7. Batch=1、2、4、8 的历史样本规模比较

下面将已经实测的 48 个 Episode 按连续 1、2、4、8 回合离线分组。P10 为 nearest-rank。Actor 统计池为所有“候选批次 × 8 Actor”样本数；Critic 统计池为候选批次的事件数。B=8 六组来自实测 Batch；B=1、2、4 是历史数据重新分组。之后的策略、事件触发和经验分布若采用不同 Batch 会改变。

| Batch | 每批时隙 | 48回合形成的历史组数 | Actor样本/Actor/批：最小 / P10 / 均值 / 中位数 / 最大 | Critic样本/批：最小 / P10 / 均值 / 最大 | 零样本Actor格 / 零样本Critic批 | 496回合计划更新 / 每网络步数 |
| ---: | ---: | --- | --- | --- | --- | --- |
| 1 | 60 | 48 | 10 / 30 / 43.86 / 45 / 59 | 49 / 55 / 57.77 / 59 | 0 / 0 | 496 / 4,960 |
| 2 | 120 | 24 | 38 / 68 / 87.72 / 89 / 115 | 108 / 113 / 115.54 / 118 | 0 / 0 | 248 / 2,480 |
| 4 | 240 | 12 | 123 / 144 / 175.44 / 174 / 221 | 224 / 227 / 231.08 / 235 | 0 / 0 | 124 / 1,240 |
| 8 | 480 | 6 | 275 / 295 / 350.88 / 347.5 / 435 | 456 / 456 / 462.17 / 467 | 0 / 0 | 62 / 620 |

可行性判断：

- **Batch=1：** 现有接口可运行完整 60 时隙序列，48 个候选批次均有 Critic 样本且每 Actor 非零；历史最小 Actor 只有 10 个事件动作，单批方差更大，不能由“非零”直接判为充足。
- **Batch=2：** 历史最低 Actor 38、Critic 108，样本上可行。它把外层更新机会变为 Batch=8 的 4 倍，可能提高更新频率并增加小批梯度波动。
- **Batch=4：** 历史最低 Actor 123、Critic 224，样本量和更新机会在 Batch=2 与 8 之间，适合作为后续敏感性试验的首个候选。
- **Batch=8：** 六个实测更新中最低单 Actor 275、Critic 456，样本量稳定；目前没有样本缺失证据。
- 四种设置都保留每个 Episode 的 60 时隙 LSTM 序列。当前代码没有 Mini-batch 参数，故不存在 Mini-batch 分割后的小批样本不足问题。Batch=1 是一整个完整 Episode 的收集更新，不是一个时隙一次更新。
- 总仿真时隙都为 29,760。每网络优化步数随外层更新次数变化；它不能直接转换成同倍数训练时间，因为每次反向传播的数据量也随 Batch 变化。

【实测耗时】六次 Batch=8 的 PPO 更新耗时为 167.04—205.59 秒，均值 187.68 秒，合计 1,126.10 秒。48 个 Episode 平均墙钟时间 56.40 秒，范围 18.19—271.27 秒。若只按这些均值线性外推，496 回合仿真部分约 7.77 小时、PPO 部分约 3.23 小时，合计约 11 小时；Episode 时间波动较大，且后续策略和触发率会变化，此数仅为粗略估算。Batch=1、2、4 没有实测耗时；不能把 optimizer.step() 步数的倍数当作墙钟耗时倍数。

## 8. 本地文献与参考源码

### 8.1 本地论文

| 本地来源 | 与本问题有关的内容 | 对当前判断的边界 |
| --- | --- | --- |
| C:/Users/tangning/Desktop/文献/论文文献库/Collaborative Edge Caching in LEO Satellites Networks： A MAPPO Based Approach.pdf，算法 1 第 4—5 页、实验设置第 5 页 | 边缘缓存 MAPPO 将数据存入当前训练集，再抽 Mini-batch 更新；表 I 报 Batch size=16、Clip=0.3、KL coefficient=0.2。 | 论文的 Batch 是算法训练样本批次，未给出本项目这种按完整 Episode 收集、稀疏 Actor 掩码下的每节点有效样本阈值。参数不能直接换算成当前 Episode Batch。 |
| C:/Users/tangning/Desktop/文献/论文文献库/Event-Triggered Reinforcement Learning Based Joint Resource Allocation for Ultra-Reliable Low-Latency V2X Communications.pdf，第 1—2 页 | 研究事件触发的 DRL 资源分配；摘要称在其任务设定下可达到联合优化方案约 95% 的性能，并减少最多 24% 的 DRL 执行次数。 | 这里的事件用于是否启动 DRL 计算，不是本项目的 PPO 每节点 Actor 掩码统计，也没有给出 MAPPO 的固定训练 Batch 阈值。 |
| C:/Users/tangning/Desktop/文献/自适应缓存更新_六篇文献/ETTJO： An Event-Triggered Two-Timescale Framework for Joint Caching, Trajectory, and Offloading in Maritime MEC.pdf，第 1 页 | ETTJO 将缓存内容更新设置为显著流行度变化时触发；短时间尺度使用多智能体 DRL 控轨迹、匹配方法处理卸载。 | 缓存部署事件和网络权重训练批次是两个时钟。该文摘要没有规定事件触发 MAPPO 的经验样本数量或权重更新周期。 |
| C:/Users/tangning/Desktop/文献/Adaptive_Timescale_Hierarchical_Learning_for_Energy-Efficient_Service_Deployment_and_Delivery_in_MEC.pdf，第 6、9—10 页 | 高层自适应决策间隔；算法仍从上下层经验缓冲区采 Mini-batch。实验设置给出高层 Batch=32、低层 Batch=256。 | 讨论的是层级决策时间尺度和缓冲区学习，不是当前单一同策略 MAPPO 的完整 Episode Batch；数值不作为当前推荐阈值。 |

本地文件名检索没有找到 MAPPO 原始论文 The Surprising Effectiveness of PPO in Cooperative Multi-Agent Games 的 PDF。报告使用其 NeurIPS 正式论文版本作为方法背景：[NeurIPS 2022 论文 PDF](https://proceedings.neurips.cc/paper_files/paper/2022/file/9c1535a02f0ce079433344e14d910597-Paper-Datasets_and_Benchmarks.pdf)。该文第 5.3 节第 8—9 页比较 PPO Epoch 与 Mini-batch 设计，第 5.5 节第 10 页讨论训练批次大小和样本效率。文中实验支持 PPO 超参数和 Mini-batch 设计会显著影响结果；它没有提出事件触发 MAPPO 的通用“每 Actor 至少 N 个样本”规则。

### 8.2 本地参考实现

| 本地源码 | 查到的训练语义 | 适用范围 |
| --- | --- | --- |
| C:/Users/tangning/Desktop/老师发得论文/DHMA-main.zip，DHMA-main/config.py 第 192—209、384—401 行；DHMA-main/algorithms/MAPPO_Edge/mappo.py 第 174—215 行 | MAPPO 配置默认 PPO Epoch=15、Mini-batch 数=5；一次 rollout 的每个 Epoch 遍历 Mini-batch，默认每网络更新次数为 15×5。其优势按有效掩码归一化。 | 是另一套分离式层级 MAPPO 训练实现，展示 PPO 内部 Mini-batch 次数可以与 rollout 频率分开设定；不是当前模型的有效样本实测。 |
| C:/Users/tangning/Desktop/444/adaptive_cache_mec_v2/references/Two-timescale-DGL-DDPG-main/Replay_buffer.py 第 10—27 行；mian_twin_ddpg.py 第 262、279—282 行；model_twinddpg.py 第 117 行 | 环境步写入 replay buffer，达到 learning_start_step 后按 learning_fre 定时调用 update；更新从缓存随机采样 batch。 | DDPG 是带 replay buffer 的离策略训练。其重复抽取历史转移的频率不等于 MAPPO 当前同策略批次的更新频率。 |
| C:/Users/tangning/Desktop/老师发得论文/Joint-Optimization-of-Trajectory-Cotrol-RA-and-Task-Offloading-for-Multi-UAV-Assisted-IoV-master/PPO_UAV.py 第 131—186、235—325 行 | 该 PPO 示例按 200 个 rollout 步收集后调用 update，update 默认 Batch=32、Epoch=10，并在 minibatch 循环中优化。 | 这是集中式连续控制 PPO 示例，不是当前 8 个独立 Actor 的 MAPPO；只能说明实现里 rollout 长度和 PPO 内层更新是不同参数。 |
| C:/Users/tangning/Desktop/444/adaptive_cache_mec_v2/references/on-policy-main/onpolicy/algorithms/r_mappo/r_mappo.py 第 199—219 行 | R-MAPPO 实现按 PPO Epoch 和 num_mini_batch 生成 recurrent mini-batch，更新总数为二者乘积。 | 可用于对照 MAPPO 代码常见的序列分块方式；当前项目没有这条 Mini-batch 路径。 |

本地文献与源码没有提供可直接应用于本项目的事件触发 MAPPO 固定更新间隔或有效样本门槛。事件触发的缓存决策频率不能替代网络训练的批次更新频率。

## 9. Batch=2 独立运行的早期实测

【实测】独立运行结果目录为 results/model2/A1_10h/20261211T145318Z-8db106a4，固定快照记录 Batch=2、496 回合、训练初始种子 20261204、未从已有训练检查点恢复。截至 2026-12-11 23:04，batch-000002、000004、000006、000008 已提交；batch-000010.pending 未读取。

新版本 training.jsonl 已显式记录 actor_valid_samples_by_node、actor_valid_samples_total、critic_valid_samples、actors_without_valid_samples、actor_gradient_steps_by_node 和 critic_gradient_steps。与 slots.jsonl 的 cache_signal.eligible 节点计数一致。

| PPO Update | Episode | Critic事件样本 | Actor样本最少 / 均值 / 最多 | Actor合计 | 配置变更 / 效用拒绝 / 保持 | 每 Actor与Critic步数 | PPO秒数 |
| ---: | --- | ---: | ---: | ---: | --- | ---: | ---: |
| 1 | 1—2 | 118 | 89 / 103.25 / 115 | 826 | 46 / 72 / 0 | 10 | 48.45 |
| 2 | 3—4 | 113 | 68 / 79.13 / 98 | 633 | 27 / 86 / 0 | 10 | 37.48 |
| 3 | 5—6 | 118 | 87 / 102.75 / 114 | 822 | 66 / 52 / 0 | 10 | 48.21 |
| 4 | 7—8 | 114 | 48 / 83.25 / 112 | 666 | 29 / 85 / 0 | 10 | 39.48 |

前 8 回合合计有 463 个 Critic 事件样本、2,947 个 Actor 样本、168 次实际缓存配置变更和 295 次效用拒绝；4 个 PPO Update 均未跳过，8 个 Actor 均有有效样本。Episode 8 检查点记录 batch_size=2、completed_episodes=8、ppo_updates=4，Adam 参数步数每 Actor 和 Critic 均为 40。每个 Batch=2 PPO 更新仍执行完整 10 Epoch；checkpoint_interval_episodes=8 只安排检查点保存，不会把网络更新延迟到每 8 回合。

这组短程观测支持 Batch=2 在现有掩码下能够形成非空更新批次。它与 Batch=8 使用不同的更新后策略轨迹，尚不足以比较收敛、最终系统时延、Hit rate 或训练方差。应将两次运行作为独立实验分析。

## 10. 建议和仍缺少的证据

### 当前运行

继续当前 Batch=8 / 496 回合运行。前 48 回合已经显示每个 8 回合更新批次均有 456—467 个 Critic 样本、每 Actor 275—435 个样本；六次外层更新全都完成 10 Epoch。62 次外层 PPO 更新机会预计为每 Actor 和 Critic 各 620 个 optimizer.step()，因此“只有 62 次更新所以训练次数不足”不符合实际优化步数口径。独立 Batch=2 运行目前也有 4 个完整更新且没有空 Actor；应等待它按自己的 496 回合计划产生足够结果，再与 Batch=8 对照。

### 后续 Batch 对照

在已经开始的 Batch=2 运行和 Batch=8 运行完成后，再判断是否需要 Batch=4 对照；若需要，Batch=4 是离线样本量和更新频率之间的合理候选，Batch=1 留作后续验证。历史分组和 Batch=2 前 8 回合只能证明样本接口可运行，不能判断收敛速度、最终时延或缓存命中率。公平对照需要从匹配的初始权重与种子计划启动；训练 Batch 大小已写入检查点身份，不能直接把 Batch=8 训练检查点改成 Batch=2 后当作公平比较。

若后续配置 Batch=2，应使训练 Episode 计划、命令行 Episode 覆盖值、complete_episodes_per_batch、checkpoint_interval_episodes 和检查点身份保持一致。工作树当前设置的 2 与 8 间隔满足整数倍关系；当前已启动任务仍由 Batch=8 身份约束。动态有效样本触发更新目前没有必要；若未来测试，需要在收集器更新边界新增按各 Actor 与 Critic 样本数统计的规则，保持一个冻结策略版本、设置最大完整 Episode 上限并在更新后清空批次。文献没有给出可照搬的固定阈值。

### 当前缺少的证据

- Batch=1、4 实际更新后的策略性能；Batch=2 目前只有 8 回合、4 次 PPO Update 的短程结果，不足以代表全程策略表现。
- 多随机种子或重复运行的方差，无法确定 Batch=4 是否优于 Batch=8。
- Critic 价值预测与目标序列，因此无法算 Explained Variance。
- 事件稀疏程度与策略实际改善之间的因果对照，不能仅用 ApproxKL、ClipFraction 或 Critic Loss 定性收敛。
- Batch=1、4 的真实更新耗时；Batch=2 目前只有前 4 次 PPO Update 的耗时，Batch=8 有 6 次更新耗时。

综合这些限制，继续 Batch=8 和已经开始的 Batch=2 运行至各自计划终点。待两者完成后，若仍需敏感性分析，再用 Batch=4 做独立对照。当前不能宣称某个 Batch 大小最优，也没有必要在本轮加入动态有效样本触发更新。
