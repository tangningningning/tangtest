# MAPPO缓存UAV及仿真效率联合修复报告

日期：2026-12-12；Conda：adaptive_cache_mec。本轮检查时未发现仍运行的本项目训练进程，无须终止进程。历史 Batch=2 全部结果与 Batch=4 已提交 16 回合、4 个批次及 batch-000020.pending 均保留，不修改历史记录，不恢复混合配置。

## 1. Actor 梯度过大

代码未发现绕过裁剪或按错误样本数累计 Actor 损失：`training/cache_mappo_training.py:370` 的 update 对每个 Actor 自身有效事件的 PPO 项取均值，各自使用独立 Adam；先反向传播、再 clip_grad_norm_(0.5)、再 optimizer.step。非有限 Loss/梯度立即报错，不提交该批次。GradNorm 日志是裁剪前范数，超过 0.5 不等于裁剪失效。

原有有效样本条件、团队 Advantage 归一化和 Critic 原尺度目标保留。未放大 Reward/Advantage，未新增熵奖励。代码层面的裁剪检查通过；新学习率下的正式梯度分布待实测。

## 2. 策略更新过猛

**确认缺陷并修复**：旧 update 要求 Actor 至少 30 样本、覆盖两个 Episode、各 Episode KL 均超阈值，随后直接 break 整个 PPO 循环。这既会漏掉单个 Actor 的风险，也会连带中止其他 Actor 和 Critic。

现在每个 Actor 使用更新后网络对相同已采集动作、掩码和完整 LSTM 观测序列重放，按有效事件计算 mean(exp(log_ratio)-1-log_ratio)。任何 Actor 超过 0.02，停止它后续 Epoch；其他 Actor 与 Critic继续。无样本 Actor 不更新。已停止 Actor 的最终 KL、Ratio 最大值/P95、ClipFraction、Entropy 和 Loss 复用，不再重放其网络；保留逐 Actor 实际 Epoch/梯度次数与停止原因。

删除旧 30 样本及全 Episode 门槛，记录样本数、Episode 覆盖、单样本/单 Episode 标志、KL 标准误（单样本为 null）。该标准误只是诊断，事件相关性仍可能使其过于乐观，不用它取消保护。Target KL 是已完成 Epoch 后的停止阈值，不保证严格上界。

最小真实网络接口验证：注入单 Actor 变动后，Actor A/B/C 实际更新分别为 1/10/0（C 无有效动作），Critic 完成 10 次；A 最终统计保持不变，其他网络没有被全局停止。不是正式训练。

## 3. 策略更新过小

Batch=4 历史前三次 ApproxKL 为 0.00066022、0.00039192、0.00028535，ClipFraction 为 0，与用户提供日志一致；不能据此认定停止学习。

按明确要求将 `config/project_config.json` 的 Actor LR 从 0.0001 改为 **0.0002**，Critic 保持 0.0003。接口检查确认每个 Actor optimizer 的实际 param_group LR 为 0.0002。保留 Batch=4、Epoch=10、Clip=0.2、Gradient Clip=0.5、Target KL=0.02。是否改善学习速度必须由新训练验证。

## 4. Critic 拟合不足

Batch=4 四批次最终 Critic Loss 为 13.31549、12.06977、9.25882、9.08286；EV 为 -0.00220、0.04694、-0.02075、-0.02184；裁剪前 Critic GradNorm 为 17.56871、13.16121、6.63747、20.29737。原始 Advantage 均值为 -2.17282、-1.20438、-0.96583、-2.49182，标准差为 4.79194、4.83693、4.23978、3.61321。属于训练早期拟合偏弱的证据，尚不足以认定网络结构错误。

核查 `end_episode` 和 `event_gae_targets`：事件奖励包含从本事件到下事件前所有时隙，末事件结算到 Episode 末尾，终止 bootstrap 为 0；各 Episode 独立递推。targets 在 PPO 前只构造一次，无 Actor 有效动作的缓存事件仍参与 Critic。Loss 保持原有 half-MSE，即所有事件平方误差之和/(2N)。

**修复影响**：Critic 不再受 Actor KL 停止牵连；新增批次优化前后 MSE、EV、预测/目标均值和标准差，以及 TD residual 均值/标准差。目标方差近零时 EV 为 null。接口检查中目标均值前后相同，GAE 重算逐项一致。历史日志没有保存优化前的价值预测/目标明细，不能补造历史 MSE 改善量。Return Normalization/PopArt 未引入，拟合效果待实测。

## 5. Reward 与研究目标

数学模型 `模型2.pdf` 第 8—9 页式(33)、(35)、(36)区分预期命中率、逐任务参考值归一化平均时延和综合效用。`training/cache_lstm_mappo.py:346` 与实际 finish_slot 使用同一团队效用；`experiments/joint_slot.py` 的缓存候选评价包含新增成本，实际结算只扣实际提交成本一次；上一实际运动区间成本在下一槽结算，未发现重复扣罚。缓存比较省略两方案相同的前段移动成本常数。GA-KKT 最小化逐任务 T/Tref，候选和实际使用同一参考提供器。

| 日志范围 | 命中收益总和 | 时延项总和 | 缓存成本项 | 移动成本项 | Reward |
| --- | ---: | ---: | ---: | ---: | ---: |
| Batch=2，496 回合/29760 槽 | 12828.495834 | -10549.000244 | -189.615000 | -2.468549 | 2087.412042 |
| Batch=4，16 已提交回合/960 槽 | 389.246556 | -437.002684 | -10.475000 | -0.600000 | -58.831128 |

逐槽重新分解与已记录 system_utility 的最大绝对差为 **0**。Batch=2 相邻回合有 23 对 Reward 上升而 NormDelay 上升，Batch=4 已提交记录为 0 对。例：batch-17-episode-2 → batch-18-episode-1，Reward -2.04953 → -0.87335，NormDelay 0.85703 → 0.89043，预期命中 0.82171 → 0.87349，平均缓存成本 3.30000 → 1.21667。这里来自多目标权衡，不是奖励符号错误，且不同回合场景也不同，不能作因果比较。

Episode Reward 是时隙效用之和；mean_normalized_delay 为时隙均值，不能等同于把所有任务合并后的加权均值。实际缓存命中为任务样本覆盖，预期命中按固定请求概率计权。未修改奖励权重或优化目标；最大化综合效用不严格等价于最小化时延。

## 6. Cache 跳变与无效替换

历史统计复核：Batch=2 提交 8749、拒绝 17379、保留 1821，拒绝/(提交+拒绝)=66.51%；8/20 秒内服务反向变化 32396/44487。Batch=4 已提交部分为提交 237、拒绝 693、保留 1，反向变化 2472/3260。

`feasible_cache_actions`（training/cache_lstm_mappo.py:38）未触发节点仅允许原向量；变化节点必须新增触发服务，不能新增其他未缓存服务，每项配置受实际 bit 容量约束。旧服务允许多项删除，因此大量空置和反向变化可能源于现有二元联合动作空间。它们不能仅凭计数认定为实现错误或必要调整。若要强制保留无容量冲突的旧服务，需要改变动作约束，本轮不擅自实施。

严格改善才提交的原比较保留：相同/近似相同效用保留当前配置，无实际配置变化不调用 score_cache。采集与 PPO 重放使用同一候选集合及条件概率，接口检查通过。已有“效用不划算保持缓存及合法卸载集”定向回归通过；修正该既有测试中缺失 deterministic=False 的过期 mock 字段，没有新增测试脚本。

未发现当前单次提案把完全相同新旧配置重复求解的调用；不能仅按缓存集合复用 GA 结果，因为任务、信道、前序分配、随机协议和快照运动元数据也参与身份。未为提速绕过快照绑定。

## 7. UAV 收益不足

触发为上一槽所有边缘节点负载 max(eta)-mean(eta)>2.8138666666666667；负载为当槽分配 cycle/(节点 cycle/s × 1s)，不是持续 CPU 利用率。第 14 回合 7 次事件来自该反应式负载判据，不能解释为 MAPPO 移动概率坍缩；位置不变时任务仍变，相同目标不代表相同评价输入。首槽初始化搜索已包含 uav_control 耗时，只是 uav_event=false。

静止和可行原目标已在 `uav_candidate_screening.py` 中比较，后续候选只在预测效用严格改善时替换。**确认并修复** `uav_predictive_greedy.py` 详细评价使用未定义 weights 的错误，改为已有 p.utility_weights；不改变效用公式。搜索摘要新增静止/原目标/获选目标效用及 comparison_scope，紧凑 TRAIN 槽日志保留这些值、位置、目标和上一槽负载。

历史紧凑日志未存完整预测车辆、场景任务及三方案输入，不能准确重建历史控制事件的真实无移动反事实；未据相邻 Reward 差宣称移动收益。用已有确定性测试快照完成接口级三方案复算（3 UAV、2 步、1 场景的现有测试样本，不代表正式 2 UAV 场景）：

| 方案 | 平均预测时延(s) | 两步命中加权收益 | 累计移动成本 | 累计预测效用 |
| --- | ---: | ---: | ---: | ---: |
| A 保持位置 | 0.001841624 | 0.280495743 | 0 | 0.279574931 |
| B 原目标偏移1m | 0.001841624 | 0.280495743 | 0.06 | 0.273574931 |
| C 新目标偏移2m | 0.001841624 | 0.280495743 | 0.12 | 0.267574931 |

三方案共用同一 evaluator 的车辆任务、信道、缓存、资源、预测场景、随机条件与时域，效用分解一致。该样本应选静止；它只验证接口和成本计算，不是历史真实因果收益。正式移动收益仍待独立实验，移动系数、搜索域和阈值未改。

## 8. 仿真效率及波动

| 范围 | 环境(s) | 缓存(s) | UAV控制(s) | 实际快照(s) | 实际GA-KKT(s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Batch=2 496回合 | 31.42 | 8177.91 | 8988.70 | 171.32 | 4925.17 |
| Batch=4 已提交16回合 | 1.09 | 351.26 | 611.77 | 6.03 | 221.51 |

Batch=4 Episode14=331.382秒，其中 UAV控制245.258秒、缓存50.126秒、实际GA-KKT35.421秒、快照0.423秒、环境0.088秒。UAV前瞻245.245秒、筛选10.901秒和Informer0.526秒是父阶段内的子阶段，不重复累计。Batch=2最慢回合为batch-38-episode-2=261.400秒，缓存131.460秒、UAV52.705秒、实际GA76.031秒。PPO及监控/文件I/O不在上述槽阶段内；本轮未依据残差伪造其独立耗时。

**实际局部优化**：GreedyForwardEvaluator 原有逐 UAV track 缓存不能省掉重复联合几何可行性检查。新增仅限单 evaluator 生命周期、完整相同联合目标的 trajectory 缓存；位置、运动约束、旧目标和时域固定，有 diagnostic 参数时绕过缓存以保留诊断副作用。同输入两次调用只执行一次 joint_trajectory，返回一致；3项已有筛选回归通过。已停 Actor 不再做每 Epoch LSTM/概率重放，复用最终统计。

现有前瞻目标、场景输入、几何/信道、GA assignment 和节点 KKT 缓存保留；没有降低 GA 精度或新增 Top-3 限制。紧凑槽日志新增原有 seconds_by_stage，便于以后定位波动。本轮未做正式性能仿真，实际加速比例待实测。

## 配置、验证及交付

实际修改：config/project_config.json、training/cache_mappo_training.py、training/mappo_monitoring.py、experiments/episode.py、uav/uav_predictive_greedy.py、uav/uav_candidate_screening.py、tests/test_targeted_regressions.py。终端 PPO 行改为 Actor Loss、Critic Loss、KL Mean/Max、EV、Epochs；结构化日志保存完整统计，原15类绘图及平滑窗口不改。

唯一正式配置：冻结 TRAIN **496×60**，Batch=4，**124次更新机会**；Actor/Critic LR=0.0002/0.0003，最大Epoch10，Clip0.2，Gradient Clip0.5，KL0.02，Advantage Normalization开启，Return/Value Normalization关闭，GAE λ=1.0；每8回合正式检查点共62次，中间4回合边界保留恢复状态；最终 cache_policy_final.pt，独立 EVALUATE20回合。名义最大预算500的历史配置字段未扩充冻结496回合清单。新实验从头初始化，旧不同配置检查点不作为恢复源。无 DEV/Best DEV/训练期选模。

必要验证：修改模块语法及导入通过；逐Actor停止、无样本掩码、冻结GAE目标、归一化、学习率和完整检查点往返通过；同输入UAV轨迹缓存一致；三方案预测效用分解一致；3项筛选与3项槽结算/运动/拒绝缓存定向回归通过。既有测试首次因过期mock缺字段失败，修正后通过。一次正式 `validate --for-mode train --train-episodes 496` 返回 **ready=true、issues=[]**，保留development_candidate来源警告。git diff --check通过。

未启动训练、DEV、完整EVALUATE或joint-trial；未重建数据、校准或临时脚本文件。GitHub按当前main提交并常规推送，历史未跟踪运行目录不纳入本次提交。

正式启动命令（本轮未执行）：

```powershell
conda activate adaptive_cache_mec
python -B -u -X utf8 simulation_runner.py train --config config/project_config.json --rollout-workers 2
```
