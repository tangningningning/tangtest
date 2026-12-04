# UAV 正式参数确定与 MAPPO 训练入口准备报告

## 正式配置与执行路径

| 配置字段 | 正式值 | 实际用途 |
| --- | ---: | --- |
| `uav_control.forward_evaluation.scenario_count` | 3 | 为每个有效预测时隙预生成 3 组任务场景，按场景平均归一化任务完成时延。 |
| `uav_control.forward_evaluation.random_seed` | 20261205 | 通过现有规则按控制时隙、场景编号和预测步派生任务场景种子。 |
| `uav_control.control.coordination_rounds` | 2 | 多 UAV 单坐标协调的轮数上限。无严格正增益时按原规则提前停止。 |

正式配置的 UAV 段名为 `uav_control`。本次只修改表中三个原为空值的字段。正式回合入口 `IntegratedSystem.new_episode` 读取它们，分别传给 `ForwardEvaluationParameters` 和 `UAVTargetOptimizer`。同一控制时刻的候选共享预生成任务场景。同一场景与预测步也共享按登记快照身份派生的 GA 随机流，沿用独立的 `.lookahead` 命名空间及原 GA 主种子 `2792577498`。 [正式配置](<C:/Users/tangning/Desktop/code/adaptive_cache_mec/config/project_config.json:636>) · [正式回合入口](<C:/Users/tangning/Desktop/code/adaptive_cache_mec/simulation_runner.py:190>) · [前瞻实现](<C:/Users/tangning/Desktop/code/adaptive_cache_mec/uav_target_optimizer.py:169>)

## 一次最小前瞻实测

使用 `adaptive_cache_mec` 环境和正式训练清单的首个回合。在局部第 59 时隙（轨迹 659 s）用正式 Informer 权重预测，从区域内预测结果中取一辆车做目标搜索，保留原有 9 个 RSU、3 架 UAV、缓存、运动约束和 GA-B 参数。此时距回合结束仅剩 1 步，因此使用实际有效的 1 步评价时域。该样本直接调用正式回合创建的目标优化器，用于核验前瞻路径。

| 核验项 | 结果 |
| --- | --- |
| 场景与种子 | 实际生成 3 个任务场景。任务生成器收到的 3 个派生种子与正式主种子计算结果逐个吻合。同一场景在全部联合候选间复用相同任务，进入遗传搜索的同场景候选使用相同 GA 派生种子。 |
| 协调轮数 | 优化器收到的上限为 2。该样本第一轮没有严格正增益，实际执行 1 轮后按既有规则停止。 |
| GA-KKT 开销 | 4 组不同可行联合目标 × 3 个场景 × 1 步，共调用算法 2 **12 次**。其中 **8 次进入完整遗传搜索**，共执行 80 代。另 4 次因执行域唯一，仅做一次适应度计算。累计完整评价 4,084 次、增量评价 5,328 次。 |
| 本机观测耗时 | 目标搜索约 **3.04 秒**，其中 GA-KKT 约 **2.97 秒**。本次正式 Informer 推断约 0.26 秒，单独计时。 |

按《模型2》式（129）–（132），若实际评价了 \(N_{\mathrm{eval}}\) 个不同联合目标、有效预测长度为 \(H_p\)，则前瞻 GA-KKT 调用数为 \(3H_pN_{\mathrm{eval}}\)。两轮协调下，\(N_{\mathrm{eval}}\) 的上界为 \(2+2\sum_u |C_u|\)，其中 \(C_u\) 为 UAV 的候选集合。满 8 步时，每个新联合目标最多触发 24 次 GA-KKT 调用。每次调用还需构造预测状态、通信覆盖及合法执行域。存在可变基因时，内层沿用 GA-B 的 50 个体、最多 50 代及连续 10 代无改进停止。单步单车的实测耗时仅代表本次调用。 [模型2](<C:/Users/tangning/Desktop/code/adaptive_cache_mec/模型2.pdf>) · [GA-B 搜索入口](<C:/Users/tangning/Desktop/code/adaptive_cache_mec/offloading_ga.py:687>)

## Informer 历史不足

《模型2》第 IV-D 节规定，只为当前活动且拥有截至该时隙连续 32 个有效位置、采样间隔 1 秒的车辆推断。Decoder 使用历史尾部 16 点和未来占位，未来真实位置及未来实际活动集合均不进入在线推断。历史不足的车辆继续参加实际任务调度；如果有效预测集合为空，或某个评价步没有区域内的有效预测车辆，前瞻搜索直接退出。首槽保持各 UAV 当前位置；后续允许重选时优先保留可行旧目标，否则回退至可行当前位置。实测首槽符合历史资格的车辆数为 0。 [历史筛选与推断](<C:/Users/tangning/Desktop/code/adaptive_cache_mec/informer_predictor.py:204>) · [目标回退](<C:/Users/tangning/Desktop/code/adaptive_cache_mec/uav_target_optimizer.py:254>)

## MAPPO 入口与 Git

`simulation_runner.py validate --for-mode train` 返回 `ready=true`、`issues=[]`，三个 UAV 配置阻塞已解除，训练入口具备启动条件。本次未启动训练。独立最终评价入口仍需配置训练后发布的正式 MAPPO 权重。

参数本地提交为 `c0a808a0cedb54a9f507d97ad22874be7e0e4952`。未修改算法、PDF 或正式权重，未推送远程。
