# MAPPO 八回合检查点恢复与独立评价报告

## 检查点与正式加载

- 最优策略：`results/model2/A1_10h/20261211T075322Z-fb7e4a96/mappo_formal/cache_policy_best.pt`。元数据标记 `formal_selected`，训练来自 `train_6h`，在 `development_1h` 的 20 回合中选模；选中时已训练 8 回合，策略指纹为 `2f929f64756659f795876da57ef9214a2c2bd67cec1f1c15eac127f843b5b5aa`。正式 `load_policy(..., require_formal=True)` 成功，包含侧车元数据及检查点 SHA256 核验。
- 8 个 Actor 对应 6 个 RSU 和 2 架 UAV；每个 Actor 输入 45 维、LSTM 隐层 128 维，对 10 类服务各输出一个二元缓存动作。共享 Critic 输入 451 维、隐层 128 维、输出 1 维。最优策略的 196 个权重键与当前网络完全一致：missing keys、unexpected keys、形状不兼容均为 0。
- 完整训练检查点 `batches/batch-000008/training_checkpoint.pt` 通过项目现有 `restore_training_checkpoint` 恢复校验：8 回合、1 次 PPO 更新、1 次选模，网络指纹及 8 个 Actor 优化器和 Critic 优化器均匹配。其阶段为 `completed`，本轮未继续训练。

## 独立 EVALUATE

- 使用现有入口 `python simulation_runner.py evaluate`，运行前 `validate --for-mode evaluate` 返回 `ready=true`、`issues=[]`。评价记录仅使用 `evaluate_2h` 的 20 个窗口，与训练 `train_6h` 和选模 `development_1h` 不重叠；未以 DEV 数据替代。
- 准入另提示源数据仍标记为 `development_candidate`、未声明正式 10 小时流量验收；该提示不影响本次 `evaluate_2h` 窗口与训练、选模窗口的独立性。
- 结果目录：`results/model2/A1_10h/20261211T084456Z-e076b85f`。运行状态 `completed`，20/20 回合、1200/1200 时隙完成；32,713 个到达任务全部评价。

| 指标 | 独立评价结果 |
| --- | ---: |
| 平均任务完成时延（按任务加权） | 3.185511 s |
| 平均时隙完成时延 | 3.125355 s |
| P95 任务完成时延 | 7.528309 s |
| 平均归一化时延 | 0.794378 |
| 平均实际命中率 | 0.850225 |
| 系统效用总和 | -5.148120 |
| 平均每时隙系统效用 | -0.004290 |
| 实际缓存配置更新次数 | 328 |

各节点平均负载（1200 个时隙平均）：RSU:R00 0.549141、R01 0.732878、R02 0.568402、R20 0.546984、R21 0.951657、R22 0.564840；UAV:U0 1.030292、U1 0.974336。

配置核对：6 个 RSU 的覆盖半径均为 300 m，UAV 为 2 架；RSU 初始缓存服务 1—6，UAV 初始缓存服务 1—5。评价期间仅在现有配置中暂时指定上述最优策略路径，结束后已恢复原值；未修改正式代码或算法，未生成新检查点、启动训练或创建测试脚本。
