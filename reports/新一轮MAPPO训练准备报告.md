# 新一轮 MAPPO 训练准备报告

文中讨论的 104 回合历史运行制品已在本次第四轮清理中删除。本文保留当时的训练准备和身份核验结论。 [第四轮删除清单](第四轮_历史版本与训练结果统一清理报告.md)

**可以启动全新的 32 回合 MAPPO 训练。本次未启动训练。**

下文命令对应当时的候选配置和训练身份。现行入口及预检命令见项目 README。 [当前运行说明](../README.md)

## 旧运行与检查点

旧运行 `results/model2/A1_10h/20261206T092055Z-a4b315ef` 已通过 `KeyboardInterrupt` 退出。PowerShell 复核了主进程 77560、Worker 77392 与 75744 及其子进程，未发现本项目残留训练进程。本次未向其他程序发送停止信号，旧运行目录及日志完整保留。

`training_checkpoint.pt` 可用 PyTorch 的 `weights_only=True` 读取。已提交 **104 回合、13 次 PPO 更新、13 次开发集评估**。检查点的回合数、更新数、阶段和策略指纹与 `training_boundaries.jsonl` 及最后一次模型选择一致。检查点复核前后的 SHA256 为 `7ff61d1288401c32e04d0e1efde6854cba5c52458597661e482c4888b4c89328`。

## 第二轮 UAV 补丁

已正式应用 `reports/UAV第二轮计算效率与正确性修复.patch`，仅涉及下表五个文件。应用前核对了 Git 状态、补丁范围及 `git apply --check`。四个 LF 文件和一个 CRLF 文件按原换行格式分组应用同一补丁，五个结果均与目标 SHA256 一致。保留已有工作区修改及暂存状态。

| 文件 | 应用前 SHA256 | 应用后 SHA256 |
| --- | --- | --- |
| `optimization/cpu_kkt.py` | `508966db87605310cdae00aa2c216def87a2de190e6139562dc7cfdcbf103bdc` | `12545d47dc7134349e70903ee5d66bedd8ab314a3a3d60c488368607dff05fdf` |
| `optimization/solve_snapshot.py` | `f9d6f32579eb43cd6c904a072efc4dac36a9381037a27817275c8fbc88fb4b5e` | `e6927d66a30a82669e7bb80b4b434bb9b3f0e4b70ff32aaf748475569febf4ee` |
| `uav/uav_target_optimizer.py` | `818c1ea6a83f352f769292e0b43e7013a904ebd8fbed35ff6d991e2a71b95c6a` | `a5c597108678f3eac09815b7e42f2d7554de461a9750025e90be6132109f0502` |
| `uav/uav_predictive_greedy.py` | `8649cf9ea73de943582958501756e683c520bcd3100d62cc34a5f2ea6c77593f` | `d503284ac2ee7e83d630a1a57c77f296c55ed88b7fd3449a6f4958d3cac1d294` |
| `uav/uav_screening_proxy.py` | `608c4e93bca8669fbbb3bb9a524a76cef992901024fd3f454095ff52b9e4e3a6` | `5a231605df09dfaf111b3fd3adfb429e70e52a785ef30d33a2bdcbd68519a8ae` |

## 环境与初始化核验

- 在 `adaptive_cache_mec` 中通过五个模块的 AST 语法检查、正式模块导入、训练入口 `--help` 和候选配置加载检查。运行时未加载 `cankao` 模块。源码中的相关路径只用于限制输出位置。
- 正式候选配置 SHA256 保持 `9c9e9f82b1189601afc3574c95fb9755fac137fe86fdf03e4ebce097e5c3df57`。与旧运行快照比较，16 项训练输入指纹全部一致，包含 A1 轨迹、冻结回合清单、Informer 权重和参考时延制品。校准任务文件的 SHA256 与其清单一致，共 99,984 条；10 个逐服务参考时延与旧配置完全相同。
- 实际 CLI 解析得到 **32 回合、2 个 Rollout Worker、每批 8 回合**。按冻结顺序取前 32 个训练回合，计划执行 4 次 PPO 更新。第 8、16、24、32 回合后各执行原定的 20 个开发回合。
- 在内存中核验全新策略初始化和空优化器状态。种子为 `20261204`，启动后从第 1 回合开始。有效配置的策略权重路径为空，CLI 未传恢复参数。训练入口只在显式指定检查点时进入恢复分支，正式训练会创建独立的时间戳及随机后缀运行目录。
- `training_identity` 的 27 项源码指纹与严格校验机制仍生效。新运行记录采用打补丁后的源码指纹，本次命令不加载旧策略或旧检查点。未启动 MAPPO 或 SUMO，未执行完整回归。
- 源数据原有 `formal_10h_ready_in_source_config=false` 告警仍保留。最终候选配置的训练预检通过，无本轮启动阻塞。

## 32 回合启动命令

CLI 的默认配置为 `config/project_config.json`，本轮必须显式选用最终候选配置。

```powershell
cd C:\Users\tangning\Desktop\code\adaptive_cache_mec
conda activate adaptive_cache_mec
python -B -u -X utf8 simulation_runner.py train --config config/project_config.final_candidate.json --train-episodes 32 --rollout-workers 2
```
