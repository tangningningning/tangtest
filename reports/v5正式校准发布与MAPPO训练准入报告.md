# v5 正式校准发布与 MAPPO 训练准入报告

**六 RSU、两 UAV 的 v5 已正式发布，8 节点统计及 GA 归档已登记。GA、完整 TRAIN 和 8 回合 TRAIN 预检均通过。** 检查点通过零更新保存与恢复。车辆数据的研究用途验收仍为 `pending`。

## 1. v5 发布与正式参数

操作者本轮明确批准 `candidate_10_8_calibration_manifest_v5.json`，指定完整 SHA256 `6dde50a77e98e1110384afa1aa83bc52f53d9c88f6761981e5d40dff138361fc` 及 `hit-level`。发布流程先把当前六站两机的拓扑 ID `6a4944cefb59101ad5b9ee5568486fbdf10130eec09485cb4f34b06cc0335153` 显式交给现有候选校验器，再通过原发布入口的 `--publish-urban --approved-candidate-sha256 … --cache-trigger-policy hit-level` 消费同一候选。CLI 从统一配置生成拓扑，发布函数再核验候选、26 项输入和冻结任务身份。发布进程拒绝任何调用重算函数。 [正式制品清单](../results/model2/A1_10h/calibration/published_v5/calibration_manifest.json) · [原候选](../results/model2/A1_10h/calibration/candidate_10_8_calibration_manifest_v5.json)

| 项目 | 实测结果 |
|---|---|
| 发布目录 | `results/model2/A1_10h/calibration/published_v5` |
| 正式状态 | 发布清单和服务参考表均为 `status=frozen`。候选原件保留 `formal_reference_frozen=false`，发布状态由正式清单登记。 |
| 正式发布清单 SHA256 | `e7c355b77b5f6805ff83401721ae8abe5240ce1093a08525c00e5b62953b0c95` |
| 发布配置快照 SHA256 | `b3bc683d6447cf68e2ee7e41af690306ec842cf6c406d5ffb81d973e3c405f3b`，发布时与当时正式配置逐字节相同。 |
| 最终正式配置 SHA256 | `8693162126ec12798fe8015c449a717597af61bb6b226d46567223cdbfc33ec3`。发布后补登统计文件和 GA 归档。 |
| 共同校准语义 SHA256 | `38591f16e687bbda45887f8516ee1afc04741494718a9b59c1ca55d227f1ad86`。最终配置与发布快照在正式校验器中匹配。 |
| 正式参考表 SHA256 | `12d8752e609f049ec76cceb4c1f6b0974456c5931e89f0f50c237deb3b333450` |
| 发布版任务绑定 SHA256 | `03da0245835b4d7249fcf05923bcf04304bc1d810799b20595af8d2f8b689620` |
| 聚合与参数 | `system_vehicle_weighted_s`，`hit-level`，EMA `0.8`，命中率阈值 `0.7788194728644293`，`rising_edge_only=false`，`supply_gap_threshold=null`，UAV 负载失衡阈值 `2.8138666666666667`。 |

服务 1–10 的参考时延按顺序登记为 **5.099252662、4.524365294、3.962505670、3.394087008、2.837948125、1.379091086、5.686620859、4.196275747、2.794514297、1.351147844 秒**。表内展示值取 9 位小数，实测发布 JSON、候选获批聚合与配置的原始数值完全一致。供给缺口及地面质量缺口仍作为诊断。 [正式配置](../config/project_config.json) · [正式参考表](../results/model2/A1_10h/calibration/published_v5/service_reference_delays.json)

## 2. 八节点 MAPPO 统计

通过原 `cache-statistics` 入口，用发布 v5 的逐服务参考向量和原有采样协议重新回放 `train_6h`。窗口 601–22,200 s，共 21,600 槽，实际登记任务种子 `3403151411569678705`。制品节点依序为 `RSU:R00、RSU:R01、RSU:R02、RSU:R20、RSU:R21、RSU:R22、UAV:U0、UAV:U1`。每节点的上传与 CPU 均值、尺度各包含 10 项，共 320 项，均有限，尺度均为正。 `quality_basis.reference_times_s` 与刚发布的参考表逐项相同。 [训练统计](../results/model2/A1_10h/calibration/published_v5/training_feature_statistics_6_2_v5.json)

- 语义统计 ID 为 `41b38b9ec362a1baaaae5a9ad02a1ceaa04a6b61e72582df0c328601a06b3806`。
- 文件 SHA256 为 `7a36b1917c4a00cbd2042960368fac207287d0605f1f6e00dbc56615d3e1c986`。与正式配置的登记值及 TRAIN 实际输入指纹一致。
- 配置以独立路径注册新制品。旧 12 节点统计文件 SHA256 仍为 `dce174fccdf39d2bf70d035b073fbf64bf62e12c07d9c7e825b473b1092dcf67`。

## 3. GA 任务归档

旧归档的基准拓扑在正式加载器中被拒绝。原 `prepare-task-arrivals` 入口使用相同冻结轨迹、`development_1h`、任务种子 `20261203` 和 60 秒抽取间隔，生成独立的新归档 `model2_a1_gaB_20261203_6rsu_2uav_v2`。95,268 项任务及 3,600 槽的时间、车辆、坐标与旧归档逐项相同。归档和槽记录仅更换版本及拓扑绑定。 [新归档清单](../data/model2_preparation/task_arrivals/model2_a1_gaB_20261203_6rsu_2uav_v2/dataset_manifest.json) · [旧归档清单](../data/model2_preparation/task_arrivals/model2_a1_gaB_20261203_v1/dataset_manifest.json)

| 项目 | SHA256 |
|---|---|
| 新归档清单 | `df9021712a9d286675464bfc95d1760cec1cc2a81b309c481ffc396be756bccf` |
| 新记录文件 | `a679118b929a1029ea22cd729ed2739f9d1c165ea81de060c878fa8102276e92` |
| 规范任务载荷，新旧一致 | `0d33b7d30adb3e010a4a33ed668875ca6da8a509521ca955f414742cee61fe04` |
| 六站两机缓存与站点基准 | `06665daa0181e4d26548d0bde84bd7dd0a83105a165e5051e00b1c8e1ebb902b` |

使用当前拓扑、初始缓存及正式通信模型，复核 60 个登记快照的合法卸载域。1,573 项任务均有完整合法域，其中 308 项固定 Cloud。归档仍按原设计保存原始任务与基准身份，合法域在正式读取时计算。核查未启动 GA 搜索，GA-B 参数逐字段与原配置相同。

## 4. 正式准入和训练验收准备

| Conda 内的只读验证 | 结果 |
|---|---|
| `python simulation_runner.py validate --for-mode ga` | `ready=true`，退出 0，`issues=[]`。 |
| `python simulation_runner.py validate --for-mode train` | `ready=true`，退出 0，`issues=[]`。496 个 TRAIN、20 个 DEV 选模回合。 |
| `python simulation_runner.py validate --for-mode train --train-episodes 8` | `ready=true`，退出 0，`issues=[]`。加载 8 个 TRAIN 回合及既定 20 个 DEV 选模回合。 |

- 实际构造出六站两机、8 个 45 维 Actor 和 451 维 Critic。8 回合恰为一个现有训练批次。
- Informer 正常加载，权重 SHA256 `54d1c2c242a3a06bc14234a7a6cf90b46cbb04b7e9c31a362f1cf6f1e8c7b467`，训练统计 SHA256 `f02a3a8e7969c7bb24a2eb1deb92f7770a349a7cd44fb85d7c24209436fae285`，权重摘要侧车 SHA256 `7a1613e17c0d48421dc91db1e38c8bf21e1d23d5a96127f9e21dd0c327a06e45`。
- 冻结回合计划共 496 TRAIN、20 DEV、20 EVALUATE，SHA256 `b887210f6433d7eb76f1919f00de492924667ad8090e01c3597e9710aabc85df`。21 项冻结交通制品全部重算匹配，原数据划分和训练种子保持原记录。
- 用实际训练身份调用保存与恢复入口，临时零更新检查点能恢复扰动后的模型回原指纹。不同配置摘要被拒绝。回合与 PPO 更新计数均为 0，临时目录已删除。该验证覆盖保存与恢复的基本机制，真实训练后的批次检查点尚未产生。

## 5. 数据验收状态与剩余事项

**8 回合训练验收的技术前置条件已齐备。** 所有只读预检均保留 `development_candidate` 警告。来源配置的 `formal_10h_ready_in_source_config=false`，冻结包中的 `research_training_acceptance=pending`。当前数据的正式论文用途仍待研究者独立验收。 [冻结数据清单](../data/a1_10h_frozen_bundle_manifest.json)

当前没有正式训练策略检查点登记。本轮完成批准发布、仅 TRAIN 统计采集、GA 原任务重新绑定和准入验证，没有开始训练。算法与准入检查源码原样保留，Git 工作结果留在本地，旧校准、统计、归档与操作者此前的未提交报告均保留。
