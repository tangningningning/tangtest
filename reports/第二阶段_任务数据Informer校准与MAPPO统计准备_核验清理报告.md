# 第二阶段 任务数据、Informer、校准与 MAPPO 统计准备核验清理报告

核验日期为 2026-12-08（UTC+08:00）。在项目根目录激活 `adaptive_cache_mec`，起始时 `main` 与 `origin/main` 均为 `2025e29819cacb8de4eb31d983caef4581d53ad4`，工作区干净。

**四个模块的工程接口已完成整理。** 现有冻结任务经过完整复核，Informer 正式权重可加载，参考候选的生产与验证使用同一来源清单，MAPPO 的落盘统计与正式读取 schema 一致。正式研究训练和联合运行仍待校准、模型制品登记和数据准入。

## 一、四个模块的实际执行关系

| 模块 | 真实输入和产物 | 消费方式 |
| --- | --- | --- |
| 任务和校准任务准备 | `prepare-task-arrivals` 为 GA-B 登记开发任务到达归档。`prepare-run-inputs freeze-calibration-tasks` 校验或首次冻结另一个独立的校准任务集。共同采用 `simulation/task_generation.py` 和冻结数据划分。 | GA-B 使用已登记的开发快照，开发回放读取同归档。参考时延校准使用独立 CALIBRATION 任务流。MAPPO 训练在其自身训练窗口使用回合任务种子。 |
| Informer 制备与权重读取 | `prepare-informer-data` 产出 TRAIN 与 DEV 的离线 NPZ 和仅由 TRAIN 生成的 XY 统计。`train-informer` 管理 checkpoint 和校验侧车。 | `InformerPredictor` 在正式预检和在线预测时加载权重及统计，在线只消费活动车辆和过去 32 个连续时点。 |
| 参考时延与阈值 | `prepare-run-inputs reference-candidate` 使用已核验的校准任务、拓扑、传播和协议，计算三种参考聚合及候选阈值。 | `core/system_configuration.py` 核验候选指纹及状态。正式发布读取独立正式路径，继续要求审批、正式绑定和一致的配置值。 |
| MAPPO 特征统计 | `prepare-run-inputs cache-statistics` 基于 TRAIN、`fixed_initial_topology`、已批准参考时延、固定种子和在线上报逻辑。 | `--output` 写入两字段统计，`validate_feature_statistics()` 继续核对节点、数值、质量口径、来源哈希与 `provenance`。 |

## 二、GA-B 与冻结校准任务

| 项 | GA-B 任务到达归档 | 参考时延及阈值校准任务 |
| --- | --- | --- |
| 批次 | `model2_a1_gaB_20261203_v1`，上游 `A1_10h_development_candidate_82002f2542ad` | `calibration_1h:replacement:2026120301:2424eaf8e736`，数据集 `A1_10h_development_candidate_82002f2542ad` |
| 分区和范围 | `development_1h`，22201–25800 s | `calibration_1h`，25801–29400 s |
| 冻结种子 | `20261203` | `2026120301` |
| 实际记录 | 3600 槽，95,268 项任务，60 秒间隔抽取 GA-B 快照 | 3600 槽，99,984 项任务，使用全校准窗 |
| 读取报文 | 每槽活动车 ID、位置、任务列表、来源和快照标记 | 每行分区、源时刻、任务 ID、车辆 ID、服务编号、bit 与 CPU cycles |

两个窗口相邻且无交集。实际归档验证通过服务 1–10、Zipf 指数 0.8、服务概率、任务编号和同槽车辆唯一性。车辆跨秒可正常重复。GA-B 现在复用 `task_parameters()` 验算数据量与 CPU 量，移除了准备脚本内重复的公式。GA-B 冻结 JSONL 的 3600 行、冻结 manifest 及任务序列化样例都与修改前序列化器逐字节对照一致。本轮移动任务行序列化到 `prepare_task_arrivals.py`，运行日志复用同一个函数。准备模块已移除对 `simulation_runner.py` 的反向导入。冻结清单所记录的历史序列化来源照原样保存。

`freeze_calibration_tasks()` 复用已有批次前会核验清单和记录成对存在、`frozen` 状态、上游轨迹和划分身份、窗口、种子、记录字节摘要、任务总数、各服务记录与槽数、完整字段和序列化 ID。按连续全局序号核对任务 ID，同槽车辆要求唯一且顺序一致。候选校准读取同一个验证入口，并保留逐时槽和实际活动车辆的对应校验。重用核验失败时退出。新制品记录使用排他创建，避免覆盖目标现有文件。

## 三、冻结保护清单

以下 28 项在代码修改前记录实际 SHA256，完成后逐一重新计算。保护清单包含用户指定资产、两份既有参考候选制品、历史阈值制品和两份分发清单登记的其他输入。所有文件内容前后一致。

| 项目相对路径 | 修前实测 SHA256 | 修后复算 |
| --- | --- | --- |
| `config/project_config.json` | `81932dcddd20f8c949ac1afef680e26f8ec971f2dbcec2300005a97cec94c44a` | 一致 |
| `data/a1_10h_frozen_bundle_manifest.json` | `79aea08da1934b7315059568b7d4f643890315e0471de371c1b94fdb45d75a7b` | 一致 |
| `data/artifact_inventory.json` | `b98639bf8b9603dfbbe6725d984171408ea64613fef6cd2730c358200bfd4a4d` | 一致 |
| `data/model2_preparation/A1_10h_stage6/informer/development.npz` | `9b978da504f9913c66bdffb3302d5db68a009c7669055bf944632c8a73f4f7e5` | 一致 |
| `data/model2_preparation/A1_10h_stage6/informer/train.npz` | `ebd69604805061e892e97756b7d32efa7d0dde5792a9b18407751c8f04b8c3cc` | 一致 |
| `data/model2_preparation/A1_10h_stage6/informer/training_xy_statistics.json` | `f02a3a8e7969c7bb24a2eb1deb92f7770a349a7cd44fb85d7c24209436fae285` | 一致 |
| `data/model2_preparation/A1_10h_stage6/split_manifest.json` | `aceb79151f8336e6471a0d46015ade60b6f6974cb111db156c5fafc382735797` | 一致 |
| `data/model2_preparation/task_arrivals/model2_a1_gaB_20261203_v1/dataset_manifest.json` | `847b378d85a7f166fc53913b38282cbd390c13589261ff0e8da23fbd5b631d72` | 一致 |
| `data/model2_preparation/task_arrivals/model2_a1_gaB_20261203_v1/task_records.jsonl` | `62b440b9e4de3203cc649e889e664e8fd7eed9261c82ab6977832c78680d9e15` | 一致 |
| `data/sumo/scenario_A_3x3/config/network_config.json` | `45f01fd41fda28ea89ffc9c1150afab845a3d354464fd3fcf67f570444d3a38c` | 一致 |
| `data/sumo/scenario_A_3x3/network/scenario_A.net.xml` | `cd1de8768bab170b1187321f9466ebfb98387982b0956c6c05a2888769ad63ed` | 一致 |
| `data/sumo/scenario_A_3x3/traffic/A1_10h/demand/vehicle_demand_10h.trips.xml` | `9f7cb87665dc594962bd60ac152c06d65079fb3874830f2da9b1d4ce1bf21a36` | 一致 |
| `data/sumo/scenario_A_3x3/traffic/A1_10h/routes/vehicle_routes_10h.rou.xml` | `e564e161408c74f8f63af3a1fb8d3afd161e207d7c9f87523e23860989ae93a3` | 一致 |
| `data/sumo/scenario_A_3x3/traffic/A1_10h/run_metadata.json` | `ab3034ab5ba6925fd06f183a81036569585b9708c54ddbb75f275f0e4c0693b0` | 一致 |
| `data/sumo/scenario_A_3x3/traffic/A1_10h/statistics/vehicle_count_per_second.csv` | `48be549d15cca7f5fbc34055f442000dfef4477e3667598a69df6d8c0a055aac` | 一致 |
| `data/sumo/scenario_A_3x3/traffic/A1_10h/statistics/vehicle_events.csv` | `a6850c8750c39baee2b0569c3eb6b901031ba5f3ccabfdfb1a3f543c8ddcb6db` | 一致 |
| `data/sumo/scenario_A_3x3/traffic/A1_10h/trajectories/vehicle_trajectories_10h.csv` | `82002f2542ad72cfaaf47d0de41f6bf590cdbd4329fcdad7c74229ead49a8e65` | 一致 |
| `results/model2/A1_10h/calibration/candidate_10_8_cache_statistics.json` | `7a36384097956d5c04643a6bec5873c1238d61718364b7e3a6a117b7d668e26b` | 一致 |
| `results/model2/A1_10h/calibration/candidate_10_8_calibration_manifest.json` | `786c2d2a297bb4966ac8f2a46c8cd6789fa1b7c6d5bf922e90ae3d3aa3f9487b` | 一致 |
| `results/model2/A1_10h/calibration/frozen_calibration_task_manifest.json` | `0bf58fb0b853a6a42f574fe30a855a63f28b43a62974170c98a1f37812a2ed31` | 一致 |
| `results/model2/A1_10h/calibration/frozen_calibration_task_records.jsonl` | `2424eaf8e7367d1470f06c20abb51017169f6023e0c2ee4f6d7c9f92d593248c` | 一致 |
| `results/model2/A1_10h/calibration/legacy_calibration_manifest.json` | `0e00db1c1b03a32c18a5efc5e80c1e558fbfe5e0960472334b4a4373b68d28f6` | 一致 |
| `results/model2/A1_10h/calibration/legacy_event_threshold_source.json` | `1307343c47e39198762d887bcd7cbe80ce08f2121510b6049efef8e8a0fe3874` | 一致 |
| `results/model2/A1_10h/informer/informer_best.pt` | `54d1c2c242a3a06bc14234a7a6cf90b46cbb04b7e9c31a362f1cf6f1e8c7b467` | 一致 |
| `results/model2/A1_10h/informer/informer_best.pt.sha256.json` | `7a1613e17c0d48421dc91db1e38c8bf21e1d23d5a96127f9e21dd0c327a06e45` | 一致 |
| `results/model2/A1_10h/informer/metadata.json` | `3dfefe1c12b07e897c3c55cb1faac55eb69f0d34ded3d242c57ec9154a950701` | 一致 |
| `results/model2/A1_10h/mappo/episode_plan.json` | `b887210f6433d7eb76f1919f00de492924667ad8090e01c3597e9710aabc85df` | 一致 |
| `模型2.pdf` | `d26db3bc0c5a9aa914cad492872f4898caac6f1c99213ee7bed0da7260c6dd66` | 一致 |

## 四、Informer 权重和数据隔离

现有 checkpoint 已完成 **6 个完整 Epoch**，最佳 Epoch 为 6，累计 61,764 次更新，最佳 DEV MSE 为 0.0048539948891687425。嵌入元数据的状态为 `trained=true`、`artifact_scope=formal_complete_epochs`。权重文件 SHA256 为 `54d1c2c242a3a06bc14234a7a6cf90b46cbb04b7e9c31a362f1cf6f1e8c7b467`。侧车、实测张量指纹与两份元数据都登记 `68f21067d303ea763f2231e72399d27811e587a3c4d8da441507f252c60fce57`。

实际 `InformerPredictor.load()` 成功。TRAIN 329,386 个样本，实际监督窗口范围 601–22200 s。DEV 51,515 个样本，窗口范围 22201–25800 s。按实际 NPZ 锚点验算了最早历史时刻和最后标签时刻，两角色无时间重叠。训练和开发数组、XY 统计的 SHA256 与冻结清单、权重内元数据和项目元数据一致。

模型使用 32 个历史点、末尾 16 个历史点加 8 个零位组成 Decoder 输入，输出未来 8 个位置。在线历史提取按当期活动车 ID、连续已观察时刻和当前点匹配，Decoder 不读取真实未来位置。`informer_sample_bias.py` 继续服务 `train-informer bias`，支持完整未来标签筛选偏差的只读复现。既有 checkpoint 内嵌的 NPZ 路径是原绝对路径，独立元数据是相同文件的相对路径。旧文件均保留原字节，未来制品直接从划分清单登记数组路径，以保持可移植性。

## 五、参考时延候选和 MAPPO 统计

### 候选状态和验证

`reference-candidate --output <新候选路径>` 可写出版本 2 的完整待审批清单。记录候选 ID、Git HEAD、工作区状态、计算源码和数据输入 SHA256、配置摘要、冻结任务清单及 records SHA256、拓扑和传播身份、原协议、三种参考时延聚合及事件阈值。候选始终保持 `candidate_only_approval_required` 和 `formal_reference_frozen=false`。输出路径既有文件会报冲突，正式发布文件名保留给正式发布流程。

新旧候选分别按其明确的版本核验。生成器和校验器共享版本 2 输入路径清单，覆盖当前校准和传播源码、冻结数据和配置。现有 10/8 MHz 候选保留原始身份及数值。它登记的 `preparation/prepare_run_inputs.py` SHA256 为 `ddc30421486aefcdc4a710c11d3161cb104b96487d9a240dd0a5d4e9144513ab`，当前为 `2803fd0ecb0f2b2b84ddc00ee02517e66ba5cd5d4d8fbcbc5913937bceaaf372`。真实预检报告变更路径以及两个摘要。该比对针对当前校准计算源码，上一阶段已废止的历史 SUMO 源码准入条件未重新引入。

### MAPPO 输出状态

`cache-statistics --output` 的文件严格只有 `statistics_by_node` 和 `provenance`。`source_code_sha256` 与 `service_order` 由同一次命令的标准输出中的 `diagnostics` 提供。无 `--output` 时仍可查看完整原诊断结果。保留 `1–10` 服务次序、现行统计公式、指纹算法和正式加载器的双字段校验。当前训练统计保持未冻结，`communication_quality_45`、收集窗口、任务种子、初始拓扑协议及网络结构均受原配置保护。

### 正式运行阻塞

- GA 预检仍缺可发布的 10/8 MHz 校准和正式逐服务参考时延。现有候选因计算源码变更而过期。
- TRAIN 还缺研究训练准入、正式缓存及 UAV 负载失衡阈值和冻结的节点特征统计。
- `run` 和 `evaluate` 也缺阈值、统计与正式策略路径。Informer 权重、数组、统计与时间隔离均已通过核验。

## 六、脚本清单与清理结果

下表覆盖用户指定的目录、根入口和实际主调用。各行已核对职责、入口、制品及导入方。核心配置路径统一来自 `config/project_config.json`，其中 `runtime.reference_calibration`、`experiment.task_arrivals`、`cache_mappo.training_feature_collection` 和 `uav_control.informer` 分别登记本阶段四类输入。独立命令的调用从 README 及统一 CLI 分派核实。

| 保留文件 | 职责 | 入口 | 读写或配置来源 | 调用或导入方 |
| --- | --- | --- | --- | --- |
| `core/parameter_initialization.py` | 统一拓扑、服务及参考时延参数构造 | 配置加载、准备和仿真共用 | 读取运行配置及拓扑 | `system_configuration.py`、`network_topology.py`、`prepare_run_inputs.py`、`prepare_task_arrivals.py`、`simulation_environment.py`、`test_targeted_regressions.py`、`uav_mobility_controller.py`、`uav_target_optimizer.py` |
| `core/project_configuration.py` | 统一配置解析及配置指纹 | 无独立写盘 | 读取 project_config.json | `parameter_initialization.py`、`system_configuration.py`、`informer_training.py`、`network_topology.py`、`prepare_run_inputs.py`、`prepare_task_arrivals.py`、`simulation_runner.py` |
| `core/system_configuration.py` | 模式准入及候选、正式统计验证 | validate 消费 | 读取统一配置、划分、计划及制品 | `informer_training.py`、`prepare_run_inputs.py`、`prepare_task_arrivals.py`、`verify_a1.py`、`simulation_runner.py`、`training_rollout_workers.py` |
| `informer/informer_predictor.py` | 正式 checkpoint 验证与在线预测 | UAV 与正式预检共用 | 读取权重、侧车和训练统计 | `system_configuration.py`、`informer_training.py`、`simulation_runner.py`、`uav_mobility_controller.py` |
| `informer/informer_sample_bias.py` | 复现完整未来标签筛选偏差 | train-informer bias | 读取轨迹、划分及 NPZ 样本 | `informer_training.py` |
| `informer/informer_training.py` | Informer 训练输入与权重管理 | train-informer | 读取 TRAIN/DEV 和 XY 统计，输出权重和元数据 | `simulation_runner.py` |
| `informer/prepare_informer_data.py` | 离线监督样本与坐标统计制备 | prepare-informer-data | 读取冻结轨迹和分区，写 NPZ 与统计 | `informer_sample_bias.py`、`informer_training.py`、`simulation_runner.py`、`reproduce_frozen_a1_manifests.py` |
| `preparation/prepare_run_inputs.py` | 校准任务、参考时延和 MAPPO 特征统计准备 | prepare-run-inputs | 读取冻结任务和统一配置，按操作写候选或统计 | `verify_a1.py`、`simulation_runner.py` |
| `preparation/prepare_task_arrivals.py` | GA-B 任务到达归档及规范任务序列化 | prepare-task-arrivals | 读取轨迹、DEV 划分和场景，写独立到达归档 | `system_configuration.py`、`simulation_runner.py` |
| `preparation/verify_a1.py` | A1 轨迹完整性核验 | verify-a1 | 读取冻结轨迹、计数、路网和事件 | `simulation_runner.py` |
| `simulation/request_prewarm.py` | 同分区请求历史预热 | 仿真启动调用 | 读取冻结观察窗口和显式种子 | `simulation_environment.py` |
| `simulation/rsu_service_popularity.py` | RSU 请求归属和流行度窗口 | 配置和仿真共用 | 消费当前任务与历史窗口 | `system_configuration.py`、`request_prewarm.py`、`simulation_environment.py` |
| `simulation/simulation_environment.py` | A1 轨迹/逐槽回放与任务接入 | 仿真、准备和求解器共用 | 读取冻结轨迹、计数和按模式选定的任务源 | `system_configuration.py`、`communication_model.py`、`network_topology.py`、`cpu_kkt.py`、`offloading_ga.py`、`solve_snapshot.py`、`prepare_run_inputs.py`、`prepare_task_arrivals.py`、`request_prewarm.py`、`rsu_service_popularity.py`、`simulation_runner.py`、`test_targeted_regressions.py`、`uav_screening_proxy.py`、`uav_target_optimizer.py` |
| `simulation/task_generation.py` | 统一 Zipf 任务抽样和服务算式 | 准备、仿真及参考校验共用 | 读取场景时隙，消费种子与车辆集合 | `parameter_initialization.py`、`system_configuration.py`、`communication_model.py`、`network_topology.py`、`urban_adaptation.py`、`cpu_kkt.py`、`solve_snapshot.py`、`prepare_run_inputs.py`、`prepare_task_arrivals.py`、`request_prewarm.py`、`rsu_service_popularity.py`、`simulation_environment.py`、`test_targeted_regressions.py`、`cache_lstm_mappo.py`、`cache_mappo_training.py`、`mappo_monitoring.py`、`uav_screening_proxy.py`、`uav_target_optimizer.py` |
| `simulation_runner.py` | 统一启动入口、模式分派和运行日志 | validate 等在线入口和离线 CLI | 读取配置与制品，写实验结果 | `training_rollout_workers.py` |
| `tools/plot_training_results.py` | 已结算批次和历史结果绘图 | plot-training-results | 读取训练日志并输出图表 | `simulation_runner.py` |
| `tools/reproduce_frozen_a1_manifests.py` | 核验冻结划分及计划可复现性 | README 所列独立模块命令 | 读取冻结轨迹并在临时目录比较清单 | 文档命令 |
| `training/batch_results.py` | 完整批次的事务发布和结果读取 | 训练、续训和绘图共用 | 读取或写批次制品 | `simulation_runner.py`、`plot_training_results.py`、`mappo_checkpoint.py`、`training_rollout_workers.py` |
| `training/cache_lstm_mappo.py` | 缓存策略网络、特征和节点上报 | 统计制备、训练与 UAV 共用 | 读取模型参数与当槽统计 | `system_configuration.py`、`prepare_run_inputs.py`、`simulation_runner.py`、`test_targeted_regressions.py`、`cache_mappo_training.py`、`mappo_checkpoint.py`、`mappo_monitoring.py`、`uav_mobility_controller.py`、`uav_predictive_greedy.py`、`uav_target_optimizer.py` |
| `training/cache_mappo_training.py` | 训练回合和 PPO 调度 | 正式训练调用 | 读取策略与窗口，输出训练过程制品 | `system_configuration.py`、`simulation_runner.py`、`training_rollout_workers.py` |
| `training/mappo_checkpoint.py` | 训练源码和运行指纹及断点管理 | 预检与训练共用 | 读写检查点及训练身份 | `system_configuration.py`、`simulation_runner.py`、`training_rollout_workers.py` |
| `training/mappo_monitoring.py` | 训练和开发评估监控 | 主程序及 Worker 共用 | 读取回合指标并记录进度 | `simulation_runner.py`、`training_rollout_workers.py` |
| `training/training_rollout_workers.py` | 并行回合 Worker | 训练调用 | 读取回合计划和快照，返回已采样回合 | `simulation_runner.py` |

`core`、`preparation`、`informer`、`simulation`、`training`、`tools` 的 `__init__.py` 属于各自包入口，全部保留。没有证据表明表内存在已被完整替代且无研究复现价值的独立脚本，本轮实际删除 **0 个脚本**。已移除重复任务服务算式和准备模块对主入口的不必要依赖。

## 七、实际修改、定向验证与 GitHub

| 文件 | 实际变更 |
| --- | --- |
| `preparation/prepare_run_inputs.py` | 已有冻结任务的严格校验、候选制品准备与排他写出、MAPPO 统计与诊断的输出边界。 |
| `preparation/prepare_task_arrivals.py` | 保留冻结字节格式，收纳规范任务行编码，复用唯一服务公式，移除对主入口的反向导入。 |
| `simulation_runner.py` | 运行任务记录复用规范任务行编码。 |
| `core/system_configuration.py` | 候选 schema、当前计算来源和数据指纹核验，以及带具体路径和摘要的过期诊断。 |
| `informer/informer_training.py` | 未来 checkpoint 的数据制品路径直接沿用冻结清单的登记值。 |
| `README.md` | 更新候选状态及两个离线输出接口。 |
| 本报告 | 记录上述检查、完整性基线与发布状态。 |

Python AST、现行配置和各 JSON 清单解析、实际加载与导入、GA-B 独立记录核验与字节复核、完整冻结校准记录复用及 `git diff --check` 均通过。用临时副本覆盖缺一文件、摘要错误、重复任务 ID、任务数不一致四种拒绝场景。候选接口通过替换数值计算的定向验证，验证了完整 manifest、指纹拒绝、同名保护及正式文件名防混用。MAPPO 接口的定向验证确认落盘只有两字段，诊断保留在标准输出。临时副本均随临时目录清理。只运行只读和定向接口验证。

代码提交 `8e30ee8142e32d5a2272b2ae4301791121a9c4f3` 已推送现有 `origin/main`，其 SHA 与远程查询一致。本报告单独追加为文档提交，交付回复登记追加后重新查询的最终 HEAD。六个现有文件有变更，新增本报告，删除文件为 0。

## 八、最终判断

| 问题 | 结论 |
| --- | --- |
| 四个模块是否完成工程整理 | 是，准备、读取、制品身份和来源验证接口已核对与修复。 |
| 是否存在重复的数据准备入口 | 指定链路内没有重复入口。开发归档、冻结校准任务、Informer 和 MAPPO 统计分别承担明确职责。 |
| 是否存在重复的任务生成实现 | 主链使用唯一 `TaskGenerator`，服务公式和任务行编码均各用一份。 |
| Informer 正式权重是否完整 | 是，6 个完整 Epoch 的 checkpoint、张量指纹、侧车、数组与 XY 统计匹配并可加载。 |
| 参考时延是否正式发布 | 仍处于候选阶段，历史候选的计算源码指纹已过期。 |
| MAPPO 统计是否已获得正式身份 | 统计输出接口已兼容正式 schema，当前目录尚无获准的正式制品。 |
| 是否还有不合理脚本依赖 | 已移除任务准备对主入口的反向依赖，指定链路未发现其他需立即拆除的依赖。 |
| 本轮实际删除哪些脚本 | 0 个。 |
| 是否可进入下一阶段 | 可进入下一阶段工程处理。正式联合仿真和训练仍受目前的准入条件限制。 |
