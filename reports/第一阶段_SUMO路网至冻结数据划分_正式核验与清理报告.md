# 第一阶段 SUMO 路网至冻结数据划分正式核验与清理报告

核验日期为 2026-12-08（UTC+08:00）。项目位于 `C:\Users\tangning\Desktop\code\adaptive_cache_mec`。起始分支为 `main`，HEAD 为 `a654924eb5fac20b10cce7d8f478ebc322446966`，Git 工作区及暂存区干净。实际激活 `adaptive_cache_mec`，解释器为 `C:\software\Anaconda_envs\envs\adaptive_cache_mec\python.exe`。

**当前项目配置只登记一套 A1_10h 冻结回放数据。** 本地正式路网和需求、10 小时轨迹、划分及身份通过核对。该数据集的研究准入仍登记为 `development_candidate`。数据读取已验证，MAPPO 启动、独立 GA-B 求解、开发回放和独立评价仍受现有配置和审批条件限制。

## 1. 本地项目盘点与当前数据链

盘点包含本地隐藏和 Git 忽略文件，排除 Git 内部文件。目录包括源码 `core/`、`network/`、`simulation/`、`preparation/`、`informer/`、`training/`、`optimization/`、`uav/`、`tools/`、`tests/`，统一配置 `config/`、制品 `data/` 与 `results/`、文档 `reports/`，以及本机编辑器设置、参考材料 `cankao/` 和原有空临时目录。SUMO 下有 `scenario_A_3x3/`、`scenario_B_real_map/` 和 `map/`，正式运行的 `scenario_name` 和 `traffic_name` 分别为 `scenario_A_3x3` 与 `A1_10h`。

| 阶段 | 实际输入 | 生成、准备或核验入口 | 输出及下游读取 |
| --- | --- | --- | --- |
| 场景 A 路网 | `scenario_A_3x3/config/network_config.json` 的网格、车道、限速和坐标系 | `simulation_runner.py generate-network` 分派至 `generate_network.py`，经 `netconvert` 合成 | 节点 `.nod.xml`、边 `.edg.xml`、正式 `.net.xml` 供交通路由、SUMO 和轨迹核验 |
| 稳定流来源 | 场景 A 路网、RSU/UAV 源配置、稳定流 SUMO/交通配置、核准 OD、路线预览、原短窗诊断配置 | `generate-a1-demand` 对应 `generate_A1_demand.py`，也由 `generate_A1_10h.py` 动态加载 | 10 小时生成器从该路径解析原始参数、OD、种子和源 SHA256 |
| 冻结 10 小时交通及采集 | 场景 A 路网、冻结原始 `vehicle_demand_10h.trips.xml`、由 `duarouter` 排出的 `vehicle_routes_10h.rou.xml` 和 `A1_10h.sumocfg` | `generate-a1-10h` 对应 `generate_A1_10h.py`，历史采集使用 SUMO 和 TraCI | `vehicle_trajectories_10h.csv`、正式 `vehicle_count_per_second.csv`、`vehicle_events.csv`、行程、实际路线、质量统计和 `run_metadata.json` |
| 轨迹质量 | 正式路网和上述冻结轨迹、计数、事件、元数据与划分 | `simulation_runner.py verify-a1` 调用 `preparation/verify_a1.py`，共享 `prepare_run_inputs.load_inputs` | 全窗质量和身份核验，校验后可继续读取相同冻结回放源 |
| 冻结划分与身份 | 轨迹、计数和元数据的实际哈希，冻结包登记，四角色区间、回合和种子 | `core/system_configuration.py` 读取并核对 `split_manifest.json`、冻结包和 `episode_plan.json`，`prepare_run_inputs.py` 共用身份。当前检出未找到专门的历史划分/回合计划生成入口 | 全项目共用同一 A1 时序划分，训练、DEV 选模、校准和独立评价按各自角色读取 |
| 下游 | 冻结源、分区、回合计划和各阶段配套制品 | `prepare-task-arrivals`、`prepare-informer-data`、Informer 样本及权重加载、`validate --for-mode …` | 开发归档与 GA-B、校准归档、Informer、MAPPO 和正式仿真均沿配置明确的源读取 |

### 1.1 SUMO 路网

`data/sumo/scenario_A_3x3/traffic/A1_10h/config/A1_10h.sumocfg` 从配置所在目录解析 `../../../network/scenario_A.net.xml` 及 `../routes/vehicle_routes_10h.rou.xml`。源预览 `A1.sumocfg` 使用同一路网及自己的 `A1_preview.rou.xml`。场景 A 路网包含 9 个路口、12 条双向走廊、24 条有向外部边和 24 条外部车道，间距 260 m，中心边界为 `[0,520] × [0,520] m`，单向一车道、宽 3.5 m，设计限速 50 km/h。J11 为优先交叉口，路网无信号控制逻辑。没有独立的 `.typ.xml`，边参数已由设计 JSON 和 `.edg.xml` 给出。

在项目临时目录用现有生成器和 `netconvert 1.27.1` 小规模合成路网，节点 XML 和边 XML 的 SHA256 与现存文件一致，网络 XML 去除生成注释后的元素、属性和内容完全一致。网络生成文件的字节含时间及输出路径，正式文件采用冻结哈希。该临时目录已清除。

场景 B 的 `cross_region_probe.sumocfg` 指向独立地图 `data/sumo/map/osm.net.xml.gz`（SHA256 `30379989e0f94505e30ed5ec27449367615847ab4baf1bfe2340d8c405388c7d`）和同目录探针路线。Gzip 可解析，580 条边（含内部边），两条探针路线中的道路均存在。场景 B 有独立裁剪配置、图和研究报告，内容哈希与 A 不同。扫描 `data/` 和 `results/` 的 161 个清理前文件，唯一同字节重复组是下文删除的 OD 副本。

### 1.2 交通需求和采集来源

- 正式需求使用 `A1_10h/demand/vehicle_demand_10h.trips.xml` 和 `A1_10h/routes/vehicle_routes_10h.rou.xml`。trips 记录原始起终边，routes 记录可由 SUMO 直接使用的边序列。
- 实测 11,355 个 trips 与 11,355 个 routes ID 一一对应，覆盖核准的 132 个 OD。每条路线的首末道路等于该 trip 的 OD，每条边及所有相邻有向连接均在正式网中。原始出发在 0.335–36596.346 s，路线出发时间与原始需求的最大四舍五入差为 0.005 s。`vehroute.xml` 与计划路线逐车边序列一致，轨迹中所有外部路段记录都属于对应车辆的实际路线。
- 采集配置为 600 s 预热、36,000 s 观测、总计 36,600 s，步长 1 s。Python 主种子 `20261130`，12 个独立泊松入口的总到达率为 `0.309093164492791 veh/s`，单入口 `0.025757763707732584 veh/s`。入口间隔种子为 `master+1009×entry_index`，出口洗牌轮转种子为 `master+50000+entry_index`。SUMO 种子 `23423` 由采集命令传入。元数据、路线头及本地预检支持 SUMO/duarouter `1.27.1`，车辆类型为 `A1_passenger`，跟驰 `Krauss`，换道 `LC2013`。采集 RSU 半径为 300 m。
- 源预检核对 12 项，网络、边和节点、网络/RSU/UAV 参数、稳定交通/SUMO 配置、OD、预览路线和诊断配置等 11 项一致。需求生成器实际 SHA256 `c5d0c2e06a56c24239330e5b34c24d729969853c16ebe616a075814fd87aff96`，历史登记 `4bd97106ed43b1528ecf5e8fb71f9b716485af4b5bd54a1dc35696cd57946567`。当前采集运行器 SHA256 `c1b1bbbf46d193b845b7c047b8afe8a37238527534f8abf762c48d59335a89e1`，采集时登记 `ca71d9590423945b9d2d984fd433af181e1ddee77ab792c811a5f6046727a1a4`，与元数据另记的报告修订摘要也不同。两条脚本路径在本地引用可达的 Git 历史中均未找到匹配采集原件的提交。预检只解析生成器，未执行其需求生成逻辑。
- `run_metadata.json` 的 10 小时交通配置、SUMO 配置、RSU 配置、trips、routes 摘要均与实际文件一致。稳态源受保护的历史运行前后哈希一致。冻结轨迹、逐秒计数和元数据分别由划分或包清单绑定，本地实际文件全部匹配。历史来源可追溯到脚本路径和命令，同字节重新采集仍不可证实。

## 2. 车辆轨迹质量

独立执行 `verify-a1` 全窗检查，并补充逐行位移、事件及实际路线核对。轨迹字段为 `time, vehicle_id, x, y, x_model2, y_model2, speed, angle, edge_id, lane_id, lane_position, vehicle_type`，与元数据完全一致。

| 检查 | 实测结果 |
| --- | --- |
| 秒级完整性 | 601–36600 s 的 36,000 个整数时刻全部存在，相邻间隔 1 s。逐秒计数文件含 1–36600 s，观测期 8–59 辆/秒，零空秒。 |
| 条数与唯一性 | 977,602 条，11,220 个车辆 ID，`(time, vehicle_id)` 无重复。966,382 对同车相邻记录连续，无缺失后重现。观测全窗逐秒车辆数与 CSV 条数一致。 |
| 坐标、道路、速度 | SUMO 坐标加 `(3.5,3.5) m` 后落在 `[0,527] × [0,527] m`，无非有限值、负速、非法车道或车道纵向位置异常，最大车道中心线残差约 `6.90×10⁻⁷ m`。速度 0–18.759834 m/s，1 秒速度差 −4.5 至 +2.6 m/s²。 |
| 位置突变 | 连续同车单秒位移大于 20 m 为 0，相邻速度上界乘 1 s 再加 3.5 m 的筛查命中 0。最大 18.721874 m，车辆 `A1_07_000160` 于 6534–6535 s 在 `H_r2_c0_c1_E_0` 同车道上从 `(83.313691,521.75)` 到 `(102.035565,521.75)`，与当秒速度吻合。 |
| 进入、离开、仿真边界 | 11,355 产生且全部插入，11,339 已到达，16 辆在 36600 s 仍活动，0 次 teleport。首帧已有 26 辆。观测窗内部无缺少进入/离场事件及超过 1 s 的对齐误差。 |
| 实际局部停车 | 速度低于 0.1 m/s 有 111,457 个车秒，占 11.40%，连续停留至少 61 个采样点的有 123 段。最长是 `A1_06_000030` 在 1310–1428 s 的 119 个采样点，位于 J11 东侧进口 `H_r1_c2_c1_W_0`，末点约 `(271.009784,265.25) m`。路口优先控制与连续同道状态支持局部排队，应保留这些观测。 |

原 `simulation_summary.json` 中的 `undeparted_records_with_depart_delay=16` 是历史统计字段口径问题。采集脚本对未到达且 `departDelay` 非零的记录计数。`tripinfo.xml` 中 16 个 `arrival=-1` 的 ID 与终止仍在网事件完全一致。示例 `A1_09_000929` 的 `depart=36502.00`、`departDelay=0.44`、`arrival=-1.00` 表示已插入且到观测结束仍未完成。保留原始字段和记录，正式计数按已插入 11,355、到达 11,339、末帧活动 16 解读。

## 3. 冻结划分与身份

### 3.1 实际时间、角色和历史隔离

下表利用正式 CSV 按清单的闭区间重计，不依赖清单声明的统计值。四区间完整覆盖 36,000 个观测秒，互不重叠。边界两侧连续出现的车辆分别为 25、34 和 19 辆，属于连续交通流的正常跨界，样本窗口按角色截断。

| 角色 | 划分 ID | 实际范围（秒，含端点） | 采样秒 | 车辆-秒行 | 每秒活动车辆范围 | 缺失或空秒 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| TRAIN | `train_6h` | 601–22200 | 21,600 | 592,054 | 10–59 | 0 |
| DEVELOPMENT | `development_1h` | 22201–25800 | 3,600 | 95,268 | 14–44 | 0 |
| CALIBRATION | `calibration_1h` | 25801–29400 | 3,600 | 99,984 | 14–49 | 0 |
| EVALUATE | `evaluate_2h` | 29401–36600 | 7,200 | 190,296 | 8–48 | 0 |

- **Informer**。直接读取两个 NPZ 的全部 `history_xy_m`、`future_xy_m`、锚点和车辆 ID。329,386 个训练样本和 51,515 个开发样本逐窗口、逐坐标与同车正式轨迹匹配，每个窗口为连续 32 历史点加 8 未来点。训练锚点为 632–22192 s，开发锚点为 22232–25792 s，窗口都在各自区间。重算仅 TRAIN 的 592,054 行均值和总体标准差，与冻结统计值差异低于 `10⁻⁹ m`，统计 ID 为 `deebadcdb0f3f3ccc31a9a08c068c0ae57325ab36ca7333bacd556b97862b8dc`。离线样本要求未来标签齐全，开发样本与 MAPPO DEV 同属开发分区，EVALUATE 未进入 Informer 拟合或选模。
- **MAPPO 回合**。逐一使用现有 `episode_window` 和 `episode_history_floor` 核对 536 个冻结回合，全部 60 秒，实际文件中的秒和计数完整。TRAIN 496 回合覆盖 360 个不同的 60 秒窗，其中 136 个用不同种子各执行两次。DEV 选模 20 个窗口，首末边界 22261–25740 s；独立评价 20 个窗口，首末边界 29581–36480 s。两者各有 1,200 个所选秒。开发 `run` 使用 22201–22260 s，首个 DEV 选模窗的有效历史及合成预热均从 22261 s 起。公开读取逻辑只用至多 31 个历史秒和最多 120 秒的同分区请求预热。独立评价首窗两类历史分别从 29550 和 29461 s 开始，均属于 EVALUATE。所有回合及历史均无 TRAIN/独立 EVALUATE 交叉。
- **种子身份**。计划主种子 `20261204`，声明派生规则 `model2_mappo_episode_seed_v1_sha256_u64_prefix_mod_2p63`，每个回合登记整型 `task_seed` 和 `torch_seed`，范围在 `[0, 2⁶³)`，536 个回合内的 1,072 个种子值各异。读入校验绑定数据集、划分 SHA 和主种子。执行时按划分、两种种子、窗口和显式历史下限形成回合身份，任务生成和 Torch 各消费登记值。开发 `run` 是独立配置的两种种子同为 `20261203` 的回放。当前可追溯的是冻结实际值，未在本地源码或路径可达历史中找到原派生脚本用于重算。
- **任务制品**。开发归档逐秒复核 22201–25800 s 和 95,268 项任务，实际车辆集合、位置和一车一项任务与轨迹相符，种子 `20261203`。归档覆盖 DEV 选模用的 1,200 秒，正式 `run` 仅读开发归档首 60 秒，选模按冻结回合种子在线生成任务。校准归档逐秒复核 25801–29400 s 和 99,984 项任务，实际时刻和车辆集合与校准窗相符，种子 `2026120301`。GA-B 只允许其登记的开发快照，不能用作独立评价。

### 3.2 当前数据身份与制品绑定

| 项 | 实测值及读取关系 |
| --- | --- |
| `dataset_id` | `A1_10h_development_candidate_82002f2542ad`，统一配置、划分、回合计划及冻结包一致。开发与校准派生归档反向指向该 A1 ID。 |
| `topology_id` | `af02d0bbeb9e7579b095a51113ac3c3f7d009cd71b0a02ad9cd6f7af09cc4442`。由当前统一配置、场景米制边界、节点和运行拓扑语义计算，与现有 10/8 MHz 校准候选一致。 |
| 开发任务采集拓扑 | `c016b27275eb32c5b230979ef4211aca8642230e3faa7f4aa45e20b5a051f4a5`，与开发归档全部记录一致。它是历史快照的采集身份。现行 `validate_arrival_archive` 对比可复用的 `baseline_context_sha256`、任务生成器、划分、原轨迹和任务文件摘要，另核对现场车辆及位置。实际预检通过该身份绑定。 |
| 轨迹 SHA256 | `82002f2542ad72cfaaf47d0de41f6bf590cdbd4329fcdad7c74229ead49a8e65`，划分、冻结包、制品库存、Informer 和任务/校准来源共同绑定。 |
| `split_manifest.json` SHA256 | `aceb79151f8336e6471a0d46015ade60b6f6974cb111db156c5fafc382735797`，计划及任务归档绑定此值。 |
| `episode_plan.json` SHA256 | `b887210f6433d7eb76f1919f00de492924667ad8090e01c3597e9710aabc85df`，训练、续训、策略发布和正式评价身份用此值。 |
| A1 数据身份清单 | `data/a1_10h_frozen_bundle_manifest.json`。另有唯一开发任务 `dataset_manifest.json`，登记派生任务归档及自身 JSONL 哈希。两份清单分别登记源数据和它的派生制品。 |

本地 `data/artifact_inventory.json` 的 13 项、本地冻结包登记的 21 项和 19 个按 ZIP 分发的对应成员全部通过大小及 SHA256 核验。README 登记的工作区外本机 ZIP 的 SHA256 为 `7c024c247fe6a81a248c8153209e5be28c003868d92ea0eefab24559b902b43c`。本轮只读核对 ZIP 备份，未恢复、未提取写入或修改备份。包清单仍保留 `source_generator_identity_unrecoverable`、`same_byte_regeneration_verified=false`、`research_training_acceptance=pending`。`split_manifest.json` 的历史 `episode_plan_status` 文字早于现行计划登记，正式代码从 `runtime.execution.episode_plan_path` 读实际计划并核验其 SHA。冻结文字照原样保存。

## 4. 保留清单

### 4.1 本轮范围正式配置、原始数据、冻结制品及配套证据（35 个）

| 项目相对路径 | 用途 | 数据身份或登记角色 | SHA256 | 使用方 |
| --- | --- | --- | --- | --- |
| `config/project_config.json` | 统一运行配置及当前拓扑、划分和回合登记 | 当前项目配置 | `81932dcddd20f8c949ac1afef680e26f8ec971f2dbcec2300005a97cec94c44a` | simulation_runner.py、core、network、准备工具 |
| `data/sumo/scenario_A_3x3/config/network_config.json` | 原始网格设计、坐标平移、1 秒时隙 | 冻结网格来源 | `45f01fd41fda28ea89ffc9c1150afab845a3d354464fd3fcf67f570444d3a38c` | generate_network.py、network_topology.py、simulation_environment.py、task_generation.py |
| `data/sumo/scenario_A_3x3/config/rsu_config.json` | 原场景的 9 个 RSU 及坐标 | 冻结来源 | `dc43afc44d382f73783df8378c0fc5908511f26c848b923080505e2a7f697ed7` | generate_A1_10h.py 派生 300 m 配置 |
| `data/sumo/scenario_A_3x3/config/uav_config.json` | 原场景 UAV 来源登记 | 冻结来源 | `de8079e19fc8c4148feee4695a6572d0488cb0b74f46892facbbf9696a089b9c` | A1_10h 来源预检 |
| `data/sumo/scenario_A_3x3/network/scenario_A.nod.xml` | 9 个路口的输入 | 冻结路网来源 | `c88bd6c84e0be274ae8f697a4800b0fb4c22f471dda6b90965ba3ae335c21319` | netconvert、A1_10h 来源预检 |
| `data/sumo/scenario_A_3x3/network/scenario_A.edg.xml` | 24 条有向边的输入 | 冻结路网来源 | `1275bbfef739cc377249dc92dff8068751cf5ed60017f4ebccfb2bc3b655b949` | netconvert、A1_10h 来源预检 |
| `data/sumo/scenario_A_3x3/network/scenario_A.net.xml` | 唯一正式 SUMO 路网 | scenario_A_3x3 | `cd1de8768bab170b1187321f9466ebfb98387982b0956c6c05a2888769ad63ed` | 两份 A 场景 SUMO 配置、duarouter、verify_a1.py |
| `data/sumo/scenario_A_3x3/traffic/A1_stable/config/A1_traffic_config.json` | 稳定流交通参数及候选记录 | 冻结来源 | `58df463041a101033f161979bf6c03911ba2a961029d31ddac45a3918932f83b` | A1 需求库、A1_10h 来源预检 |
| `data/sumo/scenario_A_3x3/traffic/A1_stable/config/A1.sumocfg` | 稳定流预览入口 | 冻结来源 | `d01c90fc76a437b03559167623ca6cdb851d0b3c94e719c33092fc0e742a0b65` | 稳定流生成器、A1_10h 来源预检 |
| `data/sumo/scenario_A_3x3/traffic/A1_stable/preview/A1_od_summary.csv` | 唯一 OD 输入，132 对与自由流距离/时间 | 冻结来源 | `4e0dec8de2108731b13fe9bc926f9edbb961438f3a32ebea32dcfd69f3bcf933` | 稳定流生成器、A1_10h required_inputs |
| `data/sumo/scenario_A_3x3/traffic/A1_stable/routes/A1_preview.rou.xml` | 稳定流来源预览路线 | 冻结来源 | `9cf110084e21d42bcabb0e6c7df64e99855a4d7d81c29d973e44be80c6e0e89b` | A1.sumocfg、A1_10h 来源预检 |
| `data/sumo/scenario_A_3x3/traffic/A1_stable/diagnostics/A1_0p309093_full_trace/diagnostic_config.json` | 短时试验种子、工具及 OD/路网摘要 | 冻结来源 | `496d7287de996c7879ab80d008c71189a89160412bc4367f3d48a15042c267ec` | A1_10h required_inputs |
| `data/sumo/scenario_A_3x3/traffic/A1_10h/config/A1_10h.sumocfg` | 10 小时实际 SUMO 配置 | A1_10h 冻结采集 | `3118e81fe731471cb28c079daa1ffba7755d84cfc81339c4ede22e04f7fad80f` | SUMO、generate_A1_10h.py |
| `data/sumo/scenario_A_3x3/traffic/A1_10h/config/A1_10h_traffic_config.json` | 10 小时生成配置快照 | A1_10h 冻结采集 | `a5249c2f9c762667e281096ff2b22ef6aa33344f3cf5fd1fd9917b42ffb56cfc` | run_metadata.json 哈希追溯 |
| `data/sumo/scenario_A_3x3/traffic/A1_10h/config/rsu_config_10h.json` | 采集分析的 9 个 RSU 与 300 m 半径 | A1_10h 冻结采集 | `85005cae525ef2e85396ab85d95a10f17679015f248e8e7522c5253ae1092370` | 生成报告、几何覆盖分析、元数据哈希 |
| `data/sumo/scenario_A_3x3/traffic/A1_10h/demand/vehicle_demand_10h.trips.xml` | 11,355 个原始 trips | A1_10h 冻结需求 | `9f7cb87665dc594962bd60ac152c06d65079fb3874830f2da9b1d4ce1bf21a36` | duarouter、10 小时生成器 |
| `data/sumo/scenario_A_3x3/traffic/A1_10h/routes/vehicle_routes_10h.rou.xml` | 11,355 条路线，正式 SUMO 直接需求输入 | A1_10h 冻结需求 | `e564e161408c74f8f63af3a1fb8d3afd161e207d7c9f87523e23860989ae93a3` | A1_10h.sumocfg、10 小时生成器 |
| `data/sumo/scenario_A_3x3/traffic/A1_10h/trajectories/vehicle_trajectories_10h.csv` | 977,602 行位置和运动状态 | 冻结数据集主输入 | `82002f2542ad72cfaaf47d0de41f6bf590cdbd4329fcdad7c74229ead49a8e65` | 回放、Informer、任务、校准、质量核验 |
| `data/sumo/scenario_A_3x3/traffic/A1_10h/statistics/vehicle_count_per_second.csv` | 唯一正式逐秒车辆数，含预热和观测 | 冻结数据集主计数 | `48be549d15cca7f5fbc34055f442000dfef4477e3667598a69df6d8c0a055aac` | 回放、Informer、任务、verify_a1.py |
| `data/sumo/scenario_A_3x3/traffic/A1_10h/statistics/vehicle_events.csv` | 生成、插入、离场、末帧事件 | 同批采集配套 | `a6850c8750c39baee2b0569c3eb6b901031ba5f3ccabfdfb1a3f543c8ddcb6db` | verify_a1.py、采集质量追溯 |
| `data/sumo/scenario_A_3x3/traffic/A1_10h/run_metadata.json` | 唯一采集运行元数据，记录来源和成品 | 由划分及冻结包绑定 | `ab3034ab5ba6925fd06f183a81036569585b9708c54ddbb75f275f0e4c0693b0` | 预检、回放、Informer、任务及质量核验 |
| `data/sumo/scenario_A_3x3/traffic/A1_10h/statistics/tripinfo.xml` | 实际行程与离场边界 | 同批采集证据 | `37714d4b2655bfe0814a0aa6a871d786070d692c9d0834be8639fc92ce758d13` | 生成器质量检查、采集报告 |
| `data/sumo/scenario_A_3x3/traffic/A1_10h/statistics/vehroute.xml` | 实际行驶路线与离开时间 | 同批采集证据 | `a799eef99c23222e52d048b4fcb925862aadad95c39fa02d052c3cbdaf1ed732` | 生成器质量检查、采集报告 |
| `data/sumo/scenario_A_3x3/traffic/A1_10h/statistics/simulation_summary.json` | 仿真计数及行程汇总 | 同批质量证据 | `585c34ebc51e51f9a7ceb6becbdf6e7eef1eaced593f6daa7b1f608153430f7c` | 采集报告、事件和轨迹交叉核验 |
| `data/sumo/scenario_A_3x3/traffic/A1_10h/statistics/entry_statistics_per_second.csv` | 逐入口每秒流量和排队 | 同批质量证据 | `cdf06e9444bb72b23f70fe14626a1575a849fe03fdb17fdc8317988968aa6247` | 生成器验证、采集报告 |
| `data/sumo/scenario_A_3x3/traffic/A1_10h/statistics/vehicle_count_per_hour.csv` | 10 小时汇总，含排队、速度及停车 | 同批质量证据 | `305c16a17cdcb42f6e7df0dabc970e4f5ddeaeb73e3e6f822c34cb1905ae8eb7` | 采集报告 |
| `data/sumo/scenario_A_3x3/traffic/A1_10h/statistics/edge_statistics_per_hour.csv` | 道路分小时流量和停车 | 同批质量证据 | `57128aa01dc59c395f8b205aeed8e18dcdc39f49b5547bcf539ad535109160d6` | 生成器道路报告 |
| `data/sumo/scenario_A_3x3/traffic/A1_10h/statistics/edge_statistics_summary.csv` | 全窗逐道路汇总 | 同批质量证据 | `bcbe68a22ccafc15fe33ccbd69e75e8929550c9b5a2d0eedeae61f93b63b2906` | 生成器道路报告 |
| `data/sumo/scenario_A_3x3/traffic/A1_10h/statistics/od_statistics.csv` | 逐 OD 的仿真实际到达 | 同批质量证据 | `54b76e89f4252bc92009c9f922048b1b71735d52cecf34fb04092addbca5174e` | 采集验收报告 |
| `data/sumo/scenario_A_3x3/traffic/A1_10h/statistics/od_route_statistics.csv` | 逐 OD 的路由制备统计 | 同批质量证据 | `077ee5a04cfd9aa4c0b565925a9cf11ea614cadd3c72cd950469096538b177a0` | 路线生成证据 |
| `data/sumo/scenario_A_3x3/traffic/A1_10h/statistics/hourly_active_vehicle_count.png` | 质量报告的逐小时图 | 同批质量证据 | `5b2991b306f8fe7c230bc36e6bb388bbefab6eb782bed828a647ce2fb009b183` | A1_10h 采集核验报告 |
| `data/model2_preparation/A1_10h_stage6/split_manifest.json` | 唯一四角色时序划分，绑定轨迹、计数、元数据及 Informer 样本 | 冻结数据集 | `aceb79151f8336e6471a0d46015ade60b6f6974cb111db156c5fafc382735797` | 正式预检、校准、任务、Informer、回合计划 |
| `results/model2/A1_10h/mappo/episode_plan.json` | 唯一 TRAIN、DEV 选模、独立评价计划 | 冻结数据集、划分 SHA、主种子 20261204 | `b887210f6433d7eb76f1919f00de492924667ad8090e01c3597e9710aabc85df` | system_configuration.py、训练、评价、策略身份 |
| `data/a1_10h_frozen_bundle_manifest.json` | 唯一 A1 冻结包身份及分发登记 | A1 数据集 ID、轨迹 SHA，准入待审批 | `79aea08da1934b7315059568b7d4f643890315e0471de371c1b94fdb45d75a7b` | 正式预检和 README 恢复制品 |
| `data/artifact_inventory.json` | 跨制品版本、大小与哈希目录 | 冻结包登记成员 | `b98639bf8b9603dfbbe6725d984171408ea64613fef6cd2730c358200bfd4a4d` | 数据恢复与制品核验 |

### 4.2 本轮保留的生成、核验和共享读取脚本（12 个）

| 项目相对路径 | 用途 | 使用入口 | SHA256 |
| --- | --- | --- | --- |
| `simulation_runner.py` | 统一命令分派和正式运行入口 | README、离线生成/核验、训练、Worker、开发回放、独立评价及 GA | `be401d2415efb02ccc2babb77b6e3fce5c5936640f47891bf45e583e535302bd` |
| `data/sumo/scenario_A_3x3/scripts/generate_network.py` | 由设计 JSON 生成节点、道路和 SUMO 路网 | `generate-network` 入口 | `9709f6880773a8f8a227d5a95270c3efa52a8305a5f0b378260fbad27d5d1ee9` |
| `data/sumo/scenario_A_3x3/traffic/A1_stable/scripts/generate_A1_demand.py` | 需求生成库和稳定流入口，本地源码身份与历史采集登记不同 | `generate-a1-demand` 及 `generate_A1_10h.py` 动态加载 | `c5d0c2e06a56c24239330e5b34c24d729969853c16ebe616a075814fd87aff96` |
| `data/sumo/scenario_A_3x3/traffic/A1_10h/scripts/generate_A1_10h.py` | 来源预检、10 小时路线制备和轨迹采集，本地源码身份与历史采集登记不同 | `generate-a1-10h` 入口 | `c1b1bbbf46d193b845b7c047b8afe8a37238527534f8abf762c48d59335a89e1` |
| `preparation/verify_a1.py` | 独立的冻结轨迹全窗质量核验 | `verify-a1` 入口，读取路网、轨迹、逐秒计数和事件 | `76ad1e2b342778a1c96a7630b904d15d513829b9aae6b32cac14624f73062154` |
| `preparation/prepare_run_inputs.py` | 冻结轨迹、计数、划分和校准任务身份读取与校验 | `verify_a1.py`、`prepare-run-inputs` | `ddc30421486aefcdc4a710c11d3161cb104b96487d9a240dd0a5d4e9144513ab` |
| `core/system_configuration.py` | 冻结清单及回合读取、角色和历史窗口校验、制品与运行预检 | `simulation_runner.py`、准备脚本、各模式及 Worker | `4749f2bf826631b3d82b54277399934395073c076bf7437bb1bc81c0cef35663` |
| `core/project_configuration.py` | 统一 JSON 解析，训练和校准语义指纹 | `system_configuration.py`、准备脚本、运行入口 | `9d1605536c95d2d59ca9e94e58987878aa13396c5e3ffecc658062c1529a7811` |
| `core/parameter_initialization.py` | 通过统一配置建立基线环境参数和拓扑 | `system_configuration.py`、准备脚本、回放初始化 | `111dc87db00dcb4cb763e283fe086ccd75f54f3c8e4f8ceedb992ce208b7f29a` |
| `network/network_topology.py` | 解算场景边界和节点拓扑，计算当前 `topology_id` | 基线、任务归档预检、通信和训练/策略身份 | `082342566ff16d13c8dfc8bd690872b84ed0766b9548571c02ffcc34b3d69d2b` |
| `simulation/simulation_environment.py` | 逐秒轨迹回放、事件边界和因果历史入口 | 质量核验的共享初始化、任务批次、训练、仿真、GA | `c17da223e9be0979af1206b91f507a4788b9704bf473705450128315a7b74884` |
| `simulation/request_prewarm.py` | 用同一分区的轨迹和独立派生种子构造请求历史 | 回放环境、MAPPO 及正式仿真 | `d044adca8c3fbc5c583d25dfaeb2551847864a1600856082b01c3e82577929e1` |

`preparation/prepare_task_arrivals.py`、`informer/prepare_informer_data.py`、`informer/informer_sample_bias.py`、`informer/informer_training.py`、`informer/informer_predictor.py`、`simulation/task_generation.py`、`training/training_rollout_workers.py` 及检查点/策略、优化、通信和 UAV 模块均保留，作为后续阶段的实际消费者，不计入上表。现有 `prepare-informer-data` 可制备数组并更新其试验清单，冻结文件继续通过当前固定路径复用。未执行该写入入口。冻结划分与回合的现有配套职责由共享配置、读取和校验脚本承担。

### 4.3 本次交叉验证的下游数据和来源（17 个）

| 项目相对路径 | 用途 | 数据身份或登记角色 | SHA256 | 使用方 |
| --- | --- | --- | --- | --- |
| `data/model2_preparation/A1_10h_stage6/informer/train.npz` | 329,386 个样本 | train_6h | `ebd69604805061e892e97756b7d32efa7d0dde5792a9b18407751c8f04b8c3cc` | Informer 离线训练 |
| `data/model2_preparation/A1_10h_stage6/informer/development.npz` | 51,515 个样本 | development_1h | `9b978da504f9913c66bdffb3302d5db68a009c7669055bf944632c8a73f4f7e5` | Informer 离线选模 |
| `data/model2_preparation/A1_10h_stage6/informer/training_xy_statistics.json` | 米制坐标均值、总体标准差 | 仅 train_6h | `f02a3a8e7969c7bb24a2eb1deb92f7770a349a7cd44fb85d7c24209436fae285` | Informer 训练和推理 |
| `results/model2/A1_10h/informer/informer_best.pt` | 冻结权重 | informer_xy_v1 epoch 6 | `54d1c2c242a3a06bc14234a7a6cf90b46cbb04b7e9c31a362f1cf6f1e8c7b467` | InformerPredictor、MAPPO 和正式仿真预检 |
| `results/model2/A1_10h/informer/informer_best.pt.sha256.json` | 权重文件及 state dict 摘要 | 配对冻结权重 | `7a1613e17c0d48421dc91db1e38c8bf21e1d23d5a96127f9e21dd0c327a06e45` | InformerPredictor.load |
| `results/model2/A1_10h/informer/metadata.json` | 训练记录及样本审核说明 | 同批权重的可读配套 | `3dfefe1c12b07e897c3c55cb1faac55eb69f0d34ded3d242c57ec9154a950701` | 实验追溯，预检加载权重内的嵌入元数据 |
| `data/model2_preparation/task_arrivals/model2_a1_gaB_20261203_v1/dataset_manifest.json` | 开发任务归档身份 | model2_a1_gaB_20261203_v1 | `847b378d85a7f166fc53913b38282cbd390c13589261ff0e8da23fbd5b631d72` | validate_arrival_archive、GA 和 run |
| `data/model2_preparation/task_arrivals/model2_a1_gaB_20261203_v1/task_records.jsonl` | 冻结开发任务到达记录 | 95,268 项任务 | `62b440b9e4de3203cc649e889e664e8fd7eed9261c82ab6977832c78680d9e15` | FrozenTaskArrivalReplay、GA 快照 |
| `results/model2/A1_10h/calibration/frozen_calibration_task_manifest.json` | 校准任务身份和种子 | calibration_1h，种子 2026120301 | `0bf58fb0b853a6a42f574fe30a855a63f28b43a62974170c98a1f37812a2ed31` | frozen_calibration_inputs、候选校准预检 |
| `results/model2/A1_10h/calibration/frozen_calibration_task_records.jsonl` | 冻结校准任务记录 | 99,984 项任务 | `2424eaf8e7367d1470f06c20abb51017169f6023e0c2ee4f6d7c9f92d593248c` | FrozenCalibrationTaskSource |
| `results/model2/A1_10h/calibration/candidate_10_8_calibration_manifest.json` | 10/8 MHz 参考时延候选 | 当前拓扑、校准任务，待发布 | `786c2d2a297bb4966ac8f2a46c8cd6789fa1b7c6d5bf922e90ae3d3aa3f9487b` | verify_reference_artifacts |
| `results/model2/A1_10h/calibration/candidate_10_8_cache_statistics.json` | 10/8 MHz 候选缓存统计 | 待审批 | `7a36384097956d5c04643a6bec5873c1238d61718364b7e3a6a117b7d668e26b` | 候选校准分析及追溯 |
| `results/model2/A1_10h/calibration/legacy_event_threshold_source.json` | 事件阈值历史来源登记 | 历史校准身份 | `1307343c47e39198762d887bcd7cbe80ce08f2121510b6049efef8e8a0fe3874` | read_calibration_threshold_source |
| `results/model2/A1_10h/calibration/legacy_calibration_manifest.json` | 历史阈值来源清单 | 由历史来源登记指向 | `0e00db1c1b03a32c18a5efc5e80c1e558fbfe5e0960472334b4a4373b68d28f6` | read_calibration_threshold_source |
| `data/scenario_assets/A1_urban/A1_urban_candidate.json` | 城市传播场景 | 当前拓扑和运行传播参数 | `c5c65b97207f6a02e374ceb561ceb11785ae62ca29becab73e4eeee3a5cb233f` | network、system_configuration.py |
| `data/scenario_assets/A1_urban/A1_urban_buildings.json` | 建筑遮挡几何 | 当前场景传播资产 | `07b337a6b59b1d347120ff6a1df33f7cb41c8f06fd40b7ee7a7e9cba97fa6e2b` | network、system_configuration.py |
| `模型2.pdf` | 任务和模型的研究来源 | 冻结包成员 | `d26db3bc0c5a9aa914cad492872f4898caac6f1c99213ee7bed0da7260c6dd66` | 任务归档身份及实验追溯 |

## 5. 下游依赖复核

扫描含忽略文件的项目树并追踪 Python 导入、离线命令注册、实际动态路径、`subprocess` 工具调用、配置和元数据，以及现存通配符调用。`simulation_runner.py` 离线分派用 `import_module`。10 小时脚本通过 `required_inputs` 取源路径，再以 `spec_from_file_location` 加载需求生成器，生成流程调用 `duarouter`，路网生成调用 `netconvert`，采集由 TraCI 启动 SUMO。现行源码里的训练指纹 `*.py` 枚举、归档 `*.jsonl` 枚举和 A1 输出 `rglob` 防覆盖守卫分别服务于运行源码身份、日志或结果、保护生成输出，未发现将清理项动态装入正式读取的入口。

| 消费环节 | 实际读取和约束 |
| --- | --- |
| 回放和核验 | `simulation_environment.py` 由 `scenario_name/traffic_name` 拼出 `data/sumo/.../traffic/A1_10h`，用 `run_metadata.json`、`trajectories/vehicle_trajectories_10h.csv` 与 `statistics/vehicle_count_per_second.csv` 建立逐槽读取。`verify_a1.py` 额外读取 `scenario_A.net.xml` 与 `vehicle_events.csv`。 |
| Informer 和 UAV | 样本准备、采样偏差核验按清单与逐秒文件读取真实位置。训练输入加载对比两个 NPZ 与冻结统计；运行加载 `informer_best.pt`、配对摘要和 `training_xy_statistics.json`，核对数据集、场景、样本审核与数组哈希。UAV 在线预测走该配套权重和当期可用历史。 |
| 任务生成、开发回放和 GA-B | `prepare_task_arrivals.py` 动态按实验任务 ID 拼接 `task_arrivals/<dataset_id>/{dataset_manifest.json,task_records.jsonl}`；`TaskGenerator` 从场景设计配置读 1 秒并用回合任务种子。`run` 走归档首 60 秒。独立 GA-B 核对同一任务归档、已登记快照及当前车辆，已有参考校准审批问题仍在。 |
| 校准与训练统计 | `prepare_run_inputs.py` 从统一配置读取专用校准任务清单和记录，按冻结分区与种子检查，训练统计要求只来自 TRAIN 的登记窗口。10/8 MHz 校准候选、历史事件阈值来源及其回链均保留。 |
| MAPPO 与正式仿真 | `core/system_configuration.py` 的模式预检绑定配置、轨迹和计数、包清单、划分、回合计划、当前拓扑、Informer 和校准。`simulation_runner.py` 及 Worker 用相同的窗口、种子和路径。正式策略与恢复路径还核对训练参数、代码、回合计划、模型和环境指纹。 |

## 6. 实际删除清单

只对逐项核准的绝对解析路径执行文件级删除，执行前再次核对大小、SHA256、项目归属和冻结包保护集合。源配置中的 `preview_files`、既有报告及历史快照保留原登记。旧报告若引用已清理的历史副本，可用本表定位等价来源。已将第四轮历史报告的路线生成摘要链接改指保留的 `run_metadata.json` 内嵌对象。历史报告的其他文字照原样保留。

| 原始相对路径 | 用途 | 原有引用 | 删除原因与核验证据 | 字节 | 删除前 SHA256 |
| --- | --- | --- | --- | ---: | --- |
| `data/sumo/scenario_A_3x3/traffic/A1_10h/demand/verified_A1_od_summary.csv` | 132 个 OD 的生成批次副本 | `generate_A1_10h.py` 写出，历史报告列出。 | 当前生成器读取的源表仍在，两表 SHA256 完全相同，冻结元数据继续绑定该摘要。 | 6,139 | `4e0dec8de2108731b13fe9bc926f9edbb961438f3a32ebea32dcfd69f3bcf933` |
| `data/sumo/scenario_A_3x3/traffic/A1_10h/analysis_300m/coverage/vehicle_rsu_reachability_300m.csv` | 逐车逐秒 300 m 可达明细 | 历史专项报告和历史资产表列出，现行代码无读取点。 | 按正式轨迹顺序从 `rsu_config_10h.json` 计算最近 RSU、欧氏距离和 300 m 内 RSU，977,602 行字段逐项相同，重算字节 SHA256 完全一致。 | 93,169,525 | `ba7df6957e8d5da746d7e2cf9a569bfc2d388018aade8ce9522339ec76416569` |
| `data/sumo/scenario_A_3x3/traffic/A1_stable/diagnostics/A1_0p309093_full_trace/vehicle_trajectories.csv` | 0.309093 veh/s 的短窗诊断轨迹 | 历史短窗和空间报告读取，短诊断命令产生后核验自己的输出。 | 与冻结成品的 601–2400 s 全部 49,646 条记录配对，车道和边一致，位置及速度在正式输出的小数精度内一致。 | 5,662,262 | `e0ebdb3e7319dab323d19ae228ac6fb5d9128d3ff139e3ed8943dea9477142a7` |
| `data/sumo/scenario_A_3x3/traffic/A1_stable/preview/A1_entry_summary.csv` | 12 入口预览汇总 | 预览生成器写出，交通配置 `preview_files` 和历史报告记录其输出。 | 0.370000 veh/s 的候选预览产物，10 小时 `required_inputs` 和正式回放均无需读取。 | 944 | `00539b740ab9f08482f8993917a35c4a6650eeb2bd0da6bebe294c4a902888c8` |
| `data/sumo/scenario_A_3x3/traffic/A1_stable/preview/A1_rsu_region_per_minute.csv` | 30 分钟 RSU 分区统计 | 预览生成器写出，交通配置 `preview_files` 和历史报告记录其输出。 | 0.370000 veh/s 的候选预览产物，10 小时 `required_inputs` 和正式回放均无需读取。 | 4,497 | `9d549173d0b1cb8325ce5fd3d7f122fb18c37a03c884159781d5ca33dab78251` |
| `data/sumo/scenario_A_3x3/traffic/A1_stable/preview/vehicle_count_per_minute.csv` | 30 行预览分钟汇总 | 预览生成器写出，交通配置 `preview_files` 和历史报告记录其输出。 | 0.370000 veh/s 的候选预览产物，10 小时 `required_inputs` 和正式回放均无需读取。 | 4,220 | `2f19fbf6ad83bc566bcf3e2189380e32e1c3327d8c69a2bc3e0afae93d1bf05e` |
| `data/sumo/scenario_A_3x3/traffic/A1_stable/preview/vehicle_count_per_second.csv` | 1,800 行预览秒级计数 | 预览生成器写出，交通配置 `preview_files` 和历史报告记录其输出。 | 0.370000 veh/s 的候选预览产物，10 小时 `required_inputs` 和正式回放均无需读取。 | 151,029 | `87f2c187fb083ff856355dd162b9ae2d370318d7785e0a2e6cbbfd39480530b3` |
| `data/sumo/scenario_A_3x3/traffic/A1_stable/preview/vehicle_trace_sample.csv` | 1,053 行、12 辆车的预览样本 | 预览生成器写出，交通配置 `preview_files` 和历史报告记录其输出。 | 0.370000 veh/s 的候选预览产物，10 小时 `required_inputs` 和正式回放均无需读取。 | 119,802 | `1776ee24a1902455251c866f9188281d57170dcb3fe4907f74662043c8de8e3e` |
| `data/sumo/scenario_A_3x3/traffic/A1_10h/statistics/route_generation_summary.json` | 路线生成摘要副本 | 生成器写出，历史清理报告链接到原路径。 | 与 `run_metadata.json` 的内嵌 `route_generation_summary` 逐字段相同，预制需求校验读取内嵌对象。 | 2,105 | `ad3c6c89d58e19a99de798e389f3d2bf274137c8530bb9d9962c238ed4d8b9b9` |

## 7. 未解决问题及暂留材料

1. **采集复现**。本地源预检清理前后均为 `inconsistent`，差异仍为 `source_generator`。当前采集运行器也与历史记录不同。原脚本精确字节及冻结回合派生脚本未在本地已检查的源码与路径历史中找到。保留可读取的固定 replay 成品和所有现行生成入口及原始来源。
2. **实验准入**。A1 交通验收标志为 `false`，训练研究审批为 `pending`。正式训练还缺正式发布的 10/8 MHz 逐服务参考时延、事件阈值和冻结的训练节点特征统计。`run` 和 `evaluate` 同时缺登记的正式策略。GA-B 缺已发布的逐服务参考时延和候选校准审批。各项在清理前已存在。
3. **独立研究证据**。保留场景 B 的真实地图、裁剪配置及探针，保留 A1_10h 的其他 300 m 专项统计、图和报告，它们记录独立分析且报告中所述历史分析脚本 `analyze_A1_10h_300m.py` 本地不存在。`data/scenario_assets/A1_urban/A1_urban_radio_profile.json` 的当前运行读取未确认，保留为研究配套。短窗的 `diagnostic_config.json` 为正式来源输入，其旧路线、原始事件和汇总继续支撑历史运行追溯。短窗 `vehicle_count_per_second.csv` 在 1365 s 有一条排队数和正式记录不同，逐入口文件在 `H_r2_c0_c1_E` 的 1365–1366 s 有计划出发和排队差异，旧事件还有专属的 2400 s 终止边界。保留这些有独立内容的统计。

## 8. 清理结果与最终结论

| 计数项 | 结果 |
| --- | ---: |
| 清理前项目文件（含隐藏和忽略，排除 Git 内部文件） | 470 |
| 清理后、写入报告前 | 461 |
| 含本报告的最终项目文件 | 462 |
| 实际删除 | 9（8 个 Git 跟踪文件，1 个 Git 忽略文件） |
| 删除数据总大小 | 99,120,523 B（94.53 MiB） |
| 本轮保留正式配置与数据、划分、身份和同批证据 | 35 |
| 本轮保留正式生成、核验和共享读取脚本 | 12 |
| 另核对保留的下游数据及来源 | 17 |

清理后逐一重算 `data/` 和 `results/` 内全部 152 个保留文件的 SHA256，与清理前一致。三份 SUMO 配置的输入均存在。`verify-a1` 再次通过，`generate-a1-10h --check-inputs` 复现既有源码差异；48 个项目 Python 文件通过语法解析。Informer 实际准备读取、开发归档验证、冻结校准任务身份和回合计划均通过。`ga`、`train`、`run`、`evaluate` 四类只读配置预检的 `issues` 和 `warnings` 与清理前完全相同，未新增文件缺失或身份问题。

| 问题 | 结论 |
| --- | --- |
| 正式 SUMO 路网 | `data/sumo/scenario_A_3x3/network/scenario_A.net.xml`，实际采集入口为 `A1_10h/config/A1_10h.sumocfg`。 |
| 正式交通需求 | `A1_10h/routes/vehicle_routes_10h.rou.xml`，唯一对应上游 `A1_10h/demand/vehicle_demand_10h.trips.xml` 和稳定流核准 OD。 |
| 正式轨迹 | `A1_10h/trajectories/vehicle_trajectories_10h.csv`，配套 `statistics/vehicle_count_per_second.csv` 和 `run_metadata.json`。独立质量核验脚本为 `preparation/verify_a1.py`。 |
| 正式冻结划分 | `data/model2_preparation/A1_10h_stage6/split_manifest.json`，现行调度为 `results/model2/A1_10h/mappo/episode_plan.json`。 |
| 正式数据身份 | `data/a1_10h_frozen_bundle_manifest.json` 登记唯一 A1 源，每个下游制品从其各自清单绑定该数据集和 SHA256。 |
| 后续是否可以使用 | Informer 输入及配套权重路径、任务归档、校准任务和 MAPPO/正式仿真的数据读取链可以继续使用。 |
| 阻塞 | 仍缺精确历史源码与正式研究准入，以及现有预检列出的校准发布、统计和策略条件。清理没有增加运行依赖缺口。 |

本轮未重新生成 10 小时轨迹或冻结划分，未修改研究算法、参数或数据身份，未运行训练、大规模 GA 或正式仿真。未创建分支、提交或上传。本轮产生的路网核对临时目录已清除，数据检查脚本通过标准输入执行。

