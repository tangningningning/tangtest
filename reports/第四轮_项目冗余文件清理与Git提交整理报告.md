# 第四轮 项目冗余文件清理与 Git 提交整理报告

本轮核对了上一轮清单的全部 255 项变化，实际删除 63 个文件。其中 62 个属于该清单，另有 1 个是同一中断评估留下的本地冻结策略副本。直接删除的文件占 32,806,753 字节（31.29 MiB）。第三轮五个源码改动和未跟踪报告均通过前后 SHA256 比对。

## Git 基线与清理规模

本地唯一操作分支为 `main`，HEAD 为 `4653e0ed48f5300c589c79269502ea1642523147`。本地 `origin/main` 与 GitHub 实查 `refs/heads/main` 均为 `1496ca2626a8a25654ec7d88791d60aa812f656e`。本地领先 1 个合并提交，落后 0 个，未分叉。上一轮文件清单逐行匹配 `git diff --name-status origin/main HEAD`，包括 254 项新增和 1 项修改。

| 范围 | 清理前文件数 | 清理后文件数 | 清理前字节数 | 清理后字节数 |
| --- | ---: | ---: | ---: | ---: |
| 项目工作目录，不含 `.git` | 687 | 625 | 7,691,277,998 | 7,658,554,541 |
| Git 元数据和对象 | 1,072 | 1,072 | 1,414,151,522 | 1,414,151,522 |
| 项目总计 | 1,759 | 1,697 | 9,105,429,520 | 9,072,706,063 |

统计为普通文件逻辑长度，计入本地忽略文件和本报告，跳过符号链接和目录联接。工作目录净减少 32,723,457 字节（31.21 MiB），受新增报告和两项文本文档改动影响。

## 删除依据与最新有效版本

- **旧短训配置** `project_config.short32.json` 只在历史审计中作为当时的文件列出。它将训练上限字段从 500 改为 32，还保留两个旧 `greedy_kkt_top3` 模式字段。现行训练使用 `project_config.final_candidate.json`，其有效计划是 496 个训练回合。短训通过 `--train-episodes 32` 明确选取冻结清单前 32 回合，并通过 20 个开发集回合的只读预检。保留 `project_config.json`，它仍是其他入口的默认配置。最终候选配置补丁仍由校准报告引用，保留作历史差异证据。 [正式配置入口](../core/project_configuration.py#L7) · [训练入口](../simulation_runner.py#L1107)
- **场景 B 相同 JSON**。源地图统计副本与 `map_crop_config.json` 字节及 SHA256 均一致（`5f6add0bb1f1ec4f1d34857aa157e57ca35602072d0b9db3cfa8e690b2e875f7`）。保留后者及其中的地图和路网数据。原报告两处输出说明合为一个有效链接，原结论未改。 [场景 B 裁剪报告](../data/sumo/scenario_B_real_map/reports/真实地图场景B_1600m区域裁剪报告.md#L131)
- **两个 duarouter 日志**。stdout 只有步进与成功输出，stderr 只有旧命令行参数弃用提示。全仓库只有脚本写入点。生成命令、版本、路线校验、路线与需求文件哈希仍记录在生成汇总。 [写入点](../data/sumo/scenario_A_3x3/traffic/A1_10h/scripts/generate_A1_10h.py#L604) · [路线生成汇总](../data/sumo/scenario_A_3x3/traffic/A1_10h/statistics/route_generation_summary.json)
- **中断的 Worker 暂存**。对应 `selection-112`。主运行状态为 `interrupted`，检查点和边界停在 **104 个训练回合、13 次 PPO 更新和 13 次开发评估**。没有第 112 回合的模型选择记录。暂存里 2 个开发回合单独完成、6 个中断，未形成完整评估。主运行目录保有少量已经追加的链接记录，全部原样保留。临时 `frozen_policy.pt` 是 Worker 采集时共用的策略参数副本，恢复训练显式读取主检查点。核查时没有训练或 Worker 进程占用目录。 [Worker 暂存创建与清理](../training/training_rollout_workers.py#L60) · [完整批次检查点提交](../simulation_runner.py#L913) · [旧训练边界](新一轮MAPPO训练准备报告.md#L5)
- **保留有效重复用途**。稳定流量预览 `A1_od_summary.csv` 与 `verified_A1_od_summary.csv` 字节相同。前者仍由 A1_10h 生成器按原路径读取，后者是冻结生成批次保留的输入快照。原始驻留统计亦是复核报告对照材料，复核表只替代后续指标使用口径。各阶段独立审计、归档结果和实际应用过的第二轮补丁均保留。 [OD 输入](../data/sumo/scenario_A_3x3/traffic/A1_10h/scripts/generate_A1_10h.py#L217) · [输入快照](../data/sumo/scenario_A_3x3/traffic/A1_10h/scripts/generate_A1_10h.py#L524) · [驻留复核](../data/sumo/scenario_A_3x3/traffic/A1_stable/reports/A1车辆驻留时间与中心道路停车专项核查报告.md#L49)

### 删除文件完整清单

- `config/project_config.short32.json`，21,655 字节。
- `data/sumo/scenario_A_3x3/traffic/A1_10h/statistics/duarouter_stderr.txt`，75 字节。
- `data/sumo/scenario_A_3x3/traffic/A1_10h/statistics/duarouter_stdout.txt`，6,393 字节。
- `data/sumo/scenario_B_real_map/config/source_map_statistics.json`，5,075 字节。

以下 59 个路径均相对于 `results/model2/A1_10h/20261206T092055Z-a4b315ef/worker-selection-112/` ，删除依据为同一未结算评估。其中 `frozen_policy.pt` 是原 Git 清单外已忽略的暂存文件。清理后移除了 8 个已空的回合目录和暂存根目录。

- `selection-112-episode-1/best_links.jsonl`，1,545,465 字节。
- `selection-112-episode-1/cache_events.jsonl`，23,216 字节。
- `selection-112-episode-1/configuration_snapshot.json`，125 字节。
- `selection-112-episode-1/episodes.jsonl`，3,048 字节。
- `selection-112-episode-1/rsu_service_popularity.jsonl`，863,410 字节。
- `selection-112-episode-1/slots.jsonl`，1,256,313 字节。
- `selection-112-episode-1/snapshots.jsonl`，7,605,519 字节。
- `selection-112-episode-1/solve_stages.jsonl`，41,304 字节。
- `selection-112-episode-1/uav_candidates.jsonl`，147,321 字节。
- `selection-112-episode-2/best_links.jsonl`，1,073,708 字节。
- `selection-112-episode-2/cache_events.jsonl`，11,535 字节。
- `selection-112-episode-2/configuration_snapshot.json`，125 字节。
- `selection-112-episode-2/episodes.jsonl`，3,116 字节。
- `selection-112-episode-2/rsu_service_popularity.jsonl`，743,756 字节。
- `selection-112-episode-2/slots.jsonl`，970,575 字节。
- `selection-112-episode-2/snapshots.jsonl`，5,545,452 字节。
- `selection-112-episode-2/solve_stages.jsonl`，41,304 字节。
- `selection-112-episode-2/uav_candidates.jsonl`，142,878 字节。
- `selection-112-episode-3/best_links.jsonl`，832,073 字节。
- `selection-112-episode-3/configuration_snapshot.json`，125 字节。
- `selection-112-episode-3/diagnostics.jsonl`，727 字节。
- `selection-112-episode-3/episodes.jsonl`，727 字节。
- `selection-112-episode-3/rsu_service_popularity.jsonl`，501,948 字节。
- `selection-112-episode-3/slots.jsonl`，702,075 字节。
- `selection-112-episode-3/snapshots.jsonl`，4,634,379 字节。
- `selection-112-episode-3/solve_stages.jsonl`，24,916 字节。
- `selection-112-episode-3/uav_candidates.jsonl`，104,925 字节。
- `selection-112-episode-4/configuration_snapshot.json`，125 字节。
- `selection-112-episode-4/diagnostics.jsonl`，167 字节。
- `selection-112-episode-4/episodes.jsonl`，167 字节。
- `selection-112-episode-5/best_links.jsonl`，21,425 字节。
- `selection-112-episode-5/configuration_snapshot.json`，125 字节。
- `selection-112-episode-5/diagnostics.jsonl`，666 字节。
- `selection-112-episode-5/episodes.jsonl`，666 字节。
- `selection-112-episode-5/rsu_service_popularity.jsonl`，26,137 字节。
- `selection-112-episode-5/slots.jsonl`，18,417 字节。
- `selection-112-episode-5/snapshots.jsonl`，251,056 字节。
- `selection-112-episode-5/solve_stages.jsonl`，1,234 字节。
- `selection-112-episode-5/uav_candidates.jsonl`，195,845 字节。
- `selection-112-episode-6/best_links.jsonl`，41,568 字节。
- `selection-112-episode-6/configuration_snapshot.json`，125 字节。
- `selection-112-episode-6/diagnostics.jsonl`，665 字节。
- `selection-112-episode-6/episodes.jsonl`，665 字节。
- `selection-112-episode-6/rsu_service_popularity.jsonl`，39,100 字节。
- `selection-112-episode-6/slots.jsonl`，35,737 字节。
- `selection-112-episode-6/snapshots.jsonl`，389,479 字节。
- `selection-112-episode-6/solve_stages.jsonl`，1,919 字节。
- `selection-112-episode-6/uav_candidates.jsonl`，116,555 字节。
- `selection-112-episode-7/configuration_snapshot.json`，125 字节。
- `selection-112-episode-7/diagnostics.jsonl`，596 字节。
- `selection-112-episode-7/episodes.jsonl`，596 字节。
- `selection-112-episode-7/rsu_service_popularity.jsonl`，13,026 字节。
- `selection-112-episode-7/solve_stages.jsonl`，141 字节。
- `selection-112-episode-8/configuration_snapshot.json`，125 字节。
- `selection-112-episode-8/diagnostics.jsonl`，604 字节。
- `selection-112-episode-8/episodes.jsonl`，604 字节。
- `selection-112-episode-8/rsu_service_popularity.jsonl`，13,238 字节。
- `selection-112-episode-8/solve_stages.jsonl`，141 字节。
- `frozen_policy.pt`，4,782,451 字节。

## 大文件与忽略规则

读取 255 项文件的实际字节后，按文件长度缩小重复候选，再比对完整 SHA256。找到 9 组字节相同的候选，涉及场景 B 两份 JSON、两种用途的 OD 资料及 7 组 Worker 暂存文件。保留的大文件中，达到 100 MiB 的有以下文件。

- `results/model2/A1_10h/20261206T092055Z-a4b315ef/snapshots.jsonl`，2608.94 MiB。
- `results/model2/A1_10h/20261206T084446Z-72e07c5b/snapshots.jsonl`，763.10 MiB。
- `results/model2/A1_10h/20261206T092055Z-a4b315ef/best_links.jsonl`，539.88 MiB。
- `results/model2/A1_10h/20261206T092055Z-a4b315ef/slots.jsonl`，440.08 MiB。
- `results/model2/A1_10h/20261206T092055Z-a4b315ef/rsu_service_popularity.jsonl`，298.15 MiB。
- `results/model2/A1_10h/20261206T084446Z-72e07c5b/best_links.jsonl`，159.84 MiB。
- `results/model2/A1_10h/20261206T084446Z-72e07c5b/slots.jsonl`，130.80 MiB。
- `data/sumo/scenario_A_3x3/traffic/A1_10h/trajectories/vehicle_trajectories_10h.csv`，124.50 MiB。

`.gitignore` 只新增 `/results/model2/**/worker-*/` 和 A1_10h 两个精确过程日志路径规则。现有权重、NPZ 的外部制品管理规则继续生效。实际用 `git check-ignore --no-index` 确认新规则命中暂存和过程日志，正式候选配置、A1_10h 冻结轨迹和任务归档未被新规则忽略。 [忽略规则](../.gitignore#L30) · [冻结制品管理](../README.md#L41)

## 正式制品与最小验证

`data/artifact_inventory.json` 中 13 项在清理前后均存在，长度和 SHA256 均与清单一致。5 个主要权重及检查点也与清理前的 SHA256 一致，包括两个训练运行的主检查点、各自最佳检查点和 Informer 最佳权重。两份项目配置、制品清单、第三轮五个源码文件和第三轮报告的 SHA256 均未变化。

| 清单路径 | 字节数 | 实际且预期 SHA256 |
| --- | ---: | --- |
| `模型2.pdf` | 1,062,298 | `d26db3bc0c5a9aa914cad492872f4898caac6f1c99213ee7bed0da7260c6dd66` |
| `data/sumo/scenario_A_3x3/traffic/A1_10h/trajectories/vehicle_trajectories_10h.csv` | 130,545,737 | `82002f2542ad72cfaaf47d0de41f6bf590cdbd4329fcdad7c74229ead49a8e65` |
| `data/sumo/scenario_A_3x3/traffic/A1_10h/statistics/vehicle_count_per_second.csv` | 2,133,102 | `48be549d15cca7f5fbc34055f442000dfef4477e3667598a69df6d8c0a055aac` |
| `data/sumo/scenario_A_3x3/traffic/A1_10h/statistics/vehicle_events.csv` | 2,633,532 | `a6850c8750c39baee2b0569c3eb6b901031ba5f3ccabfdfb1a3f543c8ddcb6db` |
| `data/sumo/scenario_A_3x3/traffic/A1_10h/routes/vehicle_routes_10h.rou.xml` | 2,199,359 | `e564e161408c74f8f63af3a1fb8d3afd161e207d7c9f87523e23860989ae93a3` |
| `data/sumo/scenario_A_3x3/network/scenario_A.net.xml` | 33,236 | `cd1de8768bab170b1187321f9466ebfb98387982b0956c6c05a2888769ad63ed` |
| `data/model2_preparation/A1_10h_stage6/informer/train.npz` | 5,694,739 | `ebd69604805061e892e97756b7d32efa7d0dde5792a9b18407751c8f04b8c3cc` |
| `data/model2_preparation/A1_10h_stage6/informer/development.npz` | 903,132 | `9b978da504f9913c66bdffb3302d5db68a009c7669055bf944632c8a73f4f7e5` |
| `data/model2_preparation/A1_10h_stage6/informer/training_xy_statistics.json` | 974 | `f02a3a8e7969c7bb24a2eb1deb92f7770a349a7cd44fb85d7c24209436fae285` |
| `data/model2_preparation/task_arrivals/model2_a1_gaB_20261203_v1/dataset_manifest.json` | 18,263 | `847b378d85a7f166fc53913b38282cbd390c13589261ff0e8da23fbd5b631d72` |
| `data/model2_preparation/task_arrivals/model2_a1_gaB_20261203_v1/task_records.jsonl` | 11,153,712 | `62b440b9e4de3203cc649e889e664e8fd7eed9261c82ab6977832c78680d9e15` |
| `data/model2_preparation/A1_10h_stage6/split_manifest.json` | 4,652 | `aceb79151f8336e6471a0d46015ade60b6f6974cb111db156c5fafc382735797` |
| `results/model2/A1_10h/informer_v1/informer_best.pt` | 45,250,204 | `54d1c2c242a3a06bc14234a7a6cf90b46cbb04b7e9c31a362f1cf6f1e8c7b467` |

- `adaptive_cache_mec` 环境中的 9 个文件 AST 语法检查通过。正式入口只读 `validate` 的默认计划为 496/20，清理后 32 回合覆盖的正式配置预检为 32/20，均 `ready=true`。数据源仍携带原有 `development_candidate` 数据地位提示。
- `git diff --check` 通过。删除引用检查无失效运行入口，唯一保留的已删过程日志代码引用为生成时写入点。旧审计的清单仍记录旧路径，场景 B 现行文档链接已改到保留中的 JSON。
- 未运行 MAPPO、SUMO、Informer 训练、GA 或 KKT 求解。未创建分支，未提交或推送，未改写历史或清理 Git 对象。

## 工作区状态与待确认事项

清理后暂存区为空。工作区有 7 个修改文件（第三轮 5 个源码、`.gitignore`、场景 B 报告）、62 个已跟踪删除和 2 份未跟踪报告（第三、第四轮）。原本领先的合并提交仍完整保留，工作目录的删除不会缩减其历史对象。删除前后的正式文件指纹见本报告验证段落。

待人工确认的是 `.agents/skills/ponytail/SKILL.md` 是否仍需在项目内保留。它是已安装的协作说明，正式训练无运行引用，本轮保留。完整清单中的独立场景 B 探针和历史 A1 诊断有可追溯用途，未因较旧而删除。

## 255 个文件逐项分类

| 分类 | 定义 | 数量 |
| --- | --- | ---: |
| A | 正式源码 | 1 |
| B | 正式配置与工程配置 | 7 |
| C | 冻结原始数据 | 15 |
| D | 正式训练必需数据 | 2 |
| E | 必要模型权重、检查点与配套元数据 | 1 |
| F | 正式或已完成的独立实验结果 | 141 |
| G | 必要审计报告与证据 | 25 |
| H | 被取代的版本或确定相同的副本 | 2 |
| I | 确认的临时文件与运行垃圾 | 60 |
| J | 待人工确认 | 1 |

下表逐项保留清理前的文件长度、内容线索和处置依据。JSON 以字段为内容线索，表格以首行字段为线索，图形以 PNG 尺寸或 PDF 签名为线索。已保留的格式副本只有在具有同一用途且无需维持来源链路时才作删除判断。

| 序号 | 分类 | 处置 | 项目相对路径 | 清理前字节数 | 用途或处置依据 |
| ---: | --- | --- | --- | ---: | --- |
| 1 | J | 保留 | `.agents/skills/ponytail/SKILL.md` | 3,496 | 既有 Ponytail 技能说明。正式入口不加载，仍可能用于项目协作。--- |
| 2 | B | 保留并更新 | `.gitignore` | 303 | Git 管理配置，只新增 Worker 暂存和两个路由过程日志规则。# 解释器缓存、编辑器和临时文件 |
| 3 | H | 删除 | `config/project_config.short32.json` | 21,655 | 旧 `greedy_kkt_top3` 短训副本，正式候选配置配合 `--train-episodes 32` 已通过预检。JSON: experiment, model2_baseline, network, runtime |
| 4 | C | 保留 | `data/model2_preparation/task_arrivals/model2_a1_gaB_20261203_v1/task_records.jsonl` | 11,153,712 | 冻结 GA 任务归档，制品清单与归档读取入口可追溯。JSONL: active_vehicle_ids, dataset_id, episode_id, ga_snapshot_selected |
| 5 | F | 保留 | `data/sumo/scenario_A_3x3/traffic/A1_10h/analysis_300m/coverage/rsu_vehicle_coverage_per_second_300m.csv` | 4,995,377 | A1_10h 300 m 覆盖范围、可达性与覆盖缺失审计。time,hour_index,rsu_id,covered_active_vehicle_count |
| 6 | F | 保留 | `data/sumo/scenario_A_3x3/traffic/A1_10h/analysis_300m/coverage/vehicle_reachable_set_changes_300m.csv` | 10,315,067 | A1_10h 300 m 覆盖范围、可达性与覆盖缺失审计。time,vehicle_id,previous_reachable_rsu_ids,current_reachable_rsu_ids,added_rsu_ids,removed_rsu_ids,previous_state_start_time,previous_s |
| 7 | F | 保留 | `data/sumo/scenario_A_3x3/traffic/A1_10h/analysis_300m/coverage/vehicle_rsu_reachability_300m.csv` | 93,169,525 | A1_10h 300 m 覆盖范围、可达性与覆盖缺失审计。time,vehicle_id,x_sumo,y_sumo,x_model2,y_model2,nearest_rsu_id,nearest_rsu_distance_m,reachable_rsu_count,reachable_rsu_ids |
| 8 | F | 保留 | `data/sumo/scenario_A_3x3/traffic/A1_10h/analysis_300m/coverage/vehicle_uncovered_episodes_300m.csv` | 88 | A1_10h 300 m 覆盖范围、可达性与覆盖缺失审计。vehicle_id,start_time,end_time,sample_count,sample_span_s,end_reason,right_censored |
| 9 | F | 保留 | `data/sumo/scenario_A_3x3/traffic/A1_10h/analysis_300m/dwell/dwell_censoring_summary_300m.csv` | 2,015 | A1_10h 300 m 驻留时间与截断统计。rsu_id,censoring_reason,episode_count,share_within_rsu |
| 10 | F | 保留 | `data/sumo/scenario_A_3x3/traffic/A1_10h/analysis_300m/dwell/rsu_dwell_distribution_300m.csv` | 3,483 | A1_10h 300 m 驻留时间与截断统计。rsu_id,sample_span_bin_s,lower_inclusive_s,upper_exclusive_s,episode_count,share_of_uncensored_episodes |
| 11 | F | 保留 | `data/sumo/scenario_A_3x3/traffic/A1_10h/analysis_300m/dwell/vehicle_rsu_dwell_episodes_300m.csv` | 12,411,784 | A1_10h 300 m 驻留时间与截断统计。vehicle_id,rsu_id,start_time,end_time,sample_count,dwell_span_s,sample_equivalent_s,start_distance_m,end_distance_m,left_censored,right |
| 12 | F | 保留 | `data/sumo/scenario_A_3x3/traffic/A1_10h/analysis_300m/dwell/vehicle_rsu_dwell_summary_300m.csv` | 1,942 | A1_10h 300 m 驻留时间与截断统计。rsu_id,episode_count_total,complete_uncensored_episode_count,left_censored_count,observation_right_censored_count,network_exit_interval |
| 13 | F | 保留 | `data/sumo/scenario_A_3x3/traffic/A1_10h/analysis_300m/figures/edge_05_06_mean_speed_per_hour_10h.png` | 103,936 | A1_10h 300 m 覆盖或中心道路分析图。PNG 1620×900 |
| 14 | F | 保留 | `data/sumo/scenario_A_3x3/traffic/A1_10h/analysis_300m/figures/edge_05_06_stop_duration_distribution_10h.png` | 44,322 | A1_10h 300 m 覆盖或中心道路分析图。PNG 1440×900 |
| 15 | F | 保留 | `data/sumo/scenario_A_3x3/traffic/A1_10h/analysis_300m/figures/edge_05_06_stop_positions_10h.png` | 81,304 | A1_10h 300 m 覆盖或中心道路分析图。PNG 2160×900 |
| 16 | F | 保留 | `data/sumo/scenario_A_3x3/traffic/A1_10h/analysis_300m/figures/edge_05_06_stop_positions_near_J11_10h.png` | 57,538 | A1_10h 300 m 覆盖或中心道路分析图。PNG 2160×576 |
| 17 | F | 保留 | `data/sumo/scenario_A_3x3/traffic/A1_10h/analysis_300m/figures/edge_05_06_stop_share_per_hour_10h.png` | 112,320 | A1_10h 300 m 覆盖或中心道路分析图。PNG 1620×900 |
| 18 | F | 保留 | `data/sumo/scenario_A_3x3/traffic/A1_10h/analysis_300m/figures/edge_05_06_vehicle_count_per_second_10h.png` | 302,499 | A1_10h 300 m 覆盖或中心道路分析图。PNG 2160×864 |
| 19 | F | 保留 | `data/sumo/scenario_A_3x3/traffic/A1_10h/analysis_300m/figures/j11_approach_flow_10h.png` | 51,509 | A1_10h 300 m 覆盖或中心道路分析图。PNG 1620×900 |
| 20 | F | 保留 | `data/sumo/scenario_A_3x3/traffic/A1_10h/analysis_300m/figures/multirsu_coverage_spatial_map_300m.png` | 59,571 | A1_10h 300 m 覆盖或中心道路分析图。PNG 1440×1260 |
| 21 | F | 保留 | `data/sumo/scenario_A_3x3/traffic/A1_10h/analysis_300m/figures/reachability_multiplicity_300m.png` | 47,358 | A1_10h 300 m 覆盖或中心道路分析图。PNG 1350×900 |
| 22 | F | 保留 | `data/sumo/scenario_A_3x3/traffic/A1_10h/analysis_300m/figures/reachable_set_change_frequency_300m.png` | 73,072 | A1_10h 300 m 覆盖或中心道路分析图。PNG 1980×846 |
| 23 | F | 保留 | `data/sumo/scenario_A_3x3/traffic/A1_10h/analysis_300m/figures/rsu_dwell_distributions_300m.png` | 47,506 | A1_10h 300 m 覆盖或中心道路分析图。PNG 1800×990 |
| 24 | F | 保留 | `data/sumo/scenario_A_3x3/traffic/A1_10h/analysis_300m/figures/rsu_hourly_covered_vehicles_300m.png` | 163,968 | A1_10h 300 m 覆盖或中心道路分析图。PNG 1800×990 |
| 25 | F | 保留 | `data/sumo/scenario_A_3x3/traffic/A1_10h/analysis_300m/figures/rsu_overlap_map_300m.png` | 149,010 | A1_10h 300 m 覆盖或中心道路分析图。PNG 1440×1260 |
| 26 | F | 保留 | `data/sumo/scenario_A_3x3/traffic/A1_10h/analysis_300m/figures/rsu_positions_and_300m_coverage.png` | 144,890 | A1_10h 300 m 覆盖或中心道路分析图。PNG 1440×1260 |
| 27 | F | 保留 | `data/sumo/scenario_A_3x3/traffic/A1_10h/analysis_300m/figures/vehicle_spatial_heatmap_10h.png` | 71,850 | A1_10h 300 m 覆盖或中心道路分析图。PNG 1440×1260 |
| 28 | F | 保留 | `data/sumo/scenario_A_3x3/traffic/A1_10h/analysis_300m/traffic/edge_05_06_flow_10h.csv` | 1,982,979 | A1_10h 中心道路流量、速度和停车现象分析。vehicle_id,edge_id,junction_id,target_05_or_06,entry_time,entry_time_lower,entry_time_upper,entry_time_source,last_sample_time,sample_c |
| 29 | F | 保留 | `data/sumo/scenario_A_3x3/traffic/A1_10h/analysis_300m/traffic/edge_05_06_per_hour_10h.csv` | 38,789 | A1_10h 中心道路流量、速度和停车现象分析。hour_index,start_time_s,end_time_s,edge_id,edge_role,from_node,to_node,lane_count,lane_length_m,speed_limit_mps,vehicle_samples,mean_ve |
| 30 | F | 保留 | `data/sumo/scenario_A_3x3/traffic/A1_10h/analysis_300m/traffic/edge_05_06_per_second_10h.csv` | 8,767,071 | A1_10h 中心道路流量、速度和停车现象分析。time,hour_index,edge_id,target_05_or_06,active_vehicle_count,stopped_vehicle_count,mean_speed_mps,stopped_sample_share,entered_edge_cou |
| 31 | F | 保留 | `data/sumo/scenario_A_3x3/traffic/A1_10h/analysis_300m/traffic/edge_05_06_stop_episodes_10h.csv` | 877,702 | A1_10h 中心道路流量、速度和停车现象分析。vehicle_id,edge_id,lane_id,junction_id,stop_start_time,stop_end_time,sample_count,stop_sample_span_s,sample_equivalent_s,mean_stopped_s |
| 32 | F | 保留 | `data/sumo/scenario_A_3x3/traffic/A1_10h/analysis_300m/traffic/edge_05_06_stop_position_10h.csv` | 10,582,597 | A1_10h 中心道路流量、速度和停车现象分析。time,hour_index,vehicle_id,edge_id,lane_id,speed_mps,x_sumo,y_sumo,lane_position_m,distance_to_J11_m,centerline_residual_m |
| 33 | F | 保留 | `data/sumo/scenario_A_3x3/traffic/A1_10h/analysis_300m/traffic/j11_movements_10h.csv` | 892 | A1_10h 中心道路流量、速度和停车现象分析。junction_id,from_edge,to_edge,direction,state,via,from_lane,to_lane,incoming_priority,outgoing_priority,planned_actual_route_count,obse |
| 34 | C | 保留 | `data/sumo/scenario_A_3x3/traffic/A1_10h/demand/vehicle_demand_10h.trips.xml` | 1,620,627 | A1_10h 生成批次的冻结需求、路由、车辆事件或原始输出。<?xml version='1.0' encoding='UTF-8'?> |
| 35 | C | 保留 | `data/sumo/scenario_A_3x3/traffic/A1_10h/demand/verified_A1_od_summary.csv` | 6,139 | 10 小时冻结生成批次保存的核准 OD 输入快照，源路径仍被生成器使用。entry_edge,exit_edge,generated,inserted,completed,route_length_m,freeflow_route_time_s |
| 36 | C | 保留 | `data/sumo/scenario_A_3x3/traffic/A1_10h/routes/vehicle_routes_10h.rou.xml` | 2,199,359 | A1_10h 生成批次的冻结需求、路由、车辆事件或原始输出。<?xml version="1.0" encoding="UTF-8"?> |
| 37 | I | 删除 | `data/sumo/scenario_A_3x3/traffic/A1_10h/statistics/duarouter_stderr.txt` | 75 | 仅旧命令参数弃用提示，由脚本写出，无读取方。Warning: Please note that 't' is deprecated. |
| 38 | I | 删除 | `data/sumo/scenario_A_3x3/traffic/A1_10h/statistics/duarouter_stdout.txt` | 6,393 | 路由生成进度与成功提示，由脚本写出，无读取方。Reading up to time step: 0.34 |
| 39 | F | 保留 | `data/sumo/scenario_A_3x3/traffic/A1_10h/statistics/edge_statistics_per_hour.csv` | 87,856 | 正式 A1_10h 路网、OD、入口或活动车辆统计。hour_index,start_time_s,end_time_s,edge_id,edge_type,is_external_edge,active_vehicle_samples,stopped_vehicle_samples,speed_sum,speed_sa |
| 40 | F | 保留 | `data/sumo/scenario_A_3x3/traffic/A1_10h/statistics/edge_statistics_summary.csv` | 6,689 | 正式 A1_10h 路网、OD、入口或活动车辆统计。edge_id,edge_type,is_external_edge,active_vehicle_samples,mean_vehicles_per_second_over_observation,max_active_per_second,stopped_vehic |
| 41 | F | 保留 | `data/sumo/scenario_A_3x3/traffic/A1_10h/statistics/entry_statistics_per_second.csv` | 22,304,170 | 正式 A1_10h 路网、OD、入口或活动车辆统计。time,phase,entry_index,entry_id,entry_edge_id,planned_departure_count,inserted_count,pending_vehicle_count,entry_stopped_vehicle_count |
| 42 | F | 保留 | `data/sumo/scenario_A_3x3/traffic/A1_10h/statistics/hourly_active_vehicle_count.png` | 104,109 | 正式 A1_10h 路网、OD、入口或活动车辆统计。PNG 1800×990 |
| 43 | F | 保留 | `data/sumo/scenario_A_3x3/traffic/A1_10h/statistics/od_route_statistics.csv` | 7,293 | 正式 A1_10h 路网、OD、入口或活动车辆统计。entry_edge,exit_edge,generated_vehicle_count,actual_route_count,unique_route_sequences,mean_route_length_m,historical_verified_route_le |
| 44 | F | 保留 | `data/sumo/scenario_A_3x3/traffic/A1_10h/statistics/od_statistics.csv` | 7,403 | 正式 A1_10h 路网、OD、入口或活动车辆统计。entry_edge,exit_edge,generated_count,inserted_count,completed_count,mean_actual_route_length_m,verified_od_route_length_m,verified_free |
| 45 | C | 保留 | `data/sumo/scenario_A_3x3/traffic/A1_10h/statistics/tripinfo.xml` | 5,155,167 | A1_10h 生成批次的冻结需求、路由、车辆事件或原始输出。<?xml version="1.0" encoding="UTF-8"?> |
| 46 | D | 保留 | `data/sumo/scenario_A_3x3/traffic/A1_10h/statistics/vehicle_count_per_second.csv` | 2,133,102 | 冻结 A1_10h 回放所需的轨迹或逐秒车辆计数，制品清单核验通过。time,phase,observation_hour,active_vehicle_count,planned_departure_count,departed_count,arrived_count,pending_vehicle_count,entry_stopp |
| 47 | C | 保留 | `data/sumo/scenario_A_3x3/traffic/A1_10h/statistics/vehicle_events.csv` | 2,633,532 | A1_10h 生成批次的冻结需求、路由、车辆事件或原始输出。time,event_type,vehicle_id,phase,entry_edge,exit_edge,detail |
| 48 | C | 保留 | `data/sumo/scenario_A_3x3/traffic/A1_10h/statistics/vehroute.xml` | 3,159,794 | A1_10h 生成批次的冻结需求、路由、车辆事件或原始输出。<?xml version="1.0" encoding="UTF-8"?> |
| 49 | D | 保留 | `data/sumo/scenario_A_3x3/traffic/A1_10h/trajectories/vehicle_trajectories_10h.csv` | 130,545,737 | 冻结 A1_10h 回放所需的轨迹或逐秒车辆计数，制品清单核验通过。time,vehicle_id,x,y,x_model2,y_model2,speed,angle,edge_id,lane_id,lane_position,vehicle_type |
| 50 | B | 保留 | `data/sumo/scenario_A_3x3/traffic/A1_stable/config/A1.sumocfg` | 335 | A1 生成器直接读取，A1_10h 数据元信息记载其源输入身份。<?xml version="1.0" encoding="UTF-8"?> |
| 51 | B | 保留 | `data/sumo/scenario_A_3x3/traffic/A1_stable/config/A1_traffic_config.json` | 33,776 | A1 生成器直接读取，A1_10h 数据元信息记载其源输入身份。JSON: scenario_id, status, network_file, network_source_files_read_only |
| 52 | B | 保留 | `data/sumo/scenario_A_3x3/traffic/A1_stable/diagnostics/A1_0p309093_full_trace/diagnostic_config.json` | 7,969 | 独立流量窗口的随机种子、观测起点以及路由来源记录。JSON: run_status, scenario_id, sumo_version, sumo_binary |
| 53 | C | 保留 | `data/sumo/scenario_A_3x3/traffic/A1_stable/diagnostics/A1_0p309093_full_trace/entry_statistics_per_second.csv` | 773,014 | 独立 A1 稳定交通流验证的冻结路线、逐秒事件或诊断轨迹。time,entry_id,entry_edge_id,planned_departure_count,inserted_count,pending_vehicle_count,entry_stopped_vehicle_count |
| 54 | C | 保留 | `data/sumo/scenario_A_3x3/traffic/A1_stable/diagnostics/A1_0p309093_full_trace/routes/A1_diagnostic_2400.rou.xml` | 137,207 | 独立 A1 稳定交通流验证的冻结路线、逐秒事件或诊断轨迹。<?xml version="1.0" encoding="UTF-8"?> |
| 55 | F | 保留 | `data/sumo/scenario_A_3x3/traffic/A1_stable/diagnostics/A1_0p309093_full_trace/simulation_summary.json` | 11,600 | A1 30 分钟流量诊断的正式汇总结果。JSON: run_status, sumo_command, warmup_s, observation_s |
| 56 | F | 保留 | `data/sumo/scenario_A_3x3/traffic/A1_stable/diagnostics/A1_0p309093_full_trace/spatial_analysis/edge_vehicle_distribution.csv` | 6,356 | 初始覆盖、驻留或空间分布分析，后续复核用于对照原结果。edge_id,edge_type,from_node,to_node,lane_count,edge_length_m,mean_vehicle_count,max_vehicle_count,cumulative_vehicle_seconds,mean_vehic |
| 57 | F | 保留 | `data/sumo/scenario_A_3x3/traffic/A1_stable/diagnostics/A1_0p309093_full_trace/spatial_analysis/figures/rsu_coverage_timeseries.png` | 503,533 | 初始覆盖、驻留或空间分布分析，后续复核用于对照原结果。PNG 2470×1520 |
| 58 | F | 保留 | `data/sumo/scenario_A_3x3/traffic/A1_stable/diagnostics/A1_0p309093_full_trace/spatial_analysis/figures/rsu_pairwise_overlap_matrix.png` | 112,098 | 初始覆盖、驻留或空间分布分析，后续复核用于对照原结果。PNG 1520×1330 |
| 59 | F | 保留 | `data/sumo/scenario_A_3x3/traffic/A1_stable/diagnostics/A1_0p309093_full_trace/spatial_analysis/figures/rsu_reachability_multiplicity.png` | 56,862 | 初始覆盖、驻留或空间分布分析，后续复核用于对照原结果。PNG 1520×1045 |
| 60 | F | 保留 | `data/sumo/scenario_A_3x3/traffic/A1_stable/diagnostics/A1_0p309093_full_trace/spatial_analysis/figures/scenario_A_rsu_coverage_map.png` | 232,015 | 初始覆盖、驻留或空间分布分析，后续复核用于对照原结果。PNG 1710×1710 |
| 61 | F | 保留 | `data/sumo/scenario_A_3x3/traffic/A1_stable/diagnostics/A1_0p309093_full_trace/spatial_analysis/figures/vehicle_rsu_dwell_distribution.png` | 60,710 | 初始覆盖、驻留或空间分布分析，后续复核用于对照原结果。PNG 1710×1045 |
| 62 | F | 保留 | `data/sumo/scenario_A_3x3/traffic/A1_stable/diagnostics/A1_0p309093_full_trace/spatial_analysis/figures/vehicle_spatial_heatmap.png` | 72,071 | 初始覆盖、驻留或空间分布分析，后续复核用于对照原结果。PNG 1900×1520 |
| 63 | F | 保留 | `data/sumo/scenario_A_3x3/traffic/A1_stable/diagnostics/A1_0p309093_full_trace/spatial_analysis/followup_check/dwell_time_audit.json` | 3,071 | 驻留区间复核、停车研究二次验证制品，与初始分析证据各有用途。JSON: sampling_semantics, sampling_step_s, trajectory_rows, timestamp_count |
| 64 | F | 保留 | `data/sumo/scenario_A_3x3/traffic/A1_stable/diagnostics/A1_0p309093_full_trace/spatial_analysis/followup_check/edge_05_06_analysis.json` | 31,612 | 驻留区间复核、停车研究二次验证制品，与初始分析证据各有用途。JSON: analysis_status, trajectory_rows, vehicle_ids, observation_times |
| 65 | F | 保留 | `data/sumo/scenario_A_3x3/traffic/A1_stable/diagnostics/A1_0p309093_full_trace/spatial_analysis/followup_check/edge_05_06_per_second.csv` | 480,886 | 驻留区间复核、停车研究二次验证制品，与初始分析证据各有用途。time,approach_edge_id,junction_id,target_05_or_06,active_vehicle_count,entered_edge_count,left_edge_count,stopped_vehicle_count,mean_sp |
| 66 | F | 保留 | `data/sumo/scenario_A_3x3/traffic/A1_stable/diagnostics/A1_0p309093_full_trace/spatial_analysis/followup_check/edge_05_06_route_distribution.csv` | 753 | 驻留区间复核、停车研究二次验证制品，与初始分析证据各有用途。j11_inbound_edge,j11_outbound_edge,turn_code,route_vehicle_count,departed_in_observation_count,trace_observed_vehicle_count,connection_ |
| 67 | F | 保留 | `data/sumo/scenario_A_3x3/traffic/A1_stable/diagnostics/A1_0p309093_full_trace/spatial_analysis/followup_check/edge_05_06_stop_episodes.csv` | 44,575 | 驻留区间复核、停车研究二次验证制品，与初始分析证据各有用途。vehicle_id,edge_id,stop_episode_index,first_stopped_sample_s,last_stopped_sample_s,stopped_sample_count,sampled_stop_span_s,continuous_ |
| 68 | F | 保留 | `data/sumo/scenario_A_3x3/traffic/A1_stable/diagnostics/A1_0p309093_full_trace/spatial_analysis/followup_check/edge_05_06_vehicle_flow.csv` | 119,928 | 驻留区间复核、停车研究二次验证制品，与初始分析证据各有用途。vehicle_id,approach_edge_id,origin_entry_edge,destination_exit_edge,first_sample_time_s,last_sample_time_s,sample_count,sample_span_s,e |
| 69 | F | 保留 | `data/sumo/scenario_A_3x3/traffic/A1_stable/diagnostics/A1_0p309093_full_trace/spatial_analysis/followup_check/figures/edge_05_06_mean_speed.png` | 309,843 | 驻留区间复核、停车研究二次验证制品，与初始分析证据各有用途。PNG 2160×900 |
| 70 | F | 保留 | `data/sumo/scenario_A_3x3/traffic/A1_stable/diagnostics/A1_0p309093_full_trace/spatial_analysis/followup_check/figures/edge_05_06_occupancy_and_stops.png` | 281,910 | 驻留区间复核、停车研究二次验证制品，与初始分析证据各有用途。PNG 2160×900 |
| 71 | F | 保留 | `data/sumo/scenario_A_3x3/traffic/A1_stable/diagnostics/A1_0p309093_full_trace/spatial_analysis/followup_check/figures/edge_05_06_stop_positions.png` | 54,315 | 驻留区间复核、停车研究二次验证制品，与初始分析证据各有用途。PNG 1620×990 |
| 72 | F | 保留 | `data/sumo/scenario_A_3x3/traffic/A1_stable/diagnostics/A1_0p309093_full_trace/spatial_analysis/followup_check/figures/edge_05_06_stop_span_distribution.png` | 43,593 | 驻留区间复核、停车研究二次验证制品，与初始分析证据各有用途。PNG 1620×990 |
| 73 | F | 保留 | `data/sumo/scenario_A_3x3/traffic/A1_stable/diagnostics/A1_0p309093_full_trace/spatial_analysis/followup_check/figures/j11_approach_flow_per_minute.png` | 475,495 | 驻留区间复核、停车研究二次验证制品，与初始分析证据各有用途。PNG 2160×990 |
| 74 | F | 保留 | `data/sumo/scenario_A_3x3/traffic/A1_stable/diagnostics/A1_0p309093_full_trace/spatial_analysis/followup_check/rsu_dwell_distribution_rechecked.csv` | 1,339 | 驻留区间复核、停车研究二次验证制品，与初始分析证据各有用途。rsu_id,episode_count,left_truncated_count,observation_end_right_censored_count,network_exit_interval_censored_count,left_and_observatio |
| 75 | F | 保留 | `data/sumo/scenario_A_3x3/traffic/A1_stable/diagnostics/A1_0p309093_full_trace/spatial_analysis/followup_check/vehicle_rsu_dwell_episodes_rechecked.csv` | 647,573 | 驻留区间复核、停车研究二次验证制品，与初始分析证据各有用途。vehicle_id,rsu_id,episode_index,first_covered_sample_time_s,last_covered_sample_time_s,covered_sample_count,covered_sample_equivalent_s |
| 76 | F | 保留 | `data/sumo/scenario_A_3x3/traffic/A1_stable/diagnostics/A1_0p309093_full_trace/spatial_analysis/followup_check/vehicle_rsu_dwell_summary_rechecked.csv` | 208,072 | 驻留区间复核、停车研究二次验证制品，与初始分析证据各有用途。vehicle_id,rsu_id,episode_count,covered_sample_equivalent_s,observed_sample_span_s_sum,interior_sample_bounded_episode_count,interior_s |
| 77 | F | 保留 | `data/sumo/scenario_A_3x3/traffic/A1_stable/diagnostics/A1_0p309093_full_trace/spatial_analysis/rsu_coverage_multiplicity.csv` | 45,445 | 初始覆盖、驻留或空间分布分析，后续复核用于对照原结果。time,active_vehicle_count,k_0_rsu_vehicle_count,k_1_rsu_vehicle_count,k_2_rsu_vehicle_count,k_3_rsu_vehicle_count,k_4_plus_rsu_vehicle_ |
| 78 | F | 保留 | `data/sumo/scenario_A_3x3/traffic/A1_stable/diagnostics/A1_0p309093_full_trace/spatial_analysis/rsu_coverage_per_second.csv` | 753,714 | 初始覆盖、驻留或空间分布分析，后续复核用于对照原结果。time,rsu_id,covered_vehicle_count,mean_vehicle_distance,mean_vehicle_speed,stopped_vehicle_count |
| 79 | F | 保留 | `data/sumo/scenario_A_3x3/traffic/A1_stable/diagnostics/A1_0p309093_full_trace/spatial_analysis/rsu_coverage_summary.csv` | 1,372 | 初始覆盖、驻留或空间分布分析，后续复核用于对照原结果。rsu_id,mean_covered_vehicle_count,max_covered_vehicle_count,min_covered_vehicle_count,p95_covered_vehicle_count,std_covered_vehicle_cou |
| 80 | F | 保留 | `data/sumo/scenario_A_3x3/traffic/A1_stable/diagnostics/A1_0p309093_full_trace/spatial_analysis/rsu_dwell_distribution_summary.csv` | 985 | 初始覆盖、驻留或空间分布分析，后续复核用于对照原结果。rsu_id,episode_count,complete_episode_count,left_censored_episode_count,right_censored_episode_count,observed_episode_mean_s,complete_e |
| 81 | F | 保留 | `data/sumo/scenario_A_3x3/traffic/A1_stable/diagnostics/A1_0p309093_full_trace/spatial_analysis/rsu_pairwise_overlap.csv` | 1,863 | 初始覆盖、驻留或空间分布分析，后续复核用于对照原结果。rsu_i_id,rsu_j_id,mean_simultaneously_covered_vehicles,max_simultaneously_covered_vehicles,overlap_seconds,overlap_vehicle_seconds,mean |
| 82 | F | 保留 | `data/sumo/scenario_A_3x3/traffic/A1_stable/diagnostics/A1_0p309093_full_trace/spatial_analysis/rsu_pairwise_overlap_per_second.csv` | 1,025,125 | 初始覆盖、驻留或空间分布分析，后续复核用于对照原结果。time,rsu_i_id,rsu_j_id,simultaneously_covered_vehicle_count |
| 83 | F | 保留 | `data/sumo/scenario_A_3x3/traffic/A1_stable/diagnostics/A1_0p309093_full_trace/spatial_analysis/rsu_reachability_change_summary.csv` | 174 | 初始覆盖、驻留或空间分布分析，后续复核用于对照原结果。rsu_id,newly_reachable_count,lost_reachability_count |
| 84 | F | 保留 | `data/sumo/scenario_A_3x3/traffic/A1_stable/diagnostics/A1_0p309093_full_trace/spatial_analysis/rsu_reachability_changes_per_second.csv` | 32,364 | 初始覆盖、驻留或空间分布分析，后续复核用于对照原结果。time,consecutive_vehicle_pairs,vehicles_with_set_change,newly_reachable_relationships,lost_reachable_relationships,retained_reachable_r |
| 85 | F | 保留 | `data/sumo/scenario_A_3x3/traffic/A1_stable/diagnostics/A1_0p309093_full_trace/spatial_analysis/spatial_analysis_summary.json` | 45,885 | 初始覆盖、驻留或空间分布分析，后续复核用于对照原结果。JSON: analysis_status, source_files, model2, configuration_and_coordinate_validation |
| 86 | F | 保留 | `data/sumo/scenario_A_3x3/traffic/A1_stable/diagnostics/A1_0p309093_full_trace/spatial_analysis/vehicle_reachability_state_summary.csv` | 36,969 | 初始覆盖、驻留或空间分布分析，后续复核用于对照原结果。vehicle_id,observed_vehicle_seconds,reachable_set_change_count,reachable_set_state_episode_count,mean_reachable_set_duration_s,max_reac |
| 87 | F | 保留 | `data/sumo/scenario_A_3x3/traffic/A1_stable/diagnostics/A1_0p309093_full_trace/spatial_analysis/vehicle_rsu_dwell_episodes.csv` | 352,902 | 初始覆盖、驻留或空间分布分析，后续复核用于对照原结果。vehicle_id,rsu_id,episode_index,start_time,end_time,observed_duration_s,left_censored,right_censored,complete_episode,censor_reason |
| 88 | F | 保留 | `data/sumo/scenario_A_3x3/traffic/A1_stable/diagnostics/A1_0p309093_full_trace/spatial_analysis/vehicle_rsu_dwell_summary.csv` | 280,635 | 初始覆盖、驻留或空间分布分析，后续复核用于对照原结果。vehicle_id,rsu_id,episode_count,observed_cumulative_dwell_s,mean_observed_episode_s,min_observed_episode_s,max_observed_episode_s,compl |
| 89 | F | 保留 | `data/sumo/scenario_A_3x3/traffic/A1_stable/diagnostics/A1_0p309093_full_trace/spatial_analysis/vehicle_rsu_reachability.csv` | 10,134,830 | 初始覆盖、驻留或空间分布分析，后续复核用于对照原结果。time,vehicle_id,dist_R00,dist_R01,dist_R02,dist_R10,dist_R11,dist_R12,dist_R20,dist_R21,dist_R22,reachable_rsu_ids,reachable_rsu_count, |
| 90 | F | 保留 | `data/sumo/scenario_A_3x3/traffic/A1_stable/diagnostics/A1_0p309093_full_trace/spatial_analysis/vehicle_rsu_reachability_changes.csv` | 3,310,697 | 初始覆盖、驻留或空间分布分析，后续复核用于对照原结果。time,previous_time,vehicle_id,previous_reachable_rsu_ids,current_reachable_rsu_ids,added_rsu_ids,lost_rsu_ids,retained_rsu_ids,added_re |
| 91 | F | 保留 | `data/sumo/scenario_A_3x3/traffic/A1_stable/diagnostics/A1_0p309093_full_trace/spatial_analysis/vehicle_spatial_heatmap.csv` | 27,665 | 初始覆盖、驻留或空间分布分析，后续复核用于对照原结果。grid_x_index,grid_y_index,cell_x_min_m,cell_x_max_m,cell_y_min_m,cell_y_max_m,vehicle_position_record_count,mean_vehicle_count_per_seco |
| 92 | C | 保留 | `data/sumo/scenario_A_3x3/traffic/A1_stable/diagnostics/A1_0p309093_full_trace/vehicle_count_per_second.csv` | 37,915 | 独立 A1 稳定交通流验证的冻结路线、逐秒事件或诊断轨迹。time,active_vehicle_count,departed_count,arrived_count,pending_vehicle_count,entry_stopped_vehicle_count,network_stopped_vehicle_count, |
| 93 | C | 保留 | `data/sumo/scenario_A_3x3/traffic/A1_stable/diagnostics/A1_0p309093_full_trace/vehicle_events.csv` | 123,628 | 独立 A1 稳定交通流验证的冻结路线、逐秒事件或诊断轨迹。time,vehicle_id,event_type,entry_edge,exit_edge |
| 94 | C | 保留 | `data/sumo/scenario_A_3x3/traffic/A1_stable/diagnostics/A1_0p309093_full_trace/vehicle_trajectories.csv` | 5,662,262 | 独立 A1 稳定交通流验证的冻结路线、逐秒事件或诊断轨迹。time,vehicle_id,pos_x_sumo,pos_y_sumo,pos_x_model2,pos_y_model2,speed,edge_id,lane_id |
| 95 | F | 保留 | `data/sumo/scenario_A_3x3/traffic/A1_stable/preview/A1_entry_summary.csv` | 944 | 历史独立流量校准报告所用的预览统计与轨迹抽样。entry_index,entry_edge,exit_edge,seed,generated,inserted,completed,generated_not_inserted,mean_reachable_rsus_vehicle_samples |
| 96 | C | 保留 | `data/sumo/scenario_A_3x3/traffic/A1_stable/preview/A1_od_summary.csv` | 6,139 | A1_10h 生成器直接读取的确认 OD 原始文件，同时绑定元信息哈希。entry_edge,exit_edge,generated,inserted,completed,route_length_m,freeflow_route_time_s |
| 97 | F | 保留 | `data/sumo/scenario_A_3x3/traffic/A1_stable/preview/A1_rsu_region_per_minute.csv` | 4,497 | 历史独立流量校准报告所用的预览统计与轨迹抽样。minute_index,start_time_s,end_time_s,sample_count,R00_mean_nearest_region_vehicles,R01_mean_nearest_region_vehicles,R02_mean_nearest_re |
| 98 | F | 保留 | `data/sumo/scenario_A_3x3/traffic/A1_stable/preview/vehicle_count_per_minute.csv` | 4,220 | 历史独立流量校准报告所用的预览统计与轨迹抽样。minute_index,start_time_s,end_time_s,sample_count,active_mean,active_min,active_max,active_std,active_p95,density_mean_veh_per_lane_km, |
| 99 | F | 保留 | `data/sumo/scenario_A_3x3/traffic/A1_stable/preview/vehicle_count_per_second.csv` | 151,029 | 历史独立流量校准报告所用的预览统计与轨迹抽样。time_s,active_vehicles,stopped_vehicles,active_with_rsu_coverage,mean_simultaneously_reachable_rsus,density_veh_per_lane_km,stopped_on_ |
| 100 | F | 保留 | `data/sumo/scenario_A_3x3/traffic/A1_stable/preview/vehicle_trace_sample.csv` | 119,802 | 历史独立流量校准报告所用的预览统计与轨迹抽样。time,vehicle_id,pos_x_sumo,pos_y_sumo,pos_x_model2,pos_y_model2,speed,edge_id,lane_id |
| 101 | G | 保留 | `data/sumo/scenario_A_3x3/traffic/A1_stable/reports/A1交通负载校准诊断报告.md` | 13,952 | 独立阶段的研究、运行或验证证据。# A1交通负载校准诊断报告 |
| 102 | G | 保留 | `data/sumo/scenario_A_3x3/traffic/A1_stable/reports/A1全量车辆轨迹采集与质量核验报告.md` | 16,537 | 独立阶段的研究、运行或验证证据。# A1全量车辆轨迹采集与质量核验报告 |
| 103 | G | 保留 | `data/sumo/scenario_A_3x3/traffic/A1_stable/reports/A1正式10小时仿真前置核验报告.md` | 9,483 | 独立阶段的研究、运行或验证证据。# A1正式10小时仿真前置核验报告 |
| 104 | G | 保留 | `data/sumo/scenario_A_3x3/traffic/A1_stable/reports/A1稳定交通流最终可用性判定报告.md` | 9,324 | 独立阶段的研究、运行或验证证据。# A1稳定交通流最终可用性判定报告 |
| 105 | G | 保留 | `data/sumo/scenario_A_3x3/traffic/A1_stable/reports/A1稳定交通流设计与预览核验报告.md` | 12,950 | 独立阶段的研究、运行或验证证据。# A1稳定交通流到达率二次校准报告 |
| 106 | G | 保留 | `data/sumo/scenario_A_3x3/traffic/A1_stable/reports/A1车辆空间分布与RSU覆盖关系分析报告.md` | 18,735 | 独立阶段的研究、运行或验证证据。# A1车辆空间分布与RSU覆盖关系分析报告 |
| 107 | G | 保留 | `data/sumo/scenario_A_3x3/traffic/A1_stable/reports/A1车辆轨迹短时生成与质量核验报告.md` | 8,897 | 独立阶段的研究、运行或验证证据。# A1车辆轨迹短时生成与质量核验报告 |
| 108 | G | 保留 | `data/sumo/scenario_A_3x3/traffic/A1_stable/reports/A1车辆驻留时间与中心道路停车专项核查报告.md` | 21,875 | 独立阶段的研究、运行或验证证据。# A1车辆驻留时间与中心道路停车专项核查报告 |
| 109 | C | 保留 | `data/sumo/scenario_A_3x3/traffic/A1_stable/routes/A1_preview.rou.xml` | 167,260 | 历史稳定流量预览路径，报告登记了所对应的实验。<?xml version="1.0" encoding="UTF-8"?> |
| 110 | A | 保留 | `data/sumo/scenario_A_3x3/traffic/A1_stable/scripts/generate_A1_demand.py` | 83,759 | 10 小时数据生成器按路径动态加载此脚本，源数据元信息记录其版本。from __future__ import annotations |
| 111 | B | 保留 | `data/sumo/scenario_B_real_map/config/map_crop_config.json` | 5,075 | 场景 B 带原始地图哈希、裁剪条件和道路统计的唯一合并配置。JSON: source, coordinate_system, network, candidate_preview_only |
| 112 | H | 删除 | `data/sumo/scenario_B_real_map/config/source_map_statistics.json` | 5,075 | 与同目录 `map_crop_config.json` 的 SHA256 和字节数一致，报告已改链。JSON: source, coordinate_system, network, candidate_preview_only |
| 113 | C | 保留 | `data/sumo/scenario_B_real_map/cross_region_probe/cross_region_probe.rou.xml` | 638 | 独立场景 B 探针制品，统一验收报告仍引用，生产 A1 入口无需此项。<?xml version="1.0" encoding="UTF-8"?> |
| 114 | B | 保留 | `data/sumo/scenario_B_real_map/cross_region_probe/cross_region_probe.sumocfg` | 452 | 独立场景 B 探针制品，统一验收报告仍引用，生产 A1 入口无需此项。<?xml version="1.0" encoding="UTF-8"?> |
| 115 | B | 保留 | `data/sumo/scenario_B_real_map/cross_region_probe/observation_config.json` | 767 | 独立场景 B 探针制品，统一验收报告仍引用，生产 A1 入口无需此项。JSON: scenario_id, status, net_file, sumo_config |
| 116 | F | 保留 | `data/sumo/scenario_B_real_map/preview/candidate_extent_check.png` | 215,107 | 场景 B 裁剪报告引用的版图和候选范围图。PNG 1980×1440 |
| 117 | F | 保留 | `data/sumo/scenario_B_real_map/preview/source_map_overview.png` | 199,309 | 场景 B 裁剪报告引用的版图和候选范围图。PNG 1980×1440 |
| 118 | G | 保留并修订引用 | `data/sumo/scenario_B_real_map/reports/真实地图场景B_1600m区域裁剪报告.md` | 9,613 | 独立场景 B 裁剪审计，合并重复 JSON 的输出链接。# 真实地图场景B：1600 m区域裁剪核验报告 |
| 119 | G | 保留 | `reports/GitHub代码一次性修复_第二轮差异审查.md` | 35,654 | 独立阶段的研究、运行或验证证据。# GitHub 代码一次性修复第二轮差异审查 |
| 120 | G | 保留 | `reports/GitHub代码问题一次性修复报告.md` | 7,908 | 独立阶段的研究、运行或验证证据。# GitHub 代码问题一次性修复报告 |
| 121 | G | 保留 | `reports/MAPPO新环境正式训练第一批运行报告.md` | 7,133 | 独立阶段的研究、运行或验证证据。# MAPPO 新环境正式训练第一批运行报告 |
| 122 | G | 保留 | `reports/MAPPO正式项目目录整理报告_20261206.md` | 12,970 | 独立阶段的研究、运行或验证证据。# MAPPO 正式项目目录整理报告 |
| 123 | G | 保留 | `reports/MAPPO首批训练四项问题定向诊断报告.md` | 22,309 | 独立阶段的研究、运行或验证证据。# MAPPO 首批训练四项问题定向诊断 |
| 124 | G | 保留 | `reports/Ponytail代码整理实际差异复核报告_20261206.md` | 11,715 | 独立阶段的研究、运行或验证证据。# Ponytail 代码整理实际差异复核报告 |
| 125 | G | 保留 | `reports/UAV移动决策专项诊断报告.md` | 24,074 | 独立阶段的研究、运行或验证证据。# UAV 移动决策专项诊断报告 |
| 126 | G | 保留 | `reports/UAV移动决策算法修复报告.md` | 11,805 | 独立阶段的研究、运行或验证证据。# UAV 移动决策算法修复报告 |
| 127 | G | 保留 | `reports/UAV移动决策计算效率优化报告.md` | 7,977 | 独立阶段的研究、运行或验证证据。# UAV 移动决策计算效率优化报告 |
| 128 | G | 保留 | `reports/UAV第二轮计算效率与正确性修复.patch` | 27,503 | 第二轮实际应用的 UAV 补丁，训练准备报告仍引用。diff --git a/optimization/cpu_kkt.py b/optimization/cpu_kkt.py |
| 129 | G | 保留 | `reports/UAV第二轮计算效率与正确性修复报告.md` | 7,202 | 独立阶段的研究、运行或验证证据。# UAV 第二轮计算效率与正确性修复报告 |
| 130 | G | 保留 | `reports/全项目Python脚本功能与依赖冗余分析报告_20261206.md` | 46,446 | 独立阶段的研究、运行或验证证据。# 全项目 Python 脚本功能与依赖冗余分析报告 |
| 131 | G | 保留 | `reports/全项目代码问题修复与GitHub提交报告.md` | 7,863 | 独立阶段的研究、运行或验证证据。# 全项目代码问题修复与 GitHub 提交报告 |
| 132 | G | 保留 | `reports/新一轮MAPPO训练准备报告.md` | 4,054 | 独立阶段的研究、运行或验证证据。# 新一轮 MAPPO 训练准备报告 |
| 133 | G | 保留 | `reports/模型2_逐时隙历史可用性_20261201.csv` | 2,407,310 | 逐时隙 32 点历史可用性审计明细。sumo_time_s,model_slot,active_vehicle_count,history_32_vehicle_count,left_censored_history_count,candidate_control_slot,history_insuffi |
| 134 | G | 保留 | `reports/逐服务参考时延长尾与双事件触发专项核查报告.md` | 22,014 | 独立阶段的研究、运行或验证证据。# 逐服务参考时延长尾与双事件触发专项核查报告 |
| 135 | F | 保留 | `results/model2/A1_10h/20261204T114806Z-e6f34d54/best_links.jsonl` | 1,682,997 | 首个完整 60 秒三时间尺度联合试验，性能报告直接引用。JSONL: episode_id, slot, snapshot_content_hash, best_individual_id |
| 136 | F | 保留 | `results/model2/A1_10h/20261204T114806Z-e6f34d54/cache_events.jsonl` | 23,368 | 首个完整 60 秒三时间尺度联合试验，性能报告直接引用。JSONL: episode_id, event |
| 137 | F | 保留 | `results/model2/A1_10h/20261204T114806Z-e6f34d54/configuration_snapshot.json` | 192,319 | 首个完整 60 秒三时间尺度联合试验，性能报告直接引用。JSON: topology_id, experiment_version, node_index_by_id, edge_index_by_id |
| 138 | F | 保留 | `results/model2/A1_10h/20261204T114806Z-e6f34d54/episodes.jsonl` | 1,368 | 首个完整 60 秒三时间尺度联合试验，性能报告直接引用。JSONL: episode_id, status, slots, episode_wall_seconds |
| 139 | F | 保留 | `results/model2/A1_10h/20261204T114806Z-e6f34d54/manifest.json` | 1,269 | 首个完整 60 秒三时间尺度联合试验，性能报告直接引用。JSON: schema_version, run_id, status, snapshot_count |
| 140 | F | 保留 | `results/model2/A1_10h/20261204T114806Z-e6f34d54/rsu_service_popularity.jsonl` | 609,813 | 首个完整 60 秒三时间尺度联合试验，性能报告直接引用。JSONL: episode_id, topology_id, rsu, unassociated_request_count |
| 141 | F | 保留 | `results/model2/A1_10h/20261204T114806Z-e6f34d54/run.jsonl` | 1,618 | 首个完整 60 秒三时间尺度联合试验，性能报告直接引用。JSONL: status, mode, episode_count, output_directory |
| 142 | F | 保留 | `results/model2/A1_10h/20261204T114806Z-e6f34d54/slots.jsonl` | 1,283,259 | 首个完整 60 秒三时间尺度联合试验，性能报告直接引用。JSONL: topology_id, episode_id, slot, source_time_s |
| 143 | F | 保留 | `results/model2/A1_10h/20261204T114806Z-e6f34d54/snapshots.jsonl` | 6,975,625 | 首个完整 60 秒三时间尺度联合试验，性能报告直接引用。JSONL: episode_id, slot, source_time_s, snapshot_content_hash |
| 144 | F | 保留 | `results/model2/A1_10h/20261204T114806Z-e6f34d54/solve_stages.jsonl` | 40,824 | 首个完整 60 秒三时间尺度联合试验，性能报告直接引用。JSONL: episode_id, stage, slot, snapshot_content_hash |
| 145 | F | 保留 | `results/model2/A1_10h/20261206T084446Z-72e07c5b/best_links.jsonl` | 167,608,501 | 完整 32 回合基准，UAV 移动诊断和多轮验证引用该归档。JSONL: episode_id, slot, snapshot_content_hash, best_individual_id |
| 146 | F | 保留 | `results/model2/A1_10h/20261206T084446Z-72e07c5b/cache_events.jsonl` | 1,484,913 | 完整 32 回合基准，UAV 移动诊断和多轮验证引用该归档。JSONL: episode_id, event |
| 147 | F | 保留 | `results/model2/A1_10h/20261206T084446Z-72e07c5b/configuration_snapshot.json` | 105,856 | 完整 32 回合基准，UAV 移动诊断和多轮验证引用该归档。JSON: topology_id, experiment_version, node_index_by_id, edge_index_by_id |
| 148 | F | 保留 | `results/model2/A1_10h/20261206T084446Z-72e07c5b/episodes.jsonl` | 340,380 | 完整 32 回合基准，UAV 移动诊断和多轮验证引用该归档。JSONL: episode_id, status, slots, episode_wall_seconds |
| 149 | F | 保留 | `results/model2/A1_10h/20261206T084446Z-72e07c5b/figures/01_system_utility.pdf` | 31,110 | 完整 32 回合基准，UAV 移动诊断和多轮验证引用该归档。%PDF-1.4 |
| 150 | F | 保留 | `results/model2/A1_10h/20261206T084446Z-72e07c5b/figures/01_system_utility.png` | 169,460 | 完整 32 回合基准，UAV 移动诊断和多轮验证引用该归档。PNG 2100×1500 |
| 151 | F | 保留 | `results/model2/A1_10h/20261206T084446Z-72e07c5b/figures/02_task_completion_delay.pdf` | 31,617 | 完整 32 回合基准，UAV 移动诊断和多轮验证引用该归档。%PDF-1.4 |
| 152 | F | 保留 | `results/model2/A1_10h/20261206T084446Z-72e07c5b/figures/02_task_completion_delay.png` | 178,249 | 完整 32 回合基准，UAV 移动诊断和多轮验证引用该归档。PNG 2100×1500 |
| 153 | F | 保留 | `results/model2/A1_10h/20261206T084446Z-72e07c5b/figures/03_service_hit_rate.pdf` | 32,755 | 完整 32 回合基准，UAV 移动诊断和多轮验证引用该归档。%PDF-1.4 |
| 154 | F | 保留 | `results/model2/A1_10h/20261206T084446Z-72e07c5b/figures/03_service_hit_rate.png` | 154,469 | 完整 32 回合基准，UAV 移动诊断和多轮验证引用该归档。PNG 2100×1500 |
| 155 | F | 保留 | `results/model2/A1_10h/20261206T084446Z-72e07c5b/figures/04_adjustment_cost.pdf` | 32,696 | 完整 32 回合基准，UAV 移动诊断和多轮验证引用该归档。%PDF-1.4 |
| 156 | F | 保留 | `results/model2/A1_10h/20261206T084446Z-72e07c5b/figures/04_adjustment_cost.png` | 207,480 | 完整 32 回合基准，UAV 移动诊断和多轮验证引用该归档。PNG 2100×1500 |
| 157 | F | 保留 | `results/model2/A1_10h/20261206T084446Z-72e07c5b/figures/05_development_utility.pdf` | 33,198 | 完整 32 回合基准，UAV 移动诊断和多轮验证引用该归档。%PDF-1.4 |
| 158 | F | 保留 | `results/model2/A1_10h/20261206T084446Z-72e07c5b/figures/05_development_utility.png` | 139,633 | 完整 32 回合基准，UAV 移动诊断和多轮验证引用该归档。PNG 2100×1500 |
| 159 | F | 保留 | `results/model2/A1_10h/20261206T084446Z-72e07c5b/manifest.json` | 2,596 | 完整 32 回合基准，UAV 移动诊断和多轮验证引用该归档。JSON: schema_version, run_id, status, snapshot_count |
| 160 | E | 保留 | `results/model2/A1_10h/20261206T084446Z-72e07c5b/mappo_formal/metadata.json` | 1,685 | 已发布 MAPPO 策略的身份、选择和输入元数据，与本地正式权重配套。JSON: checkpoint_sha256, metadata |
| 161 | F | 保留 | `results/model2/A1_10h/20261206T084446Z-72e07c5b/model_selection.jsonl` | 1,174 | 完整 32 回合基准，UAV 移动诊断和多轮验证引用该归档。JSONL: training_episodes, evaluation_episodes, elapsed_seconds, mean_utility_per_slot |
| 162 | F | 保留 | `results/model2/A1_10h/20261206T084446Z-72e07c5b/plot_data/development_curves.csv` | 348 | 完整 32 回合基准，UAV 移动诊断和多轮验证引用该归档。training_episodes,evaluation_episodes,mean_system_utility,best_trained_utility_so_far,is_best_trained_policy,policy_trained |
| 163 | F | 保留 | `results/model2/A1_10h/20261206T084446Z-72e07c5b/plot_data/training_curves.csv` | 12,979 | 完整 32 回合基准，UAV 移动诊断和多轮验证引用该归档。episode,completed_slots,mean_system_utility,mean_completion_delay_s,mean_task_weighted_completion_delay_s,mean_normalized_delay,mean_ex |
| 164 | F | 保留 | `results/model2/A1_10h/20261206T084446Z-72e07c5b/rsu_service_popularity.jsonl` | 93,525,108 | 完整 32 回合基准，UAV 移动诊断和多轮验证引用该归档。JSONL: episode_id, topology_id, rsu, unassociated_request_count |
| 165 | F | 保留 | `results/model2/A1_10h/20261206T084446Z-72e07c5b/run.jsonl` | 1,011 | 完整 32 回合基准，UAV 移动诊断和多轮验证引用该归档。JSONL: status, mode, output_directory, planned_training_episodes |
| 166 | F | 保留 | `results/model2/A1_10h/20261206T084446Z-72e07c5b/slots.jsonl` | 137,152,790 | 完整 32 回合基准，UAV 移动诊断和多轮验证引用该归档。JSONL: topology_id, episode_id, slot, source_time_s |
| 167 | F | 保留 | `results/model2/A1_10h/20261206T084446Z-72e07c5b/snapshots.jsonl` | 800,167,984 | 完整 32 回合基准，UAV 移动诊断和多轮验证引用该归档。JSONL: episode_id, slot, source_time_s, snapshot_content_hash |
| 168 | F | 保留 | `results/model2/A1_10h/20261206T084446Z-72e07c5b/solve_stages.jsonl` | 4,566,528 | 完整 32 回合基准，UAV 移动诊断和多轮验证引用该归档。JSONL: episode_id, stage, slot, snapshot_content_hash |
| 169 | F | 保留 | `results/model2/A1_10h/20261206T084446Z-72e07c5b/training.jsonl` | 36,590 | 完整 32 回合基准，UAV 移动诊断和多轮验证引用该归档。JSONL: batch_id, episode_ids, ppo_seconds, metrics |
| 170 | F | 保留 | `results/model2/A1_10h/20261206T084446Z-72e07c5b/training_boundaries.jsonl` | 922 | 完整 32 回合基准，UAV 移动诊断和多轮验证引用该归档。JSONL: completed_episodes, ppo_updates, stage, resumed_from |
| 171 | F | 保留 | `results/model2/A1_10h/20261206T084446Z-72e07c5b/uav_candidates.jsonl` | 25,055,479 | 完整 32 回合基准，UAV 移动诊断和多轮验证引用该归档。JSONL: episode_id, slot, source_time_s, snapshot_content_hash |
| 172 | F | 保留 | `results/model2/A1_10h/20261206T092055Z-a4b315ef/best_links.jsonl` | 566,109,216 | 训练主目录中的实验归档，保留 104 回合提交边界以及后续汇总日志的原始记录。JSONL: episode_id, slot, snapshot_content_hash, best_individual_id |
| 173 | F | 保留 | `results/model2/A1_10h/20261206T092055Z-a4b315ef/cache_events.jsonl` | 5,346,328 | 训练主目录中的实验归档，保留 104 回合提交边界以及后续汇总日志的原始记录。JSONL: episode_id, event |
| 174 | F | 保留 | `results/model2/A1_10h/20261206T092055Z-a4b315ef/configuration_snapshot.json` | 195,825 | 训练主目录中的实验归档，保留 104 回合提交边界以及后续汇总日志的原始记录。JSON: topology_id, experiment_version, node_index_by_id, edge_index_by_id |
| 175 | F | 保留 | `results/model2/A1_10h/20261206T092055Z-a4b315ef/diagnostics.jsonl` | 97 | 训练主目录中的实验归档，保留 104 回合提交边界以及后续汇总日志的原始记录。JSONL: status, phase, error_type, reason |
| 176 | F | 保留 | `results/model2/A1_10h/20261206T092055Z-a4b315ef/episodes.jsonl` | 1,129,441 | 训练主目录中的实验归档，保留 104 回合提交边界以及后续汇总日志的原始记录。JSONL: episode_id, status, slots, episode_wall_seconds |
| 177 | F | 保留 | `results/model2/A1_10h/20261206T092055Z-a4b315ef/figures/01_system_utility.pdf` | 42,589 | 训练主目录中的实验归档，保留 104 回合提交边界以及后续汇总日志的原始记录。%PDF-1.4 |
| 178 | F | 保留 | `results/model2/A1_10h/20261206T092055Z-a4b315ef/figures/01_system_utility.png` | 235,868 | 训练主目录中的实验归档，保留 104 回合提交边界以及后续汇总日志的原始记录。PNG 2100×1500 |
| 179 | F | 保留 | `results/model2/A1_10h/20261206T092055Z-a4b315ef/figures/02_task_completion_delay.pdf` | 33,569 | 训练主目录中的实验归档，保留 104 回合提交边界以及后续汇总日志的原始记录。%PDF-1.4 |
| 180 | F | 保留 | `results/model2/A1_10h/20261206T092055Z-a4b315ef/figures/02_task_completion_delay.png` | 241,940 | 训练主目录中的实验归档，保留 104 回合提交边界以及后续汇总日志的原始记录。PNG 2100×1500 |
| 181 | F | 保留 | `results/model2/A1_10h/20261206T092055Z-a4b315ef/figures/03_service_hit_rate.pdf` | 36,482 | 训练主目录中的实验归档，保留 104 回合提交边界以及后续汇总日志的原始记录。%PDF-1.4 |
| 182 | F | 保留 | `results/model2/A1_10h/20261206T092055Z-a4b315ef/figures/03_service_hit_rate.png` | 189,986 | 训练主目录中的实验归档，保留 104 回合提交边界以及后续汇总日志的原始记录。PNG 2100×1500 |
| 183 | F | 保留 | `results/model2/A1_10h/20261206T092055Z-a4b315ef/figures/04_adjustment_cost.pdf` | 35,454 | 训练主目录中的实验归档，保留 104 回合提交边界以及后续汇总日志的原始记录。%PDF-1.4 |
| 184 | F | 保留 | `results/model2/A1_10h/20261206T092055Z-a4b315ef/figures/04_adjustment_cost.png` | 291,805 | 训练主目录中的实验归档，保留 104 回合提交边界以及后续汇总日志的原始记录。PNG 2100×1500 |
| 185 | F | 保留 | `results/model2/A1_10h/20261206T092055Z-a4b315ef/figures/05_development_utility.pdf` | 33,267 | 训练主目录中的实验归档，保留 104 回合提交边界以及后续汇总日志的原始记录。%PDF-1.4 |
| 186 | F | 保留 | `results/model2/A1_10h/20261206T092055Z-a4b315ef/figures/05_development_utility.png` | 133,850 | 训练主目录中的实验归档，保留 104 回合提交边界以及后续汇总日志的原始记录。PNG 2100×1500 |
| 187 | F | 保留 | `results/model2/A1_10h/20261206T092055Z-a4b315ef/model_selection.jsonl` | 3,821 | 训练主目录中的实验归档，保留 104 回合提交边界以及后续汇总日志的原始记录。JSONL: training_episodes, evaluation_episodes, elapsed_seconds, mean_utility_per_slot |
| 188 | F | 保留 | `results/model2/A1_10h/20261206T092055Z-a4b315ef/plot_data/development_curves.csv` | 857 | 训练主目录中的实验归档，保留 104 回合提交边界以及后续汇总日志的原始记录。training_episodes,evaluation_episodes,mean_system_utility,best_trained_utility_so_far,is_best_trained_policy,policy_trained |
| 189 | F | 保留 | `results/model2/A1_10h/20261206T092055Z-a4b315ef/plot_data/training_curves.csv` | 40,569 | 训练主目录中的实验归档，保留 104 回合提交边界以及后续汇总日志的原始记录。episode,completed_slots,mean_system_utility,mean_completion_delay_s,mean_task_weighted_completion_delay_s,mean_normalized_delay,mean_ex |
| 190 | F | 保留 | `results/model2/A1_10h/20261206T092055Z-a4b315ef/rsu_service_popularity.jsonl` | 312,628,764 | 训练主目录中的实验归档，保留 104 回合提交边界以及后续汇总日志的原始记录。JSONL: episode_id, topology_id, rsu, unassociated_request_count |
| 191 | F | 保留 | `results/model2/A1_10h/20261206T092055Z-a4b315ef/run.jsonl` | 661 | 训练主目录中的实验归档，保留 104 回合提交边界以及后续汇总日志的原始记录。JSONL: status, mode, output_directory, planned_training_episodes |
| 192 | F | 保留 | `results/model2/A1_10h/20261206T092055Z-a4b315ef/slots.jsonl` | 461,457,568 | 训练主目录中的实验归档，保留 104 回合提交边界以及后续汇总日志的原始记录。JSONL: topology_id, episode_id, slot, source_time_s |
| 193 | F | 保留 | `results/model2/A1_10h/20261206T092055Z-a4b315ef/snapshots.jsonl` | 2,735,677,044 | 训练主目录中的实验归档，保留 104 回合提交边界以及后续汇总日志的原始记录。JSONL: episode_id, slot, source_time_s, snapshot_content_hash |
| 194 | F | 保留 | `results/model2/A1_10h/20261206T092055Z-a4b315ef/solve_stages.jsonl` | 15,185,328 | 训练主目录中的实验归档，保留 104 回合提交边界以及后续汇总日志的原始记录。JSONL: episode_id, stage, slot, snapshot_content_hash |
| 195 | F | 保留 | `results/model2/A1_10h/20261206T092055Z-a4b315ef/training.jsonl` | 128,279 | 训练主目录中的实验归档，保留 104 回合提交边界以及后续汇总日志的原始记录。JSONL: batch_id, episode_ids, ppo_seconds, metrics |
| 196 | F | 保留 | `results/model2/A1_10h/20261206T092055Z-a4b315ef/training_boundaries.jsonl` | 2,611 | 训练主目录中的实验归档，保留 104 回合提交边界以及后续汇总日志的原始记录。JSONL: completed_episodes, ppo_updates, stage, resumed_from |
| 197 | F | 保留 | `results/model2/A1_10h/20261206T092055Z-a4b315ef/uav_candidates.jsonl` | 77,850,217 | 训练主目录中的实验归档，保留 104 回合提交边界以及后续汇总日志的原始记录。JSONL: episode_id, slot, source_time_s, snapshot_content_hash |
| 198 | I | 删除 | `results/model2/A1_10h/20261206T092055Z-a4b315ef/worker-selection-112/selection-112-episode-1/best_links.jsonl` | 1,545,465 | 中断评估 `selection-112` 的 Worker 暂存，仅服务该未结算的评估。JSONL: episode_id, slot, snapshot_content_hash, best_individual_id |
| 199 | I | 删除 | `results/model2/A1_10h/20261206T092055Z-a4b315ef/worker-selection-112/selection-112-episode-1/cache_events.jsonl` | 23,216 | 中断评估 `selection-112` 的 Worker 暂存，仅服务该未结算的评估。JSONL: episode_id, event |
| 200 | I | 删除 | `results/model2/A1_10h/20261206T092055Z-a4b315ef/worker-selection-112/selection-112-episode-1/configuration_snapshot.json` | 125 | 中断评估 `selection-112` 的 Worker 暂存，仅服务该未结算的评估。JSON: mode, policy_fingerprint |
| 201 | I | 删除 | `results/model2/A1_10h/20261206T092055Z-a4b315ef/worker-selection-112/selection-112-episode-1/episodes.jsonl` | 3,048 | 中断评估 `selection-112` 的 Worker 暂存，仅服务该未结算的评估。JSONL: episode_id, status, slots, episode_wall_seconds |
| 202 | I | 删除 | `results/model2/A1_10h/20261206T092055Z-a4b315ef/worker-selection-112/selection-112-episode-1/rsu_service_popularity.jsonl` | 863,410 | 中断评估 `selection-112` 的 Worker 暂存，仅服务该未结算的评估。JSONL: episode_id, topology_id, rsu, unassociated_request_count |
| 203 | I | 删除 | `results/model2/A1_10h/20261206T092055Z-a4b315ef/worker-selection-112/selection-112-episode-1/slots.jsonl` | 1,256,313 | 中断评估 `selection-112` 的 Worker 暂存，仅服务该未结算的评估。JSONL: topology_id, episode_id, slot, source_time_s |
| 204 | I | 删除 | `results/model2/A1_10h/20261206T092055Z-a4b315ef/worker-selection-112/selection-112-episode-1/snapshots.jsonl` | 7,605,519 | 中断评估 `selection-112` 的 Worker 暂存，仅服务该未结算的评估。JSONL: episode_id, slot, source_time_s, snapshot_content_hash |
| 205 | I | 删除 | `results/model2/A1_10h/20261206T092055Z-a4b315ef/worker-selection-112/selection-112-episode-1/solve_stages.jsonl` | 41,304 | 中断评估 `selection-112` 的 Worker 暂存，仅服务该未结算的评估。JSONL: episode_id, stage, slot, snapshot_content_hash |
| 206 | I | 删除 | `results/model2/A1_10h/20261206T092055Z-a4b315ef/worker-selection-112/selection-112-episode-1/uav_candidates.jsonl` | 147,321 | 中断评估 `selection-112` 的 Worker 暂存，仅服务该未结算的评估。JSONL: episode_id, slot, source_time_s, snapshot_content_hash |
| 207 | I | 删除 | `results/model2/A1_10h/20261206T092055Z-a4b315ef/worker-selection-112/selection-112-episode-2/best_links.jsonl` | 1,073,708 | 中断评估 `selection-112` 的 Worker 暂存，仅服务该未结算的评估。JSONL: episode_id, slot, snapshot_content_hash, best_individual_id |
| 208 | I | 删除 | `results/model2/A1_10h/20261206T092055Z-a4b315ef/worker-selection-112/selection-112-episode-2/cache_events.jsonl` | 11,535 | 中断评估 `selection-112` 的 Worker 暂存，仅服务该未结算的评估。JSONL: episode_id, event |
| 209 | I | 删除 | `results/model2/A1_10h/20261206T092055Z-a4b315ef/worker-selection-112/selection-112-episode-2/configuration_snapshot.json` | 125 | 中断评估 `selection-112` 的 Worker 暂存，仅服务该未结算的评估。JSON: mode, policy_fingerprint |
| 210 | I | 删除 | `results/model2/A1_10h/20261206T092055Z-a4b315ef/worker-selection-112/selection-112-episode-2/episodes.jsonl` | 3,116 | 中断评估 `selection-112` 的 Worker 暂存，仅服务该未结算的评估。JSONL: episode_id, status, slots, episode_wall_seconds |
| 211 | I | 删除 | `results/model2/A1_10h/20261206T092055Z-a4b315ef/worker-selection-112/selection-112-episode-2/rsu_service_popularity.jsonl` | 743,756 | 中断评估 `selection-112` 的 Worker 暂存，仅服务该未结算的评估。JSONL: episode_id, topology_id, rsu, unassociated_request_count |
| 212 | I | 删除 | `results/model2/A1_10h/20261206T092055Z-a4b315ef/worker-selection-112/selection-112-episode-2/slots.jsonl` | 970,575 | 中断评估 `selection-112` 的 Worker 暂存，仅服务该未结算的评估。JSONL: topology_id, episode_id, slot, source_time_s |
| 213 | I | 删除 | `results/model2/A1_10h/20261206T092055Z-a4b315ef/worker-selection-112/selection-112-episode-2/snapshots.jsonl` | 5,545,452 | 中断评估 `selection-112` 的 Worker 暂存，仅服务该未结算的评估。JSONL: episode_id, slot, source_time_s, snapshot_content_hash |
| 214 | I | 删除 | `results/model2/A1_10h/20261206T092055Z-a4b315ef/worker-selection-112/selection-112-episode-2/solve_stages.jsonl` | 41,304 | 中断评估 `selection-112` 的 Worker 暂存，仅服务该未结算的评估。JSONL: episode_id, stage, slot, snapshot_content_hash |
| 215 | I | 删除 | `results/model2/A1_10h/20261206T092055Z-a4b315ef/worker-selection-112/selection-112-episode-2/uav_candidates.jsonl` | 142,878 | 中断评估 `selection-112` 的 Worker 暂存，仅服务该未结算的评估。JSONL: episode_id, slot, source_time_s, snapshot_content_hash |
| 216 | I | 删除 | `results/model2/A1_10h/20261206T092055Z-a4b315ef/worker-selection-112/selection-112-episode-3/best_links.jsonl` | 832,073 | 中断评估 `selection-112` 的 Worker 暂存，仅服务该未结算的评估。JSONL: episode_id, slot, snapshot_content_hash, best_individual_id |
| 217 | I | 删除 | `results/model2/A1_10h/20261206T092055Z-a4b315ef/worker-selection-112/selection-112-episode-3/configuration_snapshot.json` | 125 | 中断评估 `selection-112` 的 Worker 暂存，仅服务该未结算的评估。JSON: mode, policy_fingerprint |
| 218 | I | 删除 | `results/model2/A1_10h/20261206T092055Z-a4b315ef/worker-selection-112/selection-112-episode-3/diagnostics.jsonl` | 727 | 中断评估 `selection-112` 的 Worker 暂存，仅服务该未结算的评估。JSONL: episode_id, status, completed_logged_slots, declared_slots |
| 219 | I | 删除 | `results/model2/A1_10h/20261206T092055Z-a4b315ef/worker-selection-112/selection-112-episode-3/episodes.jsonl` | 727 | 中断评估 `selection-112` 的 Worker 暂存，仅服务该未结算的评估。JSONL: episode_id, status, completed_logged_slots, declared_slots |
| 220 | I | 删除 | `results/model2/A1_10h/20261206T092055Z-a4b315ef/worker-selection-112/selection-112-episode-3/rsu_service_popularity.jsonl` | 501,948 | 中断评估 `selection-112` 的 Worker 暂存，仅服务该未结算的评估。JSONL: episode_id, topology_id, rsu, unassociated_request_count |
| 221 | I | 删除 | `results/model2/A1_10h/20261206T092055Z-a4b315ef/worker-selection-112/selection-112-episode-3/slots.jsonl` | 702,075 | 中断评估 `selection-112` 的 Worker 暂存，仅服务该未结算的评估。JSONL: topology_id, episode_id, slot, source_time_s |
| 222 | I | 删除 | `results/model2/A1_10h/20261206T092055Z-a4b315ef/worker-selection-112/selection-112-episode-3/snapshots.jsonl` | 4,634,379 | 中断评估 `selection-112` 的 Worker 暂存，仅服务该未结算的评估。JSONL: episode_id, slot, source_time_s, snapshot_content_hash |
| 223 | I | 删除 | `results/model2/A1_10h/20261206T092055Z-a4b315ef/worker-selection-112/selection-112-episode-3/solve_stages.jsonl` | 24,916 | 中断评估 `selection-112` 的 Worker 暂存，仅服务该未结算的评估。JSONL: episode_id, stage, slot, snapshot_content_hash |
| 224 | I | 删除 | `results/model2/A1_10h/20261206T092055Z-a4b315ef/worker-selection-112/selection-112-episode-3/uav_candidates.jsonl` | 104,925 | 中断评估 `selection-112` 的 Worker 暂存，仅服务该未结算的评估。JSONL: episode_id, slot, source_time_s, snapshot_content_hash |
| 225 | I | 删除 | `results/model2/A1_10h/20261206T092055Z-a4b315ef/worker-selection-112/selection-112-episode-4/configuration_snapshot.json` | 125 | 中断评估 `selection-112` 的 Worker 暂存，仅服务该未结算的评估。JSON: mode, policy_fingerprint |
| 226 | I | 删除 | `results/model2/A1_10h/20261206T092055Z-a4b315ef/worker-selection-112/selection-112-episode-4/diagnostics.jsonl` | 167 | 中断评估 `selection-112` 的 Worker 暂存，仅服务该未结算的评估。JSONL: episode_id, status, phase, error_type |
| 227 | I | 删除 | `results/model2/A1_10h/20261206T092055Z-a4b315ef/worker-selection-112/selection-112-episode-4/episodes.jsonl` | 167 | 中断评估 `selection-112` 的 Worker 暂存，仅服务该未结算的评估。JSONL: episode_id, status, phase, error_type |
| 228 | I | 删除 | `results/model2/A1_10h/20261206T092055Z-a4b315ef/worker-selection-112/selection-112-episode-5/best_links.jsonl` | 21,425 | 中断评估 `selection-112` 的 Worker 暂存，仅服务该未结算的评估。JSONL: episode_id, slot, snapshot_content_hash, best_individual_id |
| 229 | I | 删除 | `results/model2/A1_10h/20261206T092055Z-a4b315ef/worker-selection-112/selection-112-episode-5/configuration_snapshot.json` | 125 | 中断评估 `selection-112` 的 Worker 暂存，仅服务该未结算的评估。JSON: mode, policy_fingerprint |
| 230 | I | 删除 | `results/model2/A1_10h/20261206T092055Z-a4b315ef/worker-selection-112/selection-112-episode-5/diagnostics.jsonl` | 666 | 中断评估 `selection-112` 的 Worker 暂存，仅服务该未结算的评估。JSONL: episode_id, status, completed_logged_slots, declared_slots |
| 231 | I | 删除 | `results/model2/A1_10h/20261206T092055Z-a4b315ef/worker-selection-112/selection-112-episode-5/episodes.jsonl` | 666 | 中断评估 `selection-112` 的 Worker 暂存，仅服务该未结算的评估。JSONL: episode_id, status, completed_logged_slots, declared_slots |
| 232 | I | 删除 | `results/model2/A1_10h/20261206T092055Z-a4b315ef/worker-selection-112/selection-112-episode-5/rsu_service_popularity.jsonl` | 26,137 | 中断评估 `selection-112` 的 Worker 暂存，仅服务该未结算的评估。JSONL: episode_id, topology_id, rsu, unassociated_request_count |
| 233 | I | 删除 | `results/model2/A1_10h/20261206T092055Z-a4b315ef/worker-selection-112/selection-112-episode-5/slots.jsonl` | 18,417 | 中断评估 `selection-112` 的 Worker 暂存，仅服务该未结算的评估。JSONL: topology_id, episode_id, slot, source_time_s |
| 234 | I | 删除 | `results/model2/A1_10h/20261206T092055Z-a4b315ef/worker-selection-112/selection-112-episode-5/snapshots.jsonl` | 251,056 | 中断评估 `selection-112` 的 Worker 暂存，仅服务该未结算的评估。JSONL: episode_id, slot, source_time_s, snapshot_content_hash |
| 235 | I | 删除 | `results/model2/A1_10h/20261206T092055Z-a4b315ef/worker-selection-112/selection-112-episode-5/solve_stages.jsonl` | 1,234 | 中断评估 `selection-112` 的 Worker 暂存，仅服务该未结算的评估。JSONL: episode_id, stage, slot, snapshot_content_hash |
| 236 | I | 删除 | `results/model2/A1_10h/20261206T092055Z-a4b315ef/worker-selection-112/selection-112-episode-5/uav_candidates.jsonl` | 195,845 | 中断评估 `selection-112` 的 Worker 暂存，仅服务该未结算的评估。JSONL: episode_id, slot, source_time_s, snapshot_content_hash |
| 237 | I | 删除 | `results/model2/A1_10h/20261206T092055Z-a4b315ef/worker-selection-112/selection-112-episode-6/best_links.jsonl` | 41,568 | 中断评估 `selection-112` 的 Worker 暂存，仅服务该未结算的评估。JSONL: episode_id, slot, snapshot_content_hash, best_individual_id |
| 238 | I | 删除 | `results/model2/A1_10h/20261206T092055Z-a4b315ef/worker-selection-112/selection-112-episode-6/configuration_snapshot.json` | 125 | 中断评估 `selection-112` 的 Worker 暂存，仅服务该未结算的评估。JSON: mode, policy_fingerprint |
| 239 | I | 删除 | `results/model2/A1_10h/20261206T092055Z-a4b315ef/worker-selection-112/selection-112-episode-6/diagnostics.jsonl` | 665 | 中断评估 `selection-112` 的 Worker 暂存，仅服务该未结算的评估。JSONL: episode_id, status, completed_logged_slots, declared_slots |
| 240 | I | 删除 | `results/model2/A1_10h/20261206T092055Z-a4b315ef/worker-selection-112/selection-112-episode-6/episodes.jsonl` | 665 | 中断评估 `selection-112` 的 Worker 暂存，仅服务该未结算的评估。JSONL: episode_id, status, completed_logged_slots, declared_slots |
| 241 | I | 删除 | `results/model2/A1_10h/20261206T092055Z-a4b315ef/worker-selection-112/selection-112-episode-6/rsu_service_popularity.jsonl` | 39,100 | 中断评估 `selection-112` 的 Worker 暂存，仅服务该未结算的评估。JSONL: episode_id, topology_id, rsu, unassociated_request_count |
| 242 | I | 删除 | `results/model2/A1_10h/20261206T092055Z-a4b315ef/worker-selection-112/selection-112-episode-6/slots.jsonl` | 35,737 | 中断评估 `selection-112` 的 Worker 暂存，仅服务该未结算的评估。JSONL: topology_id, episode_id, slot, source_time_s |
| 243 | I | 删除 | `results/model2/A1_10h/20261206T092055Z-a4b315ef/worker-selection-112/selection-112-episode-6/snapshots.jsonl` | 389,479 | 中断评估 `selection-112` 的 Worker 暂存，仅服务该未结算的评估。JSONL: episode_id, slot, source_time_s, snapshot_content_hash |
| 244 | I | 删除 | `results/model2/A1_10h/20261206T092055Z-a4b315ef/worker-selection-112/selection-112-episode-6/solve_stages.jsonl` | 1,919 | 中断评估 `selection-112` 的 Worker 暂存，仅服务该未结算的评估。JSONL: episode_id, stage, slot, snapshot_content_hash |
| 245 | I | 删除 | `results/model2/A1_10h/20261206T092055Z-a4b315ef/worker-selection-112/selection-112-episode-6/uav_candidates.jsonl` | 116,555 | 中断评估 `selection-112` 的 Worker 暂存，仅服务该未结算的评估。JSONL: episode_id, slot, source_time_s, snapshot_content_hash |
| 246 | I | 删除 | `results/model2/A1_10h/20261206T092055Z-a4b315ef/worker-selection-112/selection-112-episode-7/configuration_snapshot.json` | 125 | 中断评估 `selection-112` 的 Worker 暂存，仅服务该未结算的评估。JSON: mode, policy_fingerprint |
| 247 | I | 删除 | `results/model2/A1_10h/20261206T092055Z-a4b315ef/worker-selection-112/selection-112-episode-7/diagnostics.jsonl` | 596 | 中断评估 `selection-112` 的 Worker 暂存，仅服务该未结算的评估。JSONL: episode_id, status, completed_logged_slots, declared_slots |
| 248 | I | 删除 | `results/model2/A1_10h/20261206T092055Z-a4b315ef/worker-selection-112/selection-112-episode-7/episodes.jsonl` | 596 | 中断评估 `selection-112` 的 Worker 暂存，仅服务该未结算的评估。JSONL: episode_id, status, completed_logged_slots, declared_slots |
| 249 | I | 删除 | `results/model2/A1_10h/20261206T092055Z-a4b315ef/worker-selection-112/selection-112-episode-7/rsu_service_popularity.jsonl` | 13,026 | 中断评估 `selection-112` 的 Worker 暂存，仅服务该未结算的评估。JSONL: episode_id, topology_id, rsu, unassociated_request_count |
| 250 | I | 删除 | `results/model2/A1_10h/20261206T092055Z-a4b315ef/worker-selection-112/selection-112-episode-7/solve_stages.jsonl` | 141 | 中断评估 `selection-112` 的 Worker 暂存，仅服务该未结算的评估。JSONL: episode_id, stage, slot, snapshot_content_hash |
| 251 | I | 删除 | `results/model2/A1_10h/20261206T092055Z-a4b315ef/worker-selection-112/selection-112-episode-8/configuration_snapshot.json` | 125 | 中断评估 `selection-112` 的 Worker 暂存，仅服务该未结算的评估。JSON: mode, policy_fingerprint |
| 252 | I | 删除 | `results/model2/A1_10h/20261206T092055Z-a4b315ef/worker-selection-112/selection-112-episode-8/diagnostics.jsonl` | 604 | 中断评估 `selection-112` 的 Worker 暂存，仅服务该未结算的评估。JSONL: episode_id, status, completed_logged_slots, declared_slots |
| 253 | I | 删除 | `results/model2/A1_10h/20261206T092055Z-a4b315ef/worker-selection-112/selection-112-episode-8/episodes.jsonl` | 604 | 中断评估 `selection-112` 的 Worker 暂存，仅服务该未结算的评估。JSONL: episode_id, status, completed_logged_slots, declared_slots |
| 254 | I | 删除 | `results/model2/A1_10h/20261206T092055Z-a4b315ef/worker-selection-112/selection-112-episode-8/rsu_service_popularity.jsonl` | 13,238 | 中断评估 `selection-112` 的 Worker 暂存，仅服务该未结算的评估。JSONL: episode_id, topology_id, rsu, unassociated_request_count |
| 255 | I | 删除 | `results/model2/A1_10h/20261206T092055Z-a4b315ef/worker-selection-112/selection-112-episode-8/solve_stages.jsonl` | 141 | 中断评估 `selection-112` 的 Worker 暂存，仅服务该未结算的评估。JSONL: episode_id, stage, slot, snapshot_content_hash |
