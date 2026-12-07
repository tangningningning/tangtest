# 第六轮 训练结果提交与 Git 版本整理修复报告

## A. 训练数据提交

旧运行 `20261206T092055Z-a4b315ef` 中，第 14 批采集并更新 PPO 后，开发评估在提交前中断。主日志含第 14 批的 8 个 TRAIN 回合、1 条 PPO 更新和 `selection-112` 的 8 条链路明细。原记录全部保留，正式边界仍为 **104 个 TRAIN 回合、13 次 PPO 更新、13 次 DEV 评估**。

新运行在同卷 `batches/batch-<累计TRAIN回合>.pending` 采集和结算。完整 TRAIN 校验和 PPO 更新后先保存候选检查点。到达原定选模时点时，先验证并保存实际评估策略，再完成原定 DEV 评估。关闭日志和权重文件、验证回合记录及策略指纹后，在暂存目录写入 `commit.json` 并原子重命名整个批次目录。提交标识明确记录批次、提交边界、更新数、选模数、策略指纹以及各文件的记录数、大小和 SHA256。根目录 `training_boundaries.jsonl` 是状态镜像。Windows 下发布前先关闭有关文件句柄。

正式结果读取器和两条绘图入口只读已发布的批次。历史结果通过共享读取器按完成回合和正式选模过滤。针对旧运行，实际读取到 **21,840 条正式链路明细、364 个完整回合、13 次 PPO 更新和 13 条选模记录**。其中 364 个回合包括 104 个 TRAIN 和 260 个 DEV。候选目录与历史未提交尾部不进入正式统计。 [提交与正式读取](../training/batch_results.py) · [运行调度](../simulation_runner.py) · [绘图入口](../tools/plot_training_results.py)

## B. 策略快照与检查点

- 原 `selection-112` 策略的网络指纹为 `683faca42ce29804676b8f6b28eccbf5f662eb94b32aa2f46fb39f97528b2d5f`，删除前记录的文件 SHA256 为 `57f21ec0e0378f024a81358957b3763d1557f88312008034f2db42ece4b0a6fb`。只读枚举本地 Git 对象库（含不可达对象）、Git LFS 本地对象目录和项目现存文件，均无精确副本。第五轮重算的 17 个 MAPPO 权重指纹也无匹配。该次评估**不可直接复现**。
- 新策略写入 `evaluation_strategies/selection-<累计TRAIN回合>.pt`。保存 Actor、Critic 状态、网络结构及拓扑、更新编号、候选来源及哈希、选模回合种子清单、配置、输入和源码指纹。序列化后重新载入并验证张量指纹，再发布文件。串行和并行 DEV 均使用保存的权重，若评估中断，快照仍在。当前网络没有额外的可训练归一化状态，固定统计制品受输入指纹约束。
- 正式检查点保留原 schema 及代码、输入、结构和优化器校验。新布局恢复时必须匹配运行内最新正式批次及检查点哈希。候选检查点和单独的评估权重具有独立类型，暂存中的正式格式文件也被拒绝。完整状态与优化器、随机状态按原流程恢复。
- 历史第 104 回合主检查点文件 SHA256 仍为 `7ff61d1288401c32e04d0e1efde6854cba5c52458597661e482c4888b4c89328`。其正式选模最佳仍是第 96 回合。与当前代码存在身份差异的文件是 `batch_results.py`、`cache_lstm_mappo.py`、`cpu_kkt.py`、`informer_predictor.py`、`mappo_checkpoint.py`、`mappo_monitoring.py`、`network_topology.py`、`offloading_ga.py`、`prepare_task_arrivals.py`、`project_configuration.py`、`simulation_environment.py`、`simulation_runner.py`、`solve_snapshot.py`、`system_configuration.py`、`training_rollout_workers.py`、`uav_candidate_screening.py`、`uav_mobility_controller.py`、`uav_predictive_greedy.py`、`uav_screening_proxy.py`、`uav_target_optimizer.py`、`urban_adaptation.py`。其中包含以往 UAV、通信场景及输入接入版本差异，也包含本轮训练持久化和诊断改动。Tensor 权重指纹计算及 Actor/Critic 结构未改变，不能据此认定两份完整恢复身份相同。按严格检查，该历史检查点不能用现行源码直接恢复，未修改原权重或放宽校验。 [检查点与策略实现](../training/mappo_checkpoint.py)

## C. Worker 诊断与验证

主进程集中保存运行 ID、批次、Worker 与 PID、回合、阶段、可用时隙、异常类型和原因、traceback、退出状态、任务完成标识、提交标识、策略指纹。子进程异常、主进程中断、结果文件读取失败、未完整 DEV 和清理失败各有独立阶段。进程池破坏记录可取得的退出码，无法确认的进程或来源保留未知。主进程记录 `KeyboardInterrupt` 后重新抛出。诊断或清理错误附记在原异常上。第三轮按序合并、取消待执行任务、等待写入结束、回收进程池后清理的机制继续使用。 [Worker](../training/training_rollout_workers.py) · [诊断字段](../training/mappo_monitoring.py)

在 `adaptive_cache_mec` 中通过最小批次提交、正式检查点恢复、严格身份拒绝、候选恢复拒绝、DEV 中断不发布、评估快照一致、旧日志正式边界和 7 个 Python 文件 AST 检查。真实 Windows spawn 验证通过子进程执行异常、主进程原中断保留和进程池破坏退出码采集。正式只读训练预检显示 496 个 TRAIN、20 个 DEV，保留既有数据候选地位提示。未启动 MAPPO、SUMO、Informer、GA-B 或 KKT 运行，没有重建轨迹或训练数据。历史中断的操作系统或人工来源仍无法确定。

## D. Git 整理

- 开始时本地 `main` 为 `4653e0ed48f5300c589c79269502ea1642523147`，GitHub `main` 为 `1496ca2626a8a25654ec7d88791d60aa812f656e`，本地领先 1 个、落后 0 个，暂存区为空。核对了 255 路径清单、第三轮源码及工作区报告。
- `git rev-list --objects origin/main..HEAD` 配合 `git cat-file --batch-check` 独立计得原未推送提交的 **240 个新增普通 blob，共 5,799,056,425 字节**，其中 8 个超过 100 MiB，LFS 指针为 0。Git LFS 客户端可用，但仓库未配置相关路径，项目继续从已登记的本地冻结制品来源获取轨迹及权重。没有上传大文件或引入新的外部地址。
- 从远端已发布基线用独立索引重建唯一未推送合并提交，保留工作目录和原提交对象。首段源码提交 `6b15069debf901edaa2ca3c8302229f6c7f50c5e` 已快进推送并经 GitHub 实查确认。保留 31 个路径，普通文件大小合计 1,083,410 字节，最大 215,107 字节。历史正式读取边界补充提交为 `2a00ab76b7698567f322729414307c8fae598c03`。本报告作为随后仅含审计文档的 main 提交发布。 [首段源码](https://github.com/tangningningning/tangtest/commit/6b15069debf901edaa2ca3c8302229f6c7f50c5e) · [最新源码](https://github.com/tangningningning/tangtest/commit/2a00ab76b7698567f322729414307c8fae598c03) · [GitHub main 提交记录](https://github.com/tangningningning/tangtest/commits/main)
- 原集合中的 62 个已删除文件均未恢复。另有 177 个原添加路径完整留在本地，不纳入推送，其中包含冻结轨迹、任务归档、大型实验日志、其他独立历史资料。既有两条备用分支已核实为已发布历史的祖先后，用安全删除移除了分支引用，原有提交保留。本地只剩 `main`，未创建分支或强制推送。
- `.gitignore` 收窄到 `worker-batch-*/` 和 `worker-selection-*/`，已确认 `worker-diagnostics/`、正式发布策略和已提交批次检查点路径不会被该规则掩盖。候选暂存仍由 `*.pending` 排除。A1_stable 六个源输入在 `.gitattributes` 禁用换行转换，并核验暂存 blob 与本地原字节一致。两处历史报告仅修正排版空白，旧补丁语义及正文保持。

| 原提交中超过 100 MiB 的路径 | blob 字节数 | blob ID |
| --- | ---: | --- |
| `results/model2/A1_10h/20261206T092055Z-a4b315ef/snapshots.jsonl` | 2,735,654,724 | `fe2fabdeef61cd48b26b689b4e5e1b8645558ddd` |
| `results/model2/A1_10h/20261206T084446Z-72e07c5b/snapshots.jsonl` | 800,161,264 | `6fc9f2af24fde7033f8f1eb0dc3e3309c5eee85d` |
| `results/model2/A1_10h/20261206T092055Z-a4b315ef/best_links.jsonl` | 566,086,888 | `52725591ee98b8494acb1652c4f4d711f491e42f` |
| `results/model2/A1_10h/20261206T092055Z-a4b315ef/slots.jsonl` | 461,435,248 | `b95db54e7b02df4268b6acee995666dd25c37439` |
| `results/model2/A1_10h/20261206T092055Z-a4b315ef/rsu_service_popularity.jsonl` | 312,606,444 | `1cfc6673c0eafd3ab9b0b1ac35e25f557cb7a29c` |
| `results/model2/A1_10h/20261206T084446Z-72e07c5b/best_links.jsonl` | 167,601,781 | `6349fc1be9b5336fd710034185b98e8ddca2d5a6` |
| `results/model2/A1_10h/20261206T084446Z-72e07c5b/slots.jsonl` | 137,146,070 | `d892123323dd2c37db98fce6de4fd3fb2d956ecc` |
| `data/sumo/scenario_A_3x3/traffic/A1_10h/trajectories/vehicle_trajectories_10h.csv` | 129,568,134 | `b6e80b192c20a7839fbc43f8e8683794d4176652` |

<details>
<summary>首段提交的 31 个保留路径</summary>

```text
.gitattributes
.gitignore
README.md
data/sumo/scenario_A_3x3/traffic/A1_stable/config/A1.sumocfg
data/sumo/scenario_A_3x3/traffic/A1_stable/config/A1_traffic_config.json
data/sumo/scenario_A_3x3/traffic/A1_stable/diagnostics/A1_0p309093_full_trace/diagnostic_config.json
data/sumo/scenario_A_3x3/traffic/A1_stable/preview/A1_od_summary.csv
data/sumo/scenario_A_3x3/traffic/A1_stable/routes/A1_preview.rou.xml
data/sumo/scenario_A_3x3/traffic/A1_stable/scripts/generate_A1_demand.py
data/sumo/scenario_B_real_map/config/map_crop_config.json
data/sumo/scenario_B_real_map/cross_region_probe/cross_region_probe.rou.xml
data/sumo/scenario_B_real_map/cross_region_probe/cross_region_probe.sumocfg
data/sumo/scenario_B_real_map/cross_region_probe/observation_config.json
data/sumo/scenario_B_real_map/preview/candidate_extent_check.png
data/sumo/scenario_B_real_map/preview/source_map_overview.png
data/sumo/scenario_B_real_map/reports/真实地图场景B_1600m区域裁剪报告.md
network/urban_adaptation.py
reports/UAV第二轮计算效率与正确性修复.patch
reports/新一轮MAPPO训练准备报告.md
reports/第三轮程序错误修复与废弃代码清理报告.md
reports/第五轮_清理完整性与实验记录核验报告.md
reports/第四轮_项目冗余文件清理与Git提交整理报告.md
simulation_runner.py
tools/plot_training_results.py
training/batch_results.py
training/cache_lstm_mappo.py
training/mappo_checkpoint.py
training/mappo_monitoring.py
training/training_rollout_workers.py
uav/uav_candidate_screening.py
uav/uav_target_optimizer.py
```
</details>

<details>
<summary>排除在推送之外并保留在本地的 177 个路径</summary>

```text
.agents/skills/ponytail/SKILL.md
data/model2_preparation/task_arrivals/model2_a1_gaB_20261203_v1/task_records.jsonl
data/sumo/scenario_A_3x3/traffic/A1_10h/analysis_300m/coverage/rsu_vehicle_coverage_per_second_300m.csv
data/sumo/scenario_A_3x3/traffic/A1_10h/analysis_300m/coverage/vehicle_reachable_set_changes_300m.csv
data/sumo/scenario_A_3x3/traffic/A1_10h/analysis_300m/coverage/vehicle_rsu_reachability_300m.csv
data/sumo/scenario_A_3x3/traffic/A1_10h/analysis_300m/coverage/vehicle_uncovered_episodes_300m.csv
data/sumo/scenario_A_3x3/traffic/A1_10h/analysis_300m/dwell/dwell_censoring_summary_300m.csv
data/sumo/scenario_A_3x3/traffic/A1_10h/analysis_300m/dwell/rsu_dwell_distribution_300m.csv
data/sumo/scenario_A_3x3/traffic/A1_10h/analysis_300m/dwell/vehicle_rsu_dwell_episodes_300m.csv
data/sumo/scenario_A_3x3/traffic/A1_10h/analysis_300m/dwell/vehicle_rsu_dwell_summary_300m.csv
data/sumo/scenario_A_3x3/traffic/A1_10h/analysis_300m/figures/edge_05_06_mean_speed_per_hour_10h.png
data/sumo/scenario_A_3x3/traffic/A1_10h/analysis_300m/figures/edge_05_06_stop_duration_distribution_10h.png
data/sumo/scenario_A_3x3/traffic/A1_10h/analysis_300m/figures/edge_05_06_stop_positions_10h.png
data/sumo/scenario_A_3x3/traffic/A1_10h/analysis_300m/figures/edge_05_06_stop_positions_near_J11_10h.png
data/sumo/scenario_A_3x3/traffic/A1_10h/analysis_300m/figures/edge_05_06_stop_share_per_hour_10h.png
data/sumo/scenario_A_3x3/traffic/A1_10h/analysis_300m/figures/edge_05_06_vehicle_count_per_second_10h.png
data/sumo/scenario_A_3x3/traffic/A1_10h/analysis_300m/figures/j11_approach_flow_10h.png
data/sumo/scenario_A_3x3/traffic/A1_10h/analysis_300m/figures/multirsu_coverage_spatial_map_300m.png
data/sumo/scenario_A_3x3/traffic/A1_10h/analysis_300m/figures/reachability_multiplicity_300m.png
data/sumo/scenario_A_3x3/traffic/A1_10h/analysis_300m/figures/reachable_set_change_frequency_300m.png
data/sumo/scenario_A_3x3/traffic/A1_10h/analysis_300m/figures/rsu_dwell_distributions_300m.png
data/sumo/scenario_A_3x3/traffic/A1_10h/analysis_300m/figures/rsu_hourly_covered_vehicles_300m.png
data/sumo/scenario_A_3x3/traffic/A1_10h/analysis_300m/figures/rsu_overlap_map_300m.png
data/sumo/scenario_A_3x3/traffic/A1_10h/analysis_300m/figures/rsu_positions_and_300m_coverage.png
data/sumo/scenario_A_3x3/traffic/A1_10h/analysis_300m/figures/vehicle_spatial_heatmap_10h.png
data/sumo/scenario_A_3x3/traffic/A1_10h/analysis_300m/traffic/edge_05_06_flow_10h.csv
data/sumo/scenario_A_3x3/traffic/A1_10h/analysis_300m/traffic/edge_05_06_per_hour_10h.csv
data/sumo/scenario_A_3x3/traffic/A1_10h/analysis_300m/traffic/edge_05_06_per_second_10h.csv
data/sumo/scenario_A_3x3/traffic/A1_10h/analysis_300m/traffic/edge_05_06_stop_episodes_10h.csv
data/sumo/scenario_A_3x3/traffic/A1_10h/analysis_300m/traffic/edge_05_06_stop_position_10h.csv
data/sumo/scenario_A_3x3/traffic/A1_10h/analysis_300m/traffic/j11_movements_10h.csv
data/sumo/scenario_A_3x3/traffic/A1_10h/demand/vehicle_demand_10h.trips.xml
data/sumo/scenario_A_3x3/traffic/A1_10h/demand/verified_A1_od_summary.csv
data/sumo/scenario_A_3x3/traffic/A1_10h/routes/vehicle_routes_10h.rou.xml
data/sumo/scenario_A_3x3/traffic/A1_10h/statistics/edge_statistics_per_hour.csv
data/sumo/scenario_A_3x3/traffic/A1_10h/statistics/edge_statistics_summary.csv
data/sumo/scenario_A_3x3/traffic/A1_10h/statistics/entry_statistics_per_second.csv
data/sumo/scenario_A_3x3/traffic/A1_10h/statistics/hourly_active_vehicle_count.png
data/sumo/scenario_A_3x3/traffic/A1_10h/statistics/od_route_statistics.csv
data/sumo/scenario_A_3x3/traffic/A1_10h/statistics/od_statistics.csv
data/sumo/scenario_A_3x3/traffic/A1_10h/statistics/tripinfo.xml
data/sumo/scenario_A_3x3/traffic/A1_10h/statistics/vehicle_count_per_second.csv
data/sumo/scenario_A_3x3/traffic/A1_10h/statistics/vehicle_events.csv
data/sumo/scenario_A_3x3/traffic/A1_10h/statistics/vehroute.xml
data/sumo/scenario_A_3x3/traffic/A1_10h/trajectories/vehicle_trajectories_10h.csv
data/sumo/scenario_A_3x3/traffic/A1_stable/diagnostics/A1_0p309093_full_trace/entry_statistics_per_second.csv
data/sumo/scenario_A_3x3/traffic/A1_stable/diagnostics/A1_0p309093_full_trace/routes/A1_diagnostic_2400.rou.xml
data/sumo/scenario_A_3x3/traffic/A1_stable/diagnostics/A1_0p309093_full_trace/simulation_summary.json
data/sumo/scenario_A_3x3/traffic/A1_stable/diagnostics/A1_0p309093_full_trace/spatial_analysis/edge_vehicle_distribution.csv
data/sumo/scenario_A_3x3/traffic/A1_stable/diagnostics/A1_0p309093_full_trace/spatial_analysis/figures/rsu_coverage_timeseries.png
data/sumo/scenario_A_3x3/traffic/A1_stable/diagnostics/A1_0p309093_full_trace/spatial_analysis/figures/rsu_pairwise_overlap_matrix.png
data/sumo/scenario_A_3x3/traffic/A1_stable/diagnostics/A1_0p309093_full_trace/spatial_analysis/figures/rsu_reachability_multiplicity.png
data/sumo/scenario_A_3x3/traffic/A1_stable/diagnostics/A1_0p309093_full_trace/spatial_analysis/figures/scenario_A_rsu_coverage_map.png
data/sumo/scenario_A_3x3/traffic/A1_stable/diagnostics/A1_0p309093_full_trace/spatial_analysis/figures/vehicle_rsu_dwell_distribution.png
data/sumo/scenario_A_3x3/traffic/A1_stable/diagnostics/A1_0p309093_full_trace/spatial_analysis/figures/vehicle_spatial_heatmap.png
data/sumo/scenario_A_3x3/traffic/A1_stable/diagnostics/A1_0p309093_full_trace/spatial_analysis/followup_check/dwell_time_audit.json
data/sumo/scenario_A_3x3/traffic/A1_stable/diagnostics/A1_0p309093_full_trace/spatial_analysis/followup_check/edge_05_06_analysis.json
data/sumo/scenario_A_3x3/traffic/A1_stable/diagnostics/A1_0p309093_full_trace/spatial_analysis/followup_check/edge_05_06_per_second.csv
data/sumo/scenario_A_3x3/traffic/A1_stable/diagnostics/A1_0p309093_full_trace/spatial_analysis/followup_check/edge_05_06_route_distribution.csv
data/sumo/scenario_A_3x3/traffic/A1_stable/diagnostics/A1_0p309093_full_trace/spatial_analysis/followup_check/edge_05_06_stop_episodes.csv
data/sumo/scenario_A_3x3/traffic/A1_stable/diagnostics/A1_0p309093_full_trace/spatial_analysis/followup_check/edge_05_06_vehicle_flow.csv
data/sumo/scenario_A_3x3/traffic/A1_stable/diagnostics/A1_0p309093_full_trace/spatial_analysis/followup_check/figures/edge_05_06_mean_speed.png
data/sumo/scenario_A_3x3/traffic/A1_stable/diagnostics/A1_0p309093_full_trace/spatial_analysis/followup_check/figures/edge_05_06_occupancy_and_stops.png
data/sumo/scenario_A_3x3/traffic/A1_stable/diagnostics/A1_0p309093_full_trace/spatial_analysis/followup_check/figures/edge_05_06_stop_positions.png
data/sumo/scenario_A_3x3/traffic/A1_stable/diagnostics/A1_0p309093_full_trace/spatial_analysis/followup_check/figures/edge_05_06_stop_span_distribution.png
data/sumo/scenario_A_3x3/traffic/A1_stable/diagnostics/A1_0p309093_full_trace/spatial_analysis/followup_check/figures/j11_approach_flow_per_minute.png
data/sumo/scenario_A_3x3/traffic/A1_stable/diagnostics/A1_0p309093_full_trace/spatial_analysis/followup_check/rsu_dwell_distribution_rechecked.csv
data/sumo/scenario_A_3x3/traffic/A1_stable/diagnostics/A1_0p309093_full_trace/spatial_analysis/followup_check/vehicle_rsu_dwell_episodes_rechecked.csv
data/sumo/scenario_A_3x3/traffic/A1_stable/diagnostics/A1_0p309093_full_trace/spatial_analysis/followup_check/vehicle_rsu_dwell_summary_rechecked.csv
data/sumo/scenario_A_3x3/traffic/A1_stable/diagnostics/A1_0p309093_full_trace/spatial_analysis/rsu_coverage_multiplicity.csv
data/sumo/scenario_A_3x3/traffic/A1_stable/diagnostics/A1_0p309093_full_trace/spatial_analysis/rsu_coverage_per_second.csv
data/sumo/scenario_A_3x3/traffic/A1_stable/diagnostics/A1_0p309093_full_trace/spatial_analysis/rsu_coverage_summary.csv
data/sumo/scenario_A_3x3/traffic/A1_stable/diagnostics/A1_0p309093_full_trace/spatial_analysis/rsu_dwell_distribution_summary.csv
data/sumo/scenario_A_3x3/traffic/A1_stable/diagnostics/A1_0p309093_full_trace/spatial_analysis/rsu_pairwise_overlap.csv
data/sumo/scenario_A_3x3/traffic/A1_stable/diagnostics/A1_0p309093_full_trace/spatial_analysis/rsu_pairwise_overlap_per_second.csv
data/sumo/scenario_A_3x3/traffic/A1_stable/diagnostics/A1_0p309093_full_trace/spatial_analysis/rsu_reachability_change_summary.csv
data/sumo/scenario_A_3x3/traffic/A1_stable/diagnostics/A1_0p309093_full_trace/spatial_analysis/rsu_reachability_changes_per_second.csv
data/sumo/scenario_A_3x3/traffic/A1_stable/diagnostics/A1_0p309093_full_trace/spatial_analysis/spatial_analysis_summary.json
data/sumo/scenario_A_3x3/traffic/A1_stable/diagnostics/A1_0p309093_full_trace/spatial_analysis/vehicle_reachability_state_summary.csv
data/sumo/scenario_A_3x3/traffic/A1_stable/diagnostics/A1_0p309093_full_trace/spatial_analysis/vehicle_rsu_dwell_episodes.csv
data/sumo/scenario_A_3x3/traffic/A1_stable/diagnostics/A1_0p309093_full_trace/spatial_analysis/vehicle_rsu_dwell_summary.csv
data/sumo/scenario_A_3x3/traffic/A1_stable/diagnostics/A1_0p309093_full_trace/spatial_analysis/vehicle_rsu_reachability.csv
data/sumo/scenario_A_3x3/traffic/A1_stable/diagnostics/A1_0p309093_full_trace/spatial_analysis/vehicle_rsu_reachability_changes.csv
data/sumo/scenario_A_3x3/traffic/A1_stable/diagnostics/A1_0p309093_full_trace/spatial_analysis/vehicle_spatial_heatmap.csv
data/sumo/scenario_A_3x3/traffic/A1_stable/diagnostics/A1_0p309093_full_trace/vehicle_count_per_second.csv
data/sumo/scenario_A_3x3/traffic/A1_stable/diagnostics/A1_0p309093_full_trace/vehicle_events.csv
data/sumo/scenario_A_3x3/traffic/A1_stable/diagnostics/A1_0p309093_full_trace/vehicle_trajectories.csv
data/sumo/scenario_A_3x3/traffic/A1_stable/preview/A1_entry_summary.csv
data/sumo/scenario_A_3x3/traffic/A1_stable/preview/A1_rsu_region_per_minute.csv
data/sumo/scenario_A_3x3/traffic/A1_stable/preview/vehicle_count_per_minute.csv
data/sumo/scenario_A_3x3/traffic/A1_stable/preview/vehicle_count_per_second.csv
data/sumo/scenario_A_3x3/traffic/A1_stable/preview/vehicle_trace_sample.csv
data/sumo/scenario_A_3x3/traffic/A1_stable/reports/A1交通负载校准诊断报告.md
data/sumo/scenario_A_3x3/traffic/A1_stable/reports/A1全量车辆轨迹采集与质量核验报告.md
data/sumo/scenario_A_3x3/traffic/A1_stable/reports/A1正式10小时仿真前置核验报告.md
data/sumo/scenario_A_3x3/traffic/A1_stable/reports/A1稳定交通流最终可用性判定报告.md
data/sumo/scenario_A_3x3/traffic/A1_stable/reports/A1稳定交通流设计与预览核验报告.md
data/sumo/scenario_A_3x3/traffic/A1_stable/reports/A1车辆空间分布与RSU覆盖关系分析报告.md
data/sumo/scenario_A_3x3/traffic/A1_stable/reports/A1车辆轨迹短时生成与质量核验报告.md
data/sumo/scenario_A_3x3/traffic/A1_stable/reports/A1车辆驻留时间与中心道路停车专项核查报告.md
reports/GitHub代码一次性修复_第二轮差异审查.md
reports/GitHub代码问题一次性修复报告.md
reports/MAPPO新环境正式训练第一批运行报告.md
reports/MAPPO正式项目目录整理报告_20261206.md
reports/MAPPO首批训练四项问题定向诊断报告.md
reports/Ponytail代码整理实际差异复核报告_20261206.md
reports/UAV移动决策专项诊断报告.md
reports/UAV移动决策算法修复报告.md
reports/UAV移动决策计算效率优化报告.md
reports/UAV第二轮计算效率与正确性修复报告.md
reports/全项目Python脚本功能与依赖冗余分析报告_20261206.md
reports/全项目代码问题修复与GitHub提交报告.md
reports/模型2_逐时隙历史可用性_20261201.csv
reports/逐服务参考时延长尾与双事件触发专项核查报告.md
results/model2/A1_10h/20261204T114806Z-e6f34d54/best_links.jsonl
results/model2/A1_10h/20261204T114806Z-e6f34d54/cache_events.jsonl
results/model2/A1_10h/20261204T114806Z-e6f34d54/configuration_snapshot.json
results/model2/A1_10h/20261204T114806Z-e6f34d54/episodes.jsonl
results/model2/A1_10h/20261204T114806Z-e6f34d54/manifest.json
results/model2/A1_10h/20261204T114806Z-e6f34d54/rsu_service_popularity.jsonl
results/model2/A1_10h/20261204T114806Z-e6f34d54/run.jsonl
results/model2/A1_10h/20261204T114806Z-e6f34d54/slots.jsonl
results/model2/A1_10h/20261204T114806Z-e6f34d54/snapshots.jsonl
results/model2/A1_10h/20261204T114806Z-e6f34d54/solve_stages.jsonl
results/model2/A1_10h/20261206T084446Z-72e07c5b/best_links.jsonl
results/model2/A1_10h/20261206T084446Z-72e07c5b/cache_events.jsonl
results/model2/A1_10h/20261206T084446Z-72e07c5b/configuration_snapshot.json
results/model2/A1_10h/20261206T084446Z-72e07c5b/episodes.jsonl
results/model2/A1_10h/20261206T084446Z-72e07c5b/figures/01_system_utility.pdf
results/model2/A1_10h/20261206T084446Z-72e07c5b/figures/01_system_utility.png
results/model2/A1_10h/20261206T084446Z-72e07c5b/figures/02_task_completion_delay.pdf
results/model2/A1_10h/20261206T084446Z-72e07c5b/figures/02_task_completion_delay.png
results/model2/A1_10h/20261206T084446Z-72e07c5b/figures/03_service_hit_rate.pdf
results/model2/A1_10h/20261206T084446Z-72e07c5b/figures/03_service_hit_rate.png
results/model2/A1_10h/20261206T084446Z-72e07c5b/figures/04_adjustment_cost.pdf
results/model2/A1_10h/20261206T084446Z-72e07c5b/figures/04_adjustment_cost.png
results/model2/A1_10h/20261206T084446Z-72e07c5b/figures/05_development_utility.pdf
results/model2/A1_10h/20261206T084446Z-72e07c5b/figures/05_development_utility.png
results/model2/A1_10h/20261206T084446Z-72e07c5b/manifest.json
results/model2/A1_10h/20261206T084446Z-72e07c5b/mappo_formal/metadata.json
results/model2/A1_10h/20261206T084446Z-72e07c5b/model_selection.jsonl
results/model2/A1_10h/20261206T084446Z-72e07c5b/plot_data/development_curves.csv
results/model2/A1_10h/20261206T084446Z-72e07c5b/plot_data/training_curves.csv
results/model2/A1_10h/20261206T084446Z-72e07c5b/rsu_service_popularity.jsonl
results/model2/A1_10h/20261206T084446Z-72e07c5b/run.jsonl
results/model2/A1_10h/20261206T084446Z-72e07c5b/slots.jsonl
results/model2/A1_10h/20261206T084446Z-72e07c5b/snapshots.jsonl
results/model2/A1_10h/20261206T084446Z-72e07c5b/solve_stages.jsonl
results/model2/A1_10h/20261206T084446Z-72e07c5b/training.jsonl
results/model2/A1_10h/20261206T084446Z-72e07c5b/training_boundaries.jsonl
results/model2/A1_10h/20261206T084446Z-72e07c5b/uav_candidates.jsonl
results/model2/A1_10h/20261206T092055Z-a4b315ef/best_links.jsonl
results/model2/A1_10h/20261206T092055Z-a4b315ef/cache_events.jsonl
results/model2/A1_10h/20261206T092055Z-a4b315ef/configuration_snapshot.json
results/model2/A1_10h/20261206T092055Z-a4b315ef/diagnostics.jsonl
results/model2/A1_10h/20261206T092055Z-a4b315ef/episodes.jsonl
results/model2/A1_10h/20261206T092055Z-a4b315ef/figures/01_system_utility.pdf
results/model2/A1_10h/20261206T092055Z-a4b315ef/figures/01_system_utility.png
results/model2/A1_10h/20261206T092055Z-a4b315ef/figures/02_task_completion_delay.pdf
results/model2/A1_10h/20261206T092055Z-a4b315ef/figures/02_task_completion_delay.png
results/model2/A1_10h/20261206T092055Z-a4b315ef/figures/03_service_hit_rate.pdf
results/model2/A1_10h/20261206T092055Z-a4b315ef/figures/03_service_hit_rate.png
results/model2/A1_10h/20261206T092055Z-a4b315ef/figures/04_adjustment_cost.pdf
results/model2/A1_10h/20261206T092055Z-a4b315ef/figures/04_adjustment_cost.png
results/model2/A1_10h/20261206T092055Z-a4b315ef/figures/05_development_utility.pdf
results/model2/A1_10h/20261206T092055Z-a4b315ef/figures/05_development_utility.png
results/model2/A1_10h/20261206T092055Z-a4b315ef/model_selection.jsonl
results/model2/A1_10h/20261206T092055Z-a4b315ef/plot_data/development_curves.csv
results/model2/A1_10h/20261206T092055Z-a4b315ef/plot_data/training_curves.csv
results/model2/A1_10h/20261206T092055Z-a4b315ef/rsu_service_popularity.jsonl
results/model2/A1_10h/20261206T092055Z-a4b315ef/run.jsonl
results/model2/A1_10h/20261206T092055Z-a4b315ef/slots.jsonl
results/model2/A1_10h/20261206T092055Z-a4b315ef/snapshots.jsonl
results/model2/A1_10h/20261206T092055Z-a4b315ef/solve_stages.jsonl
results/model2/A1_10h/20261206T092055Z-a4b315ef/training.jsonl
results/model2/A1_10h/20261206T092055Z-a4b315ef/training_boundaries.jsonl
results/model2/A1_10h/20261206T092055Z-a4b315ef/uav_candidates.jsonl
```
</details>

## E. 冻结范围

正式项目配置、A1_10h 轨迹、正式任务、Informer 输入与权重、已提交实验目录及检查点未受改动。正式制品清单 13 项均重新核对大小和 SHA256。训练仍采用原 Actor/Critic、MAPPO/PPO 决策和奖励，RSU 300 m、GA-B、KKT、UAV 运动与能耗、缓存事件、多时间尺度与正式评估周期均沿用原实现。第三轮的 UAV 安全回退、Worker 清理和废弃函数清理仍生效。没有添加截止期限、跨时隙任务执行或剩余工作量机制。

## F. 未解决事项

原第 112 回合冻结策略仍无经过验证的可用副本。旧运行的第 104 回合检查点完整，但与现行代码身份不同，需在原环境或明确审核的兼容方案下使用。主日志能定位历史中断发生于第 14 次更新之后、DEV 提交之前，不能据此判定中断的发起者。大型数据集中通过现有制品清单核验和交付，保留本地历史大对象是未推送提交整理的有意结果。
