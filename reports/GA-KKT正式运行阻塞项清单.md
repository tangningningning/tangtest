# GA-KKT正式运行阻塞项清单

日期：2026-12-03（Asia/Shanghai）。项目：C:\Users\tangning\Desktop\code\adaptive_cache_mec。

## 1. 实际验证口径

实际执行system_configuration.validate_configuration(Path(project), mode='run')，不推进环境、不生成任务、不调用GA搜索。修改前后均103条同序同文错误、1条同文警告，ready=False，prepared=None。

接口返回字符串列表，没有原生diagnostic_id。以下RUN-001…RUN-103是按实际返回顺序分配的**报告引用号**；native_diagnostic_id均为null。第3节逐字保留原始诊断文本，原文自身是现接口可提供的原始标识。不能将报告序号伪装成验证器原生错误码。

分类范围：独立GA冻结当前缓存/UAV位置，以式(99)求当期快照。A也阻止配对/完整系统；B为额外原批次复现条件；C只额外阻止完整三时间尺度；D是非阻塞警告。这里的“独立GA”不是绕过物理/参考/资格门禁，只是不要求MAPPO、Informer及移动成本。

| 类别 | 103条错误内计数 | 额外条目 |
| --- | ---: | --- |
| A：独立GA必要条件缺失 | 59 | 无 |
| B：原批次配对额外阻塞 | 0 | 3个补充实验条件，不是原生诊断 |
| C：完整系统额外条件 | 44 | run模式未检查全部训练超参数，不能说修完这些就能训练 |
| D：非阻塞 | 0 | 1条原生警告 |

## 2. 字段、影响与处理逐项表

所有行“完整系统阻塞”均为是；A类“独立GA/原配对”均为是，C类两者均为否，表示C本身不是固定上层GA输入，不表示原配对已具备条件。需要决策“否”的制品项也须真实生成，而非可以填假值。根因号相同表示重复/派生，不额外增加科学参数。

配置路径使用项目内实际JSON文件加JSON Pointer；数组索引从0开始。根因关联号和F-*处理码在本文件可直接查对。

| 引用号 | 类别 | 配置路径 | 模块 | 实际缺项 | 影响范围 | 独立GA | 原配对 | 完整系统 | 处理码 | 需研究者决策 | 根因/重复 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| RUN-001 | C | config/cache_lstm_mappo_parameters.json#/network/lstm_hidden_size | Actor/LSTM/Critic | lstm_hidden_size，正整数 | 三时间尺度联合运行 | 否 | 否 | 是 | F-NET | 是 | RUN-001 |
| RUN-002 | C | config/cache_lstm_mappo_parameters.json#/network/critic_hidden_size | Actor/LSTM/Critic | critic_hidden_size，正整数 | 三时间尺度联合运行 | 否 | 否 | 是 | F-NET | 是 | RUN-002 |
| RUN-003 | C | config/cache_lstm_mappo_parameters.json#/network | Actor/LSTM/Critic | 构造失败，由RUN-001/002空值引起 | 三时间尺度联合运行 | 否 | 否 | 是 | F-NET | 是 | RUN-001/002 |
| RUN-004 | C | config/cache_lstm_mappo_parameters.json#/trigger/ema_delta | 缓存事件 | ema_delta，按模型缓存事件定义配置 | 三时间尺度联合运行 | 否 | 否 | 是 | F-TRIGGER | 是 | RUN-004 |
| RUN-005 | C | config/cache_lstm_mappo_parameters.json#/trigger/hit_threshold | 缓存事件 | hit_threshold，按模型缓存事件定义配置 | 三时间尺度联合运行 | 否 | 否 | 是 | F-TRIGGER | 是 | RUN-005 |
| RUN-006 | C | config/cache_lstm_mappo_parameters.json#/trigger | 缓存事件 | 触发参数构造失败，由RUN-004/005引起 | 三时间尺度联合运行 | 否 | 否 | 是 | F-TRIGGER | 是 | RUN-004/005 |
| RUN-007 | C | config/cache_lstm_mappo_parameters.json#/utility/alpha_hit | 系统效用 | alpha_hit，无量纲 | 三时间尺度联合运行 | 否 | 否 | 是 | F-UTILITY | 是 | RUN-007 |
| RUN-008 | C | config/cache_lstm_mappo_parameters.json#/utility/alpha_delay | 系统效用 | alpha_delay，无量纲 | 三时间尺度联合运行 | 否 | 否 | 是 | F-UTILITY | 是 | RUN-008 |
| RUN-009 | C | config/cache_lstm_mappo_parameters.json#/utility/beta_cache | 系统效用 | beta_cache，无量纲 | 三时间尺度联合运行 | 否 | 否 | 是 | F-UTILITY | 是 | RUN-009 |
| RUN-010 | C | config/cache_lstm_mappo_parameters.json#/utility/beta_movement | 系统效用 | beta_movement，无量纲 | 三时间尺度联合运行 | 否 | 否 | 是 | F-UTILITY | 是 | RUN-010 |
| RUN-011 | C | config/cache_lstm_mappo_parameters.json#/utility | 系统效用 | 权重构造失败，由RUN-007至010引起 | 三时间尺度联合运行 | 否 | 否 | 是 | F-UTILITY | 是 | RUN-007..010 |
| RUN-012 | C | config/cache_lstm_mappo_parameters.json#/torch_random_seed | MAPPO随机性 | 独立显式整数种子 | 三时间尺度联合运行 | 否 | 否 | 是 | F-MAPPO-SEED | 是 | RUN-012 |
| RUN-013 | A | config/uav_control_parameters.json#/forward_evaluation/ga_parameters/population_size | GA参数 | population_size，显式有效值 | 当前9RSU+3UAV快照；GA及所有后续运行 | 是 | 是 | 是 | F-GA | 是 | RUN-013 |
| RUN-014 | A | config/uav_control_parameters.json#/forward_evaluation/ga_parameters/max_generations | GA参数 | max_generations，显式有效值 | 当前9RSU+3UAV快照；GA及所有后续运行 | 是 | 是 | 是 | F-GA | 是 | RUN-014 |
| RUN-015 | A | config/uav_control_parameters.json#/forward_evaluation/ga_parameters/crossover_probability | GA参数 | crossover_probability，显式有效值 | 当前9RSU+3UAV快照；GA及所有后续运行 | 是 | 是 | 是 | F-GA | 是 | RUN-015 |
| RUN-016 | A | config/uav_control_parameters.json#/forward_evaluation/ga_parameters/random_mutation_probability | GA参数 | random_mutation_probability，显式有效值 | 当前9RSU+3UAV快照；GA及所有后续运行 | 是 | 是 | 是 | F-GA | 是 | RUN-016 |
| RUN-017 | A | config/uav_control_parameters.json#/forward_evaluation/ga_parameters/directed_mutation_probability | GA参数 | directed_mutation_probability，显式有效值 | 当前9RSU+3UAV快照；GA及所有后续运行 | 是 | 是 | 是 | F-GA | 是 | RUN-017 |
| RUN-018 | A | config/uav_control_parameters.json#/forward_evaluation/ga_parameters/elite_count | GA参数 | elite_count，显式有效值 | 当前9RSU+3UAV快照；GA及所有后续运行 | 是 | 是 | 是 | F-GA | 是 | RUN-018 |
| RUN-019 | A | config/uav_control_parameters.json#/forward_evaluation/ga_parameters/directed_candidate_budget | GA参数 | directed_candidate_budget，显式有效值 | 当前9RSU+3UAV快照；GA及所有后续运行 | 是 | 是 | 是 | F-GA | 是 | RUN-019 |
| RUN-020 | A | config/uav_control_parameters.json#/forward_evaluation/ga_parameters/directed_gene_budget | GA参数 | directed_gene_budget，显式有效值 | 当前9RSU+3UAV快照；GA及所有后续运行 | 是 | 是 | 是 | F-GA | 是 | RUN-020 |
| RUN-021 | A | config/uav_control_parameters.json#/forward_evaluation/ga_parameters/no_improvement_generations | GA参数 | no_improvement_generations，显式有效值 | 当前9RSU+3UAV快照；GA及所有后续运行 | 是 | 是 | 是 | F-GA | 是 | RUN-021 |
| RUN-022 | A | config/uav_control_parameters.json#/forward_evaluation/ga_parameters/random_seed | GA参数 | random_seed，显式有效值 | 当前9RSU+3UAV快照；GA及所有后续运行 | 是 | 是 | 是 | F-GA | 是 | RUN-022 |
| RUN-023 | A | config/uav_control_parameters.json#/forward_evaluation/ga_parameters/population_size | GA参数 | population_size，显式有效值 | 当前9RSU+3UAV快照；GA及所有后续运行 | 是 | 是 | 是 | F-GA | 是 | RUN-013 |
| RUN-024 | A | config/uav_control_parameters.json#/forward_evaluation/ga_parameters/max_generations | GA参数 | max_generations，显式有效值 | 当前9RSU+3UAV快照；GA及所有后续运行 | 是 | 是 | 是 | F-GA | 是 | RUN-014 |
| RUN-025 | A | config/uav_control_parameters.json#/forward_evaluation/ga_parameters/crossover_probability | GA参数 | crossover_probability，显式有效值 | 当前9RSU+3UAV快照；GA及所有后续运行 | 是 | 是 | 是 | F-GA | 是 | RUN-015 |
| RUN-026 | A | config/uav_control_parameters.json#/forward_evaluation/ga_parameters/random_mutation_probability | GA参数 | random_mutation_probability，显式有效值 | 当前9RSU+3UAV快照；GA及所有后续运行 | 是 | 是 | 是 | F-GA | 是 | RUN-016 |
| RUN-027 | A | config/uav_control_parameters.json#/forward_evaluation/ga_parameters/directed_mutation_probability | GA参数 | directed_mutation_probability，显式有效值 | 当前9RSU+3UAV快照；GA及所有后续运行 | 是 | 是 | 是 | F-GA | 是 | RUN-017 |
| RUN-028 | A | config/uav_control_parameters.json#/forward_evaluation/ga_parameters/elite_count | GA参数 | elite_count，显式有效值 | 当前9RSU+3UAV快照；GA及所有后续运行 | 是 | 是 | 是 | F-GA | 是 | RUN-018 |
| RUN-029 | A | config/uav_control_parameters.json#/forward_evaluation/ga_parameters/directed_candidate_budget | GA参数 | directed_candidate_budget，显式有效值 | 当前9RSU+3UAV快照；GA及所有后续运行 | 是 | 是 | 是 | F-GA | 是 | RUN-019 |
| RUN-030 | A | config/uav_control_parameters.json#/forward_evaluation/ga_parameters/directed_gene_budget | GA参数 | directed_gene_budget，显式有效值 | 当前9RSU+3UAV快照；GA及所有后续运行 | 是 | 是 | 是 | F-GA | 是 | RUN-020 |
| RUN-031 | A | config/uav_control_parameters.json#/forward_evaluation/ga_parameters/no_improvement_generations | GA参数 | no_improvement_generations，显式有效值 | 当前9RSU+3UAV快照；GA及所有后续运行 | 是 | 是 | 是 | F-GA | 是 | RUN-021 |
| RUN-032 | A | config/uav_control_parameters.json#/forward_evaluation/ga_parameters/random_seed | GA参数 | random_seed，显式有效值 | 当前9RSU+3UAV快照；GA及所有后续运行 | 是 | 是 | 是 | F-GA | 是 | RUN-022 |
| RUN-033 | A | config/uav_control_parameters.json#/forward_evaluation/reference_time_s | 参考时延 | 正参考值及统一/异构来源约定，s | 当前9RSU+3UAV快照；GA及所有后续运行 | 是 | 是 | 是 | F-REF | 是 | RUN-033 |
| RUN-034 | C | config/uav_control_parameters.json#/forward_evaluation/scenario_count | UAV前瞻场景 | 正整数需求场景数 | 三时间尺度联合运行 | 否 | 否 | 是 | F-FORWARD | 是 | RUN-034 |
| RUN-035 | C | config/uav_control_parameters.json#/forward_evaluation/random_seed | UAV前瞻场景 | 独立需求场景随机种子 | 三时间尺度联合运行 | 否 | 否 | 是 | F-FORWARD | 是 | RUN-035 |
| RUN-036 | C | config/uav_control_parameters.json#/control/load_imbalance_threshold | UAV事件/协调搜索 | load_imbalance_threshold，有效数值 | 三时间尺度联合运行 | 否 | 否 | 是 | F-CONTROL | 是 | RUN-036 |
| RUN-037 | C | config/uav_control_parameters.json#/control/coordination_rounds | UAV事件/协调搜索 | coordination_rounds，有效数值 | 三时间尺度联合运行 | 否 | 否 | 是 | F-CONTROL | 是 | RUN-037 |
| RUN-038 | C | config/system_run_parameters.json#/data/feature_statistics_id | MAPPO特征统计 | 真实冻结统计ID | 三时间尺度联合运行 | 否 | 否 | 是 | F-STAT | 否：需真实制品 | RUN-038 |
| RUN-039 | C | config/system_run_parameters.json#/data/feature_statistics_frozen | MAPPO特征统计 | 真实冻结状态，不能仅改为true | 三时间尺度联合运行 | 否 | 否 | 是 | F-STAT | 否：需真实制品 | RUN-039 |
| RUN-040 | C | config/system_run_parameters.json#/execution/episodes_by_mode/run | 完整回合执行 | 显式非空完整回合列表 | 三时间尺度联合运行 | 否 | 否 | 是 | F-EPISODE | 是 | RUN-040 |
| RUN-041 | C | config/network_topology.json#/node_groups/uav/constraints/minimum_horizontal_separation_m | UAV运动安全约束 | 最小水平安全距离d_min，m | 三时间尺度联合运行 | 否 | 否 | 是 | F-SAFETY | 是 | RUN-041 |
| RUN-042 | A | config/network_topology.json#/node_groups/rsu/nodes/0/communication/uplink_bandwidth_hz | 接收节点通信 | 该节点上行带宽，Hz | 当前9RSU+3UAV快照；GA及所有后续运行 | 是 | 是 | 是 | F-BW | 是 | RUN-042 |
| RUN-043 | A | config/network_topology.json#/node_groups/rsu/nodes/0/communication/uplink_noise_power_w | 接收节点通信 | 对应带宽内噪声总功率，W | 当前9RSU+3UAV快照；GA及所有后续运行 | 是 | 是 | 是 | F-NOISE | 是 | RUN-043 |
| RUN-044 | C | config/network_topology.json#/node_groups/rsu/nodes/0/cache_update/reference_time_s | 缓存更新成本 | 该节点T_ca_ref，s；非任务参考时延 | 三时间尺度联合运行 | 否 | 否 | 是 | F-CACHE-COST | 是 | RUN-044 |
| RUN-045 | A | config/network_topology.json#/node_groups/rsu/nodes/1/communication/uplink_bandwidth_hz | 接收节点通信 | 该节点上行带宽，Hz | 当前9RSU+3UAV快照；GA及所有后续运行 | 是 | 是 | 是 | F-BW | 是 | RUN-045 |
| RUN-046 | A | config/network_topology.json#/node_groups/rsu/nodes/1/communication/uplink_noise_power_w | 接收节点通信 | 对应带宽内噪声总功率，W | 当前9RSU+3UAV快照；GA及所有后续运行 | 是 | 是 | 是 | F-NOISE | 是 | RUN-046 |
| RUN-047 | C | config/network_topology.json#/node_groups/rsu/nodes/1/cache_update/reference_time_s | 缓存更新成本 | 该节点T_ca_ref，s；非任务参考时延 | 三时间尺度联合运行 | 否 | 否 | 是 | F-CACHE-COST | 是 | RUN-047 |
| RUN-048 | A | config/network_topology.json#/node_groups/rsu/nodes/2/communication/uplink_bandwidth_hz | 接收节点通信 | 该节点上行带宽，Hz | 当前9RSU+3UAV快照；GA及所有后续运行 | 是 | 是 | 是 | F-BW | 是 | RUN-048 |
| RUN-049 | A | config/network_topology.json#/node_groups/rsu/nodes/2/communication/uplink_noise_power_w | 接收节点通信 | 对应带宽内噪声总功率，W | 当前9RSU+3UAV快照；GA及所有后续运行 | 是 | 是 | 是 | F-NOISE | 是 | RUN-049 |
| RUN-050 | C | config/network_topology.json#/node_groups/rsu/nodes/2/cache_update/reference_time_s | 缓存更新成本 | 该节点T_ca_ref，s；非任务参考时延 | 三时间尺度联合运行 | 否 | 否 | 是 | F-CACHE-COST | 是 | RUN-050 |
| RUN-051 | A | config/network_topology.json#/node_groups/rsu/nodes/3/communication/uplink_bandwidth_hz | 接收节点通信 | 该节点上行带宽，Hz | 当前9RSU+3UAV快照；GA及所有后续运行 | 是 | 是 | 是 | F-BW | 是 | RUN-051 |
| RUN-052 | A | config/network_topology.json#/node_groups/rsu/nodes/3/communication/uplink_noise_power_w | 接收节点通信 | 对应带宽内噪声总功率，W | 当前9RSU+3UAV快照；GA及所有后续运行 | 是 | 是 | 是 | F-NOISE | 是 | RUN-052 |
| RUN-053 | C | config/network_topology.json#/node_groups/rsu/nodes/3/cache_update/reference_time_s | 缓存更新成本 | 该节点T_ca_ref，s；非任务参考时延 | 三时间尺度联合运行 | 否 | 否 | 是 | F-CACHE-COST | 是 | RUN-053 |
| RUN-054 | A | config/network_topology.json#/node_groups/rsu/nodes/4/communication/uplink_bandwidth_hz | 接收节点通信 | 该节点上行带宽，Hz | 当前9RSU+3UAV快照；GA及所有后续运行 | 是 | 是 | 是 | F-BW | 是 | RUN-054 |
| RUN-055 | A | config/network_topology.json#/node_groups/rsu/nodes/4/communication/uplink_noise_power_w | 接收节点通信 | 对应带宽内噪声总功率，W | 当前9RSU+3UAV快照；GA及所有后续运行 | 是 | 是 | 是 | F-NOISE | 是 | RUN-055 |
| RUN-056 | C | config/network_topology.json#/node_groups/rsu/nodes/4/cache_update/reference_time_s | 缓存更新成本 | 该节点T_ca_ref，s；非任务参考时延 | 三时间尺度联合运行 | 否 | 否 | 是 | F-CACHE-COST | 是 | RUN-056 |
| RUN-057 | A | config/network_topology.json#/node_groups/rsu/nodes/5/communication/uplink_bandwidth_hz | 接收节点通信 | 该节点上行带宽，Hz | 当前9RSU+3UAV快照；GA及所有后续运行 | 是 | 是 | 是 | F-BW | 是 | RUN-057 |
| RUN-058 | A | config/network_topology.json#/node_groups/rsu/nodes/5/communication/uplink_noise_power_w | 接收节点通信 | 对应带宽内噪声总功率，W | 当前9RSU+3UAV快照；GA及所有后续运行 | 是 | 是 | 是 | F-NOISE | 是 | RUN-058 |
| RUN-059 | C | config/network_topology.json#/node_groups/rsu/nodes/5/cache_update/reference_time_s | 缓存更新成本 | 该节点T_ca_ref，s；非任务参考时延 | 三时间尺度联合运行 | 否 | 否 | 是 | F-CACHE-COST | 是 | RUN-059 |
| RUN-060 | A | config/network_topology.json#/node_groups/rsu/nodes/6/communication/uplink_bandwidth_hz | 接收节点通信 | 该节点上行带宽，Hz | 当前9RSU+3UAV快照；GA及所有后续运行 | 是 | 是 | 是 | F-BW | 是 | RUN-060 |
| RUN-061 | A | config/network_topology.json#/node_groups/rsu/nodes/6/communication/uplink_noise_power_w | 接收节点通信 | 对应带宽内噪声总功率，W | 当前9RSU+3UAV快照；GA及所有后续运行 | 是 | 是 | 是 | F-NOISE | 是 | RUN-061 |
| RUN-062 | C | config/network_topology.json#/node_groups/rsu/nodes/6/cache_update/reference_time_s | 缓存更新成本 | 该节点T_ca_ref，s；非任务参考时延 | 三时间尺度联合运行 | 否 | 否 | 是 | F-CACHE-COST | 是 | RUN-062 |
| RUN-063 | A | config/network_topology.json#/node_groups/rsu/nodes/7/communication/uplink_bandwidth_hz | 接收节点通信 | 该节点上行带宽，Hz | 当前9RSU+3UAV快照；GA及所有后续运行 | 是 | 是 | 是 | F-BW | 是 | RUN-063 |
| RUN-064 | A | config/network_topology.json#/node_groups/rsu/nodes/7/communication/uplink_noise_power_w | 接收节点通信 | 对应带宽内噪声总功率，W | 当前9RSU+3UAV快照；GA及所有后续运行 | 是 | 是 | 是 | F-NOISE | 是 | RUN-064 |
| RUN-065 | C | config/network_topology.json#/node_groups/rsu/nodes/7/cache_update/reference_time_s | 缓存更新成本 | 该节点T_ca_ref，s；非任务参考时延 | 三时间尺度联合运行 | 否 | 否 | 是 | F-CACHE-COST | 是 | RUN-065 |
| RUN-066 | A | config/network_topology.json#/node_groups/rsu/nodes/8/communication/uplink_bandwidth_hz | 接收节点通信 | 该节点上行带宽，Hz | 当前9RSU+3UAV快照；GA及所有后续运行 | 是 | 是 | 是 | F-BW | 是 | RUN-066 |
| RUN-067 | A | config/network_topology.json#/node_groups/rsu/nodes/8/communication/uplink_noise_power_w | 接收节点通信 | 对应带宽内噪声总功率，W | 当前9RSU+3UAV快照；GA及所有后续运行 | 是 | 是 | 是 | F-NOISE | 是 | RUN-067 |
| RUN-068 | C | config/network_topology.json#/node_groups/rsu/nodes/8/cache_update/reference_time_s | 缓存更新成本 | 该节点T_ca_ref，s；非任务参考时延 | 三时间尺度联合运行 | 否 | 否 | 是 | F-CACHE-COST | 是 | RUN-068 |
| RUN-069 | A | config/network_topology.json#/node_groups/uav/nodes/0/communication/uplink_bandwidth_hz | 接收节点通信 | 该节点上行带宽，Hz | 当前9RSU+3UAV快照；GA及所有后续运行 | 是 | 是 | 是 | F-BW | 是 | RUN-069 |
| RUN-070 | A | config/network_topology.json#/node_groups/uav/nodes/0/communication/uplink_noise_power_w | 接收节点通信 | 对应带宽内噪声总功率，W | 当前9RSU+3UAV快照；GA及所有后续运行 | 是 | 是 | 是 | F-NOISE | 是 | RUN-070 |
| RUN-071 | C | config/network_topology.json#/node_groups/uav/nodes/0/cache_update/reference_time_s | 缓存更新成本 | 该节点T_ca_ref，s；非任务参考时延 | 三时间尺度联合运行 | 否 | 否 | 是 | F-CACHE-COST | 是 | RUN-071 |
| RUN-072 | A | config/network_topology.json#/node_groups/uav/nodes/0/position/z_m | UAV固定几何 | 该UAV固定高度，m | 当前9RSU+3UAV快照；GA及所有后续运行 | 是 | 是 | 是 | F-GEOM | 是 | RUN-072 |
| RUN-073 | A | config/network_topology.json#/node_groups/uav/nodes/0/communication/max_3d_distance_m | UAV覆盖 | 最大三维通信距离，m | 当前9RSU+3UAV快照；GA及所有后续运行 | 是 | 是 | 是 | F-GEOM | 是 | RUN-073 |
| RUN-074 | C | config/network_topology.json#/node_groups/uav/nodes/0/energy/movement_j_per_meter | UAV移动成本 | 线性移动能耗系数，J/m | 三时间尺度联合运行 | 否 | 否 | 是 | F-ENERGY | 是 | RUN-074 |
| RUN-075 | C | config/network_topology.json#/node_groups/uav/nodes/0/energy/reference_energy_j | UAV移动成本 | 移动成本参考能量，J | 三时间尺度联合运行 | 否 | 否 | 是 | F-ENERGY | 是 | RUN-075 |
| RUN-076 | A | config/network_topology.json#/node_groups/uav/nodes/1/communication/uplink_bandwidth_hz | 接收节点通信 | 该节点上行带宽，Hz | 当前9RSU+3UAV快照；GA及所有后续运行 | 是 | 是 | 是 | F-BW | 是 | RUN-076 |
| RUN-077 | A | config/network_topology.json#/node_groups/uav/nodes/1/communication/uplink_noise_power_w | 接收节点通信 | 对应带宽内噪声总功率，W | 当前9RSU+3UAV快照；GA及所有后续运行 | 是 | 是 | 是 | F-NOISE | 是 | RUN-077 |
| RUN-078 | C | config/network_topology.json#/node_groups/uav/nodes/1/cache_update/reference_time_s | 缓存更新成本 | 该节点T_ca_ref，s；非任务参考时延 | 三时间尺度联合运行 | 否 | 否 | 是 | F-CACHE-COST | 是 | RUN-078 |
| RUN-079 | A | config/network_topology.json#/node_groups/uav/nodes/1/position/z_m | UAV固定几何 | 该UAV固定高度，m | 当前9RSU+3UAV快照；GA及所有后续运行 | 是 | 是 | 是 | F-GEOM | 是 | RUN-079 |
| RUN-080 | A | config/network_topology.json#/node_groups/uav/nodes/1/communication/max_3d_distance_m | UAV覆盖 | 最大三维通信距离，m | 当前9RSU+3UAV快照；GA及所有后续运行 | 是 | 是 | 是 | F-GEOM | 是 | RUN-080 |
| RUN-081 | C | config/network_topology.json#/node_groups/uav/nodes/1/energy/movement_j_per_meter | UAV移动成本 | 线性移动能耗系数，J/m | 三时间尺度联合运行 | 否 | 否 | 是 | F-ENERGY | 是 | RUN-081 |
| RUN-082 | C | config/network_topology.json#/node_groups/uav/nodes/1/energy/reference_energy_j | UAV移动成本 | 移动成本参考能量，J | 三时间尺度联合运行 | 否 | 否 | 是 | F-ENERGY | 是 | RUN-082 |
| RUN-083 | A | config/network_topology.json#/node_groups/uav/nodes/2/communication/uplink_bandwidth_hz | 接收节点通信 | 该节点上行带宽，Hz | 当前9RSU+3UAV快照；GA及所有后续运行 | 是 | 是 | 是 | F-BW | 是 | RUN-083 |
| RUN-084 | A | config/network_topology.json#/node_groups/uav/nodes/2/communication/uplink_noise_power_w | 接收节点通信 | 对应带宽内噪声总功率，W | 当前9RSU+3UAV快照；GA及所有后续运行 | 是 | 是 | 是 | F-NOISE | 是 | RUN-084 |
| RUN-085 | C | config/network_topology.json#/node_groups/uav/nodes/2/cache_update/reference_time_s | 缓存更新成本 | 该节点T_ca_ref，s；非任务参考时延 | 三时间尺度联合运行 | 否 | 否 | 是 | F-CACHE-COST | 是 | RUN-085 |
| RUN-086 | A | config/network_topology.json#/node_groups/uav/nodes/2/position/z_m | UAV固定几何 | 该UAV固定高度，m | 当前9RSU+3UAV快照；GA及所有后续运行 | 是 | 是 | 是 | F-GEOM | 是 | RUN-086 |
| RUN-087 | A | config/network_topology.json#/node_groups/uav/nodes/2/communication/max_3d_distance_m | UAV覆盖 | 最大三维通信距离，m | 当前9RSU+3UAV快照；GA及所有后续运行 | 是 | 是 | 是 | F-GEOM | 是 | RUN-087 |
| RUN-088 | C | config/network_topology.json#/node_groups/uav/nodes/2/energy/movement_j_per_meter | UAV移动成本 | 线性移动能耗系数，J/m | 三时间尺度联合运行 | 否 | 否 | 是 | F-ENERGY | 是 | RUN-088 |
| RUN-089 | C | config/network_topology.json#/node_groups/uav/nodes/2/energy/reference_energy_j | UAV移动成本 | 移动成本参考能量，J | 三时间尺度联合运行 | 否 | 否 | 是 | F-ENERGY | 是 | RUN-089 |
| RUN-090 | A | config/network_topology.json#/node_groups/cloud/nodes/0/communication/upload_rate_bit_per_s | Cloud通信 | 固定等效上传速率，bit/s | 当前9RSU+3UAV快照；GA及所有后续运行 | 是 | 是 | 是 | F-CLOUD | 是 | RUN-090 |
| RUN-091 | A | config/network_topology.json#/node_groups/cloud/nodes/0/compute/single_task_effective_cpu_cycle_per_s | Cloud计算 | 固定单任务有效频率，cycle/s | 当前9RSU+3UAV快照；GA及所有后续运行 | 是 | 是 | 是 | F-CLOUD | 是 | RUN-091 |
| RUN-092 | A | config/system_run_parameters.json#/communication/beta_L | 空地信道 | beta_L，按式(23)—(27)定义 | 当前9RSU+3UAV快照；GA及所有后续运行 | 是 | 是 | 是 | F-AIR | 是 | RUN-092 |
| RUN-093 | A | config/system_run_parameters.json#/communication/alpha_L | 空地信道 | alpha_L，按式(23)—(27)定义 | 当前9RSU+3UAV快照；GA及所有后续运行 | 是 | 是 | 是 | F-AIR | 是 | RUN-093 |
| RUN-094 | A | config/system_run_parameters.json#/communication/beta_N | 空地信道 | beta_N，按式(23)—(27)定义 | 当前9RSU+3UAV快照；GA及所有后续运行 | 是 | 是 | 是 | F-AIR | 是 | RUN-094 |
| RUN-095 | A | config/system_run_parameters.json#/communication/alpha_N | 空地信道 | alpha_N，按式(23)—(27)定义 | 当前9RSU+3UAV快照；GA及所有后续运行 | 是 | 是 | 是 | F-AIR | 是 | RUN-095 |
| RUN-096 | A | config/system_run_parameters.json#/communication/eta_1 | 空地信道 | eta_1，按式(23)—(27)定义 | 当前9RSU+3UAV快照；GA及所有后续运行 | 是 | 是 | 是 | F-AIR | 是 | RUN-096 |
| RUN-097 | A | config/system_run_parameters.json#/communication/eta_2 | 空地信道 | eta_2，按式(23)—(27)定义 | 当前9RSU+3UAV快照；GA及所有后续运行 | 是 | 是 | 是 | F-AIR | 是 | RUN-097 |
| RUN-098 | C | config/network_topology.json#/node_groups/uav/constraints/minimum_horizontal_separation_m | UAV运动安全约束 | 最小水平安全距离d_min，m | 三时间尺度联合运行 | 否 | 否 | 是 | F-SAFETY | 是 | RUN-041 |
| RUN-099 | C | config/cache_lstm_mappo_parameters.json#/training_feature_statistics_by_node | MAPPO特征统计 | 12个启用边缘节点的实际训练统计 | 三时间尺度联合运行 | 否 | 否 | 是 | F-STAT | 否：需真实制品 | RUN-099 |
| RUN-100 | C | config/cache_lstm_mappo_parameters.json#/cache_cost/backhaul_rate_bps | 缓存服务下载 | 固定等效服务下载速率R_back，bit/s | 三时间尺度联合运行 | 否 | 否 | 是 | F-DOWNLOAD | 是 | RUN-100 |
| RUN-101 | C | config/system_run_parameters.json#/execution/episodes_by_mode/run | 完整回合执行 | 显式非空完整回合列表 | 三时间尺度联合运行 | 否 | 否 | 是 | F-EPISODE | 是 | RUN-040 |
| RUN-102 | C | config/uav_control_parameters.json#/informer/weights_path | Informer制品 | 通过训练及metadata验证的正式权重路径 | 三时间尺度联合运行 | 否 | 否 | 是 | F-INFORMER | 是 | RUN-102 |
| RUN-103 | C | config/system_run_parameters.json#/policy/checkpoint_path | MAPPO制品 | 已训练正式策略checkpoint及匹配metadata | 三时间尺度联合运行 | 否 | 否 | 是 | F-POLICY | 否：需真实制品 | RUN-103 |

### 2.1 处理码：具体依据和修复动作

| 处理码 | 处理方式 |
| --- | --- |
| F-GA | 确认v2候选（推荐B但未批准）及主种子后，写入uav.forward_evaluation.ga_parameters；重复别名只修同一字段一次。 |
| F-REF | 选择统一/逐业务/逐任务策略，取得独立来源/校准及正映射；统一仅scalar适配，不填1秒、不用deadline；异构获依据后再扩展provider。 |
| F-BW | 已有DHMA RSU10MHz/UAV8MHz文献参考与项目20MHz候选，但没有正式采用结论；确认各接收节点Hz值，不取平均。 |
| F-NOISE | 确认接收机/场景依据；总噪声须与带宽一致。既有20MHz时10^-13W及固定PSD只是候选，不能直接填入。 |
| F-GEOM | 确认各UAV高度与三维覆盖；既有50m/190.525589m属文献范围选取/场景推导候选，非已批准硬件参数。 |
| F-CLOUD | 确认固定单任务有效CPU和等效上传速率；既有20GHz/500Mbps为项目假设候选，不增共享CPU、额外Cloud带宽或固定回传常数。 |
| F-AIR | 按模型2空地公式确认既有2.4GHz/状态损耗/LoS环境映射；具体候选和原论文页码见主报告第7节，不能当A1实测。 |
| F-NET | 明确配置节点独立LSTM/Actor及集中式Critic维度，保持既定网络/算法结构；缺维度造成的构造报文随字段修正消除。 |
| F-TRIGGER | 确认EMA系数及命中阈值，满足现有范围约束，不新增事件机制。 |
| F-UTILITY | 确认正α_H/α_T且和为1、非负两成本权重；不新增目标或负载奖励。 |
| F-MAPPO-SEED | 预声明独立MAPPO随机种子，不能自动复用GA或Informer种子。 |
| F-FORWARD | 确认前瞻需求场景数量及需求随机种子；该种子不等于GAParameters.random_seed。 |
| F-CONTROL | 确认负载不均衡阈值与正协调轮数，保持现有UAV搜索和触发定义。 |
| F-STAT | 按已有训练协议生成真实MAPPO特征统计、精确节点ID映射和指纹，并据实冻结；不能复制Informer XY统计或仅把frozen改true。 |
| F-EPISODE | 按已独立划分的数据窗口明确完整回合split_id及种子计划；不把截断回合作自然终止。 |
| F-SAFETY | 补有依据的最小水平安全距离并验证模型路径；10/20/30m仅旧实验候选，不是实际安全认证。 |
| F-CACHE-COST | 独立确认各边缘节点T_ca_ref秒数；不与任务Tref或T0混用。 |
| F-ENERGY | 取得适用于模型线性J/m能耗的系数与独立参考J，不能移植旋翼复杂功率模型替换现模型。 |
| F-DOWNLOAD | 确认固定等效服务下载速率；DHMA相邻RSU链路不直接等于服务仓库下载，0.1/0.5/1Gbps是旧假设候选。 |
| F-INFORMER | 先完成样本选择偏差确认和获授权训练，得到trained=true、统计/结构兼容并核验指纹的权重；不使用随机权重或真实未来替代。 |
| F-POLICY | 按已确认训练条件获授权训练并导出兼容的正式MAPPO策略，当前不启动训练、不造checkpoint。 |

### 2.2 已直接修正与不应擅填的内容

本轮已经完成：offloading_ga.GAParameters.issues删除额外elite_count>=2限制，恢复模型p28的1≤N_e<P；旧候选JSON约束说明同步。候选2/4/6不变。因正式GA对象仍null，该修正不减少当前103条缺参诊断。

10个GA字段出现两遍：RUN-013…022为配置构造缺项，RUN-023…032为GAParameters.issues别名。一次填充可同时解决同一字段的两条报文。RUN-003/006/011是构造失败派生报文；RUN-098对应041的d_min，RUN-101对应040的回合列表。

同一类型节点的B/噪声等仍是逐节点字段；即便将来选择统一基准，也要明确每个节点映射，不能现在按重复诊断删除。当前没有发现可以直接把某份已批准数据转抄进去的漏传参数。历史内存候选不是已批准值。

## 3. 103条原始报文（完整保留顺序）

| 报告引用号（非原生ID） | 原始诊断字符串 |
| --- | --- |
| RUN-001 | cache.network.lstm_hidden_size: missing/null |
| RUN-002 | cache.network.critic_hidden_size: missing/null |
| RUN-003 | cache.network: lstm_hidden_size must be an explicitly configured positive integer |
| RUN-004 | cache.trigger.ema_delta: missing/null |
| RUN-005 | cache.trigger.hit_threshold: missing/null |
| RUN-006 | cache.trigger: Need delta in [0,1) and H_th in [0,1] |
| RUN-007 | cache.utility.alpha_hit: missing/null |
| RUN-008 | cache.utility.alpha_delay: missing/null |
| RUN-009 | cache.utility.beta_cache: missing/null |
| RUN-010 | cache.utility.beta_movement: missing/null |
| RUN-011 | cache.utility: Utility weights must satisfy Model 2 (37) |
| RUN-012 | cache.torch_random_seed: explicit integer required |
| RUN-013 | uav.forward_evaluation.ga_parameters.population_size: missing/null |
| RUN-014 | uav.forward_evaluation.ga_parameters.max_generations: missing/null |
| RUN-015 | uav.forward_evaluation.ga_parameters.crossover_probability: missing/null |
| RUN-016 | uav.forward_evaluation.ga_parameters.random_mutation_probability: missing/null |
| RUN-017 | uav.forward_evaluation.ga_parameters.directed_mutation_probability: missing/null |
| RUN-018 | uav.forward_evaluation.ga_parameters.elite_count: missing/null |
| RUN-019 | uav.forward_evaluation.ga_parameters.directed_candidate_budget: missing/null |
| RUN-020 | uav.forward_evaluation.ga_parameters.directed_gene_budget: missing/null |
| RUN-021 | uav.forward_evaluation.ga_parameters.no_improvement_generations: missing/null |
| RUN-022 | uav.forward_evaluation.ga_parameters.random_seed: missing/null |
| RUN-023 | GAParameters.population_size |
| RUN-024 | GAParameters.max_generations |
| RUN-025 | GAParameters.crossover_probability |
| RUN-026 | GAParameters.random_mutation_probability |
| RUN-027 | GAParameters.directed_mutation_probability |
| RUN-028 | GAParameters.elite_count |
| RUN-029 | GAParameters.directed_candidate_budget |
| RUN-030 | GAParameters.directed_gene_budget |
| RUN-031 | GAParameters.no_improvement_generations |
| RUN-032 | GAParameters.random_seed |
| RUN-033 | uav.forward_evaluation.reference_time_s: missing/null |
| RUN-034 | uav.forward_evaluation.scenario_count: explicit valid integer required |
| RUN-035 | uav.forward_evaluation.random_seed: explicit valid integer required |
| RUN-036 | uav.control.load_imbalance_threshold: missing/null |
| RUN-037 | uav.control.coordination_rounds: positive integer required |
| RUN-038 | system.data.feature_statistics_id: explicit nonempty string required |
| RUN-039 | system.data.feature_statistics_frozen: must be true |
| RUN-040 | system.execution.episodes_by_mode.run: missing/null |
| RUN-041 | topology.node_groups.uav.constraints.minimum_horizontal_separation_m: missing/null |
| RUN-042 | topology.node_groups.rsu.nodes[0].communication.uplink_bandwidth_hz: missing/null |
| RUN-043 | topology.node_groups.rsu.nodes[0].communication.uplink_noise_power_w: missing/null |
| RUN-044 | topology.node_groups.rsu.nodes[0].cache_update.reference_time_s: missing/null |
| RUN-045 | topology.node_groups.rsu.nodes[1].communication.uplink_bandwidth_hz: missing/null |
| RUN-046 | topology.node_groups.rsu.nodes[1].communication.uplink_noise_power_w: missing/null |
| RUN-047 | topology.node_groups.rsu.nodes[1].cache_update.reference_time_s: missing/null |
| RUN-048 | topology.node_groups.rsu.nodes[2].communication.uplink_bandwidth_hz: missing/null |
| RUN-049 | topology.node_groups.rsu.nodes[2].communication.uplink_noise_power_w: missing/null |
| RUN-050 | topology.node_groups.rsu.nodes[2].cache_update.reference_time_s: missing/null |
| RUN-051 | topology.node_groups.rsu.nodes[3].communication.uplink_bandwidth_hz: missing/null |
| RUN-052 | topology.node_groups.rsu.nodes[3].communication.uplink_noise_power_w: missing/null |
| RUN-053 | topology.node_groups.rsu.nodes[3].cache_update.reference_time_s: missing/null |
| RUN-054 | topology.node_groups.rsu.nodes[4].communication.uplink_bandwidth_hz: missing/null |
| RUN-055 | topology.node_groups.rsu.nodes[4].communication.uplink_noise_power_w: missing/null |
| RUN-056 | topology.node_groups.rsu.nodes[4].cache_update.reference_time_s: missing/null |
| RUN-057 | topology.node_groups.rsu.nodes[5].communication.uplink_bandwidth_hz: missing/null |
| RUN-058 | topology.node_groups.rsu.nodes[5].communication.uplink_noise_power_w: missing/null |
| RUN-059 | topology.node_groups.rsu.nodes[5].cache_update.reference_time_s: missing/null |
| RUN-060 | topology.node_groups.rsu.nodes[6].communication.uplink_bandwidth_hz: missing/null |
| RUN-061 | topology.node_groups.rsu.nodes[6].communication.uplink_noise_power_w: missing/null |
| RUN-062 | topology.node_groups.rsu.nodes[6].cache_update.reference_time_s: missing/null |
| RUN-063 | topology.node_groups.rsu.nodes[7].communication.uplink_bandwidth_hz: missing/null |
| RUN-064 | topology.node_groups.rsu.nodes[7].communication.uplink_noise_power_w: missing/null |
| RUN-065 | topology.node_groups.rsu.nodes[7].cache_update.reference_time_s: missing/null |
| RUN-066 | topology.node_groups.rsu.nodes[8].communication.uplink_bandwidth_hz: missing/null |
| RUN-067 | topology.node_groups.rsu.nodes[8].communication.uplink_noise_power_w: missing/null |
| RUN-068 | topology.node_groups.rsu.nodes[8].cache_update.reference_time_s: missing/null |
| RUN-069 | topology.node_groups.uav.nodes[0].communication.uplink_bandwidth_hz: missing/null |
| RUN-070 | topology.node_groups.uav.nodes[0].communication.uplink_noise_power_w: missing/null |
| RUN-071 | topology.node_groups.uav.nodes[0].cache_update.reference_time_s: missing/null |
| RUN-072 | topology.node_groups.uav.nodes[0].position.z_m: missing/null |
| RUN-073 | topology.node_groups.uav.nodes[0].communication.max_3d_distance_m: missing/null |
| RUN-074 | topology.node_groups.uav.nodes[0].energy.movement_j_per_meter: missing/null |
| RUN-075 | topology.node_groups.uav.nodes[0].energy.reference_energy_j: missing/null |
| RUN-076 | topology.node_groups.uav.nodes[1].communication.uplink_bandwidth_hz: missing/null |
| RUN-077 | topology.node_groups.uav.nodes[1].communication.uplink_noise_power_w: missing/null |
| RUN-078 | topology.node_groups.uav.nodes[1].cache_update.reference_time_s: missing/null |
| RUN-079 | topology.node_groups.uav.nodes[1].position.z_m: missing/null |
| RUN-080 | topology.node_groups.uav.nodes[1].communication.max_3d_distance_m: missing/null |
| RUN-081 | topology.node_groups.uav.nodes[1].energy.movement_j_per_meter: missing/null |
| RUN-082 | topology.node_groups.uav.nodes[1].energy.reference_energy_j: missing/null |
| RUN-083 | topology.node_groups.uav.nodes[2].communication.uplink_bandwidth_hz: missing/null |
| RUN-084 | topology.node_groups.uav.nodes[2].communication.uplink_noise_power_w: missing/null |
| RUN-085 | topology.node_groups.uav.nodes[2].cache_update.reference_time_s: missing/null |
| RUN-086 | topology.node_groups.uav.nodes[2].position.z_m: missing/null |
| RUN-087 | topology.node_groups.uav.nodes[2].communication.max_3d_distance_m: missing/null |
| RUN-088 | topology.node_groups.uav.nodes[2].energy.movement_j_per_meter: missing/null |
| RUN-089 | topology.node_groups.uav.nodes[2].energy.reference_energy_j: missing/null |
| RUN-090 | topology.node_groups.cloud.nodes[0].communication.upload_rate_bit_per_s: missing/null |
| RUN-091 | topology.node_groups.cloud.nodes[0].compute.single_task_effective_cpu_cycle_per_s: missing/null |
| RUN-092 | system.communication.beta_L |
| RUN-093 | system.communication.alpha_L |
| RUN-094 | system.communication.beta_N |
| RUN-095 | system.communication.alpha_N |
| RUN-096 | system.communication.eta_1 |
| RUN-097 | system.communication.eta_2 |
| RUN-098 | uav.motion: d_min is missing or invalid |
| RUN-099 | cache.training_feature_statistics_by_node: exact node IDs required |
| RUN-100 | cache.cache_cost.backhaul_rate_bps: missing/null |
| RUN-101 | system.execution.episodes_by_mode.run: nonempty episode list required |
| RUN-102 | uav.informer.weights_path: Missing explicit file/directory path |
| RUN-103 | system.policy.checkpoint_path: Missing explicit file/directory path |

## 4. B类补充实验阻塞项（不计入103）

| 报告补充号 | 实际缺项 | 影响范围 | 阻止独立GA | 阻止原360槽配对 | 阻止完整系统技术启动 | 处理方式/是否需决策 |
| --- | --- | --- | --- | --- | --- | --- |
| B-DATA-01 | 完整原9951 Task明细及可验证原内容SHA的文件未找到 | 原批次复现和服务标签/属性核验 | 否；另有真实单快照可独立求解 | 是 | 否；它不是完整系统必需的唯一批次 | 原运行持有者提供实际文件，核对规范内容摘要、9951/360及十类计数。需确认保存位置/是否丢失，不重生成冒充 |
| B-SNAPSHOT-02 | 原实验逐槽合法节点标签、实际缓存/几何/通信/参考策略及版本未完整序列化 | 原任务资格、逐槽N_d/Ω、同条件评价 | 否；新单快照须自行完整 | 是 | 否；可使用另行获授权真实输入 | 与B-DATA-01关联，取得原快照及元数据，先验证再统计；仅已有c(0)机制不能证明原逐槽记录 |
| B-PAIR-03 | 原批次配对manifest、原快照身份与参数冻结/种子/输出协议未完整保全 | 对照方法使用同一数据及可审计结果 | 否 | 是 | 否 | 研究者确认配对协议，记录任务/快照/参数/代码指纹；若旧批次不可恢复，新实验必须新ID另行授权 |

这些不是三个可独立凭空补齐的数字；其依赖为原Task→可核验快照/域→配对协议与结果。原任务摘要d62baab707d6e730247877ff1775cd8ecb4badb5d5ade99ce2acdd04ffdd1333本轮未验证。没有从Informer或总体直方图补造缺项，没有重跑TaskGenerator。

## 5. D类警告与非必需字段

原生警告W-001（同样为报告编号，无原生ID）：

> Source dataset remains development_candidate (formal_10h_ready_in_source_config=false); usage declaration does not constitute formal traffic acceptance

该项不阻止已声明开发用途的技术启动，不表示可把数据升格为正式验收结果。正式实验用途和交通验收需单独确认，本轮不更改标签。

节点storage.total_capacity_bit和边缘communication.node_transmit_power_w的未知值不是此服务缓存预算/车辆上行模型必需项；没有为减少null数量填值。Cloud只需固定单任务有效CPU与固定上传速率，不额外引入共享CPU、Cloud无线噪声或常数回传时延。

## 6. 按运行目标处理的顺序

1. 独立GA：先确认10参数及主种子、参考策略/正映射、B与噪声、空地系数、高度/范围、Cloud W/R，再准备可复现当前真实任务/缓存/位置及完整合法域。边缘CPU、缓存大小/c(0)、地面系数和车辆功率已有值，不重复填参数。
2. 原360槽配对：在独立GA条件外，找回并校验B类原制品；不能找回则原配对仍阻塞，不能用新抽样冒充旧批次。
3. 联合系统：另外处理C类事件/效用/成本/安全/前瞻参数、MAPPO统计与正式策略、Informer正式制品及完整回合；这些不应阻塞第一步的独立研究。
4. 后续模式再次validate并审查真实制品，不以错误条数归零替代数学/物理及数据资格核验。

本轮无搜索、训练、原任务再生或正式校准。三份交付形成后停止，保留需要研究者确认的门禁。
