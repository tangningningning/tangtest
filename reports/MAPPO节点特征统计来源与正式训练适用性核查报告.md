# MAPPO 节点特征统计来源与正式训练适用性核查报告

当前训练继续使用 `results/model2/A1_10h/calibration/training_feature_statistics_10_8_v4.json`。通过项目现有 `cache-statistics` 入口，使用当前有效正式校准完整回放 `train_6h`，输出与正式统计文件逐字节一致。480 项数值最大绝对差为 0，配置无需改动。校准和统计均满足正式训练数据准入，算法选择的研究结论见配套 UAV 报告。 [正式统计](../results/model2/A1_10h/calibration/training_feature_statistics_10_8_v4.json) · [校准核查](正式校准制品版本关系与SHA256专项核查报告.md)

| 身份 | 核实结果 |
|---|---|
| 统计 ID | `8d2458cbb26888e133256a8acf9fb824293d038aec3fa7f4aa382f9932c6f724` |
| 原文件及复算 SHA256 | `dce174fccdf39d2bf70d035b073fbf64bf62e12c07d9c7e825b473b1092dcf67` |
| 数据集 | `A1_10h_development_candidate_82002f2542ad` |
| 划分 SHA256 | `aceb79151f8336e6471a0d46015ade60b6f6974cb111db156c5fafc382735797` |
| 车辆轨迹 SHA256 | `82002f2542ad72cfaaf47d0de41f6bf590cdbd4329fcdad7c74229ead49a8e65` |
| 车辆数文件 SHA256 | `48be549d15cca7f5fbc34055f442000dfef4477e3667598a69df6d8c0a055aac` |
| 采集协议 | `fixed_initial_topology`，统计任务种子 `3403151411569678705` |
| 正式拓扑 ID | `af02d0bbeb9e7579b095a51113ac3c3f7d009cd71b0a02ad9cd6f7af09cc4442` |
| 现行校准 | v4 正式发布清单 `e96f71ca5e7d728523f82a19fd245b8d53df3b988a0bf68f732141ad5614558c`，`system_vehicle_weighted_s` 10 项参考值逐项相同 |

## 样本与数值

统计只读取 `train_6h` 的 601–22200 s。冻结划分、统计采集窗口和逐秒车辆计数的 21,600 个连续时隙一致，窗口内共 592,054 条车·槽记录。每个时隙对每辆活动车验证恰好一个有效上报任务，节点集合必须一致。采集器只遍历一次此连续窗，DEV、CALIBRATION 与 EVALUATE 位于后续互不重叠的独立时间段。592,054 是车辆任务总数，单个任务可同时上报多个可达节点。 [冻结划分](../data/model2_preparation/A1_10h_stage6/split_manifest.json) · [采集入口](../preparation/prepare_run_inputs.py) · [实际特征](../training/cache_lstm_mappo.py)

同一服务的节点上传代价先对有资格的当槽车辆求 `data_bits / (potential_solo_rate × service_reference_time)` 的平均，再跨槽统计。缺该服务上报的槽跳过该上传列，在线缺失时填总体均值，标准化后为 0。CPU 列累加对应服务上报的周期数，每节点每服务都有 21,600 槽观测，无上报时贡献 0。统计用流式总体均值和总体标准差，方差分母为有效观测数，零方差的存储尺度为 1。 [统计实现](../preparation/prepare_run_inputs.py) · [特征实现](../training/cache_lstm_mappo.py)

| 存储列 | 数量 | 最小 | 最大 |
|---|---:|---:|---:|
| `upload_mean` | 120 | 0.048711240590 | 0.208214605467 |
| `upload_scale` | 120 | 0.000296323913 | 0.080140487928 |
| `cycles_mean` | 120 | 58,803,200 | 23,628,800,000 |
| `cycles_scale` | 120 | 104,211,154.210 | 10,263,237,633.418 |

全部 480 项为有限正值，无 NaN、Inf、零尺度或尺度替代值 1。各上传列均有观测且方差为正。CPU 统计以周期为单位，峰值列通过同一采集器精确复现。精确复算及运算规则支持复用，未设置新的离群阈值。 [正式统计](../results/model2/A1_10h/calibration/training_feature_statistics_10_8_v4.json)

对生产采集器的上报记录另外逐列计数，120 个上传统计列各有 5,890–21,547 个有效时隙。每个列名对应服务 ID。各单元格统计对应节点和服务至少有一次合格上报的时隙数。

| 节点 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| RSU:R00 | 18951 | 14830 | 12407 | 10757 | 9302 | 8319 | 7683 | 6973 | 6498 | 5911 |
| RSU:R01 | 21216 | 19593 | 17842 | 16274 | 14954 | 13700 | 12820 | 11997 | 11222 | 10656 |
| RSU:R02 | 18837 | 14778 | 12429 | 10645 | 9313 | 8369 | 7644 | 6862 | 6386 | 6039 |
| RSU:R10 | 21236 | 19536 | 17776 | 16143 | 14822 | 13657 | 12666 | 11900 | 11118 | 10429 |
| RSU:R11 | 21547 | 20992 | 19960 | 18828 | 17851 | 16766 | 15920 | 14997 | 14192 | 13699 |
| RSU:R12 | 21209 | 19557 | 17725 | 16070 | 14801 | 13619 | 12669 | 11868 | 11042 | 10589 |
| RSU:R20 | 18810 | 14828 | 12395 | 10468 | 9269 | 8278 | 7521 | 6886 | 6399 | 5890 |
| RSU:R21 | 21233 | 19584 | 17790 | 16131 | 14892 | 13684 | 12816 | 11927 | 11193 | 10640 |
| RSU:R22 | 18698 | 14951 | 12395 | 10473 | 9303 | 8325 | 7569 | 6959 | 6391 | 6125 |
| UAV:U0 | 20528 | 17637 | 15437 | 13655 | 12260 | 11099 | 10178 | 9468 | 8800 | 8160 |
| UAV:U1 | 20439 | 17617 | 15412 | 13717 | 12287 | 11046 | 10261 | 9413 | 8672 | 8290 |
| UAV:U2 | 20566 | 18140 | 15873 | 14148 | 12883 | 11625 | 10764 | 9985 | 9355 | 8888 |

## 特征顺序和节点映射

节点按拓扑索引 `RSU:R00, RSU:R01, RSU:R02, RSU:R10, RSU:R11, RSU:R12, RSU:R20, RSU:R21, RSU:R22, UAV:U0, UAV:U1, UAV:U2`。统计通过节点 ID 绑定，不依赖 JSON 对象遍历顺序。每列的 10 个分量均按服务 `1…10` 排序。下表维度从 1 开始。 [特征与网络](../training/cache_lstm_mappo.py) · [拓扑](../network/network_topology.py)

| 网络 | 维度 | 实际输入及顺序 |
|---|---:|---|
| Actor | 1–10 | 节点本地服务实例量 |
| Actor | 11–20 | 节点按服务上报任务数 ÷ 全槽活动车辆数 |
| Actor | 21–30 | 按服务标准化的节点上传代价 |
| Actor | 31–40 | 按服务标准化的节点上报总 CPU 周期 |
| Actor | 41–42 | 节点上报车辆相对节点的平均归一化 `(x, y)` 偏移 |
| Actor | 43–45 | 节点归一化 `(x, y)` 坐标及上槽负载 |
| Critic | 1–132 | 12 个节点各 11 项，服务 1–10 实例量及上槽负载 |
| Critic | 133–486 | 车辆 ID 字符串顺序，最多 59 个 6 维块 `[存在位, x, y, 服务号, 上传比特, CPU周期]`，尾部零填充 |
| Critic | 487–498 | `U0,U1,U2` 各 4 项，当前实际 `(x, y)` 与上槽实际 `(v_x, v_y)` |
| Critic | 499 | 上槽命中率 EMA |

Critic 直接拼接全局状态。这份节点统计只进入 Actor 的 21–40 维。训练、验证与推理复用提取函数。 [特征与网络](../training/cache_lstm_mappo.py) · [回合初始化](../experiments/system.py)

## 源码与校准来源

历史候选 `candidate_10_8_cache_statistics.json` 记录基线 `33d91a62f9b780cebf385384d6a7469850c6c070` 及旧候选原始 SHA256 `786c2d2a297bb4966ac8f2a46c8cd6789fa1b7c6d5bf922e90ae3d3aa3f9487b`，该摘要确实存在于归档的旧候选文件。历史候选和正式统计的 `statistics_by_node`、`provenance` 完全一致，正式统计沿用既有两字段运行格式。当前复算使用已发布的 v4 参考值、同一冻结 TRAIN、10/8 MHz 和同一拓扑。复算结果文件和正式统计字节相同，为当前源码与当前生效校准补齐了可复核依据。 [历史统计候选](../results/model2/A1_10h/calibration/candidate_10_8_cache_statistics.json) · [历史校准候选归档](../results/model2/A1_10h/calibration/candidate_10_8_calibration_manifest_superseded_20261208.json)

| 当前复算相关源码 | SHA256 |
|---|---|
| `preparation/prepare_run_inputs.py` | `0f149fc38d7e4956851c8e9ee1c5e62fd3480905009c3ccc594e551274220705` |
| `training/cache_lstm_mappo.py` | `71335514a8c3ffee33ec18e74892e162c144464b5fc1930f3ec2bb394bab612c` |
| `simulation/simulation_environment.py` | `741e53602096c68b64cf3f3ecd9f82c2fd40d1ed2f45b70a5ecc89bb289346fe` |
| `simulation/task_generation.py` | `8a7d4aab69d31219418b5bb41dc87ab6dad6c65d694aa0c2edd84309adc6843a` |
| `network/communication_model.py` | `fc9a11735a44b48b83be70a6c5d92618bdd0dcfb828fd1e4149e099c8bea959f` |
| `network/network_topology.py` | `082342566ff16d13c8dfc8bd690872b84ed0766b9548571c02ffcc34b3d69d2b` |
| `core/project_configuration.py` | `d6282951750c0b32a98dc2e4a3ded45238d22f31ebec8455b78d4d0c414d7284` |

当前实现自动比较统计内容、数据与拓扑身份、训练窗口、城市传播指纹、噪声谱密度、频谱效率上限和服务参考值。本次离线复算额外以当前配置的实际通信模型重新计算统计。将来若变更会影响独占上传代价的物理条件，应以同样途径复核。 [训练准入](../core/system_configuration.py)
