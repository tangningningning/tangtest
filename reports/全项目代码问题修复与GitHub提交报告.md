# 全项目代码问题修复与 GitHub 提交报告

已修复并推送到 GitHub 的 `main`。提交为 `d4880c93d87f4a3c0867d8fe05be1a21a42eca89`，远程分支完整哈希与本地一致。采用普通快进推送。开始时无本项目活动训练、无已暂存修改。已有未跟踪配置、报告和运行目录保留在本地。本报告在验证远程版本后生成。

## 实际发现和修复

| 检查项 | 代码证据与处理 |
| --- | --- |
| 配置入口 | [系统配置](../core/system_configuration.py#L351) 按运行模式选择默认配置。正式训练默认读取 `project_config.final_candidate.json`，显式 `--config` 继续优先。离线及其他模式的原默认入口保留。修改 `core/project_configuration.py`、`core/system_configuration.py`、`simulation_runner.py` 和 `README.md`。 |
| RSU 覆盖 | [拓扑加载](../network/network_topology.py#L108) 原先读取 JSON 后拒绝非 300 m 并重新写入常量。现直接使用校验后的配置值。`simulation/simulation_environment.py` 删除无引用的半径常量。可达性统一进入上报关联、服务资格与卸载合法域。正式配置中的九个 RSU 仍为 300 m。 |
| 候选与提交约束 | [轨迹检查](../uav/uav_mobility_controller.py#L52) 的区间最小间距原来只由双机候选筛选额外检查，实际提交只验端点。现由单机、双机、旧目标和实际[位置提交](../simulation/simulation_environment.py#L1021)共享同一航段安全距离判断。速度、建筑净空、区域边界、移动能耗和参数沿用原值。原实现可通过的相交航段现在会被拒绝。 |
| 上界与精评复用 | [自适应求解](../uav/uav_candidate_screening.py#L183) 优先复用已完成的精评结果并核查上界矛盾。旧目标与原位重合时直接复用基线。保留有效上界剪枝、NaN 和矛盾回退、严格正增益采纳，以及多方向、三档距离和代表性双机搜索。未改变生成范围、提前停止容差或求解预算。 |
| 求解器标识 | 两份跟踪的项目 JSON 仅将 `solver_mode` 和 `joint_trial_solver_mode` 改名为 `adaptive_greedy_kkt`。配置加载保留历史字符串读取兼容，日志和训练记录使用新名称。`full_ga` 保留作独立比较，带 UAV 的正式训练要求自适应求解器。 |
| 检查点 | [配置快照](../simulation_runner.py#L638) 原先漏掉实际参与计算的 `optimization/cloud_kkt.py`。现纳入 28 个关键源码指纹。已有检查点会按照原规则比较完整代码、配置、输入、训练计划和网络状态，检查点格式保持原样。 |
| SUMO 输入 | [A1 生成入口](../data/sumo/scenario_A_3x3/traffic/A1_10h/scripts/generate_A1_10h.py#L170) 动态加载 Git 忽略的 `A1_stable` 需求脚本。新增 `--a1-stable-dir` 和只读 `--check-inputs`。统一核对源脚本、配置、OD 与路线预览、诊断记录、场景网络，并验证来源网络一致。沿用防覆盖和 SUMO 版本核验。 |

## 已核实的模型语义与待确认项

- **MAPPO 状态。** [Actor 和 Critic 特征](../training/cache_lstm_mappo.py#L150) 与冻结网络宽度相符。Actor 的 45 维包含自身缓存、逐服务请求比例、归一化上传代价及 CPU 需求、空间量和上一槽负载。空间量按区域长度缩放，代价和 CPU 使用固定训练划分统计。Critic 的 499 维包含各节点缓存及上一槽负载、带掩码的当前车辆位置和任务、UAV 位置及上一运动速度、上一槽命中率 EMA。任务量和计算量在 Critic 中仍采用 bit 与 cycle。原模型式（47）的状态没有供应缺口 EMA 或缓存触发标志，两项继续供触发判定使用。若需要加入两项或标准化 Critic 原量纲，须先批准状态定义、训练统计与旧模型兼容方案。
- **区域需求。** [区域需求构造](../simulation/rsu_service_popularity.py#L293) 实际由环境在读取当前槽时调用，未传未来 RSU 关联权重，因此诊断输出 `missing_weights`，数值字段缺省。正式移动搜索使用 Informer 的预测车辆坐标与区域需求中心生成候选，用当前缓存和共同预测任务做收益评价。窗口加权指标没有接入目标，也没有以零权重冒充有效数据。若后续将其作为优化输入，需批准权重构造与因果约束。
- **协同顺序。** [缓存触发](../training/cache_mappo_training.py#L124) 读取上一槽命中和服务缺口 EMA，并遵守现有边沿规则。随后 [run_joint_slot](../uav/uav_mobility_controller.py#L261) 以有效缓存做 UAV 事件判断及前瞻，再以当前实际位置做 GA-B/KKT，结算后才提交下一槽位置。候选效用比较以当前有效缓存为固定输入，实际缓存成本只在实际效用结算。保留 `coordination_values` 作为比较工具，正式链继续使用顺序决策。联合收益决策若启用须单独批准。
- **数学文档范围。** [模型2](../模型2.pdf) 式（47）及第四章提供状态和时序依据。该 PDF 基线文字描述单坐标搜索，本次按已明确要求保留当前工程中的代表性双机扩展和原双机航段校验，并将该校验统一用于实际飞行。PDF 未编辑。若作为正式论文算法发布，需同步相应章节。
- **兼容性。** 旧短训配置的历史模式名仍然可解析。旧检查点缺少新增 Cloud 源码签名或带有旧配置指纹，严格恢复会拒绝直接混用。任何历史迁移仍需已有的显式兼容性流程。
- **数据范围。** A1 源数据仍有原 `formal_10h_ready_in_source_config=false` 警告。干净 Git 检出需由实验人员提供被忽略的 A1 来源包、正式轨迹及 Informer 权重。未运行 SUMO，也未声称重新核验或重新生成轨迹。

## 主线与冗余清单

- **A，正式主线。** `simulation_runner.py`、`core/` 配置与初始化、`simulation/` 的环境与任务、`training/` 的策略及调度、`network/` 和 `optimization/` 的资源链、`uav/` 的移动与前瞻、`informer/informer_predictor.py`。数据与检查点路径保持原有目录。
- **B，必要离线工具。** `preparation/` 的制品构造和核验、`informer/` 的训练与样本工具、`tools/plot_training_results.py`、场景建网与 A1 生成入口。保留动态加载的 `A1_stable` 原始需求脚本和已有报告。
- **C，移除的旧实现。** 没有删除独立 Python 文件。删除仅有历史文档引用且在当前源码、配置及 CLI 中无调用的 `select_top_k`、`select_greedy_top3`、固定预算筛选和只服务于这些入口的旧代理打分。完整 GA 前瞻仍可离线对照。固定 Top-K 的历史实现可在父提交 `76fcf18` 复现。

## 验证与交付

- Conda `adaptive_cache_mec` 下，训练入口帮助、默认/显式配置参数及 32 回合预检通过。验证环境只读取 TRAIN 和 DEV 各首槽，Actor 45 维与 Critic 499 维前向均为有限数。
- 验证正式 300 m，并用内存 250 m 配置证明 275 m 处的覆盖判定随配置变化。该试算未写正式 JSON。
- 两个端点均安全的单机/双机交叉航段在预测和实际提交均被拒绝。安全算例提交坐标与 5 m 位移、10 J 能耗一致。缓存精评值与上界矛盾、NaN 及接近阈值的正收益定向验证通过。
- A1 本地输入检查通过；模拟缺失来源包时给出所需路径并返回失败状态。通过关键模块导入、AST 和 Git 暂存差异检查。检查范围中无 `cankao/` 运行依赖。
- 正式配置新 SHA256 为 `800df277d37412e78b7b1486db6d7117bba684912f4fc3086e24768f17b5359e`。逐字段比较确认仅两个求解器标识变更，校准基准指纹一致。提交只包含本次 12 个文件，冻结轨迹、计划、权重、结果和本地用户文件未纳入。未启动任何新训练、SUMO 或大规模搜索。
