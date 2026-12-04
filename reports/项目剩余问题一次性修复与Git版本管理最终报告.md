# 项目剩余问题一次性修复与 Git 版本管理最终报告

核验日期为 2026 年 12 月 4 日。使用 Conda 环境 `adaptive_cache_mec`，正式配置为 [config/project_config.json](../config/project_config.json)，数学依据为项目根目录 2026 年 12 月 2 日版 [模型2.pdf](../模型2.pdf)。本报告依据[上轮最终验收报告](./全项目正式运行前一次性收尾与最终验收报告.md)只推进未完成的工作。

Cloud 修订及真实冻结任务定向回归、Informer 独立集评价、RSU 开发集诊断和 A1 全段质量核验已交付。正式校准、GA-B、MAPPO 训练和三时间尺度联合运行仍受审批或制品门禁约束，均未启动。未重新生成 A1 或冻结任务，未重新训练 Informer。正式配置的修改仅限已批准的两项 Cloud 容量。

## 1. Cloud 数学修订、KKT 与数值验证

**状态：已实现并通过数值验证。** 定向验证使用冻结任务的真实 bit 和 cycle。正参考秒数由回归调用单独传入，只用于验证算法和数据绑定，正式配置中的 10 项参考时延仍为空。

| 位置 | 修订后的规定 |
|---|---|
| 第 6 页式（15）、（16） | 同槽有可通信、缓存命中且具备执行能力的边缘节点时，合法域为这些边缘节点。无合法边缘节点时域为单元素 Cloud。未判定的边缘覆盖会阻止该域正式就绪。CPU 竞争不改变资格。 |
| 第 6 页式（21） | 令 C(t) 为 z(v,c,t)=1 的任务集合。每个 v∈C(t) 使用正 CPU 份额 W(v,c,t)，CPU 总分配 ≤ 20,000,000,000 cycle/s，计算时延为 L(v,t)/W(v,c,t)。 |
| 第 8 页式（31） | 独立 V2C 上行对 v∈C(t) 分配正速率 R(v,c,t)，总分配 ≤ 20,000,000 bit/s。上传时延为 D(v,t)/R(v,c,t)。 |
| 第 8 页式（32） | Cloud 任务的完成时延为上传秒数加其后的计算秒数。 |
| 第 9 页式（35）、（36） | 使用同一服务编号 f(v) 的参考秒数 τ[f(v)]，用原时隙平均权重和系统效用权重。 |

Cloud 链路直接连接车辆与 Cloud，独立于边缘同节点干扰。计算只使用表中两项时延；无 B_i、17 倍系数、边缘回传、Cloud SINR、附加传播或处理、排队及结果下行。保持已有静态同槽结算、截止期字段及跨槽语义。仓库内检出的可编辑 Word 文件为 11 月 27 日候选稿，缺少能与 12 月 2 日 PDF 核实一致的源文件。以本节记录式（21）、（31）的修订，原 PDF 的 SHA256 仍为 d26db3bc0c5a9aa914cad492872f4898caac6f1c99213ee7bed0da7260c6dd66。

固定快照的缓存与上一运动区间成本固定。令 aᵥ=Dᵥ/τ[f(v)]，bᵥ=Lᵥ/τ[f(v)]。式（35）中 Cloud 的贡献正比于 Σ(aᵥ/Rᵥ+bᵥ/Wᵥ)，式（36）的同槽正延迟权重是公共因子。两个预算各自独立，因此目标分解。单池的目标 Σ xᵥ/yᵥ 在正域内的 Hessian 是对角阵且元素为 2xᵥ/yᵥ³>0。预算为线性约束，非空时存在严格可行点，目标在任一份额趋于零时发散，且每项随份额严格递减。KKT 因而充分，最优点唯一并用尽预算。平稳性 xᵥ/yᵥ²=λ 给出：

- Rᵥ=20,000,000·√aᵥ/Σ√aᵤ，单位 bit/s。
- Wᵥ=20,000,000,000·√bᵥ/Σ√bᵤ，单位 cycle/s。

空集合直接返回空，避免除零；单任务直接得到整个池。缺任何必需正参考秒数时，快照保留诊断并拒绝数值求解。`CloudAllocation` 固定槽、任务 ID、两套份额与时延，并处理浮点闭合以限制总量。[cloud_kkt.py](../cloud_kkt.py#L21) · [正式配置](../config/project_config.json#L443)

| 定向回归 | 实际结果 |
|---|---|
| 空池、单任务及输入检查 | 空池无分配；单任务取得 20 Mbps 和 20 GHz；缺参考值、非合法节点和不匹配 Cloud 成员被检测。 |
| 冻结开发集第 1 槽的 4 个 Cloud 任务 | 隔离传入的参考秒数依次为 7、9、9、10 秒，依任务顺序的上传份额约为 7.503、4.679、4.679、3.139 Mbps，CPU 份额约为 7.997、4.553、4.553、2.897 GHz。未取整的各份额均为正，两预算均通过。 |
| 同快照复用及任务结算 | 两次完整评价复用了同一 Cloud 链路对象，快照 KKT CPU 份额与逐任务记录相等。D/R+L/W 与完成时延逐项一致，并保留截止期与超期信息。 |
| 缓存事件 | 槽 2 的受控合法动作将 RSU:R00 中服务 6 更换为 8，冻结任务 2:26 的域由 Cloud 变为 RSU:R00；缓存版本 0→2，槽 3 保持版本 2。事件后新快照按新域确定 Cloud 池。 |

## 2. GA 完整评价、增量评价、KKT 与结果统计

**状态：Cloud 数据绑定已实现并通过数值验证。真实混合边缘的完整/增量逐值对拍及系统效用复算已实现但仅通过结构验证，缺少正式参数及参考制品。**

1. `Model2Environment.step` 按轨迹时标读取活动车辆和同槽冻结任务。联合入口按先缓存事件、再本区间 UAV 控制、最后当前实际位置的求解顺序，生成当前有效缓存和边缘域。
2. `build_solve_snapshot` 固化任务与合法节点映射、通信候选输入和按服务参考值。只有全部域已定时才能锁定单元素 Cloud 任务集合并构造一份 Cloud 分配。
3. `FitnessEvaluator.evaluate` 校验候选，复用快照的 Cloud 上行与份额，向 `solve_snapshot_kkt` 使用同一任务域、参考值和节点 CPU；边缘通信依据该候选的同节点发送集合计算干扰。
4. `evaluate_directed_mutation_delta` 只重算变更涉及的两个合法边缘节点。Cloud 链路、时延、归一化成本及 CPU 份额沿用完整评价；染色体合法域无法将任务移入或移出 Cloud。
5. `_best_link_records` 按任务保留最终节点、通信、CPU、时延、参考秒数、最佳个体 ID 和快照哈希。联合统计使用同一份结果，复核逐任务归一化时延的均值等于最佳适应度，再以式（36）当前缓存成本和上一运动区间成本结算。

通信干扰及速率属于赋值条件下的派生结果。无干扰的候选增益和参数进入 SolveSnapshot，最终候选的干扰和速率随最佳方案记录，可凭快照与赋值复算。缓存或实际位置变化会改变环境输入，生成新快照并重新确定 Cloud 成员及其分配。GA-B 主函数、种群和定向变异逻辑、快照种子协议及其派生函数已与基线比对。拓扑容量字段的变更会使输入身份随配置更新。

[快照入口](../solve_snapshot.py#L152) · [GA 评价和增量](../offloading_ga.py#L346) · [快照 KKT](../cpu_kkt.py#L868) · [Cloud 通信](../communication_model.py#L901) · [统计与最佳链路日志](../simulation_runner.py#L210)

## 3. 第二层、第三层与 UAV 时间顺序

| 核验环节 | 状态和证据 |
|---|---|
| 同槽车辆、ID、任务及缓存 | **已实现并通过数值验证**。轨迹回放和冻结任务按同一源时间取值，活动 ID 用于任务校验。全段重复行、断槽检测通过。槽 2 缓存事件由缓存管理器执行，以更新后的快照重算合法域。 |
| UAV 实际位置、区间速度、末端位置 | **已实现但仅通过结构验证**。当前实际位置来自当前 `EnvironmentSlot`；控制器分别记录当前、区间速度及末端候选。结算后 `commit_uav_motion` 才提交末端，成为下一槽实际位置。 |
| RSU 二维和 UAV 三维覆盖 | RSU **已实现并通过数值验证**，A1 全段已复核。UAV 同时使用水平距离和固定高度，覆盖与信道共用当前状态。第 1 槽 75 条 UAV 关系仍未知，移动后覆盖翻转的正式数值验证 **缺少研究者批准**。 |
| 求解快照与任务执行域 | **已实现并通过数值验证（Cloud 和已有地面覆盖范围内）**。保存槽号、任务 ID/服务/bit/cycle/截止期、活动车辆及坐标、缓存及版本、UAV 当前坐标和位置版本、覆盖、链路增益及通信参数就绪状态、节点资源、逐任务合法域、参考映射与配置/数据/拓扑/缓存等来源指纹。 |
| 最终时延与式（36） | Cloud 逐项时延 **已实现并通过数值验证**。全节点最终速率、系统效用和 UAV 实际成本复算 **已实现但仅通过结构验证**，受正式物理值、10 项参考值和效用权重约束。 |

完整时隙顺序为读取同槽车辆/冻结任务和上一状态 → 落地当前缓存事件 → 求本运动区间速度及末端候选 → 以当前实际位置确认覆盖和合法域 → 冻结 SolveSnapshot → GA 评价中按候选复用 Cloud 并运行边缘 KKT → 最佳方案核算上传、计算及效用 → 提交下一槽 UAV 位置 → 进入下一槽。效用使用上一已完成运动区间的费用，缓存使用当前完成的更新事件。[环境回放与提交](../simulation_environment.py#L830) · [覆盖](../simulation_environment.py#L635) · [联合单槽入口](../uav_mobility_controller.py#L162)

## 4. 逐服务参考时延与共享资源自洽校准

**状态：校准程序已实现但仅通过结构验证；聚合、种子与校准必需参数缺少研究者批准。** 参考量单位为秒，服务 ID 为 1–10，实际任务与前瞻解析同一 by_service 映射。冻结的 `calibration_1h` 是独立划分；以轨迹确认 3,600 槽及 99,984 个有效任务生成机会。候选种子 2026120301 未启用。生成与聚合入口已准备并在生成前检查物理参数，无候选正式数值或伪造任务清单。

令 n(f,t) 是槽 t 中服务 f 的请求数，m(f,t) 是其请求时延之和，N(t) 是同槽当前任务车辆数。三种统计对应：

- A 为 Σₜm(f,t)/Σₜn(f,t)，每个请求等重。
- B 为在 n(f,t)>0 的时隙上均值 m(f,t)/n(f,t)，有请求的时隙等重。
- C 为 [Σₜm(f,t)/N(t)]/[Σₜn(f,t)/N(t)]，跳过空槽。每个请求权重为 1/N(t)，对应式（35）的时隙车辆平均，作为首选审批口径；A、B 一并输出为敏感性对照。

真实 Cloud 和边缘 CPU 的 KKT 都依赖 τ，故不能先固定均分再以其时延定义 τ。在固定校准策略下，用同槽缓存、实际拓扑与最近合法边缘节点，Cloud 保持兜底，边缘上传速率由固定指派决定。将各池的 √需求按同槽及服务汇总，三种口径各自得到非负系数矩阵 M，固定点为 τ_f=M_ff+Σ_(g≠f) M_fg√(τ_f/τ_g)。固定边缘上传项进入对角。每个有样本的服务必须提供正自项并有有限行和，否则拒绝制品。

设 τ 的全局下界为各对角最小值 L>0，各矩阵行和的最大值为 S≥L。取 U=S²/L，则映射保持 [L,U]，因为每行不超过 S√(U/L)=U 且至少为 L。其 log 坐标的 Jacobian 绝对行和等于非对角贡献占比；正对角常数使该比例在紧集上严格小于 1。因此收敛于唯一正固定点。两服务解析小例矩阵 [[0.8,0.4],[0.5,3]] 的固定点为 (1,4)，代码在 16 步达到残差约 5.32×10⁻¹²。此结果用于算法验收，正式 10 项参考值保持空。

审批后先用独立入口生成包含聚合结果、来源和计算任务流指纹的候选制品，经复核再冻结 service_reference_delays.json、calibration_manifest.json、calibration_task_manifest.json 及校准统计与 SHA256。GA 优化结果、训练、开发、评价及历史 9,951 条任务均不进入校准。[校准支持与固定点实现](../prepare_run_inputs.py#L77) · [by_service 解析](../system_configuration.py#L190)

## 5. Informer 独立评价

**状态：已实现并通过数值验证。** 使用冻结 `evaluate_2h`（源时间 29,401–36,600 秒）和现有正式 informer_best.pt。权重、metadata、训练记录及 status 已核对；SHA256 为 54d1c2c242a3a06bc14234a7a6cf90b46cbb04b7e9c31a362f1cf6f1e8c7b467。使用训练集冻结 XY 统计反归一化到米，保持 32 步历史和 8 步预测。独立集没有参与训练和选模。

| 指标 | 结果 |
|---|---:|
| 8 步 ADE / FDE | 11.3173 m / 16.6602 m |
| 各预测步的平均位移误差（m） | 8.3691，8.4538，9.3731，10.6436，10.8567，12.0955，14.0865，16.6602 |
| 预测原点 | 7,192 槽 |
| 活动统计 | 190,160 车辆–槽次，2,246 个去重车辆 |
| 历史不足 | 69,457 车辆–槽次 |
| 历史合格且有效预测 | 120,703 车辆–槽次，2,231 个去重车辆 |
| 失败 / 有效覆盖率 | 合格后失败 0/120,703；活动槽次有效预测率 63.4744% |
| 缺完整未来 / 实际纳入 ADE/FDE | 17,470 / 103,233 车辆–槽次 |

误差基于完整未来标签。接近退出的预测仍计入预测覆盖和失败分母，缺未来的样本无法评估八步精度。评价 JSON 保留实际执行时配置指纹；此后两项 Cloud 字段改名及资源语义更新不参与 Informer 预测。[评价程序](../evaluate_informer.py#L18) · [结果与分母](../results/model2/A1_10h/informer_v1/holdout_evaluation.json)

## 6. MAPPO 逐节点统计及制品

**状态：RSU 诊断已实现并通过数值验证；训练链已实现但仅通过结构验证。正式 UAV 统计及 MAPPO 训练制品尚未实现为可用数值制品，缺少研究者批准的参数和协议。**

45 维本地 Actor 输入校验与 LSTM、集中 Critic 的全局输入、式（60）的逐节点请求报告、事件触发与区间奖励、GAE/裁剪更新和 Checkpoint 保存/加载均有真实入口。加载会验证训练制品和数据来源 ID。未改网络结构、奖励或训练超参数。[模型及特征](../cache_lstm_mappo.py#L37) · [事件收集](../cache_mappo_training.py#L71) · [PPO 更新](../cache_mappo_training.py#L258) · [保存](../simulation_runner.py#L596) · [加载](../system_configuration.py#L102)

本次扫描 development_1h 的全部 95,268 条冻结任务，按真实坐标、RSU 覆盖及初始缓存生成每节点、每槽、每服务的可达状态、可达请求数、总输入 bit、总 CPU cycle 和缓存命中后的合法请求数，共 3,600×9×10=324,000 个分组。一个请求可对多个能覆盖它的节点形成观测。实例 RSU:R11 有 79,330 次可达请求和 63,126 次缓存合法请求，合计 2,334,457,856,000 bit、189,867,622,400,000 cycle。结果属于开发集诊断；清单明确训练不合格及 UAV 待正式三维参数。正式统计入口按经批准的训练划分、窗口、协议和哈希验证，Informer 的 XY 统计未用于此处。[RSU 统计脚本](../rsu_demand_statistics.py#L15) · [数据制品清单](../results/model2/A1_10h/rsu_development_diagnostic.manifest.json) · [正式采集入口](../prepare_run_inputs.py#L287)

## 7. A1 十小时轨迹质量验收

**状态：只读轨迹和回放技术质量已实现并通过数值验证，正式交通强度与用途缺少研究者批准。** 复用 A1 轨迹生成、统计和 300 m RSU 分析的既有输入，重新核对道路几何与时隙对应，未启动 SUMO 或生成新轨迹。

| 核验 | 结果 |
|---|---|
| 时轴与活动规模 | 源时间 601–36,600 秒，共连续 36,000 槽，977,602 个车辆–槽观测，11,220 个去重车辆。每槽 8–59 辆，中位 26，P95 为 39。第 7 小时正好是冻结开发集的 95,268 个同槽任务机会。 |
| 进出与连续性 | 966,382 对连续样本，无同槽重复和车内时间缺口。窗口内进出和生成日志的时差均在采样容差 1 秒以内。边界首槽 26 辆、末槽 16 辆按截尾解释。 |
| 坐标、道路与速度 | 坐标平移、边界、车道坐标和道路匹配通过，车道中心线最大残差约 6.90×10⁻⁷ m。速度中位 12.031 m/s、P95 15.011 m/s、峰值 18.760 m/s。相邻速度差估算加速度在 −4.5 至 2.6 m/s²。 |
| RSU 与局部停车 | 每个位置被 3–6 个 RSU 覆盖，零未覆盖。静止样本 111,457 个，连续静止至少 61 个样本的段共 123 段，最长 119 个样本，建议作为正式交通核准中的拥堵证据。 |
| 分小时负载与正式用途 | 每小时车辆–槽计数、出入和停驶统计见 JSON。开发源使用约 0.3090931645 的候选强度，原审批标志 formal_10h_ready=false。技术上可进行复现实验回放，尚不能宣称交通场景已验收为正式十小时数据。 |

[只读核验](../verify_a1.py#L22) · [全段统计与来源哈希](../results/model2/A1_10h/a1_quality_verification.json) · [A1 源配置](../data/sumo/scenario_A_3x3/traffic/A1_10h/config/A1_10h_traffic_config.json)

## 8. Git 版本、正式 GA-B 与联合运行门禁

**Git 已实现并通过验证。** 本地 `main` 已包含基线 0224b79。初始 Cloud 接线 aae0a92 当时沿用了基线提交标题，提交内容与基线可区分。Cloud KKT 为 d01ee13，冻结任务链路验收为 28c85c3，逐服务校准为 a04fc88，Informer/A1/RSU 制品为 7fb8c09，实验版本记录为 771c270，受指纹约束的原件字节保存规则为 0e52890。大文件清单逐件验证了 13 项路径、大小、版本和 SHA256。未推送远程。版本验收记录在干净的 0e52890 上生成，保存当前分支、提交、工作区状态、26 个核心 Python 文件 SHA256、正式配置、模型 2、冻结任务 manifest、Informer 权重与 117 项 Conda 包记录。[版本记录入口](../simulation_runner.py#L410) · [实测版本记录](../results/model2/A1_10h/implementation_verification_version.json) · [大文件清单](../data/artifact_inventory.json)

| 启动项 | 门禁实测 | 后续执行边界 |
|---|---|---|
| GA-B 正式单槽 | **缺少研究者批准。** 39 项诊断，未就绪。Cloud 共享合同、固定任务池和同快照合法域已实现。正式物理量、10 项参考秒数、实际通信全链路复算与效用权重尚未完成。 | 条件齐全后，只运行已登记的正式快照。候选 B 的主种子 2792577498、种群 50、最多 50 代、交叉 0.8、随机变异 0.02、定向变异 0.5、精英 4、定向预算 3/2、连续无改进 10 代及现有协议均保持。 |
| MAPPO 正式训练 | **缺少研究者批准。** train 80 项诊断，未就绪。 | 审批训练窗口、采集协议、参数与批次，生成真实 RSU/UAV 统计后启动。 |
| 三时间尺度联合 | **缺少研究者批准。** run 与 evaluate 各 74 项诊断，均未就绪。正式 MAPPO 策略权重与相应运行制品待产出。 | GA-B 单槽验收通过后，使用正式策略和预测器做短时联合验证。完整 10 小时联合仿真另需明确授权。 |

诊断数包含派生依赖和制品问题，同一审批可解除多条。验收入口沿用 [system_configuration.py](../system_configuration.py) 与 [simulation_runner.py 单槽门禁](../simulation_runner.py#L557)。

## 9. 文献和代码核实及唯一集中审批表

**物理依据已核实。所有标记待批准的值仍保留候选。** 本表的页码按本地 PDF 页序。下列简称在表中引用：

- DHMA 为《Dynamics-Aware Hierarchical MADRL for Aerial-Terrestrial Cooperation in Vehicular Computation Offloading》，第 12 页 V-A.2。作者源码 [DHMA-main/config.py](../cankao/DHMA-main/config.py) 和 [envs/env_core.py](../cankao/DHMA-main/envs/env_core.py#L422) 在分配阶段以节点带宽乘无线资源比例，再算接入速率；第 463 行的 trans_rate_edge 是边缘节点间迁移。[本地 PDF](<C:/Users/tangning/Desktop/老师发得论文/Dynamics-Aware_Hierarchical_MADRL_for_Aerial-Terrestrial_Cooperation_in_Vehicular_Computation_Offloading.pdf>)
- Resource-Efficient 为《Resource-Efficient Large-Scale Service Placement with Online Adaptation in Vehicular Edge Networks》，第 4 页表 I。本地使用论文 PDF，未发现对应作者源码。[本地 PDF](<C:/Users/tangning/Desktop/老师发得论文/Resource-Efficient_Large-Scale_Service_Placement_with_Online_Adaptation_in_Vehicular_Edge_Networks.pdf>)
- Joint Optimization 为《Joint Optimization of Trajectory Control, Resource Allocation, and Task Offloading for Multi-UAV-Assisted IoV》，第 4 页式（4）、第 5 页式（15）至（18）、第 13 页表 I。随论文的作者源码压缩包中 test_channal.py 第 10、11、17 行分别对应 a=9.61、b=0.16、f_v=2.4e9。[本地 PDF](<C:/Users/tangning/Desktop/老师发得论文/Joint_Optimization_of_Trajectory_Control_Resource_Allocation_and_Task_Offloading_for_Multi-UAV-Assisted_IoV.pdf>)
- Variable Dual Time Scale 为《Variable Dual Time Scale Caching Update and Resource Allocation Scheme for UAV-Assisted Edge Networks》，第 8 页表 I 与实验设置采用 50 m 固定高度。该文场景为 2×2 km、单基站和三架 UAV，不能由该高度推导 A1 覆盖半径。本项按论文 PDF 核实。[本地 PDF](<C:/Users/tangning/Desktop/文献/自适应/Variable Dual Time Scale Caching Update and Resource Allocation Scheme for UAV-Assisted Edge Networks.pdf>)

| 决策 | 当前状态 | 建议值、依据和场景差异 | 代码影响与缺失后果 |
|---|---|---|---|
| Cloud V2C 与 Cloud CPU，两项独立共享容量；Cloud 时延定义 | **已批准** | 20,000,000 bit/s 与 20,000,000,000 cycle/s，独立车辆上行，上传秒数加计算秒数。依据研究者确认与本报告式（21）、（31）修订；式（32）仍为两段和。 | `network_topology.py`、`cloud_kkt.py` 和快照均使用新合同。定向验收已完成。 |
| 地面发射功率与路径损耗 | **已冻结** | 200 mW=0.2 W 与 DHMA 第 12 页相符。模型2式（22）当前地面米制系数 βg=10⁻⁴、αg=4 是项目冻结值。 | `communication_model.py:calculate_rsu_channel_gain`，无需重复审批。 |
| RSU/UAV 上行带宽 | **缺少研究者批准** | RSU 10 MHz=10⁷ Hz；UAV 8 MHz=8×10⁶ Hz。DHMA 第 12 页，代码 bw×ratio_bw。模型2式（28）使用节点带宽，DHMA 的每用户带宽比例不移植。 | `node_groups.*.nodes[].communication.uplink_bandwidth_hz` 与链路速率计算；缺值阻塞校准和 GA。 |
| RSU/UAV 带内噪声 | **缺少研究者批准** | Resource-Efficient 第 4 页表 I 的 −100 dBm=10⁻¹³ W（20 MHz）。按等效 5×10⁻²¹ W/Hz 同比例折算为 5×10⁻¹⁴ W、4×10⁻¹⁴ W。DHMA 的噪声模型与场景不同，当前为跨论文折算候选，缺实测。 | `uplink_noise_power_w` 进入式（28）的干扰加噪声分母；缺值阻塞同上。 |
| 空地载频、LoS/NLoS 增益、指数、LoS 参数 | **缺少研究者批准** | Joint Optimization 第 5 页式（15）至（18）、第 13 页表 I 及 test_channal.py。2.4 GHz=2.4×10⁹ Hz，以 1 m 自由空间增益乘 1/20 dB 附加衰减，得 βL≈7.84872648×10⁻⁵、βN≈9.88096121×10⁻⁷，αL=αN=2，η₁=9.61、η₂=0.16。该论文的环境与平均损耗口径不同，本项目继续按模型2式（23）至（27）在线性功率域加权。 | `runtime.communication` 六个字段，载频用于候选增益换算；空地数值链路和正式快照受阻。 |
| UAV 固定高度和最大三维通信距离 | **缺少研究者批准** | 高度候选 50 m 由 Variable Dual Time Scale 第 8 页支持，Joint Optimization 第 13 页高度为 50–100 m。190.525589 m=√(130²+130²+50²)，只反映 A1 网格中心到角点。按候选空地模型，该点仰角约 15.214°、LoS 概率约 0.2033、线性增益约 4.61×10⁻¹⁰。式（23）至（27）与项目代码没有从增益推出半径的门限。审批需要给出半径和场景依据，本次未增加最低 SINR 或速率条件。 | `position.z_m`、`communication.max_3d_distance_m`、`calculate_vehicle_reachability`。第 1 槽 75 条关系未判定，移动后的正式覆盖对拍受阻。 |
| UAV 水平速度和最小水平安全间距 | **速度已冻结；间距缺少研究者批准** | 15 m/s，Joint Optimization 第 4 页式（4）、第 13 页表 I 的 15 m/1 s。A1 初始节点距离仅给出间距必要上界，0<间距≤260 m，推荐按设备安全依据选值。 | `uav_mobility_controller.py`、`commit_uav_motion`；缺间距阻止实际末端提交验收。 |
| UAV 单位距离能耗及归一参考 | **缺少研究者批准** | 按模型2已有线性能耗定义给定 J/m、正参考 J，需设备或场景数据。Joint Optimization 的轨迹/能耗场景没有可直接采用的本项目线性系数。 | `movement_j_per_meter`、`reference_energy_j`；影响区间成本、目标与联合效用。 |
| 服务实例下载速率与成本归一参考 | **缺少研究者批准** | 候选 1 Gbit/s=10⁹ bit/s，以 13.76 Gbit 服务规模代入模型2式（3）、（4）得到 13.76 s。DHMA 第 12 页及 trans_rate_edge 的 0.5/1 Gbit/s 是边缘任务迁移，仅支持量级估计。 | 下载速率及各节点缓存参考秒数，`cache_lstm_mappo.py:cache_update_cost`；缓存事件成本、训练和联合运行受阻。 |
| 系统效用与缓存/UAV 成本权重 | **缺少研究者批准** | 按模型2式（35）、（36）审批 alpha_hit、alpha_delay、beta_cache、beta_movement，保持现有目标；缺本场景重复校准依据，暂无推荐数值。 | `cache_mappo.utility` 与 `system_utility`；GA-B 门禁、正式效用和策略奖励受阻。 |
| by_service 聚合、独立任务种子与正式冻结 | **缺少研究者批准** | 建议 C，与式（35）每时隙车辆平均相同；A、B 作为对照。种子候选 2026120301，数据只用 calibration_1h。待物理量与种子审批后做自洽校准，再审核 10 项正秒数。 | `prepare_run_inputs.py:calibration_candidates` 和 by_service 字段；空值阻塞正式 GA/KKT、前瞻和系统效用。 |
| MAPPO 逐节点统计协议与训练窗口 | **缺少研究者批准** | 按式（60）以真实节点覆盖、当前固定初始拓扑和声明的 train 划分窗口采集，所有节点统一统计定义。窗口需研究者确认且不得借用开发/评价数据。 | `training_feature_collection`、统计清单和规范化来源；UAV 及正式训练统计缺失。 |
| MAPPO 模型宽度、触发/PPO/采样参数与联合运行长度 | **缺少研究者批准** | 保持现有 45 维、LSTM/Critic 结构与式（36）奖励。需逐项确认隐层宽度、触发阈值、裁剪、学习率、更新轮次、λ、批次/种子、各模式窗口。优先完成短时联合方案，完整 10 小时另行授权。 | `cache_mappo` 与 `runtime.execution`；缺值不能生成合格策略或完成短时联合门禁。 |
| UAV 前瞻场景数、种子、失衡触发和协调轮数 | **缺少研究者批准** | 继续使用现有前瞻控制及新验收的 Informer 制品。模型2未给本场景唯一数值，先审批可复现实验组。 | `uav_control.control`、`forward_evaluation` 和联合制品登记；影响 UAV 事件和目标控制。 |
| A1 十小时数据用途 | **缺少研究者批准** | 审批现有开发候选强度、局部停车与小时负载能否代表研究目标，可复用第 7 节证据。 | A1 源标志保持 false，十小时交通验收与最终正式使用受阻。 |
