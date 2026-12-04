# GA-KKT正式运行前置条件清理报告

日期：2026-12-03（Asia/Shanghai）。项目：C:\Users\tangning\Desktop\code\adaptive_cache_mec。

## 1. 本轮结论

GA-KKT已有条件化实现，当前正式配置尚不能启动独立单快照求解、原360槽配对实验或完整三时间尺度系统。本轮有数学依据的最小修正是恢复精英约束 **1≤N_e<P**，同步候选JSON约束元数据。A/B/C仍为candidate_not_approved，推荐B不等于批准。

根目录最新《模型2.pdf》共37页，SHA256为d26db3bc0c5a9aa914cad492872f4898caac6f1c99213ee7bed0da7260c6dd66。本轮核对p9式(35)—(37)、p25式(93)—(95)、p26式(99)—(100)、p28算法2及现有系统接口；旧代码和历史报告不是数学依据。

实际validate_configuration(..., mode='run')返回 **103条错误、1条警告，ready=False，prepared=None**。A类59条、B类0条、C类44条、D类错误0条，另有D类警告1条。B类原任务制品缺失是当前验证器未覆盖的实验阻塞项，另列补充条目，不能假称103条中有这类报文。

本轮未找到可验证原9951任务内容摘要的制品；没有重新生成任务。每槽可变基因、真实最大搜索空间及逐槽精确预算未恢复。

## 2. 实际修改文件及范围

| 文件 | 实际处理 |
| --- | --- |
| offloading_ga.py:113—128，GAParameters.issues() | 删除额外禁止elite_count<2的两行；正整数和elite_count<population_size检查保留 |
| reports/GA参数候选配置.json | candidate_constraints.elite_count_minimum由2改1；parameter_basis_catalog.elite_count同步依据。原code_constraints下界1保留；所有候选值、种子及审批状态不变 |
| reports/GA-KKT正式参数建议_v2.json | 新增三套候选、依据、计算预算和随机协议；runtime_configuration=false |
| reports/GA-KKT正式运行阻塞项清单.md | 新增103条原文逐项分类与补充B类阻塞 |
| 本报告 | 新增条件、数学配置关系与恢复结论 |

未修改五个正式配置JSON、CPU-KKT、通信、任务、MAPPO、Informer、UAV控制、PDF及A1原始数据。历史Markdown报告不改写，其中“elite=1拒绝”的旧记录由本报告的最新约束说明取代。不存在已经由正式文件确定、只是遗漏传递而可直接填入的GA必需数值；以前的内存核验候选不能视为批准配置。

## 3. 十项GA参数与实际使用方式

正式值来源为config/uav_control_parameters.json的forward_evaluation.ga_parameters，目前整个对象null。system_run_parameters.json的value_sources只是来源声明，不是第二份参数值。

| 字段/符号 | 实际代码与语义 | 约束 | 搜索质量及开销影响 | 候选依据 |
| --- | --- | --- | --- | --- |
| population_size / P | initialize_population(:219)、solve_task_offloading_ga(:639) | 整数≥2 | 初始P次评价；增大探索宽度和每代子代数 | S1=30，S2/S3=80；50为工程折中 |
| max_generations / G | 主循环range(1,G+1) | 正整数 | 最大搜索代数，开销线性增加，无收敛保证 | 20/100有文献量级；50为工程候选 |
| crossover_probability / p_c | uniform_crossover(:235) | [0,1] | 每对父代按概率均匀交叉，否则复制；不新增子代评价次数 | S2报告0.8，不保证操作语义相同 |
| random_mutation_probability / p_m | random_feasible_mutation(:244) | [0,1] | 逐可变基因合法变异，批量后统一完整评价 | S2数值0.02；其变异粒度未核明 |
| directed_mutation_probability / p_d | directed_mutation(:566) | [0,1] | 每个新子代启动定向搜索的概率，影响期望开销 | 0.25/0.5为工程假设 |
| elite_count / N_e | population[:N_e]，主循环:702 | 1≤N_e<P | 复制已算精英；多精英减少新评价，也减少探索 | 2/4/6为工程候选，不是下界 |
| directed_candidate_budget / K | 对其他合法节点无放回采样 | 正整数 | 每基因最多min(K,k_v−1)个增量评价 | 历史域3—8；2/3/4为预算假设 |
| directed_gene_budget / Q | 每子代选min(Q,N_d)个不同基因 | 正整数 | 逐基因提交后继续，工作量随Q增大 | 1/2/3为工程假设 |
| no_improvement_generations / H | stagnant严格比较与停止 | 正整数 | 连续H代未严格改善停止，不是改善容差 | 5/10/20为工程假设 |
| random_seed | derive_ga_seed(:81)、局部random.Random | 显式整数，bool拒绝 | 主种子和身份派生GA独立流；不按性能筛选 | SHA256预声明标签得到2792577498 |

Q/K分别受实际长度/合法备选数截断，无需强制小于全部实际长度；H>G时由最大代数先停止。seed没有必须为正的模型限制，不修改现有整数语义。

### 3.1 精英下界修复依据与P=2

最新版模型p28明确1≤N_e<P。实际二元锦标赛调用rng.sample(population,2)，抽取的是**整个种群**而非精英池；两次锦标赛可选到相同最佳染色体，交叉不依赖两个不同精英。P=2、N_e=1时保留一个精英，再加一个子代，交叉第二个输出被长度检查截断。

故删除N_e≥2额外检查即可；未修改选择、交叉、变异或数学目标，也不强制把候选精英2/4/6改成1。

### 3.2 本地文献与参考源码

| 来源 | 已核查位置与实际设置 | 实验规模、适用边界 |
| --- | --- | --- |
| S1：Joint Service Caching, Communication and Computing Resource Allocation in Collaborative MEC Systems: A DRL-Based Two-Timescale Approach | PDF p9算法2，p10表I/V-B：P30、交叉0.45、变异0.1；RL内层20次 | 20—50终端、2—5边缘节点；3N混合卸载/带宽/CPU编码、QoS目标；仅借鉴P及迭代量级 |
| S2：Computation offloading in MEC-assisted vehicular networks with task migration and result feedback | PDF p9第5节LGDS对照：P80、交叉0.8、变异0.02；p10表5比较150次迭代 | 70 RSU、600—1500车辆，Lyapunov队列、迁移和结果回传；变异粒度、精英和独立种子未在该设置报告 |
| S3：Joint computation offloading and service caching in Vehicular Edge Computing via a dynamic coevolutionary multiobjective optimization algorithm | PDF p8算法3/4，p9表3/5.2.3：4子群各20，单种群对照80；车辆<80时100代，否则200代 | 20—100车辆、50边缘节点，多目标/协同演化；不是本项目单目标合法标签GA |
| R1：cankao/Two-timescale-DGL-DDPG-main/main_3edge.py:49—54、mian_lstm_ddpg.py:48—53 | 静态读取P30、交叉0.45、变异0.1；迭代分别100/20 | 不同脚本设置不同；参考目录不是运行依赖；混合资源编码等不迁移 |

S1/S2/S3本轮文件SHA256与已有目录一致；完整路径、指纹及限制在v2 JSON。仅静态读取cankao，没有导入、调用、运行、复制或加入路径。参考功能不认定为本工程实现。没有文献直接支持本项目p_d、N_e、K、Q、H或种子最优性，均标工程假设。

原样本平均可变长度约22、合法域3—8，只能支持预算分档的量级分析，不能证明搜索充分。9951是360槽总任务，不是一个9951维染色体；其他论文运行时间不外推到本项目。

## 4. 三套候选、推荐及评价预算

| 方案 | P | G | p_c | p_m | p_d | N_e | K | Q | H | 主种子 | 状态 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| A，低预算 | 30 | 20 | 0.8 | 0.02 | 0.25 | 2 | 2 | 1 | 5 | 2792577498 | candidate_not_approved |
| B，推荐主实验候选 | 50 | 50 | 0.8 | 0.02 | 0.5 | 4 | 3 | 2 | 10 | 2792577498 | candidate_not_approved |
| C，高预算 | 80 | 100 | 0.8 | 0.02 | 0.5 | 6 | 4 | 3 | 20 | 2792577498 | candidate_not_approved |

B位于文献30—80规模之间，比C明显降低计算预算，是可解释工程折中，**不是已经验证的最优参数**。A/B/C同时改变多个字段，不是单参数因果消融。

设实际停止代数g≤G，可变长度N_d(t)，合法域大小k_v：

- 完整评价次数P+g(P−N_e)：初始P次，每代P−N_e个新子代；精英和最终最佳结果不重新完整评价。
- 增量确定性上界g(P−N_e)min(Q,N_d)K，每基因进一步受min(K,k_v−1)截断。
- p_d乘上述最大代数上界，仅是随机触发的**期望上界**，不是确定性最大值。
- 每次增量调用两次node_evaluation：源接收节点移除任务、目标接收节点加入任务，两组干扰/速率/KKT重算，其他节点与Cloud复用。不同候选间仍重复计算源节点，不能假称该优化已实现。
- 两次节点调用不是两次完整评价；空组调用直接返回零成本。完整评价自身分组成本另计，两种次数不等价于相同墙钟时间。

| 每槽最大代数条件上界 | 完整评价 | 增量评价 | 增量节点调用 | 增量期望上界 | 从开始即无改善时完整评价 |
| --- | ---: | ---: | ---: | ---: | ---: |
| A | 590 | 1120 | 2240 | 280 | 170 |
| B | 2350 | 13800 | 27600 | 6900 | 510 |
| C | 7480 | 88800 | 177600 | 44400 | 1560 |

| 360槽宽松上界 | 完整评价 | 增量评价 | 增量节点调用 | 增量期望上界 |
| --- | ---: | ---: | ---: | ---: |
| A | 212400 | 403200 | 806400 | 100800 |
| B | 846000 | 4968000 | 9936000 | 2484000 |
| C | 2692800 | 31968000 | 63936000 | 15984000 |

上表不是逐槽实测，没有用平均N_d替代全部槽。N_d=0时唯一合法方案仅完整评价1次、增量0次；空任务不评价。实际代数、域截断、节点组大小及热启动影响工作量，本轮不估算秒数。

### 4.1 随机协议

正式配置已明确snapshot_sha256_v2、model2.ga.actual，主种子仍未批准。derive_ga_seed对protocol、namespace、master_seed和规范化快照身份作SHA256，前8字节按大端转整数；身份为dataset_id、topology_id、episode_id、slot、source_time_s（源时间规范为float）。

前瞻GA使用model2.ga.actual.lookahead及control_slot/scenario/prediction_step。前瞻需求种子另设，不能和GA主种子合并；任务/Informer种子20261201不变。历史candidate_protocol_v1只是主种子来源标签，不是当前运行派生协议；旧per_call_v1仅显式兼容。

同一配对身份/协议/主种子使随机流可复现，方案因调用次数不同会逐渐分化，不承诺逐次抽样一致。

## 5. 参考时延数学及配置关系

### 5.1 最新模型没有额外系统T0除数

| 量 | 数学用途 | 范围 | 单位 | 当前状态 |
| --- | --- | --- | --- | --- |
| T_v^ref(t)>0 | 式(35)逐任务时延归一化；式(93)权重sqrt(L/Tref)；式(99)—(100)适应度 | 当前任务级，独立于当前决策 | s | 底层reference_times_s支持映射，无正式实值来源 |
| T0 | **仅选择统一特例T_v^ref(t)=T0时**，为公共逐任务参考的简写 | 全体任务共用 | s | 当前上层scalar接口采用此特例；模型未强制，未填数值 |
| 额外系统参考时延 | 式(36)直接使用式(35)的T_norm，不再除另一个T0 | 不存在该独立量 | 不适用 | 不应新建第二个归一化除数 |
| T_ca,m^ref | 式(3)—(4)新增服务下载时长归一化 | 缓存更新、逐节点 | s | topology节点cache_update.reference_time_s为null；不是任务参考 |
| E_u^ref | 移动能耗归一化；ξ先乘实际移动距离 | UAV移动区间 | J | energy.reference_energy_j为null；movement_j_per_meter也null，单位J/m |

参考值给定、为正、不随当前卸载决策变化，不是截止期；10服务不推出10种QoS值。式(36)G=α_H H−α_T T_norm−β_ca C_ca−β_q C_q；两项成本也已归一化，不重复除T0。

### 5.2 实际来源与调用链

| 位置 | 实际行为与判断 |
| --- | --- |
| task_generation.py:27 task_parameters、:88 Task、task_type_to_service_id | task_id、vehicle_id、task_type、input_size、computation_cycles、arrival_slot及兼容属性；没有deadline/Tref实值。D/L不能当QoS依据 |
| baseline服务配置 | 只有服务1—10及镜像大小；没有业务级正参考表 |
| parameter_initialization.py:27 build_uniform_reference_times_s | task_ids+正T0构造相等映射，非法/缺失拒绝；构造器不证明模型规定统一 |
| cpu_kkt.py:64 reference_context、:415 allocate_edge_cpu、:878 solve_kkt_cpu_allocation | 一般normalized_reference模式支持异构映射，份额sqrt(L/Tref)；raw模式另有门禁 |
| offloading_ga.py:304 FitnessEvaluator、:495 evaluate_directed_mutation_delta | CPU及完整/增量共享同一references，Cloud项保留其任务参考 |
| offloading_ga.py:616 normalized_fitness_for_system | 核对逐任务正参考、normalized_completion_delay和best_fitness，拒绝把原始秒数伪装为归一化结果 |
| uav_mobility_controller.py:162 run_joint_slot | 当前任务从scalar生成统一映射；缺值在environment.step之前拒绝；归一化检查通过才交finish_slot |
| uav_target_optimizer.py ForwardEvaluator.evaluate | 合成需求任务同样从同一scalar生成统一映射；得分前核对归一化，无第二个系统T0 |
| cache_lstm_mappo.py:275 system_utility、simulation_runner日志 | 直接使用normalized_mean_delay；原始秒数可另记录，不替代归一化值 |

逐任务参考**接口**存在；逐业务QoS实值和逐任务正参考**数据**未找到。当前不是“底层用了异构值、上层用了另一组值”的实测冲突：两边均由相同scalar构造统一映射。真实缺口是尚未选择参考策略，上层没有一般provider。未获得异构来源时，本轮不重写系统。

### 5.3 三种配置方案

| 方案 | 适用条件 | 必需来源/接口 | 判断 |
| --- | --- | --- | --- |
| R-A统一 | 明确本实验不区分归一化权重，全部任务共用T0>0 | 研究者确认统一特例；物理场景冻结，独立基准校准后生成全相等映射 | 最小改动的历史基准意向，非最新模型强制结论；保持门禁 |
| R-B逐业务 | T_v^ref=r_service(v)，完整正业务常数 | 1—10服务/业务映射、业务含义与依据/版本；不得从D、deadline猜值 | 无实际来源，不造10个数字 |
| R-C逐任务 | 各任务预先给定正参考，独立于当前候选 | task_id→秒数完整映射及外部来源/固定赋值规则；缺项、多余、非法拒绝 | 最一般，最直接符合模型记号；当前数据不具备 |

按上述定义R-A⊂R-B⊂R-C。模型的一般接口以R-C最直接；但没有业务差异依据时不能因其一般而编造异构值。可确认R-A作为实验特例，或取得R-B/C来源后再扩展，证据不足不强选唯一方案。不填1s，不用基础时隙或截止期替代。

未来若确认异构，最小扩展为统一reference_provider：任务产生后、任何候选评价前生成不可变映射，贯穿CPU、完整/增量、逐任务统计、mean(T/Tref)和系统效用；run_joint_slot和ForwardEvaluationParameters/ForwardEvaluator共用provider，scalar作为明确uniform适配器保留。前瞻合成任务必须依据相同的已声明业务/属性规则赋参考，不查询未来真实任务ID/服务标签/活动掩码。只有真实任务ID表、没有合成任务规则，仍不能支持完整前瞻。本轮未实施该扩展。

### 5.4 后续标定规则，本轮未执行

R-A先冻结通信、CPU、缓存、几何、合法域及固定基准策略。已有calibration_1h源秒25801—29400独立于训练及evaluate_2h源秒29401—36600；不能用原train快照或GA优化结果反调T0。预声明策略：有合法边缘服务选几何最近合法节点，距离并列按固定节点ID；否则Cloud。边缘KKT，Cloud固定单任务频率，完整通信上传+计算时延。

所有校准槽V(t)>0且全部任务成功时，采用**等时隙**口径：
T0=(1/|T_cal|)Σ_t[(1/V(t))Σ_v T_v^base(t)]。
不采用全部任务池化平均；车辆数变动时两种权重不同。不得删除失败任务后继续统计，先修正失败原因再对冻结样本重算。可使校准基准mean_t T_norm=1。同组算法、种子、时隙共用固定T0；换场景需重新独立标定；A1仍development_candidate。

统一T0下，w*=sqrt(L)/Σsqrt(L)，F=μ/T0；正比例不改变**固定上层、精确算术下**最优卸载集合及KKT份额。有限GA随机轨迹及数值检查还须遵守已有尺度规范，不能承诺任意浮点路径相同。T0改变效用时延项相对命中/成本的尺度，不能说对综合效用无影响。

R-B/C优先用有业务意义的正参考数据。若确需统计标定，先声明独立分层规则、稀疏/空层处理和冻结条件；可先定相对参考r(v,t)>0，再在独立基准集算a=mean_t mean_v(T_base/r)，取Tref=a·r。这是待确认实验设计，不是模型新增变量；相对r须先固定，因为基准CPU也依赖它。不得从评价集或当前最优候选定义r。当前物理参数不完整，本轮不计算生产参考值。

## 6. 原9951任务制品与搜索空间

### 6.1 查找结果

在data/、data/model2_preparation/、reports/、tmp/及results/查找任务制品；results不存在。CSV读字段头，JSON/JSONL查任务结构，NPZ只列数组名，未反序列化不安全pickle。未发现含完整task_id、车ID、服务、D/L、槽、合法标签及缓存的原批次候选。

A1轨迹/coverage记录位置或通信覆盖，nearest_rsu不能代替合法服务节点；Informer train/development.npz只有history_xy_m、future_xy_m、history_end_source_time_s、vehicle_ids，不含Task/服务标签/缓存/合法域，不能替代。候选JSON只有历史汇总及部分逐槽统计。

| 原证据 | 当前状态 |
| --- | --- |
| 360快照 | 历史源秒601+60k，k=0…359，末源秒22141，不是连续360秒 |
| 9951任务，种子20261201 | 历史汇总；Task明细未找到 |
| 7919可变、2032固定Cloud、0固定边缘 | 历史汇总，不代表已恢复逐槽 |
| 服务1—10计数 | 2789/1697/1132/853/758/690/612/542/456/422；不用于反推标签 |
| 原内容摘要 | d62baab707d6e730247877ff1775cd8ecb4badb5d5ade99ce2acdd04ffdd1333；**未验证** |
| 缓存/合法集合/候选物理快照 | 未找到逐槽完整制品，不能独立校验 |
| 完整原任务文件路径 | 缺失，需原运行持有者提供或明确未保存 |

历史摘要定义是规范任务内容流SHA256：每条[task_id,vehicle_id,slot,service_type,data_bits,cpu_cycles]紧凑JSON加换行，按原快照与槽内vehicle_id顺序编码UTF-8；不必等于CSV/NPZ原始文件字节SHA。找回必须同时核对file_sha256、canonical_task_batch_sha256、9951/360/十类计数和逐条属性、缓存资格，不能只凭总数相同。

### 6.2 能确认与不能恢复的统计

log10|Ω(t)|=Σ_{v∈V_variable(t)}log10|M_v^legal(t)|，不计算可能溢出的乘积。

| 项目 | 当前证据与限制 |
| --- | --- |
| 每槽任务数 | 旧候选JSON已有360行，保留只读；本轮不重新生成 |
| 每槽可变数N_d | 首槽source601/slot1：任务26，可变25、Cloud1；其余359槽不完整 |
| N_d的P50/P90/P95/真实最大值 | 待核实，null；均值7919/360=21.997222…不能替代分位数 |
| 最大N_d界 | 25≤maxN_d≤56，不冒充真实最大值 |
| 可变域大小总体直方图 | k=3/4/5/6/7/8对应891/1813/2015/1149/1504/547，总7919；无逐基因标签 |
| 平均log10|Ω| | 历史15.511632840907598；几何平均约3.2481×10^15；不是中位数或真实某槽 |
| 最大log10|Ω|及快照 | 未知；宽松界15.5116…至56log10(8)=50.573039… |
| 逐槽精确GA预算 | 未恢复，仅有第4节理论共同上界 |
| 历史任务数分布 | min11，P50=27，P90=36，P95=39，max56；全train最大59属另一范围 |

不重新运行TaskGenerator、不重采样、不用Informer替代、不由总体直方图摊派、不伪造SHA。缺文件即停止恢复。

### 6.3 未来保存规范，仅建议

每个不可覆盖run_id保存manifest.json、snapshots.jsonl、paired_results.jsonl。manifest记数据/模型/代码/拓扑/参数指纹、单位、时窗、taskseed、GA主种子/派生协议、参考策略、c(0)、命名域及审批。

每槽保存完整六字段Task、当前车ID/实际XY、源秒/槽、边缘/Cloud/UAV位置高度、完整二元缓存、服务大小容量、通信与链路版本、正参考映射、完整合法节点标签及固定/可变判定。离线全文件不可成为在线未来输入。

配对结果保存snapshot_id/同一任务摘要、方案/参数、卸载、CPU与时延、全量/增量计数、有效种子、耗时与失败原因。分别记文件SHA和规范内容SHA及版本，原子写完才标complete。旧批次丢失时另行授权生成新ID批次，不覆盖或冒称旧9951批次；本轮不生成任何新任务制品。

## 7. 正式配置现状及待确认物理候选

| 类别 | 已正式配置 | 仍缺内容 |
| --- | --- | --- |
| 拓扑/缓存 | 9 RSU、3 UAV；服务1—10各13.76×10^9bit；RSU/UAV容量82.56/68.8×10^9bit；背包生成RSU1—6/UAV1—5 | 原实验逐槽缓存/合法域制品缺失，c(0)生成机制可复用 |
| CPU | 每RSU12×10^9、每UAV6×10^9cycle/s | Cloud单任务有效频率null，不复制边缘值 |
| 地面/车辆 | β_g=10^-4、α_g=4、P_v=0.2W、RSU半径300m | 每接收节点带宽和对应带宽噪声null，不取平均带宽 |
| UAV静态几何 | 原始XY已配 | 高度及最大三维通信距离null，静态GA合法域也不能完整确定 |
| 空地 | 式(23)—(27)接口已实现 | β_L/α_L/β_N/α_N/η1/η2为null |
| GA/参考 | 随机协议v2、normalized_reference默认 | 10参数、参考策略/值尚未批准 |
| 联合运行 | 模块代码和调用链存在 | 事件/效用/成本/训练统计/权重/回合/运动未齐备 |

以下是已有《正式基准参数联合可行性核验报告》的**未批准候选**，不是可直接搬入配置的正式值：

| 缺项 | 候选及来源 | 需确认内容 |
| --- | --- | --- |
| B/噪声 | 中心20MHz、10/40MHz为项目实验假设；20MHz时−100dBm=10^-13W，PSD=5×10^-21W/Hz；DHMA p12 RSU10MHz/UAV8MHz属另一文献参考组 | 场景/接收机依据及带宽内噪声一致缩放，当前null |
| 空地六参数 | Joint Optimization of Trajectory Control…Multi-UAV-Assisted IoV，p13表I/p5式(15)—(18)：f_c2.4GHz，环境9.61/0.16，状态损耗1/20dB；按模型2映射α_L=α_N=2，β_L≈7.84872648×10^-5、β_N≈9.88096121×10^-7 | 条件传播参数向A1的映射非实测，仍需确认；执行模型2线性平均 |
| H/d_com | 50m为文献范围内高度；190.525589m由道路单元水平半对角线与50m合成 | 几何候选非设备规格，共同确认覆盖与d_com>H |
| Cloud W/R_c | 20GHz/500Mbps项目假设；10/20/40GHz及100/500/1000Mbps敏感性候选 | 无真实硬件依据，不写成论文直接Cloud参数 |
| 仅联合系统成本/安全 | R_back0.1/0.5/1Gbps为等效下载假设（DHMA相邻RSU链路不是仓库下载实测）；d_min10/20/30m为实验几何候选；ξ/E_ref/T_ca_ref尚无正式值 | 独立固定上层GA不依赖它们，不能填默认数消诊断 |

以上仅引用既有参数研究，不重复开展文献综述或本轮物理计算。该候选固定最近节点策略曾有远近效应尾部，它不是GA结果；不能宣称本轮证明候选可行或通过提高CPU解决。正式JSON保持原值。

## 8. 103条诊断逐项分类

详见同目录《GA-KKT正式运行阻塞项清单.md》。接口只返回字符串，无原生diagnostic_id；RUN-001…103由报告按返回顺序分配，原文完整保留。

| 类别 | 原生错误数 | 实际语义 |
| --- | ---: | --- |
| A，当前9+3场景独立GA阻塞 | 59 | GA20报文对应10字段；参考1；B/噪声24；UAV高度/范围6；Cloud2；空地6 |
| B，原批次配对额外阻塞 | 0 | validate不检查历史批次；另列B-DATA-01、B-SNAPSHOT-02、B-PAIR-03 |
| C，仅额外阻止完整联合运行 | 44 | MAPPO网络/事件/权重/种子、前瞻场景/控制、特征统计、回合、d_min、缓存/移动成本、下载速率、正式模型制品 |
| D，非阻塞错误 | 0 | 不为减少数字而增加修复 |
| D，非阻塞警告 | 1 | A1仍development_candidate；技术开发运行不因该警告被拒，但未获正式交通验收 |

分类以独立GA冻结当前缓存与位置、目标式(99)为范围；A也阻止配对/完整系统，B为额外复现条件，C不是独立GA输入。不通过完整validate不能反推GA底层必须先有Actor/Informer。

重复及派生：RUN-023…032重复013…022十个GA字段；003/006/011为字段缺失造成的构造失败；098重复041的d_min；101重复040的空回合。12节点的独立字段保留，不自动强制其值相同。不能把103报文当103个独立科学参数。

system.data.feature_statistics_id关联MAPPO特征统计/策略兼容，不得复制Informer XY统计ID；frozen=true只能描述真实统计冻结事实。节点总物理磁盘及边缘node_transmit_power_w并非模型服务预算或车辆上行必需；Cloud无新增共享CPU或固定额外回传时延待填项。

## 9. 独立GA条件及四种就绪状态

| 最低条件 | 当前状态 | 缺失影响 |
| --- | --- | --- |
| 代码导入、参数及遗传操作结构 | 本轮必要检查通过，含P2/Ne1 | 不阻止代码层状态一 |
| 批准的10个GA参数 | 正式null；候选未批准 | 二/三/四 |
| 随机协议、主种子、实际身份 | 协议已明确，主种子/回合身份需冻结 | 二/三/四 |
| 正参考映射及策略 | 来源与数值未确定 | 一般模式二/三/四 |
| 通信/固定几何 | B/噪声、空地、高度/范围缺失 | 二/三/四 |
| 节点CPU | 边缘已配，Cloud缺失 | 二/三/四 |
| 缓存及合法集合 | c(0)/容量机制已有；几何缺项阻止完整资格判定 | 二/三/四 |
| 可复现任务数据 | 原9951未找回；当前未新建快照 | 原批次三；实际二也需真实输入快照 |
| 完整/增量参数一致 | 同evaluator/references，已实现；实际值待冻结 | 无新增算法结构问题 |
| 效用/事件/成本/模型制品/完整回合 | C类多项未齐 | 四，不影响固定上层独立GA |

| 状态 | 结论 |
| --- | --- |
| 一，GA代码可以初始化 | **条件化代码层面是**：可导入，给定合法参数可构造对象/算子；**当前正式配置创建可求解实例否** |
| 二，正式单快照独立求解 | **否**：待参数批准、正参考、真实Task/cache/几何与通信/Cloud齐备；不用先训练MAPPO/Informer |
| 三，原360槽配对实验 | **否**：还缺原Task/快照、摘要验证、逐槽域与配对manifest |
| 四，三时间尺度完整系统 | **否**：还缺C类真实参数/制品及完整回合；正式评价还需满足数据用途/验收 |

已有uniform_raw_delay是条件化研究模式，不是绕过参考选择。只有明确统一特例及证据后才可按已有raw_membership_exact等规范研究未知T0下的原始秒数；结果不能直接进入要求归一化值的正式效用。当前uniform_reference_confirmed=false、evidence=null，未启用raw；一般正式路径仍需正映射。

## 10. 本轮必要检查实际结果

Python均用Conda adaptive_cache_mec解释器C:\software\Anaconda_envs\envs\adaptive_cache_mec\python.exe -B，工作目录为本项目。没有新测试脚本。

| 单独检查 | 实际结果 |
| --- | --- |
| A/B/C参数 | 现有GAParameters.issues均返回空，未加载为正式配置 |
| 精英边界 | P2/Ne1通过；Ne0、Ne=P、P1仍拒绝 |
| P2算子兼容 | 内存两染色体，用原uniform_crossover及与主循环相同的全种群锦标赛/截断，保留1精英后补足2个个体；不调用求解器 |
| Python语法 | 修改后的offloading_ga.py AST解析通过 |
| 修复前后run验证 | 同序同文103错误、1警告；ready=False、prepared=None，无新增报文 |
| 任务/搜索哨兵 | validate期间TaskGenerator.generate_slot_tasks及solve_task_offloading_ga设拒绝调用哨兵，均未触发 |
| 来源版本 | S1/S2/S3文件指纹与来源表一致；模型2指纹一致 |
| 原批次恢复 | 无可完整核验的候选文件，不报告SHA成功 |
| 交付/保护 | v2 JSON可解析，诊断103项齐全；正式配置不变，源码仅精英额外下界两行删除，旧候选仅元数据同步 |

未运行GA种群搜索、真实环境推进、完整A1仿真、训练或生产校准。没有创建临时模型、数据、测试脚本或本次字节码缓存；不删除原有缓存/项目资料。历史算法测试不冒充本轮执行。

## 11. 需要确认事项与后续顺序

须确认：GA主方案/预算/种子；R-A/B/C及参考来源；B/噪声/空地/高度/范围/Cloud候选；原任务实际保存位置或未保存事实；后续新批次及配对协议；完整系统权重/触发/成本/能耗和模型训练计划。

1. 确认参考策略、物理候选及GA预算，仅批准项写入既有唯一入口；异构方案取得数据依据后再最小扩展provider。
2. 优先取得原任务和快照、验证规范摘要；确实未保存则明确不可恢复，另行授权新ID批次及不可覆盖manifest，不能同种子重生成冒称原批次。
3. 冻结参数后，R-A在独立calibration_1h按固定策略正式校准；R-B/C先定相对来源及前瞻合成任务参考规则。
4. 保存完整真实单快照，另行授权小规模独立GA、完整/增量计数与数值/尾部检查，再安排360槽配对及实际预算。
5. 完整系统另补C类：MAPPO统计/正式策略、Informer训练及样本选择确认、事件/效用/成本/运动/完整回合；按模式validate后才开展获授权运行。

**本轮三份交付完成后停止。明确运行条件不等于正式启动条件已经齐备。**
