# GA-KKT完整代码实现与遗留问题处理报告

日期：2026-12-02（Asia/Shanghai）。项目：`C:\Users\tangning\Desktop\code\adaptive_cache_mec`。Python环境：Conda `adaptive_cache_mec`，所有Python命令均使用该环境的 `python -B`。

**已完成本轮GA-KKT双模式核心代码、结果尺度和系统适配、版本化随机种子接口及必要确定性检查。没有运行GA种群搜索、训练或完整仿真，不能将代码完成解释为卸载性能已验证。**

三个遗留问题的处理结论：

1. **T0约定已核实并保留执行门禁**：最新模型2支持一般逐任务T_v_ref(t)，没有明确将所有任务固定为统一T0；原始模式只作为明确声明统一特例的条件接口，正式配置未启用。
2. **种子生命周期已实现v2**：以GA主种子和快照身份在独立命名域派生，实际卸载和前瞻GA分域，旧v1保留用于明确兼容。
3. **360槽逐任务恢复未成功，按指令停止该项统计**：已有文件缺少原逐任务服务标签/记录，不能验证原批次摘要或恢复逐槽基因分布；未重跑任务生成器，未编造统计。

唯一数学依据：根目录最新37页《模型2.pdf》，SHA256：
`d26db3bc0c5a9aa914cad492872f4898caac6f1c99213ee7bed0da7260c6dd66`。
重点核对PDF p9式(35)—(37)、p25式(93)—(95)、p26式(99)—(100)及后续节点增量公式/算法2。模型文件未修改。

## 1. 本次实际修改文件

| 文件 | 本轮修改职责 |
| --- | --- |
| `cpu_kkt.py` | ReferenceTimePolicy与显式参数门禁；一般归一化/统一原始CPU分配；R、A、两类乘子和归一化就绪状态分开 |
| `offloading_ga.py` | GA参数约束；全量/增量共同尺度；有单位的结果字段；系统归一化适配门禁；GA随机协议和快照种子接口 |
| `system_configuration.py` | 读取并检查ga_reference_policy、ga_randomness；将已验证接口传入系统构造，不从候选报告加载参数 |
| `simulation_runner.py` | 传递模式/随机协议/回合身份；日志分别记录原始秒数、归一化值、搜索尺度和种子元数据 |
| `uav_mobility_controller.py` | 仅run_joint_slot适配：推进环境前检查T0/身份；实际GA调用参数及归一化结果门禁 |
| `uav_target_optimizer.py` | 仅前瞻接口适配：传递模式、GA独立种子子域，拒绝未归一化结果进入预测效用 |
| `config/uav_control_parameters.json` | 只增加模式和随机协议接口字段；GA参数、T0、其他原有参数值及状态不变 |

没有修改 `communication_model.py`、`task_generation.py`、`parameter_initialization.py`、LSTM-MAPPO网络/训练/缓存算法、Informer、节点拓扑、A1原始数据、cankao或历史报告。UAV目标候选生成、联合轨迹约束、事件条件和速度控制算法未改变。

新增交付仅为本报告。现有 `reports/GA参数候选配置.json` 中A/B/C及 `candidate_not_approved` 状态原样保留，未将B写入正式配置。

## 2. GA-KKT完整调用链

### 2.1 参数与正式执行入口

```text
system_configuration.load_configuration()
  → config/system_run_parameters.json 的关联文件
  → uav.forward_evaluation.ga_parameters
  → GAParameters / issues()
  → load_ga_reference_policy() / load_ga_randomness()
  → validate_configuration()
  → IntegratedSystem.new_episode()
  → EpisodeComponents / ForwardEvaluationParameters
  → run_complete_episode()
  → run_joint_slot()
      → 构造当前task_id参考映射与快照身份
      → solve_task_offloading_ga()
      → normalized_fitness_for_system()
      → cache_runner.finish_slot()
      → 原system_utility及事件区间奖励/GAE
```

完整系统仍需要正式正参考值。run_joint_slot在environment.step之前检查参考时间；缺T0不会先产生任务或推进当前环境。新快照协议缺少必要身份前缀时同样提前拒绝。

### 2.2 评价及输出

```text
solve_task_offloading_ga()
  → build_legal_node_sets()
  → FitnessEvaluator.parameter_issues()/prepare()
  → initialize_population() / 原遗传操作（本轮未执行搜索）
  → FitnessEvaluator.evaluate()
      → 完整task_id分配转vehicle_id分配
      → 原CommunicationModel重算同节点干扰/速率
      → solve_kkt_cpu_allocation()
      → _assemble() / _node_summary()
      → _fitness_state()
  → evaluate_directed_mutation_delta()
      → 只重算源、目标接收节点全部成员
      → commit_directed_mutation() 共用_fitness_state()
  → 保留同一个历史最优状态及已计算结果
  → GAResult：归一化best_fitness与原始秒数字段分开
```

合法节点、Cloud资格、通信干扰集合和任务独立时隙生命周期沿用现有实现。节点替换是在同一快照内变更候选方案标签，不是跨时隙任务迁移。

## 3. CPU-KKT两种参考时延模式

### 3.1 显式ReferenceTimePolicy

字段：

- `mode`：`normalized_reference` 或 `uniform_raw_delay`；
- `uniform_reference_confirmed`：明确布尔声明；
- `uniform_reference_evidence`：原始模式必需的非空依据说明；
- `raw_aggregate_check`：原始模式的显式检查规范。

`reference_context()`验证模式、任务键和参考映射。不会根据T0是否缺失切换模式。为兼容已有低层调用，省略policy对象只表示固定的旧归一化模式，**不是“无T0则原始”**；正式配置读取则要求mode字段明确存在。

### 3.2 模式A：一般归一化参考时延

保留模型2一般形式：
`a_i=sqrt(L_i/T_i_ref)`，
`A_m=Σa_i`，
`w_i=a_i/A_m`。

逐任务参考值可以不同，CPU份额仍按一般公式计算；原A_m、归一化拉格朗日乘子、normalized_compute_delay及参考值校验保留原数学含义。空节点不计算比值，未选中份额为零。

### 3.3 模式B：统一参考值下的原始秒数

仅当policy明确声明统一约定且具有依据时，才允许：
`r_i=sqrt(L_i)`，
`R_m=Σr_i`，
`w_i=r_i/R_m`。

`_allocate_uniform_raw()`复用现有任务分组和频率校验。若同时提供参考映射，必须覆盖当前全部任务、全部为正且完全相同；异构参考值或部分映射被拒绝。不能传一部分参考值后把缺失部分猜成相同T0。

新增字段：

- NodeCPUResult.raw_R_m：原始R；
- NodeCPUResult.raw_lagrange_multiplier：原始CPU成本目标对应的R²/W；
- EdgeCPUAllocation.reference_policy及KKTCPUResult.reference_mode：显式模式元数据。

未知T0时：

- 原始份额/分配频率/计算时延可以就绪；
- A_m、归一化拉格朗日乘子、reference_time_s和normalized_compute_delay为None；
- normalized_delays_ready、lagrange_multipliers_ready为False，缺参考值诊断保留；
- 不把R写进A_m，也不把原始乘子冒充归一化乘子。

已知共同T0时，显式转换：
`A_m=R_m/sqrt(T0)`；
`λ_norm=R_m²/(W_m T0)`；
`T_cmp_norm=T_cmp/T0`。
没有在任何正式路径填入临时1s。

## 4. 完整评价、增量评价与遗传机制

### 4.1 两套成本字段，不复用旧字段隐含单位

NodeEvaluation：

- cost：原归一化节点成本，T0未知时不可用；
- raw_cost_s：节点原始上传加计算成本，单位秒；
- A_m和raw_R_m分别存储。

FitnessEvaluation：

- fitness：原归一化平均完成时延；
- mean_completion_delay_s：原始平均完成时延；
- cloud_cost：归一化Cloud完成时延和；
- cloud_raw_cost_s：原始Cloud完成时延和；
- objective_scale：明确搜索使用哪一个尺度；
- objective_value属性：按该尺度取值供内部比较，不改变上述公开字段含义。

原始模式：
`J_raw_m=Σ_iD_i/R_im+R_m²/W_m`；
`μ=(Σ_mJ_raw_m+Cloud_raw)/V`。
一般模式继续使用原归一化节点公式，同时由实际CPU份额核算原始秒数；异构参考值时不会错误使用sqrt(L)替换CPU分配。

### 4.2 全量与增量统一

`_fitness_state()`统一完成全量评价和增量提交的汇总，保持相同V分母和Cloud项。每次节点替换仅重算源/目标节点的成员、通信与CPU；其他节点和Cloud保持原值。

MutationDelta：

- delta_fitness保持归一化增量含义，未知T0为None；
- delta_mean_delay_s保存原始均值增量；
- objective_scale与完整状态一致；
- objective_delta供定向变异按相同尺度比较。

提交另一种尺度的候选会被拒绝。不存在只改全评、仍按旧尺度计算delta的混用路径。

### 4.3 未改变的搜索机制

保留原合法随机初始化/可修复历史标签、固定二元锦标赛、均匀交叉、随机可行变异、预算内无放回定向候选、无负增量时的随机回退、精英原样保留、严格小于比较和无改善提前停止。

GAParameters现在按本轮要求执行 **2≤elite_count<population_size**。这是本轮接口约束收紧，原模型算法参数下界为1；没有伪称模型原文已经要求2。历史报告/候选未改，旧elite_count=1调用会明确拒绝，不自动改值。

归一化模式搜索目标仍是F；原始模式的目标是μ，有限搜索不保证全局最优。本轮没有运行种群迭代或宣称搜索轨迹/性能已经验证。

## 5. GA参数配置接口

10个参数仍由现有GAParameters独立接收：
population_size、max_generations、crossover_probability、random_mutation_probability、directed_mutation_probability、elite_count、directed_candidate_budget、directed_gene_budget、no_improvement_generations、random_seed。

检查内容：

- P≥2、迭代与停止代数/预算为正整数；结合2≤N_e<P，P=2不可能构成完整合法组合；
- 三种概率为有限数且位于[0,1]；
- random_seed为明确整数，拒绝bool；
- 未配置字段仍列为缺失，不提供静默默认。

正式配置本轮仅新增：

```json
"ga_reference_policy": {
  "mode": "normalized_reference",
  "uniform_reference_confirmed": false,
  "uniform_reference_evidence": null,
  "raw_aggregate_check": null
},
"ga_randomness": {
  "protocol": "snapshot_sha256_v2",
  "namespace": "model2.ga.actual"
}
```

`ga_parameters`仍为null，`reference_time_s`仍为null，原status等值不变。按原换行符在内存移除这两个新增块后，文件SHA256与本轮修改前完全相同，证明未夹带其他参数变化。

候选A/B/C仍位于reports、为candidate_not_approved；正式加载器没有指向该报告JSON，也未自动采用主种子2792577498。测试仅读取候选作参数约束检查和独立哈希协议检查。

历史候选JSON的code_constraints.elite_count_minimum=1记录的是上一阶段代码现状，candidate_constraints的下界已是2。为遵守保留历史制品的要求，本轮没有改写该历史记录；当前运行校验以GAParameters.issues()的2为准，三套候选的2/4/6均通过。

## 6. GAResult与系统效用适配

### 6.1 公开结果字段

| 字段 | 一般模式 | 原始模式且T0已知 | 原始模式且T0未知 |
| --- | --- | --- | --- |
| best_fitness / evaluation.fitness | 归一化值 | 由明确参考值转换的归一化值 | None |
| best_mean_completion_delay_s | 原始秒数 | 原始秒数 | 原始秒数 |
| objective_scale | normalized_mean_completion_delay | mean_completion_delay_s | mean_completion_delay_s |
| best_objective_value | 归一化搜索值 | 原始秒数搜索值 | 原始秒数搜索值 |
| best_fitness_history | 归一化历史 | 归一化历史 | 空元组，表示未获得该尺度 |
| objective_history | 带明确尺度的搜索历史 | 原始搜索历史 | 原始搜索历史 |
| mean_delay_history_s | 原始时延历史 | 原始时延历史 | 原始时延历史 |
| normalization_missing_parameters | 按实际结果 | 按实际结果 | 包含T0 |

独立原始结果使用evaluated_raw_delay/optimized_raw_delay等状态，与归一化值是否可用区分。无活动任务、资格未知、缺参数等已有状态保留。返回的是保留最优个体的已计算结果，不追加搜索或省掉Cloud。

### 6.2 系统边界

`normalized_fitness_for_system()`只接受best_fitness与逐任务归一化结果均可用的状态，逐任务核对CPU结果中的正reference_time_s、原始完成秒数/参考值与归一化字段，再核对均值，随后返回归一化数。缺参考值时明确报出缺项；即使把原始秒数同时伪标到fitness和归一化字段，也不能绕过参考值检查。

已知T0的原始计算在FitnessEvaluator的显式参考上下文中完成原始→归一化转换；系统边界再校验该值。这个边界不猜测T0，也不为未知T0的结果偷填常数。

实际调用点全部接入：

- run_joint_slot在调用cache_runner.finish_slot前取经过门禁的归一化值；
- ForwardEvaluator.evaluate只把经过门禁的归一化值加入UAV前瞻效用；
- SlotTrace.complete检查归一化结果后分别记录mean_completion_delay_s、normalized_mean_delay与GA目标尺度。

缺T0的正式系统在environment.step之前就拒绝。即使错误的求解器返回了原始结果，主循环与前瞻也会在奖励/预测效用汇总前拒绝。

`cache_mappo_training.py`和`cache_lstm_mappo.py`没有修改；原系统效用仍为：
`G=α_HH−α_T μ/T0−β_ca C_ca−β_q C_q`。
缓存成本参考T_ca_ref和移动参考能耗不与T0混用。没有改变MAPPO网络、PPO/GAE或缓存事件算法。

## 7. 数值检查、容差及门禁

| 检查 | 本轮处理 |
| --- | --- |
| 一般归一化A_m汇总 | 保留rel_tol=1e-10、abs_tol=1e-10及原归一化含义 |
| 接收功率汇总 | 保留rel_tol=1e-10、abs_tol=1e-12，单位W；不改实际干扰公式 |
| 原始模式且T0已知 | 必须显式选择normalized_equivalent；对R的abs_tol转换为1e-10×sqrt(T0)，相对容差不变 |
| 原始模式且T0未知 | 只有显式选择raw_membership_exact才可进入定向检查；否则抛EvaluationUnavailable |
| 无明示原始检查规范的GA | 当p_d>0需要定向变异时，搜索前就返回parameters_missing，不初始化种群 |
| 实际归一化输出一致性 | 系统适配器沿用现有日志尺度的rel/abs=1e-9检查；不新增搜索改善阈值 |

raw_membership_exact是**新的明确原始尺度规范**：按节点任务成员重新计算Σsqrt(L)，与旧/新状态保存的raw_R_m做精确相等检查；不使用“总量减单项”结果当成唯一重建依据，不引入未经确定的绝对容差。该规范须显式选择，当前正式字段仍null；它不声称与未知T0时原abs_tol检查具有相同接受集合。

上述数值规范门禁作用于定向增量检查及p_d>0的搜索。已知T0时拒绝用raw_membership_exact替代归一化等价规范；未知T0时，normalized_equivalent也不能假装可转换。固定方案全量评价/CPU分配直接重建聚合，不执行本来不存在的增量一致性断言。

实数排序等价不保证所有浮点输入逐位搜索轨迹相同。严格改善/停止结构未增加epsilon，保留既有比较机制；本轮没有用截断、最小速率或干扰修正改变目标。

## 8. 第二阶段遗留一：T0数学约定核实

本轮在核心/系统接口完成后重新读取最新模型：

| 位置 | 原文数学含义 | 对接口的结论 |
| --- | --- | --- |
| PDF p9式(35)及后说明 | 给定T_v_ref(t)>0，独立于当前决策，非截止期限 | 允许一般逐任务正参考值；未规定全部统一 |
| PDF p25式(93) | a_v=sqrt(L_v/T_v_ref)，w=a_v/A_m | 一般模式必须保留任务权重 |
| PDF p26式(99)—(100) | 完整归一化平均完成时延含边缘/Cloud项 | 不能从系统最终F中无条件去掉参考值 |

统一T_v_ref(t)=T0是一般模型的一个合法特例，但最新PDF没有明确将其固定为本项目全部任务的强制设置。先前项目报告或代码采用单一参数接口，不替代数学材料对这一实验特例的正式确认。

因此：

- 一般归一化模式正式保留；
- 条件原始模式代码完整实现；
- **正式配置uniform_reference_confirmed=false、evidence=null，原始模式执行门禁未解除**；
- 只有正式材料/用户明确确认采用统一特例，并明确数值检查规范后，才可显式启用；异构参考输入必须拒绝原始模式；
- 本轮未修改PDF、未自行补充业务优先级或统一假设，也未计算正式T0。

若后续选择一般异构参考值，应传完整逐任务映射；原低层CPU/GA接口继续支持。完整系统既有单一reference_time_s配置仍待确认/校准，不因本轮代码完成自动获得数值。

## 9. 第二阶段遗留二：随机种子生命周期

### 9.1 原协议与新协议

旧per_call_v1：每次solve在参数检查通过后创建random.Random(ga_parameters.random_seed)，各次求解重新设置，没有跨槽共享的持续随机流。旧前瞻的stream_seed派生分支保留在显式v1兼容路径中，历史报告和候选主种子记录不改。

新snapshot_sha256_v2：

1. GA拥有独立主种子，仍由GAParameters.random_seed提供；
2. 快照身份包含dataset_id、topology_id、episode_id、slot、source_time_s；
3. 时间戳规范为float，避免同一601与601.0被当成不同身份；
4. 对协议版本、命名域、主种子、规范JSON身份做SHA256，取前8字节big-endian整数；
5. 每次solve构造独立Random(派生种子)，不是复用其他模块全局随机数。

`ga_snapshot_identity()`、`validate_ga_identity_context()`、`derive_ga_seed()`负责类型、身份和派生验证。身份前缀缺失时不推进环境/前瞻任务。

### 9.2 实际卸载与前瞻隔离

- 实际GA域：model2.ga.actual；
- 新前瞻GA域：model2.ga.actual.lookahead，额外包含control_slot、scenario、prediction_step；
- 前瞻GA使用自身GA主种子，**不再在v2把UAV任务场景主种子当GA主种子**；
- 前瞻TaskGenerator已有随机流算法未改；
- A/B/C参数、候选目标位置不进入GA快照派生载荷，同一身份和同一主种子得到相同派生种子；不同预算的随机数消耗顺序仍可能不同。

回合身份由既有split_id/task_seed/torch_seed组成，与数据和拓扑身份一起防止不同实验窗口混流。日志新增协议、主种子、有效种子、十六进制有效种子和快照身份；十六进制字段避免某些JSON客户端对大整数的精度损失。

2792577498只是既有候选主种子，本轮没有写入正式配置。未开展种子性能筛选。使用已有360槽身份进行的纯哈希检查得到360个互异且可重复的种子；没有运行360次GA或生成任务。

## 10. 第二阶段遗留三：360槽数据恢复

查找范围为现有项目reports、tmp、结果目录是否存在及data/model2_preparation中的任务/卸载/JSONL/数组等中间制品，没有扩大为全工程审计。

实际找到的相关内容：

- 既有报告及候选JSON：有任务总量、服务计数、原批次SHA256、聚合合法域直方图、360个任务数量/时隙身份；
- candidate.search_space.per_snapshot中仅首槽有N_d=25等已知信息，另外359槽N_d为null；
- Informer train/development数组和XY统计属于轨迹监督数据，不是任务样本；本轮未拿它们恢复任务；
- 原始轨迹/车辆数量也不包含这批随机服务标签，不能反推出完整任务序列。

**没有找到可用于验证以下原摘要的完整逐任务记录：**
`d62baab707d6e730247877ff1775cd8ecb4badb5d5ade99ce2acdd04ffdd1333`。

已知9951任务、7919可变基因、2032固定Cloud及十类计数仍为历史准确汇总，但不能代替逐任务内容校验。没有从SHA256反推任务，没有重新运行TaskGenerator，没有重采样，也没有用总体直方图摊派每槽分布。

因此按本轮指令**停止该项恢复统计**：

- 每槽N_d、其P50/P90/P95/真实最大值：不能补齐；
- 每槽逐基因合法域和实际Ω：不能补齐；
- 实际最大Ω及对应快照：不能补齐；
- 三方案逐槽精确评价预算：不能从现有材料恢复。

保留已有理论预算和汇总，不伪造新逐槽表。后续若提供真实原任务/合法域制品，须先验证原SHA256、9951总量和服务计数，再恢复这些统计；本轮没有宣称摘要验证成功。

## 11. 必要确定性检查及实际结果

没有新增测试文件；全部使用内存算例/现有接口，Python -B执行。测试任务为直接构造的4个fixture Task，使用现有task_parameters计算D/L，两个fixture RSU和固定Cloud；不读取或重生成A1任务批次。

**测试参考9s仅用于合成算例的数学等价检查，不是生产T0或校准结果，未写入配置、未用于正式GA搜索。**

| 检查 | 实际结果 |
| --- | --- |
| 模式门禁 | 原始模式无统一声明/依据拒绝；异构参考、非法参考拒绝；默认一般模式缺refs不自动切raw |
| KKT份额 | 一般统一参考、原始已知参考、原始未知参考份额/原始计算时延一致；节点CPU份额合计在浮点精度内为1 |
| 一般异构参考 | [3,7,11,13]秒fixture按sqrt(L/Tref)计算，完整与增量一致，不错误简化sqrt(L) |
| 完整/增量 | 四种参考场景各2次节点替换，共8组；包含源节点移空，与全量独立重算一致 |
| 空目标节点 | 四种场景另各1组，共4组；空目标接收新任务后全量/增量一致 |
| 原始/归一化转换 | fixture原始平均8.888997981481692s；已知9s时F=μ/9；未知时fitness、A、归一化乘子及逐任务归一化字段为None |
| Cloud保留 | f10 fixture固定Cloud，原始D/Rc+L/Wc=0.017408s；节点替换后Cloud项不变 |
| 数值规范 | 已知9s的R绝对容差为3×10^-10；未知规范未选择时拒绝定向搜索，且搜索入口在完整/增量评价0次时返回缺参 |
| 原始精确重建 | 人为将raw_R_m变为相邻浮点数，精确成员重建检查明确拒绝 |
| GA参数/配置 | A/B/C各10字段经现有issues检查通过；非法概率、预算、种子bool、elite=1或elite=P等拒绝；正式参数仍null |
| 随机协议 | 360个既有身份只作哈希，360个派生种子可重复且互异；三方案同一身份同种子；实际/前瞻分域不同；旧v1仍返回原参数种子 |
| 系统单位门禁 | 用mock求解器返回未归一化结果，实际run_joint_slot在MAPPO finish_slot/位置提交前拒绝；前瞻评价拒绝且不写得分缓存 |
| 伪标单位拒绝 | 将原始秒数同时伪写到fitness和归一化字段，系统适配器仍因缺少逐任务正参考值而拒绝 |
| 提前门禁 | 缺T0时environment.step不调用；缺快照身份时也在环境/前瞻TaskGenerator调用前拒绝 |
| 输出/语法 | 修改Python文件AST解析通过；新数据类经现有json_value可序列化，None/单位分别保留 |

12组节点替换对照使用rel/abs=5×10^-12作为**测试断言**，没有把它写入GA改善或运行容差。原严格比较/停止逻辑没有新增阈值。

主循环/前瞻检查使用有限mock接口，不是完整系统真实运行或性能验证。求解器种群入口有哨兵，测试没有进入initialize_population或执行完整GA搜索。

## 12. 正式validate、保护范围和清理

实际调用现有 `validate_configuration(..., mode='run')`：

- 新增模式与随机协议配置解析通过，没有相关新字段诊断；
- formal_start_ready=False，prepared=None；
- 当前汇总 **103条诊断**，不是103个独立科学参数；
- 包括10个GA字段缺失、统一reference_time_s缺失以及其他既有物理/成本/模型制品/执行配置缺项；
- 缓存节点的cache_update.reference_time_s是T_ca_ref，不混称T0或额外GA参数；
- A1仍警告development_candidate，未升级正式验收。

该validate执行时对TaskGenerator.generate_slot_tasks和GA求解器设置了拒绝调用哨兵，均未调用。没有启动真实环境时隙、训练或正式GA计算。

保护检查：

- 本轮只修改第1节列出的6个Python文件和1个JSON；
- 通信、任务生成、缓存/MAPPO、Informer、节点拓扑、模型2以及所有历史reports文件按修改前SHA256核对；
- 候选JSON及旧报告保留原内容；
- uav_control_parameters.json只新增两块接口字段，原字段及原CRLF格式保留；
- 未创建临时模型、数据、测试脚本或测试结果目录；未生成Python字节码缓存，无本次临时产物需要保留。

## 13. 当前就绪状态与未解决原因

| 类别 | 状态 |
| --- | --- |
| GA-KKT双模式代码 | **已完成**，含一般异构支持、统一条件模式、两类尺度和CPU返回值 |
| 全量/增量及系统单位边界 | **已完成并通过本轮确定性检查** |
| GA参数与随机协议接口 | **已完成并检查**；新协议可复现，保留旧协议记录 |
| A/B/C参数及主种子 | **尚未批准**，未自动采用B |
| 统一T0正式约定 | 最新PDF未明确固定统一值，**原始模式正式门禁保留** |
| T0正式数值 | 未独立校准，正式效用仍需该值 |
| 原始未知T0数值检查规范 | 已实现显式raw_membership_exact，正式字段null，**未自动启用** |
| 360槽逐任务恢复 | 缺完整记录，**按指令停止恢复**，没有伪造 |
| GA性能和收敛 | **未验证**，本轮禁止搜索 |
| 完整三时间尺度运行 | **未就绪**，既有103条诊断尚未解决 |

**是否具备独立GA代码条件：具备条件化实现，当前正式配置不具备直接启动条件。**

- 一般模式需要合法物理参数、完整正参考映射和经确认的GA参数；
- 原始模式还需要明确确认统一特例；若T0未知，包含定向搜索时必须显式选择已说明的原始检查规范；
- GA独立结果可以输出原始秒数，但不能自动视为正式归一化结果；
- 当前参数未批准、原始统一约定未确认、正式物理参数仍有缺失，本轮不启动搜索。

**是否具备完整系统联合运行条件：不具备。** 除独立GA条件外，仍需正式T0、效用/成本、事件和训练配置、模型制品与数据资格等；不能用原始μ直接代替μ/T0通过门禁。

后续应先确认数学/数值约定与GA候选参数，并取得需要的原任务制品或另行确定后续实验数据协议，再在单独授权任务中开展实际GA配对验证。不得覆盖原批次、修改历史结果或用新抽样冒充旧任务。

本轮代码、接口、遗留项处理和必要检查完成后停止，等待下一步指令。

