# GitHub 代码一次性修复第二轮差异审查

审查日期为 2026-12-07。比较对象是指定基准 d4880c93d87f4a3c0867d8fe05be1a21a42eca89 与当前工作区。证据来自 Git 差异、当前源码、上轮报告及其已有诊断输出。本轮仅做静态核对，未运行训练、SUMO、Informer 或新的验证用例。下文文件链接指向当前工作区源码。

## 一、Git 状态

| 项目 | 实际状态 |
| --- | --- |
| 当前分支 | main |
| 本地 HEAD | d4880c93d87f4a3c0867d8fe05be1a21a42eca89 |
| GitHub main | d4880c93d87f4a3c0867d8fe05be1a21a42eca89，已用 git ls-remote 查询实际远程引用 |
| 提交差异 | 本地独有 0，远程独有 0 |
| 远程 | origin → https://github.com/tangningningning/tangtest |
| 暂存区 | 空 |
| 已跟踪工作区差异 | 11 个 Python 源文件，新增 401 行、删除 346 行 |
| 实际修复范围 | 上轮 11 个源码差异，另有 1 份未跟踪修复报告，共 12 个交付文件 |
| 未跟踪 | 审查前 137 个，其中包含上轮报告。交付时新增本审查报告，共 138 个。详见附录 |
| 空白差异检查 | git diff --check 通过 |

Git 能区分 HEAD、索引与工作区，但无法为已有未跟踪文件确认作者或产生时间。11 个源码文件与上轮报告所列范围一致。当前两端提交相同，因此 GitHub main 尚未包含这些工作区修复。 [上轮修复报告](GitHub代码问题一次性修复报告.md)

| 工作区文件 | 主要差异 |
| --- | --- |
| data/sumo/scenario_A_3x3/traffic/A1_10h/scripts/generate_A1_10h.py | 只读输入预检复用准备检查，静态检查工具版本 |
| network/network_topology.py | 正式 RSU 半径收紧为逐节点精确 300 m |
| simulation/simulation_environment.py | 保留 RSU 流行度推进，取消未提供权重的未来关联诊断 |
| simulation_runner.py | 实际卸载与前瞻诊断接线和输出区分 |
| training/mappo_checkpoint.py | 细化身份不一致的报错 |
| training/mappo_monitoring.py | 汇总候选、剪枝及贪心工作量 |
| uav/uav_candidate_screening.py | 组合搜索从单机和双机扩展至三机，细化搜索状态和重试计数 |
| uav/uav_mobility_controller.py | 实际与前瞻通信及参考时延一致性检查，细化前瞻诊断 |
| uav/uav_predictive_greedy.py | 统计完整 KKT、试分配和速率缓存使用 |
| uav/uav_screening_proxy.py | 上界分数缓存与计数，按最多 512 条淘汰整目标上界 |
| uav/uav_target_optimizer.py | 扩展前瞻结果及搜索诊断字段 |

## 二、三 UAV 联合搜索

1. **单机生成。** predicted_demand 先按最近 RSU 对预测车辆分区，计算随步数变化的区域需求和中心。candidate_targets 为每架 UAV 构造实际位置、旧目标及需求中心投影候选。投影使用一步和时域距离限制，_additional_targets 对活跃区域补充八方向的短步候选及局部、中距离、覆盖边界方向候选，随后按坐标精确去重。每轮以当轮联合目标为模板，只替换正在检查的 UAV 坐标。原地与可行旧目标先独立精评作为基准。 [候选生成](../uav/uav_target_optimizer.py#L35) · [基准](../uav/uav_candidate_screening.py#L245)
2. **代表选择。** _representatives 使用相对实际坐标的距离，分别在距一步以内、距半预测时域以内、其余距离档各取一个，上界可用者及较高上界优先。另从有上界的候选中选预期命中率最高、时延下界最低、移动成本最低的各一个。若全无可用上界，最多补三个尚未选中的候选。最后补一个与已选集合最分散的候选，空间补选优先考虑单机因间距失败但保留在池中的候选。以带 UAV 身份的完整目标键去重，每架至多七个。单机正收益并非入围条件。 [代表规则](../uav/uav_candidate_screening.py#L35)
3. **联合组合和分块。** _screen_round 用 combinations 选不同 UAV，再用 product 对对应代表坐标做笛卡尔积。三架都参与时，每轮最多 7³＝343 个三机联合目标。islice 每次取至多 64 个组合，逐个判断可行性和上界，在块内排序后继续处理下一块。实际 180 项分为 64、64、52；两两组合各自单独分块。64 约束单块处理量，代理几何缓存与精评缓存另有各自生命周期。 [实际循环](../uav/uav_candidate_screening.py#L69)
4. **几何与重复。** 单机先用全目标键跳过当前基准和相同坐标。各代表组已去重，新增坐标和当前该机目标不同，因此同轮同一 UAV 组合的笛卡尔积无重复，单机、双机、三机之间也不会因“未移动坐标”重复。跨轮次或上界回退可能访问相同联合目标，完整精评缓存按目标键复用。所有联合目标均由 joint_trajectory 检查速度与时域、区域、建筑净空、同步航段最小水平间距。单机仅因间距失败的部分候选可作为联合代表，进入双机或三机组合时重新检查整条联合轨迹。正式位置提交再次使用同一个连续间距判定，检查本次航段后更新实际位置。 [联合轨迹入口](../uav/uav_predictive_greedy.py#L162) · [几何约束](../uav/uav_mobility_controller.py#L38) · [实际位置提交](../simulation/simulation_environment.py#L1021)
5. **覆盖范围。** 枚举完整性适用于每轮生成的代表组。非代表坐标的三机组合、连续坐标域、协调轮数以外的后续邻域都没有遍历。单机间距例外也要通过代表选择才能参与组合。块内排序改变精评先后；精评以严格大于当前最好值更新，精确同分时先遇到者保留。协调达到上限时，代码区分已处理轮次与未遍历的后续邻域，并将全局最优证明固定为假。 [接受和停止](../uav/uav_candidate_screening.py#L275) · [完成状态](../uav/uav_candidate_screening.py#L185)

### 归档样本对账

证据为上轮对归档 batch-2-episode-3 槽 1 的实际输出。代表数量按 U0、U1、U2 分别为 5、6、6。双机 96＝5×6＋5×6＋6×6，三机 180＝5×6×6。上轮报告记录了组合总数，代表数量与重复数来自同次既有诊断明细。原归档用于读取冻结任务和预测坐标，修复后的回放计数来自上轮测量。 [上轮数据](GitHub代码问题一次性修复报告.md#三机搜索范围与验证结果)

| 候选类型 | 生成 | 重复跳过 | 几何失败 | 可行 |
| --- | ---: | ---: | ---: | ---: |
| 单机 | 266 | 3 | 0 | 263 |
| 双机 | 96 | 0 | 0 | 96 |
| 三机 | 180 | 0 | 0 | 180 |
| 合计 | 542 | 3 | 0 | 539 |

539 个可行候选均请求上界并在开始精评前剪枝，前缀剪枝 0、完整精评新候选 0、重复利用精评 0、未处理候选 0。基准精评另计。这里的「未处理候选」是尚未由精评或剪枝结算的可行候选，不能按「没有跑完整精评」理解。代码用 active 轮次汇总候选结果，代理和精评实际工作量可包含 superseded 轮次，回退存在时需要分别对账。 [计数归并](../uav/uav_candidate_screening.py#L185)

## 三、上界剪枝

### 3.1 上界的公式和资源条件

设预测步 h、场景 s 的任务 i 有传输量 D_i、计算量 C_i、服务参考时延 Tref_i；定义 d_i=D_i/Tref_i、c_i=C_i/Tref_i。节点 m 的 CPU 总频率为 F_m，带宽为 B_m。A_i 是该候选几何下覆盖、城市接入门限和二进制缓存均允许的边缘节点；C0 任务集合 C 为 A_i 为空的任务。代理和精评使用同一通信对象、按步几何、同一冻结任务和参考时延。期望命中率对每辆车通过接入资格且覆盖的所有边节点取服务并集，再求 Zipf 概率质量的车辆平均。精评用 hit_rates 计算同一类期望指标。 [合法域](../optimization/offloading_ga.py#L194) · [代理覆盖与命中](../uav/uav_screening_proxy.py#L107) · [精评](../uav/uav_predictive_greedy.py#L229) · [命中率函数](../training/cache_lstm_mappo.py#L261)

| 下界或效用项 | 公式和有效性 |
| --- | --- |
| 边缘独占下界 L_solo | 设 a_im=c_i/F_m，γ_im 为全带宽 SNR。节点有 k 个用户时，R_im(k)=(B_m/k)·min[log₂(1+kγ_im),谱效率上限]。对每个有边缘资格的任务取 min_{m∈A_i}[d_i/R_im(1)+a_im] 再求和。独占带宽与 CPU 给出每任务时延下界，允许多个任务各自假定独占只会放松约束。 [实现](../uav/uav_screening_proxy.py#L128) |
| 边缘资源对偶下界 L_dual | 对每个边缘任务取 min_{m∈A_i}{min_{1≤k≤V}[d_i/R_im(k)+λ_m/k]+2√(a_im·μ_m)} 再求和，最后减 Σ_m(λ_m+μ_m)。V 为该步车辆数。λ、μ 均非负。等分带宽份额总和与 CPU 份额总和各不超过 1，对最小化加入对应的非正约束项得到下界。放松单任务分组数及 CPU 份额 u>0 后，a/u+μu 的下确界为 2√(aμ)。代码按基准的节点成员增加一人时的上传增量选 λ，按基准 CPU 平方根和的平方选 μ。价格仅影响松紧，改变候选坐标后仍重算速率项。缺少适用价格或 SNR 时，节点项回退至独占项。 [价格](../uav/uav_screening_proxy.py#L80) · [对偶计算](../uav/uav_screening_proxy.py#L149) |
| 边缘唯一合法节点下界 L_forced | 令 F*_m 为只能到 m 的任务集，b_m 为其大小，q_m=Σ_{i∈F*_m}√a_im。固定任务的 CPU 下界项取 √a_im·q_m，其他合法任务取 a_im+2√a_im·q_m。对固定任务按至少 b_m 人算上传，其他任务按至少 b_m+1 人算上传，缺 SNR 时用独占上传。CPU 各项保留固定负载平方及其与可选负载的交叉项，省略的可选任务间交叉项非负。在固定每车发射功率和正交等分下，单车速率随人数非增，因此最少人数计算的上传时延保守。把上传与 CPU 项相加，对任务逐个取合法节点最小值后求和。 [实现](../uav/uav_screening_proxy.py#L191) · [CPU 闭式分配](../optimization/cpu_kkt.py#L444) |
| Cloud 下界 L_cloud | (Σ_{i∈C}√(d_i/S_cloud))²＋(Σ_{i∈C}√(c_i/F_cloud))²。C0 强制成员在共享上行与共享 CPU 各按平方根权重分配，两个独立容量约束下的最小总归一化时延可由 Cauchy 不等式得到。它只计算 A_i 为空的任务，三个边缘下界都排除此集合。对三个边缘下界取最大值仍为边缘下界，随后只加一次 Cloud 成本。 [组合下界](../uav/uav_screening_proxy.py#L191) · [Cloud 分配](../optimization/cloud_kkt.py#L54) |
| 运动成本与总上界 | 每步 D_LB(h)＝场景平均的 [max(L_solo,L_dual,L_forced)+L_cloud]/V。设 H(h) 为该步期望命中率，K_q(h)＝Σ_m ξ_m‖v_m(h−1)‖Δt/Eref_m。整目标上界为 Σ_h[α_H·H(h)−α_T·D_LB(h)−β_q·K_q(h)]。运动速度来自同一候选的联合轨迹，逐步计入每架 UAV 的实际预测航段；三机成本为三架各航段成本之和，同一步不重复扣除。预测段使用固定缓存，不发生预测内缓存切换。 [代理聚合](../uav/uav_screening_proxy.py#L245) · [运动成本](../uav/uav_mobility_controller.py#L146) · [精评聚合](../uav/uav_predictive_greedy.py#L250) |

数学推导在实数运算、任务与合法域一致、正交等分链路、C0 强制上云、容量和参考时延有效、时延权重非负等条件下统一适用于单机、双机和三机。_combined 会按各机实际预测坐标合并资格、服务并集及节点资源项，节点负载通过上述下界处理。它适用于本轮有限候选及既定评价模型。目标的完整预测时域实值仍由贪心卸载和 KKT 计算。

### 3.2 剪枝、矛盾回退与缓存

- **正常剪枝。** _below 要求上界严格低于当前最好值，留出 1e−9×max(1,｜上界｜,｜最好值｜) 的数值裕量。前缀检查先比较当前步精评增量与步上界，然后用「真实前缀分＋剩余步上界之和」决定是否停止。支持该条件的数学要求是未来步边界对任何合法卸载历史都成立。这里边界逐步放松分配，不绑定某个热启动分配。单个候选的异常、非有限或缺步上界被标为不可用，已进入候选流的该目标走完整精评。 [有效性检查](../uav/uav_candidate_screening.py#L95) · [舍入裕量](../uav/uav_candidate_screening.py#L139) · [前缀](../uav/uav_candidate_screening.py#L275)
- **发现矛盾后的实际回退范围。** 某步或完整精评值超过该上界并跨过数值裕量时，当前与此前接受轮次标记 superseded，清空已结算轮次，从相同基准重跑。本次决策随后的整目标和前缀剪枝均被禁用。_screen_round 仍计算或复用上界，_representatives 仍使用代理指标决定联合候选成员，因此回退能撤销正式剪枝，不能恢复始终未进入代表组合的坐标。上界的数值异常也可能改变代表和排序，故「异常一律完整精评」适用于已生成的可行联合目标。 [回退](../uav/uav_candidate_screening.py#L307) · [代理仍影响代表](../uav/uav_candidate_screening.py#L43)
- **浮点保守性待验证。** 对偶项含大数相减，代理使用向量化速率及汇总，正式单车带宽在舍入导致总份额超限时会用 nextafter 修正，精评分数也按不同顺序累计。已确认 1e−9 裕量存在，源码未给出涵盖这些算术路径的误差上界或朝保守方向舍入的证明。因此能证明实数公式，当前实现对所有临界输入均不会低估的断言仍需独立证据。已经在整目标剪枝处跳过的候选本身无法触发事后矛盾检测。现有样本未证实发生错误剪枝。 [代理速率](../uav/uav_screening_proxy.py#L149) · [正式速率](../network/communication_model.py#L983) · [实值累加](../uav/uav_predictive_greedy.py#L250)
- **精评缓存。** 每次 select 新建一个 evaluator，输入状态、预测场景、缓存、资源和初始标签只在该决策内共享。整轨迹键包含每架 UAV 的身份及精确坐标。每个目标从同一初始卸载标签开始，各场景独立沿预测步传递已有标签。只有完整走完预测窗口才写入整目标精评分数；前缀停止不会写入。回退保留的精评缓存不依赖代理，并可用完整缓存值复核当前总上界。代理的单机链路按步及节点坐标复用，整目标上界缓存最多 512 项，淘汰后可重算。在当前调用作用域未发现跨状态错误复用。 [作用域](../uav/uav_candidate_screening.py#L153) · [精评缓存](../uav/uav_predictive_greedy.py#L220) · [代理缓存](../uav/uav_screening_proxy.py#L166)

## 四、性能计数

| 已有诊断 | 代码口径及审查结论 |
| --- | --- |
| 24 个预测场景步，36 次完整 KKT 评价 | 完整基准为 8 步×3 场景。solve_greedy_snapshot 对每个场景步做一次冷启动完整分配评价。历史标签形成完整且与冷启动分配不同的第二个方案时，再完整评价一次；本例为 24＋12＝36。完整分配评价通过 FitnessEvaluator.evaluate 调用原 KKT。warm_selected＝0 表示第二方案未获最终采用。36 次全部发生于基准，新候选完整精评 0。 [贪心闭环](../uav/uav_predictive_greedy.py#L94) · [KKT 调用](../optimization/offloading_ga.py#L454) |
| 759 次增量试分配 | _complete_assignment 为每个尚未分配且有选择的任务，逐个尝试将其加入合法边缘节点的当前组，以整组上传和 CPU 成本的变化比较。冷启动及热启动补齐中的尝试均会计数。初始非空组的成本另有 67 次。该增量计数可对应多次节点、同一任务可被尝试多次，每次试放未单独调用 KKT。 [试放与计数](../uav/uav_predictive_greedy.py#L50) |
| 1022 次链路请求，732 次公式重算，290 次缓存命中 | node_cost 每次按试放后的组人数请求组内每个成员的速率；请求增加组成员数。速率字典按车辆、节点、组人数查找。计数用本次字典新增条目记重算，剩余请求记缓存命中，1022＝732＋290。范围包括试分配和初始节点组成本重算，不覆盖完整 FitnessEvaluator 的链路遍历、信道几何、代理或 Cloud 通信。完整评价可共用该字典并预先存在条目，影响后续命中但其请求未计入这三项。 [计数位置](../uav/uav_predictive_greedy.py#L57) · [速率键](../network/communication_model.py#L1035) |
| 候选完整精评次数与其他计数 | 整目标候选完成数、整目标缓存复用数、完成的场景步及其 KKT 工作量属于不同层级。基准、前缀停止之前已做完的场景步和被作废轮次的工作可纳入后两项。代理评价计数是调用请求，可含缓存和失败；新增成功精评计数不含中途失败。评估失败路径下不能把完成计数用作已开工次数。本样本无缓存命中、前缀停止、失败或作废轮次，未发现所报口径内的重复或漏算。 [代理请求](../uav/uav_candidate_screening.py#L95) · [汇总](../uav/uav_candidate_screening.py#L185) |
| 1.5325 秒 | 该值为已有归档单槽的前瞻决策用时，场景任务 141 条。候选生成约 0.0014 s、几何约 0.1603 s、代理约 1.2812 s、含基准精评约 0.0832 s。候选生成计时不覆盖代表选择、块构建及排序的全部工作，阶段值不等同于整段计时。539 个候选全部提前剪枝，本次只精评基准；使用归档预测，未计入运行 Informer 与实际时隙 GA-B 的时间。单独补充的三机完整精评也未计入。该样本属于有利场景，不能外推平均或最坏开销。 [计时位置](../uav/uav_candidate_screening.py#L69) · [总耗时与归档口径](GitHub代码问题一次性修复报告.md#三机搜索范围与验证结果) |

上轮另有一个可行三机目标的独立已保存结果，完整贪心精评为 2.0071298008692033，上界为 2.0146574862698503，实际消耗 24 个预测场景步、0 次 GA-B。此结果仅交叉验证该候选，没有进入 1.5325 秒的统计，也无法验证其余 538 个被剪目标。 [上轮记录](GitHub代码问题一次性修复报告.md#三机搜索范围与验证结果)

## 五、其他修复

| 项目 | 源码审查结论 |
| --- | --- |
| 正式 RSU 半径 300 m | simulation_runner 先通过 validate_configuration 加载指定配置，从其网络配置建立正式拓扑。load_topology 对每个 RSU 的覆盖字段要求数值 300 m，偏差进入配置错误路径。正式配置两份均含 9 个 300 m 节点，正式 A1_10h 场景节点亦为 300 m。环境以 NodeState 中的半径判二维覆盖，离开该集合的任务不能加入合法边缘集合。历史场景模板的 260 m 与正式入口不同，候选搜索的区域覆盖边界也读取正式 NodeState 的值。 [CLI](../simulation_runner.py#L1140) · [配置合流](../core/system_configuration.py#L511) · [建拓扑](../core/parameter_initialization.py#L250) · [正式半径](../network/network_topology.py#L242) · [正式配置](../config/project_config.final_candidate.json#L102) · [A1_10h 场景](../data/sumo/scenario_A_3x3/traffic/A1_10h/config/rsu_config_10h.json) · [覆盖](../simulation/simulation_environment.py#L717) |
| FutureRSUAssociationWeights | 正式环境继续推进 RSU 服务流行度，取消无未来关联权重的诊断调用；类型和诊断接口仍可显式使用。前瞻真实路径根据预测车辆坐标的最近 RSU 分区和原服务请求概率求区域需求及中心，和《模型2》PDF 第 30–31 页相符。此结论只涉及需求分区，PDF 中原有前瞻求解器描述与后续三机、贪心实现仍有同步项。 [模型2](../模型2.pdf) · [候选需求](../uav/uav_target_optimizer.py#L35) · [环境调用](../simulation/simulation_environment.py#L994) · [保留的诊断](../simulation/rsu_service_popularity.py#L278) |
| A1 --check-inputs | CLI 检查分支使用 mmap 只读查看工具版本标记，未进入 traci.start、路线生成或正式输出流程，并在检查期间禁写 Python 字节码。**范围限制**。load_context 仍用 spec.loader.exec_module 导入所选 A1_stable 输入目录的生成器，执行该 Python 文件的顶层语句，且发生在后续受保护输入哈希核对前。现存正式生成器采用入口保护，审阅的顶层逻辑未发现写入；对任意外部 --a1-stable-dir，禁写字节码无法约束外部代码其他副作用，故不应对该路径承诺强制只读。内嵌版本识别也不等于运行兼容性验证。 [导入](../data/sumo/scenario_A_3x3/traffic/A1_10h/scripts/generate_A1_10h.py#L164) · [工具静态检查](../data/sumo/scenario_A_3x3/traffic/A1_10h/scripts/generate_A1_10h.py#L215) · [加载上下文](../data/sumo/scenario_A_3x3/traffic/A1_10h/scripts/generate_A1_10h.py#L255) · [生成器入口保护](../data/sumo/scenario_A_3x3/traffic/A1_stable/scripts/generate_A1_demand.py#L1217) · [只读 CLI](../data/sumo/scenario_A_3x3/traffic/A1_10h/scripts/generate_A1_10h.py#L2150) |
| 检查点指纹 | training_identity 绑定输入哈希、关键源码哈希、训练/选择清单、批次、调度和运行环境。源码清单含 cloud_kkt.py。普通恢复在加载网络前严格比较完整身份，之后严格加载结构和权重指纹，再恢复优化器和随机状态。现有显式诊断迁移要求源版本、源运行、回合、权重指纹及逐文件前后哈希全部匹配，变换后的完整身份仍须相等。本轮差异只细化定位不一致的报错。 [源码清单](../simulation_runner.py#L646) · [身份](../training/mappo_checkpoint.py#L29) · [迁移与恢复](../training/mappo_checkpoint.py#L97) |
| 实际 GA-B 与前瞻贪心 KKT | 正式模式 adaptive_greedy_kkt 在预测任务上运行贪心＋KKT，并标记近似，预测 GA 调用计数为 0。run_joint_slot 对当槽真实任务调用 solve_task_offloading_ga，检查两者共用通信与参考时延提供者，并独立记录实际与前瞻统计。**历史离线完整前瞻的字段命名存在限定**。used_full_ga_b 由 ga_calls>0 推出，而离线 ForwardEvaluator 对求解入口计数；没有可变基因时该入口可直接评价唯一指派，未启动迭代种群。该字段能证明离线调用 GA-B 求解入口，无法单独证明运行了遗传迭代。正式贪心分支的零调用结论成立。 [正式模式](../config/project_config.final_candidate.json#L649) · [诊断及实际任务链](../uav/uav_mobility_controller.py#L235) · [离线 GA 调用计数](../uav/uav_target_optimizer.py#L271) · [无可变基因短路](../optimization/offloading_ga.py#L823) · [日志落盘](../simulation_runner.py#L375) |

## 六、结论和待验证事项

- 三机代表集合的笛卡尔积、当轮去重、64 分块和样本对账均有源码和已有诊断支持。已有数据验证的是代表候选搜索，连续位置全局最优仍无证据。
- 上界的资源放松和 Cloud C0 分解具备实数推导。需要额外实验或数值误差证明才能确认极端尺度、临界浮点场景是否存在错误剪枝。回退覆盖显式剪枝，代理代表选择仍需按其启发式覆盖范围解读。
- 1.5325 秒只覆盖全量上界剪枝的有利单槽。高精评比例、前缀临界或发生回退的运行开销尚无同口径样本。离线完整 GA 的字段名称和 A1 外部生成器的只读边界需要在引用结果时明确。
- 本轮仅新增本报告，既有源码、配置和 Git 索引均保留，未提交或推送。

## 附录：全部未跟踪路径

前 137 项是审查前的 Git 状态。本报告作为第 138 项列在末尾。

```
.agents/skills/ponytail/SKILL.md
config/project_config.short32.json
reports/GitHub代码问题一次性修复报告.md
reports/MAPPO新环境正式训练第一批运行报告.md
reports/MAPPO正式项目目录整理报告_20261206.md
reports/MAPPO首批训练四项问题定向诊断报告.md
reports/Ponytail代码整理实际差异复核报告_20261206.md
reports/UAV移动决策专项诊断报告.md
reports/UAV移动决策算法修复报告.md
reports/UAV移动决策计算效率优化报告.md
reports/UAV第二轮计算效率与正确性修复.patch
reports/UAV第二轮计算效率与正确性修复报告.md
reports/全项目Python脚本功能与依赖冗余分析报告_20261206.md
reports/全项目代码问题修复与GitHub提交报告.md
reports/新一轮MAPPO训练准备报告.md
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
results/model2/A1_10h/20261206T092055Z-a4b315ef/worker-selection-112/selection-112-episode-1/best_links.jsonl
results/model2/A1_10h/20261206T092055Z-a4b315ef/worker-selection-112/selection-112-episode-1/cache_events.jsonl
results/model2/A1_10h/20261206T092055Z-a4b315ef/worker-selection-112/selection-112-episode-1/configuration_snapshot.json
results/model2/A1_10h/20261206T092055Z-a4b315ef/worker-selection-112/selection-112-episode-1/episodes.jsonl
results/model2/A1_10h/20261206T092055Z-a4b315ef/worker-selection-112/selection-112-episode-1/rsu_service_popularity.jsonl
results/model2/A1_10h/20261206T092055Z-a4b315ef/worker-selection-112/selection-112-episode-1/slots.jsonl
results/model2/A1_10h/20261206T092055Z-a4b315ef/worker-selection-112/selection-112-episode-1/snapshots.jsonl
results/model2/A1_10h/20261206T092055Z-a4b315ef/worker-selection-112/selection-112-episode-1/solve_stages.jsonl
results/model2/A1_10h/20261206T092055Z-a4b315ef/worker-selection-112/selection-112-episode-1/uav_candidates.jsonl
results/model2/A1_10h/20261206T092055Z-a4b315ef/worker-selection-112/selection-112-episode-2/best_links.jsonl
results/model2/A1_10h/20261206T092055Z-a4b315ef/worker-selection-112/selection-112-episode-2/cache_events.jsonl
results/model2/A1_10h/20261206T092055Z-a4b315ef/worker-selection-112/selection-112-episode-2/configuration_snapshot.json
results/model2/A1_10h/20261206T092055Z-a4b315ef/worker-selection-112/selection-112-episode-2/episodes.jsonl
results/model2/A1_10h/20261206T092055Z-a4b315ef/worker-selection-112/selection-112-episode-2/rsu_service_popularity.jsonl
results/model2/A1_10h/20261206T092055Z-a4b315ef/worker-selection-112/selection-112-episode-2/slots.jsonl
results/model2/A1_10h/20261206T092055Z-a4b315ef/worker-selection-112/selection-112-episode-2/snapshots.jsonl
results/model2/A1_10h/20261206T092055Z-a4b315ef/worker-selection-112/selection-112-episode-2/solve_stages.jsonl
results/model2/A1_10h/20261206T092055Z-a4b315ef/worker-selection-112/selection-112-episode-2/uav_candidates.jsonl
results/model2/A1_10h/20261206T092055Z-a4b315ef/worker-selection-112/selection-112-episode-3/best_links.jsonl
results/model2/A1_10h/20261206T092055Z-a4b315ef/worker-selection-112/selection-112-episode-3/configuration_snapshot.json
results/model2/A1_10h/20261206T092055Z-a4b315ef/worker-selection-112/selection-112-episode-3/diagnostics.jsonl
results/model2/A1_10h/20261206T092055Z-a4b315ef/worker-selection-112/selection-112-episode-3/episodes.jsonl
results/model2/A1_10h/20261206T092055Z-a4b315ef/worker-selection-112/selection-112-episode-3/rsu_service_popularity.jsonl
results/model2/A1_10h/20261206T092055Z-a4b315ef/worker-selection-112/selection-112-episode-3/slots.jsonl
results/model2/A1_10h/20261206T092055Z-a4b315ef/worker-selection-112/selection-112-episode-3/snapshots.jsonl
results/model2/A1_10h/20261206T092055Z-a4b315ef/worker-selection-112/selection-112-episode-3/solve_stages.jsonl
results/model2/A1_10h/20261206T092055Z-a4b315ef/worker-selection-112/selection-112-episode-3/uav_candidates.jsonl
results/model2/A1_10h/20261206T092055Z-a4b315ef/worker-selection-112/selection-112-episode-4/configuration_snapshot.json
results/model2/A1_10h/20261206T092055Z-a4b315ef/worker-selection-112/selection-112-episode-4/diagnostics.jsonl
results/model2/A1_10h/20261206T092055Z-a4b315ef/worker-selection-112/selection-112-episode-4/episodes.jsonl
results/model2/A1_10h/20261206T092055Z-a4b315ef/worker-selection-112/selection-112-episode-5/best_links.jsonl
results/model2/A1_10h/20261206T092055Z-a4b315ef/worker-selection-112/selection-112-episode-5/configuration_snapshot.json
results/model2/A1_10h/20261206T092055Z-a4b315ef/worker-selection-112/selection-112-episode-5/diagnostics.jsonl
results/model2/A1_10h/20261206T092055Z-a4b315ef/worker-selection-112/selection-112-episode-5/episodes.jsonl
results/model2/A1_10h/20261206T092055Z-a4b315ef/worker-selection-112/selection-112-episode-5/rsu_service_popularity.jsonl
results/model2/A1_10h/20261206T092055Z-a4b315ef/worker-selection-112/selection-112-episode-5/slots.jsonl
results/model2/A1_10h/20261206T092055Z-a4b315ef/worker-selection-112/selection-112-episode-5/snapshots.jsonl
results/model2/A1_10h/20261206T092055Z-a4b315ef/worker-selection-112/selection-112-episode-5/solve_stages.jsonl
results/model2/A1_10h/20261206T092055Z-a4b315ef/worker-selection-112/selection-112-episode-5/uav_candidates.jsonl
results/model2/A1_10h/20261206T092055Z-a4b315ef/worker-selection-112/selection-112-episode-6/best_links.jsonl
results/model2/A1_10h/20261206T092055Z-a4b315ef/worker-selection-112/selection-112-episode-6/configuration_snapshot.json
results/model2/A1_10h/20261206T092055Z-a4b315ef/worker-selection-112/selection-112-episode-6/diagnostics.jsonl
results/model2/A1_10h/20261206T092055Z-a4b315ef/worker-selection-112/selection-112-episode-6/episodes.jsonl
results/model2/A1_10h/20261206T092055Z-a4b315ef/worker-selection-112/selection-112-episode-6/rsu_service_popularity.jsonl
results/model2/A1_10h/20261206T092055Z-a4b315ef/worker-selection-112/selection-112-episode-6/slots.jsonl
results/model2/A1_10h/20261206T092055Z-a4b315ef/worker-selection-112/selection-112-episode-6/snapshots.jsonl
results/model2/A1_10h/20261206T092055Z-a4b315ef/worker-selection-112/selection-112-episode-6/solve_stages.jsonl
results/model2/A1_10h/20261206T092055Z-a4b315ef/worker-selection-112/selection-112-episode-6/uav_candidates.jsonl
results/model2/A1_10h/20261206T092055Z-a4b315ef/worker-selection-112/selection-112-episode-7/configuration_snapshot.json
results/model2/A1_10h/20261206T092055Z-a4b315ef/worker-selection-112/selection-112-episode-7/diagnostics.jsonl
results/model2/A1_10h/20261206T092055Z-a4b315ef/worker-selection-112/selection-112-episode-7/episodes.jsonl
results/model2/A1_10h/20261206T092055Z-a4b315ef/worker-selection-112/selection-112-episode-7/rsu_service_popularity.jsonl
results/model2/A1_10h/20261206T092055Z-a4b315ef/worker-selection-112/selection-112-episode-7/solve_stages.jsonl
results/model2/A1_10h/20261206T092055Z-a4b315ef/worker-selection-112/selection-112-episode-8/configuration_snapshot.json
results/model2/A1_10h/20261206T092055Z-a4b315ef/worker-selection-112/selection-112-episode-8/diagnostics.jsonl
results/model2/A1_10h/20261206T092055Z-a4b315ef/worker-selection-112/selection-112-episode-8/episodes.jsonl
results/model2/A1_10h/20261206T092055Z-a4b315ef/worker-selection-112/selection-112-episode-8/rsu_service_popularity.jsonl
results/model2/A1_10h/20261206T092055Z-a4b315ef/worker-selection-112/selection-112-episode-8/solve_stages.jsonl
reports/GitHub代码一次性修复_第二轮差异审查.md
```
