# GitHub 代码一次性修复第三轮定向修复报告

基准为 main 的 d4880c93d87f4a3c0867d8fe05be1a21a42eca89。本轮在已有未暂存改动上实施定向修复。仅用 adaptive_cache_mec 环境进行回归、正式入口预检、A1 只读预检和冻结槽回放。

## 实际改动

| 文件 | 改动 |
| --- | --- |
| [uav_screening_proxy.py](../uav/uav_screening_proxy.py) | 区分诊断代理与认证上界，拒绝异常链路增益和 SNR，保留原三项时延公式 |
| [uav_predictive_greedy.py](../uav/uav_predictive_greedy.py) | 认证路径与完整精评共用命中和移动项，按正式累加顺序求整目标与前缀上界，传递完整 KKT 实际调用计数 |
| [uav_candidate_screening.py](../uav/uav_candidate_screening.py) | 剪枝只用认证上界，代表选择改为独立需求与几何排序，保存剪掉的目标以支持完整回退 |
| [generate_A1_10h.py](../data/sumo/scenario_A_3x3/traffic/A1_10h/scripts/generate_A1_10h.py) | --check-inputs 改为 AST、CSV、XML、摘要和内嵌工具版本检查 |
| [offloading_ga.py](../optimization/offloading_ga.py) | 在求解入口、种群评价、迭代、唯一指派和 KKT 实际路径上分别计数 |
| [uav_target_optimizer.py](../uav/uav_target_optimizer.py) | 离线完整 GA 前瞻独立累加各类求解计数 |
| [uav_mobility_controller.py](../uav/uav_mobility_controller.py) | 前瞻 used_full_ga_b 依据实际遗传迭代，输出 solver_work |
| [simulation_runner.py](../simulation_runner.py) | 分别记录、汇总实际卸载和预测卸载工作量 |
| [test_targeted_regressions.py](../tests/test_targeted_regressions.py) | 新增八项小规模永久回归 |

## 正式目标及 Cloud 适用条件

实际 GA-B 在当前任务集合上最小化归一化平均完成时延。FitnessEvaluator 对边节点汇总 ΣD_i/(R_i·Tref_i)＋(Σ√(C_i/Tref_i))²/F_m，对 Cloud 汇总共享上传和 CPU 的逐任务完成时延/Tref_i，最后除以当步任务数。前瞻沿用相同边缘带宽、边缘 CPU 和 Cloud 两个共享资源池，对每场景执行贪心卸载与 KKT。所有候选使用同一时隙任务场景、有效缓存和逐服务 Tref 映射。完整前瞻按预测步累计 α_H·H−α_T·场景平均归一化时延−β_q·移动成本。H 为当前候选预测几何下，有接入资格的边缘节点缓存服务并集的 Zipf 概率平均。本轮对照了资格检查、任务顺序、速率内核、参考值和资源来源。冻结缓存下预测段缓存切换成本为零。 [正式评价](../optimization/offloading_ga.py#L399) · [正式前瞻](../uav/uav_predictive_greedy.py#L225) · [命中率](../training/cache_lstm_mappo.py#L261)

正式 C0 规则经 build_legal_node_sets 确认，存在合法边节点的任务只能在这些边节点中选择；合法边节点为空才强制使用 Cloud。边缘总带宽和 CPU 均按节点独立约束，Cloud 上传和 CPU 分别共享各自总容量。Cloud 分配只依赖正的任务权重和两项容量，代码没有优先级、专用预留或跨资源耦合成本。 [C0 合法域](../optimization/offloading_ga.py#L194) · [边缘速率](../network/communication_model.py#L983) · [边缘 CPU](../optimization/cpu_kkt.py#L444) · [Cloud](../optimization/cloud_kkt.py#L54)

假设将来允许边缘可达任务选择 Cloud，则固定 Cloud 任务在完整方案中拿到的资源仍不超过各池容量。删除可选任务后，其原分配是固定任务独立问题的可行解，所以固定任务的最小成本仍低于或等于完整 Cloud 成本。这个结论依赖各池独立容量和非负时延。此时原边缘下界若继续计入已走 Cloud 的可选任务，会重复收费；原三项边缘下界与 Cloud 项的组合不能直接移植到这种模型。本轮保持正式 C0 规则，并单独用回归覆盖上述假设及错误合加反例。

## 数学下界和浮点认证

令 d_i=D_i/Tref_i、c_i=C_i/Tref_i，a_im=c_i/F_m。节点 m 有 k 个用户时，每人带宽份额为 1/k。实数公式为 R_im(k)=(B_m/k)·min(log₂(1+k·γ_im),谱效率上限)，其中 γ_im 为使用全部节点带宽时的 SNR。正式实现以分配后带宽直接计算噪声，并在带宽舍入导致总量超容时向下修正分配值。以下推导要求服务资格一致、边缘 CPU 份额和带宽份额各自的和不超过 1，且 C0 分流固定。 [正式正交链路](../network/communication_model.py#L983) · [代理计算](../uav/uav_screening_proxy.py#L171)

| 项 | 实数推导 | 本轮状态 |
| --- | --- | --- |
| L_solo | 每个边缘任务都获得独占带宽和 CPU，逐任务取合法节点最小值，求和 Σ_i min_m[d_i/R_im(1)+a_im]。这是对实际竞争资源的放松。 | 未认证，诊断 |
| L_dual | 对节点带宽和 CPU 的份额约束使用非负 λ、μ。给可行分配加两项非正惩罚，再把各任务人数 k 放松到 1…V，并用 inf_{u>0}(a/u+μu)=2√(aμ)。对任务取合法节点最小值后扣 Σ_m(λ_m+μ_m)。原地分配的上传边际成本选 λ，并截为非负；CPU 平方根和的平方选 μ，取价不决定证明是否成立。 | 未认证，诊断 |
| L_forced | 唯一可选边节点的任务必须占用该节点。如果该节点已有 b 个这类成员，固定任务按至少 b 人估计上传，附加任务按至少 b+1 人估计。B/k 与对应 SNR 的组合使每人速率随 k 非增。CPU 展开平方和，保留固定负载的平方以及每个可选任务与固定组的交叉项，省略的可选任务互相交叉项非负。 | 未认证，诊断 |
| L_cloud | 强制成员集合 C 两个池独立，实数最小成本为 (Σ_{i∈C}√(d_i/S_cloud))²＋(Σ_{i∈C}√(c_i/F_cloud))²。三个边缘下界均排除 C0，取其最大值仍是边缘下界，再加一次 L_cloud。 | 未认证，诊断 |
| 认证上界 | 共用正式计算得到的浮点命中项 h 和加权移动项 m，取 U_step=fl(h−m)。完整步执行 fl(fl(h−d)−m)，其中 d 是已检查的非负、有限的加权时延。 | 已认证，用于整目标和前缀剪枝 |

认证针对**当前浮点精评路径**。命中求和、命中权重乘法、运动成本和运动权重乘法使用相同函数及浮点值。对固定的 h、m，舍入后的减法对数值单调，故 U_step 是对该步实值的浮点上界。整目标从 0 按精评的逐步顺序累加 U_step。前缀从已求得的实际浮点前缀继续按相同顺序累加剩余 U_step。舍入后加法保持单调，整目标和前缀均可逐步归纳。证书、相关聚合和前缀比较都要求有限，剪枝仅用严格小于 incumbent，平局和临界候选继续求值。

诊断的 SNR 对人数缩放、log1p、平方根、乘法、向量求和、Cloud 平方和、对偶相消及场景平均没有定向舍入证明，不能把这些量当安全下界。认证路径将整个时延扣分放松为严格有效的下界 0，因此不引入这些数值误差，也不使用固定 epsilon 或候选浮点分数修补。代理溢出、异常增益/SNR、NaN、无穷大、缺失和证书失败均禁止该目标的整目标及前缀剪枝，走完整精评。保留逐轮诊断范围和异常原因。 [认证累加器](../uav/uav_screening_proxy.py#L33) · [浮点证书](../uav/uav_predictive_greedy.py#L225) · [剪枝执行](../uav/uav_candidate_screening.py#L306)

## 代表搜索、缓存与回退

单机代表按距离档、几何覆盖的预测需求、到需求中心的加权距离、位移和空间分散选择。重叠代表按完全相同坐标去重，单机因间距失败的空间代表仍可在联合航段重新检查。每架最多七个，双机和三机枚举各自代表坐标的笛卡尔积，64 组合分块及原轨迹约束保留。独立几何规则可能改变实际代表数量或身份，既没有数学剪枝含义，也没有全局最优证明。 [代表和组合](../uav/uav_candidate_screening.py#L44)

检测到认证上界与精评矛盾时，本决策停用整目标和前缀剪枝。代码将已作废轮次标记为 superseded，逐一完整求值收集到的旧剪枝目标（已有完整缓存直接复用），再从原基准重跑。此顺序让早先路径上的已剪候选即使不在重跑邻域也得到精评。若恢复中断，搜索仍为未完成，另有未恢复目标计数。回归实际注入整目标和前缀剪枝各一次，再注入单步矛盾，两者全部补做完整精评。 [矛盾处理](../uav/uav_candidate_screening.py#L309) · [恢复核对](../tests/test_targeted_regressions.py#L187)

代理、链路及完整目标缓存均限制在单次决策 evaluator 内。预测步、车辆、场景任务、服务参考值、起始标签、缓存和通信参数在该对象构造及准备后固定。按预测步的链路/命中缓存键带节点身份及候选坐标，整轨迹分数键含全部 UAV 的目标。前缀终止结果不写入完整精评缓存。认证矛盾后只复用完整精评结果，诊断代理仍保持未认证状态。

## A1 严格只读

检查路径读取外部生成器的字节并用 AST 检查语法与所需冻结常量，直接解析 OD CSV、SUMO XML、网络配置与版本标记。它不导入外部生成器或 SUMO 工具 Python 包，也不运行 SUMO 或 duarouter。冻结输入按 A1_10h run_metadata.json 的具名摘要逐项比较，移动外部目录不会跳过生成器 SHA256 校验。正常生成流程仍沿用原生成器，原输入、正式轨迹和运行参数均保留。 [静态路径](../data/sumo/scenario_A_3x3/traffic/A1_10h/scripts/generate_A1_10h.py#L174) · [摘要分支](../data/sumo/scenario_A_3x3/traffic/A1_10h/scripts/generate_A1_10h.py#L415)

以临时外部 bundle 和带顶层标记写入语句的生成器运行真实 --check-inputs 参数分支，源码通过解析，未出现标记文件，输出 executed=false 和摘要不一致，夹具目录自动清理。正式本地预检查到 132 组 OD、1 s 步长，SUMO/duarouter 内嵌版本均为 1.27.1，11 个其他输入摘要吻合。生成器的当前 SHA256 是 c5d0c2e06a56c24239330e5b34c24d729969853c16ebe616a075814fd87aff96，冻结记录是 4bd97106ed43b1528ecf5e8fb71f9b716485af4b5bd54a1dc35696cd57946567，CLI 正确返回 inconsistent、退出码 1。没有替换源码、更新冻结记录或自动执行生成流程。静态检查无法确认工具运行兼容性。 [冻结来源](../data/sumo/scenario_A_3x3/traffic/A1_10h/run_metadata.json)

## GA-B 统计与验证

| 字段 | 增量位置与口径 |
| --- | --- |
| ga_solver_entry_calls | solve_task_offloading_ga 建立评价器后的入口计数，含唯一指派 |
| ga_evolution_runs | 首次实际进入遗传代循环时加一。遗传代数仍看 iterations |
| ga_population_evaluations | 种群初代及新子代实际生成适应度时递增。整指派缓存复用另计 ga_population_cache_hits，精英直接保留及定向变异试探不算新种群评价 |
| kkt_evaluations | 调用全指派 solve_snapshot_kkt 时递增。节点局部重算另计 kkt_node_evaluations。预构造快照分配 Cloud 共享资源、缓存命中不计作完整 KKT |
| ga_unique_assignment_shortcuts | 无可变基因、输入已就绪并实际评价唯一指派时递增 |

完整求解入口、实际遗传迭代、种群评价和 KKT 均在各自执行点更新。实际槽的 actual_solver_work 与前瞻的 lookahead_solver_work 分开落盘并汇总。历史 ga_calls 和 lookahead_ga_calls 保留为入口计数别名，used_full_ga_b 现在表示至少有一次实际遗传迭代。确定性两个可变基因用例验证了 1 次入口、1 次进化、2 代、10 次未缓存种群评价和 10 次完整 KKT；实际时隙缓存路径有 10 次初代/子代查询，分为新评价和缓存复用，完整 KKT 为 1 次，另有节点 KKT。唯一指派为 1 次入口、0 次进化、0 次种群评价、1 次完整 KKT 和 1 次短路。贪心前瞻为 0 次 GA 入口和 2 次完整 KKT，重复同一目标不会增加计数。 [求解入口](../optimization/offloading_ga.py#L802) · [KKT 与种群计数](../optimization/offloading_ga.py#L467) · [日志](../simulation_runner.py#L375)

用 adaptive_cache_mec 执行 python -B -X utf8 -m unittest discover -s tests -p test_targeted_regressions.py -v，八项全部通过。覆盖正常及 1e−140/1e140 参考时延尺度、临界浮点前缀、异常对偶/SNR、Cloud 强制和假设可选、回退恢复、三机去重及总运动成本、速度与连续间距及位置提交、外部生成器只读和三种求解计数。有限样本回归未作为数学证明。

正式入口执行 python -B -X utf8 simulation_runner.py validate --config config/project_config.final_candidate.json --for-mode train --train-episodes 32，返回 ready=true，读取 TRAIN 32 回合及 DEV 20 回合，保留数据来源 development_candidate 告警。该检查读取已有制品，A1 的源生成器摘要不一致由独立只读预检如实报告。

## 冻结样本性能

复用归档 20261206T084446Z-72e07c5b 的 batch-2-episode-3 槽 1，8 步、3 场景、141 条预测任务。以冻结的位置、任务、缓存和初始标签接入同一正式前瞻入口，只回放该槽，无 Informer 推理、真实时隙 GA-B 或日志写入计时。全量回放同时观察了认证剪枝和多个候选完整精评；另在同槽对每架 UAV 取首个非原位的合法单机目标，以 7 个已有坐标组合注入代理不可用，定向检查完整精评回退。小样本取样只在验证器内生效。

| 回放 | 总秒数 | 每机代表 | 生成单/双/三机 | 实际处理可行目标 | 认证整项/前缀剪枝 | 未认证的整目标 / 诊断时延 | 新目标完整精评 | 完整 KKT | 回退 |
| --- | ---: | --- | --- | ---: | --- | --- | ---: | ---: | ---: |
| 冻结槽，认证剪枝并行于完整精评 | 17.4815 | 7/7/6 | 266/133/294 | 690 | 309/330 | 0/690 | 51 | 6327 | 0 |
| 同槽定向子集，代理不可用 | 0.6635 | 1/1/1 | 3/3/1 | 7 | 0/0 | 7/0 | 7 | 290 | 0 |

首行完整 KKT 包含基准和前缀停止前完成的场景步。两组最终选择均保持原位，前瞻累计效用 2.3115913460128708。上轮 1.5325 秒使用了本轮不认证的时延代理，且代表集合不同。当前结果表明安全性修复增加了该槽计算工作量，单槽观测不能推定其他场景的平均或最坏耗时。完整时延上界的区间认证与更紧剪枝仍然待解决。

## Git 与剩余边界

HEAD 仍为 d4880c93d87f4a3c0867d8fe05be1a21a42eca89，当前分支 main，暂存区为空。已有 11 个源码差异保留，其中 7 个在本轮继续修改，并增加 offloading_ga.py 的本地改动。工作区共有 12 个已跟踪修改文件、140 个未跟踪文件。本轮新增的未跟踪文件为永久回归和本报告。git diff --check 通过。正式配置 SHA256 仍为 800df277d37412e78b7b1486db6d7117bba684912f4fc3086e24768f17b5359e。正式数据、物理参数和角色网络保持原样，源码身份校验仍然生效。未启动训练或 SUMO，未执行全量数据处理，未建立提交或推送。临时外部 bundle 已清理，冻结槽回放脚本通过标准输入执行，未落盘。
