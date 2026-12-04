# 第四阶段：Informer与UAV移动控制算法实现报告

日期：2026-12-01。项目：`C:\Users\tangning\Desktop\code\adaptive_cache_mec`。

## 1. 交付状态与边界

本阶段已实现独立的Informer架构及受权重约束的推理接口、预测区域需求、UAV事件控制、候选生成、剩余观察期联合轨迹检查、调用现有GA-KKT的前瞻评价、单坐标协调搜索，以及连接现有MAPPO采集器的单时隙接口。

| 状态 | 本次结论 |
|---|---|
| 算法代码 | 已实现，并完成下文列出的小规模确定性验证。 |
| 正式参数 | 尚未配置；新增配置中的未知数值保持null，没有引入生产默认值。 |
| Informer权重与训练统计 | 尚未具备场景匹配的正式制品；不得将架构形状检查当作预测精度验证。 |
| 真实A1场景 | 尚未验收，目前不具备真实A1单时隙完整联合运行条件。 |
| 训练与完整仿真 | 本次未执行Informer/MAPPO训练、完整A1运行或大规模参数搜索。 |

唯一数学依据为根目录最新版`模型2.pdf`，修改时间2026-12-01 15:45:33，34页，SHA256：`c797a94610c0c11f673bdeb3397d1219c20191af64c0f402e5fd1b4536d871da`。本次未修改该文件、原轨迹、地图、场景文件或历史报告；未导入、调用、运行或复制`cankao`源码；未安装依赖。

## 2. 新增、修改和复用文件

| 文件 | 状态 | 本次内容 |
|---|---|---|
| `informer_predictor.py` | 新增 | 参数化Informer、历史提取、权重和统计校验、批量推理、预测集合、离线数组读取。 |
| `uav_target_optimizer.py` | 新增 | 预测区域需求、候选生成、共同任务场景、独立评价快照、GA-KKT前瞻和协调搜索。 |
| `uav_mobility_controller.py` | 新增 | 事件指标、目标跟踪、全剩余期几何验证、实际移动成本、单槽联合调用。 |
| `config/uav_control_parameters.json` | 新增 | 固定32/16/8/1s接口及尚待配置的架构、权重、物理参数、能耗、事件和评价字段。 |
| `simulation_environment.py` | 最小扩展 | 增加`_last_motion_slot`和`Model2Environment.commit_uav_motion()`；提交下一槽端点，保留当前快照。 |
| 本报告 | 新增 | 实现、检查和运行条件记录。 |

复用原`VehicleManager`、`PositionSample`、`EnvironmentSlot`、`calculate_vehicle_reachability()`、`TaskGenerator`、`CacheManager`、`build_baseline_environment_kwargs()`、`solve_task_offloading_ga()`、通信模型、KKT，以及`CacheEpisodeRunner.begin_slot()/finish_slot()`、`node_demand_loads()`、`hit_rates()`、`UtilityWeights`。没有另写任务生成、无线计算、卸载GA、CPU分配或缓存学习算法。

`communication_model.py`、`cpu_kkt.py`、`offloading_ga.py`、`task_generation.py`的收尾SHA256分别为：

- `5fa7652aeb03389fd16f81763bec7f8b31ef9bb79fe89459e9fb8fe06765fe61`
- `fc9f4b4ed141fd4c75d2d710a2722cd1faf83770f08bc5b9f6c9ed94a4e32889`
- `9845add83f4d86ade76b51a74fb60233286f4181134f1aa969ba63d72f196a7a`
- `793912d67ec0958da8f7248835e4f44e014d4fd6a066a52e7010351daf4318fd`

与本阶段开始时记录一致。第三阶段两个算法源码未编辑。

## 3. 模型公式与代码映射

| 模型2公式/定义 | 正式代码入口 | 对应行为 |
|---|---|---|
| III-A活动、历史车辆定义 | 原`VehicleManager.update()`；`extract_histories()` | 实际活动集合决定当前任务；连续有效历史仅决定预测资格。 |
| (7)—(11c)、(128) | `tracking_velocity()`、`UAVMobilityController.decide()` | 保持目标，逐区间派生限速速度，末段不越过目标，到达停止。 |
| (12)—(13) | `movement_cost()`、`MotionDecision.previous_interval_cost` | 对前一已完成运动区间逐UAV归一化求和；首槽0、末槽结算前段但不产生新控制。 |
| (34)、(43)—(44) | 原`node_demand_loads()`；`load_imbalance()`、`decide()` | 使用上一实际槽的节点计算需求负载；最大值减均值严格超过阈值时触发。 |
| (110) | `extract_histories()`、`valid_forecast()`、`PositionForecast` | 预测集合嵌套，完整有效窗口有限坐标；Hp为min(8,T-t)或0。 |
| (111)—(113) | `predicted_demand()` | 最近RSU仅用于空间统计；计算期望cycle、bit及非空区域位置均值。 |
| (114)—(115) | `candidate_targets()` | 两种到达预算、需求中心线段截取、当前/原目标、去重和确定性排序。 |
| (116)—(117) | `joint_trajectory()` | 生成保持同一目标直到T的离散轨迹；检查当前、每个中间位置和最终位置。 |
| (118)—(119a) | `predicted_demand()`、`ForwardEvaluator.prepare()/state()`、`UAVTargetOptimizer.select()` | 完整窗口非空条件；共同Zipf任务；冻结当前有效缓存；不读取真实未来集合。 |
| (120)—(121) | 原`hit_rates()`；`ForwardEvaluator.evaluate()` | 重建候选覆盖；调用现有GA-KKT；场景均值使用返回的归一化平均时延。 |
| (122)—(124) | `movement_cost()`、`ForwardEvaluator.evaluate()` | 各未来槽计前一预测区间移动成本；按基础槽累计效用，无折扣、终端项或辅助奖励。 |
| (125)—(127)、算法2 | `UAVTargetOptimizer.select()` | 每轮选择全体单UAV替换中的最大严格正增益；不增加双架或全组合搜索。 |
| (128)、实际槽反馈 | `run_joint_slot()`、`commit_uav_motion()` | 当前实际调度、效用结算后提交下一槽位置；实际负载反馈原MAPPO采集器。 |

## 4. Informer和预测集合接口

`InformerParameters`显式提供宽度、head数、编码/解码层数、FFN宽度、ProbSparse因子、dropout和采样种子；不代填模型2未给出的数值。`InformerXY`独立实现ProbSparse编码器、自注意力蒸馏、带因果掩码的ProbSparse解码器、完整交叉注意力及XY投影，包含独立编码/解码卷积嵌入和位置编码。未用LSTM或仅Transformer Encoder替代Informer。

`extract_histories(slot)`取每辆当前活动车辆最近32个样本，逐点检查有效坐标、连续槽号、1秒时间戳、当前末点及车辆ID对应，返回`(vehicle_ids, history[B,32,2])`。不足32点或中间缺失仅排除其预测资格，不改变活动状态和任务。离开车辆不由预测器补回；不访问未来活动掩码。

`InformerPredictor.predict(slot, total_slots)`按固定训练统计标准化，将最后16个标签点与8个零占位组成`[B,24,2]`解码输入，批量生成`[B,8,2]`并反标准化。`PositionForecast`记录控制槽、历史车辆ID、逐车辆8点坐标、实际评价窗口长度、状态及未来槽号。只有当前车辆、合格历史车辆和完整评价窗口均有限的预测车辆可依次构成嵌套集合。观察期不足8槽时仍输出8点，但只校验和评价剩余H0点。

无合格历史或已到T时返回空预测状态，不启动随机预测。需要推理而权重/统计路径缺失时，`PredictionUnavailable`明确报错；控制器将该原因保留在`forecast_status`，按算法2退出预测搜索并尝试可行原目标/停止目标，不宣称获得了预测。

制品必须匹配本项目架构，不能假定任意外部Informer检查点可直接加载：

- 权重文件：`torch.load(..., weights_only=True)`读取`metadata`、`state_dict`；严格匹配网络键及尺寸。
- metadata：`model_family=informer_xy_v1`、场景ID、`coordinate_frame=model2_xy_m`、32/16/8、1秒、`trained=true`、`architecture=vars(InformerParameters)`和`training_statistics_id`。
- 统计JSON：相同场景、坐标系、长度、间隔和统计ID，并含有限`mean_xy_m[2]`与正`scale_xy_m[2]`。这些统计必须来自独立训练准备，不能在实际评价窗口重算。
- `load_training_arrays(path)`只显式读取离线NPZ的`history_xy_m[N,32,2]`、`future_xy_m[N,8,2]`并校验；不接入在线实际状态，也不自动训练。

加载网络的临时初始化和推理ProbSparse随机抽样均隔离torch随机流，避免消耗缓存Actor采样流。metadata是制品兼容检查，不能代替训练来源、样本隔离和预测误差验收。

## 5. 预测需求及评价退出

`predicted_demand()`对每个预测步独立检查区域内外。区域外坐标仍是有效预测，不裁剪；该步不计需求，后续重新进入则恢复。最近RSU距离平局按固定节点ID处理，得到区域车辆ID、数量、`cycles=N*sum(p_f L_f)`、`bits=N*sum(p_f D_f)`及中心。空区域中心保留RSU位置，但不产生需求候选。

需求只覆盖当前可预测群体，不代表未来真实全部车辆，不等同于节点实际CPU负载。实际卸载仍用多覆盖通信集合与缓存资格，没有引入最近RSU唯一关联。

`evaluation_feasible`严格要求Hp>=1且每个预测步均有区域内车辆。任一步为空时，`select()`立即返回，不生成候选、不调用GA、不协调搜索、`predicted_utility=None`。不删空槽、不缩短时域、不补零平均。参数预检失败同样跳过候选搜索，并列出缺项。

回退优先保留通过剩余期轨迹验证的原联合目标；否则取全部当前位置。当前位置或运动参数不足以证明可行时抛出`MotionUnavailable`。这只结束预测候选搜索，实际任务仍由当前活动集合调度。

## 6. 事件、候选与联合轨迹

`load_imbalance()`要求所有RSU/UAV上一实际槽负载齐全、有限且非负，计算`max(load)-mean(load)`。首槽执行初始化选目标，不标记为移动事件；2至T-1槽严格大于配置阈值才重选；T不再预测或产生新区间。未触发时不调用预测器/优化器，保留原目标，并照常更新跟踪速度。

`candidate_targets()`从非空预测区域中心构造目标。预算a分别为tau和Hp，沿当前点到中心的线段截取`min(distance,Vmax*a*dt)`；加入当前位置和原目标，精确坐标去重，需求大者优先，平局按固定来源索引。没有随机空间候选或额外位置优化目标。

`joint_trajectory()`使用模型2跟踪律逐区间演化全部UAV，验证：

1. 当前点和目标在原研究区域内；全部目标键与UAV一致。
2. 非原目标的距离不超过`Vmax*Hp*dt`；原目标仅豁免这一条件。
3. 每一区间由限速跟踪律产生速度和端点；不足整段时以到达所需速度飞行，避免越过。
4. 从当前至T包含最终端点的所有离散位置满足边界与逐对最小安全距离。

轨迹检查使用剩余T-t期，效用仅评价Hp期，二者不能互相替代。安全约束按模型2离散时隙定义，本次不宣称连续运动区间全程无碰撞。运动参数必须与当前`UAVState`的高度、通信距离、速度、最小间距及原边界一致；缺失则拒绝控制。

## 7. GA-KKT前瞻与多UAV搜索

`ForwardEvaluationParameters`包含现有通信模型、GA参数、统一T0、原`UtilityWeights`、共同任务场景数S和固定种子。`prepare()`验证参数、缓存及所需CPU/链路和云接口；预检对已缓存服务的边缘节点采用保守检查，可能要求尚未使用链路的参数齐备。固定RSU覆盖已保证全部服务时无需云参数，其余情况保守要求云参数，避免候选间隐式假定服务可用。未给参数不会转成虚构速率、0时延或惩罚适应度。

每个控制槽、场景、预测步使用确定的独立任务流，仍由原`TaskGenerator`对区域内预测车辆独立Zipf抽样。所有联合候选共享同一任务集合、GA预算和GA种子。首个预测步从搜索前最近已完成实际调度的车辆标签开始；后续只用同候选、同场景前一步标签，由原GA修复资格。候选之间不共享搜索结果，热启动不引入任务延续或迁移。

`state()`以`dataclasses.replace`构造独立未来`EnvironmentSlot`：替换预测车辆、对应独立任务和候选跟踪轨迹上的UAV位置，调用原覆盖接口重建可达集合；实际快照和环境不变。当前MAPPO已生效缓存仅在本次前瞻内冻结，未来缓存成本为0；没有预演未知缓存动作。

`evaluate()`逐场景、逐未来步调用原`solve_task_offloading_ga()`，以其`best_fitness`计算场景平均时延，以原`hit_rates()`计算期望命中率，以前一预测区间速度计算该步移动成本，按式(123)—(124)求和。当前实际效用和当前缓存更新费不重复计入；不加折扣、区间平均或终端奖励。相同联合目标复用评价缓存，不重复GA。

`UAVTargetOptimizer.select()`先比较全体原地目标和可行原目标。每轮在固定其余分量的前提下遍历各UAV可行替换，提交全局最大严格正增益的一次单UAV替换，再重新检查联合轨迹。平局保留现方案，同增益按固定节点和候选顺序；无正增益或预算耗尽即停。单UAV遍历其候选，多UAV不拼接各自独立最优，不增加双架配对或联合全组合枚举，也不保证P0全局最优。

## 8. 执行状态及与原系统连接

`MotionDecision`区分：`current_positions`、`targets`、派生区间`velocities`、`interval_displacements`、`next_positions`、当前位置至目标的`remaining_distance_by_node`，以及前一实际区间的归一化费用。当前槽刚选定的位移是t到t+1区间控制结果；只有环境提交成功后才构成后续实际位置，不能把目标变化当作飞行位移。末槽没有新区间，速度为None、位移集合为空。

`commit_uav_motion()`校验当前快照、节点ID、一次提交限制、有限端点、速度、原边界和逐对间距，更新环境下一槽UAV状态并保持高度不变。传入的当前快照不会改变；下一次`step()`再按新位置重算覆盖。

单时隙正式入口：

```python
effective, motion, actual_ga, utility = run_joint_slot(
    environment, cache_runner, controller, predictor, target_optimizer,
    communication_model, configured_T0, configured_GAParameters,
    previous_completed_actual_vehicle_labels,
)
next_labels = actual_ga.next_by_vehicle
```

内部顺序固定为：

```text
environment.step(): 当前实际q(t)、任务与历史
  -> cache_runner.begin_slot(当前快照, 前一实际速度)
  -> 当前缓存事件经CacheManager生效，得到effective
  -> controller.decide(effective, 上一实际负载, predictor, optimizer)
     初始化/移动事件时才预测及搜索；仅派生区间运动结果
  -> 现有GA-KKT(effective): 使用实际q(t)，不用next_positions或预测点
  -> 实际归一化时延、node_demand_loads
  -> cache_runner.finish_slot(实际时延, 前一实际运动成本, 实际负载)
  -> 非末槽commit_uav_motion(effective, next_positions)
```

这样遵循模型2位置方程和前段运动计费，而不会因示意图中的“更新位置”箭头提前把q(t+1)用于当前任务。首槽移动费用为0；非零已完成位移缺少能耗系数或参考能耗会报错，不能自动填0。实际时延缺失则联合入口拒绝结束本槽。

环境、控制器和优化器必须具有相同观察期与运动参数；原采集器必须绑定同一环境。该入口不提供训练循环，失败后应检查异常及当前回合状态，不能当作已完成槽继续推进。

初始化仍须先调用`build_baseline_environment_kwargs(root)`，将其缓存、服务大小和预算映射传给原`Model2Environment.from_project()`。经批准的物理参数通过原`node_parameter_overrides`和`cloud_parameters`补入，不能覆盖已存在且冲突的场景值。随后构造原`CacheNetworks`、`FrozenCollectionBatch(...).episode(...)`，再构造本次三类组件。

因此9个RSU、3架UAV、服务1—10和原背包初值保持不变。没有编辑第三阶段工厂/采集器；未知物理量未由新接口代填。`config/uav_control_parameters.json`是显式参数清单，调用方读取并构造数据类，不会在import时加载网络、开始仿真或训练。

## 9. 实际确定性检查

有效验证使用Conda环境解释器`C:\software\Anaconda_envs\envs\adaptive_cache_mec\python.exe -B -`，并检查`sys.prefix`属于`adaptive_cache_mec`；已安装torch为`2.11.0+cu130`。全部以内联代码和少量内存状态完成，没有创建临时测试脚本或生产权重。

| 检查项 | 实际结果 |
|---|---|
| 32点连续历史和新车辆 | 32次内存状态更新中，老车辆形成`[1,32,2]`；第32槽新车立即生成任务但不进预测集合；打断时间戳后不预测，通过。 |
| 批量Informer形状 | 小型未训练架构对两辆车输出`[2,8,2]`；只验证架构形状，不构成预测能力验收，通过。 |
| 缺少权重 | 合格历史输入、空权重/统计路径触发`PredictionUnavailable`，没有随机正式预测，通过。 |
| 跨RSU ID | 两帧位置从靠近RSU:A转至RSU:B，车辆ID不变、无假进入/离开、每槽一个任务，通过。 |
| 区域外与回入 | 有限区域外预测保留在预测集合，对应步需求为空，下一步回入恢复计数，通过。 |
| 完整窗口退出 | 四步窗口中一步为空即e_eval=0，候选数、GA调用数均为0，预测效用None，通过。 |
| 首槽/事件 | 首槽初始化；上一实际负载产生严格超阈值时才标记移动事件，通过。 |
| 非事件控制 | 预测和搜索替身若被调用即失败；实际未调用、目标保持，通过。 |
| 到达与停止 | 半步剩余距离不越过；到达后速度为0，目标保持，通过。 |
| 剩余期安全 | 两UAV在Hp之后相遇的轨迹被拒绝；检查没有止于预测窗口，通过。 |
| 原目标豁免 | 超出Hp距离的原目标仍可继续跟踪；同点作为新目标被拒绝，通过。 |
| 缺运动参数 | 缺少节点速度映射明确拒绝验证，通过。 |
| 真实GA-KKT前瞻 | 一预测车、四未来步、S=1、GA种群2/一代；两目标合计8次既有GA调用，重复目标无新增调用，通过。 |
| 共同随机流 | 新评价器以相反顺序评价相同两个目标，得到相同J；真实快照repr不变，通过。 |
| 多UAV协调 | 两UAV联合小样例执行36次既有GA调用、评价9个不同联合目标，输出满足剩余期联合约束，实际快照不变，通过。 |
| 缺通信参数 | 空通信参数在预检阶段返回明确缺项，候选数和GA调用数均为0，效用None，通过。 |
| 三时间尺度接口 | 两个内存实际槽使用原MAPPO采集器与原GA-KKT，时隙、终止状态和当前实际位置正确，没有训练，通过。 |
| 非零端点提交 | UAV从(2,2)提交至(3,2)；旧快照仍为(2,2)，下一槽实际位置及通信距离更新，通过。 |
| 实际移动成本 | 1m/s、1s、示例xi=2J/m、Eref=4J得到0.5；传入原finish_slot后的效用扣减符合原权重，通过。 |
| 源码/配置 | 四个相关Python文件AST解析及新增JSON解析通过；保护文件哈希一致。 |

上述网络尺寸、物理数值、GA小预算、任务/区域位置都是内存确定性检查参数，没有写入正式配置。合成坐标不是从A1真实未来读取，也没有冒充Informer输出用于实际场景运行。没有据小样例声称预测精度、实时性或真实业务性能。

## 10. 缺失制品、参数和真实运行条件

| 类别 | 尚缺内容及影响 |
|---|---|
| Informer制品 | 场景匹配的已训练权重、XY训练统计、明确架构参数、统计ID与独立训练/评价划分；无法提供正式位置预测。 |
| UAV物理参数 | 场景高度、三维通信距离、最大速度、最小安全间距仍为null；原初始位置本身仍标记候选，需结合间距验收。 |
| 能耗 | 各UAV每米移动系数与参考能耗；非零实际/预测位移成本不能计算。 |
| 控制与搜索 | 负载不均衡阈值、协调预算、任务场景数与随机种子。 |
| 现有快时标参数 | 正式无线/干扰参数、RSU/UAV CPU、云上传速率和固定单任务CPU频率、GA预算。 |
| 效用标定 | 统一T0仍需按既定独立逐时隙口径校准；系统效用权重待配置，不能以1s代填。 |
| 原MAPPO条件 | 网络参数、训练特征统计、缓存事件参数、回传与缓存参考时间、经独立训练的策略/评价方案仍须按第三阶段接口准备。 |
| 场景与样本 | A1仍是开发候选；正式初始化、训练、校准和评价样本隔离及真实运行验收尚未完成。 |

已有服务大小、缓存预算和背包初值保持2.4.3基准，不属于本阶段新增缺项；1秒基础槽、研究边界和节点ID沿用已有环境。没有增加UAV轨迹预测网络、服务需求预测网络、车辆进出预测或新的缓存/移动触发条件。

结论：算法与单时隙集成接口已实现，真实预测制品和正式参数仍不足，当前不能宣称具备真实A1单时隙完整联合运行能力。可行回退不等于预测器已部署。完成本报告后停止，不自动进行联合训练或完整仿真。
