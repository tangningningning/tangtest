# 第三阶段：LSTM-MAPPO服务缓存更新算法实现报告

## 1. 依据、实现状态与变更文件

唯一数学依据为根目录最新版《模型2.pdf》（2026-12-01 15:45，SHA256 `c797a94610c0c11f673bdeb3397d1219c20191af64c0f402e5fd1b4536d871da`）。本次读取PDF11—20页的式（39）—（87），同时按系统模型的命中率、效用和缓存成本定义实现接口；以最新PDF为准，没有套用参考工程PPO。特别是PDF20页明确不引入GAE、时间折扣或熵奖励。

限定检查正式代码目录后，只有已有环境、任务、通信、KKT、GA和初始化模块，没有可复用的正式Actor/Critic/LSTM/PPO/经验缓冲实现。`cankao`没有作为依赖，也未导入、运行或复制其算法。

| 文件 | 本次变化 |
|---|---|
| `cache_lstm_mappo.py` | 新增局部特征、独立LSTM/Actor、容量掩码动作、共享集中式Critic、全局状态打包、命中率、系统效用和缓存成本/节点需求反馈辅助函数。 |
| `cache_mappo_training.py` | 新增冻结旧策略批次、逐槽采集器、完整回合经验、事件区间奖励/回报、全序列概率重算和PPO梯度更新入口。 |
| `simulation_environment.py` | 最小扩展CacheManager原子事件更新、当前环境快照缓存更新、服务大小只读接口；原逐槽车辆/任务与覆盖流程保留。 |
| `config/cache_lstm_mappo_parameters.json` | 新增待配置字段及模型规定的训练语义；未知生产超参数保持null。 |
| 本报告 | 公式映射、调用顺序、验证记录与训练条件说明。 |

通信、CPU-KKT、GA、任务生成及模型PDF的哈希检查均确认未变；基准缓存配置和`build_baseline_environment_kwargs()`未修改。没有实现UAV控制或修改三时间尺度结构。

**当前完成的是正式、参数化的缓存算法及PPO接口，并非真实A1训练运行完成。** 必需物理参数、固定训练统计量和训练配置尚缺，详见第10节。

## 2. 公式到模块映射

| 模型2公式 | 实际代码 |
|---|---|
| （2）、（49） | CacheManager继续验证二元配置与节点容量；动作掩码在生成过程中保持可行。 |
| （3）（4） | `CacheManager.apply_event()`只返回新增服务bit；`cache_update_cost()`按新增bit/R_back/T_ca_ref计算归一化更新成本。删除与不变不计下载，任务时延不增加下载时间。 |
| （33）（39） | `hit_rates()`分别计算固定Zipf的系统预期并集命中率和当槽实际任务命中率。 |
| （35）—（37） | `system_utility()`使用外部真实GA-KKT归一化平均时延、实际前段移动成本及当期缓存成本，按原权重合成G(t)。 |
| （34） | `node_demand_loads()`提供完整当前分配下的需求cycle/(W*delta_t)，不继承CPU占用，不作CPU可行性筛选。 |
| （40）—（42） | `CacheEpisodeRunner.finish_slot()`更新实际命中率EMA；`begin_slot()`以此前EMA严格小于阈值触发，首槽跳过。 |
| （45）（46）、（52） | 采集器记录实际事件时刻；缓存从当期动作后立即生效，间隔终点为下一事件或T+1。 |
| （47） | `global_features()`构造动作前缓存/历史负载、当前实际车辆位置/任务、当前UAV位置/最近确定速度和上一槽EMA。 |
| （48）、（56）—（61） | `local_features()`和`slot_local_inputs()`按自身可通信车辆描述生成严格45维输入。 |
| （62）—（65） | 每节点独立`nn.LSTMCell`，每基础槽编码；新回合零状态，事件只调用Actor，不重置h/c。 |
| （66）—（75） | `NodeCacheActor.configuration()`按1—10固定顺序、已采样前缀及剩余容量输出二元条件分布；节点log概率为10项条件log概率之和。 |
| （53）—（55）、（80） | `end_episode()`按真实事件区间累计G(t)，分离初始奖励；每事件回报为该事件直到回合末的无折扣总和。 |
| （81）（82） | 冻结批次旧Critic在事件动作前估计V；回合结束计算固定团队优势MC_return-old_value。 |
| （83）（84） | `replay_episode()`用当前LSTM从零重放全槽观测、重算相同动作和前缀掩码；训练节点比率为exp(new_logp-old_logp)。 |
| （85）（86） | `CachePPOTrainer.update()`逐节点联合更新Actor和其LSTM；事件求和只除完整回合数，含零事件回合。 |
| （87） | 共享Critic使用事件回报回归，损失为平方误差和/(2*事件总数)；全批零事件时跳过更新。 |

没有添加联合节点概率裁剪比、优势标准化、GAE、TD bootstrap、熵正则、奖励折扣、最小事件间隔、触发滞回、额外成本或在线背包修正动作。

## 3. 局部Actor和LSTM

`CacheNetworks.actors[node_id]`中每个节点都有独立`NodeCacheActor`，含各自LSTM权重与Actor权重，不存在节点参数共享。执行Actor只接收本节点的45维输入及本节点h/c，不接收EnvironmentSlot、其他节点缓存或Critic全局向量。

45维顺序严格为：自身上槽缓存10维、可通信车辆请求数/V(t)10维、数据量标准化10维、计算需求标准化10维、平均相对二维位置2维、自身归一化二维位置2维、历史负载1维。V(t)是式（61）明确使用的公共车辆数量标量，不另增加车辆数特征。

`slot_local_inputs()`作为环境侧消息路由器，将当前任务描述只路由给直接可通信节点；`local_features()`只使用该节点的缓存、位置和已路由报告。未知覆盖无法确定应上报哪些车辆时明确报错，不把未知当不可达；当前V(t)=0也不自行补造式（61）的分母。

数据/计算特征统计按节点给定，各有10维`data_mean/data_scale/cycles_mean/cycles_scale`，必须来自训练集并固定用于训练与测试。零方差尺度按PDF取1；没有擅自拟合评价轨迹、使用当前批次动态均值或把未知统计量默认成标准正态。

每个完整回合新建采集器时h/c为零，每次`begin_slot()`首先推进全部节点LSTM，包括首槽和所有非事件槽。缓存事件不会清空记忆，h/c不表示任务队列或执行进度。回合终止后该采集器不可再接收槽，新回合必须另建。

Actor逐服务条件映射采用节点内独立的线性评分头：第f个头接收 `[h, c_1,...,c_(f-1)]` 并输出2个实值评分，对应模型2未限定具体宽度的g_theta映射，不新增决策模块。没有服务重排、连续动作或事后投影。

## 4. 动作掩码、缓存事件和环境更新

每节点生成动作时将剩余容量从K_m开始；当剩余容量小于s_f时动作1被掩蔽为概率0，动作0始终可行。每选择服务后立即递减容量；记录完整二元配置、各步掩码和节点完整动作log概率。原配置始终是可生成配置之一，不强制节点发生变化。

全局事件条件是从第2槽起 `previous_smoothed_actual_hit < hit_threshold`。首槽不触发，槽末用实际任务命中率初始化EMA；后续按delta平滑。低于阈值可连续事件，未加入周期、冷却时间或额外预测条件。

事件发生时全部节点分别采样完整配置。环境执行链为：

```text
runner.begin_slot(pre-action EnvironmentSlot)
  -> local observations -> all LSTMs
  -> prior-EMA trigger
  -> node Actors -> complete node cache configurations
  -> environment.apply_cache_event()
  -> CacheManager.apply_event() atomically validates every node
  -> returned EnvironmentSlot with effective new cache
```

`CacheManager.apply_event()`复用其原有二元/容量验证，对全部节点验证成功才提交；首槽、过期或同槽重复事件被拒绝，未知初值和未验证容量不能进入正式事件更新。返回每节点新增bit用于成本；不变或删除对应0。CacheManager不保留全部历史快照，更新后请求早于最近事件的缓存快照会报错，防止把当前配置重新标记成过去状态。

`Model2Environment.apply_cache_event()`要求当前开放环境、当前时隙与未过期缓存快照，返回同一时隙的新不可变快照。调用方必须使用返回快照继续UAV控制（如以后实现）和快时标任务卸载，不能继续使用旧快照；这里不提前改变UAV实际位置。

缓存成本参数在更新前检查，缺R_back或缺发生新增节点的T_ca_ref时拒绝评价。服务大小必须与CacheManager一致。一个槽只能`finish_slot()`一次，更新成本只在动作发生槽计入一次，不会在事件间重复收费。

## 5. 集中式Critic

使用单个`CentralCritic`，为显式配置宽度的两层映射（隐藏层Tanh，标量价值输出）。输入不是Actor局部观测，而是式（47）全部集中式训练信息的确定性打包。

固定维度为 `11*M + 6*max_vehicles + 4*U + 1`：每节点10个动作前缓存位及历史负载；每辆车presence mask、当前x/y、服务ID、数据量、计算量；每UAV当前二维位置和最近已确定的二维控制速度；最后为上一槽EMA。车辆按ID固定排序，未占用行补零并有presence mask区分；超过显式`max_vehicles`时拒绝，不丢弃车辆。位置/任务仍是当前真实状态，UAV速度必须由调用方提供真实已确定值，不能使用未来预测代替。

车辆padding及顺序是变长全局状态的有限维表示，不增加优化变量；输入仍不被宣称为严格马尔可夫状态。RSU固定位置属于场景常量，局部输入包含自身位置；全局表征按式（47）不额外加入无关Actor私有观测。

批次采集前`FrozenCollectionBatch`深拷贝Actor/LSTM和Critic并冻结参数；事件时刻先构造动作前global_state并估值，再采样动作。共享旧Critic值与回报形成团队优势，所有Actor使用同一优势。

## 6. 奖励累计、经验和PPO

`finish_slot()`由当前有效缓存和实际任务计算H_all/H_obs，接收快时标算法给出的归一化平均完成时延、前一实际运动区间的归一化移动成本和当前节点需求负载。各值缺失时拒绝，不能以0替代；首槽缓存/移动成本必须是0。当前没有运行UAV控制，也没有伪造移动成本。

完整回合存储包括每节点全部基础槽局部输入、每槽采集时h/c、真实事件槽、完整动作、掩码、旧log概率、动作前全局状态、旧价值和每槽G(t)。旧h/c仅用于采集核对，训练必须使用当前参数全序列重算，不能把旧隐藏状态作为当前网络的截断起点。

事件t_k区间为 `[t_k,t_(k+1))`，最后终点为T+1；首次事件前为R_init，无事件则整回合效用归入R_init。每事件MC回报为 `sum_(t=t_k..T) G(t)`，初始化奖励不进入其Actor梯度。记录区间、回报和 `advantage=return-old_value`，训练期间全部保持固定。

PPO开始前用当前未更新参数重放旧策略，核查每槽h/c、采样动作log概率和容量掩码一致；参数指纹必须与采集批次一致，拒绝旧批次被再次当成新on-policy批次。每个epoch重新从零重放完整序列，在原事件时刻teacher forcing评价原动作，不重新判断事件或采样。

每节点分别最小化负的PPO裁剪目标，优化器同时包含该节点Actor和LSTM参数，保留整个回合的时序反向传播。节点网络不共享图或参数。Actor按完整回合数归一化，零事件回合无梯度但占分母；Critic按总事件数归一化。无事件批次不执行任何优化器步骤。优势不随Critic在该批次更新而重算。

## 7. 调用接口与边界

生产代码接入必须使用已批准缓存入口；新增工厂内部明确调用`build_baseline_environment_kwargs()`：

```python
from cache_lstm_mappo import create_baseline_environment, NetworkParameters
from cache_mappo_training import FrozenCollectionBatch

# 所有参数来自获批配置；此处不提供生产数值。
environment, networks = create_baseline_environment(
    project_root, NetworkParameters(**configured_network), seed=configured_task_seed
)
batch = FrozenCollectionBatch(networks)
runner = batch.episode(
    environment, configured_service_sizes_bit, fixed_training_statistics,
    configured_trigger, configured_utility_weights,
    configured_backhaul_rate, configured_cache_cost_references,
)
# 每基础时隙：
pre_action = environment.step()
effective, triggered, cache_cost = runner.begin_slot(pre_action, previous_actual_uav_velocities)
# 调用方基于effective执行既有快时标求解，并取得真实指标。
runner.finish_slot(actual_normalized_mean_delay, actual_previous_movement_cost, actual_node_loads)
# 完整观察回合结束后：
# episode = runner.end_episode()
# trainer.update([episode, ...])  # 显式训练入口，采集不会自动启动训练。
```

示例展示接口顺序，不是本次已执行的真实训练脚本。工厂保持9个RSU、3架UAV及服务1—10，基准c(0)仍由原背包生成。torch随机种子须由训练调用方在网络初始化/采样前明确设置，配置文件未给生产默认值。

当前采集器要求完整声明的环境回合，`end_episode()`会拒绝少于`environment.num_slots`的截断前缀；没有擅自把当前10小时窗口切成训练回合。后续若使用较短回合，应先明确独立训练/评价数据划分并构造对应完整环境观察期，再进行训练，不能用删失的半回合假冒终止。

## 8. 实际执行的确定性检查

Python均运行于`adaptive_cache_mec`，已安装PyTorch `2.11.0+cu130`，没有安装依赖。使用无临时脚本的内联`python -B`；没有10小时仿真或正式训练。

| 检查 | 实际结果 |
|---|---|
| Actor私有参数与局部访问 | 两节点参数对象无交集；改变B节点缓存不改变A的局部输入，而集中式状态改变，通过。 |
| 输入维度与Critic | 局部45维；Critic以完整全局表征估值，采样前执行，通过。 |
| LSTM逐槽推进 | 两个5槽内存回合全部保存5个输入/h/c；未触发槽仍更新，通过。 |
| 首槽与事件阈值 | 内存实际任务序列产生事件槽3、5；槽1、2、4不触发，通过。 |
| 掩码与容量 | 二元动作依次耗用剩余空间，满容量后动作1被掩蔽；全部CacheManager快照容量可行，通过。 |
| 更新原子性 | 首槽事件、超容量配置、重复同槽事件被拒绝；失败后缓存不变，通过。 |
| 奖励/费用 | 第3槽新增2bit、在内存R_back/T_ca_ref样例下成本0.2，第5槽保持配置成本0；各槽只记录一次，通过。 |
| 实际区间与MC回报 | 两事件区间[3,5)、[5,6)，R_init+全部区间奖励等于全槽效用和；MC回报等于事件槽至终止槽的和，通过。 |
| 同动作概率与全序列重算 | 旧h/c逐槽重算一致，原动作log概率与掩码恢复一致，通过。 |
| PPO归一化 | 单次小型合成批次更新（一个两事件回合+一个零事件回合）验证Actor分母为2个完整回合，非2事件或各回合事件均值，通过。 |
| 零事件批次 | 显式更新入口返回skipped，参数指纹未变，通过。 |
| 非事件历史梯度 | 对较早非事件输入求导，后续事件log概率对该输入及LSTM权重梯度非零，通过。 |
| 基准接入与真实缺参 | 仅读取A1首槽26任务，工厂保留12Actor和12个valid初始缓存；因UAV覆盖未知，局部观测采集明确拒绝，通过。没有运行真实PPO采集或搜索。 |

内存测试的网络宽度、概率阈值、学习率、服务大小和物理量都是小规模算法验证样例，未写进任何生产配置。唯一一次带优化器步骤的运行是上述合成批次数学检查，不是正式训练或性能实验。

## 9. 配置字段与待配置项

`config/cache_lstm_mappo_parameters.json`全部未知生产数值保持null：

- 网络：LSTM隐藏维度、Critic隐藏宽度、最大活动车辆容量；
- 事件：EMA delta、实际命中率阈值；
- 系统效用：alpha_hit、alpha_delay、beta_cache、beta_movement；
- 更新成本：R_back、每节点缓存成本参考时间；
- 训练：PPO clip epsilon、Actor/Critic学习率、epoch数、完整回合批量、torch种子；
- 特征：由训练数据确定并冻结的每节点10维数据/计算均值和尺度。

配置记录中明确“无折扣Monte Carlo、Actor按回合平均、Critic按事件平均、不含熵/GAE”，这些是模型规定的语义，不是待调的开关。配置文件目前是参数入口清单；调用方读取后分别构造数据类，不会在导入模块时自动开始训练。

## 10. 当前训练条件与未实现内容

**目前不能启动真实A1正式训练。** 缓存预算和初值已确定，但UAV高度/三维覆盖、真实速率与CPU/云参数、统一T0独立校准值、效用和触发参数、训练特征统计量及正式训练数据/回合划分仍不足。尚不能计算真实完整每槽效用，代码不以0替代这些缺项。

本阶段已实现Actor/LSTM、共享Critic、缓存事件执行、成本及效用公式接口、完整回合经验、事件奖励与PPO更新；没有实现Informer、UAV目标搜索/运动、补造实际移动能耗、训练调度/检查点平台或完整三时间尺度运行主程序。现有通信/GA-KKT作为明确的快时标调用方接口复用，不改写其公式。

后续应先批准并补齐配置、独立数据划分与物理参数，进行真实单槽和短完整回合接口验收，再按单独指令开始正式训练。本阶段完成代码、必要数学检查和报告后停止。
