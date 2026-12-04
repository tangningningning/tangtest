# 事件触发GAE-LSTM-MAPPO算法修改实现报告

日期：2026-12-02。项目：C:\Users\tangning\Desktop\code\adaptive_cache_mec。  
环境：Conda adaptive_cache_mec，所有Python操作均使用该环境解释器并带-B。  
唯一数学依据：根目录最新版《模型2.pdf》（2026-12-02 11:53更新），SHA256：d26db3bc0c5a9aa914cad492872f4898caac6f1c99213ee7bed0da7260c6dd66。已读取第19—24页、式（80）—（87）和算法1；没有采用旧版“不含GAE”的训练定义。

## 1. 完成结果与修改文件

已将事件Monte Carlo优势及Critic目标切换为事件级GAE及lambda价值目标。保留独立LSTM-Actor、集中式Critic、事件触发、动作掩码、节点级PPO裁剪和完整基础时隙序列重放。

| 文件 | 实际修改 |
| --- | --- |
| [cache_mappo_training.py](C:/Users/tangning/Desktop/code/adaptive_cache_mec/cache_mappo_training.py:152) | 完整回合事件区间结算、终止标记、不可变GAE目标、PPO优势/价值目标、零事件短路 |
| [cache_lstm_mappo.py](C:/Users/tangning/Desktop/code/adaptive_cache_mec/cache_lstm_mappo.py:91) | 增加训练语义常量并纳入策略指纹；未修改网络结构、前向或动作生成 |
| [cache_lstm_mappo_parameters.json](C:/Users/tangning/Desktop/code/adaptive_cache_mec/config/cache_lstm_mappo_parameters.json:28) | 在原ppo对象加入lambda_gae:null，更新旧MC说明和训练语义标签 |
| [system_configuration.py](C:/Users/tangning/Desktop/code/adaptive_cache_mec/system_configuration.py:95) | 新训练语义/检查点校验；正式train缺lambda时拒绝；续训lambda须与制品一致 |
| [simulation_runner.py](C:/Users/tangning/Desktop/code/adaptive_cache_mec/simulation_runner.py:304) | 保存GAE制品身份、训练语义和lambda；更新旧MC回合说明 |
| 本报告 | 新增交付记录 |

后两项是现有配置/制品接口的必要联动，没有新增第二套训练入口。

## 2. MC到GAE的具体对应关系

### 区间奖励与终止标记

CacheEpisodeRunner.end_episode()只结算实际事件区间奖励，并记录末事件done=True，其余False。

事件槽为t_k时，区间为[t_k,t_(k+1))；末区间截止T+1。事件发生当槽奖励计入当前事件区间，首个事件前奖励单独记为initial_reward，不构造虚假事件。事件仍可发生在末槽。

旧return_to_go训练字段及MC优势赋值已移除。GAE在批次事件总数确认大于0后、任何优化步骤之前计算。

### TD、GAE及价值目标

[event_gae_targets()](C:/Users/tangning/Desktop/code/adaptive_cache_mec/cache_mappo_training.py:179)按每个完整回合独立处理：

| 模型公式 | 实现 |
| --- | --- |
| （81a） | 最后一个真实事件终止，下一旧价值为0，不额外生成终止事件 |
| （81b） | delta_k = R_k + next_old_value - old_value_k；下一价值来自下一事件动作前状态 |
| （81c） | 从最后事件反向递推A_k=delta_k+lambda_gae×(1-d_k)×A_(k+1) |
| （87） | value_target_k=old_value_k+A_k |
| （82） | 仍使用采样缓存动作之前的全局状态价值，不以局部观测替代Critic输入 |

旧价值采集时已由冻结旧Critic对动作前状态计算。更新前再次验证其与当前冻结版本一致，随后一次性建立EventGAETarget不可变对象及旧概率副本，所有PPO轮次共用。

不使用gamma、gamma^时隙间隔、lambda^时隙间隔、优势标准化或熵项，不跨回合递推。lambda是事件优势估计参数，不改变无折扣系统效用。

## 3. Actor、Critic与LSTM更新

[CachePPOTrainer.update()](C:/Users/tangning/Desktop/code/adaptive_cache_mec/cache_mappo_training.py:266)保持节点级概率比exp(new_logp-old_logp)，以团队GAE代替原MC优势。

Actor每节点分别取负的裁剪代理目标；对每回合全部事件求和后，只除以完整回合数。零事件回合仍计入分母。未改成联合概率比，也未除以事件总数。

Critic仅对真实事件动作前状态回归固定value_target；损失为平方误差总和/(2×实际事件数)，与式（87）一致。

原replay_episode()完整保留：

- 每轮对每个回合从零隐藏/记忆状态开始；
- 重放每个基础时隙局部观测，包括未触发时隙；
- 只在原记录事件时刻取状态，对原动作重算概率；
- 使用相同服务顺序、动作前缀及容量掩码；
- 不重新触发事件、不重新采样动作；
- 事件不重置LSTM，旧概率不变。

零事件批次在进入回放、GAE及优化逻辑前直接返回skipped；不构造价值样本，不调用zero_grad/backward/step，也不会因零梯度Adam更新改变已有动量或参数。

## 4. 配置和旧制品兼容边界

新增字段采用原配置结构：ppo.lambda_gae=null。范围严格为[0,1]，None、布尔值、NaN、越界均拒绝，没有设置0.95等默认值。当前train预检查明确包含lambda_gae缺项并拒绝启动。

训练语义标识为event_gae_no_discount_v1：

- 新CacheEpisode必须显式含该实例字段；缺少该字段的旧MC经验明确拒绝。
- 策略指纹包含新语义标识，保持网络结构不变的同时区分训练版本。
- 新检查点model_family为model2_cache_lstm_mappo_gae_v2，metadata记录training_semantics和lambda_gae。
- 旧v1检查点或不匹配元数据直接拒绝；没有自动迁移或覆盖旧制品。
- train模式从检查点继续时，lambda必须与当前配置一致。
- 未声称保存了Adam内部状态或支持优化器无缝恢复；现有保存范围仍为网络及来源元数据。

新制品的metadata和state_dict已在内存中完成保存接口捕获及加载验证，没有生成权重文件。

## 5. 实际针对性验证

只执行语法/导入、小规模数学样例、两个小网络的微型更新及内存制品检查；没有正式训练、全系统仿真或性能调参。

| 要求 | 实际结果 |
| --- | --- |
| lambda=1退化MC | 事件奖励[6,9,6]、旧价值[4,3,2]时，优势[17,12,4]，价值目标[21,15,6]，严格对应本整数样例MC结果 |
| lambda=0等于TD | 得到[5,8,4]，与事件TD完全一致 |
| 不等间隔奖励 | 7槽奖励[100,1,2,3,4,5,6]，事件在2/5/7槽；区间奖励[6,9,6]，初始化100单列 |
| 按事件递推 | lambda=0.5时优势[10,10,4]，未使用3/2/1槽间隔折扣 |
| 末事件价值0 | 末目标使用next_old_value=0，无额外终止事件 |
| 混合批次Actor分母 | 1个三事件回合+1个零事件回合，按2回合归一化；两个节点首轮损失均约-15.03345871，与独立公式比较一致 |
| Critic事件分母 | 实际3事件，以2×3归一化，首轮损失54.20855713，与独立公式一致 |
| 多轮固定量 | 两轮PPO中目标构造只在轮外执行；旧价值、动作、掩码、旧概率未改变，冻结目标保持一致 |
| 完整LSTM回放 | 每节点保留7个基础时隙观测；从零状态重放后隐藏状态、事件动作概率及掩码恢复一致 |
| 零事件批次 | 在Adam已具有非空历史状态后验证：所有step调用数为0，全部网络及优化器状态逐项完全不变，未调用GAE函数 |
| 旧数据/制品 | 缺少新语义的MC经验与旧v1检查点均拒绝；新metadata/state_dict内存往返通过 |
| 参数拒绝 | lambda为None、负数、大于1、布尔值或NaN均拒绝；正式train配置仍被缺参门禁阻止 |

微型更新仅使用内存网络（每节点LSTM隐藏4维）、人工观测、两轮优化和明确测试lambda=0.5；没有写入正式网络超参数或保存为已训练模型。

## 6. 当前正式训练仍缺的配置

本次不补实验数值。原配置仍待确定：

- ppo.lambda_gae；
- LSTM/共享Critic隐藏维度；
- PPO裁剪epsilon、Actor/Critic学习率和更新轮数；
- 缓存事件EMA系数/阈值、效用权重、缓存成本相关参数；
- 固定节点特征统计、torch随机种子、完整回合批次数量；
- 原系统未齐备的物理参数、任务参考时延、执行窗口及所需模型制品。

因此：**事件GAE训练实现和最小验证已完成，但目前不能启动正式训练。**

## 7. 修改边界与结束状态

核查前后23份源码/配置/PDF的SHA256，仅上述5个正式文件改变，其余18份不变。通信、任务生成、GA-KKT、Informer、UAV控制、拓扑和最新PDF均未修改；缓存触发条件和Actor动作空间保持原实现。

所有新增注释为中文。验证通过标准输入及内存对象执行，没有临时脚本、数据、模型或字节码缓存需要保留；未安装依赖、未删除已有模型/数据/报告。

完成修改、针对性验证及本报告后停止，等待下一步指令。

