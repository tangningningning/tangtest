# MAPPO 正式训练启动前置条件确认

最终候选通过 `validate --for-mode train` 等价的只读入口检查，`ready=true`，无校验错误。原环境同样通过只读预检。源 A1 文件元数据仍标识 `formal_10h_ready_in_source_config=false`，验证程序按现有使用声明给出数据地位告警。该告警不阻止按冻结回合计划启动候选训练。新环境需要从原计划第一回合以新运行开始，旧检查点保留用于原环境复现。

| 前置条件 | 验收结果 |
|---|---|
| 配置与指纹 | 独立候选由差异可逐字节重建。参考表、校准清单、输入统计、城市场景和建筑身份均通过校验 |
| Actor/Critic | 实际缓存采集入口生成 45/499 维状态。Actor 保留计数、计算负载、缓存及几何历史通道，以逐服务独占上传代价替换原数据量。Critic 结构沿用 |
| LSTM 与联合动作 | 每个正式回合以原 LSTM 初态开始，逐槽编码。真实容量掩码与可行采样通过，联合旧动作对数概率有限。未添加动作否决 |
| 经验区间及 GAE | 60 槽只读采集核验使用同一合法卸载域和诊断贪心 KKT。受控触发序列在第 2、5 槽生成两个事件，持续异常没有重复登记，原事件区间与 GAE 两个目标均通过。未创建优化器更新 |
| 合法域及物理资源 | 当前槽按有效缓存、当前车辆和 UAV 位置重新构造合法节点。放行正式求解快照，并对同槽贪心诊断结果逐任务核对合法域。匹配及独立评价的边缘和 Cloud 资源核验通过 |
| 数据隔离 | 保留原 496 训练、20 开发选择、20 最终评价和各自种子。训练统计只使用训练划分。各角色请求预热使用同划分前缀与独立种子域 |
| 预热及记录 | 532 回合可完整填 120 秒，4 回合按实际可用长度归一化。分别检查完整与边界回合。当前任务随机流、任务字段和正式初始优化语义保持原样 |
| 旧运行 | 原运行仍在完整批次间暂停，8 个完整回合、1 次 PPO 更新，旧检查点及日志保留 |

验收在 `adaptive_cache_mec` 完成。未启动正式 MAPPO、完整 GA-B 搜索或十小时联合运行。开发及评价性能是贪心 KKT 基线结果，正式策略的学习表现待后续实际训练取得。

本轮接入修改集中在 `request_prewarm.py`、`rsu_service_popularity.py`、`simulation_environment.py`、`simulation_runner.py`、`system_configuration.py`、`cache_mappo_training.py` 和 `uav_mobility_controller.py`。校准与诊断使用 `prepare_run_inputs.py`、`urban_adaptation.py`、`analyze_rsu_deployment.py`、`analyze_urban_candidate.py` 和 `validate_urban_freeze.py`。 [最终校准](./新环境最终参数及正式校准报告.md) · [四项验收](./四项遗留问题一次性解决与最终验收报告.md)
