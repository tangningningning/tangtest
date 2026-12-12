# DEV残留资产最终清理报告

日期：2026-12-12；环境：`adaptive_cache_mec`。本轮只核查训练绘图、历史结果、Informer 权重和 `development_1h` 四类资产。

| 清理对象 | 实际用途 | 最终处理 | 原因 |
| --- | --- | --- | --- |
| DEV 绘图分支 | `tools/plot_training_results.py` 只读取正式 TRAIN 已提交批次，绘制 7 类 Episode 指标和 8 类 PPO 指标。 | 保留正式绘图器；无 DEV 分支可删 | 源码无 DEV、Best DEV、selection 曲线读取或绘制调用。历史 Batch=2 的 496 个 Episode、248 次 PPO 更新均能被只读提取。 |
| 历史 DEV 日志 | 当前 `results/model2/A1_10h/` 的两个运行目录分别为中断 TRAIN 和完成的 Batch=2 TRAIN；未找到独立 DEV 运行目录、Best DEV 指针或专用曲线文件。 | 保留 TRAIN 运行资产；无纯 DEV 文件可删 | 删除混合训练目录会损失历史模型和训练记录。相关研究报告只记录历史分析，不是可执行 DEV 结果。 |
| Informer 权重 DEV 元数据 | `informer_best.pt` 内有 `sample_selection_review`、`development_split_ids`、`best_development_loss`、`best_epoch`、`training_parameters.patience` 和 `dataset_artifacts.development`。正式推理和当前训练均不读取这些字段。 | 保留权重原字节 | 权重是外置冻结制品，整文件 SHA256 是当前制品清单及历史 Batch=2 最终策略的身份字段。重序列化会改变权重文件和侧车的哈希，使旧策略身份及原冻结 ZIP 的恢复记录失效。依任务要求，不为剥离历史元数据破坏这些正式/历史资产。 |
| `development_1h` | `experiment.task_arrivals.split_id` 指向该划分；GA-B 冻结任务 manifest 登记相同来源，加载器按该划分核对角色、边界和任务来源。TRAIN/EVALUATE 回合计划不使用该划分。 | 保留划分和 GA-B 档案 | 这是当前 GA-B 冻结任务的必要输入，不是仅供已取消 DEV 验证的数据。交通来源状态 `development_candidate` 保持原值。 |

## 文件与代码处理

- **实际删除文件：无。实际修改代码文件：无。** 上轮已删除 Informer 的 `development.npz`、专用验证模块、独立元数据文件、MAPPO selection 20 个回合及专用报告；本轮未发现可进一步安全删除的纯 DEV 文件。
- 保留 `results/model2/A1_10h/informer/informer_best.pt`、`informer_best.pt.sha256.json`、训练 XY 统计及 `train.npz`，用于正式 Informer 推理与训练输入。原权重 SHA256 为 `54d1c2c242a3a06bc14234a7a6cf90b46cbb04b7e9c31a362f1cf6f1e8c7b467`。
- 保留 `data/model2_preparation/A1_10h_stage6/split_manifest.json` 中的 `development_1h`、配置中的 GA-B 来源引用、v2 冻结任务 manifest 和 task_records；保留两个历史 TRAIN 目录及正式研究报告。
- 独立 EVALUATE 入口仍在 `simulation_runner.py`，正式 20 窗口计划可读。当前项目**没有独立 EVALUATE 绘图命令**；训练绘图器原本只支持 TRAIN，本轮未删除任何 EVALUATE 绘图能力，也未虚构一套未验证的新绘图流程。

## 定向检查

| 检查 | 结果 |
| --- | --- |
| Python 语法、关键模块导入、正式绘图入口 | 5 个相关模块语法和导入通过；`plot-training-results --help` 正常；7+8 类训练图字段完整。 |
| 历史训练绘图读取 | Batch=2 运行的 496 个 Episode 和 248 次 PPO 更新读取成功，未写入或重画图。 |
| Informer 加载及数值一致性 | `InformerPredictor.load()` 两次严格加载通过；相同两条 TRAIN 历史输入的 `[2,8,2]` 预测逐位相同，输出 SHA256 均为 `a026f38bc02dfc3ea76575de4e6fe2947c83968a57a8a1a91c9ea607f94256cd`；权重文件未改。 |
| GA-B 冻结任务 | `validate --for-mode ga` 为 `ready=true, issues=[]`；首条冻结记录为时隙 1、来源时刻 22201 秒、25 个任务。 |
| TRAIN / EVALUATE 数据 | `validate --for-mode train --train-episodes 496` 为 `ready=true, issues=[]`；冻结回合计划为 TRAIN 496、独立 EVALUATE 20。未运行完整 EVALUATE。 |
| DEV 残留调用与 Git | 正式绘图、训练、预测与入口源码中无 DEV 评价或 Best DEV 调用；`git diff --check` 通过。无临时脚本或文件留存。 |

GitHub：本报告提交并同步至 `origin/main`；本轮没有修改算法、权重、训练数据或历史 Batch=2 模型。
