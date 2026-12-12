# DEV历史资产清理与正式项目代码收尾报告

日期：2026-12-12。项目：`adaptive_cache_mec`；环境：`adaptive_cache_mec`。

## 删除的资产

| 类型 | 路径与处理 |
| --- | --- |
| MAPPO DEV 冻结任务 | `results/model2/A1_10h/mappo/episode_plan.json` 删除 `episodes_by_mode.selection` 的 20 个窗口；保留 496 个 TRAIN、20 个 EVALUATE 窗口及原随机种子。 |
| Informer 验证样本 | 删除 `data/model2_preparation/A1_10h_stage6/informer/development.npz`（51515 条样本、903132 字节）；保留 `train.npz` 和训练 XY 统计。 |
| Informer 验证代码 | 删除 `informer/informer_sample_bias.py`；从 `informer/informer_training.py` 删除开发集加载、完整开发评价、Best 开发损失选模、Early Stopping、`bias` 入口及验证专属烟测。 |
| 验证结果与报告 | 删除 `results/model2/A1_10h/informer/metadata.json` 和 `reports/Informer训练执行器实现与链路验证报告.md`。 |
| Best DEV 模型 | 清理前后均无 `cache_policy_best.pt`、`best.json` 或 `formal_best_dev` 生成路径或实际文件；未删除必须保留的 Informer 推理权重 `informer_best.pt`。 |

`development_1h` 划分及 `data/model2_preparation/task_arrivals/model2_a1_gaB_20261203_6rsu_2uav_v2/` 未删除：该时段同时是已登记 GA-B 冻结任务来源，不能按文件名误判为 MAPPO DEV 专用数据。`development_candidate` 是 A1 交通来源状态，保持原值。外置历史 ZIP 不属于本项目清理范围；当前制品清单已不再要求其中的验证 NPZ。

## 代码与配置收尾

- `config/project_config.json` 移除 Informer `patience`、`sample_selection_review`；MAPPO 正式配置不包含 DEV 评价或选模字段。
- `informer/prepare_informer_data.py` 只制备 TRAIN 监督样本；`informer/informer_training.py` 只读 TRAIN 并在固定完整 Epoch 后保存模型；`informer/informer_predictor.py` 不再把历史 Best 开发损失作为推理加载条件。网络结构、预测公式、训练统计和现有预训练权重未改。
- `core/system_configuration.py` 不再要求开发数组、开发划分 ID 或选样审批字段；仍核对训练数组、训练统计、场景和推理权重。GA-B 到达档案改为核对原划分的实际角色、边界、来源及未变的任务、模型和生成器，不再因 Informer 清单变化拒绝历史任务。
- `tools/reproduce_frozen_a1_manifests.py` 不再生成 selection；`data/model2_preparation/A1_10h_stage6/split_manifest.json`、正式回合计划、`data/artifact_inventory.json` 与 `data/a1_10h_frozen_bundle_manifest.json` 已同步移除验证制品引用并更新身份。旧训练运行目录未删除或覆盖。
- `README.md` 更新正式流程与输入说明；`tests/test_targeted_regressions.py` 删除废弃 selection 字段；`training/mappo_checkpoint.py` 保留必要历史检查点兼容逻辑，仅修正其过时注释。无 MAPPO 训练期 DEV 调用、Best DEV 保存或 selection 选模分支。

保留的 `informer_best.pt` 内嵌原训练时的开发集元数据，属于该不可改写权重的历史来源记录；正式代码不读取这些选模字段，也不再保留对应验证数据或独立元数据文件。

## 必要检查

| 检查 | 结果 |
| --- | --- |
| Python 语法及关键模块导入 | 7 个直接相关源码语法检查通过；Informer 训练、预测器与正式配置模块导入通过。 |
| TRAIN / EVALUATE 数据 | TRAIN 计划 496 回合、Informer TRAIN 329386 条样本可读取；独立 EVALUATE 计划 20 窗口，均为 `evaluate_2h`。 |
| Informer 推理 | 原 `informer_best.pt` 经正式 `InformerPredictor.load()` 加载成功，6 个已完成 Epoch，推理模式已启用。 |
| 正式训练配置 | Batch=4、每 8 Episode 检查点、Actor LR=0.0001、Critic LR=0.0003、PPO 最大 Epoch=10、Target KL=0.02、Gradient Clip=0.5 均保持。实际冻结 TRAIN 清单为 496 回合。 |
| 检查点恢复 | 现有 `save_training_checkpoint`/`restore_training_checkpoint` 临时往返通过；8 个 Actor、网络指纹、Episode 和 PPO 计数一致，临时文件已自动清理。 |
| 最终策略加载接口 | 历史 Batch=2 `cache_policy_final.pt` 经正式 `load_policy` 严格结构加载成功；当前 Batch=4 尚无完成训练的最终模型，未冒充新正式 EVALUATE 准入。训练完成后的正式发布函数仍调用同一加载器校验新最终模型。 |
| 训练与 GA 准入 | `validate --for-mode train --train-episodes 496` 和 `validate --for-mode ga` 均为 `ready=true`、`issues=[]`。保留原有 `development_candidate` 来源警告。 |
| 静态调用与 Git | 正式源码无 DEV 评价、Best DEV 生成函数调用；`git diff --check` 通过。未启动训练或仿真。 |

变更前项目实际文件数 **3153**；删除 4 个实体文件并新增本报告后 **3150**（均不计 `.git`，其余历史 TRAIN 运行目录保留）。原始轨迹、正式 TRAIN/EVALUATE 数据、校准、GA-KKT、UAV、缓存算法和 MAPPO 网络未改。

GitHub：代码清理提交 `56f1504` 已推送至 `origin/main`；本报告随正式分支的后续文档提交同步。当前旧 Batch=2 检查点与已更改的冻结清单身份不同，不应作为新的 Batch=4 训练恢复源；新训练检查点保存与恢复接口已通过定向检查。
