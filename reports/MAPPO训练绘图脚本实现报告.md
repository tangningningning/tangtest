# MAPPO 训练绘图脚本实现报告

新增 `plot_training_results.py`，在 `simulation_runner.py` 接入后台更新，并在 `cache_mappo_training.py` 保留梯度裁剪前的 Actor/Critic 范数供后续分析。网络、损失、训练调度和正式配置未改动。 [绘图脚本](<C:/Users/tangning/Desktop/code/adaptive_cache_mec/plot_training_results.py>)

| 图 | 数据来源与口径 |
| --- | --- |
| `01_system_utility` | 正式回合累计系统效用除以结算槽数，保留正负号。 |
| `02_task_completion_delay` | 实际上传与计算完成时延，先逐槽平均、再对时隙等权。任务等权时延与归一化时延在 CSV 中各自保留。 |
| `03_service_hit_rate` | 每回合分别汇总预期和实际命中率，图示为固定 0–100% 的百分比。 |
| `04_adjustment_cost` | 缓存与移动成本分别按时隙平均，再乘本次运行配置快照中的 `beta_cache` 和 `beta_movement`。 |
| `05_development_utility` | 每次已结算的正式开发集评价产生一个点，标记已训练策略的最佳观测点，并记录历次已训练最优值。最终测试集不纳入。 |

前四图默认使用截至当回合的最近 20 个有效训练回合。缺失指标保留空值。开发图直接显示已发生的评价，无平滑和补点。补充的回合字段为缓存成本均值、移动成本均值和任务等权时延。旧日志用完整逐槽记录回算。模型选择日志新增策略是否已训练的标记。

```powershell
conda activate adaptive_cache_mec
python plot_training_results.py --run-dir "results/model2/A1_10h/<run_id>" --smooth-window 20
```

输出位于该运行的 `figures/` 与 `plot_data/`。每张有数据的图同时保存矢量 PDF 和 300 dpi PNG，两个 CSV 分别为 `training_curves.csv` 和 `development_curves.csv`。

正式训练在每批 8 回合、应做的开发集评价及检查点全部结算后，触发独立 Agg 进程更新图表。训练期间不等待绘图，结束时等待最后一次输出写完。续训沿原运行日志追溯至所恢复的边界，合并曲线写入续训目录。中止、重复未提交、联合试验、独立 GA 和最终评价记录排除。绘图故障写入 `plot_warnings.jsonl`。给正式训练命令添加 `--no-auto-plot` 可关闭自动绘图。

使用已完成的真实 60 秒联合试验，在临时目录验证前四张图、两个 CSV、单点与负效用输出。核对了 7 × 5 英寸、矢量 PDF 和 2100 × 1500 像素 PNG。正式入口排除了该试验及中止训练。通过边界元数据验证了续训裁剪逻辑。当前没有已完成的正式开发集评价，第五图按无数据分支跳过。临时文件与图片已清理，本次未启动训练或仿真。

实现本地提交为 `8bacba69972e16a233cce411151b8dc6efb959fe`。未推送远程。
