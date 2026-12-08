# 本轮正式代码修复与 GitHub 同步报告

2026 年 12 月 8 日，Windows，Conda `adaptive_cache_mec`

修复提交 `512c8beef7cf32cbbaddfec58de3ce64f3a5e7bc` 已推送到 GitHub `main`。推送后复查了 GitHub 与本地提交 SHA，随后删除误建的远程分支。最终 GitHub 仅有 `refs/heads/main`。 [提交](https://github.com/tangningningning/tangtest/commit/512c8beef7cf32cbbaddfec58de3ce64f3a5e7bc)

## 初始 Git 状态

| 项目 | 实查 |
| --- | --- |
| 工作分支和仓库 | 唯一本地分支 `main`，远程 `origin` 的获取和推送地址均为 `https://github.com/tangningningning/tangtest` |
| 初始提交关系 | 本地 HEAD、`origin/main` 和 GitHub `main` 同为 `963b92c807b6bbd3daf5a00357ef6bc7023cf84e`，领先 0，落后 0 |
| 初始暂存区和工作区 | 暂存区为空。实际 Git 内容差异为空。状态中的 `optimization/solve_snapshot.py` 源于既有工作区换行记录，净化后的 Git blob 与 HEAD 相同。101 个普通未跟踪路径全部保留 |
| 误建远端分支 | `refs/heads/fix/worker-collect-status-guard-963b92c` 初始指向 `0a7db9522e6aadd128fc0065189ccb1f7668f18f` |

只将远端修复提交对象取到现有 Git 对象库。未为其创建本地或远端跟踪分支，未切换、合并或 cherry-pick，其共同祖先为初始 `main`。八个修复提交共涉及此次核对的四个文件。

## 远端修复核验及本地实施

| 范围 | 核验结果与最终处理 |
| --- | --- |
| Worker 异常状态 | 接受初始化思路。进入采集前初始化 `status`，等待每个 Future 时清空上一回合状态。父进程提交、首个 Future、合并或读取失败时保留原异常，并按实际状态记录 `task_completed`。 [采集](../training/training_rollout_workers.py#L132) |
| Worker 诊断合并 | 远端整目录标记只有在全部日志合并完成后更新，无法覆盖已写入部分日志后失败的情形。训练批次日志与运行诊断日志也可能是不同目录。正式实现把普通回合日志继续按顺序合并，Worker 诊断在 Future 停止写入后只向运行诊断日志转发一次。若已返回的失败摘要没有写入子日志，由同一个转发入口补记。同一回合、阶段和时隙下内容不同的诊断全部保留。若读取或写入异常，继续处理可读取的其他目录，保留原暂存并报告原因，避免重试未能确认是否已落盘的记录。 [回合日志](../simulation_runner.py#L130) · [诊断转发](../training/training_rollout_workers.py#L98) |
| 策略发布及回滚 | 远端分支没有修改清理路径，本地修复了清理错误覆盖发布错误的问题。创建本次专用的 `mappo_formal.pending` 后，写权重及 sidecar，按正式加载规则复验，再原子重命名。失败时分别尝试清理权重、sidecar 和空目录，清理异常附在原异常上。已有正式目录和其他调用占用的暂存目录保留。文件系统拒绝删除时，明确报告并保留无法移除的文件。 [发布](../simulation_runner.py#L855) |
| 锁定环境及策略身份 | 首先验证锁文件 Schema 1、规定的 `adaptive_cache_mec` 名称和身份摘要，再按 `sys.prefix` 核对活动 Conda 环境，使用 `runtime_environment()` 与同一个规范 JSON SHA256 函数核对完整包身份。预检重查锁文件原始字节，执行入口再次核对；原始字节用于本次变更检测和快照审计，检查点和正式策略使用规范环境摘要，避免 Windows 换行造成假冲突。 [环境锁](../environment.lock.json) · [预检](../core/system_configuration.py#L397) · [入口指纹](../core/system_configuration.py#L313) |
| 检查点、配置及策略 | 正式策略兼容要求训练参数、计划、源码、Informer 和训练环境五项身份齐全，继续核对原始配置摘要的格式和来源、sidecar、Actor/Critic 结构、严格张量加载和实际策略指纹。启动时运行快照摘要须匹配锁定环境，TRAIN 再核对完整检查点身份中的运行环境，发布也要求实际训练身份与预检一致。训练恢复函数未改动，原有配置、输入、源码、回合、运行与状态校验均保留。新源码仍受原源码指纹限制，旧身份没有获得放行。 [策略加载](../core/system_configuration.py#L139) · [执行入口](../simulation_runner.py#L1092) · [严格恢复](../training/mappo_checkpoint.py#L181) |
| README | 补充实际已启用的环境预检和正式策略环境身份要求。 [正式使用说明](../README.md) |

受控工作区按 SHA256 比对，只有上述四个批准路径在报告生成前发生内容变化。正式配置、环境锁文件、数学模型、Actor/Critic 与奖励实现、GA-B 和 KKT 参数、UAV 约束、冻结轨迹和任务、训练结果、检查点及历史实验记录保持原始字节。本轮未删除项目资产。

## 验证

| 验证 | 实际结果 |
| --- | --- |
| 三个 Python 模块语法 | 在 `adaptive_cache_mec` 用 AST 解析通过 |
| Worker 定向检查 | 使用真实 Future 对象和实际 JSONL 写入，模拟池提交与处理结果。验证首个提交和 Future 故障传递原异常，已经合并普通日志的回合不会重复写诊断，尚未合并的回合仍保留诊断。相同位置的不同诊断、缺少子日志时的失败摘要补记、写入后报错时保留原暂存均通过 |
| 发布回滚 | 在系统临时目录验证权重部分写入、sidecar 写入、原子重命名失败后的清理。模拟文件被占用，确认继续清理其他文件并保留重命名原异常。已有发布结果和其他调用的暂存目录均未覆盖 |
| 环境锁定 | 活动环境 117 个 Conda 包、28 个 pip 项与锁文件身份一致。规范 SHA256 为 `523f64a87ece967a6ffbc8143893c72a50fe84fdc9a37ffd48d82da5387a6eb0`。错误的包构建、摘要、环境名称和 Schema 均被拒绝。等效 CRLF 文件身份不变，预检后换写锁文件时执行校验会拒绝 |
| 正式策略身份 | 临时随机初始权重经过正式发布和严格加载。验证五项身份分别不匹配均拒绝，缺少活动环境身份也拒绝。临时权重、sidecar 和目录均已清理 |
| 严格检查点 | 使用内存中的检查点载荷验证运行环境、回合和配置三类不匹配均被现有恢复入口拒绝。没有恢复、覆盖或修改真实检查点 |
| 只读预检 | 最终版本 TRAIN 预检通过，496 个训练回合、20 个 DEV 选模回合；GA 只读预检通过。数据来源仍报告 `development_candidate`。未运行真实 `run` 或 `evaluate` 回合，也未执行 Windows 实际 Worker 采集、完整测试套件、MAPPO、SUMO、Informer 推理或训练、GA、KKT 求解 |
| Git 检查 | `git diff --check` 和暂存差异检查均通过。提交只包含四个指定文件，未使用 `git add -A` |

## 提交、推送和最终分支

- 实际提交四个文件。 `training/training_rollout_workers.py`、`simulation_runner.py`、`core/system_configuration.py`、`README.md`。
- 本地在 `main` 上创建一个提交，父提交为 `963b92c807b6bbd3daf5a00357ef6bc7023cf84e`。普通推送成功后，以实际远端查询确认 HEAD、`origin/main`、GitHub `main` 均指向 `512c8beef7cf32cbbaddfec58de3ce64f3a5e7bc`，并核对该提交中的四个文件。 [GitHub 提交](https://github.com/tangningningning/tangtest/commit/512c8beef7cf32cbbaddfec58de3ce64f3a5e7bc)
- 删除前同时重新核对远端主分支和误建分支，确认误建分支最新 SHA 仍为 `0a7db9522e6aadd128fc0065189ccb1f7668f18f`，随后执行授权的分支删除。删除成功，实际远端列表仅剩 `refs/heads/main`。本地也仅有 `main`，领先和落后均为 0。
- 保留用户原有的 101 个普通未跟踪路径。此报告在远端操作完成后生成，作为本地交付，以便记录已发生的提交、推送和分支删除结果。暂存区为空。
