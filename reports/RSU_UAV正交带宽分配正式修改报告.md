# RSU/UAV 正交带宽分配正式修改报告

核验日期为 2026 年 12 月 4 日，使用 Conda 环境 `adaptive_cache_mec`。RSU/UAV 正交带宽分配已接入正式代码和配置。使用既有冻结任务的定向验证通过。逐服务参考时延重校准受原始校准任务文件缺失阻塞，正式搜索入口保持关闭。[正式配置](<C:/Users/tangning/Desktop/code/adaptive_cache_mec/config/project_config.json>)

## 1. 最终通信参数

| 参数 | 正式值 |
|---|---:|
| 每个 RSU 的独立总上行带宽 | 20,000,000 Hz |
| 每架 UAV 的独立总上行带宽 | 20,000,000 Hz |
| 每辆车的发射总功率 | 0.2 W |
| 噪声功率谱密度 N₀ | 5×10⁻²¹ W/Hz |
| RSU、UAV 全带宽噪声 | 各 1×10⁻¹³ W |
| Cloud 全局共享上行与共享 CPU | 20,000,000 bit/s 与 20,000,000,000 cycle/s |

## 2. 模型2通信公式修订说明

项目内的权威数学版本是 2026 年 12 月 2 日生成的 37 页 PDF。项目内检出的 Word 文档为 11 月 27 日的早期候选，未找到与该 PDF 匹配的可编辑主文件。以下为独立于原 PDF 的通信替换说明。原 PDF 的 SHA256 仍为 `d26db3bc0c5a9aa914cad492872f4898caac6f1c99213ee7bed0da7260c6dd66`。[原模型2 PDF](<C:/Users/tangning/Desktop/code/adaptive_cache_mec/模型2.pdf>)

对边缘接收节点 m，在给定卸载指派 z 后，定义

$$
\mathcal V_m(t)=\{v:z_{v,m}(t)=1\},\qquad n_m(t)=\sum_v z_{v,m}(t).
$$

当 $n_m(t)>0$，对所有 $v\in\mathcal V_m(t)$，以以下定义替换原式（28）、（29）的通信计算

$$
B_{v,m}(t)=\frac{B_m}{n_m(t)},\qquad
\sigma^2_{v,m}(t)=N_0 B_{v,m}(t),\qquad I^{\mathrm{intra}}_{v,m}(t)=0,
$$

$$
R_{v,m}(t)=B_{v,m}(t)\log_2\!\left(1+\frac{P_vh_{v,m}(t)}{N_0 B_{v,m}(t)}\right).
$$

同节点各车辆的子带互不重叠，节点之间沿用无跨节点干扰假设。空节点分配带宽为零且不求速率。车辆所分带宽由候选指派唯一确定，未增加带宽决策变量。式（22）–（27）的信道增益保留。式（30）继续使用 $T^{\mathrm{tr}}_{v,m}(t)=D_v(t)/R_{v,m}(t)$，完成时延仍为上传时延加计算时延。Cloud 仍走独立共享上行。IV-C 调用原式（96）、（106）时，候选成员变化后重算受影响节点的等分带宽、动态噪声与速率；接收功率汇总仅用于统计和一致性检查。目标、遗传操作、CPU 分配公式均保留。

## 3. 代码接入与必要验证

| 修改位置 | 作用 |
|---|---|
| `communication_model.py`、`network_topology.py` | 正式读取总带宽与 N₀，校验全带宽噪声。按候选实际指派统计每个节点人数，逐链路计算子带、动态噪声、速率。既有干扰查询接口对边缘链路返回 0。 |
| `solve_snapshot.py`、`offloading_ga.py` | 快照只记录候选边缘链路的静态增益、节点总带宽和 N₀。完整评价重算全部候选链路，增量评价重算两个受影响节点的整个成员组。最佳链路记录验证动态带宽和噪声。 |
| `prepare_run_inputs.py`、`project_configuration.py` | 独立校准读取经过原始哈希验证的冻结任务行，并通过同一个 `evaluate_edge_node → evaluate_assignment` 计算速率。保留 C 固定点和最近合法节点策略，保留原事件阈值。 |
| `config/project_config.json`、`.gitattributes` | 登记新通信参数及正交版校准目录，暂停旧参考值；为原任务流和未来新校准制品保留稳定的 Git 字节。 |

用既有 `development_1h` 冻结第 1 槽的 **25 项任务**验证。对任务 `1:1` 比较两个明确指定的合法指派，从 RSU:R00 移到 UAV:U0。原 RSU 人数从 2 减为 1，UAV 人数从 0 增为 1。移动任务的带宽从 10 MHz 变为 20 MHz，动态带内噪声从 5×10⁻¹⁴ W 变为 1×10⁻¹³ W，速率分别为 1,263,064.797 和 206,854,886.516 bit/s。逐节点总带宽不超过 20 MHz，全部边缘速率有限且为正，同节点干扰为零。空节点未分配速率。完整评价与增量提交的逐任务通信和 CPU 份额相同，两者诊断适应度均为 1.6180076244614046。该检查使用仅在内存中的单位参考权重来比较同一固定候选，没有发布参考值。

该槽 4 项 Cloud 任务复用同一官方共享分配，合计上行 20 Mbps、CPU 20 GHz，未占边缘带宽。KKT 继续只解 CPU 份额。正式单槽、联合及前瞻均沿原适应度入口访问同一个通信核心。原冻结任务、轨迹、模型和 Informer 等 13 项受保护文件经 SHA256 核对保持一致，GA 遗传操作和 KKT 源文件保持原样。[通信入口](<C:/Users/tangning/Desktop/code/adaptive_cache_mec/communication_model.py:911>) · [完整和增量评价](<C:/Users/tangning/Desktop/code/adaptive_cache_mec/offloading_ga.py:444>) · [校准入口](<C:/Users/tangning/Desktop/code/adaptive_cache_mec/prepare_run_inputs.py:364>)

## 4. 逐服务参考值和剩余阻塞

| 服务 ID | 新正交参考时延 |
|---|---|
| 1、2、3、4、5、6、7、8、9、10 | 均待生成，唯一正式配置中的 10 个值全部为 `null` |

已有 `calibration_task_manifest.json` 记录 99,984 项校准任务、窗口和规范任务流 SHA256 `2424eaf8e7367d1470f06c20abb51017169f6023e0c2ee4f6d7c9f92d593248c`。目录缺少能按 ID 回放的 `task_records.jsonl`。正式校准命令已实查并在读取任务前退出，未执行重新抽样，未进入新固定点，因此无法确认新参考时延或收敛。原同频版三个制品保持原字节。原任务记录到位并通过上述哈希后，校准入口从既有轨迹和任务行重算、核验，向 `results/model2/A1_10h/calibration/orthogonal_equal/` 发布同名新制品及指纹，再填回正式 by_service 映射。原事件阈值继续沿用已批准版本。正式 GA-B 当前因新映射和新制品缺失而拒绝运行。[原冻结任务清单](<C:/Users/tangning/Desktop/code/adaptive_cache_mec/results/model2/A1_10h/calibration/calibration_task_manifest.json>) · [冻结任务读取与验证](<C:/Users/tangning/Desktop/code/adaptive_cache_mec/prepare_run_inputs.py:205>)

## 5. Git 与文件状态

- 正交实现本地提交 `7911a9f28a76ee2b5a46eae873dac641121a0398`。
- 正式配置 SHA256 `89bdd0893712872a41ef2e75d23eb055bea016f9fcf26a08c419095d02dd7e10`。
- 上一轮未跟踪的专项核查报告保留原样。未推送，未创建临时测试脚本。未执行完整 GA 搜索、MAPPO 训练或联合仿真。
