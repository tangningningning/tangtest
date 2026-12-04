# 正交通信模型参考时延重建与 GA-B 正式运行报告

2026 年 12 月 4 日使用 Conda 环境 `adaptive_cache_mec`。正交通信模型的 10 项正式参考值已写入配置。首个已登记的 GA-B 快照已完成正式搜索，逐任务卸载、带宽、CPU、时延与系统效用已核验。[正式配置](<C:/Users/tangning/Desktop/code/adaptive_cache_mec/config/project_config.json>) · [完整 GA-B 结果](<C:/Users/tangning/Desktop/code/adaptive_cache_mec/results/model2/A1_10h/calibration/orthogonal_equal/ga_b_slot_0001.json>)

## 1. 校准任务重建

在项目内未找到原校准逐任务文件。使用冻结 A1 轨迹的 `calibration_1h`，源时间 25,801–29,400 s，按 1 s 时隙、每辆活动车每槽一项任务和 Zipf 指数 0.8，经已有 `TaskGenerator.generate_slot_tasks` 以种子 **2026120301** 生成一次替代批次。保持原服务编号、任务输入量和计算量公式，车辆按原有字典序处理。3,600 个有效时隙实际产生 **99,984 项任务**，无空槽，也未凑数。

新批次文件和清单单独冻结，原同频模型制品仍保存在原目录。仅记录和校验新批次自身的字节指纹，未与历史任务流 SHA256 比较。[完整替代任务记录](<C:/Users/tangning/Desktop/code/adaptive_cache_mec/results/model2/A1_10h/calibration/orthogonal_equal/task_records.jsonl>) · [替代批次清单](<C:/Users/tangning/Desktop/code/adaptive_cache_mec/results/model2/A1_10h/calibration/orthogonal_equal/calibration_task_manifest.json>)

## 2. 正交模型正式参考时延

保持 `by_service` 模式、C 统计口径、就近合法边缘选择、Cloud 兜底和原固定点。边缘通信使用正交等分带宽及子带动态噪声，Cloud 仍独立共享 20 Mbps 上行和 20 GHz CPU。C 固定点 **27 步收敛**，最大对数残差为 `8.989475830389893e-12`。

| 服务 ID | 正式参考时延，秒 |
|---:|---:|
| 1 | 3.0049770927955115 |
| 2 | 2.687547364942093 |
| 3 | 2.3069600264021735 |
| 4 | 1.9549521756982466 |
| 5 | 1.6534493627232922 |
| 6 | 1.434829095864952 |
| 7 | 5.68662085918746 |
| 8 | 4.196275746678602 |
| 9 | 2.794514297275819 |
| 10 | 1.351147843571413 |

两份新参考制品已发布，10 项数值均为有限正数且与配置映射一致。配置仅更新参考时延及对应制品路径。缓存事件阈值仍为 **0.7788194728644293**，UAV 负载事件阈值仍为 **1.9405155555555553**。[正式参考值](<C:/Users/tangning/Desktop/code/adaptive_cache_mec/results/model2/A1_10h/calibration/orthogonal_equal/service_reference_delays.json>) · [校准与收敛清单](<C:/Users/tangning/Desktop/code/adaptive_cache_mec/results/model2/A1_10h/calibration/orthogonal_equal/calibration_manifest.json>)

## 3. GA-B 正式搜索和资源核验

使用冻结 `development_1h` 首个已登记快照 **槽 1（源时间 22,201 s）**，保持静态初始缓存、正式 GA-B 参数和主种子 2792577498。有效种子为 `11547342129175040871`。搜索在 **32 代**完成，停止条件为连续 10 代无改进，共 **1522 次完整评价、4167 次增量评价**。25 项任务全部位于各自合法执行域，分配为 **14 项 RSU、7 项 UAV、4 项 Cloud**。

| 执行节点 | 最终任务 ID | 总带宽或共享上行 | CPU 使用量 / 容量，GHz |
|---|---|---:|---:|
| CLOUD:C0 | `1:0`、`1:7`、`1:19`、`1:24` | 独立共享 20 Mbps | 20 / 20 |
| RSU:R00 | `1:2` | 20 MHz | 12 / 12 |
| RSU:R01 | `1:11`、`1:14` | 20 MHz | 12 / 12 |
| RSU:R02 | `1:16` | 20 MHz | 12 / 12 |
| RSU:R10 | `1:1` | 20 MHz | 12 / 12 |
| RSU:R11 | `1:5`、`1:12`、`1:15` | 20 MHz | 12 / 12 |
| RSU:R12 | `1:21` | 20 MHz | 12 / 12 |
| RSU:R20 | `1:6`、`1:20` | 20 MHz | 12 / 12 |
| RSU:R21 | `1:10`、`1:22`、`1:23` | 20 MHz | 12 / 12 |
| RSU:R22 | 空 | 0 MHz | 0 / 12 |
| UAV:U0 | `1:8`、`1:18` | 20 MHz | 6 / 6 |
| UAV:U1 | `1:9`、`1:13` | 20 MHz | 6 / 6 |
| UAV:U2 | `1:3`、`1:4`、`1:17` | 20 MHz | 6 / 6 |

逐任务核对了上传 $D/R$、计算 $L/F$、两段完成时延之和及逐服务参考时延归一化。正式快照 CPU 容量为 RSU 12 GHz、UAV 6 GHz。表中 CPU 约束使用该配置容量。平均完成时延 **1.3043475721963114 s**，归一化平均时延 **0.5062368446985935**。预期命中率 **0.7948998540184167**，实际命中率 **0.84**。静态缓存与运动成本为零，按系统效用式复算得到 **0.14433150465991157**。

用获胜方案验证合法变异 `1:10` 从 RSU:R21 移至 UAV:U2，两个节点人数分别 **3→2、3→4**。重新计算受影响节点的全部 **6 项任务**，各自每车带宽由约 6.667 MHz 变为 10 MHz 和 5 MHz，其他节点链路保持该候选原值。增量提交与完整评价的通信、CPU 和任务时延逐项一致，目标均为 **0.5127536840956298**，差值为 **0**。Cloud 的结果在两种评价中共用快照共享分配。[正式结果及逐任务验证](<C:/Users/tangning/Desktop/code/adaptive_cache_mec/results/model2/A1_10h/calibration/orthogonal_equal/ga_b_slot_0001.json>)

## 4. 状态与 Git

- 新参考时延阻塞已解除。首个正式快照完成搜索与验证。A1 仍沿用既有开发候选数据身份，未改变正式交通数据验收标志。
- 校准与配置本地提交 `22ea7f1fea8e163dbf9de980faaded5317747ff7`。该提交也是搜索记录所用版本。
- 正式配置 SHA256 `1e0fec4146cde35bad3278f5bf866943d5ab16e1ec12635b8a0a75b0413a10a3`。
- GA-B 完整结果 SHA256 `b7d0ac6ffb463455020edb77c94703ea99b919488ba7e09d24ed31b79268abdc`。
- 保留原卡点核查报告及历史校准制品。未修改通信、Cloud 模型、GA-B 参数或任务公式，未启动 MAPPO 或十小时联合仿真。未推送远程。
