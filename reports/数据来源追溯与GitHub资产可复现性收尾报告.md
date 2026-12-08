# 数据来源追溯与 GitHub 资产可复现性收尾报告

2026 年 12 月 8 日，Windows，`adaptive_cache_mec`，`main`

**正式 MAPPO 训练尚未准入。** A1_10h 的冻结数据完整，原始生成程序身份无法从现有 `main` 历史恢复。当前配置实际使用 RSU/UAV 各 20 MHz，与研究者本轮确认的 10/8 MHz 不一致。Informer 权重按当前配置通过只读加载，冻结计划的 496 个 TRAIN、20 个 DEV 选模及 20 个独立评价回合均通过身份与边界核对。本轮保留全部正式配置、冻结数据、数学模型及环境锁字节。 [当前配置](../config/project_config.json) · [数据清单](../data/artifact_inventory.json)

## A1_10h 数据来源追溯

`run_metadata.json` 记录 2026-11-30 20:20:02（UTC+8）建立的开发候选运行，`runner_schema_version=A1_10h_development_candidate_v1`。未找到需求生成器独立版本号或原运行 Git 提交字段。当前需求生成器在 `main` 可见的引入提交为 `6b15069debf901edaa2ca3c8302229f6c7f50c5e`，记录的是当前可查副本的提交。10 小时运行脚本在主线有三个不同文件对象。 [原运行元数据](../data/sumo/scenario_A_3x3/traffic/A1_10h/run_metadata.json)

| 程序 | 元数据记载的 SHA256 | 当前文件 SHA256 |
| --- | --- | --- |
| `data/sumo/scenario_A_3x3/traffic/A1_stable/scripts/generate_A1_demand.py` | `4bd97106ed43b1528ecf5e8fb71f9b716485af4b5bd54a1dc35696cd57946567` | `c5d0c2e06a56c24239330e5b34c24d729969853c16ebe616a075814fd87aff96` |
| `data/sumo/scenario_A_3x3/traffic/A1_10h/scripts/generate_A1_10h.py` | `ca71d9590423945b9d2d984fd433af181e1ddee77ab792c811a5f6046727a1a4` | `c1b1bbbf46d193b845b7c047b8afe8a37238527534f8abf762c48d59335a89e1` |

在清理前 `main` 的 379 个提交和 5,286 个可达对象中，逐字节计算了 3,236 个 Git blob 共 995,648,175 字节的 SHA256。两条历史目标摘要均无匹配。对四个同路径历史版本另核对常见 LF、CRLF及有无 UTF-8 BOM 的形式，仍无匹配。未从其他分支、悬空对象或外部路径恢复任何代码。

已核对现存路网、需求和路由文件均符合元数据的原 SHA256，轨迹及逐秒车辆计数符合拆分清单和制品清单。记录参数为独立泊松入口，总到达率 0.309093164492791 veh/s，每入口 0.025757763707732584 veh/s，12 个入口、132 个 OD，Python 主种子 20261130，SUMO 种子 23423，预热 600 s、观测 36,000 s、步长 1 s，生成 11,355 辆，SUMO 和 duarouter 均为 1.27.1。冻结输出身份可证，历史源码和同字节再生成能力仍无法确认。A1_10h 保持 `development_candidate` 和 `formal_10h_ready_in_source_config=false`，未重生成或覆写。 [冻结元数据](../data/sumo/scenario_A_3x3/traffic/A1_10h/run_metadata.json) · [拆分清单](../data/model2_preparation/A1_10h_stage6/split_manifest.json)

## GitHub 资产可复现性

根据已实查的 GitHub `main` 树逐项核对 Git blob 和本地文件。干净克隆能取得运行代码、配置、清单、路网、回合计划、校准归档、Informer 统计与侧车。轨迹、逐秒统计、原始开发任务记录、Informer 两份 NPZ 和权重须从独立制品包取得。以下状态反映当前仓库，未改变跟踪或忽略规则。

| 文件 | 本地状态 | Git 状态 | 正式运行必要性 | 获取方式 |
| --- | --- | --- | --- | --- |
| `data/sumo/scenario_A_3x3/traffic/A1_10h/trajectories/vehicle_trajectories_10h.csv` | 存在，130,545,737 B，已核对 SHA256 | 未跟踪且未忽略，干净克隆缺少 | 冻结回放，TRAIN/DEV/评价必需；由场景元数据解析 | 冻结包。原始生成器和 10 小时脚本身份缺失，当前无法承诺同字节再生成 |
| `data/sumo/scenario_A_3x3/traffic/A1_10h/statistics/vehicle_count_per_second.csv` | 存在，2,133,102 B，已核对 SHA256 | 未跟踪且未忽略，干净克隆缺少 | 冻结回放逐槽核验，TRAIN/DEV/评价必需；场景派生路径 | 冻结包。可从同版轨迹和统计规则复核，仍使用记录的原始 CSV |
| `data/sumo/scenario_A_3x3/traffic/A1_10h/statistics/vehicle_events.csv` | 存在，2,633,532 B，已核对 SHA256 | 未跟踪且未忽略，干净克隆缺少 | 实验来源与事件审计；训练主链不消费这份事件表 | 冻结包。完整事件字段需配套运行和同版源程序 |
| `data/sumo/scenario_A_3x3/traffic/A1_10h/routes/vehicle_routes_10h.rou.xml` | 存在，2,199,359 B，已核对 SHA256 | 未跟踪且未忽略，干净克隆缺少 | SUMO 场景重建与来源核查；在线训练直接回放轨迹 | 冻结包。合格的需求、路网和路由器可能重算，未验证原始同字节 |
| `data/model2_preparation/task_arrivals/model2_a1_gaB_20261203_v1/task_records.jsonl` | 存在，11,153,712 B，已核对 SHA256 | 未跟踪且未忽略，干净克隆缺少 | GA 或 `run` 开发回放必需，由 `experiment.task_arrivals.dataset_id` 定位；MAPPO TRAIN/DEV/评价按各自冻结种子生成当槽任务 | 冻结包。具备同版轨迹、种子和任务生成器可做复算核验，仍以归档记录及双重摘要为准 |
| `data/model2_preparation/task_arrivals/model2_a1_gaB_20261203_v1/dataset_manifest.json` | 存在，18,263 B，已核对 SHA256 | 跟踪，当前远端可获 | 冻结任务身份、GA 方案、回合边界和文件指纹 | 随 Git 获取；内容与外部 JSONL 配对 |
| `data/model2_preparation/A1_10h_stage6/informer/train.npz` | 存在，5,694,739 B，已核对 SHA256 | 忽略，干净克隆缺少 | 配置用 `offline_training_arrays_path` 显式登记。Informer 重训与样本核验用；MAPPO 推理读取权重和 XY 统计 | 冻结包。可用同版轨迹和 A 方案制备，未执行重建 |
| `data/model2_preparation/A1_10h_stage6/informer/development.npz` | 存在，903,132 B，已核对 SHA256 | 忽略，干净克隆缺少 | 拆分清单和权重元数据登记。Informer 开发选模与样本核验用 | 冻结包。可用同版开发轨迹和 A 方案制备，未执行重建 |
| `results/model2/A1_10h/informer_v1/informer_best.pt` | 存在，45,250,204 B，已核对 SHA256 | 忽略，干净克隆缺少 | 配置直接引用；当前 MAPPO 执行链的在线预测权重 | 冻结包。重训会产生新制品，不能按已有登记 SHA 替代原权重 |
| `results/model2/A1_10h/informer_v1/informer_best.pt.sha256.json` | 存在，261 B，已核对 SHA256 | 跟踪，当前远端可获 | 由权重同目录派生，加载时必须校验文件和张量身份 | 随 Git 获取，字段内容一致；发布冻结包宜附权威字节版本以稳定训练身份 |
| `data/model2_preparation/A1_10h_stage6/informer/training_xy_statistics.json` | 存在，974 B，已核对 SHA256 | 跟踪，当前远端可获 | 配置直接引用，在线预测归一化必需 | 随 Git 获取；可以同版训练样本重算，运行使用冻结文件 |
| `data/sumo/scenario_A_3x3/network/scenario_A.net.xml` | 存在，33,236 B，已核对 SHA256 | 跟踪，当前远端可获 | 由场景元数据与 SUMO 制备配置定位，离线生成和来源核验用 | 随 Git 获取，现有 XML 与运行元数据摘要相同 |
| `data/sumo/scenario_A_3x3/config/network_config.json` | 存在，2,388 B，已核对 SHA256 | 跟踪，当前远端可获 | 正式场景拓扑与回放参数，TRAIN/DEV/评价必需 | 随 Git 获取，保留固定版本 |
| `results/model2/A1_10h/mappo_preparation/episode_plan.json` | 存在，109,430 B，已核对 SHA256 | 跟踪，当前远端可获 | 配置直接引用，绑定回合时间窗、顺序、种子和拆分清单 | 随 Git 获取，保持冻结字节 |
| `data/model2_preparation/A1_10h_stage6/split_manifest.json` | 存在，4,652 B，已核对 SHA256 | 跟踪，当前远端可获 | 配置直接引用，绑定 A1 轨迹、拆分、Informer 制备 | 随 Git 获取，保持冻结字节 |
| `data/artifact_inventory.json` | 存在，3,154 B，已核对 SHA256 | 跟踪，当前远端可获 | 追踪制品版本、大小与文件 SHA256，GitHub 复现核验所需 | 随 Git 获取；与独立制品包一起分发 |
| `data/sumo/scenario_A_3x3/traffic/A1_10h/run_metadata.json` | 存在，13,675 B，已核对 SHA256 | 跟踪，当前远端可获 | 冻结交通来源、时间窗及参数读取依据 | 随 Git 获取；旧生成器和旧运行脚本身份仍缺失 |
| `results/model2/A1_10h/calibration/orthogonal_equal/task_records.jsonl` | 存在，7,631,332 B，已核对 SHA256 | 跟踪，当前远端可获 | 配置跨实验引用的 99,984 项校准档案。逐服务校准来源独立于开发回放 | 随 Git 获取，保留原始字节 |

资产管理方案为继续在 Git 管理代码、唯一配置、环境锁、小型冻结清单、路网和哈希侧车。独立制品存储保存按数据集 ID 和 SHA256 固定版本的冻结轨迹、统计、任务 JSONL、Informer NPZ、权重和相应权威字节侧车，恢复时保留相对路径并查验清单。历史实验输出单独归档，不进入运行输入包。本轮没有上传数据、权重，也没有调整 Git LFS。 [现行外置制品说明](../README.md#L76) · [制品清单](../data/artifact_inventory.json)

Informer 侧车本地文件 SHA256 为 `7a1613e17c0d48421dc91db1e38c8bf21e1d23d5a96127f9e21dd0c327a06e45`，远端 blob 为 `0a5cea846a0558a0d7296a8d35cfd02d07618de43db6b4f47753e84f51036a75`。实测本地 CRLF 转为 LF 后逐字节等于远端 blob，JSON 两边字段相同，两边均指向同一权重。加载核对的是权重与侧车声明，训练身份另外登记侧车原始字节。跨平台复现实验应保存侧车权威字节，并在后续单独决定是否固定 Git 换行规则。本轮未改变侧车。 [权重核验](../informer/informer_predictor.py#L65) · [策略身份](../core/system_configuration.py#L884)

## 临时文稿清理

权威模型为根目录 37 页的《模型2.pdf》，SHA256 `d26db3bc0c5a9aa914cad492872f4898caac6f1c99213ee7bed0da7260c6dd66`。对三个目录实际提取 PDF 文字并比较页面内容，对 DOCX 检查 ZIP 部件、正文 XML、公式、嵌入 OLE、修订或评论结构。按保留版面和公式内容判定中间渲染。 [模型2](../模型2.pdf)

- `gfinal` 保留锚点 DOCX/PDF、独有的可编辑候选稿及其 PDF。候选稿含 150 个 OLE 公式对象，锚点含 133 个。保留包含 17 个公式定义的 manifest、标记库、实际 OLE 模板、专用装配脚本和旧资产摘要。标注正文及第 8、9 页早期排版未确认可由现有最终 PDF 等价恢复，原位保留。
- `iva_rewrite` 保留可编辑锚点、历史报告曾引用的 12 页 `export.pdf`、含 20 项定义的 manifest、公式绑定文件、标记库、实际 OLE 模板、专用构建脚本、参考来源索引和无法与保留 PDF 页面完全对应的第 13 页。四份参考抽取文本与索引对应的现存原论文 PDF 抽取结果完全一致，原论文和索引均保留。 [规则网格历史报告](../data/sumo/scenario_A_3x3/reports/场景A_3x3规则网格设计报告.md)
- `unbox` 为同一锚点的去边框试验。DOCX 其余部件一致，正文去边框后的规范 XML 一致，二进制公式对象未变化。两份 PDF 的 9 页正文及每页嵌入图像数一致，前 7 页渲染相同，后两页变化与边框线消失一致。流转储和预览均可追溯到已保留来源，目录清理后为空。

| 目录 | 删除 | 保留 |
| --- | ---: | ---: |
| `cankao/tmp_model2_gfinal/` | 20 | 13 |
| `cankao/tmp_model2_iva_rewrite/` | 10 | 12 |
| `cankao/tmp_model2_unbox/` | 9 | 0 |

实际删除 **39 项，6,781,221 字节**。每项删除前校验原 SHA256，清理后重新确认 25 项保留文件的 SHA256。未新建缓存、测试脚本、预览目录或报告副本。

| 删除路径 | 字节 | 删除前 SHA256 | 依据 |
| --- | ---: | --- | --- |
| `cankao/tmp_model2_gfinal/final-1.png` | 219,982 | `c72b766e68de8e456b3aa4791a1046d944b2cd4d8c1e92f2347160095ab7ca3e` | 与保留 PDF 相应页面版面匹配的单页渲染，中间预览 保留来源 `cankao/tmp_model2_gfinal/candidate.pdf`。 |
| `cankao/tmp_model2_gfinal/final-8.png` | 125,031 | `3e83dac1481a777f7871a7cd08ba594d89a0139d94c8a4c5daa84111938dd87b` | 与保留 PDF 相应页面版面匹配的单页渲染，中间预览 保留来源 `cankao/tmp_model2_gfinal/candidate.pdf`。 |
| `cankao/tmp_model2_gfinal/final-9.png` | 66,776 | `817517c9b9222f38de641463a2acd181a98478c4d7587e3003f0947eabe15450` | 与保留 PDF 相应页面版面匹配的单页渲染，中间预览 保留来源 `cankao/tmp_model2_gfinal/candidate.pdf`。 |
| `cankao/tmp_model2_gfinal/native-session.docx` | 13,367 | `0bd169c2532af63effea77ca7e68cb447b8c19e6f5feb81d5a1b8ddf0830a701` | 仅一个空段和节设置，无正文、公式对象或修订 |
| `cankao/tmp_model2_gfinal/page-1.png` | 172,356 | `bbc7c6aa5ea79db569a5d6a7c6c3dd3e6bb2dbdb695239bd12a50b4cebab131c` | 与保留 PDF 相应页面版面匹配的单页渲染，中间预览 保留来源 `cankao/tmp_model2_gfinal/candidate.pdf`。 |
| `cankao/tmp_model2_gfinal/page-2.png` | 130,491 | `12332dc127090360f7ad339ffcdd68b3b93d80055101b68b798d60e1888fe383` | 与保留 PDF 相应页面版面匹配的单页渲染，中间预览 保留来源 `cankao/tmp_model2_gfinal/candidate.pdf`。 |
| `cankao/tmp_model2_gfinal/page-3.png` | 117,888 | `1909573f22399c95481a65ec0112607ec0fe9f88e88a581ce04e60d22345311e` | 与保留 PDF 相应页面版面匹配的单页渲染，中间预览 保留来源 `cankao/tmp_model2_gfinal/candidate.pdf`。 |
| `cankao/tmp_model2_gfinal/page-4.png` | 126,369 | `fec426f7b70ec6539d53f4f6d905ee0bcc255c9f35531e72c49393bd1613633b` | 与保留 PDF 相应页面版面匹配的单页渲染，中间预览 保留来源 `cankao/tmp_model2_iva_rewrite/export.pdf`。 |
| `cankao/tmp_model2_gfinal/page-5.png` | 122,247 | `bcd06a6963452c3ab0021997e8fed61a8aa61982c16e3cfe11c305abbecb8098` | 与保留 PDF 相应页面版面匹配的单页渲染，中间预览 保留来源 `cankao/tmp_model2_iva_rewrite/export.pdf`。 |
| `cankao/tmp_model2_gfinal/page-6.png` | 130,924 | `2af1f5d4818d25a1ef33c57dc3075bf22f9c18881b286bd031ec436ed41f6e72` | 与保留 PDF 相应页面版面匹配的单页渲染，中间预览 保留来源 `cankao/tmp_model2_gfinal/candidate.pdf`。 |
| `cankao/tmp_model2_gfinal/page-7.png` | 126,549 | `5b59d42980340c9ec5a4a418a4269ab51ff44b5c6bc6acfbdbd05320077bfce8` | 与保留 PDF 相应页面版面匹配的单页渲染，中间预览 保留来源 `cankao/tmp_model2_gfinal/candidate.pdf`。 |
| `cankao/tmp_model2_gfinal/pair-1.png` | 408,232 | `31141091783eb9fdd3c44598ecaba269a1263de3346aa6f2c384c17a2004b1c4` | 拼图与相应单页图逐像素一致，对应 PDF 或有独立版式差异的原单页保留。 保留来源 `cankao/tmp_model2_gfinal/candidate.pdf`。 |
| `cankao/tmp_model2_gfinal/pair-3.png` | 315,829 | `2ca7d00bf7b8b7c8067697f7bd2e36c692d0e53f5b795da44b38639157156488` | 拼图与相应单页图逐像素一致，对应 PDF 或有独立版式差异的原单页保留。 保留来源 `cankao/tmp_model2_gfinal/candidate.pdf`。 |
| `cankao/tmp_model2_gfinal/pair-5.png` | 331,843 | `7a8930aae96a6efdd96c8960d86d92edc3400ead600ac54326308a95530b2e8d` | 拼图与相应单页图逐像素一致，对应 PDF 或有独立版式差异的原单页保留。 保留来源 `cankao/tmp_model2_gfinal/candidate.pdf`。 |
| `cankao/tmp_model2_gfinal/pair-7.png` | 277,061 | `1dde40a909ba6d37ae8e12d97ebd94859d4617f53a3bf76e9cba731874b48bd1` | 拼图与相应单页图逐像素一致，对应 PDF 或有独立版式差异的原单页保留。 保留来源 `cankao/tmp_model2_gfinal/page-8.png`。 |
| `cankao/tmp_model2_gfinal/pair-9.png` | 81,741 | `633d12f3f3783234f7bb8d1a372561edbadcaecbc7a0958742e97cf1505415e0` | 拼图与相应单页图逐像素一致，对应 PDF 或有独立版式差异的原单页保留。 保留来源 `cankao/tmp_model2_gfinal/page-9.png`。 |
| `cankao/tmp_model2_gfinal/pdf-text.txt` | 22,976 | `149f35c9433c96469d70713027396bd44a4544fdd58ca5912775e45871935857` | 与保留 gfinal anchor.pdf 的规范抽取文本完全一致 保留来源 `cankao/tmp_model2_gfinal/anchor.pdf`。 |
| `cankao/tmp_model2_gfinal/prior2.docx` | 397,261 | `68020c74dada4f5e3bc4fc897c6a9dd889147acf82606340dee9ce4e655fb6fb` | 与同目录 anchor 字节完全相同 保留来源 `cankao/tmp_model2_gfinal/anchor.docx`。 |
| `cankao/tmp_model2_gfinal/prior2.pdf` | 424,685 | `7abd2e7eca874a9dfeba1c6f77338e611ee7dae7a8bb8bcadae4df1bac6f8fcd` | 与同目录 anchor 字节完全相同 保留来源 `cankao/tmp_model2_gfinal/anchor.pdf`。 |
| `cankao/tmp_model2_gfinal/review-7.png` | 161,384 | `f3e27435bd4718572e800efbce26d035d2dc2fdbd3e0371b6e39b68d29ff3525` | 与保留 PDF 相应页面版面匹配的单页渲染，中间预览 保留来源 `cankao/tmp_model2_gfinal/candidate.pdf`。 |
| `cankao/tmp_model2_iva_rewrite/native-session.docx` | 13,369 | `893fca02eeee3920d85b94ecdbac8298f6f642d5238dadb2bd4803271f0a1c1d` | 仅一个空段和节设置，无正文、公式对象或修订 |
| `cankao/tmp_model2_iva_rewrite/object.bin` | 3,584 | `4e9b22cada9a026bcfeec59595ee19c3d26285af9c85fe2c0c3d271f3d24e35c` | 与保留 IVA anchor.docx 的内嵌 OLE 部件逐字节一致 保留来源 `cankao/tmp_model2_iva_rewrite/anchor.docx`。 |
| `cankao/tmp_model2_iva_rewrite/page-10.png` | 156,439 | `e540801985433b7bad9d9d06ead0d5c7b7311865cda28135d5c386d89d187dcc` | 与保留 PDF 相应页面版面匹配的单页渲染，中间预览 保留来源 `cankao/tmp_model2_iva_rewrite/export.pdf`。 |
| `cankao/tmp_model2_iva_rewrite/page-11.png` | 189,607 | `c65c01395119560282d8fa7e8ef060e35254117a6d7f67140a9c37e9cd075063` | 与保留 PDF 相应页面版面匹配的单页渲染，中间预览 保留来源 `cankao/tmp_model2_iva_rewrite/export.pdf`。 |
| `cankao/tmp_model2_iva_rewrite/page-12.png` | 136,433 | `166fb3a077b225d4184a628fd11f1b6baa14da899b2f740b1075b2f8c40f326f` | 与保留 PDF 相应页面版面匹配的单页渲染，中间预览 保留来源 `cankao/tmp_model2_iva_rewrite/export.pdf`。 |
| `cankao/tmp_model2_iva_rewrite/reference-1.txt` | 69,322 | `614032ce27763041d90e324e7510584ac3773bd5e51144822af2cf15336015c1` | 与已确认存在的原始参考 PDF 规范提取文本完全一致 保留来源 `cankao/tmp_model2_iva_rewrite/reference-paths.json`。 |
| `cankao/tmp_model2_iva_rewrite/reference-2.txt` | 55,981 | `6dec145adbad5db0c133cd52ad11bda44c10a9beb1a5fa86e8656f20e7b3a1f9` | 与已确认存在的原始参考 PDF 规范提取文本完全一致 保留来源 `cankao/tmp_model2_iva_rewrite/reference-paths.json`。 |
| `cankao/tmp_model2_iva_rewrite/reference-3.txt` | 83,891 | `ab24d1dd39952cc30879ecfb61f7f977eab3dded5c28c1be0309f02089f97ed4` | 与已确认存在的原始参考 PDF 规范提取文本完全一致 保留来源 `cankao/tmp_model2_iva_rewrite/reference-paths.json`。 |
| `cankao/tmp_model2_iva_rewrite/reference-4.txt` | 30,713 | `8af2958d417d8a3873fa88f610775da573f012aee753dabcfa4171da793de38a` | 与已确认存在的原始参考 PDF 规范提取文本完全一致 保留来源 `cankao/tmp_model2_iva_rewrite/reference-paths.json`。 |
| `cankao/tmp_model2_iva_rewrite/source-pdf.txt` | 23,240 | `999cecf59a2d26830d5c9c09c6689800c983c18c2c50c49a15aa0cf4e650fb0a` | 与保留 IVA anchor.pdf 的规范抽取文本完全一致 保留来源 `cankao/tmp_model2_iva_rewrite/anchor.pdf`。 |
| `cankao/tmp_model2_unbox/anchor.docx` | 397,261 | `68020c74dada4f5e3bc4fc897c6a9dd889147acf82606340dee9ce4e655fb6fb` | 与保留的 gfinal 锚点字节完全相同 保留来源 `cankao/tmp_model2_gfinal/anchor.docx`。 |
| `cankao/tmp_model2_unbox/anchor.pdf` | 424,685 | `7abd2e7eca874a9dfeba1c6f77338e611ee7dae7a8bb8bcadae4df1bac6f8fcd` | 与保留的 gfinal 锚点字节完全相同 保留来源 `cankao/tmp_model2_gfinal/anchor.pdf`。 |
| `cankao/tmp_model2_unbox/candidate.docx` | 397,233 | `bbfc0b079f9a269cef92bddcb1746c45fb5ce84a03061167ccd5ce9a02e8bb31` | 解包去边框试验。其余 DOCX 部件字节相同，去边框后的正文 XML 规范化结果完全相同 保留来源 `cankao/tmp_model2_gfinal/anchor.docx`。 |
| `cankao/tmp_model2_unbox/candidate.pdf` | 507,537 | `0a8d1cd07f07a8bb6275517315d4e0678c977ff5c5dc9827c78491b28347a3d9` | 解包去边框预览。9 页文字及图像数完全一致，前 7 页像素一致，尾两页差异对应边框线 保留来源 `cankao/tmp_model2_gfinal/anchor.pdf`。 |
| `cankao/tmp_model2_unbox/final-8.png` | 327,089 | `2aff35900dd4b335025637db6df74c98ee12a734d75a8330ecb452d9df75f126` | 解包去边框试验的 PDF 页截图，不含独立正文或公式 保留来源 `cankao/tmp_model2_gfinal/anchor.pdf`。 |
| `cankao/tmp_model2_unbox/final-9.png` | 151,572 | `a4eba5d4f904e053081e9f70dfc33efd649a339042d087e28b5b02c59c271a5c` | 解包去边框试验的 PDF 页截图，不含独立正文或公式 保留来源 `cankao/tmp_model2_gfinal/anchor.pdf`。 |
| `cankao/tmp_model2_unbox/hashes.json` | 628 | `6456622862f2a4ab963e5b6e3621a601f06f4e1a731a24813a8a043e3ef71c8d` | 与保留的 gfinal 哈希表字节完全相同 保留来源 `cankao/tmp_model2_gfinal/hashes.json`。 |
| `cankao/tmp_model2_unbox/stream-284.txt` | 23,237 | `607556a9db938596b46e553c0d108484ad51bcf4343554e118b86dbdfda1eba9` | 与保留锚点 PDF 同号内容流的规范文本完全相同 保留来源 `cankao/tmp_model2_gfinal/anchor.pdf`。 |
| `cankao/tmp_model2_unbox/stream-303.txt` | 16,408 | `850aa741d6b929b1f74cc02037034d5f20308b05cc936388f231d05fc7335663` | 与保留锚点 PDF 同号内容流的规范文本完全相同 保留来源 `cankao/tmp_model2_gfinal/anchor.pdf`。 |

## 正式参数一致性

| 决策 | 当前配置和材料 | 核验结论 |
| --- | --- | --- |
| RSU 10 MHz、UAV 8 MHz | `network.node_groups.rsu.nodes` 9 个节点、`uav.nodes` 3 个节点，当前每节点 `uplink_bandwidth_hz=20000000`。较早批准报告明确 10 MHz 和 8 MHz，后续城市校准报告采用 20/20 MHz 候选 | **不一致**。20/20 MHz 作为待批准候选记录；没有改写实际配置，也未将其批准为正式参数 |
| 节点内部正交等分 | 通信路径按同一接收节点已指派人数 (N) 分配 `total_bandwidth / count`，并用分配带宽乘噪声谱密度 | 符合 |
| GA B 方案 | `experiment.ga_selection.scheme=B`、状态 `user_selected_baseline`，参数来源摘要由加载器硬校验 | 符合 |
| 逐服务参考时延 | `mode=by_service`，10 个正值与当前城市候选冻结清单、参考表逐值一致。口径为 `system_vehicle_weighted_s`，独立 `calibration_1h` 替换批次有 99,984 条任务。记录迭代 27 次，最大对数残差 `8.989475830389893e-12` | 逐服务口径一致；现值是现行城市正交候选的校准结果，10/8 MHz 情况的数值适用性仍待确认 |
| Informer A 方案 | `accept_current_complete_future_labels` 与 `complete_future_labels_only` 同时存在于配置和已加载权重元数据。训练和开发 NPZ SHA256 与拆分清单一致 | 符合 |
| 用新任务数据替代历史 9951 任务 | 当前 GA-B 归档为 `model2_a1_gaB_20261203_v1`，开发划分 `development_1h`，种子 20261203，95,268 条任务。归档 SHA256 与清单核对通过，历史批次保持审计用途 | 符合；未恢复历史 9951 任务 |

[10/8 MHz 批准记录](正式仿真参数统一确定与配置修改报告.md) · [城市候选校准](新环境最终参数及正式校准报告.md) · [GA-B 与新任务数据](下一阶段_GA-B与新任务数据批次实施报告.md) · [节点等分实现](../network/communication_model.py#L983)

未经新批准的参数单列。城市候选噪声谱密度为 `2.006694593468753e-20 W/Hz`，谱效率上限为 `7.40625 bit/s/Hz`。配置命中阈值 `0.7788194728644293`、供给缺口阈值 `0.011271100731059374`、UAV 负载不均衡阈值 `1.937066666666667` 与现有城市校准清单一致，分别记录为 3,600 槽线性 Q25、Q75、Q75。切回批准带宽后应由研究者确认是否继续使用这些阈值和参考秒数。 [冻结校准清单](../results/model2/A1_10h/urban_calibration/calibration_manifest.json)

| 服务 | 现登记参考时延（秒） |
| --- | ---: |
| 1 | 2.850851016086091 |
| 2 | 2.5444510493782397 |
| 3 | 2.194270710182294 |
| 4 | 1.8616843927985172 |
| 5 | 1.5611407176158651 |
| 6 | 1.3005004999830083 |
| 7 | 5.68662085918746 |
| 8 | 4.196275746678602 |
| 9 | 2.794514297275819 |
| 10 | 1.351147843571413 |

## 训练准入和需要研究者决定的事项

- 使用当前配置的架构、场景、XY 统计与原权重调用 `InformerPredictor.load()`，完成权重 SHA256、内部张量指纹、严格加载和 A 方案身份比对。未生成预测，未训练 Informer。Informer 的训练和开发来源分别是 `train_6h`、`development_1h`，均与独立评价 `evaluate_2h` 隔离。 [Informer 加载](../informer/informer_predictor.py#L246)
- 回合计划按冻结拆分清单、主种子 20261204 和数据集 ID 核对通过。496 TRAIN、20 DEV、20 EVALUATE 各自的时间窗口均落在对应划分，包含任务和 Torch 种子。 `run` 的回合声明为空，仍需按开发档案登记回合及发布策略；`evaluate` 的回合已登记，仍需正式发布策略与对应身份。当前两者共用的 `runtime.policy.checkpoint_path` 为空。 [回合计划](../results/model2/A1_10h/mappo_preparation/episode_plan.json) · [加载入口](../core/system_configuration.py)
- 研究者需要决定能否取得两份原始程序，或如何验收当前冻结候选；确认在已批准的 10/8 MHz 下如何同步正式配置与带宽相关的参考时延、无线参数及阈值；指定独立制品包的持久存放位置及版本归档口径。本轮不启动 MAPPO、SUMO、Informer 训练、GA、KKT 或正式评价。真实地图 B 独立保存，本轮未改动。

## Git 状态与同步

起始本地 HEAD、`origin/main` 和实际 GitHub `main` 均为 `e3a76060702b9112040dd26914344071574d1df4`。本次未修改正式源码和配置，只提交本报告。清理对象均为 Git 忽略的本地临时产物。核对已存在的 102 个普通未跟踪文件仍在，保留既有用户状态。GitHub `main` 的报告提交可通过下列提交列表取得，本报告的提交也是本轮最终同步的分支指针。 [GitHub main 提交记录](https://github.com/tangningningning/tangtest/commits/main)

## 附录 已核对的运行制品摘要

| 文件 | 本地 SHA256 | 远端 blob |
| --- | --- | --- |
| `data/sumo/scenario_A_3x3/traffic/A1_10h/trajectories/vehicle_trajectories_10h.csv` | `82002f2542ad72cfaaf47d0de41f6bf590cdbd4329fcdad7c74229ead49a8e65` | 缺少 |
| `data/sumo/scenario_A_3x3/traffic/A1_10h/statistics/vehicle_count_per_second.csv` | `48be549d15cca7f5fbc34055f442000dfef4477e3667598a69df6d8c0a055aac` | 缺少 |
| `data/sumo/scenario_A_3x3/traffic/A1_10h/statistics/vehicle_events.csv` | `a6850c8750c39baee2b0569c3eb6b901031ba5f3ccabfdfb1a3f543c8ddcb6db` | 缺少 |
| `data/sumo/scenario_A_3x3/traffic/A1_10h/routes/vehicle_routes_10h.rou.xml` | `e564e161408c74f8f63af3a1fb8d3afd161e207d7c9f87523e23860989ae93a3` | 缺少 |
| `data/model2_preparation/task_arrivals/model2_a1_gaB_20261203_v1/task_records.jsonl` | `62b440b9e4de3203cc649e889e664e8fd7eed9261c82ab6977832c78680d9e15` | 缺少 |
| `data/model2_preparation/task_arrivals/model2_a1_gaB_20261203_v1/dataset_manifest.json` | `847b378d85a7f166fc53913b38282cbd390c13589261ff0e8da23fbd5b631d72` | 相同 |
| `data/model2_preparation/A1_10h_stage6/informer/train.npz` | `ebd69604805061e892e97756b7d32efa7d0dde5792a9b18407751c8f04b8c3cc` | 缺少 |
| `data/model2_preparation/A1_10h_stage6/informer/development.npz` | `9b978da504f9913c66bdffb3302d5db68a009c7669055bf944632c8a73f4f7e5` | 缺少 |
| `results/model2/A1_10h/informer_v1/informer_best.pt` | `54d1c2c242a3a06bc14234a7a6cf90b46cbb04b7e9c31a362f1cf6f1e8c7b467` | 缺少 |
| `results/model2/A1_10h/informer_v1/informer_best.pt.sha256.json` | `7a1613e17c0d48421dc91db1e38c8bf21e1d23d5a96127f9e21dd0c327a06e45` | LF/CRLF 不同，JSON 字段相同 |
| `data/model2_preparation/A1_10h_stage6/informer/training_xy_statistics.json` | `f02a3a8e7969c7bb24a2eb1deb92f7770a349a7cd44fb85d7c24209436fae285` | 相同 |
| `data/sumo/scenario_A_3x3/network/scenario_A.net.xml` | `cd1de8768bab170b1187321f9466ebfb98387982b0956c6c05a2888769ad63ed` | 相同 |
| `data/sumo/scenario_A_3x3/config/network_config.json` | `45f01fd41fda28ea89ffc9c1150afab845a3d354464fd3fcf67f570444d3a38c` | 相同 |
| `results/model2/A1_10h/mappo_preparation/episode_plan.json` | `1abb6e65876127a73a72412098e4ba65aec874ded47dccec21f38102202ed4f7` | 相同 |
| `data/model2_preparation/A1_10h_stage6/split_manifest.json` | `aceb79151f8336e6471a0d46015ade60b6f6974cb111db156c5fafc382735797` | 相同 |
| `data/artifact_inventory.json` | `152f175e121f9d0ff504b60fb604a95e8feb788a2c697c4974e86bfa6ee42024` | 相同 |
| `data/sumo/scenario_A_3x3/traffic/A1_10h/run_metadata.json` | `ab3034ab5ba6925fd06f183a81036569585b9708c54ddbb75f275f0e4c0693b0` | 相同 |
| `results/model2/A1_10h/calibration/orthogonal_equal/task_records.jsonl` | `2424eaf8e7367d1470f06c20abb51017169f6023e0c2ee4f6d7c9f92d593248c` | 相同 |
