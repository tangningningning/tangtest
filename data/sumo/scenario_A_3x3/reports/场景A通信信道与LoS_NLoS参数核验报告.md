# 场景A通信信道与 LoS/NLoS 参数核验报告

**核验日期：** 2026-11-30  
**项目：** 车联网服务部署与传输资源管理的自适应协同优化研究  
**范围：** 仅核对模型2通信公式、可追溯文献参数及场景A的适用性；未运行 SUMO，未生成轨迹，未修改模型2或场景配置。

## 结论摘要

- 最新模型2的式（22）规定车辆—RSU链路只用确定性大尺度功率增益 $\beta_g d^{-\alpha_g}$；式（23）—（27）规定车辆—UAV链路使用三维距离、仰角、LoS/NLoS概率和线性功率增益加权。模型没有给上述无线参数给出数值。
- 与式（24）完全同形的文献给出了城市环境候选 $\eta_1=9.61,\eta_2=0.16$；对应的典型 Urban 空地附加损耗候选为 LoS 1 dB、NLoS 20 dB。Friis 距离项对应 $\alpha_L=\alpha_N=2$。这些是文献候选，不是模型2或场景A已确定参数。
- 上述附加损耗若与 2 GHz Friis 基准组合，按式（26）且距离数值以 m 代入，可推得 $\beta_L\approx1.1302\times10^{-4}\ {\rm m^2}$、$\beta_N\approx1.4229\times10^{-6}\ {\rm m^2}$。这只是“2 GHz、Urban、Friis、各状态附加损耗采用该文献值”条件下的换算例子；模型2没有确定载频，不能直接写入正式配置。
- 本地V2R文献中的一段路径损耗式可映射成 $\alpha_g=2.2$，但它对应特定3GPP UMa LOS分段，且场景、距离范围及RSU天线条件尚未确认。$\beta_g$ 还依赖载频。因此目前没有足够依据定下场景A的 RSU 信道数值。
- 场景A只有规则道路网格和路侧 RSU 坐标，没有建筑物分布、载频、UAV高度、UAV最大通信距离、带宽、发射功率或噪声配置。将“Urban”作为 LoS 参数的基准对照类别是合理的文献候选，但不是由网格本身证明的传播环境标定。

状态标记：**模型2明确**＝最新模型2 PDF 直接给出；**文献值**＝论文明确公布；**公式推导**＝由公开公式及条件换算；**待定**＝没有本项目可用的确定依据。

## A. 模型2通信模型梳理

核对的最新版本为 C:\Users\tangning\Desktop\模型2.pdf，文件修改时间为 2026-11-30 14:03（本地）。以下页码是 PDF 页码。

| 式号 | 模型2内容 | 对参数使用的约束 |
|---|---|---|
| （22），第5页 | $h_{v,r}(t)=\beta_g[d_{v,r}(t)]^{-\alpha_g}$ | 车辆—RSU仅用大尺度路径损耗。距离以 m 计，$\beta_g$ 必须按同一距离单位标定；$\alpha_g$ 无量纲。没有 RSU LoS/NLoS 状态。 |
| （23），第5页 | $d_{v,u}=\sqrt{(x_v-x_u)^2+(y_v-y_u)^2+H^2}$；$\theta=(180/\pi)\arcsin(H/d_{v,u})$ | 空地距离为三维距离；仰角以度计。令水平距离 $r=\sqrt{(x_v-x_u)^2+(y_v-y_u)^2}$，则该式等价于 $\theta=(180/\pi)\arctan(H/r)$。 |
| （24），第5页 | $P^L_{v,u}=1/\{1+\eta_1\exp[-\eta_2(\theta-\eta_1)]\}$ | $\eta_1,\eta_2$ 是以角度制输入标定的环境参数；模型2没有具体数值。 |
| （25），第6页 | $P^N_{v,u}=1-P^L_{v,u}$ | 两个概率互补；模型未引入状态转移过程。 |
| （26），第6页 | $h^s_{v,u}=\beta_s[d_{v,u}]^{-\alpha_s},\ s\in\{L,N\}$ | LoS和NLoS分别有参考增益与路径损耗指数；距离仍为 m，增益参考单位必须一致。 |
| （27），第6页 | $h_{v,u}=P^L_{v,u}h^L_{v,u}+P^N_{v,u}h^N_{v,u}$ | 在**线性功率增益域**做概率加权，供等效速率计算。模型2特别注明这不等于传输速率的严格数学期望。它不是随机抽样的瞬时LoS/NLoS信道增益。 |
| （28）—（29），第6页 | $R_{v,m}=B_{v,m}\log_2(1+P_vh_{v,m}/(\sigma^2+I_{v,m}))$；干扰只对同一时隙实际选择同一边缘节点的其他车辆求和 | $B$ 为固定带宽（Hz），$P_v$ 为固定发射功率（W），$\sigma^2$ 为对应带宽内噪声功率（W）；这些不是优化变量。不同接收节点间干扰不计。 |

据此，报告和后续实现均保持以下边界：

1. 车辆—RSU：只使用式（22），不增加 LoS/NLoS 概率或传播状态。
2. 车辆—UAV：严格使用式（23）—（27）的几何和概率加权增益。
3. 不增加小尺度瑞利/莱斯衰落、建筑物几何遮挡或马尔可夫信道状态；模型2没有这些状态变量。
4. LoS/NLoS权重先作用于线性功率增益，再进入式（28）；不在 dB 域先平均路径损耗，也不把式（27）写成瞬时随机信道。

## B. 本地参考文献及公式对照

以下先列工作区内已下载的本地文献，再列用于核实原始模型与参数的公开论文/标准。

| 文献与本地文件位置 | 原文位置及实际内容 | 与模型2的关系 |
|---|---|---|
| Peng 等，Variable Dual Time Scale Caching Update and Resource Allocation Scheme for UAV-Assisted Edge Networks，DOI: 10.1109/JMASS.2026.3698250。C:\Users\tangning\Desktop\文献\自适应\Variable Dual Time Scale Caching Update and Resource Allocation Scheme for UAV-Assisted Edge Networks.pdf | PDF第3—4页式（6）—（10）：式（9）为基于仰角的 Logistic LoS 概率；式（10）按 Friis 自由空间损耗乘以 LoS/NLoS 附加损耗因子，且 $\eta_{NLoS}>\eta_{LoS}>1$。其地面BS模型式（12）另含随机小尺度项，不能移植到模型2。第8页文字给出 3 UAV、2×2 km、固定高度 50 m 的仿真例，但未给式（9）的环境参数数值。 | 形式高度相关；可核对公式结构，不能从该文直接取得一套完整数值。它的状态路径损耗使用共同的 Friis 距离指数2，状态差异由附加损耗因子体现。 |
| Sun 等，A Two Time-Scale Joint Optimization Approach for UAV-assisted MEC。C:\Users\tangning\Desktop\文献\论文文献库\A Two Time-Scale Joint Optimization Approach for UAV-assisted MEC.pdf | PDF第4页：UAV LoS 概率采用 Logistic 形式；角度写成高度与水平距离的反正切；信道增益同时含大尺度与 Nakagami 小尺度项。PDF第8页仿真设置：500×500 m区域、2架UAV、高度100 m、最大速度25 m/s、车辆发射功率10—30 dBm；通信参数称遵循3GPP，但没有在该处给出可直接移植的完整数值表。 | 几何和概率模型可对照；该文明确叠加衰落，场景和参数配置与模型2不同。100 m、25 m/s和功率区间不能视为本项目参数。 |
| Wu 等，Joint Caching and Computation in UAV-Assisted Vehicle Networks via Multi-Agent Deep Reinforcement Learning，Drones 2025, 9(7), 456，DOI: 10.3390/drones9070456。C:\Users\tangning\Desktop\文献\论文文献库\Joint Caching and Computation in UAV-Assisted Vehicle Networks via Multi-Agent Deep Reinforcement Learning.pdf | PDF第7—8页式（6）—（8）：UAV链路假设为 LoS-only，$h=\eta_0d^{-\zeta}$，$\eta_0$参考距离为1 m；速率式另乘天线增益$G_0\approx2.2846$，并假定OFDMA下无车辆间干扰。PDF第21页表3：$B=20$ MHz、车辆发射功率0.5 W、噪声功率$10^{-13}$ W、$\zeta=2.7$、参考增益$\eta_0=1.0$。 | 可为带宽、功率、噪声提供文献对照值；由于它是单LoS、单指数、1 m参考增益、OFDMA无同节点干扰，不能直接替代模型2式（26）—（29），尤其不能据此补出$\beta_N,\alpha_N$。 |
| Chen 等，Vehicular Edge Computing Networks Optimization via DRL-Based Communication Resource Allocation and Load Balancing，IEEE TMC 24(9), 9222–9237 (2025)，DOI: 10.1109/TMC.2025.3559707。C:\Users\tangning\Desktop\文献\论文文献库\Vehicular Edge Computing Networks Optimization via DRL-Based Communication Resource Allocation and Load Balancing.pdf | PDF第11页“Environment Parameter Settings”：其V2R路径损耗写为 $28+22\log_{10}(d)+20\log_{10}(f_c)$ dB，车辆—RSU场景；文字没有在该式旁明确 $d$、$f_c$ 的单位。该文使用 highD 高速公路、RSU 500 m 覆盖，并另外建模 Rice 快衰落与 log-normal 阴影。PDF第16页参考文献[50]指向 7/13-GHz 城市频谱共享传播分析。 | 证明车联网论文中存在该V2R表达形式，但它不是模型2本身的标定，也不能移入额外快衰落/阴影。单位按3GPP对应公式核验见C节。 |
| Shinde 与 Tarchi，Multi-Time-Scale Markov Decision Process for Joint Service Placement, Network Selection, and Computation Offloading in Aerial IoV Scenarios。C:\Users\tangning\Desktop\文献\论文文献库\Multi-Time-Scale Markov Decision Process for Joint Service Placement, Network Selection, and Computation Offloading in Aerial IoV Scenarios.pdf | PDF第6页式（6）写一般信道功率增益为 $\beta_0d^{-\theta_k}$，称$\beta_0$是1 m参考距离功率增益；噪声按噪声谱密度乘带宽计算。 | 支持参考距离必须与指数模型绑定；没有式（24）—（27）的LoS/NLoS拆分或可直接采用的数值。 |

公式和数值的公开原文交叉核验：

- Al-Hourani、Kandeepan、Lardner，Optimal LAP Altitude for Maximum Coverage，IEEE Wireless Communications Letters 3(6), 569–572 (2014)，DOI: [10.1109/LWC.2014.2342736](https://doi.org/10.1109/LWC.2014.2342736)。原文式（5）给 $1/[1+a\exp(-b(\theta-a))]$；式（8）给 LoS/NLoS 路损 $PL_s=FSPL+\eta_s$；式（9）在 dB 路损域加权。原文图5说明 Urban、Dense Urban等环境的附加损耗分别采用特定对 $(\eta_{LoS},\eta_{NLoS})$，并非适用于所有场景的固定常数。
- Kumar 等，Drone assisted device to device cooperative communication for critical environments，IET Communications，DOI: [10.1049/cmu2.12134](https://doi.org/10.1049/cmu2.12134)。原文式（2）和表2明确列出环境 Logistic 参数；表2的Urban为$(a,b)=(9.61,0.16)$、Dense urban为$(12.08,0.11)$。其角度是 $\theta=(180/\pi)\arctan(h_D/r)$，$r$为水平距离；式（3）—（4）还包含Rice/Rayleigh小尺度项，后者不属于模型2。
- 3GPP TR 38.901 V14.2.0，ETSI官方PDF [Table 7.4.1-1](https://www.etsi.org/deliver/etsi_TR/138900_138999/138901/14.02.00_60/tr_138901v140200p.pdf)，第26—27页。表头明确路径损耗公式中$f_c$以GHz计、距离以m计；UMa-LOS第一段为 $28+22\log_{10}(d_{3D})+20\log_{10}(f_c)$，适用范围受断点距离限制，第二段斜率改变。该标准是地面宏蜂窝模型对照，不等于本项目已经选定的RSU模型。
- Wu 等，Joint Caching and Computation in UAV-Assisted Vehicle Networks via Multi-Agent Deep Reinforcement Learning，MDPI原文：[Drones 2025, 9(7), 456](https://www.mdpi.com/2504-446X/9/7/456)。

## C. 参数提取与单位核验

| 参数 | 模型2已定义内容 | 文献明确数值及单位 | 对模型2可用性 |
|---|---|---|---|
| $\eta_1$ | 式（24）环境参数；未给值 | IET式（2）、表2：Urban $a=9.61$；Dense urban $a=12.08$。角度以度代入；此拟合参数在式中同时出现在 Logistic 前因子和角度偏移项，不应将它解释为距离单位。 | Urban 9.61是式形匹配的**候选**，可按相同公式实现；是否选Urban或Dense Urban需本项目确认。 |
| $\eta_2$ | 式（24）环境参数；未给值 | IET表2：Urban $b=0.16$，Dense urban $b=0.11$；按度制输入，等效量纲为度$^{-1}$。 | 同上；角度必须用度，不能把弧度直接输入。 |
| $\alpha_L,\alpha_N$ | 式（26）分别定义；未给值 | Al-Hourani式（8）的自由空间损耗距离项为$20\log_{10}d$，对应功率增益指数2；LoS/NLoS距离指数相同，差异在额外损耗。 | 若采用Friis候选，则$\alpha_L=\alpha_N=2$；本次未发现可直接证明模型2应采用不同$\alpha_L,\alpha_N$的匹配参数表。不能因模型将二者分开定义就自行设成不同数值。 |
| $\beta_L,\beta_N$ | 式（26）参考功率增益；须与m制距离相容；未给值 | Al-Hourani图5设置：Urban附加损耗$\eta_L=1$ dB、$\eta_N=20$ dB；在载频$f_c$（Hz）下，Friis换算为 $\beta_s=[c/(4\pi f_c)]^2 10^{-\eta_s/10}$。以$f_c=2$ GHz、$c=299\,792\,458$ m/s计算：$\beta_L=1.1302\times10^{-4}$ m$^2$，$\beta_N=1.4229\times10^{-6}$ m$^2$。 | **条件换算值，不是项目已选值。**只有确定载频2 GHz、采用该Urban损耗对、距离以m代入、忽略天线增益等额外项时，才可代入模型2。若载频变更，两项$\beta$随$f_c^{-2}$变化。 |
| $\beta_g,\alpha_g$ | 式（22）仅定义确定性RSU大尺度功率增益；未给值 | 本地Chen等第11页的V2R式与3GPP UMa-LOS第一段同形。按3GPP单位及第一段换算：$\alpha_g=22/10=2.2$；$\beta_g=10^{-2.8}f_{c,\mathrm{GHz}}^{-2}$（距离数值按m代入，参考单位对应$m^{2.2}$）。 | 只能作为**特定UMa-LOS分段候选**。UMa基站高度/宏蜂窝假设、断点距离、道路RSU布设和载频尚未确认；不得直接认作模型2的最终RSU参数。模型2仍不增加RSU的LoS/NLoS状态。 |
| $H$ | 模型2固定飞行高度；场景A没有数值 | 本地VD-CURA示例为50 m（2×2 km、3 UAV）；本地TJCCT示例为100 m（500×500 m、2 UAV）；MDPI表3仅给50—200 m高度范围（其场景为1 km×1 km、5 UAV）。 | 都是其他论文场景值/范围，不能直接确定本项目高度。 |
| $d_u^{com}$ | 模型2第4页通信覆盖条件为$d_{v,u}\le d_u^{com}$，并要求$d_u^{com}>H$；无数值 | 本次核对的相关文献没有提供与本项目模型定义、场景相匹配的可直接采用数值。MDPI用速率阈值表达覆盖，不等价于该固定三维距离阈值。 | **待定。**必须与$H$及场景通信预算共同确定。给定二者后，几何水平覆盖半径才可算为$\sqrt{(d_u^{com})^2-H^2}$。 |
| $B$ | 式（28）固定带宽，Hz；无数值 | MDPI表3：$20\times10^6$ Hz；TJCCT称通信参数遵循3GPP，但未列出该处具体带宽。 | 20 MHz是文献候选；该文采用OFDMA且无同节点干扰，与模型2式（29）不同。是否适用于本项目待定。 |
| $P_v$ | 式（28）固定车辆发射功率，W；无数值 | MDPI表3：0.5 W；TJCCT仿真给车辆端发射功率区间10—30 dBm。 | 0.5 W是另一模型的固定例值；10—30 dBm是区间而非模型2固定值。均不能自动配置。 |
| $\sigma^2$ | 式（28）对应带宽内噪声功率，W；无数值 | MDPI表3：$10^{-13}$ W；该文称其为白高斯噪声功率，但没有在表格中给出噪声系数/接收机噪声系数。 | 可作数量级参考，不能直接宣称为本项目20 MHz噪声值。应先确定带宽范围和噪声口径。 |

### 距离与参考增益的单位检查

1. **模型2的米制距离是明确的。**式（22）、（26）都要求参考增益按相同距离单位标定。
2. 若原文写 $h=\beta_{\rm km}d_{\rm km}^{-\alpha}$，由于 $d_{\rm km}=d_{\rm m}/1000$，改写为 $h=\beta_{\rm m}d_{\rm m}^{-\alpha}$ 时必须令 $\beta_{\rm m}=\beta_{\rm km}\,1000^\alpha$。不可把按km拟合的系数原样代入m制距离。
3. 若文献以1 m为参考且写 $h=\eta_0(d/1{\rm m})^{-\alpha}$，则等价于式（26）在m数值下取 $\beta=\eta_0(1{\rm m})^\alpha$；只有参考增益、指数与单位定义都一致时才成立。
4. Friis式中载频必须用Hz、距离用m、光速用m/s。3GPP表格公式则明确约定$f_c$数值用GHz、距离数值用m。二者不能混用。

### 关于LoS/NLoS不同路径损耗指数的检索结论

已核对的公式匹配文献中，Al-Hourani型空地模型使用共同的自由空间距离指数2，并以状态附加损耗区分LoS/NLoS；本地VD-CURA式（10）也是同一Friis距离项乘以状态损耗因子。MDPI车联网文章给出指数2.7，但其链路假设是LoS-only。3GPP UMi/UMa的NLoS则是带高度项且与LOS模型取最大值的分段dB公式，不是可直接对应到常数$\beta_Nd^{-\alpha_N}$的单一指数表。因此，本次没有证据支持为模型2指定$\alpha_L\ne\alpha_N$的一对数值。若研究者决定使用不同指数，需要另外选定适用的测量/模型来源并按米制重标定。

## D. 场景A适用性分析

场景A配置文件 adaptive_cache_mec/data/sumo/scenario_A_3x3/config/network_config.json 和 config/rsu_config.json 显示：本地笛卡尔坐标单位为m，模型2研究区域为527 m×527 m，有9个RSU，配置半径260 m；RSU半径是项目场景参数，不是模型2路径损耗的参考增益。场景A是规则网格道路，没有建筑物高度、覆盖率、建筑密度或实际城市形态数据，因此不能只凭规则网格认定为“密集城区”。

**环境类别。** 对当前理想化网格，文献的Urban参数可作为基准对照，Dense urban适合作为敏感性对照。两者是传播模型的统计环境类别；没有建筑数据时，无法据此宣称场景A已完成物理环境标定。

**相对位置和仰角。** 对水平距离$r$，$\theta=\arctan(H/r)$（度）。在$H>0$固定时，车辆离UAV水平投影越远，仰角越小；式（24）在$\eta_2>0$下随仰角单调增加，因此该Logistic模型给出越远越低的LoS概率。固定$r$增大$H$会增大仰角和模型LoS概率。该关系只描述所选统计模型，不代表3×3无建筑路网上实际可见性已被几何核验。

**状态损耗对速率的影响。** 对Al-Hourani Urban候选，在同一距离和载频下，1 dB与20 dB附加损耗使LoS线性功率增益约为NLoS的$10^{(20-1)/10}\approx79.43$倍（假定同为Friis指数2）。式（27）在两者间按LoS概率加权；更大的等效增益在其他条件不变时提升式（28）的SINR和速率。实际增幅仍取决于距离、发射功率、带宽、噪声和同节点干扰。

**最大通信距离。** 模型2的UAV可达条件使用三维距离$d_{v,u}\le d_u^{com}$，不是平面距离阈值。给定$H$与$d_u^{com}>H$后，地面最大水平距离为$\sqrt{(d_u^{com})^2-H^2}$。本项目这两个参数都未定，故不能计算数值覆盖圆，也不能用RSU的260 m半径代替。

## E. 参数缺失清单

正式建立信道参数配置前，仍需由研究者确定或提供依据：

1. 空地环境类别采用Urban还是Dense urban；若场景需要与真实城市对应，还需有建筑统计数据或更合适的信道标定。
2. 载频$f_c$及其单位；它决定Friis参考增益$\beta_L,\beta_N$，也会影响地面候选$\beta_g$。
3. UAV链路是否采用Friis共同指数2和文献附加损耗差异，还是有测量依据支持其他$\alpha_L,\alpha_N$。目前无匹配证据支持不同指数。
4. 车辆—RSU式（22）的确定性大尺度参数$\beta_g,\alpha_g$、其参考距离/单位及所用地面场景模型。
5. UAV固定高度$H$与最大三维通信距离$d_u^{com}$；必须共同检查$d_u^{com}>H$。
6. 式（28）各车辆—节点链路的固定带宽$B_{v,m}$如何设定、车辆固定发射功率$P_v$数值，以及$\sigma^2$的带宽口径和噪声系数假设。
7. 若无线预算需要天线增益，需在参数确定时说明如何纳入现有$\beta$或功率增益；本报告未擅自添加模型2之外的天线或信道状态项。

## F. 建议采用的参数方案及依据

建议先把以下列为**文献候选基线**供研究者确认，不写入正式模型配置，且不改变模型2公式：

| 链路/参数组 | 候选方案 | 采用依据 | 使用前置条件 |
|---|---|---|---|
| 车辆—UAV LoS概率 | Urban：$\eta_1=9.61,\eta_2=0.16$；Dense urban：$(12.08,0.11)$作敏感性对照 | IET原文式（2）、表2；变量形式与模型2式（24）完全相同，角度均按度输入 | 先选定场景传播类别；该网格没有建筑数据，Urban只能标为统计基准候选 |
| 车辆—UAV状态增益 | 采用Friis候选$\alpha_L=\alpha_N=2$；Urban附加损耗LoS/NLoS为1/20 dB，Dense urban为1.6/23 dB；按$\beta_s=[c/(4\pi f_c)]^2 10^{-\eta_s/10}$换算 | Al-Hourani原文式（8）及其图5环境设置；距离、频率与光速保持m/Hz/(m/s)一致 | 必须先确定$f_c$；表中2 GHz的$\beta$只作换算示例。式（27）仍按线性增益加权 |
| 车辆—RSU | 保留式（22）的单一确定性大尺度模型；可把3GPP UMa-LOS第一段$\alpha_g=2.2,\ \beta_g=10^{-2.8}f_{c,\mathrm{GHz}}^{-2}$作为待比较候选，而非默认值 | 3GPP Table 7.4.1-1给明单位、频段和分段；本地V2R论文也出现同形公式 | 先确定RSU场景是否符合UMa假设及断点距离；不得对RSU另加LoS/NLoS变量 |
| $H,d_u^{com}$ | 暂不定数值；采用模型2要求的三维阈值$d_{v,u}\le d_u^{com}$ | 模型2第4页和式（23）；现有文献高度只代表其自身区域、载荷和飞行方案 | 由项目飞行约束和通信预算联合确定 |
| $B,P_v,\sigma^2$ | 20 MHz、0.5 W、$10^{-13}$ W可作为文献比较点，不能作为已选模型参数 | MDPI表3明确列值 | 需要核对频谱分配、同节点干扰和噪声定义；MDPI的LoS-only/OFDMA假设不同于式（27）—（29） |

**推荐顺序：**先确认载频、LoS环境类别和RSU大尺度损耗定义，再按明确参考距离将增益标定为m制；之后确定$H,d_u^{com},B,P_v,\sigma^2$并做链路预算。参数确定前，保持配置待定，不应用通信半径260 m反推功率增益，也不从其他论文场景直接搬用UAV高度或速率。

## 参考来源

### 本地文件

1. 最新模型2：C:\Users\tangning\Desktop\模型2.pdf，第4—6页，通信覆盖与式（22）—（29）。
2. Peng 等，VD-CURA：C:\Users\tangning\Desktop\文献\自适应\Variable Dual Time Scale Caching Update and Resource Allocation Scheme for UAV-Assisted Edge Networks.pdf，第3—4、8页。
3. Sun 等，TJCCT：C:\Users\tangning\Desktop\文献\论文文献库\A Two Time-Scale Joint Optimization Approach for UAV-assisted MEC.pdf，第4、8页。
4. Wu 等，MDPI：C:\Users\tangning\Desktop\文献\论文文献库\Joint Caching and Computation in UAV-Assisted Vehicle Networks via Multi-Agent Deep Reinforcement Learning.pdf，第7—8、21页。
5. Chen 等，VEC DRLCL：C:\Users\tangning\Desktop\文献\论文文献库\Vehicular Edge Computing Networks Optimization via DRL-Based Communication Resource Allocation and Load Balancing.pdf，第11、16页。
6. Shinde 与 Tarchi：C:\Users\tangning\Desktop\文献\论文文献库\Multi-Time-Scale Markov Decision Process for Joint Service Placement, Network Selection, and Computation Offloading in Aerial IoV Scenarios.pdf，第6页。

### 公开原文及标准

- [Al-Hourani 等，Optimal LAP Altitude for Maximum Coverage，DOI](https://doi.org/10.1109/LWC.2014.2342736)
- [Kumar 等，Drone assisted device to device cooperative communication for critical environments，IET原文](https://doi.org/10.1049/cmu2.12134)
- [Wu 等，MDPI原文及表3](https://www.mdpi.com/2504-446X/9/7/456)
- [ETSI官方3GPP TR 38.901 V14.2.0 PDF](https://www.etsi.org/deliver/etsi_TR/138900_138999/138901/14.02.00_60/tr_138901v140200p.pdf)
- [Chen 等，IEEE DOI](https://doi.org/10.1109/TMC.2025.3559707)

