# 本地 3×3 路网车辆数据

本次仅使用 `data/sumo/scenario_A_3x3/network/scenario_A.net.xml`，SUMO 1.27.1，种子 20261213。参考所提供论文第 V-A 节、图 5(a)、表 III 及 `cankao/DHMA-main/sumo/data/3-3-grid`。根据参考轨迹中每一股车流最常见的最近路口序列构造 SUMO 路线。参考图坐标与本地图不同，使用本地 260 m 间距重新仿真。每个路口作为一个参考关联点；此处没有模拟计算卸载或 UAV。

## 数据口径

- 10 小时，1 秒采样，SUMO 的 0 至 35999 秒标记为 1 至 36000。6 股车流各 2000 辆，每股发车间隔 18 秒。车辆 ID 为 f_车流编号.车序号。
- 为在本地图上得到接近参考数据的在网数量，设置乘用车最高速度 9 m/s、速度因子 1、速度偏差 0.08，起步速度 0。两股车流共用第一段道路，f_0 起点为车道内 16 m，其他车流为 5.1 m。这些是本地仿真假设。10 小时末 33 辆车的轨迹自然截断。
- 坐标为 SUMO 原生米制平面坐标，保留车道相对道路中心线的偏移，边缘可能有负值。按欧氏距离关联最近路口，同距取较小 J 编号。按北到南、每行从西向东的顺序，参考编号为 J6/J4/J5、J7/J0/J1、J8/J3/J2。详见 generation.json。
- 1,280,652 条车辆时隙记录，平均在线 35.574 辆，最少 6、最多 41。参考原 CSV 的平均在线数为 35.317。在线数与路口车辆流量属于不同指标。
- 参考回合文件的起始秒为 1、61、…、35881，每回合 60 条，共 599 回合。剩余 35941–36000 秒保留在 CSV 和预测输入中。需要完整 600 分钟时请使用 CSV。

## 文件

| 路径 | 内容 |
|---|---|
| edge_position.csv | J0–J8 的本地坐标 |
| shortest_paths.pkl | 按 J0–J8 排序的 9×9 最短跳数矩阵 |
| 10h/vehicle_simulation.csv | time, vehicle_id, pos_x, pos_y |
| 10h/vehicle_edge_distance.csv | time, vehicle_id, edge_id, distance，距离单位米 |
| 10h/simulation_sequences.pkl | 起始秒 → 60 个逐秒字典，每个字典只列有车的路口及车辆 ID 列表 |
| 10h/grid.rou.xml | 本次仿真的路线及车流设置 |
| 10h/generation.json | 路网校验值、统计和 SUMO 日志 |

预测输入位于项目的 `data/st_prediction/trajectory_data/3-3-grid/10h/`，包含 time_vehicle.pkl 和 vehicle_trajectory.pkl。时间特征按秒、分钟、小时、星期编码，固定日历原点为 2026-12-13 零时。可构造 812,796 个同车连续 32 秒历史加 8 秒未来的窗口，尚未划分训练和评价集。

## 复现

在项目根目录，使用已安装 NumPy 且能调用 sumo 的环境运行以下命令，输出到新目录，避免覆盖当前数据。

```powershell
python tools/generate_grid3_vehicles.py --output tmp/grid3_reproduction
```

数据按 DHMA 目录及字段组织，参考代码原文件未改动。使用本地新轨迹时须同步使用对应的路口坐标、关联序列和预测输入。原 MAPPO 的冻结数据清单、6 RSU 部署和旧模型训练准入没有迁移到这套新数据。
