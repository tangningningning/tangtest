"""城市传播对飞行约束和地面链路诊断的补充。"""

from dataclasses import replace
import math


def motion_for_scene(motion, uavs, urban):
    if urban is None:
        return motion
    restricted = {u.node_id: urban.flight_boxes(u.fixed_altitude_m) for u in uavs}
    return replace(motion, no_fly_by_node={node: boxes for node, boxes in restricted.items() if boxes})


def ground_quality_gap(vehicles, rsus, potential_rates, bandwidth_by_node, spectral_cap):
    """以每车的最佳地面独占速率衡量潜在无线缺口。"""
    return math.fsum(1.-min(1.,max((potential_rates.get((v,n.node_id),0.)
                                  / (bandwidth_by_node[n.node_id]*spectral_cap) for n in rsus),default=0.))
                     for v in vehicles)/len(vehicles)


def centered_ema(values, delta):
    """首个实测值初始化，之后只按时间顺序吸收已到达的观测。"""
    previous = None
    result = []
    for value in values:
        previous = value if previous is None else delta*previous + (1.-delta)*value
        result.append(previous)
    return result
