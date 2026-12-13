"""城市传播对飞行约束和地面链路诊断的补充。"""

from dataclasses import replace


def motion_for_scene(motion, uavs, urban):
    if urban is None:
        return motion
    restricted = {u.node_id: urban.flight_boxes(u.fixed_altitude_m) for u in uavs}
    return replace(motion, no_fly_by_node={node: boxes for node, boxes in restricted.items() if boxes})
