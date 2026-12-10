"""横向运动区间的几何安全计算。"""

import math


def interval_separation_is_safe(a_start, a_end, b_start, b_end, minimum):
    """检查两架 UAV 同步直线飞行区间内的最小水平间距。"""
    dx, dy = a_start[0] - b_start[0], a_start[1] - b_start[1]
    vx, vy = a_end[0] - b_end[0] - dx, a_end[1] - b_end[1] - dy
    squared_speed = vx * vx + vy * vy
    closest = max(0., min(1., -(dx * vx + dy * vy) / squared_speed)) if squared_speed else 0.
    return math.hypot(dx + closest * vx, dy + closest * vy) + 1e-9 >= minimum
