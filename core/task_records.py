"""任务归档与实验日志共用的规范记录。"""


TASK_COLUMNS = ('task_id', 'vehicle_id', 'slot', 'service_type', 'data_bits', 'cpu_cycles')


def task_record_rows(slot, tasks):
    """按车辆 ID 编码可跨制品复核的规范任务记录。"""
    return [[t.task_id, t.vehicle_id, slot, t.service_type, t.data_bits, t.cpu_cycles]
            for t in sorted(tasks, key=lambda task: task.vehicle_id)]
