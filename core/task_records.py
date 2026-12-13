"""任务归档与实验日志共用的规范记录。"""

from simulation.task_generation import Task, task_parameters


TASK_COLUMNS = ('task_id', 'vehicle_id', 'slot', 'service_type', 'data_bits', 'cpu_cycles')


def task_record_rows(slot, tasks):
    """按车辆编号写入任务，避免把其他时隙的请求误记到当前时隙。"""
    rows = []
    for task in sorted(tasks, key=lambda item: item.vehicle_id):
        if task.slot != slot:
            raise ValueError(f"任务 {task.task_id} 与时隙 {slot} 不匹配")
        rows.append([task.task_id, task.vehicle_id, slot, task.service_type, task.data_bits, task.cpu_cycles])
    return rows


def decode_tasks(rows, slot, vehicles, first_sequence):
    """按当前在线车辆逐项校验任务，再恢复仿真使用的 Task 对象。"""
    if not isinstance(rows, list) or len(rows) != len(vehicles):
        raise ValueError(f"时隙 {slot} 的任务数与车辆数不一致")

    tasks = []
    for sequence, (vehicle, row) in enumerate(zip(sorted(vehicles), rows), first_sequence):
        if not isinstance(row, list) or len(row) != len(TASK_COLUMNS):
            raise ValueError(f"时隙 {slot} 的任务字段不完整")
        task_id, vehicle_id, time, service, bits, cycles = row
        if (task_id != f"{slot}:{sequence}" or vehicle_id != vehicle or time != slot
                or any(type(value) is not int for value in (time, service, bits, cycles))
                or (bits, cycles) != task_parameters(service)):
            raise ValueError(f"时隙 {slot} 车辆 {vehicle} 的任务编号、类型或计算需求不符")
        tasks.append(Task(task_id, vehicle_id, service, bits, cycles, slot))
    return tuple(tasks)
