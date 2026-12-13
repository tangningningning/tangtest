"""模型2命令入口与静态 GA 诊断，默认只执行准入预检。"""
import argparse
import json
import os
import sys
from importlib import import_module
from pathlib import Path
from time import perf_counter

import torch

from core.project_configuration import DEFAULT_PROJECT_CONFIG
from core.system_configuration import ConfigurationError, validate_configuration
from experiments.artifacts import experiment_version, json_value
from experiments.execution import execute_system
from experiments.system import _validated_settings, grid3_episode_environment, snapshot_provenance
from optimization.offloading_ga import normalized_fitness_for_system, solve_task_offloading_ga
from optimization.offloading_inputs import ga_snapshot_identity, validate_current_tasks
from optimization.solve_snapshot import build_solve_snapshot
from simulation.cache_manager import CacheManager
from simulation.simulation_environment import initial_runtime_nodes
from training.cache_lstm_mappo import hit_rates, task_weighted_delay_reward
from training.mappo_monitoring import print_progress


def solve_ga_snapshot(validation, slot, episode_id, previous_by_vehicle=None, *, snapshot_observer=None):
    """使用通过独立预检的配置求解用户提供的单个快照，不创建回合或启动训练。"""
    if validation.mode != 'ga':
        raise ConfigurationError('Standalone snapshot requires ga validation mode')
    prepared = _validated_settings(validation)
    second = slot.source_time_s
    if type(second) not in (int, float) or (type(second) is float and not second.is_integer()):
        raise ConfigurationError('A formal snapshot requires an integral Grid3 source second')
    from preparation.ga_snapshots import grid3_snapshot_window

    window, _ = grid3_snapshot_window(prepared['grid3_inputs'], int(second), True)
    with grid3_episode_environment(prepared['root'], prepared['topology'], prepared['environment_kwargs'],
            prepared['communication'].parameters.urban, prepared['grid3_inputs'], window) as env:
        frozen = env.step()
    if (slot.slot != frozen.slot or slot.vehicles != frozen.vehicles or slot.tasks != frozen.tasks):
        raise ConfigurationError('Snapshot vehicles or tasks do not match the frozen Grid3 source second')
    return _solve_validated_ga_snapshot(prepared, slot, episode_id,
                                       previous_by_vehicle, snapshot_observer=snapshot_observer)


def _solve_validated_ga_snapshot(prepared, slot, episode_id, previous_by_vehicle=None, *, snapshot_observer=None):
    validate_current_tasks(slot)
    if slot.topology_id != prepared['topology_id']:
        raise ConfigurationError('Snapshot and validated topology identities differ')
    topology = prepared['topology']
    rsus, uavs, cloud = initial_runtime_nodes(topology)
    if (slot.rsus != rsus or slot.cloud != cloud or slot.region_bounds_xy_m != topology.bounds_xy_m
        or slot.uavs != uavs or slot.uav_position_version_slot != 0):
        raise ConfigurationError('Static snapshot must use the validated topology and initial UAV positions')
    nodes = (*slot.rsus, *slot.uavs)
    if set(slot.cache_state) != {node.node_id for node in nodes}:
        raise ConfigurationError('Snapshot cache states must match the edge node IDs')
    cache_versions = {state.version_slot for state in slot.cache_state.values()}
    if (cache_versions - {0} or any(state.service_instances != topology.initial_cache_by_node[node]
                                   for node, state in slot.cache_state.items())):
        raise ConfigurationError('Static snapshot must use the validated initial cache configuration')
    checked_cache = CacheManager(nodes, service_sizes_bit=topology.service_sizes_bit,
        initial_cache_by_node={node: state.service_instances for node, state in slot.cache_state.items()}).snapshot(slot.slot)
    if any(state.capacity_feasible is not True
           or slot.cache_state[node].used_capacity_bit != state.used_capacity_bit
           or slot.cache_state[node].capacity_bit != state.capacity_bit for node, state in checked_cache.items()):
        raise ConfigurationError('Snapshot cache capacity or usage is inconsistent')
    dataset_id = prepared['grid3_inputs']['dataset_id']
    context = {'dataset_id': dataset_id,
               'topology_id': prepared['topology_id'], 'episode_id': episode_id}
    identity = ga_snapshot_identity(slot, context)
    snapshot = build_solve_snapshot(
        slot, prepared['communication'], mode='static_initial', provenance=snapshot_provenance(prepared),
        reference_provider=prepared['reference_provider'], reference_policy=prepared['ga_reference_policy'],
        previous_by_vehicle=previous_by_vehicle, identity=identity, cache_update_cost=0.,
        ga_parameters=prepared['ga'], ga_randomness=prepared['ga_randomness'])
    if not snapshot.ready_for_solve:
        raise ConfigurationError('Static snapshot not ready: ' + ', '.join(snapshot.readiness_issues))
    if snapshot_observer is not None:
        snapshot_observer(snapshot)
    return solve_task_offloading_ga(snapshot)


def run_registered_ga_snapshot(validation, selected_slot, *, static_initial_cache=False):
    """按源秒读取冻结任务并求单个快照；保持初始缓存对照的显式确认。"""
    if validation.mode != 'ga':
        raise ConfigurationError('Standalone snapshot requires ga validation mode')
    p = _validated_settings(validation)
    from preparation.ga_snapshots import grid3_snapshot_window

    window, episode_id = grid3_snapshot_window(p['grid3_inputs'], selected_slot, static_initial_cache)
    with grid3_episode_environment(p['root'], p['topology'], p['environment_kwargs'],
            p['communication'].parameters.urban, p['grid3_inputs'], window) as env:
        slot = env.step()
        snapshots = []
        result = _solve_validated_ga_snapshot(p, slot, episode_id, snapshot_observer=snapshots.append)
    snapshot = snapshots[0]
    normalized_delay = normalized_fitness_for_system(result)
    expected_hit, actual_hit = hit_rates(snapshot.environment, communication=p['communication'])
    task_count = len(snapshot.environment.tasks)
    reward = task_weighted_delay_reward(normalized_delay, task_count, task_count)
    return {'status': result.status, 'dataset_id': p['grid3_inputs']['dataset_id'], 'cache_basis': 'static_c0',
            'topology_id': slot.topology_id, 'slot': slot.slot, 'source_time_s': slot.source_time_s,
            'solve_snapshot': snapshot.to_record(), 'result': result,
            'experiment_version': experiment_version(p),
            'utility_inputs': {'expected_hit_rate': expected_hit, 'actual_hit_rate': actual_hit,
                               'normalized_mean_delay': normalized_delay, 'cache_update_cost': snapshot.cache_update_cost,
                               'previous_movement_cost': 0.,
                               'slot_task_count': task_count, 'episode_task_total': task_count},
            'delay_reward': reward}


OFFLINE_COMMANDS = {
    'prepare-run-inputs': 'preparation.prepare_run_inputs',
    'prepare-task-arrivals': 'preparation.prepare_task_arrivals',
    'prepare-informer-data': 'informer.prepare_informer_data',
    'train-informer': 'informer.informer_training',
    'plot-training-results': 'tools.plot_training_results',
    'generate-grid3-vehicles': 'tools.generate_grid3_vehicles',
}


def dispatch_offline_command(command, arguments):
    """分派正式离线工具。"""
    return import_module(OFFLINE_COMMANDS[command]).main(arguments)


def main(argv=None):
    """唯一正式CLI；在线运行和离线准备工具均由此分派。"""
    argv = sys.argv[1:] if argv is None else list(argv)
    if argv and argv[0] in OFFLINE_COMMANDS:
        command, *tool_args = argv
        return dispatch_offline_command(command, tool_args)
    parser = argparse.ArgumentParser(
        description='模型二 3×3 联合实验', formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            '正式实验：train（冻结 TRAIN 批次）、evaluate（独立评价）。\n'
            '只读准入：validate。联调诊断：ga-snapshot、joint-trial（不更新 PPO）。\n'
            '离线制备：prepare-run-inputs、prepare-task-arrivals、\n'
            '  prepare-informer-data, train-informer, generate-grid3-vehicles.\n'
            '离线结果分析：plot-training-results。'))
    parser.add_argument('mode', nargs='?', choices=('validate', 'ga-snapshot', 'train', 'evaluate', 'joint-trial',
                                                     *OFFLINE_COMMANDS),
                        default='validate')
    parser.add_argument('--project-root', default=str(Path(__file__).resolve().parent))
    parser.add_argument('--config', help=f'唯一正式配置： {DEFAULT_PROJECT_CONFIG}')
    parser.add_argument('--for-mode', choices=('ga', 'train', 'evaluate'))
    parser.add_argument('--snapshot-slot', type=int, help='Source second in the frozen 3×3 data (1–36000)')
    parser.add_argument('--static-initial-cache', action='store_true')
    parser.add_argument('--max-train-batches', type=int)
    parser.add_argument('--policy-checkpoint', type=Path,
                        help='独立评价或评价准入使用的最终训练策略')
    parser.add_argument('--resume-train-checkpoint', type=Path,
                        help='从同一冻结 TRAIN 计划最后一个原子批次续训')
    parser.add_argument('--auto-plot', action=argparse.BooleanOptionalAction,
                        help='每批更新 MAPPO 图表；训练结束仍生成最终图表')
    parser.add_argument('--diagnostics', action='store_true',
                        help='保存完整诊断；联调默认启用，静态 GA 可输出额外进度')
    parser.add_argument('--rollout-workers', type=int, default=1,
                        help='使用独立 CPU 进程采集冻结策略回合')
    args = parser.parse_args(argv)
    if args.mode in OFFLINE_COMMANDS:
        parser.error(f'Place {args.mode} before its options')
    if args.for_mode is not None and args.mode != 'validate':
        parser.error('--for-mode requires validate mode')
    if args.mode != 'train' and (args.max_train_batches is not None or args.resume_train_checkpoint is not None):
        parser.error('Batch limits and checkpoint resume require train mode')
    if args.mode != 'train' and args.auto_plot is not None:
        parser.error('--auto-plot and --no-auto-plot require train mode')
    if args.diagnostics and args.mode not in ('train', 'evaluate', 'joint-trial', 'ga-snapshot'):
        parser.error('--diagnostics 适用于 train、evaluate、joint-trial 或 ga-snapshot')
    if args.rollout_workers < 1 or (args.mode != 'train' and args.rollout_workers != 1):
        parser.error('--rollout-workers must be positive and parallel rollout requires train mode')
    if args.max_train_batches is not None and args.max_train_batches < 1:
        parser.error('--max-train-batches must be positive')
    if args.mode == 'ga-snapshot' and args.snapshot_slot is None:
        parser.error('ga-snapshot requires --snapshot-slot')
    if args.mode != 'ga-snapshot' and (args.snapshot_slot is not None or args.static_initial_cache):
        parser.error('Snapshot options require ga-snapshot mode')
    target_mode = {'validate': args.for_mode or 'train', 'ga-snapshot': 'ga', 'joint-trial': 'train'}.get(args.mode, args.mode)
    if args.policy_checkpoint is not None and target_mode != 'evaluate':
        parser.error('--policy-checkpoint requires evaluate or validate --for-mode evaluate')
    validation = validate_configuration(args.project_root, args.config,
                                        target_mode,
                                        policy_checkpoint=args.policy_checkpoint)
    if args.mode == 'validate' or not validation.ready:
        report = validation.as_dict()
        if sys.stderr.isatty():
            label = '通过' if validation.ready else '未通过'
            print(f'[运行准入] {target_mode}：{label}，问题 {len(report["issues"])}，警告 {len(report["warnings"])}。',
                  file=sys.stderr)
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0 if validation.ready else 2
    if args.mode == 'ga-snapshot':
        started = perf_counter()
        try:
            result = run_registered_ga_snapshot(validation, args.snapshot_slot,
                                                static_initial_cache=args.static_initial_cache)
        except (OSError, ValueError, TypeError) as error:
            print(json.dumps({'status': 'blocked', 'reason': str(error)}, ensure_ascii=False, indent=2))
            return 2
        if args.diagnostics:
            solved = result['result']
            print(f'[任务卸载] 源秒 {result["source_time_s"]} | 任务 {len(solved.legal_sets.task_ids)}'
                  f' | 最优平均归一化时延 {solved.best_fitness} | 遗传代数 {solved.iterations}'
                  f' | 耗时 {perf_counter()-started:.2f} s', file=sys.stderr)
        print(json.dumps(json_value(result), ensure_ascii=False, indent=2, allow_nan=False))
        return 0 if result['result'].evaluation is not None else 1
    if args.rollout_workers > 1:
        for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
            os.environ[key] = '1'
        torch.set_num_threads(1)
    try:
        result = execute_system(validation, max_train_batches=args.max_train_batches,
                                resume_train_checkpoint=args.resume_train_checkpoint, joint_trial=args.mode == 'joint-trial',
                                auto_plot=bool(args.auto_plot), diagnostics=args.diagnostics, rollout_workers=args.rollout_workers,
                                command_line_arguments=argv)
    except (ValueError, OSError) as error:
        print(json.dumps({'status': 'blocked', 'reason': str(error)}, ensure_ascii=False, indent=2))
        return 2
    if args.mode != 'train':
        print(json.dumps(json_value(result), ensure_ascii=False, indent=2))
    elif result['status'] == 'interrupted':
        reason = ' '.join(result['reason'].splitlines()) or '见 diagnostics.jsonl'
        print_progress(f'[运行中断] {reason} | 结果目录 {result["output_directory"]}')
    return 0 if result['status'] in ('completed', 'paused') else 1


if __name__ == '__main__':
    raise SystemExit(main())
