"""模型2命令入口与静态 GA 诊断，默认只执行准入预检。"""
import argparse
import json
import os
import sys
from importlib import import_module
from pathlib import Path

import torch

from core.project_configuration import DEFAULT_PROJECT_CONFIG
from core.system_configuration import ConfigurationError, validate_configuration
from experiments.artifacts import experiment_version, json_value
from experiments.execution import execute_system, prepare_warm_start
from experiments.system import _validated_settings, snapshot_provenance
from optimization.offloading_ga import normalized_fitness_for_system, solve_task_offloading_ga
from optimization.offloading_inputs import ga_snapshot_identity, validate_current_tasks
from optimization.solve_snapshot import build_solve_snapshot
from simulation.cache_manager import CacheManager
from simulation.simulation_environment import Model2Environment, initial_runtime_nodes
from training.cache_lstm_mappo import hit_rates, task_weighted_delay_reward
from training.mappo_monitoring import print_progress


def solve_ga_snapshot(validation, slot, episode_id, previous_by_vehicle=None, *, snapshot_observer=None):
    """使用通过独立预检的配置求解用户提供的单个快照，不创建回合或启动训练。"""
    if validation.mode != 'ga':
        raise ConfigurationError('Standalone snapshot requires ga validation mode')
    return _solve_validated_ga_snapshot(_validated_settings(validation), slot, episode_id,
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
    archive = prepared.get('task_arrival_archive')
    dataset_id = prepared['documents']['system']['data']['dataset_id']
    if archive is not None:
        from preparation.prepare_task_arrivals import require_registered_snapshot
        require_registered_snapshot(archive, slot, episode_id, previous_by_vehicle)
        dataset_id = archive['manifest']['dataset_id']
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
    """只求解一个已登记稀疏快照；后续槽的静态初始缓存基准须显式选择。"""
    from preparation.prepare_task_arrivals import FrozenTaskSource

    if validation.mode != 'ga':
        raise ConfigurationError('Standalone snapshot requires ga validation mode')
    p = _validated_settings(validation)
    archive = p.get('task_arrival_archive')
    if archive is None:
        raise ConfigurationError('A validated frozen task arrival archive is required')
    manifest = archive['manifest']
    if not any(s['slot'] == selected_slot for s in manifest['ga_snapshot_slots']):
        raise ConfigurationError('Slot is outside the registered GA snapshot schedule')
    if selected_slot != 1 and not static_initial_cache:
        raise ConfigurationError('A later standalone slot requires --static-initial-cache for the fixed-cache experiment')
    split = manifest['source_split']
    with Model2Environment.from_project(p['root'], frozen_task_source=FrozenTaskSource(archive),
            observation_window_time_s=(split['start_time_s'], split['end_time_s']),
            urban_propagation=p['communication'].parameters.urban,
            **p['environment_kwargs']) as env:
        for _ in range(selected_slot):
            slot = env.step()
        snapshots = []
        result = _solve_validated_ga_snapshot(p, slot, manifest['episode_id'], snapshot_observer=snapshots.append)
    snapshot = snapshots[0]
    normalized_delay = normalized_fitness_for_system(result)
    expected_hit, actual_hit = hit_rates(snapshot.environment, communication=p['communication'])
    task_count = len(snapshot.environment.tasks)
    reward = task_weighted_delay_reward(normalized_delay, task_count, task_count)
    return {'status': result.status, 'dataset_id': manifest['dataset_id'], 'cache_basis': 'static_c0',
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
    'verify-a1': 'preparation.verify_a1',
    'prepare-informer-data': 'informer.prepare_informer_data',
    'train-informer': 'informer.informer_training',
    'plot-training-results': 'tools.plot_training_results',
    'generate-network': 'data.sumo.scenario_A_3x3.scripts.generate_network',
    'generate-a1-demand': 'data.sumo.scenario_A_3x3.traffic.A1_stable.scripts.generate_A1_demand',
    'generate-a1-10h': 'data.sumo.scenario_A_3x3.traffic.A1_10h.scripts.generate_A1_10h',
}
FROZEN_GENERATOR_SCRIPTS = {
    'generate-a1-demand': Path('data/sumo/scenario_A_3x3/traffic/A1_stable/scripts/generate_A1_demand.py'),
    'generate-a1-10h': Path('data/sumo/scenario_A_3x3/traffic/A1_10h/scripts/generate_A1_10h.py'),
}


def dispatch_offline_command(command, arguments):
    """分派离线工具；冻结来源生成器保留原脚本执行语义和字节身份。"""
    if command in FROZEN_GENERATOR_SCRIPTS:
        script = Path(__file__).resolve().parent / FROZEN_GENERATOR_SCRIPTS[command]
        previous_argv = sys.argv
        try:
            sys.argv = [str(script), *arguments]
            import_module(OFFLINE_COMMANDS[command]).main()
        except SystemExit as error:
            return error.code if isinstance(error.code, int) else (0 if error.code is None else 1)
        finally:
            sys.argv = previous_argv
        return 0
    return import_module(OFFLINE_COMMANDS[command]).main(arguments)


def main(argv=None):
    """唯一正式CLI；在线运行和离线准备工具均由此分派。"""
    argv = sys.argv[1:] if argv is None else list(argv)
    if argv and argv[0] in OFFLINE_COMMANDS:
        command, *tool_args = argv
        return dispatch_offline_command(command, tool_args)
    parser = argparse.ArgumentParser(
        description='Model 2 integrated system', formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            'Online experiments: train (fixed TRAIN batches), evaluate (independent final evaluation).\n'
            'Read-only admission: validate. Experiment diagnostics: ga-snapshot, joint-trial (no PPO).\n'
            'Offline preparation: prepare-run-inputs, prepare-task-arrivals, verify-a1,\n'
            '  prepare-informer-data, train-informer, generate-network, generate-a1-demand,\n'
            '  generate-a1-10h. Offline result analysis: plot-training-results.'))
    parser.add_argument('mode', nargs='?', choices=('validate', 'ga-snapshot', 'train', 'evaluate', 'joint-trial',
                                                     *OFFLINE_COMMANDS),
                        default='validate')
    parser.add_argument('--project-root', default=str(Path(__file__).resolve().parent))
    parser.add_argument('--config', help=f'The unique formal configuration: {DEFAULT_PROJECT_CONFIG}')
    parser.add_argument('--for-mode', choices=('ga', 'train', 'evaluate'))
    parser.add_argument('--snapshot-slot', type=int)
    parser.add_argument('--static-initial-cache', action='store_true')
    parser.add_argument('--max-train-batches', type=int)
    parser.add_argument('--train-episodes', type=int, default=None, metavar='N',
                        help='Use the first N frozen TRAIN episodes as the target')
    parser.add_argument('--policy-checkpoint', type=Path,
                        help='Final trained policy for independent evaluate or validate --for-mode evaluate')
    start = parser.add_mutually_exclusive_group()
    start.add_argument('--resume-train-checkpoint', type=Path)
    start.add_argument('--warm-start-checkpoint', type=Path,
                       help='Initialize a new run with saved Actor and Critic, fresh optimizers and zero progress')
    parser.add_argument('--auto-plot', action=argparse.BooleanOptionalAction,
                        help='Refresh MAPPO figures after each batch; final figures are always generated')
    parser.add_argument('--diagnostics', action='store_true',
                        help='Save full diagnostics during train or evaluate (default for joint-trial)')
    parser.add_argument('--rollout-workers', type=int, default=1,
                        help='Independent CPU processes collecting frozen MAPPO episodes')
    args = parser.parse_args(argv)
    if args.mode in OFFLINE_COMMANDS:
        parser.error(f'Place {args.mode} before its options')
    if args.for_mode is not None and args.mode != 'validate':
        parser.error('--for-mode requires validate mode')
    if args.mode != 'train' and (args.max_train_batches is not None or args.resume_train_checkpoint is not None):
        parser.error('Batch limits and checkpoint resume require train mode')
    if args.warm_start_checkpoint is not None and not (args.mode == 'train' or
            (args.mode == 'validate' and args.for_mode in (None, 'train'))):
        parser.error('--warm-start-checkpoint requires train or validate --for-mode train')
    if args.mode != 'train' and args.auto_plot is not None:
        parser.error('--auto-plot and --no-auto-plot require train mode')
    if args.diagnostics and args.mode not in ('train', 'evaluate', 'joint-trial'):
        parser.error('--diagnostics requires train, evaluate or joint-trial')
    if args.rollout_workers < 1 or (args.mode != 'train' and args.rollout_workers != 1):
        parser.error('--rollout-workers must be positive and parallel rollout requires train mode')
    if args.max_train_batches is not None and args.max_train_batches < 1:
        parser.error('--max-train-batches must be positive')
    if args.train_episodes is not None:
        if args.train_episodes < 1:
            parser.error('--train-episodes must be a positive integer')
        if args.mode != 'train' and not (args.mode == 'validate' and args.for_mode == 'train'):
            parser.error('--train-episodes requires train or validate --for-mode train')
    if args.mode == 'ga-snapshot' and args.snapshot_slot is None:
        parser.error('ga-snapshot requires --snapshot-slot')
    if args.mode != 'ga-snapshot' and (args.snapshot_slot is not None or args.static_initial_cache):
        parser.error('Snapshot options require ga-snapshot mode')
    target_mode = {'validate': args.for_mode or 'train', 'ga-snapshot': 'ga', 'joint-trial': 'train'}.get(args.mode, args.mode)
    if args.policy_checkpoint is not None and target_mode != 'evaluate':
        parser.error('--policy-checkpoint requires evaluate or validate --for-mode evaluate')
    validation = validate_configuration(args.project_root, args.config,
                                        target_mode, train_episodes=args.train_episodes,
                                        policy_checkpoint=args.policy_checkpoint)
    if args.mode == 'validate' or not validation.ready:
        report = validation.as_dict()
        if validation.ready and args.warm_start_checkpoint is not None:
            try:
                system = prepare_warm_start(validation, args.warm_start_checkpoint)
                report['warm_start_policy_fingerprint'] = system.networks.fingerprint()
            except (OSError, ValueError, RuntimeError, KeyError, TypeError) as error:
                validation.issues.append(str(error))
                report = validation.as_dict()
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0 if validation.ready else 2
    if args.mode == 'ga-snapshot':
        try:
            result = run_registered_ga_snapshot(validation, args.snapshot_slot,
                                                static_initial_cache=args.static_initial_cache)
        except (OSError, ValueError, TypeError) as error:
            print(json.dumps({'status': 'blocked', 'reason': str(error)}, ensure_ascii=False, indent=2))
            return 2
        print(json.dumps(json_value(result), ensure_ascii=False, indent=2, allow_nan=False))
        return 0 if result['result'].evaluation is not None else 1
    if args.rollout_workers > 1:
        for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
            os.environ[key] = '1'
        torch.set_num_threads(1)
    try:
        result = execute_system(validation, max_train_batches=args.max_train_batches,
                                warm_start_checkpoint=args.warm_start_checkpoint,
                                resume_train_checkpoint=args.resume_train_checkpoint, joint_trial=args.mode == 'joint-trial',
                                auto_plot=bool(args.auto_plot), diagnostics=args.diagnostics, rollout_workers=args.rollout_workers,
                                command_line_arguments=argv)
    except (ConfigurationError, OSError) as error:
        print(json.dumps({'status': 'blocked', 'reason': str(error)}, ensure_ascii=False, indent=2))
        return 2
    if args.mode != 'train':
        print(json.dumps(json_value(result), ensure_ascii=False, indent=2))
    elif result['status'] == 'interrupted':
        reason = ' '.join(result['reason'].splitlines()) or 'see diagnostics.jsonl'
        print_progress(f'[INTERRUPTED] {reason} | Run {result["output_directory"]}')
    return 0 if result['status'] in ('completed', 'paused') else 1


if __name__ == '__main__':
    raise SystemExit(main())
