"""只从登记开发批次采集 RSU 逐节点逐秒逐服务诊断量。"""
import argparse
import gzip
import io
import json
from pathlib import Path

from prepare_run_inputs import load_inputs, verify_sources
from prepare_task_arrivals import validate_arrival_archive, FrozenTaskSource
from simulation_environment import Model2Environment
from system_configuration import file_hash
from task_generation import TASK_TYPES


def collect(root, output):
    inputs=load_inputs(root,'config/project_config.json')
    docs=inputs['docs']
    topology=inputs['kwargs']['topology']
    archive,source_hashes=validate_arrival_archive(inputs['root'],docs['experiment']['task_arrivals'],
        inputs['manifest'],inputs['manifest_path'],docs['baseline'],topology)
    manifest=archive['manifest']
    split=manifest['source_split']
    if split['role']!='development':
        raise ValueError('RSU diagnostic requires the registered frozen development split')
    rsus=[node.node_id for node in topology.rsus]
    totals={node:[0,0,0,0] for node in rsus}
    task_count=0
    metadata=output.with_name(output.name.removesuffix('.jsonl.gz')+'.manifest.json')
    if metadata.exists():
        raise FileExistsError(metadata)
    with output.open('xb') as file:
        try:
            with gzip.GzipFile(filename='',fileobj=file,mode='wb',mtime=0) as packed, \
                    io.TextIOWrapper(packed,encoding='utf-8',newline='\n') as stream, \
                    Model2Environment.from_project(inputs['root'],frozen_task_source=FrozenTaskSource(archive),
                        observation_window_time_s=(split['start_time_s'],split['end_time_s']),**inputs['kwargs']) as env:
                for _ in range(env.num_slots):
                    state=env.step()
                    if state.coordinate_anomalies:
                        raise ValueError(f'Invalid current vehicle coordinates: {state.slot}')
                    metrics={node:[[0,0,0,0] for _ in TASK_TYPES] for node in rsus}
                    task_count+=len(state.tasks)
                    for task in state.tasks:
                        coverage=state.reachability_by_vehicle[task.vehicle_id].within_coverage
                        for node in rsus:
                            if not coverage[node]:
                                continue
                            row=metrics[node][task.service_type-1]
                            row[0]+=1
                            row[1]+=task.data_bits
                            row[2]+=task.cpu_cycles
                            row[3]+=state.cache_state[node].service_instances[task.service_type]
                    for node,matrix in metrics.items():
                        for row in matrix:
                            for i,val in enumerate(row):
                                totals[node][i]+=val
                    stream.write(json.dumps(dict(slot=state.slot,source_time_s=state.source_time_s,
                        active=len(state.active_vehicle_ids),rsu=metrics),ensure_ascii=False,separators=(',', ':'))+'\n')
                slots=env.num_slots
            if task_count!=manifest['task_count']:
                raise ValueError('RSU diagnostic source task count mismatch')
            verify_sources(inputs)
            if any(file_hash(path)!=value for path,value in source_hashes.items()):
                raise ValueError('Frozen task source changed while collecting RSU reports')
        except BaseException:
            file.close()
            output.unlink()
            raise
    result=dict(schema_version=1,status='rsu_only_development_diagnostic',eligible_for_mappo_training=False,
        uav_status='pending_approved_3d_geometry',dataset_id=manifest['dataset_id'],split_id=split['id'],
        episode_id=manifest['episode_id'],scope='fixed_initial_cache_actual_rsu_coverage',slots=slots,
        input_tasks=task_count,service_ids=list(TASK_TYPES),node_ids=rsus,
        field_order=['reachable_requests','input_bit','cpu_cycle','reachable_and_cached_requests'],
        reachability_rule='reachable_requests > 0 gives per-service node availability at that slot',
        source_files_sha256={p.name:h for p,h in source_hashes.items()},
        configuration_sha256=file_hash(inputs['root']/'config/project_config.json'),
        topology_id=topology.topology_id,records=output.name,records_sha256=file_hash(output),
        records_bytes=output.stat().st_size,totals_by_node=totals)
    with metadata.open('x',encoding='utf-8',newline='\n') as stream:
        json.dump(result,stream,ensure_ascii=False,indent=2,allow_nan=False)
        stream.write('\n')
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if not args.output.name.endswith('.jsonl.gz'):
        parser.error('Output extension must be .jsonl.gz')
    project=Path(__file__).resolve().parent
    if not args.output.resolve().is_relative_to(project/'results'):
        parser.error('Output must be inside the project results directory')
    print(json.dumps(collect(project,args.output),ensure_ascii=False,indent=2))
