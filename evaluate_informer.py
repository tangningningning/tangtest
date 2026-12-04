"""在冻结的独立评价时间窗复核正式 Informer，不训练或选择权重。"""
import argparse
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from informer_training import prepare_training, select_device
from informer_predictor import InformerPredictor, decoder_input, extract_histories
from prepare_run_inputs import load_inputs, verify_sources
from simulation_environment import A1TrajectoryReplay, ObservationWindowReplay, VehicleManager
from system_configuration import file_hash


def evaluate(root, config_path, device_name):
    inputs = load_inputs(root, config_path)
    prepared = prepare_training(root, config_path)
    informer = prepared['documents']['uav']['informer']
    weights = informer.get('weights_path') or str(Path(informer['training']['output_directory'])/'informer_best.pt')
    path = (inputs['root']/weights).resolve()
    digest = file_hash(path)
    predictor = InformerPredictor(prepared['architecture'], path, prepared['statistics_path'], informer['scene_id'])
    predictor.load()
    device = select_device(device_name)
    predictor.model.to(device)
    if device.type == 'cpu':
        torch.set_num_threads(1)
    meta = inputs['metadata']
    splits = [s for s in inputs['splits'].values() if s['role'] == 'evaluate']
    seen = set(predictor.metadata['training_split_ids']) | set(predictor.metadata['development_split_ids'])
    if not splits or seen & {s['id'] for s in splits}:
        raise ValueError('Independent frozen evaluation split is required')

    output = []
    for split in splits:
        source = A1TrajectoryReplay(inputs['trajectory'], inputs['vehicle_count'],
            start_time_s=meta['observation_time_start_s'], end_time_s=meta['observation_time_end_s'],
            step_length_s=1, observation_timestamp_count=meta['observation_timestamp_count'])
        try:
            window = ObservationWindowReplay(source, split['start_time_s'], split['end_time_s'])
            slots = [window.read_slot(t) for t in range(1, window.num_slots+1)]
        finally:
            source.close()

        # 标签位置仅在预测完成后用于评分，从不放入输入历史。
        positions = [{v.vehicle_id:v.position_xy_m for v in rows} for _,rows in slots]
        manager = VehicleManager()
        count = dict(active=0, insufficient_history=0, eligible=0, prediction_failures=0,
                     valid_predictions=0, incomplete_future_labels=0, scored=0)
        unique = {k:set() for k in ('active','insufficient_history','eligible','prediction_failed','valid')}
        squared_euclidean = np.zeros(8, dtype=np.float64)
        displacement = np.zeros(8, dtype=np.float64)
        for i, (source_time, rows) in enumerate(slots[:-8]):
            t = i+1
            vehicles, _, _, histories, _ = manager.update(t, float(source_time), rows)
            slot = SimpleNamespace(slot=t, source_time_s=source_time, active_vehicle_ids=tuple(vehicles),
                                   vehicles=vehicles, position_history_by_vehicle=histories)
            ids, history = extract_histories(slot)
            missing = set(vehicles)-set(ids)
            unique['active'].update(vehicles)
            unique['insufficient_history'].update(missing)
            unique['eligible'].update(ids)
            count['active'] += len(vehicles)
            count['insufficient_history'] += len(missing)
            count['eligible'] += len(ids)
            if not ids:
                continue
            normalized = predictor.transform.normalize(history)
            decoder = decoder_input(normalized)
            with torch.random.fork_rng(devices=[torch.cuda.current_device()] if device.type=='cuda' else []), torch.inference_mode():
                torch.manual_seed(prepared['seed'])
                y = predictor.model(torch.as_tensor(normalized,device=device),torch.as_tensor(decoder,device=device))
                y = predictor.transform.inverse(y.cpu().numpy())
            if y.shape != (len(ids),8,2):
                raise ValueError('Invalid Informer evaluation output shape')
            for vehicle, prediction in zip(ids,y):
                if not np.isfinite(prediction).all():
                    count['prediction_failures'] += 1
                    unique['prediction_failed'].add(vehicle)
                    continue
                count['valid_predictions'] += 1
                unique['valid'].add(vehicle)
                truth = [positions[i+step].get(vehicle) for step in range(1,9)]
                if any(xy is None for xy in truth):
                    count['incomplete_future_labels'] += 1
                    continue
                errors = np.linalg.norm(prediction-np.asarray(truth,dtype=np.float64),axis=1)
                displacement += errors
                squared_euclidean += errors*errors
                count['scored'] += 1
        if not count['scored']:
            raise ValueError('No complete eight-step evaluation labels')
        output.append(dict(split_id=split['id'],source_time_s=[split['start_time_s'],split['end_time_s']],
            prediction_origin_slots=len(slots)-8, vehicle_slot_counts=count,
            unique_vehicle_counts={k:len(v) for k,v in unique.items()},
            valid_prediction_share=count['valid_predictions']/count['active'],
            prediction_failure_share_among_eligible=count['prediction_failures']/count['eligible'],
            ade_8_m=float(displacement.mean()/count['scored']), fde_8_m=float(displacement[-1]/count['scored']),
            mean_displacement_by_step_m=(displacement/count['scored']).tolist(),
            rmse_displacement_by_step_m=np.sqrt(squared_euclidean/count['scored']).tolist()))
    verify_sources(inputs)
    if digest != file_hash(path) or file_hash(prepared['statistics_path']) != predictor.metadata['statistics_file_sha256']:
        raise ValueError('Prediction inputs changed during evaluation')
    return dict(schema_version=1,status='frozen_holdout_evaluated',device=str(device),
        torch_version=str(torch.__version__),configuration_sha256=file_hash(inputs['root']/config_path),
        checkpoint_sha256=digest, statistics_sha256=predictor.metadata['statistics_file_sha256'],
        split_manifest_sha256=file_hash(inputs['manifest_path']),splits=output)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', choices=('cpu','cuda'),default='cuda')
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    result=evaluate(Path(__file__).resolve().parent,'config/project_config.json',args.device)
    payload=json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+'\n'
    if args.output is not None:
        with args.output.open('x',encoding='utf-8',newline='\n') as stream:
            stream.write(payload)
    print(payload,end='')
