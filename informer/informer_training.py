"""复用项目Informer的训练、开发验证和制品导出；默认只检查，不启动训练。"""
from dataclasses import dataclass, asdict
from pathlib import Path
import argparse
import json
import math
import random
import tempfile

import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader

from informer.informer_predictor import (InformerParameters, InformerXY, InformerPredictor,
                                PredictionUnavailable, load_training_arrays, XYStatistics,
                                decoder_input, state_fingerprint, verified_checkpoint,
                                FORMAL_INFORMER_CHECKPOINT)
from informer.prepare_informer_data import sha256
from core.project_configuration import DEFAULT_PROJECT_CONFIG
from core.system_configuration import load_configuration, resolved_path


@dataclass(frozen=True)
class TrainingParameters:
    """用户指定的可配置起始方案，不代表已调优的最优参数。"""
    learning_rate: float
    batch_size: int
    max_epochs: int
    patience: int

    def __post_init__(self):
        if isinstance(self.learning_rate, bool) or not isinstance(self.learning_rate, (int, float)) or not math.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError('A positive explicit learning rate is required')
        for name in ('batch_size', 'max_epochs', 'patience'):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f'{name} must be an explicit positive integer')


class TrajectoryDataset(Dataset):
    """复用现有NPZ读取器；原始米制数组保持不变，每个取样只标准化一次。"""
    def __init__(self, path, split, transform):
        self.history, self.future = load_training_arrays(path)
        self.transform = transform
        with np.load(path, allow_pickle=False) as source:
            self.anchor_times = source['history_end_source_time_s'].copy()
            self.vehicle_ids = source['vehicle_ids'].copy()
        if not len(self.history) or len(self.anchor_times) != len(self.history) or len(self.vehicle_ids) != len(self.history):
            raise ValueError('Dataset rows/anchor times/vehicle IDs disagree')
        if not np.issubdtype(self.anchor_times.dtype, np.integer) or not (self.anchor_times-31 >= split['start_time_s']).all() or not (self.anchor_times+8 <= split['end_time_s']).all():
            raise ValueError('Supervised history/target crosses the declared split boundary')

    def __len__(self):
        return len(self.history)

    def __getitem__(self, index):
        history = self.transform.normalize(self.history[index])
        target = self.transform.normalize(self.future[index])
        return {'history': torch.from_numpy(history),
                'decoder': torch.from_numpy(decoder_input(history)),
                'target': torch.from_numpy(target), 'sample_index': index}


def prepare_training(root, config_path=DEFAULT_PROJECT_CONFIG):
    """只选train/development制品，核对已冻结统计、指纹和32/16/8/1秒接口。"""
    root, documents, paths = load_configuration(root, config_path)
    system, uav = documents['system'], documents['uav']
    informer = uav['informer']
    required = {'history_length': 32, 'decoder_label_length': 16, 'prediction_length': 8,
                'sample_interval_s': 1, 'variables': ['x', 'y'], 'coordinate_frame': 'model2_xy_m'}
    if any(informer.get(k) != v for k, v in required.items()):
        raise ValueError('The existing Model 2 Informer interface must remain 32/16/8/1s/XY')
    architecture = InformerParameters(**informer['architecture'])
    parameters = TrainingParameters(**{k: informer['training'][k] for k in ('learning_rate', 'batch_size', 'max_epochs', 'patience')})
    manifest_path = resolved_path(root, system['data']['split_manifest_path'])
    manifest = json.loads(manifest_path.read_text(encoding='utf-8-sig'))
    statistics_path = resolved_path(root, informer['training_statistics_path'])
    statistics = json.loads(statistics_path.read_text(encoding='utf-8-sig'))
    preparation = manifest['informer_preparation']
    if preparation['status'] != 'raw_supervised_arrays_and_frozen_XY_statistics_only':
        raise ValueError('Training expects raw metre-coordinate artifacts, not normalized arrays')
    if sha256(statistics_path) != preparation['statistics_sha256']:
        raise ValueError('Frozen statistics fingerprint changed')
    if system['data']['dataset_id'] != manifest['dataset_id'] or statistics['dataset_id'] != manifest['dataset_id']:
        raise ValueError('Dataset identity mismatch')
    fixed_stats = {'scene_id': informer['scene_id'], 'coordinate_frame': 'model2_xy_m',
                   'history_length': 32, 'label_length': 16, 'prediction_length': 8, 'sample_interval_s': 1}
    if any(statistics.get(k) != v for k, v in fixed_stats.items()):
        raise ValueError('Statistics and inference scene/coordinate/time interfaces disagree')
    if statistics['training_statistics_id'] != preparation['training_statistics_id'] or statistics['source_files_sha256'] != manifest['source_files_sha256']:
        raise ValueError('Statistics provenance mismatch')
    if statistics['training_split_ids'] != system['data']['informer_training_split_ids']:
        raise ValueError('Statistics must come from the declared training splits only')
    splits = {s['id']: s for s in manifest['splits']}
    arrays = {}
    for role in ('train', 'development'):
        candidates = [a for a in preparation['arrays'] if a['role'] == role]
        if len(candidates) != 1:
            raise ValueError(f'Need exactly one existing {role} artifact')
        item = candidates[0]
        split = splits[item['split_id']]
        if split['role'] != role:
            raise ValueError('Training/development role mismatch')
        path = resolved_path(root, item['path'])
        if sha256(path) != item['sha256']:
            raise ValueError(f'Prepared {role} data fingerprint changed')
        arrays[role] = {'path': path, 'item': item, 'split': split}
    if [arrays['train']['split']['id']] != statistics['training_split_ids']:
        raise ValueError('Training arrays differ from the statistics training split')
    if resolved_path(root, informer['offline_training_arrays_path']).resolve() != arrays['train']['path'].resolve():
        raise ValueError('Configured training arrays must point to the existing training artifact')
    a, b = arrays['train']['split'], arrays['development']['split']
    if max(a['start_time_s'], b['start_time_s']) <= min(a['end_time_s'], b['end_time_s']):
        raise ValueError('Training and development windows overlap')
    return {'root': root, 'config_paths': paths, 'documents': documents, 'manifest': manifest,
            'manifest_path': manifest_path, 'statistics': statistics, 'statistics_path': statistics_path,
            'transform': XYStatistics(statistics), 'architecture': architecture, 'parameters': parameters,
            'arrays': arrays, 'seed': architecture.sampling_seed}


def make_loaders(prepared):
    """只创建训练与开发DataLoader，开发不打乱，末尾不足批次仍参与均值。"""
    datasets = {role: TrajectoryDataset(item['path'], item['split'], prepared['transform'])
                for role, item in prepared['arrays'].items()}
    for role, dataset in datasets.items():
        if len(dataset) != prepared['arrays'][role]['item']['sample_count']:
            raise ValueError('Declared and actual dataset sizes disagree')
    generator = torch.Generator().manual_seed(prepared['seed'])
    train = DataLoader(datasets['train'], batch_size=prepared['parameters'].batch_size,
                       shuffle=True, generator=generator, num_workers=0, drop_last=False)
    development = DataLoader(datasets['development'], batch_size=prepared['parameters'].batch_size,
                             shuffle=False, num_workers=0, drop_last=False)
    return datasets, train, development


def select_device(name):
    """设备必须明确选择，不把不可用GPU静默替换为其他执行方案。"""
    device = torch.device(name)
    if device.type not in ('cpu', 'cuda') or (device.type == 'cuda' and not torch.cuda.is_available()):
        raise ValueError('Requested CPU/CUDA device is unavailable')
    return device


def seed_training(seed):
    """显式执行时设置种子，模块导入不改变任何随机流。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def finite(value, name):
    """发现非有限损失、输出或梯度立即拒绝，不跳过坏样本继续训练。"""
    if not torch.isfinite(value).all().item():
        raise ValueError(f'Nonfinite {name}')


def evaluation_forward(model, batch, device, seed):
    """与现有推理一样固定ProbSparse抽样，不消耗训练随机流。"""
    devices = [] if device.type == 'cpu' else [device.index if device.index is not None else torch.cuda.current_device()]
    with torch.random.fork_rng(devices=devices), torch.no_grad():
        torch.manual_seed(seed)
        prediction = model(batch['history'].to(device), batch['decoder'].to(device))
    if prediction.shape != batch['target'].shape:
        raise ValueError('Prediction and target shapes must match without broadcasting')
    finite(prediction, 'evaluation output')
    return prediction


def save_checkpoint(path, model, prepared, *, trained, best_loss, best_epoch, completed_epochs,
                    optimizer_steps, scope):
    """仅完整训练/开发流程可标记trained；临时单批次制品明确为false。"""
    if not math.isfinite(best_loss) or (trained and (scope != 'formal_complete_epochs'
        or completed_epochs < 1 or optimizer_steps < 1 or not 1 <= best_epoch <= completed_epochs)):
        raise ValueError('Only completed full epochs may produce a trained artifact')
    path = Path(path)
    state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
    fingerprint = state_fingerprint(state)
    metadata = {'model_family': 'informer_xy_v1', 'trained': bool(trained),
        'artifact_scope': scope, 'architecture': asdict(prepared['architecture']),
        'dataset_id': prepared['manifest']['dataset_id'],
        'sample_selection_review': prepared['documents']['uav']['informer']['training'].get('sample_selection_review'),
        'scene_id': prepared['statistics']['scene_id'], 'coordinate_frame': 'model2_xy_m',
        'training_split_ids': prepared['statistics']['training_split_ids'],
        'development_split_ids': [prepared['arrays']['development']['split']['id']],
        'training_statistics_id': prepared['statistics']['training_statistics_id'],
        'history_length': 32, 'label_length': 16, 'decoder_input_length': 24,
        'prediction_length': 8, 'sample_interval_s': 1,
        'random_seed': prepared['seed'], 'training_parameters': asdict(prepared['parameters']),
        'loss': 'MSE in frozen training-normalized XY space', 'optimizer': 'Adam',
        'best_development_loss': float(best_loss), 'best_epoch': best_epoch,
        'completed_epochs': completed_epochs, 'optimizer_steps': optimizer_steps,
        'weights_fingerprint': {'algorithm': 'sha256_canonical_state_dict_v1', 'value': fingerprint},
        'checkpoint_file_fingerprint_sidecar': path.name+'.sha256.json',
        'dataset_artifacts': {r: {'path': str(v['path']), 'sha256': v['item']['sha256']}
                              for r, v in prepared['arrays'].items()},
        'statistics_file_sha256': sha256(prepared['statistics_path']), 'torch_version': str(torch.__version__)}
    torch.save({'metadata': metadata, 'state_dict': state}, path)
    sidecar = {'checkpoint_file_sha256': sha256(path), 'state_dict_sha256': fingerprint,
               'trained': bool(trained), 'artifact_scope': scope}
    Path(str(path)+'.sha256.json').write_text(json.dumps(sidecar, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    return metadata


def read_checkpoint(path, architecture):
    """核对文件和张量指纹后严格加载；此函数不提升trained状态。"""
    value = verified_checkpoint(path)
    metadata = value['metadata']
    if metadata['architecture'] != asdict(architecture):
        raise ValueError('Checkpoint architecture mismatch')
    model = InformerXY(architecture)
    model.load_state_dict(value['state_dict'], strict=True)
    return model, metadata


class EarlyStopping:
    """仅开发集严格改善才刷新最优值；连续patience轮未改善则停止。"""
    def __init__(self, patience):
        self.patience = patience
        self.best_loss = math.inf
        self.best_epoch = 0
        self.bad_epochs = 0

    def observe(self, loss, epoch):
        if not math.isfinite(loss):
            raise ValueError('Nonfinite development loss')
        improved = loss < self.best_loss
        if improved:
            self.best_loss, self.best_epoch, self.bad_epochs = loss, epoch, 0
        else:
            self.bad_epochs += 1
        return improved, self.bad_epochs >= self.patience


def formal_training_issues(prepared, output_directory):
    """核对研究者批准的样本方案和正式训练的独立发布目录。"""
    issues = []
    review = prepared['documents']['uav']['informer']['training'].get('sample_selection_review')
    if (not isinstance(review, dict) or review.get('decision') != 'accept_current_complete_future_labels'
        or review.get('dataset_id') != prepared['manifest']['dataset_id']
        or review.get('training_arrays_sha256') != prepared['arrays']['train']['item']['sha256']
        or review.get('development_arrays_sha256') != prepared['arrays']['development']['item']['sha256']
        or review.get('exit_sample_policy') != 'complete_future_labels_only'
        or review.get('training_statistics_id') != prepared['statistics']['training_statistics_id']
        or not isinstance(review.get('decision_reference'), str) or not review['decision_reference'].strip()):
        issues.append('Sample-selection mismatch requires an explicit user decision bound to this dataset/statistics; review is pending')
    if output_directory is None:
        issues.append('An explicit new formal training output directory is required')
    else:
        path = resolved_path(prepared['root'], str(output_directory)).resolve()
        protected = [prepared['root']/name for name in ('data', 'config', 'cankao', 'reports')]
        if path == prepared['root'] or any(path.is_relative_to(p) for p in protected) or path.exists():
            issues.append('Formal output must be a new directory outside protected input/report directories')
    return issues


def evaluate_development(model, loader, device, seed):
    """完整开发集逐元素等权MSE，不按大小不同的批次再做简单平均。"""
    model.eval()
    total, elements = 0., 0
    criterion = nn.MSELoss(reduction='sum')
    for batch in loader:
        prediction = evaluation_forward(model, batch, device, seed)
        loss = criterion(prediction, batch['target'].to(device))
        finite(loss, 'development loss')
        total += float(loss.item())
        elements += batch['target'].numel()
    if elements == 0:
        raise ValueError('Empty development loader')
    return total/elements


def train(prepared, output_directory, device_name):
    """显式完整训练入口，本次任务不调用；不接受临时或部分开发集冒充完整训练。"""
    issues = formal_training_issues(prepared, output_directory)
    if issues:
        raise ValueError('; '.join(issues))
    device = select_device(device_name)
    seed_training(prepared['seed'])
    datasets, train_loader, development_loader = make_loaders(prepared)
    model = InformerXY(prepared['architecture']).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=prepared['parameters'].learning_rate)
    criterion = nn.MSELoss()
    stopping = EarlyStopping(prepared['parameters'].patience)
    output = resolved_path(prepared['root'], str(output_directory)).resolve()
    output.mkdir(parents=True, exist_ok=False)
    pending = output/'best_pending.pt'
    final_path = None
    steps, completed_epochs = 0, 0
    status = {'status': 'initializing', 'trained_artifact_published': False}
    try:
        with (output/'training_log.jsonl').open('x', encoding='utf-8') as log:
            for epoch in range(1, prepared['parameters'].max_epochs+1):
                model.train()
                total, elements = 0., 0
                for batch in train_loader:
                    optimizer.zero_grad(set_to_none=True)
                    prediction = model(batch['history'].to(device), batch['decoder'].to(device))
                    if prediction.shape != batch['target'].shape:
                        raise ValueError('Training prediction/target shape mismatch')
                    finite(prediction, 'training output')
                    loss = criterion(prediction, batch['target'].to(device))
                    finite(loss, 'training loss')
                    loss.backward()
                    for parameter in model.parameters():
                        if parameter.grad is not None:
                            finite(parameter.grad, 'training gradient')
                    optimizer.step()
                    for parameter in model.parameters():
                        finite(parameter, 'updated parameter')
                    steps += 1
                    total += float(loss.item())*batch['target'].numel()
                    elements += batch['target'].numel()
                development_loss = evaluate_development(model, development_loader, device, prepared['seed'])
                completed_epochs = epoch
                improved, stop = stopping.observe(development_loss, epoch)
                if improved:
                    save_checkpoint(pending, model, prepared, trained=False,
                        best_loss=development_loss, best_epoch=epoch, completed_epochs=epoch,
                        optimizer_steps=steps, scope='training_pending')
                row = {'epoch': epoch, 'training_loss': total/elements,
                       'development_loss': development_loss, 'best_development_loss': stopping.best_loss,
                       'best_epoch': stopping.best_epoch, 'bad_epochs': stopping.bad_epochs,
                       'optimizer_steps': steps, 'device': str(device)}
                log.write(json.dumps(row, ensure_ascii=False, allow_nan=False)+'\n')
                log.flush()
                if stop:
                    break
        best_model, pending_metadata = read_checkpoint(pending, prepared['architecture'])
        if pending_metadata['trained'] or completed_epochs < 1:
            raise ValueError('Invalid provisional training artifact')
        final_path = output/FORMAL_INFORMER_CHECKPOINT
        save_checkpoint(final_path, best_model, prepared, trained=True,
            best_loss=stopping.best_loss, best_epoch=stopping.best_epoch, completed_epochs=completed_epochs,
            optimizer_steps=steps, scope='formal_complete_epochs')
        verified_checkpoint(final_path)
        status = {'status': 'early_stopped' if stopping.bad_epochs >= stopping.patience else 'completed',
                  'completed_epochs': completed_epochs, 'best_epoch': stopping.best_epoch,
                  'best_development_loss': stopping.best_loss, 'optimizer_steps': steps,
                  'training_samples': len(datasets['train']), 'development_samples': len(datasets['development']),
                  'artifact_path': str(final_path), 'trained_artifact_published': True}
        pending.unlink()
        Path(str(pending)+'.sha256.json').unlink()
        return status
    except BaseException as error:
        if final_path is not None:
            final_path.unlink(missing_ok=True)
            Path(str(final_path)+'.sha256.json').unlink(missing_ok=True)
        status = {'status': 'interrupted', 'completed_epochs': completed_epochs,
                  'optimizer_steps': steps, 'reason': str(error), 'trained_artifact_published': False}
        raise
    finally:
        (output/'status.json').write_text(json.dumps(status, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')


def smoke_check(prepared, device_name='cpu'):
    """严格只做一个训练批次的一次Adam更新、一个开发批次及临时保存重载。"""
    device = select_device(device_name)
    seed_training(prepared['seed'])
    datasets, train_loader, development_loader = make_loaders(prepared)
    train_batch = next(iter(train_loader))
    development_batch = next(iter(development_loader))
    transform = prepared['transform']
    inverse_errors = {}
    for role, batch in (('train', train_batch), ('development', development_batch)):
        indices = batch['sample_index'].numpy()
        raw_history, raw_future = datasets[role].history[indices], datasets[role].future[indices]
        expected = (raw_history-transform.mean)/transform.scale
        expected_decoder = np.concatenate((expected[:, -16:], np.zeros((len(indices), 8, 2), np.float32)), axis=1)
        if not np.array_equal(expected, batch['history'].numpy()) or not np.array_equal(expected_decoder, batch['decoder'].numpy()):
            raise ValueError('Training preprocessing differs from current InformerPredictor')
        if not np.array_equal((raw_future-transform.mean)/transform.scale, batch['target'].numpy()):
            raise ValueError('Targets are not normalized exactly once using frozen training statistics')
        if not torch.equal(batch['decoder'][:, :16], batch['history'][:, -16:]) or torch.count_nonzero(batch['decoder'][:, 16:]).item():
            raise ValueError('Future supervision leaked into decoder inputs')
        inverse_errors[role] = float(max(np.abs(transform.inverse(batch['history'].numpy())-raw_history).max(),
                                         np.abs(transform.inverse(batch['target'].numpy())-raw_future).max()))
        if inverse_errors[role] > 1e-4:
            raise ValueError('Normalization round trip exceeds float32 tolerance')
    model = InformerXY(prepared['architecture']).to(device)
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=prepared['parameters'].learning_rate)
    original_parameter = next(model.parameters()).detach().clone()
    prediction = model(train_batch['history'].to(device), train_batch['decoder'].to(device))
    if prediction.shape != train_batch['target'].shape:
        raise ValueError('Smoke prediction/target shape mismatch')
    loss = nn.MSELoss()(prediction, train_batch['target'].to(device))
    finite(prediction, 'smoke training output')
    finite(loss, 'smoke training loss')
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    gradient_square_sum, gradient_tensors = 0., 0
    for parameter in model.parameters():
        if parameter.grad is not None:
            finite(parameter.grad, 'smoke gradient')
            gradient_square_sum += float(parameter.grad.detach().double().square().sum().item())
            gradient_tensors += 1
    if not gradient_tensors or gradient_square_sum <= 0:
        raise ValueError('No finite nonzero training gradient')
    optimizer.step()
    if torch.equal(original_parameter, next(model.parameters()).detach()):
        raise ValueError('Temporary Adam step did not change the checked parameter')
    for parameter in model.parameters():
        finite(parameter, 'smoke updated parameter')
    model.eval()
    reference = evaluation_forward(model, development_batch, device, prepared['seed']).cpu()
    development_loss = nn.MSELoss()(reference, development_batch['target'])
    finite(development_loss, 'smoke development loss')
    prefix = 'adaptive_cache_mec_informer_smoke_'
    with tempfile.TemporaryDirectory(prefix=prefix) as directory:
        temporary = Path(directory).resolve()
        if temporary.parent != Path(tempfile.gettempdir()).resolve() or not temporary.name.startswith(prefix):
            raise ValueError('Unexpected temporary model directory')
        path = temporary/'smoke_only.pt'
        metadata = save_checkpoint(path, model, prepared, trained=False,
            best_loss=float(development_loss.item()), best_epoch=0, completed_epochs=0,
            optimizer_steps=1, scope='smoke_only_single_batch')
        reloaded, loaded_metadata = read_checkpoint(path, prepared['architecture'])
        reloaded.to(device).eval()
        repeated = evaluation_forward(reloaded, development_batch, device, prepared['seed']).cpu()
        difference = float((reference-repeated).abs().max().item())
        if not torch.equal(reference, repeated):
            raise ValueError('Reloaded model does not reproduce fixed-seed inference output')
        denied = False
        try:
            InformerPredictor(prepared['architecture'], path, prepared['statistics_path'],
                              prepared['statistics']['scene_id']).load()
        except PredictionUnavailable:
            denied = True
        if not denied or metadata['trained'] or loaded_metadata['trained']:
            raise ValueError('Temporary smoke weights were accepted as a formal predictor')
        state_hash = metadata['weights_fingerprint']['value']
        file_hash = sha256(path)
    if temporary.exists():
        raise ValueError('Temporary smoke artifacts were not removed')
    stop = EarlyStopping(prepared['parameters'].patience)
    stop.observe(1., 1)
    for epoch in range(2, prepared['parameters'].patience+2):
        _, stopped = stop.observe(1., epoch)
    if not stopped or stop.best_epoch != 1:
        raise ValueError('Early-stopping patience check failed')
    return {'scope': 'one_training_batch_one_optimizer_step_one_development_batch_only',
        'architecture': asdict(prepared['architecture']), 'training_parameters': asdict(prepared['parameters']),
        'seed': prepared['seed'], 'device': str(device),
        'training_batch_shapes': {k: list(train_batch[k].shape) for k in ('history', 'decoder', 'target')},
        'development_batch_shapes': {k: list(development_batch[k].shape) for k in ('history', 'decoder', 'target')},
        'training_loss': float(loss.item()), 'development_batch_loss': float(development_loss.item()),
        'gradient_tensor_count': gradient_tensors, 'gradient_l2_norm': math.sqrt(gradient_square_sum),
        'normalization_inverse_max_error_m': inverse_errors, 'inference_reload_max_difference': difference,
        'smoke_weight_fingerprint': state_hash, 'temporary_checkpoint_file_sha256': file_hash,
        'temporary_trained_flag': False, 'existing_formal_predictor_rejected_temporary_weights': denied,
        'temporary_directory_removed': True, 'full_epochs_executed': 0,
        'formal_weights_generated': False, 'early_stopping_check': 'strict improvement/patience passed'}


def main(argv=None):
    """默认只检查；smoke与train必须显式选择，bias仅作独立只读统计。"""
    parser = argparse.ArgumentParser(description='Existing Model 2 Informer training executor')
    parser.add_argument('mode', nargs='?', default='validate', choices=('validate', 'smoke', 'train', 'bias'))
    parser.add_argument('--project-root', default=str(Path(__file__).resolve().parents[1]))
    parser.add_argument('--config', default=DEFAULT_PROJECT_CONFIG)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--output-dir')
    args = parser.parse_args(argv)
    try:
        if args.mode == 'bias':
            from informer.informer_sample_bias import analyze_sample_selection
            root, documents, _ = load_configuration(args.project_root, args.config)
            result = analyze_sample_selection(root, documents['system']['data']['split_manifest_path'])
        else:
            prepared = prepare_training(args.project_root, args.config)
            if args.mode == 'smoke':
                result = smoke_check(prepared, args.device)
            else:
                output = args.output_dir or prepared['documents']['uav']['informer']['training'].get('output_directory')
                if args.mode == 'train':
                    result = train(prepared, output, args.device)
                else:
                    issues = formal_training_issues(prepared, output)
                    result = {'training_executor_code_ready': True, 'raw_data_and_statistics_verified': True,
                              'architecture': asdict(prepared['architecture']),
                              'training_parameters': asdict(prepared['parameters']), 'random_seed': prepared['seed'],
                              'formal_training_ready': not issues, 'issues': issues, 'training_started': False}
        print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
        return 2 if args.mode == 'validate' and not result['formal_training_ready'] else 0
    except (ValueError, OSError, KeyError, TypeError, RuntimeError) as error:
        print(json.dumps({'status': 'blocked_or_failed', 'reason': str(error)}, ensure_ascii=False, indent=2))
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
