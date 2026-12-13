"""使用冻结 Grid3 数据训练、验证及独立测试 XY Informer。"""
from dataclasses import asdict, dataclass
from pathlib import Path
import argparse
import json
import math
import random
import sys
from tempfile import TemporaryDirectory
from zipfile import BadZipFile

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from informer.informer_predictor import (
    FORMAL_INFORMER_CHECKPOINT, InformerParameters, InformerPredictor,
    InformerXY, PredictionUnavailable, XYStatistics, decoder_input,
    state_fingerprint, verified_checkpoint,
)
from informer.prepare_informer_data import ROLES, read_arrays, sha256, verify_preparation
from preparation.prepare_task_arrivals import grid3_inputs
from core.project_configuration import DEFAULT_PROJECT_CONFIG, load_configuration, resolved_path


@dataclass(frozen=True)
class TrainingParameters:
    learning_rate: float
    batch_size: int
    max_epochs: int

    def __post_init__(self):
        if (isinstance(self.learning_rate, bool)
                or not isinstance(self.learning_rate, (int, float))
                or not math.isfinite(self.learning_rate) or self.learning_rate <= 0):
            raise ValueError('A positive learning rate is required')
        for name in ('batch_size', 'max_epochs'):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f'{name} must be a positive integer')


class TrajectoryDataset(Dataset):
    """训练、验证、测试共用样本与归一化接口。"""

    def __init__(self, path, split, transform, calendar):
        self.history, self.future = read_arrays(path, split, calendar)
        self.transform = transform

    def __len__(self):
        return len(self.history)

    def __getitem__(self, index):
        history = self.transform.normalize(self.history[index])
        target = self.transform.normalize(self.future[index])
        return {
            'history': torch.from_numpy(history),
            'decoder': torch.from_numpy(decoder_input(history)),
            'target': torch.from_numpy(target),
        }


def prepare_training(root, config_path=DEFAULT_PROJECT_CONFIG):
    root, documents, _ = load_configuration(root, config_path, include_cache=False)
    system, informer = documents['system'], documents['uav']['informer']
    required = {
        'history_length': 32, 'decoder_label_length': 16,
        'prediction_length': 8, 'sample_interval_s': 1,
        'variables': ['x', 'y'], 'coordinate_frame': 'model2_xy_m',
    }
    if any(informer.get(key) != value for key, value in required.items()):
        raise ValueError('Informer interface must remain 32/16/8/1s/XY')
    architecture = InformerParameters(**informer['architecture'])
    parameters = TrainingParameters(**{
        key: informer['training'][key]
        for key in ('learning_rate', 'batch_size', 'max_epochs')
    })
    inputs = grid3_inputs(root)
    if system['data']['dataset_id'] != inputs['dataset_id']:
        raise ValueError('Configured Informer dataset does not match frozen Grid3 inputs')
    scene = informer['scene_id']
    manifest, statistics, statistics_path = verify_preparation(root, informer, inputs, scene)
    return {
        'root': root, 'manifest': manifest, 'statistics': statistics,
        'statistics_path': statistics_path, 'transform': XYStatistics(statistics),
        'calendar': inputs['metadata']['calendar_origin'],
        'architecture': architecture, 'parameters': parameters,
        'arrays': {item['role']: item for item in manifest['arrays']},
        'seed': architecture.sampling_seed,
        'weights_path': resolved_path(root, informer['weights_path']),
        'output': resolved_path(root, informer['training']['output_directory']),
    }


def make_dataset(prepared, role):
    item = prepared['arrays'][role]
    return TrajectoryDataset(prepared['root'] / item['path'], item, prepared['transform'], prepared['calendar'])


def make_loader(prepared, role):
    train_split = role == 'train'
    generator = torch.Generator().manual_seed(prepared['seed'])
    return DataLoader(make_dataset(prepared, role), batch_size=prepared['parameters'].batch_size,
                      shuffle=train_split, generator=generator, num_workers=0, drop_last=False)


def dataset_artifacts(prepared):
    return {role: {key: item[key] for key in ('path', 'sha256')}
            for role, item in prepared['arrays'].items()}


def _training_progress(message):
    """进度写到 stderr，不改变正式 JSON 或训练生命周期。"""
    try:
        print(message, file=sys.stderr, flush=True)
    except (OSError, ValueError):
        pass


def select_device(name):
    device = torch.device(name)
    if device.type not in ('cpu', 'cuda') or (device.type == 'cuda' and not torch.cuda.is_available()):
        raise ValueError('Requested CPU/CUDA device is unavailable')
    return device


def seed_training(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def finite(value, name):
    if not torch.isfinite(value).all().item():
        raise ValueError(f'Nonfinite {name}')


@torch.inference_mode()
def evaluate(model, loader, transform, device, seed):
    """计算标准化坐标误差与以米计的位移误差。"""
    model.eval()
    squared = absolute = displacement = final_displacement = 0.
    samples = steps = elements = 0
    cuda_devices = [device.index if device.index is not None else torch.cuda.current_device()] if device.type == 'cuda' else []
    # ProbSparse 在评价时仍抽样，使用独立固定随机流，不改变后续优化的随机状态。
    with torch.random.fork_rng(devices=cuda_devices):
        torch.random.default_generator.manual_seed(seed)
        if cuda_devices:
            with torch.cuda.device(cuda_devices[0]):
                torch.cuda.manual_seed(seed)
        for batch in loader:
            prediction = model(batch['history'].to(device), batch['decoder'].to(device))
            target = batch['target']
            if prediction.shape != target.shape or target.ndim != 3 or target.shape[1:] != (8, 2):
                raise ValueError('Evaluation requires matching [B,8,2] predictions and targets')
            finite(prediction, 'evaluation output')
            prediction = prediction.cpu().numpy()
            target = target.cpu().numpy()
            difference = prediction.astype(np.float64) - target
            squared += float(np.square(difference).sum())
            absolute += float(np.abs(difference).sum())
            deltas_m = transform.inverse(prediction).astype(np.float64) - transform.inverse(target)
            distances = np.linalg.norm(deltas_m, axis=-1)
            displacement += float(distances.sum())
            final_displacement += float(distances[:, -1].sum())
            elements += difference.size
            steps += distances.size
            samples += len(distances)
    if not samples:
        raise ValueError('Cannot evaluate an empty Informer split')
    metrics = {'samples': samples, 'normalized_mse': squared/elements,
               'normalized_mae': absolute/elements, 'ade_m': displacement/steps,
               'fde_m': final_displacement/samples}
    if not all(math.isfinite(value) for value in metrics.values()):
        raise ValueError('Nonfinite Informer evaluation metrics')
    return metrics


def best_candidate(best, *, epoch, steps, validation, model):
    # 验证 MSE 相同时保留最早轮次。
    if best is None or validation['normalized_mse'] < best['validation']['normalized_mse']:
        return {'epoch': epoch, 'optimizer_steps': steps, 'validation': validation,
                'state_dict': {name: value.detach().cpu().clone()
                               for name, value in model.state_dict().items()}}
    return best


def save_checkpoint(path, best, prepared, *, completed_epochs, optimizer_steps):
    if (completed_epochs != prepared['parameters'].max_epochs
            or not 1 <= best['epoch'] <= completed_epochs
            or not 1 <= best['optimizer_steps'] <= optimizer_steps):
        raise ValueError('Only a completed training run may publish its validation-best model')
    path = Path(path)
    state = best['state_dict']
    fingerprint = state_fingerprint(state)
    metadata = {
        'model_family': 'informer_xy_v1', 'trained': True,
        'artifact_scope': 'formal_complete_epochs', 'architecture': asdict(prepared['architecture']),
        'dataset_id': prepared['manifest']['dataset_id'],
        'source_files_sha256': prepared['manifest']['source_files_sha256'],
        'scene_id': prepared['statistics']['scene_id'],
        'coordinate_frame': 'model2_xy_m',
        'training_split_ids': prepared['statistics']['training_split_ids'],
        'training_statistics_id': prepared['statistics']['training_statistics_id'],
        'history_length': 32, 'label_length': 16, 'decoder_input_length': 24,
        'prediction_length': 8, 'sample_interval_s': 1,
        'random_seed': prepared['seed'],
        'training_parameters': asdict(prepared['parameters']),
        'loss': 'MSE in frozen training-normalized XY space', 'optimizer': 'Adam',
        'completed_epochs': completed_epochs, 'optimizer_steps': optimizer_steps,
        'best_epoch': best['epoch'], 'best_optimizer_steps': best['optimizer_steps'],
        'selection_metric': 'validation_normalized_mse', 'best_validation': best['validation'],
        'weights_fingerprint': {'algorithm': 'sha256_canonical_state_dict_v1', 'value': fingerprint},
        'checkpoint_file_fingerprint_sidecar': path.name + '.sha256.json',
        'dataset_artifacts': dataset_artifacts(prepared),
        'statistics_file_sha256': prepared['manifest']['statistics_sha256'],
        'torch_version': str(torch.__version__),
    }
    torch.save({'metadata': metadata, 'state_dict': state}, path)
    sidecar = {
        'checkpoint_file_sha256': sha256(path), 'state_dict_sha256': fingerprint,
        'trained': True, 'artifact_scope': metadata['artifact_scope'],
    }
    Path(str(path) + '.sha256.json').write_text(
        json.dumps(sidecar, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def formal_training_issues(prepared):
    output = prepared['output']
    expected = prepared['root'] / 'results/model2/grid3_10h/informer'
    if (output.resolve() != expected or prepared['weights_path'].resolve() != expected / FORMAL_INFORMER_CHECKPOINT):
        return ['Expected the official Grid3 Informer model output directory and filename']
    if output.exists() or output.is_symlink():
        return ['The official Informer output already exists; refusing to overwrite it']
    return []


def train(prepared, device_name):
    issues = formal_training_issues(prepared)
    if issues:
        raise ValueError('; '.join(issues))
    device = select_device(device_name)
    seed_training(prepared['seed'])
    loader = make_loader(prepared, 'train')
    validation_loader = make_loader(prepared, 'validate')
    model = InformerXY(prepared['architecture']).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=prepared['parameters'].learning_rate)
    criterion = nn.MSELoss()
    output = prepared['output']
    output.parent.mkdir(parents=True, exist_ok=True)
    steps, completed_epochs, best = 0, 0, None
    # 全程成功后，在同卷重命名暂存目录，一并发布日志、模型、校验和完成状态。
    with TemporaryDirectory(prefix='.informer-training-', dir=output.parent) as folder:
        staging = Path(folder) / 'informer'
        staging.mkdir()
        with (staging / 'training_log.jsonl').open('x', encoding='utf-8') as log:
            for epoch in range(1, prepared['parameters'].max_epochs + 1):
                model.train()
                total, elements = 0., 0
                for batch in loader:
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
                    total += float(loss.item()) * batch['target'].numel()
                    elements += batch['target'].numel()
                validation = evaluate(model, validation_loader, prepared['transform'], device, prepared['seed'])
                best = best_candidate(best, epoch=epoch, steps=steps, validation=validation, model=model)
                completed_epochs = epoch
                row = {'epoch': epoch, 'training_loss': total/elements, 'validation': validation,
                       'optimizer_steps': steps, 'device': str(device)}
                log.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
                log.flush()
                _training_progress(f'[Informer训练] 第 {epoch}/{prepared["parameters"].max_epochs} 轮'
                      f' | 训练MSE {row["training_loss"]:.6f} | 验证MSE {validation["normalized_mse"]:.6f}'
                      f' | ADE {validation["ade_m"]:.3f} m | FDE {validation["fde_m"]:.3f} m'
                      f' | 累计优化器更新 {steps}')
        staged_weights = staging / FORMAL_INFORMER_CHECKPOINT
        save_checkpoint(staged_weights, best, prepared, completed_epochs=completed_epochs, optimizer_steps=steps)
        verified_checkpoint(staged_weights)
        status = {'status': 'completed', 'completed_epochs': completed_epochs, 'best_epoch': best['epoch'],
                  'best_validation': best['validation'], 'optimizer_steps': steps,
                  'training_samples': len(loader.dataset), 'artifact_path': str(prepared['weights_path']),
                  'trained_artifact_published': True}
        (staging / 'status.json').write_text(
            json.dumps(status, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
        if formal_training_issues(prepared):
            raise ValueError('Official Informer output path changed during training')
        staging.rename(output)
    _training_progress(f'[训练完成] 共 {completed_epochs} 轮 | 最优第 {best["epoch"]} 轮'
          f' | 最优验证MSE {best["validation"]["normalized_mse"]:.6f} | 模型：{prepared["weights_path"]}')
    return status


def test(prepared, device_name):
    device = select_device(device_name)
    predictor = InformerPredictor(prepared['architecture'], prepared['weights_path'],
                                  prepared['statistics_path'], prepared['statistics']['scene_id'])
    predictor.load()
    metadata = predictor.metadata
    if (metadata.get('dataset_artifacts') != dataset_artifacts(prepared)
            or metadata.get('statistics_file_sha256') != prepared['manifest']['statistics_sha256']
            or metadata.get('training_parameters') != asdict(prepared['parameters'])):
        raise ValueError('Informer model does not match the frozen test bundle and training configuration')
    loader = make_loader(prepared, 'test')
    metrics = evaluate(predictor.model.to(device), loader, prepared['transform'], device, prepared['seed'])
    return {'split': 'test', 'best_epoch': metadata['best_epoch'], 'device': str(device), **metrics}


def readiness(prepared, device_name):
    # 检查三个真实制品的读取，不执行模型推理或训练。
    counts = {role: len(make_dataset(prepared, role)) for role in ROLES}
    issues = formal_training_issues(prepared)
    select_device(device_name)
    return {
        'training_executor_code_ready': True, 'raw_data_and_statistics_verified': True,
        'samples': counts, 'architecture': asdict(prepared['architecture']),
        'training_parameters': asdict(prepared['parameters']), 'random_seed': prepared['seed'],
        'formal_training_ready': not issues, 'issues': issues, 'training_started': False,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description='Model 2 Grid3 Informer')
    parser.add_argument('mode', nargs='?', default='validate', choices=('validate', 'train', 'test'))
    parser.add_argument('--project-root', default=str(Path(__file__).resolve().parents[1]))
    parser.add_argument('--config', default=DEFAULT_PROJECT_CONFIG)
    parser.add_argument('--device', default='cpu')
    args = parser.parse_args(argv)
    try:
        prepared = prepare_training(args.project_root, args.config)
        operation = {'validate': readiness, 'train': train, 'test': test}[args.mode]
        result = operation(prepared, args.device)
        print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
        return 2 if args.mode == 'validate' and not result['formal_training_ready'] else 0
    except (ValueError, OSError, KeyError, TypeError, RuntimeError, PredictionUnavailable, BadZipFile) as error:
        print(json.dumps({'status': 'blocked_or_failed', 'reason': str(error)},
                         ensure_ascii=False, indent=2))
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
