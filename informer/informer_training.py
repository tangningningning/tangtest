"""Informer training and artifact export from the frozen training split."""
from dataclasses import asdict, dataclass
from pathlib import Path
import argparse
import json
import math
import random
import tempfile

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from informer.informer_predictor import (
    FORMAL_INFORMER_CHECKPOINT, InformerParameters, InformerPredictor,
    InformerXY, PredictionUnavailable, XYStatistics, decoder_input,
    load_training_arrays, state_fingerprint, verified_checkpoint,
)
from informer.prepare_informer_data import sha256
from preparation.prepare_task_arrivals import grid3_inputs
from core.project_configuration import DEFAULT_PROJECT_CONFIG
from core.system_configuration import load_configuration, resolved_path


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
    """Read raw training XY arrays and apply the frozen training transform once."""

    def __init__(self, path, split, transform):
        self.history, self.future = load_training_arrays(path)
        self.transform = transform
        with np.load(path, allow_pickle=False) as source:
            anchors = source['history_end_source_time_s']
            vehicles = source['vehicle_ids']
            seconds = source['time_feature_source_seconds']
            marks = source['time_features']
        if (not np.array_equal(seconds, np.arange(split['start_time_s'], split['end_time_s']+1))
                or marks.shape != (len(seconds), 4) or not np.isfinite(marks).all()):
            raise ValueError('Informer time features do not align with the declared source seconds')
        if (not len(self.history) or len(anchors) != len(self.history)
                or len(vehicles) != len(self.history)
                or not np.issubdtype(anchors.dtype, np.integer)
                or not (anchors - 31 >= split['start_time_s']).all()
                or not (anchors + 8 <= split['end_time_s']).all()):
            raise ValueError('Training samples cross the declared split boundary')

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
    root, documents, paths = load_configuration(root, config_path)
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
    manifest_path = resolved_path(root, informer['preparation_manifest_path'])
    manifest = json.loads(manifest_path.read_text(encoding='utf-8-sig'))
    statistics_path = resolved_path(root, informer['training_statistics_path'])
    statistics = json.loads(statistics_path.read_text(encoding='utf-8-sig'))
    if (manifest['status'] != 'raw_supervised_arrays_and_frozen_XY_statistics_only'
            or sha256(statistics_path) != manifest['statistics_sha256']
            or statistics['training_statistics_id'] != manifest['training_statistics_id']
            or {system['data']['dataset_id'], manifest['dataset_id'], statistics['dataset_id']} != {inputs['dataset_id']}
            or any(value['source_files_sha256'] != inputs['source_files_sha256'] for value in (manifest, statistics))
            or statistics['training_split_ids'] != ['informer_train']):
        raise ValueError('Informer preparation or training statistics differ from frozen Grid3 inputs')
    arrays = manifest['arrays']
    if ([item['role'] for item in arrays] != ['train', 'validate', 'test']
            or any(a['end_time_s'] >= b['start_time_s'] for a,b in zip(arrays, arrays[1:]))):
        raise ValueError('Informer source windows must be chronological and disjoint')
    item = arrays[0]
    split = item
    path = resolved_path(root, item['path'])
    if sha256(path) != item['sha256'] or resolved_path(root, informer['offline_training_arrays_path']).resolve() != path.resolve():
        raise ValueError('Configured training arrays differ from the frozen artifact')
    return {
        'root': root, 'config_paths': paths, 'documents': documents,
        'manifest': manifest, 'statistics': statistics,
        'statistics_path': statistics_path, 'transform': XYStatistics(statistics),
        'architecture': architecture, 'parameters': parameters,
        'array': {'path': path, 'item': item, 'split': split},
        'seed': architecture.sampling_seed,
    }


def make_loader(prepared):
    array = prepared['array']
    dataset = TrajectoryDataset(array['path'], array['split'], prepared['transform'])
    if len(dataset) != array['item']['sample_count']:
        raise ValueError('Declared and actual training sample counts disagree')
    generator = torch.Generator().manual_seed(prepared['seed'])
    loader = DataLoader(dataset, batch_size=prepared['parameters'].batch_size,
                        shuffle=True, generator=generator, num_workers=0, drop_last=False)
    return dataset, loader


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


def save_checkpoint(path, model, prepared, *, trained, completed_epochs, optimizer_steps, scope):
    if (trained and (scope != 'formal_complete_epochs'
                     or completed_epochs < 1 or optimizer_steps < 1)):
        raise ValueError('Only completed training epochs may produce a formal artifact')
    path = Path(path)
    state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
    fingerprint = state_fingerprint(state)
    metadata = {
        'model_family': 'informer_xy_v1', 'trained': bool(trained),
        'artifact_scope': scope, 'architecture': asdict(prepared['architecture']),
        'dataset_id': prepared['manifest']['dataset_id'],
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
        'weights_fingerprint': {'algorithm': 'sha256_canonical_state_dict_v1', 'value': fingerprint},
        'checkpoint_file_fingerprint_sidecar': path.name + '.sha256.json',
        'dataset_artifacts': {
            'train': {'path': prepared['array']['item']['path'],
                      'sha256': prepared['array']['item']['sha256']},
        },
        'statistics_file_sha256': sha256(prepared['statistics_path']),
        'torch_version': str(torch.__version__),
    }
    torch.save({'metadata': metadata, 'state_dict': state}, path)
    sidecar = {
        'checkpoint_file_sha256': sha256(path), 'state_dict_sha256': fingerprint,
        'trained': bool(trained), 'artifact_scope': scope,
    }
    Path(str(path) + '.sha256.json').write_text(
        json.dumps(sidecar, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    return metadata


def read_checkpoint(path, architecture):
    value = verified_checkpoint(path)
    if value['metadata']['architecture'] != asdict(architecture):
        raise ValueError('Checkpoint architecture mismatch')
    model = InformerXY(architecture)
    model.load_state_dict(value['state_dict'], strict=True)
    return model, value['metadata']


def formal_training_issues(prepared, output_directory):
    if output_directory is None:
        return ['An explicit new Informer training output directory is required']
    path = resolved_path(prepared['root'], str(output_directory)).resolve()
    protected = [prepared['root'] / name for name in ('data', 'config', 'cankao', 'reports')]
    if path == prepared['root'] or any(path.is_relative_to(p) for p in protected) or path.exists():
        return ['Informer output must be a new directory outside protected inputs and reports']
    return []


def train(prepared, output_directory, device_name):
    issues = formal_training_issues(prepared, output_directory)
    if issues:
        raise ValueError('; '.join(issues))
    device = select_device(device_name)
    seed_training(prepared['seed'])
    dataset, loader = make_loader(prepared)
    model = InformerXY(prepared['architecture']).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=prepared['parameters'].learning_rate)
    criterion = nn.MSELoss()
    output = resolved_path(prepared['root'], str(output_directory)).resolve()
    output.mkdir(parents=True, exist_ok=False)
    final_path = output / FORMAL_INFORMER_CHECKPOINT
    steps, completed_epochs = 0, 0
    status = {'status': 'initializing', 'trained_artifact_published': False}
    try:
        with (output / 'training_log.jsonl').open('x', encoding='utf-8') as log:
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
                completed_epochs = epoch
                row = {'epoch': epoch, 'training_loss': total / elements,
                       'optimizer_steps': steps, 'device': str(device)}
                log.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
                log.flush()
        save_checkpoint(final_path, model, prepared, trained=True,
                        completed_epochs=completed_epochs, optimizer_steps=steps,
                        scope='formal_complete_epochs')
        verified_checkpoint(final_path)
        status = {'status': 'completed', 'completed_epochs': completed_epochs,
                  'optimizer_steps': steps, 'training_samples': len(dataset),
                  'artifact_path': str(final_path), 'trained_artifact_published': True}
        return status
    except BaseException as error:
        final_path.unlink(missing_ok=True)
        Path(str(final_path) + '.sha256.json').unlink(missing_ok=True)
        status = {'status': 'interrupted', 'completed_epochs': completed_epochs,
                  'optimizer_steps': steps, 'reason': str(error),
                  'trained_artifact_published': False}
        raise
    finally:
        (output / 'status.json').write_text(
            json.dumps(status, ensure_ascii=False, indent=2, allow_nan=False) + '\n',
            encoding='utf-8')


def smoke_check(prepared, device_name='cpu'):
    """Check one training batch, one optimizer step, and temporary artifact loading."""
    device = select_device(device_name)
    seed_training(prepared['seed'])
    _, loader = make_loader(prepared)
    batch = next(iter(loader))
    model = InformerXY(prepared['architecture']).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=prepared['parameters'].learning_rate)
    model.train()
    prediction = model(batch['history'].to(device), batch['decoder'].to(device))
    if prediction.shape != batch['target'].shape:
        raise ValueError('Smoke prediction/target shape mismatch')
    loss = nn.MSELoss()(prediction, batch['target'].to(device))
    finite(loss, 'smoke training loss')
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()
    with tempfile.TemporaryDirectory(prefix='adaptive_cache_mec_informer_smoke_') as directory:
        path = Path(directory) / 'smoke_only.pt'
        save_checkpoint(path, model, prepared, trained=False, completed_epochs=0,
                        optimizer_steps=1, scope='smoke_only_single_batch')
        reloaded, metadata = read_checkpoint(path, prepared['architecture'])
        if metadata['trained'] or set(reloaded.state_dict()) != set(model.state_dict()):
            raise ValueError('Temporary checkpoint reload failed')
        denied = False
        try:
            InformerPredictor(prepared['architecture'], path, prepared['statistics_path'],
                              prepared['statistics']['scene_id']).load()
        except PredictionUnavailable:
            denied = True
        if not denied:
            raise ValueError('Temporary weights were accepted as formal inference weights')
    return {'training_loss': float(loss.item()), 'optimizer_steps': 1,
            'temporary_trained_flag': False, 'temporary_directory_removed': True}


def main(argv=None):
    parser = argparse.ArgumentParser(description='Model 2 Informer training executor')
    parser.add_argument('mode', nargs='?', default='validate', choices=('validate', 'smoke', 'train'))
    parser.add_argument('--project-root', default=str(Path(__file__).resolve().parents[1]))
    parser.add_argument('--config', default=DEFAULT_PROJECT_CONFIG)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--output-dir')
    args = parser.parse_args(argv)
    try:
        prepared = prepare_training(args.project_root, args.config)
        output = args.output_dir or prepared['documents']['uav']['informer']['training'].get('output_directory')
        if args.mode == 'smoke':
            result = smoke_check(prepared, args.device)
        elif args.mode == 'train':
            result = train(prepared, output, args.device)
        else:
            issues = formal_training_issues(prepared, output)
            result = {
                'training_executor_code_ready': True, 'raw_data_and_statistics_verified': True,
                'architecture': asdict(prepared['architecture']),
                'training_parameters': asdict(prepared['parameters']),
                'random_seed': prepared['seed'], 'formal_training_ready': not issues,
                'issues': issues, 'training_started': False,
            }
        print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
        return 2 if args.mode == 'validate' and not result['formal_training_ready'] else 0
    except (ValueError, OSError, KeyError, TypeError, RuntimeError) as error:
        print(json.dumps({'status': 'blocked_or_failed', 'reason': str(error)},
                         ensure_ascii=False, indent=2))
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
