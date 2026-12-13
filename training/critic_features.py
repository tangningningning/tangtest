"""Frozen, TRAIN-only preprocessing for the centralized cache value function."""
from hashlib import sha256
import json
import math
import numpy as np

from simulation.task_generation import TASK_TYPES

VERSION = 'cache_critic_pre_action_v1'
LIMIT = 6.0
MIN_STD = 1e-8


def digest(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                             allow_nan=False).encode()).hexdigest()


def layout(nodes, uavs, capacity):
    """Each continuous kind shares one scale across equivalent nodes or task rows."""
    for node in nodes:
        for service in TASK_TYPES:
            yield f'{node}.cache.{service}', 'binary'
        yield f'{node}.load', 'log1p_load'
    for index in range(capacity):
        prefix = f'task.{index}.'
        yield prefix + 'present', 'binary'
        yield prefix + 'x', 'vehicle_x'
        yield prefix + 'y', 'vehicle_y'
        for service in TASK_TYPES:
            yield prefix + f'service.{service}', 'binary'
        yield prefix + 'bits', 'bits'
        yield prefix + 'cycles', 'cycles'
    for node in uavs:
        for key in ('x', 'y', 'vx', 'vy'):
            yield f'{node}.{key}', 'uav_' + key
    yield 'previous_hit_ema', 'hit_ema'
    for node in nodes:
        for service in TASK_TYPES:
            yield f'{node}.unmet.{service}', 'unmet_ema'
            yield f'{node}.eligible.{service}', 'binary'
    yield 'remaining_slot_fraction', 'remaining_slot_fraction'


def expand_state(base, nodes, capacity, ema, triggered, remaining):
    """Expand the original pre-action tuple. Padding is excluded from fitting and scaling."""
    start = len(nodes) * (len(TASK_TYPES) + 1)
    values = list(base[:start])
    for offset in range(start, start + 6 * capacity, 6):
        present, x, y, service, bits, cycles = base[offset:offset + 6]
        if present and service not in TASK_TYPES:
            raise ValueError('Unknown Critic service id')
        values.extend((present, x, y, *(int(service == f) for f in TASK_TYPES), bits, cycles))
    values.extend(base[start + 6 * capacity:])
    for node in nodes:
        for f in TASK_TYPES:
            values.extend((ema.get((node, f), 0.), int(f in triggered[node])))
    if not 0 < remaining <= 1:
        raise ValueError('Invalid remaining decision horizon')
    values.append(remaining)
    return tuple(values)


class CriticFeatures:
    def __init__(self, nodes, uavs, capacity, metadata=None):
        self.names, self.kinds = zip(*layout(nodes, uavs, capacity))
        self.dimension = len(self.names)
        self.start = len(nodes) * (len(TASK_TYPES) + 1)
        self.width = len(TASK_TYPES) + 5
        self.task_rows = slice(self.start, self.start + self.width * capacity)
        self.groups = {key: np.flatnonzero(np.asarray(self.kinds) == key)
                       for key in sorted(set(self.kinds))}
        self.metadata = metadata
        if metadata is None:
            return
        if (metadata['version'] != VERSION or metadata['names'] != list(self.names)
                or metadata['clip'] != LIMIT or metadata['min_std'] != MIN_STD
                or metadata['kinds'] != list(self.kinds) or metadata['dimension'] != self.dimension
                or metadata['source']['role'] != 'train'
                or metadata['sha256'] != digest({k: v for k, v in metadata.items() if k != 'sha256'})):
            raise ValueError('Invalid frozen Critic feature identity')
        stats = metadata['statistics']
        self.center = np.zeros(self.dimension)
        self.scale = np.ones(self.dimension)
        for key, indices in self.groups.items():
            if key == 'binary':
                continue
            mean, std = stats[key]['mean'], stats[key]['std']
            if not math.isfinite(mean) or not math.isfinite(std) or std < 0:
                raise ValueError('Invalid Critic mean or standard deviation')
            self.center[indices] = mean
            self.scale[indices] = std if std > MIN_STD else 1.
        self.center.flags.writeable = self.scale.flags.writeable = False

    def _prepare(self, row):
        x = np.array(row, dtype=np.float64)
        if x.shape != (self.dimension,) or not np.isfinite(x).all():
            raise ValueError('Non-finite or incomplete Critic input')
        binary = x[self.groups['binary']]
        if not ((binary == 0) | (binary == 1)).all():
            raise ValueError('Non-binary Critic mask')
        loads = self.groups['log1p_load']
        if (x[loads] < 0).any():
            raise ValueError('Negative node load')
        x[loads] = np.log1p(x[loads])
        valid = np.ones(self.dimension, dtype=bool)
        tasks = x[self.task_rows].reshape(-1, self.width)
        valid[self.task_rows].reshape(-1, self.width)[tasks[:, 0] == 0] = False
        return x, valid

    def fit_train(self, rows, source):
        if self.metadata is not None or source['role'] != 'train':
            raise ValueError('Fit once on frozen TRAIN events only')
        data, valid = map(np.stack, zip(*(self._prepare(row) for row in rows)))
        stats = {}
        for key, indices in self.groups.items():
            if key == 'binary':
                continue
            observed = data[:, indices][valid[:, indices]]
            if not observed.size:
                raise ValueError(f'Missing TRAIN observations for {key}')
            mean, std = float(observed.mean()), float(observed.std())
            z = (observed - mean) / (std if std > MIN_STD else 1.)
            stats[key] = dict(mean=mean, std=std, count=int(observed.size),
                              minimum=float(observed.min()), maximum=float(observed.max()),
                              skew=float(np.mean(z**3)), clipped=int((abs(z) > LIMIT).sum()))
        meta = dict(version=VERSION, names=list(self.names), kinds=list(self.kinds),
                    dimension=self.dimension, statistics=stats, source=source,
                    events=len(data), clip=LIMIT, min_std=MIN_STD,
                    data_sha256=sha256(data.astype('<f8').tobytes()).hexdigest())
        meta['sha256'] = digest(meta)
        return meta

    def transform(self, row):
        if self.metadata is None:
            raise ValueError('Critic requires frozen TRAIN statistics')
        x, valid = self._prepare(row)
        with np.errstate(over='raise', invalid='raise', divide='raise'):
            z = (x - self.center) / self.scale
        z[~valid] = 0.
        return tuple(np.clip(z, -LIMIT, LIMIT).tolist())
