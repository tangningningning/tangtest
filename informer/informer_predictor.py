"""模型2式(110)：因果的32/16/8、1秒批量XY Informer推理。

正式预测必须具备匹配制品；未训练架构仅可用于结构检查，不能作为正式预测器输出。
"""
from dataclasses import dataclass
from pathlib import Path
import hashlib
import json
import math

import numpy as np
import torch
from torch import nn

from core.prediction import PredictionUnavailable


FORMAL_INFORMER_CHECKPOINT = 'informer_best.pt'


class XYStatistics:
    """训练和在线推理共用冻结训练集的float32坐标变换。"""

    def __init__(self, statistics):
        self.mean = np.asarray(statistics['mean_xy_m'], dtype=np.float32)
        self.scale = np.asarray(statistics['scale_xy_m'], dtype=np.float32)
        if (self.mean.shape != (2,) or self.scale.shape != (2,) or not np.isfinite(self.mean).all()
            or not np.isfinite(self.scale).all() or (self.scale <= 0).any()):
            raise ValueError('Invalid frozen training XY statistics')

    def normalize(self, raw_xy):
        return (np.asarray(raw_xy, dtype=np.float32)-self.mean)/self.scale

    def inverse(self, normalized_xy):
        return np.asarray(normalized_xy, dtype=np.float32)*self.scale+self.mean


def decoder_input(normalized_history):
    """取标准化历史末16点并补8个零，不接收监督标签。"""
    if normalized_history.shape[-2:] != (32, 2):
        raise ValueError('Decoder construction requires normalized [...,32,2] histories')
    zeros = np.zeros((*normalized_history.shape[:-2], 8, 2), dtype=np.float32)
    return np.concatenate((normalized_history[..., -16:, :], zeros), axis=-2)


def state_fingerprint(state):
    """以现有制品格式对张量名称、类型、形状和数值编码作SHA256。"""
    digest = hashlib.sha256()
    for name, value in sorted(state.items()):
        tensor = value.detach().cpu().contiguous()
        digest.update(name.encode())
        digest.update(str(tensor.dtype).encode())
        digest.update(json.dumps(list(tensor.shape)).encode())
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def checkpoint_file_hash(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def verified_checkpoint(path):
    """校验训练执行器导出的文件摘要和权重内容摘要。"""
    path = Path(path)
    sidecar_path = path.with_name(path.name+'.sha256.json')
    sidecar = json.loads(sidecar_path.read_text(encoding='utf-8'))
    if checkpoint_file_hash(path) != sidecar.get('checkpoint_file_sha256'):
        raise PredictionUnavailable('Informer checkpoint file fingerprint mismatch')
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    meta = checkpoint['metadata']
    if (meta.get('checkpoint_file_fingerprint_sidecar') != sidecar_path.name
        or checkpoint_file_hash(path) != sidecar['checkpoint_file_sha256']):
        raise PredictionUnavailable('Informer checkpoint or checksum sidecar changed while loading')
    digest = state_fingerprint(checkpoint['state_dict'])
    if sidecar.get('state_dict_sha256') != digest or meta.get('weights_fingerprint') != {
            'algorithm': 'sha256_canonical_state_dict_v1', 'value': digest}:
        raise PredictionUnavailable('Informer checkpoint state fingerprint mismatch')
    if any(sidecar.get(k) != meta.get(k) for k in ('trained', 'artifact_scope')):
        raise PredictionUnavailable('Informer checkpoint and checksum sidecar disagree')
    return checkpoint


@dataclass(frozen=True)
class InformerParameters:
    d_model: int
    heads: int
    encoder_layers: int
    decoder_layers: int
    feedforward_size: int
    sparse_factor: int
    dropout: float
    sampling_seed: int

    def __post_init__(self):
        for name in ('d_model', 'heads', 'encoder_layers', 'decoder_layers', 'feedforward_size', 'sparse_factor'):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f'{name} must be an explicit positive integer')
        if self.d_model % self.heads or self.d_model % 2:
            raise ValueError('Informer width must be even and divisible by attention heads')
        if self.dropout is None or not 0 <= self.dropout < 1 or not isinstance(self.sampling_seed, int):
            raise ValueError('Explicit dropout and integer sampling seed are required')


class Attention(nn.Module):
    """多头ProbSparse自注意力，或完整编码器解码器交叉注意力。"""
    def __init__(self, p, sparse, causal=False):
        super().__init__()
        self.heads, self.factor, self.sparse, self.causal = p.heads, p.sparse_factor, sparse, causal
        self.q, self.k, self.v, self.out = (nn.Linear(p.d_model, p.d_model) for _ in range(4))
        self.dropout = nn.Dropout(p.dropout)

    def forward(self, query, memory):
        b, length, width = query.shape
        def project(layer, x):
            return layer(x).reshape(b, x.shape[1], self.heads, width//self.heads).transpose(1, 2)
        q, k, v = project(self.q, query), project(self.k, memory), project(self.v, memory)
        key_length, depth = k.shape[2], k.shape[3]
        if self.sparse:
            samples = min(key_length, max(1, self.factor*math.ceil(math.log(key_length+1))))
            top_count = min(length, max(1, self.factor*math.ceil(math.log(length+1))))
            indices = torch.randint(key_length, (length, samples), device=q.device)
            sampled = k[:, :, indices, :]
            estimates = (q.unsqueeze(-2)*sampled).sum(-1)
            selected = (estimates.max(-1).values-estimates.mean(-1)).topk(top_count, dim=-1, sorted=False).indices
            chosen_q = q.gather(2, selected.unsqueeze(-1).expand(-1,-1,-1,depth))
            scores = chosen_q @ k.transpose(-1,-2) / math.sqrt(depth)
            if self.causal:
                scores = scores.masked_fill(torch.arange(key_length,device=q.device)[None,None,None,:] > selected.unsqueeze(-1), -torch.inf)
                context = v.cumsum(2).clone()
            else:
                context = v.mean(2,keepdim=True).expand(-1,-1,length,-1).clone()
            updates = self.dropout(scores.softmax(-1)) @ v
            context.scatter_(2, selected.unsqueeze(-1).expand(-1,-1,-1,depth), updates)
        else:
            scores = q @ k.transpose(-1,-2) / math.sqrt(depth)
            if self.causal:
                scores = scores.masked_fill(torch.ones(length,key_length,device=q.device,dtype=torch.bool).triu(1),-torch.inf)
            context = self.dropout(scores.softmax(-1)) @ v
        return self.out(context.transpose(1,2).reshape(b,length,width))


class EncoderBlock(nn.Module):
    def __init__(self,p):
        super().__init__()
        self.attention=Attention(p,True)
        self.ff=nn.Sequential(nn.Linear(p.d_model,p.feedforward_size),nn.GELU(),nn.Dropout(p.dropout),nn.Linear(p.feedforward_size,p.d_model))
        self.norm1,self.norm2=nn.LayerNorm(p.d_model),nn.LayerNorm(p.d_model)
        self.dropout=nn.Dropout(p.dropout)
    def forward(self,x):
        x=self.norm1(x+self.dropout(self.attention(x,x)))
        return self.norm2(x+self.dropout(self.ff(x)))


class DecoderBlock(nn.Module):
    def __init__(self,p):
        super().__init__()
        self.self_attention,self.cross_attention=Attention(p,True,True),Attention(p,False)
        self.ff=nn.Sequential(nn.Linear(p.d_model,p.feedforward_size),nn.GELU(),nn.Dropout(p.dropout),nn.Linear(p.feedforward_size,p.d_model))
        self.norms=nn.ModuleList(nn.LayerNorm(p.d_model) for _ in range(3))
        self.dropout=nn.Dropout(p.dropout)
    def forward(self,x,memory):
        x=self.norms[0](x+self.dropout(self.self_attention(x,x)))
        x=self.norms[1](x+self.dropout(self.cross_attention(x,memory)))
        return self.norms[2](x+self.dropout(self.ff(x)))


class InformerXY(nn.Module):
    """ProbSparse编码器、卷积蒸馏及生成式因果解码器。
    
    模型2未指定数值的结构选项由InformerParameters显式提供。本项目独立实现的检查点必须与本架构匹配，不能直接假定外部模型兼容。
    """
    def __init__(self,p):
        super().__init__()
        self.parameters_config=p
        self.encoder_embedding=nn.Conv1d(2,p.d_model,3,padding=1,padding_mode='circular')
        self.decoder_embedding=nn.Conv1d(2,p.d_model,3,padding=1,padding_mode='circular')
        self.encoders=nn.ModuleList(EncoderBlock(p) for _ in range(p.encoder_layers))
        self.distillers=nn.ModuleList(nn.Sequential(nn.Conv1d(p.d_model,p.d_model,3,padding=1,padding_mode='circular'),nn.BatchNorm1d(p.d_model),nn.ELU(),nn.MaxPool1d(3,2,1)) for _ in range(p.encoder_layers-1))
        self.decoders=nn.ModuleList(DecoderBlock(p) for _ in range(p.decoder_layers))
        self.projection=nn.Linear(p.d_model,2)
        self.dropout=nn.Dropout(p.dropout)
    def embed(self,x,embedding):
        z=embedding(x.transpose(1,2)).transpose(1,2)
        position=torch.arange(x.shape[1],device=x.device,dtype=x.dtype)[:,None]
        frequency=torch.exp(torch.arange(0,z.shape[2],2,device=x.device,dtype=x.dtype)*(-math.log(10000.)/z.shape[2]))
        pe=z.new_zeros(x.shape[1],z.shape[2]);pe[:,0::2]=torch.sin(position*frequency);pe[:,1::2]=torch.cos(position*frequency)
        return self.dropout(z+pe)
    def forward(self,history,decoder):
        if history.ndim!=3 or history.shape[1:]!=(32,2) or decoder.shape!=(history.shape[0],24,2):
            raise ValueError('Informer requires [B,32,2] encoder and [B,24,2] decoder')
        x=self.embed(history,self.encoder_embedding)
        for index,encoder in enumerate(self.encoders):
            x=encoder(x)
            if index<len(self.distillers):x=self.distillers[index](x.transpose(1,2)).transpose(1,2)
        y=self.embed(decoder,self.decoder_embedding)
        for decoder_layer in self.decoders:y=decoder_layer(y,x)
        return self.projection(y[:,-8:])


def extract_histories(slot):
    ids,values=[],[]
    for vehicle in sorted(slot.active_vehicle_ids):
        samples=slot.position_history_by_vehicle.get(vehicle,())
        if len(samples)<32:continue
        samples=samples[-32:]
        if any(not s.valid or s.slot!=slot.slot-31+i or not math.isclose(s.time_s,slot.source_time_s-31+i,abs_tol=1e-8,rel_tol=0) for i,s in enumerate(samples)):continue
        if slot.vehicles[vehicle].vehicle_id!=vehicle:raise ValueError('Vehicle history ID does not match actual vehicle state')
        xy=slot.vehicles[vehicle].position_xy_m
        if xy is None or tuple(xy)!=(samples[-1].x_m,samples[-1].y_m):continue
        ids.append(vehicle);values.append([(s.x_m,s.y_m) for s in samples])
    return tuple(ids),np.asarray(values,dtype=np.float32).reshape(-1,32,2)


@dataclass(frozen=True)
class PositionForecast:
    control_slot: int
    history_vehicle_ids: tuple
    positions_by_vehicle: dict
    horizon: int
    status: str

    @property
    def future_slots(self):
        return tuple(self.control_slot+tau for tau in range(1,9))


def valid_forecast(slot,total_slots,history_ids,outputs):
    h=min(8,total_slots-slot.slot)
    unique_ids = set(history_ids)
    if len(unique_ids) != len(history_ids):
        raise ValueError('Prediction history vehicle IDs must be unique')
    if not unique_ids <= set(slot.active_vehicle_ids):
        raise ValueError('Prediction cannot add future/new vehicle IDs')
    positions={}
    if outputs.shape!=(len(history_ids),8,2):raise ValueError('Informer output must be [B,8,2]')
    for vehicle,xy in zip(history_ids,outputs):
        if h>0 and np.isfinite(xy[:h]).all():positions[vehicle]=tuple(tuple(float(v) for v in point) for point in xy)
    return PositionForecast(slot.slot,tuple(history_ids),positions,h if positions else 0,'predicted' if positions else 'no_valid_predictions')


class InformerPredictor:
    def __init__(self,parameters,weights_path,statistics_path,scene_id):
        self.parameters,self.weights_path,self.statistics_path,self.scene_id=parameters,weights_path,statistics_path,scene_id
        self.model=None
    def load(self):
        missing=[name for name,path in [('Informer weights',self.weights_path),('training XY statistics',self.statistics_path)] if path is None or not Path(path).is_file()]
        if missing:raise PredictionUnavailable('Missing '+', '.join(missing))
        with Path(self.statistics_path).open(encoding='utf-8') as stream:stats=json.load(stream)
        try:
            checkpoint=verified_checkpoint(self.weights_path)
        except (OSError, ValueError, KeyError, TypeError, RuntimeError) as error:
            raise PredictionUnavailable(f'Cannot verify Informer artifact: {error}') from error
        metadata=checkpoint.get('metadata',{})
        required={'model_family':'informer_xy_v1','scene_id':self.scene_id,'coordinate_frame':'model2_xy_m','history_length':32,'label_length':16,'prediction_length':8,'sample_interval_s':1,'trained':True}
        if any(metadata.get(k)!=v or stats.get(k)!=v for k,v in required.items() if k not in ('trained','model_family')) or any(metadata.get(k)!=v for k,v in required.items()):
            raise PredictionUnavailable('Prediction artifact metadata is missing or incompatible with the current scene')
        if metadata.get('training_statistics_id') is None or metadata['training_statistics_id']!=stats.get('training_statistics_id'):
            raise PredictionUnavailable('Weights and statistics are not from the same training preparation')
        if (metadata.get('statistics_file_sha256') != checkpoint_file_hash(self.statistics_path)
            or metadata.get('dataset_id') != stats.get('dataset_id') or not stats.get('dataset_id')
            or metadata.get('training_split_ids') != stats.get('training_split_ids')
            or not stats.get('training_split_ids')):
            raise PredictionUnavailable('Informer weights and frozen training provenance differ')
        completed = metadata.get('completed_epochs')
        steps = metadata.get('optimizer_steps')
        best_epoch = metadata.get('best_epoch')
        best_step = metadata.get('best_optimizer_steps')
        training = metadata.get('training_parameters', {})
        validation_mse = metadata.get('best_validation', {}).get('normalized_mse')
        hashes = stats.get('source_files_sha256', {})
        artifacts = metadata.get('dataset_artifacts', {})
        if (metadata.get('artifact_scope') != 'formal_complete_epochs'
            or any(type(value) is not int or value < 1 for value in (completed, steps, best_epoch, best_step))
            or completed != training.get('max_epochs') or best_epoch > completed or best_step > steps
            or metadata.get('selection_metric') != 'validation_normalized_mse'
            or type(validation_mse) not in (int, float) or not math.isfinite(validation_mse) or validation_mse < 0
            or metadata.get('decoder_input_length') != 24
            or metadata.get('random_seed') != self.parameters.sampling_seed):
            raise PredictionUnavailable('Informer weights require completed formal training and validation selection')
        if (not hashes.get('trajectory') or not hashes.get('generation')
            or stats.get('dataset_id') != 'grid3_10h_'+hashes['trajectory'][:12]
            or metadata.get('source_files_sha256') != hashes
            or stats.get('training_split_ids') != ['informer_train']
            or set(artifacts) != {'train', 'validate', 'test'}
            or artifacts['train'].get('sha256') != stats.get('training_array_sha256')):
            raise PredictionUnavailable('Informer checkpoint is not bound to the frozen Grid3 split bundle')
        transform = XYStatistics(stats)
        if metadata.get('architecture')!=vars(self.parameters):raise PredictionUnavailable('Informer checkpoint architecture mismatch')
        # 加载独立预测器时，临时参数初始化不能消耗缓存Actor的
        # 动作采样随机流。
        with torch.random.fork_rng(devices=[]):
            model=InformerXY(self.parameters)
            model.load_state_dict(checkpoint['state_dict'],strict=True)
        self.model=model.eval()
        self.transform=transform
        self.mean,self.scale=transform.mean,transform.scale
        self.metadata=metadata
    def predict(self,slot,total_slots):
        ids,history=extract_histories(slot)
        if not ids or slot.slot>=total_slots:return PositionForecast(slot.slot,ids,{},0,'insufficient_history_or_terminal')
        if self.model is None:self.load()
        normalized=self.transform.normalize(history)
        decoder=decoder_input(normalized)
        with torch.random.fork_rng(devices=[]),torch.no_grad():
            torch.random.default_generator.manual_seed(self.parameters.sampling_seed)
            predicted=self.transform.inverse(self.model(torch.from_numpy(normalized),torch.from_numpy(decoder)).numpy())
        return valid_forecast(slot,total_slots,ids,predicted)
