"""Operator-run short laptop smoke using the unchanged real-image runner."""
from __future__ import annotations

import argparse
from datetime import UTC, datetime
import json
from pathlib import Path
import platform
import time

from energy_benchmark.telemetry.base import TelemetryCapability, TelemetryProvider, TelemetrySample

ROOT=Path(__file__).resolve().parents[1]


class UnvalidatedLaptopTelemetry(TelemetryProvider):
    """Boundary timestamps only until laptop sensor identities are validated."""
    @property
    def capabilities(self):
        return {k:TelemetryCapability(False,reason='Laptop sensor mapping not yet validated; Pi thermal-zone assumptions are not reused')
                for k in ('cpu_temperature','cpu_frequency','cpu_governor','cpu_utilization','ram','throttling')}

    def sample(self):
        return TelemetrySample(timestamp_monotonic_s=time.monotonic(),timestamp_utc=datetime.now(UTC).isoformat())

    def close(self): pass


def resolve_model(root: Path, config: dict, name: str) -> tuple[Path,Path]:
    from energy_benchmark.models.checkpoint import CHECKPOINT_MODELS
    if name not in CHECKPOINT_MODELS: raise ValueError('Unknown fixed checkpoint model')
    matches=[]
    for group in config['groups']:
        path=root/group['checkpoint_root']/name/'best_checkpoint.pt'
        if path.is_file(): matches.append((path,root/group['checkpoint_audit']))
    if len(matches)!=1: raise ValueError('Expected exactly one restored fixed checkpoint for model: '+name)
    return matches[0]


def run(root:Path, model_name:str, device:str, batch:int|None, warmup:int|None, iterations:int|None, threads:int|None) -> dict:
    if platform.system()!='Linux' or platform.machine() not in ('x86_64','AMD64'):
        raise ValueError('Laptop smoke requires native Linux x86_64; do not execute on the Raspberry Pi')
    import yaml
    import torch
    from energy_benchmark.benchmark.real_data import RealDataConfig,run_real_data
    from energy_benchmark.results.real_data import write_real_result
    from energy_benchmark.telemetry.system_info import SystemInfoCollector
    config=yaml.safe_load((root/'configs/laptop_smoke.yaml').read_text())
    checkpoint,audit=resolve_model(root,config,model_name)
    if device=='cuda' and not torch.cuda.is_available(): raise ValueError('CUDA requested but unavailable; no fallback')
    parameters={k:config[k] for k in ('batch_size','warmup','iterations','threads','environment_label')}
    for key,value in [('batch_size',batch),('warmup',warmup),('iterations',iterations),('threads',threads)]:
        if value is not None:parameters[key]=value
    cfg=RealDataConfig(device=device,**parameters)
    old=(torch.backends.cuda.matmul.allow_tf32,torch.backends.cudnn.allow_tf32,torch.backends.cudnn.benchmark,torch.backends.cudnn.deterministic)
    policy=config['precision_policy']
    if policy['dtype']!='float32' or policy['autocast'] is not False: raise ValueError('Only declared FP32 smoke policy is supported')
    try:
        torch.backends.cuda.matmul.allow_tf32=policy['cuda_matmul_allow_tf32']
        torch.backends.cudnn.allow_tf32=policy['cudnn_allow_tf32']
        torch.backends.cudnn.benchmark=policy['cudnn_benchmark']
        torch.backends.cudnn.deterministic=policy['cudnn_deterministic']
        with torch.autocast(device_type=device,enabled=False):
            result=run_real_data(cfg,checkpoint,audit,root/config['manifest'],root/config['binding'],root/config['dataset_root'],
                                 UnvalidatedLaptopTelemetry(),SystemInfoCollector().collect())
    finally:
        (torch.backends.cuda.matmul.allow_tf32,torch.backends.cudnn.allow_tf32,torch.backends.cudnn.benchmark,torch.backends.cudnn.deterministic)=old
    paths=write_real_result(result,root/config['output_directory']/device)
    return {'result_file':str(paths[0]),'csv_file':str(paths[1]),'statistics':result['statistics'],
            'scope':'development smoke only; no energy collection or Pi-result replacement'}


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--model',default='resnet18');p.add_argument('--device',choices=('cpu','cuda'),required=True)
    for key in ('batch-size','warmup','iterations','threads'):p.add_argument('--'+key,type=int)
    args=p.parse_args();print(json.dumps(run(ROOT,args.model,args.device,args.batch_size,args.warmup,args.iterations,args.threads),indent=2))
