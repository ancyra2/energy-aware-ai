"""Matched-work real-image rounds with passive pre-warmup temperature gating."""
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime
import math
import logging
from pathlib import Path
import statistics
import time
from uuid import uuid4

from energy_benchmark.benchmark.statistics import summarize
from energy_benchmark.benchmark.cooldown import CooldownPolicy, CooldownAborted, wait_for_temperature
from energy_benchmark.benchmark.pilot_v2 import execution_plan
from energy_benchmark.models.checkpoint import CHECKPOINT_MODELS, ORIGINAL_CHECKPOINT_MODELS
from energy_benchmark.results.real_data import write_real_result
from energy_benchmark.results.writer import write_document


logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ImagePilotOptions:
    models: tuple[str, ...] = ORIGINAL_CHECKPOINT_MODELS
    repeats: int = 3
    panel_images: int = 100
    panel_cycles: int = 1
    order_strategy: str = 'rotate'
    order_seed: int = 42
    start_temp_max: float = 58
    cooldown_seconds: float = 10
    cooldown_poll_seconds: float = 5
    cooldown_timeout_seconds: float = 600

    def __post_init__(self):
        if not self.models or len(set(self.models)) != len(self.models) or any(m not in CHECKPOINT_MODELS for m in self.models):
            raise ValueError('models must be unique supported checkpoint names')
        for key in ('repeats','panel_images','panel_cycles'):
            if type(getattr(self,key)) is not int or getattr(self,key) <= 0:
                raise ValueError(f'{key} must be a positive integer')
        if self.order_strategy not in ('fixed','rotate','random'):
            raise ValueError('Unknown order strategy')
        if type(self.order_seed) is not int or not 0 <= self.order_seed < 2**63:
            raise ValueError('order_seed must be in [0, 2**63)')
        if self.start_temp_max is None:
            raise ValueError('Controlled image pilot requires a temperature threshold')
        self.policy()
        if (type(self.cooldown_seconds) not in (int,float) or not math.isfinite(self.cooldown_seconds)
                or not 0 <= self.cooldown_seconds <= self.cooldown_timeout_seconds):
            raise ValueError('cooldown_seconds must be nonnegative and not exceed timeout')

    def policy(self):
        return CooldownPolicy(self.start_temp_max,self.cooldown_poll_seconds,self.cooldown_timeout_seconds)


def model_summary(runs: list[dict]) -> dict:
    result = {}
    for model in sorted({r['runtime_metadata']['model_name'] for r in runs}):
        group = [r for r in runs if r['runtime_metadata']['model_name']==model]
        means = [r['statistics']['mean_latency_ms'] for r in group]
        wall = sum(r['statistics']['wall_clock_measured_duration_s'] for r in group)
        forward = sum(r['statistics']['summed_inference_duration_s'] for r in group)
        phases = ('before_cooldown','before_warmup','after_warmup','after_measured')
        def range_values(values):
            values = [v for v in values if v is not None]
            return {'count':len(values),'mean':statistics.mean(values) if values else None,
                    'min':min(values) if values else None,'max':max(values) if values else None}
        temperatures = {phase:range_values([t['snapshot']['cpu_temperature_c'] for r in group
                            for t in r['telemetry'] if t['phase']==phase]) for phase in phases}
        latency = tuple(b['forward_latency_ns'] for r in group for b in r['batches'])
        pooled = asdict(summarize(latency,sum(latency),1))
        count = sum(r['statistics']['measured_images'] for r in group)
        result[model] = {'completed_repeats':len(group), 'repeat_mean_latency_ms':means,
                        'pooled_latency_ms':{k:pooled[k] for k in ('mean_latency_ms','median_latency_ms','p95_latency_ms')},
                        'temperature_c':temperatures,
                        'cooldown_duration_s':range_values([r['cooldown']['cooldown_duration_actual_s'] for r in group]),
                        'run_mean_latency_cv_percent':100*statistics.stdev(means)/statistics.mean(means) if len(means)>1 else None,
                        'mean_of_run_mean_latency_ms':statistics.mean(means),
                        'pipeline_images_per_s':count/wall, 'forward_images_per_s':count/forward,
                        'repeats':[{'run_id':r['run_id'], 'execution':r['execution'],
                                    'statistics':r['statistics'], 'cooldown':r['cooldown'],
                                    'boundary_observations':{t['phase']:t['snapshot'] for t in r['telemetry']}}
                                   for r in group]}
    return result


def run_image_pilot(config, options, paths, *, run_once, provider_factory, system_metadata,
                    sleep=time.sleep, clock=time.monotonic, scenario=None):
    if config.device != 'cpu':
        raise ValueError('Temperature-controlled Pi pilot currently requires CPU')
    if config.batch_size > options.panel_images:
        raise ValueError('batch_size exceeds panel_images')
    config = replace(config,iterations=math.ceil(options.panel_images/config.batch_size)*options.panel_cycles)
    plan = scenario.plan(options) if scenario else execution_plan(options)
    pilot_id = uuid4().hex
    started = datetime.now(UTC).isoformat()
    attempts, runs, cooldowns = [], [], []
    status, error, expected_work = 'completed', None, None
    expected_checkpoints = {}
    from energy_benchmark.benchmark.batch_pilot import MultiModelBatchScenario
    multi_model = isinstance(scenario, MultiModelBatchScenario)
    directory = paths['output_directory']
    for entry in plan:
        run_id = uuid4().hex
        attempt_started = datetime.now(UTC).isoformat()
        provider, outcome = None, None
        run_config = scenario.config_for(config, entry) if scenario else config
        logger.info('Image pilot round=%d sequence=%d model=%s',entry['round'],entry['sequence_index'],entry['model'])
        def gate():
            nonlocal outcome
            logger.info('Passive cooldown: waiting for CPU temperature <= %s C (timeout %s s)',options.start_temp_max,options.cooldown_timeout_seconds)
            outcome = wait_for_temperature(provider,options.policy(),
                        minimum_wait_s=options.cooldown_seconds if attempts else 0, sleep=sleep, clock=clock)
            logger.info('Temperature gate passed after %.2f s',outcome.record.cooldown_duration_actual_s)
            return outcome
        try:
            provider = provider_factory()
            result = run_once(run_config,paths['checkpoint_root']/entry['model']/'best_checkpoint.pt',
                              paths['checkpoint_audit'],paths['manifest'],paths['binding'],paths['dataset_root'],
                              provider,system_metadata,before_warmup=gate,panel_images=options.panel_images)
            if outcome is None:
                raise RuntimeError('Runner skipped temperature gate')
            work = [[b['sample_ids'], b['batch_size_actual']] for b in result['batches']]
            if scenario:
                scenario.validate_result(result, run_config, options)
                if result['runtime_metadata']['model_name'] != entry['model']:
                    raise ValueError('Runner returned the wrong model')
                checkpoint = result['runtime_metadata']['checkpoint_sha256']
                if expected_checkpoints.setdefault(entry['model'], checkpoint) != checkpoint:
                    raise ValueError('Checkpoint changed within a model across runs')
                work = [sample for b in result['batches'] for sample in b['sample_ids']]
            if (result['statistics']['measured_images'] != options.panel_images*options.panel_cycles
                    or result['dataset']['unique_measured_images'] != options.panel_images):
                raise ValueError('Incomplete requested panel coverage')
            if expected_work is None:
                expected_work = (result['dataset']['manifest_sha256'],work)
            elif expected_work != (result['dataset']['manifest_sha256'],work):
                raise ValueError('Models/repeats did not process identical ordered batches or image sequences')
            result.update(run_id=run_id, pilot_id=pilot_id, execution=entry)
            if scenario:
                result['schema_version'] = '1.3' if multi_model else '1.2'
                result['batch_protocol'] = asdict(scenario)
            path, csv_path = write_real_result(result,directory)
            runs.append(result)
            attempt_status = 'completed'
        except (Exception,KeyboardInterrupt) as exc:
            if isinstance(exc,CooldownAborted):
                outcome = exc.outcome
                status = 'aborted'
            else:
                status = 'interrupted' if isinstance(exc,KeyboardInterrupt) else 'failed'
            attempt_status = status
            error = f'{type(exc).__name__}: {exc}'
            failure = {'schema_version':'1.0','result_type':'image_pilot_attempt','status':status,
                       'run_id':run_id,'pilot_id':pilot_id,'execution':entry,'error':error,
                       'requested_config':asdict(run_config),'started_at_utc':attempt_started,
                       'cooldown':asdict(outcome.record) if outcome else None,
                       'telemetry':[asdict(outcome.before),asdict(outcome.final)] if outcome else [],'statistics':None}
            if scenario:
                failure.update(schema_version='1.2' if multi_model else '1.1', batch_protocol=asdict(scenario))
            path = write_document(failure,directory,attempt_started,entry['model']+'_'+status)
            csv_path = None
        finally:
            if provider is not None:
                provider.close()
        cooldowns.append(asdict(outcome.record) if outcome else None)
        attempts.append({**entry,'run_id':run_id,'status':attempt_status,'result_file':str(path),
                         'csv_file':str(csv_path) if csv_path else None})
        # Persist progress after each attempt, including failures/interruption.
        summary = {'schema_version':'1.0','result_type':'real_image_pilot','pilot_id':pilot_id,
                   'started_at_utc':started,'status':status if status!='completed' or len(attempts)==len(plan) else 'in_progress',
                   'error':error,'options':asdict(options),'config':asdict(config),
                   'planned_execution_order':plan,'execution_order':attempts,
                   'completed_run_count':len(runs),'not_started_run_count':len(plan)-len(attempts),
                   'aborted_run_count':sum(a['status']=='aborted' for a in attempts),
                   'failed_run_count':sum(a['status']=='failed' for a in attempts),
                   'total_cooldown_time_s':sum(c['cooldown_duration_actual_s'] for c in cooldowns if c),
                   'temperature_threshold_violations':sum(c['cooldown_threshold_met'] is False for c in cooldowns if c),
                   'models':model_summary(runs) if scenario is None else {},
                   'notes':['Same saved-test prefix and full panel cycles for every model/repeat; no duration stopping.',
                            'Equal work does not mean equal elapsed time or thermal exposure.',
                            'Gate after model/manifest setup, before warm-up; image preparation remains part of the data pipeline.',
                            'Frequency/utilization snapshots are boundary observations, not interval averages.',
                            'CV uses sample standard deviation of run means; null with fewer than two repeats.',
                            'Development pilot only. Six local accuracy evaluations remain deferred.']}
        if scenario:
            summary.update(result_type='real_image_multi_model_batch_pilot' if multi_model else 'real_image_batch_pilot', batch_protocol=asdict(scenario),
                           conditions=scenario.summary(runs))
            del summary['models']
            summary['config'] = {k:v for k,v in asdict(config).items()
                                 if k not in ('batch_size','warmup','iterations')}
            summary['definitions'] = {
                'conditions': 'Grouped by model and batch size; completed runs only.',
                'amortized_forward_ms_per_image': 'Summed forward milliseconds / actual images; not individual image response latency.',
                'ratios': 'Each run throughput / same-round batch-1 throughput; null if baseline incomplete.',
                'warmup': 'Same first warmup_images panel images; forward calls = warmup_images / batch_size.',
                'telemetry': 'Boundary frequency/utilization observations, not interval time averages; RAM is not peak memory.'}
            summary['notes'][0] = 'Same flattened saved-test image sequence across batch conditions; batch grouping differs; no duration stopping.'
            summary['notes'].append('Matched flattened image order across batches; equal-image warm-up; batch latency is not image latency.')
        summary_path = write_document(summary,directory,started,
                                      'multi_model_batch_summary' if multi_model else 'batch_pilot_summary' if scenario else 'image_pilot_summary')
        if status != 'completed': break
    logger.info('Image pilot %s summary: %s',summary['status'],summary_path)
    return summary, summary_path
