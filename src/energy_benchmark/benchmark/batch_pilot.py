"""Equal-image batch conditions using the established image-pilot lifecycle."""
from dataclasses import dataclass, replace
from typing import Any

from energy_benchmark.benchmark.image_pilot import ImagePilotOptions, model_summary
from energy_benchmark.benchmark.real_data import RealDataConfig


@dataclass(frozen=True)
class BatchScenario:
    batch_sizes: tuple[int, ...] = (1, 2, 4)
    warmup_images: int = 40

    def __post_init__(self) -> None:
        if (not self.batch_sizes or any(type(b) is not int or b <= 0 for b in self.batch_sizes)
                or len(set(self.batch_sizes)) != len(self.batch_sizes) or 1 not in self.batch_sizes):
            raise ValueError('batch_sizes must be unique positive integers including baseline 1')
        if type(self.warmup_images) is not int or self.warmup_images <= 0:
            raise ValueError('warmup_images must be a positive integer')
        if any(self.warmup_images % b for b in self.batch_sizes):
            raise ValueError('warmup_images must be divisible by every batch size')

    def plan(self, options: ImagePilotOptions) -> list[dict[str, Any]]:
        if len(options.models) != 1 or options.order_strategy != 'rotate':
            raise ValueError('Batch pilot requires one model and rotated batch rounds')
        if self.warmup_images > options.panel_images or any(options.panel_images % b for b in self.batch_sizes):
            raise ValueError('Panel must contain warm-up images and divide exactly into every batch size')
        plan = []
        for repeat in range(1, options.repeats + 1):
            offset = (repeat - 1) % len(self.batch_sizes)
            for batch in self.batch_sizes[offset:] + self.batch_sizes[:offset]:
                plan.append(dict(round=repeat, repeat_index=repeat, sequence_index=len(plan)+1,
                                 model=options.models[0], batch_size=batch,
                                 warmup=self.warmup_images//batch,
                                 iterations=options.panel_images//batch*options.panel_cycles))
        return plan

    def config_for(self, config: RealDataConfig, entry: dict) -> RealDataConfig:
        return replace(config, **{k: entry[k] for k in ('batch_size', 'warmup', 'iterations')})

    def validate_result(self, result: dict, config: RealDataConfig, options: ImagePilotOptions) -> None:
        if result['runtime_metadata']['config'] != config.__dict__:
            raise ValueError('Runner configuration differs from requested batch scenario')
        batches = result['batches']
        expected = result['dataset']['panel_sample_ids'] * options.panel_cycles
        actual = [sample for batch in batches for sample in batch['sample_ids']]
        if (len(batches) != config.iterations or actual != expected
                or any(b['batch_size_actual'] != config.batch_size or len(b['sample_ids']) != config.batch_size for b in batches)):
            raise ValueError('Batch scenario did not process the exact ordered panel with full batches')
        result['statistics']['amortized_forward_ms_per_image'] = (
            1000 * result['statistics']['summed_inference_duration_s'] / len(actual))

    def summary(self, runs: list[dict]) -> dict:
        conditions = {}
        for batch in self.batch_sizes:
            group = [r for r in runs if r['execution']['batch_size'] == batch]
            if not group:
                continue
            model = group[0]['runtime_metadata']['model_name']
            summary = model_summary(group)[model]
            summary.update(model_name=model, batch_size=batch)
            images = sum(r['statistics']['measured_images'] for r in group)
            summary['amortized_forward_ms_per_image'] = 1000 * sum(
                r['statistics']['summed_inference_duration_s'] for r in group) / images
            ratios = []
            for run in group:
                baseline = next((r for r in runs if r['execution']['batch_size'] == 1
                                 and r['execution']['round'] == run['execution']['round']), None)
                ratios.append({'round': run['execution']['round'], 'run_id': run['run_id'],
                               'baseline_run_id': baseline['run_id'] if baseline else None,
                               **{key+'_ratio_to_batch_1': run['statistics'][key]/baseline['statistics'][key]
                                  if baseline else None for key in ('forward_images_per_s', 'pipeline_images_per_s')}})
            summary['within_round_throughput_ratios'] = ratios
            conditions[f'{model}/batch_{batch}'] = summary
        return conditions


@dataclass(frozen=True)
class MultiModelBatchScenario(BatchScenario):
    """Interleaved waves; the default configuration matches the published 72-run plan."""

    def plan(self, options: ImagePilotOptions) -> list[dict[str, Any]]:
        if options.order_strategy != 'rotate':
            raise ValueError('Multi-model batch pilot requires rotated waves')
        if self.warmup_images > options.panel_images or any(options.panel_images % b for b in self.batch_sizes):
            raise ValueError('Panel must contain warm-up images and divide exactly into every batch size')
        plan = []
        for r in range(options.repeats):
            for wave in range(len(self.batch_sizes)):
                for position in range(len(options.models)):
                    index = (position + len(self.batch_sizes)*r + wave) % len(options.models)
                    batch = self.batch_sizes[(index + r + wave) % len(self.batch_sizes)]
                    plan.append(dict(sequence_index=len(plan)+1, round=r+1, wave=wave+1,
                                     position_in_wave=position+1, model=options.models[index],
                                     batch_size=batch, repeat_index=r+1,
                                     warmup=self.warmup_images//batch,
                                     iterations=options.panel_images//batch*options.panel_cycles))
        return plan

    def summary(self, runs: list[dict]) -> dict:
        conditions = {}
        for model in sorted({r['runtime_metadata']['model_name'] for r in runs}):
            conditions.update(super().summary([r for r in runs if r['runtime_metadata']['model_name']==model]))
        return conditions
