"""YAML configuration and CLI adapter for real-image inference."""
from pathlib import Path
import json
import logging
import pickle

from energy_benchmark.models.checkpoint import CHECKPOINT_MODELS


def add_parser(subparsers, *, accuracy=False, pilot=False, batch=False, multi_batch=False):
    batch = batch or multi_batch
    pilot = pilot or batch
    command = 'pilot-model-batches' if multi_batch else 'pilot-batches' if batch else 'pilot-images' if pilot else ('evaluate-images' if accuracy else 'infer-images')
    config_name = 'multi_model_batch_pilot' if multi_batch else 'batch_pilot' if batch else 'image_pilot' if pilot else ('accuracy' if accuracy else 'real_data')
    parser = subparsers.add_parser(command, help='Fixed-checkpoint image workloads; no energy',
                                   **({'allow_abbrev': False} if batch else {}))
    parser.add_argument('--config', dest='real_config', type=Path, default=Path(f'configs/{config_name}.yaml'))
    parser.add_argument('--model', choices=CHECKPOINT_MODELS) if not pilot else parser.add_argument('--models')
    numeric = ('batch-size', 'threads') if accuracy else ('batch-size','warmup','threads')
    if not accuracy and not pilot:
        numeric += ('iterations',)
    if batch:
        numeric = ('threads', 'warmup-images')
        parser.add_argument('--batch-sizes', help='Comma-separated batch sizes including 1')
    for name in numeric:
        parser.add_argument('--'+name,type=int)
    parser.add_argument('--device', choices=('cpu','cuda'))
    parser.add_argument('--environment-label')
    for name in ('checkpoint-root', 'dataset-root', 'manifest', 'binding', 'checkpoint-audit', 'output-directory'):
        parser.add_argument('--'+name, type=Path)
    if pilot:
        for name in ('repeats','panel-images','panel-cycles','order-seed'):
            parser.add_argument('--'+name,type=int)
        for name in ('start-temp-max','cooldown-seconds','cooldown-poll-seconds','cooldown-timeout-seconds'):
            parser.add_argument('--'+name,type=float)
        parser.add_argument('--order-strategy',choices=('rotate','random','fixed'))
        parser.add_argument('--dry-run',action='store_true',help='Print resolved plan; do not load models or run inference')


def run_command(args, parser):
    import yaml
    from energy_benchmark.benchmark.real_data import RealDataConfig, run_real_data
    from energy_benchmark.results.real_data import write_real_result
    from energy_benchmark.telemetry.raspberry_pi import RaspberryPiTelemetryProvider
    from energy_benchmark.telemetry.system_info import SystemInfoCollector

    if args.config is not None:
        parser.error(f'Put --config after {args.command}')
    from energy_benchmark.benchmark.accuracy import AccuracyConfig, evaluate_accuracy
    from energy_benchmark.results.real_data import write_accuracy_result
    from energy_benchmark.benchmark.image_pilot import ImagePilotOptions, run_image_pilot
    from energy_benchmark.benchmark.pilot_v2 import execution_plan
    is_multi_batch = args.command == 'pilot-model-batches'
    is_batch = args.command in ('pilot-batches', 'pilot-model-batches')
    is_pilot = is_batch or args.command == 'pilot-images'
    from energy_benchmark.benchmark.batch_pilot import BatchScenario, MultiModelBatchScenario
    config_type = AccuracyConfig if args.command == 'evaluate-images' else RealDataConfig
    paths = ('checkpoint_root','dataset_root','manifest','binding','checkpoint_audit','output_directory')
    options = tuple(k for k in config_type.__dataclass_fields__ if not (is_pilot and k == 'iterations'))
    extra = tuple(ImagePilotOptions.__dataclass_fields__) if is_pilot else ('model',)
    if is_batch:
        options = tuple(k for k in options if k not in ('batch_size', 'warmup'))
    scenario_keys = ('batch_sizes', 'warmup_images') if is_batch else ()
    try:
        values = yaml.safe_load(args.real_config.read_text())
        if not isinstance(values, dict) or set(values) != set(paths + options + extra + scenario_keys):
            raise ValueError('Real-data YAML must contain exactly the documented keys')
        resolved = {}
        for name in paths:
            override = getattr(args, name)
            if override is not None:
                resolved[name] = override.resolve()
            else:
                if not isinstance(values[name], str) or not values[name]:
                    raise ValueError(f'{name} must be a nonempty path')
                resolved[name] = (args.real_config.resolve().parent / values[name]).resolve()
        if is_pilot:
            chosen = {k: getattr(args,k) if getattr(args,k) is not None else values[k] for k in extra}
            chosen['models'] = tuple(chosen['models'].split(',')) if isinstance(chosen['models'],str) else tuple(chosen['models'])
            pilot_options = ImagePilotOptions(**chosen)
            model = pilot_options.models[0]
        else:
            model = args.model or values['model']
        if model not in CHECKPOINT_MODELS:
            raise ValueError('Unknown model')
        scenario = None
        if is_batch:
            batch_values = {k: getattr(args,k) if getattr(args,k) is not None else values[k] for k in scenario_keys}
            sizes = batch_values['batch_sizes']
            batch_values['batch_sizes'] = tuple(int(b.strip()) for b in sizes.split(',')) if isinstance(sizes,str) else tuple(sizes)
            scenario = (MultiModelBatchScenario if is_multi_batch else BatchScenario)(**batch_values)
            scenario.plan(pilot_options)
        config = config_type(**{k: getattr(args,k) if getattr(args,k) is not None else values[k] for k in options})
        # Results must not modify the dataset or model bundle directories.
        for source in ('checkpoint_root','dataset_root'):
            if resolved['output_directory'].is_relative_to(resolved[source]):
                raise ValueError('Output directory must be outside dataset/checkpoint root')
        logging.basicConfig(level=logging.INFO, format='%(levelname)s %(name)s: %(message)s')
        if is_pilot:
            if config.device != 'cpu' or config.batch_size > pilot_options.panel_images:
                raise ValueError('Pi pilot requires CPU and batch_size <= panel_images')
            accepted = json.loads(resolved['binding'].read_text())
            if pilot_options.panel_images > accepted['counts']['test']:
                raise ValueError('panel_images exceeds accepted test set')
            if args.dry_run and scenario:
                print(json.dumps({'status':'planned_only','config':{k:v for k,v in config.__dict__.items() if k not in ('batch_size','warmup','iterations')},
                                  'options':pilot_options.__dict__, 'batch_protocol':scenario.__dict__,
                                  'execution_order':scenario.plan(pilot_options)},indent=2))
                return 0
            if args.dry_run:
                print(json.dumps({'status':'planned_only','config': {**config.__dict__, 'iterations':
                    ((pilot_options.panel_images + config.batch_size - 1)//config.batch_size)*pilot_options.panel_cycles},
                    'options':pilot_options.__dict__,'execution_order':execution_plan(pilot_options)},indent=2))
                return 0
            summary, path = run_image_pilot(config,pilot_options,resolved,run_once=run_real_data,
                provider_factory=RaspberryPiTelemetryProvider,system_metadata=SystemInfoCollector().collect(), scenario=scenario)
            print(json.dumps({'summary_file':str(path),'status':summary['status'],
                              'completed_run_count':summary['completed_run_count'],
                              'aborted_run_count':summary['aborted_run_count']},indent=2))
            return 0 if summary['status']=='completed' else 2
        if args.command == 'evaluate-images':
            result = evaluate_accuracy(config, resolved['checkpoint_root']/model/'best_checkpoint.pt',
                                       resolved['checkpoint_audit'], resolved['manifest'], resolved['binding'],
                                       resolved['dataset_root'], SystemInfoCollector().collect())
            json_path, csv_path = write_accuracy_result(result, resolved['output_directory'])
        else:
            provider = RaspberryPiTelemetryProvider()
            try:
                result = run_real_data(config, resolved['checkpoint_root']/model/'best_checkpoint.pt',
                                       resolved['checkpoint_audit'], resolved['manifest'], resolved['binding'],
                                       resolved['dataset_root'], provider, SystemInfoCollector().collect())
            finally:
                provider.close()
            json_path,csv_path = write_real_result(result, resolved['output_directory'])
    except (OSError, ValueError, RuntimeError, ImportError, KeyError, TypeError, pickle.UnpicklingError, yaml.YAMLError) as exc:
        parser.error(str(exc))
    summary = {'result_file': str(json_path), 'csv_file': str(csv_path), 'run_id': result['run_id']}
    if args.command == 'evaluate-images':
        summary['metrics'] = {k: result['metrics'][k] for k in ('evaluated_images', 'accuracy', 'macro_f1')}
        summary['colab_comparison'] = result['colab_comparison']
    else:
        summary['statistics'] = result['statistics']
    print(json.dumps(summary, indent=2))
    return 0
