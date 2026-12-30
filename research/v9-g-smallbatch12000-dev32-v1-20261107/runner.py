"""Route only registered DEV checkpoints to their original strict loaders."""
from pathlib import Path
import importlib.util

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('small32_runner_experiment', HERE/'experiment.py')
exp = importlib.util.module_from_spec(spec); spec.loader.exec_module(exp)
frozen = exp.load('small32_frozen_G_runtime', exp.BASE/'runtime.py')

def route(path, checkpoints):
    path = Path(path).resolve()
    matches = [m for m, cp in checkpoints.items() if (exp.ROOT/cp['path']).resolve() == path]
    exp.require(len(matches) == 1 and matches[0] in exp.models()
                and matches[0] not in exp.HOLD, 'Checkpoint outside registered32 DEV allowlist')
    name = matches[0]
    exp.require(exp.sha(path) == checkpoints[name]['sha256'], 'Checkpoint bytes differ')
    return name

def load_checkpoint(path, *, device, checkpoints):
    name = route(path, checkpoints)
    if name in exp.DEV:
        return frozen.load_checkpoint(path, device=device, allowed=exp.DEV)
    from energy_benchmark.models.prospective_v6 import NAMES, load_checkpoint as six_loader
    if name in NAMES:
        return six_loader(path, device=device)
    from energy_benchmark.models.checkpoint import load_checkpoint as old_loader
    return old_loader(path, device=device)

def acquire(plan, entry, directory, root=exp.ROOT):
    exp.require(Path(root).resolve() == exp.ROOT and tuple(plan['models']) == exp.models()
                and set(plan['checkpoints']) == set(exp.models())
                and entry['model'] in exp.models() and entry['model'] not in exp.HOLD,
                'Only the fixed32 DEV execution grid is enabled')
    exp.require(entry['checkpoint_sha256'] == plan['checkpoints'][entry['model']]['sha256']
                and plan['dataset'] == 'g_short' and plan['stage'] == 'main'
                and entry['batch_size'] in (1, 2, 4)
                and plan['workload']['measured_images'] == 12000
                and plan['workload']['panel_images'] == 100
                and plan['workload']['panel_cycles'] == 120
                and plan['workload']['warmup_images'] == 40
                and entry['processed_images'] == entry['measured_images'] == 12000
                and entry['iterations']*entry['batch_size'] == 12000
                and entry['warmup']*entry['batch_size'] == 40, 'Acquisition work/identity differs')
    from prospective_v6_input_adapter_v2 import real_data_adapter
    adapter = real_data_adapter(lambda path, *, device:
                                load_checkpoint(path, device=device, checkpoints=plan['checkpoints']))
    # Exact existing G acquisition code object, collector and real-data loop.
    # Only the external version label and strict model-loader routing differ.
    return exp.bind(frozen.acquire_g, VERSION=exp.VERSION)(plan, entry, Path(directory), adapter)
