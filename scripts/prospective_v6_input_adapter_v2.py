"""Private six-CNN input adapter; historical validators/loops stay untouched."""
from types import FunctionType

from energy_benchmark.models.prospective_v6 import load_checkpoint, require


def bind(function, **overrides):
    result = FunctionType(function.__code__, {**function.__globals__, **overrides},
                          function.__name__, function.__defaults__, function.__closure__)
    result.__kwdefaults__ = dict(function.__kwdefaults__ or {})
    return result


def image_class_for_metadata(accepted):
    """Use metadata already accepted by the strict hash/topology loader.

    Keep the original image constructor and transform code objects. Only their
    private validator binding changes; no generic allowlist expansion occurs.
    """
    from copy import deepcopy
    from energy_benchmark.data.colab import evaluation_transform
    from energy_benchmark.data.test_images import TestImages
    accepted = deepcopy(accepted)

    def validate(metadata):
        require(metadata == accepted, 'Image metadata differs from strictly loaded checkpoint')

    transform = bind(evaluation_transform, validate_metadata=validate)

    class ProspectiveImages(TestImages):
        __init__ = bind(TestImages.__init__, evaluation_transform=transform)

    return ProspectiveImages


def real_data_adapter(loader=load_checkpoint):
    from energy_benchmark.benchmark.real_data import run_real_data
    # A separate binding per invocation prevents metadata leakage between models.
    def run(*args, **kwargs):
        accepted = {}

        def strict_loader(*a, **k):
            loaded = loader(*a, **k)
            accepted['metadata'] = loaded.metadata
            return loaded

        def images(*a, **k):
            require('metadata' in accepted, 'Strict checkpoint loading must precede images')
            return image_class_for_metadata(accepted['metadata'])(*a, **k)

        return bind(run_real_data, load_checkpoint=strict_loader, TestImages=images)(*args, **kwargs)
    return run
