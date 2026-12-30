"""Versioned timm graph frontend; unchanged V4/V6 feature counting downstream.

No fusion, reparameterization, numerical inference or runtime measurement.
"""
from collections import Counter
import math
import torch
from torch.fx import Tracer, GraphModule
from torch.fx.passes.shape_prop import ShapeProp
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_flatten
from audit_pi_operation_scope import category, literal, module_config, tensor_metadata

FRONTEND_VERSION = 'v6-timm-meta-frontend-v1'


class MetaOnly(TorchDispatchMode):
    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        def check(value):
            if any(isinstance(t, torch.Tensor) and t.device.type != 'meta'
                   for t in tree_flatten(value)[0]):
                raise ValueError('Numerical tensor rejected by meta-only graph frontend')
        check((args, kwargs))
        if kwargs.get('device') is not None and torch.device(kwargs['device']).type != 'meta':
            raise ValueError('Non-meta allocation rejected')
        result = func(*args, **kwargs)
        check(result)
        return result


class StaticTracer(Tracer):
    def is_leaf_module(self, module, name):
        # timm.layers.Linear is nn.Linear with exactly F.linear in eager mode.
        # Keeping it a leaf preserves the same Conv/Linear boundary as old graphs.
        if isinstance(module, (torch.nn.Conv2d, torch.nn.Linear)):
            return True
        return super().is_leaf_module(module, name)


def resolved_category(node, module):
    original = category(node, module)
    if original != 'unclassified':
        return original, None
    if node.op == 'call_function' and node.target is torch.split:
        # split, like the already-excluded chunk, is a tensor layout/view operation.
        # No additional arithmetic or logical visits are introduced.
        return 'layout', 'torch.split: excluded view/layout, matching existing chunk convention'
    if node.op == 'call_function' and node.target is torch.nn.functional.dropout:
        training = node.kwargs.get('training', node.args[2] if len(node.args) > 2 else True)
        if training is False:
            return 'eval_identity', 'functional dropout with literal training=False: eval identity'
    return original, None


def inspect_timm_graph(model):
    if model.training or any(t.device.type != 'meta' for t in (*model.parameters(), *model.buffers())):
        raise ValueError('An eval model entirely on meta is required')
    with torch.device('meta'), MetaOnly(), torch.inference_mode():
        graph = GraphModule(model, StaticTracer().trace(model))
        ShapeProp(graph).propagate(torch.empty((1, 3, 224, 224), device='meta', dtype=torch.float32))
    records = []
    resolutions = []
    for node in graph.graph.nodes:
        if node.op not in {'call_module', 'call_function', 'call_method'}:
            continue
        module = graph.get_submodule(node.target) if node.op == 'call_module' else None
        inputs = [{'node': arg.name, 'tensors': tensor_metadata(arg.meta.get('tensor_meta')),
                   'parameter_or_constant': arg.op == 'get_attr'} for arg in node.all_input_nodes]
        outputs = tensor_metadata(node.meta.get('tensor_meta'))
        group, resolution = resolved_category(node, module)
        concrete = type(module).__module__ + '.' + type(module).__qualname__ if module is not None else None
        canonical = ('Conv2d' if isinstance(module, torch.nn.Conv2d) else
                     'Linear' if isinstance(module, torch.nn.Linear) else
                     type(module).__name__ if module is not None else None)
        record = {'node': node.name, 'graph_kind': node.op,
                  'target': str(node.target) if module is not None or node.op == 'call_method' else
                  f"{getattr(node.target, '__module__', '')}.{getattr(node.target, '__name__', str(node.target))}",
                  'module_type': canonical, 'concrete_module_type': concrete,
                  'category': group, 'inputs': inputs, 'outputs': outputs,
                  'args': literal(node.args), 'kwargs': literal(node.kwargs),
                  'module_config': module_config(module), 'conv_linear_macs': 0,
                  'conv_linear_activation_io_elements': 0}
        if isinstance(module, (torch.nn.Conv2d, torch.nn.Linear)):
            if len(outputs) != 1 or len(inputs) != 1:
                raise ValueError('Unexpected counted module graph')
            factor = module.in_features if isinstance(module, torch.nn.Linear) else (
                module.in_channels // module.groups * math.prod(module.kernel_size))
            record['conv_linear_macs'] = outputs[0]['elements'] * factor
            record['conv_linear_activation_io_elements'] = outputs[0]['elements'] + inputs[0]['tensors'][0]['elements']
        if resolution:
            resolutions.append({'node': node.name, 'target': record['target'], 'resolution': resolution})
        if canonical == 'Linear' and concrete != 'torch.nn.modules.linear.Linear':
            resolutions.append({'node': node.name, 'target': record['target'],
                                'resolution': 'nn.Linear subclass retained as a counted leaf', 'concrete_type': concrete})
        records.append(record)
    output = next(n for n in graph.graph.nodes if n.op == 'output')
    result = {'nodes': records, 'category_counts': dict(sorted(Counter(r['category'] for r in records).items())),
              'graph_call_count': len(records),
              'conv_linear_macs_per_image': sum(r['conv_linear_macs'] for r in records),
              'activation_io_elements_per_image': sum(r['conv_linear_activation_io_elements'] for r in records),
              'outputs': tensor_metadata(output.meta.get('tensor_meta'))}
    return result, resolutions
