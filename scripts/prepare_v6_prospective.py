"""V6 meta-device topology validation only. The historical forecast pipeline is unavailable."""


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def build_model(checkpoint):
    import torch
    import timm
    require(timm.__version__ == checkpoint['timm_version'] == '1.0.30', 'Exact timm version required')
    kwargs = checkpoint['model_builder_kwargs']
    require(kwargs == {'pretrained': False, 'num_classes': 10, 'in_chans': 3}, 'Unexpected builder kwargs')
    with torch.device('meta'):
        model = timm.create_model(checkpoint['timm_model_id'], **kwargs)
    expected = model.state_dict()
    actual = checkpoint['state_dict']
    require(set(expected) == set(actual), 'State keys differ from original timm topology')
    require(all(expected[k].shape == actual[k].shape and expected[k].dtype == actual[k].dtype
                and actual[k].device.type == 'meta' for k in expected), 'State shape/dtype mismatch')
    model.load_state_dict(actual, strict=True, assign=True)
    return model.eval()


if __name__ == "__main__":
    raise SystemExit("Only the topology validator is available. Historical inputs and forecast preparation are excluded.")
