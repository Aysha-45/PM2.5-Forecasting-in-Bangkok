"""FedAvg only -- ALL learnable parameters are shared/averaged, no personalization.

Uses named_parameters() (never state_dict()) so any future buffers are never
accidentally averaged.
"""

import torch


def get_param_dict(model):
    return {name: p.detach().clone() for name, p in model.named_parameters()}


def set_param_dict(model, param_dict):
    with torch.no_grad():
        for name, p in model.named_parameters():
            p.copy_(param_dict[name])


def fedavg_aggregate(param_dicts, weights=None):
    """param_dicts: list of {name: tensor}, one per client, identical keys/shapes.
    weights: optional per-client weights (e.g. proportional to n_train); defaults
    to equal 1/n average."""
    n = len(param_dicts)
    if weights is None:
        weights = [1.0 / n] * n
    else:
        total = sum(weights)
        weights = [w / total for w in weights]

    keys = param_dicts[0].keys()
    for pd in param_dicts[1:]:
        assert pd.keys() == keys, "all clients must share identical parameter names/shapes"
    return {name: sum(w * pd[name] for w, pd in zip(weights, param_dicts)) for name in keys}
