from contextlib import contextmanager
import torch
import torch.nn as nn


def resample_complete_masks(mask, probability=0.5, cardinality="uniform"):
    if not 0 <= probability <= 1:
        raise ValueError("Masking probability must lie in [0, 1]")
    if cardinality not in ("uniform", "single"):
        raise ValueError("Mask cardinality must be uniform or single")
    augmented = mask.clone()
    views = mask.shape[1]
    if views < 2 or probability <= 0:
        return augmented
    for i in mask.all(dim=1).nonzero(as_tuple=True)[0]:
        if torch.rand((), device=mask.device) < probability:
            q = (
                int(torch.randint(1, views, (), device=mask.device))
                if cardinality == "uniform"
                else 1
            )
            hidden = torch.randperm(views, device=mask.device)[:q]
            augmented[i, hidden] = False
    return augmented


@contextmanager
def singleton_batchnorm(module, batch_size):
    changed = []
    if batch_size == 1:
        for child in module.modules():
            if isinstance(child, nn.BatchNorm1d) and child.training:
                changed.append(child)
                child.training = False
    try:
        yield
    finally:
        for child in changed:
            child.training = True
