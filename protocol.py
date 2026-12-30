import random


def observation_mask(n_views, n_samples, missing_rate, seed):
    import torch

    if n_views < 2 or not 0 <= missing_rate <= 1:
        raise ValueError("Expected at least two views and a missing rate in [0,1]")
    mask = torch.ones(n_samples, n_views, dtype=torch.bool)
    if missing_rate == 0:
        return mask
    generator = torch.Generator().manual_seed(seed)
    n_complete = int(n_samples * (1 - missing_rate))
    for index in range(n_complete, n_samples):
        if n_views == 2:
            missing = torch.randint(0, n_views, (1,), generator=generator).item()
        else:
            n_missing = torch.randint(1, n_views, (1,), generator=generator).item()
            missing = torch.randperm(n_views, generator=generator)[:n_missing]
        mask[index, missing] = False
    return mask[torch.randperm(n_samples, generator=generator)]


def make_run_datasets(config, raw_views, labels, mask_seed):
    import numpy as np
    from sklearn.preprocessing import StandardScaler
    from data import MultiviewDataset

    mask = observation_mask(config.n_views, len(labels), config.missing_rate, mask_seed)
    views = []
    for i, x in enumerate(raw_views):
        keep = mask[:, i].numpy()
        v = np.zeros_like(x)
        v[keep] = StandardScaler(copy=False).fit_transform(x[keep].astype(np.float64))
        views.append(v)
    teacher = MultiviewDataset(config.n_views, [v.copy() for v in views], labels)
    student = MultiviewDataset(config.n_views, views, labels)
    teacher.missing_mask = mask.clone()
    student.missing_mask = mask
    return (teacher, student, student.complete_indices(), None)


def seed_everything(seed):
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
