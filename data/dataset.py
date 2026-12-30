import numpy as np
import torch
from torch.utils.data import Dataset


class MultiviewDataset(Dataset):
    def __init__(self, n_views, data_views, labels, missing_rate=0.0):
        self.n_views = n_views
        self.data = data_views
        self.labels = torch.tensor(labels - np.min(labels), dtype=torch.long)
        self.n_sample = data_views[0].shape[0]
        self.missing_mask = torch.ones(self.n_sample, n_views).bool()

    def __len__(self):
        return self.n_sample

    def __getitem__(self, idx):
        views = [
            torch.tensor(self.data[v][idx].astype("float32"))
            for v in range(self.n_views)
        ]
        return (idx, views, self.missing_mask[idx], self.labels[idx])

    def complete_indices(self):
        return torch.where(self.missing_mask.sum(dim=1) == self.n_views)[0]
