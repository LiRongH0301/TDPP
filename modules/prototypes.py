import torch
import torch.nn as nn
import torch.nn.functional as F


class ViewPrototypes(nn.Module):
    def __init__(self, n_views, n_prototypes, dim):
        super().__init__()
        self.n_views = n_views
        self.prototypes = nn.ParameterList(
            [nn.Parameter(torch.randn(n_prototypes, dim)) for _ in range(n_views)]
        )
        for p in self.prototypes:
            nn.init.xavier_uniform_(p)

    def forward(self, z, view_idx, tau=0.1):
        A = F.normalize(self.prototypes[view_idx], dim=-1)
        z_norm = F.normalize(z, dim=-1)
        sim = z_norm @ A.T / tau
        return F.softmax(sim, dim=-1)

    def get_prototypes(self, view_idx):
        return self.prototypes[view_idx]
