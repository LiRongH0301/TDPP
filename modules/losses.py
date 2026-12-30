import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class InfoNCELoss(nn.Module):
    def __init__(self, temperature=0.5):
        super().__init__()
        self.tau = temperature

    def forward(self, z_q_list, z_k_list=None):
        if z_k_list is None:
            z_k_list = z_q_list
        V = len(z_q_list)
        loss = 0.0
        n_pairs = 0
        for u in range(V):
            for v in range(V):
                if u == v:
                    continue
                z_u = F.normalize(z_q_list[u], dim=-1)
                z_v = F.normalize(z_k_list[v], dim=-1)
                sim = z_u @ z_v.T / self.tau
                pos = sim.diag().view(-1, 1)
                log_prob = pos - torch.logsumexp(sim, dim=-1, keepdim=True)
                loss += -log_prob.mean()
                n_pairs += 1
        return loss / n_pairs


class DECLoss(nn.Module):
    def forward(self, q, centroids, z):
        z_norm = F.normalize(z, dim=-1)
        c_norm = F.normalize(centroids, dim=-1)
        dist = torch.cdist(z_norm, c_norm) ** 2
        q_new = (1 + dist) ** (-1)
        q_new = q_new / q_new.sum(dim=-1, keepdim=True).clamp_min(1e-08)
        f = q_new.sum(dim=0)
        p = q_new**2 / f.clamp_min(1e-08)
        p = p / p.sum(dim=-1, keepdim=True).clamp_min(1e-08)
        return F.kl_div(q_new.log(), p.detach(), reduction="batchmean")


class AlignLoss(nn.Module):
    def forward(self, prototypes, centroids):
        c_detach = centroids.detach()
        loss = 0.0
        for A in prototypes:
            loss += F.mse_loss(A, c_detach)
        return loss


class FeatureDistillLoss(nn.Module):
    def forward(self, z_stu_list, z_tch_list):
        loss = 0.0
        for z_s, z_t in zip(z_stu_list, z_tch_list):
            z_s_norm = F.normalize(z_s, dim=-1)
            loss += F.mse_loss(z_s_norm, z_t.detach())
        return loss / len(z_stu_list)


class QualityGatedDistillLoss(nn.Module):
    def __init__(self, tau_q=0.5, tau_omega=1.0, k=20):
        super().__init__()
        self.tau_q = tau_q
        self.tau_omega = tau_omega
        self.k = k

    @torch.no_grad()
    def compute_quality_weights(self, z_tch_list):
        N, V, _d = (z_tch_list[0].shape[0], len(z_tch_list), z_tch_list[0].shape[1])
        device = z_tch_list[0].device
        z_fuse = torch.cat(z_tch_list, dim=-1)
        k_eff = min(self.k, max(1, int(N * 0.01)))
        k_eff = max(1, min(k_eff, N - 2))
        dist_fuse = torch.cdist(z_fuse, z_fuse)
        _, nn_idx = torch.topk(dist_fuse, k_eff + 1, dim=-1, largest=False)
        nn_idx = nn_idx[:, 1:]
        quality = torch.zeros(N, V, device=device)
        for v in range(V):
            z_v = z_tch_list[v]
            z_nbr = z_v[nn_idx]
            pos = (z_v.unsqueeze(1) * z_nbr).sum(dim=-1) / self.tau_q
            sim_all = z_v @ z_v.T / self.tau_q
            sim_all_no_self = sim_all.clone()
            sim_all_no_self.fill_diagonal_(-10000000000.0)
            log_denom = torch.logsumexp(sim_all_no_self, dim=-1)
            quality[:, v] = -(pos.mean(dim=-1) - log_denom)
        weights = F.softmax(-quality / self.tau_omega, dim=-1)
        return weights

    def forward(self, z_stu_list, z_tch_list, quality_weights, comp_positions):
        B_C = z_stu_list[0].shape[0]
        device = z_stu_list[0].device
        pos_idx = torch.tensor(comp_positions, device=device, dtype=torch.long)
        w = quality_weights[pos_idx]
        loss = 0.0
        for v, (z_s, z_t) in enumerate(zip(z_stu_list, z_tch_list)):
            z_s_norm = F.normalize(z_s, dim=-1)
            diff = (z_s_norm - z_t.detach()) ** 2
            loss += (w[:, v].unsqueeze(-1) * diff).sum() / B_C
        return loss


class TopologyDistillLoss(nn.Module):
    def __init__(
        self, tau_t=0.5, k_prime=20, H=2, density_threshold=0.01, min_k_for_topology=3
    ):
        super().__init__()
        self.tau_t = tau_t
        self.k_prime = k_prime
        self.H = H
        self.density_threshold = density_threshold
        self.min_k_for_topology = min_k_for_topology

    @torch.no_grad()
    def compute_teacher_topology(self, z_tch_fuse):
        N, D = z_tch_fuse.shape
        device = z_tch_fuse.device
        k_eff = min(self.k_prime, max(1, int(N * 0.01)))
        k_eff = max(1, min(k_eff, N - 1))
        H_eff = min(self.H, max(1, int(math.log(max(N, 10), 10)) - 1))
        dist = torch.cdist(z_tch_fuse, z_tch_fuse)
        _, nn_idx = torch.topk(dist, k_eff + 1, dim=-1, largest=False)
        nn_idx = nn_idx[:, 1:]
        sigma = dist[torch.arange(N, device=device).unsqueeze(1), nn_idx]
        sigma = sigma[:, -1].mean().clamp_min(1e-06)
        d_nn = dist[torch.arange(N, device=device).unsqueeze(1), nn_idx]
        s_vals = torch.exp(-(d_nn**2) / (2 * sigma**2))
        S = torch.zeros(N, N, device=device)
        S_rows = (
            torch.arange(N, device=device).unsqueeze(1).expand(-1, k_eff).reshape(-1)
        )
        S_cols = nn_idx.reshape(-1)
        S[S_rows, S_cols] = s_vals.reshape(-1)
        row_sum = S.sum(dim=-1, keepdim=True).clamp_min(1e-08)
        T = S / row_sum
        p_agg = torch.eye(N, device=device)
        T_pow = torch.eye(N, device=device)
        for _ in range(H_eff):
            T_pow = T_pow @ T
            p_agg = p_agg + T_pow
        row_sum_agg = p_agg.sum(dim=-1, keepdim=True).clamp_min(1e-08)
        p_tch = p_agg / row_sum_agg
        sparsity = (p_tch > 1e-06).float().mean().item()
        skip = sparsity > self.density_threshold or k_eff < self.min_k_for_topology
        return (p_tch if not skip else None, skip)

    def forward(self, z_stu_fuse, teacher_topo):
        N = z_stu_fuse.shape[0]
        if N > 2000:
            tau_eff = self.tau_t * (3.0 / max(math.log10(N), 1.0))
        else:
            tau_eff = self.tau_t
        z_f = F.normalize(z_stu_fuse, dim=-1)
        dist_stu = torch.cdist(z_f, z_f) ** 2
        q_stu = F.softmax(-dist_stu / tau_eff, dim=-1)
        log_q = (q_stu + 1e-08).log()
        loss = -(teacher_topo * log_q).sum(dim=-1).mean()
        return loss


class ClusterAwareInfoNCELoss(nn.Module):
    def __init__(self, temperature=0.5, cluster_weight=0.3):
        super().__init__()
        self.tau = temperature
        self.cluster_weight = cluster_weight

    def forward(self, z_q_list, z_k_list, cluster_assignments):
        if z_k_list is None:
            z_k_list = z_q_list
        V = len(z_q_list)
        z_q_list[0].shape[0]
        z_q_list[0].device
        loss = 0.0
        n_pairs = 0
        labels = cluster_assignments.view(1, -1)
        same_cluster = (labels == labels.T).float()
        same_cluster.fill_diagonal_(0.0)
        for u in range(V):
            for v in range(V):
                if u == v:
                    continue
                z_u = F.normalize(z_q_list[u], dim=-1)
                z_v = F.normalize(z_k_list[v], dim=-1)
                sim = z_u @ z_v.T / self.tau
                pos_std = sim.diag().view(-1, 1)
                log_prob_std = pos_std - torch.logsumexp(sim, dim=-1, keepdim=True)
                loss_std = -log_prob_std.mean()
                pos_cluster = sim * same_cluster
                log_prob_cluster = pos_cluster - torch.logsumexp(
                    sim, dim=-1, keepdim=True
                )
                num_cluster_pos = same_cluster.sum(dim=1).clamp_min(1)
                loss_cluster = (
                    -(log_prob_cluster * same_cluster).sum(dim=1) / num_cluster_pos
                )
                loss_cluster = loss_cluster.mean()
                loss += (
                    1 - self.cluster_weight
                ) * loss_std + self.cluster_weight * loss_cluster
                n_pairs += 1
        return loss / n_pairs
