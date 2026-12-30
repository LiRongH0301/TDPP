import torch
import torch.nn as nn
import torch.nn.functional as F


class CVPBlock(nn.Module):
    def __init__(
        self,
        feature_dim,
        n_views,
        n_prototypes,
        prompt_dim,
        msa_layers=1,
        lambda_f=0.9,
        lambda_p=0.9,
        tau_s=0.1,
        nhead=4,
    ):
        super().__init__()
        self.n_views = n_views
        self.feature_dim = feature_dim
        self.prompt_dim = prompt_dim
        self.lambda_f = lambda_f
        self.lambda_p = lambda_p
        self.tau_s = tau_s
        self.prompt_gen = nn.Sequential(
            nn.Linear(2 * feature_dim, feature_dim),
            nn.ReLU(),
            nn.Linear(feature_dim, prompt_dim),
        )
        total_in = feature_dim + n_views * prompt_dim
        self.input_proj = nn.Linear(total_in, feature_dim)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=feature_dim,
            nhead=nhead,
            dim_feedforward=feature_dim * 2,
            dropout=0.1,
            activation="relu",
            batch_first=True,
        )
        self.msa = nn.TransformerEncoder(encoder_layer, num_layers=msa_layers)
        total_out = feature_dim + (n_views - 1) * prompt_dim
        self.recovery = nn.Linear(feature_dim, total_out)

    def forward(self, z_list, prototypes, mask, iterations=3):
        B, V, d = (z_list[0].shape[0], self.n_views, self.feature_dim)
        device = z_list[0].device
        prompts = [torch.zeros(B, V, self.prompt_dim, device=device) for _ in range(V)]
        for l in range(iterations):
            new_z = [None] * V
            new_prompts = [None] * V
            for v in range(V):
                z_v_curr = z_list[v]
                A_v = F.normalize(prototypes[v], dim=-1)
                s = F.softmax(
                    F.normalize(z_v_curr, dim=-1) @ A_v.T / self.tau_s, dim=-1
                )
                a_v = s @ A_v
                p_self = self.prompt_gen(torch.cat([z_v_curr, a_v], dim=-1))
                incoming = []
                for u in range(V):
                    if u != v:
                        p_uv = prompts[u][:, v, :]
                        p_uv = p_uv * mask[:, u].unsqueeze(-1).float()
                        incoming.append(p_uv)
                p_in = (
                    torch.cat(incoming, dim=-1)
                    if incoming
                    else torch.zeros(B, 0, device=device)
                )
                h_cat = torch.cat([z_v_curr, p_self, p_in], dim=-1)
                g = self.input_proj(h_cat)
                src_key_padding_mask = (~mask[:, v]).unsqueeze(0)
                g = self.msa(
                    g.unsqueeze(0), src_key_padding_mask=src_key_padding_mask
                ).squeeze(0)
                recovered = self.recovery(g)
                z_tilde = recovered[:, :d]
                p_out = recovered[:, d:].view(B, V - 1, self.prompt_dim)
                new_z[v] = self.lambda_f * z_v_curr + (1 - self.lambda_f) * z_tilde
                new_p = torch.zeros(B, V, self.prompt_dim, device=device)
                obs_src = mask[:, v].unsqueeze(-1).float()
                out_idx = 0
                for u in range(V):
                    if u == v:
                        new_p[:, u, :] = 0
                    else:
                        old_p = prompts[v][:, u, :]
                        new_p[:, u, :] = obs_src * (
                            self.lambda_p * old_p
                            + (1 - self.lambda_p) * p_out[:, out_idx, :]
                        )
                        out_idx += 1
                new_prompts[v] = new_p
            z_list = new_z
            prompts = new_prompts
        return z_list
