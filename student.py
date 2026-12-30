import torch
import torch.nn as nn
import torch.nn.functional as F
from backbone import MLPEncoder
from modules import (
    CVPBlock,
    FeatureDistillLoss,
    QualityGatedDistillLoss,
    TopologyDistillLoss,
)
from data.masking import resample_complete_masks


class Student(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.n_views = config.n_views
        self.embed_dim = config.embed_dim
        self.n_classes = config.n_classes
        EncoderCls = MLPEncoder
        self.encoders = nn.ModuleList(
            [
                EncoderCls(config.encoder_dim[i], drop_out=config.drop_rate)
                for i in range(config.n_views)
            ]
        )
        self.missing_placeholder = nn.Parameter(torch.zeros(config.embed_dim))
        nn.init.normal_(self.missing_placeholder, std=0.01)
        self.cvp = CVPBlock(
            feature_dim=config.embed_dim,
            n_views=config.n_views,
            n_prototypes=config.n_classes,
            prompt_dim=config.prompt_dim,
            msa_layers=config.msa_layers,
            lambda_f=config.lambda_f,
            lambda_p=config.lambda_p,
            tau_s=config.tau_s,
            nhead=getattr(config, "msa_nhead", 4),
        )
        self.criterion_feat = FeatureDistillLoss()
        self.criterion_qfeat = QualityGatedDistillLoss(
            tau_q=getattr(config, "tau_q", 0.5),
            tau_omega=getattr(config, "tau_omega", 1.0),
            k=getattr(config, "topo_k", 20),
        )
        self.criterion_topo = TopologyDistillLoss(
            tau_t=getattr(config, "tau_t", 0.5),
            k_prime=getattr(config, "topo_k_prime", 20),
            H=getattr(config, "topo_H", 2),
            density_threshold=getattr(config, "topo_density_threshold", 0.01),
            min_k_for_topology=getattr(config, "topo_min_k", 3),
        )
        self.lambda_feat = config.lambda_feat
        self.lambda_q_feat = getattr(config, "lambda_q_feat", 1.0)
        self.lambda_topo = getattr(config, "lambda_topo", 1.0)
        self.cvp_iterations = config.cvp_iterations
        self.aug_noise = getattr(config, "stu_aug_noise", 0.01)
        self.quality_weights = None
        self.teacher_topo = None
        self.complete_idx_map = None

    def forward(
        self,
        views,
        mask,
        teacher_features,
        teacher_prototypes,
        feat_complete=None,
        batch_indices=None,
    ):
        _B, V = (views[0].shape[0], self.n_views)
        device = views[0].device
        if batch_indices is not None:
            batch_indices = batch_indices.to(device)
        z_init = []
        for v in range(V):
            z_v = self.encoders[v].encode(views[v])
            if self.training and self.aug_noise > 0:
                z_v = z_v + torch.randn_like(z_v) * self.aug_noise
            z_v = torch.where(
                mask[:, v : v + 1], z_v, self.missing_placeholder.unsqueeze(0)
            )
            z_init.append(z_v)
        z_init = [F.layer_norm(z, [z.shape[-1]]) for z in z_init]
        z_refined = self.cvp(
            z_init, teacher_prototypes, mask, iterations=self.cvp_iterations
        )
        if feat_complete is None:
            feat_complete = mask.all(dim=1)
        l_feat = torch.tensor(0.0, device=views[0].device)
        if feat_complete.any() and teacher_features is not None:
            z_stu_comp = [z_refined[v][feat_complete] for v in range(V)]
            z_tch_comp = [teacher_features[v][feat_complete] for v in range(V)]
            l_feat = self.criterion_feat(z_stu_comp, z_tch_comp)
        l_qfeat = torch.tensor(0.0, device=device)
        if (
            feat_complete.any()
            and teacher_features is not None
            and (self.quality_weights is not None)
            and (batch_indices is not None)
        ):
            z_stu_comp = [z_refined[v][feat_complete] for v in range(V)]
            z_tch_comp = [teacher_features[v][feat_complete] for v in range(V)]
            comp_sample_ids = batch_indices[feat_complete]
            comp_positions = [
                self.complete_idx_map[int(idx.item())] for idx in comp_sample_ids
            ]
            l_qfeat = self.criterion_qfeat(
                z_stu_comp, z_tch_comp, self.quality_weights, comp_positions
            )
        total = l_feat * self.lambda_feat + l_qfeat * self.lambda_q_feat
        return {
            "loss": total,
            "l_feat": l_feat.item(),
            "l_qfeat": l_qfeat.item(),
            "features": z_refined,
        }

    @torch.no_grad()
    def extract_features(self, views, mask, teacher_prototypes):
        views[0].shape[0]
        z_init = [self.encoders[v].encode(views[v]) for v in range(self.n_views)]
        for v in range(self.n_views):
            z_init[v] = torch.where(
                mask[:, v : v + 1], z_init[v], self.missing_placeholder.unsqueeze(0)
            )
        z_init = [F.layer_norm(z, [z.shape[-1]]) for z in z_init]
        z_refined = self.cvp(
            z_init, teacher_prototypes, mask, iterations=self.cvp_iterations
        )
        return [F.normalize(zi, dim=-1) for zi in z_refined]


def train_student(config, dataset, teacher_model, eval_dataset=None, eval_device=None):
    device = torch.device(config.device)
    teacher_model.eval()
    for p in teacher_model.parameters():
        p.requires_grad_(False)
    student = Student(config).to(device)
    for s_enc, t_enc in zip(student.encoders, teacher_model.encoders):
        s_enc.load_state_dict(t_enc.state_dict())
    teacher_prototypes = [
        teacher_model.prototypes.get_prototypes(i) for i in range(config.n_views)
    ]
    mae_prob = getattr(config, "mae_mask_prob", 0.5)
    complete_idx = dataset.complete_indices()
    complete_idx_map = {idx.item(): pos for pos, idx in enumerate(complete_idx)}
    student.complete_idx_map = complete_idx_map
    N_C = len(complete_idx)
    print(f"Complete samples for topology: {N_C}")
    tch_loader = torch.utils.data.DataLoader(
        torch.utils.data.Subset(dataset, complete_idx.tolist()),
        batch_size=config.batch_size,
        shuffle=False,
        pin_memory=config.pin_mem,
        drop_last=False,
    )
    tch_z_all = [[] for _ in range(config.n_views)]
    tch_fuse_all = []
    with torch.no_grad():
        for _, views, _, _ in tch_loader:
            views = [v.to(device) for v in views]
            feats = teacher_model.extract_features(views)
            for v in range(config.n_views):
                tch_z_all[v].append(feats[v])
            tch_fuse_all.append(
                torch.cat([F.normalize(f, dim=-1) for f in feats], dim=-1)
            )
    tch_z_list = [torch.cat(z, dim=0) for z in tch_z_all]
    tch_fuse = torch.cat(tch_fuse_all, dim=0)
    teacher_topo, skip_topo = student.criterion_topo.compute_teacher_topology(tch_fuse)
    if skip_topo:
        quality_weights = None
        teacher_topo = None
        student.quality_weights = None
        student.teacher_topo = None
        print(
            f"Topology skipped (N_C={N_C}, density gate exceeded or k_eff too small). Using plain feature distillation."
        )
    else:
        quality_weights = student.criterion_qfeat.compute_quality_weights(tch_z_list)
        student.quality_weights = quality_weights
        student.teacher_topo = teacher_topo
        sparsity = (teacher_topo > 1e-06).float().mean().item()
        print(f"Quality weights: shape={quality_weights.shape}")
        print(f"Teacher topology: shape={teacher_topo.shape}, sparsity={sparsity:.4f}")
    optimizer = torch.optim.Adam(
        student.parameters(),
        lr=config.student_lr,
        weight_decay=config.student_weight_decay,
    )
    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=config.batch_size,
        shuffle=True,
        pin_memory=config.pin_mem,
        drop_last=False,
    )
    from torch.optim.lr_scheduler import CosineAnnealingLR

    cos_epochs = config.student_epochs - config.student_warmup
    scheduler = CosineAnnealingLR(
        optimizer,
        T_max=max(cos_epochs, 1),
        eta_min=getattr(config, "student_min_lr", 0.0),
    )
    recent_metrics = []
    recent_metric_epochs = []
    evaluation_history = []
    topo_loader = torch.utils.data.DataLoader(
        torch.utils.data.Subset(dataset, complete_idx.tolist()),
        batch_size=config.batch_size,
        shuffle=False,
        pin_memory=config.pin_mem,
        drop_last=False,
    )
    for epoch in range(config.student_epochs):
        if epoch < config.student_warmup:
            lr = config.student_lr * (epoch + 1) / config.student_warmup
            for pg in optimizer.param_groups:
                pg["lr"] = lr
        else:
            scheduler.step()
        l_topo_val = 0.0
        pending_topo_grad = False
        if teacher_topo is not None and config.lambda_topo > 0:
            student.train()
            z_stu_all = []
            for _, views, _, _ in topo_loader:
                views = [v.to(device) for v in views]
                full_mask = torch.ones(
                    views[0].shape[0], config.n_views, device=device, dtype=torch.bool
                )
                z_init = []
                for v in range(config.n_views):
                    z_v = student.encoders[v].encode(views[v])
                    z_v = torch.where(
                        full_mask[:, v : v + 1],
                        z_v,
                        student.missing_placeholder.unsqueeze(0),
                    )
                    z_init.append(z_v)
                z_init = [F.layer_norm(z, [z.shape[-1]]) for z in z_init]
                z_refined = student.cvp(
                    z_init,
                    teacher_prototypes,
                    full_mask,
                    iterations=student.cvp_iterations,
                )
                z_fuse = torch.cat([F.normalize(z, dim=-1) for z in z_refined], dim=-1)
                z_stu_all.append(z_fuse)
            z_stu_fuse = torch.cat(z_stu_all, dim=0)
            l_topo = student.criterion_topo(z_stu_fuse, teacher_topo)
            l_topo_val = l_topo.item()
            (l_topo * config.lambda_topo).backward()
            pending_topo_grad = True
        student.train()
        epoch_loss_sum = 0.0
        epoch_sample_count = 0
        for batch_idx, (indices, views, mask, _) in enumerate(loader):
            views = [v.to(device) for v in views]
            mask = mask.to(device)
            B, V = mask.shape
            orig_complete = mask.all(dim=1)
            aug_mask = resample_complete_masks(
                mask, mae_prob, getattr(config, "mask_cardinality", "uniform")
            )
            with torch.no_grad():
                if getattr(teacher_model, "supports_observation_mask", False):
                    tch_feat = teacher_model.extract_features(views, mask)
                else:
                    tch_feat = teacher_model.extract_features(views)
            result = student(
                views,
                aug_mask,
                tch_feat,
                teacher_prototypes,
                feat_complete=orig_complete,
                batch_indices=indices,
            )
            if result["loss"].requires_grad:
                result["loss"].backward()
            if result["loss"].requires_grad or pending_topo_grad:
                optimizer.step()
            pending_topo_grad = False
            optimizer.zero_grad()
            epoch_loss_sum += float(result["loss"].detach()) * B
            epoch_sample_count += B
        if (
            epoch + 1
        ) % config.print_freq == 0 or epoch + 1 > config.student_epochs - 3:
            metric_str = ""
            if eval_dataset is not None:
                from evaluate import evaluate_model

                student.eval()
                r = evaluate_model(
                    student,
                    eval_dataset,
                    eval_device or device,
                    config.n_classes,
                    config.n_views,
                    teacher_prototypes,
                )
                student.train()
                metric_str = (
                    f" ACC={r['acc']:.4f} NMI={r['nmi']:.4f} ARI={r['ari']:.4f}"
                )
                recent_metrics.append(r)
                recent_metric_epochs.append(epoch + 1)
                evaluation_history.append(
                    {
                        "epoch": epoch + 1,
                        "metrics": dict(r),
                        "batch_loss": float(result["loss"].detach()),
                        "epoch_batch_loss_mean": epoch_loss_sum
                        / max(epoch_sample_count, 1),
                        "topology_loss": l_topo_val,
                        "lr": optimizer.param_groups[0]["lr"],
                    }
                )
                if len(recent_metrics) > 3:
                    recent_metrics.pop(0)
                    recent_metric_epochs.pop(0)
            print(
                f"Stu ep{epoch + 1:3d}: feat={result['l_feat']:.4f} qfeat={result['l_qfeat']:.4f} topo={l_topo_val:.4f}{metric_str}"
            )
    if recent_metrics:
        avg = {
            k: sum((m[k] for m in recent_metrics)) / len(recent_metrics)
            for k in ["acc", "nmi", "ari"]
        }
        print(
            f"Student last-{len(recent_metrics)} mean: ACC={avg['acc']:.4f} NMI={avg['nmi']:.4f} ARI={avg['ari']:.4f}"
        )
    student.last_epoch_metrics = [dict(m) for m in recent_metrics]
    student.last_epoch_numbers = list(recent_metric_epochs)
    student.evaluation_history = evaluation_history
    return student
