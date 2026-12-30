import torch
import torch.nn as nn
import torch.nn.functional as F
import copy
from sklearn.cluster import KMeans
from data.masking import resample_complete_masks, singleton_batchnorm
from backbone import MLPEncoder
from modules import ViewPrototypes, InfoNCELoss, AlignLoss


class Teacher(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.n_views = config.n_views
        self.n_classes = config.n_classes
        self.embed_dim = config.embed_dim
        input_dims = [config.encoder_dim[i][0] for i in range(config.n_views)]
        EncoderCls = MLPEncoder
        self.encoders = nn.ModuleList(
            [
                EncoderCls(config.encoder_dim[i], drop_out=config.drop_rate)
                for i in range(config.n_views)
            ]
        )
        self.target_encoders = copy.deepcopy(self.encoders)
        for enc in self.target_encoders:
            for p in enc.parameters():
                p.requires_grad_(False)
            enc.eval()
        self.cross_pred = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(config.embed_dim, config.embed_dim),
                    nn.ReLU(),
                    nn.Linear(config.embed_dim, input_dims[1 - i]),
                )
                for i in range(config.n_views)
            ]
        )
        proj_dim = getattr(config, "projection_dim", 0) or config.embed_dim
        self.projection_head = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(config.embed_dim, config.embed_dim),
                    nn.ReLU(),
                    nn.Linear(config.embed_dim, proj_dim),
                )
                for _ in range(config.n_views)
            ]
        )
        self.prototypes = ViewPrototypes(
            config.n_views, config.n_classes, config.embed_dim
        )
        self.centroids = nn.Parameter(torch.randn(config.n_classes, config.embed_dim))
        nn.init.xavier_uniform_(self.centroids)
        self.criterion_nce = InfoNCELoss(config.tau_c)
        self.criterion_align = AlignLoss()
        self.lambda_rec = config.lambda_rec
        self.lambda_cross = getattr(config, "lambda_cross", 0.5)
        self.lambda_con = getattr(config, "lambda_con", 0.5)
        self.lambda_align = config.lambda_align
        self.mask_prob = getattr(config, "teacher_mask_prob", 0.3)
        if not 0 <= self.mask_prob <= 1:
            raise ValueError("teacher_mask_prob must be in [0, 1]")
        self.tau_P = config.tau_P
        self.momentum = getattr(config, "teacher_momentum", 0.99)
        self.cross_pairs = [(view, 1 - view) for view in range(self.n_views)]

    def train(self, mode=True):
        super().train(mode)
        self.target_encoders.eval()
        return self

    @torch.no_grad()
    def update_target(self):
        for online, target in zip(self.encoders, self.target_encoders):
            for po, pt in zip(online.parameters(), target.parameters()):
                pt.mul_(self.momentum).add_(po, alpha=1 - self.momentum)
            for bo, bt in zip(online.buffers(), target.buffers()):
                if bt.is_floating_point():
                    bt.mul_(self.momentum).add_(bo, alpha=1 - self.momentum)
                else:
                    bt.copy_(bo)

    def _synthetic_view_mask(self, batch_size, device):
        mask = torch.ones(batch_size, self.n_views, dtype=torch.bool, device=device)
        return self._synthetic_mask(mask)

    supports_observation_mask = True

    def _synthetic_mask(self, mask):
        if not self.training or self.mask_prob <= 0:
            return torch.zeros_like(mask)
        augmented = resample_complete_masks(mask, self.mask_prob, "uniform")
        return mask & ~augmented

    def _observation_mask(self, views, mask):
        if mask is None:
            mask = torch.ones(
                views[0].shape[0],
                self.n_views,
                dtype=torch.bool,
                device=views[0].device,
            )
        if mask.dtype != torch.bool or mask.shape != (views[0].shape[0], self.n_views):
            raise ValueError("Expected a boolean (batch, n_views) mask")
        if not mask.any(dim=1).all():
            raise ValueError("Every sample must have an observed view")
        return mask

    def forward(self, views, mask=None):
        mask = self._observation_mask(views, mask)
        V, B = (self.n_views, views[0].shape[0])
        zero = self.centroids.sum() * 0.0
        l_rec, l_cross, l_mask_cross, l_con = [zero for _ in range(4)]
        paired = mask.all(dim=1)
        synthetic = self._synthetic_mask(mask)
        online, target = ([], [])
        for v, encoder in enumerate(self.encoders):
            observed = mask[:, v]
            n = int(observed.sum())
            z_full = views[v].new_zeros(B, self.embed_dim)
            target_full = views[v].new_zeros(B, self.embed_dim)
            if n:
                clean = views[v][observed]
                corrupted = clean.clone()
                corrupted[synthetic[observed, v]] = 0
                with singleton_batchnorm(encoder, n):
                    z = encoder.encode(corrupted)
                    reconstructed = encoder.decode(z)
                l_rec = l_rec + F.mse_loss(reconstructed, clean)
                z_full = z_full.index_copy(0, observed.nonzero(as_tuple=True)[0], z)
                if (mask.sum(1) >= 2).any():
                    with (
                        torch.no_grad(),
                        singleton_batchnorm(self.target_encoders[v], n),
                    ):
                        z_t = self.target_encoders[v].encode(corrupted)
                        target_full[observed] = z_t
            online.append(z_full)
            target.append(target_full)
        for predictor, (source, dest) in zip(self.cross_pred, self.cross_pairs):
            joint = mask[:, source] & mask[:, dest]
            if not joint.any():
                continue
            l_cross = l_cross + F.mse_loss(
                predictor(online[source][joint]), views[dest][joint]
            )
            hidden = synthetic[:, dest] & joint & ~synthetic[:, source]
            if hidden.any():
                with (
                    torch.no_grad(),
                    singleton_batchnorm(self.encoders[source], int(hidden.sum())),
                ):
                    clean_source = self.encoders[source].encode(views[source][hidden])
                l_mask_cross = l_mask_cross + F.mse_loss(
                    predictor(clean_source), views[dest][hidden]
                )
        l_cross = l_cross / max(V - 1, 1)
        l_mask_cross = l_mask_cross / max(V - 1, 1)
        contrastive_pairs = 0
        for source in range(V):
            for dest in range(source + 1, V):
                joint = mask[:, source] & mask[:, dest]
                if int(joint.sum()) < 2:
                    continue
                queries = [
                    self.projection_head[v](online[v][joint]) for v in (source, dest)
                ]
                with torch.no_grad():
                    keys = [
                        self.projection_head[v](target[v][joint])
                        for v in (source, dest)
                    ]
                l_con = l_con + self.criterion_nce(queries, keys)
                contrastive_pairs += 1
        l_con = l_con / max(contrastive_pairs, 1)
        l_align = self.criterion_align(
            [self.prototypes.get_prototypes(v) for v in range(V)], self.centroids
        )
        total = (
            self.lambda_rec * l_rec
            + self.lambda_cross * (l_cross + l_mask_cross)
            + self.lambda_con * l_con
            + self.lambda_align * l_align
        )
        return {
            "loss": total,
            "l_rec": l_rec.item(),
            "l_cross": (l_cross + l_mask_cross).item(),
            "l_con": l_con.item(),
            "l_align": l_align.item(),
            "observed_counts": mask.sum(0).tolist(),
            "paired_count": int(paired.sum()),
        }

    @torch.no_grad()
    def extract_features(self, views, mask=None):
        mask = self._observation_mask(views, mask)
        features = []
        for v, encoder in enumerate(self.encoders):
            observed = mask[:, v]
            z = views[v].new_zeros(views[v].shape[0], self.embed_dim)
            if observed.any():
                with singleton_batchnorm(encoder, int(observed.sum())):
                    z[observed] = F.normalize(
                        encoder.encode(views[v][observed]), dim=-1
                    )
            features.append(z)
        return features

    @torch.no_grad()
    def init_centroids(self, dataset, device, batch_size=256):
        from torch.utils.data import DataLoader

        was_training = self.training
        self.eval()
        try:
            loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
            all_z = []
            for _, views, mask, _ in loader:
                views = [v.to(device) for v in views]
                mask = mask.to(device)
                z = self.extract_features(views, mask)
                z_bar = torch.stack(z, dim=0).sum(dim=0) / mask.sum(1, keepdim=True)
                all_z.append(z_bar.cpu())
            features = torch.cat(all_z, dim=0).numpy()
            kmeans = KMeans(n_clusters=self.n_classes, random_state=42, n_init=10)
            kmeans.fit(features)
            self.centroids.copy_(
                torch.tensor(
                    kmeans.cluster_centers_, device=device, dtype=torch.float32
                )
            )
        finally:
            self.train(was_training)


def average_teacher_states(states):
    if not states:
        raise ValueError("At least one epoch is required for teacher averaging")
    return {
        key: torch.stack([state[key] for state in states]).mean(0)
        if value.is_floating_point()
        else value.clone()
        for key, value in states[-1].items()
    }


def train_teacher(config, dataset, sampler=None, eval_dataset=None, eval_device=None):
    device = torch.device(config.device)
    print(
        f"Teacher training domain: all {len(dataset)} supplied samples (observed views only)"
    )
    if sampler is not None:
        print("Teacher ignores the supplied sampler; all observed samples participate.")
    model = Teacher(config).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config.teacher_lr,
        weight_decay=config.teacher_weight_decay,
    )
    model.init_centroids(dataset, device, config.batch_size)
    kmeans_interval = getattr(config, "kmeans_interval", 10)
    loader_generator = torch.Generator().manual_seed(config.seed)
    loader = torch.utils.data.DataLoader(
        dataset,
        shuffle=True,
        generator=loader_generator,
        batch_size=config.batch_size,
        pin_memory=config.pin_mem,
        drop_last=False,
    )
    from torch.optim.lr_scheduler import CosineAnnealingLR

    cos_epochs = config.teacher_epochs - config.teacher_warmup
    scheduler = CosineAnnealingLR(
        optimizer,
        T_max=max(cos_epochs, 1),
        eta_min=getattr(config, "teacher_min_lr", 0.0),
    )
    last_states, averaged_epochs = ([], [])
    recent_metrics, recent_metric_epochs, evaluation_history = ([], [], [])
    for epoch in range(config.teacher_epochs):
        if epoch < config.teacher_warmup:
            lr = config.teacher_lr * (epoch + 1) / config.teacher_warmup
            for pg in optimizer.param_groups:
                pg["lr"] = lr
        else:
            scheduler.step()
        model.train()
        epoch_loss_sum, epoch_sample_count = (0.0, 0)
        for _, views, mask, _ in loader:
            views = [v.to(device) for v in views]
            with singleton_batchnorm(model, views[0].shape[0]):
                result = model(views, mask.to(device))
            optimizer.zero_grad()
            result["loss"].backward()
            optimizer.step()
            model.update_target()
            epoch_loss_sum += float(result["loss"].detach()) * len(views[0])
            epoch_sample_count += len(views[0])
        if kmeans_interval > 0 and (epoch + 1) % kmeans_interval == 0:
            model.init_centroids(dataset, device, config.batch_size)
        if (
            epoch + 1
        ) % config.print_freq == 0 or epoch + 1 > config.teacher_epochs - 3:
            metric_str = ""
            if eval_dataset is not None:
                from evaluate import evaluate_model

                model.eval()
                r = evaluate_model(
                    model,
                    eval_dataset,
                    eval_device or device,
                    config.n_classes,
                    config.n_views,
                )
                model.train()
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
                        "lr": optimizer.param_groups[0]["lr"],
                    }
                )
                if len(recent_metrics) > 3:
                    recent_metrics.pop(0)
                    recent_metric_epochs.pop(0)
            print(
                f"Tch ep{epoch + 1:3d}: rec={result['l_rec']:.4f} cross={result['l_cross']:.4f} con={result['l_con']:.4f} align={result['l_align']:.4f}{metric_str}"
            )
        if epoch >= config.teacher_epochs - 3:
            last_states.append(
                {
                    key: value.detach().cpu().clone()
                    for key, value in model.state_dict().items()
                }
            )
            averaged_epochs.append(epoch + 1)
    averaged_state = average_teacher_states(last_states)
    model.load_state_dict(averaged_state)
    model.eval()
    print(f"Teacher weights averaged over epochs {averaged_epochs}")
    averaged_metrics = {}
    if eval_dataset is not None:
        from evaluate import evaluate_model

        averaged_metrics = evaluate_model(
            model, eval_dataset, eval_device or device, config.n_classes, config.n_views
        )
    model.last_epoch_metrics = [dict(m) for m in recent_metrics]
    model.last_epoch_numbers = list(recent_metric_epochs)
    model.evaluation_history = evaluation_history
    model.averaged_metrics = dict(averaged_metrics)
    model.training_summary = {
        "metrics": dict(averaged_metrics),
        "averaged_epochs": list(averaged_epochs),
        "weight_selection": "last3_mean",
        "teacher_protocol": "all_samples_observed_reconstruction",
        "training_samples": len(dataset),
        "sampler_ignored": sampler is not None,
    }
    if recent_metrics:
        avg = {
            k: sum((m[k] for m in recent_metrics)) / len(recent_metrics)
            for k in ["acc", "nmi", "ari"]
        }
        print(
            f"Teacher last-{len(recent_metrics)} epoch metric mean (not averaged-model metrics): ACC={avg['acc']:.4f} NMI={avg['nmi']:.4f} ARI={avg['ari']:.4f}"
        )
    return model
