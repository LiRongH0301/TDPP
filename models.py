from contextlib import contextmanager
import torch
import torch.nn as nn
import torch.nn.functional as F
from teacher import Teacher as TDPPTeacher
from student import Student as TDPPStudent
from data.masking import singleton_batchnorm


class MultiViewTeacher(TDPPTeacher):
    def __init__(self, config):
        if config.n_views not in (3, 4):
            raise ValueError("MultiViewTeacher requires three or four views")
        super().__init__(config)
        self.cross_pairs = [
            (u, v) for u in range(self.n_views) for v in range(self.n_views) if u != v
        ]
        self.cross_pred = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(config.embed_dim, config.embed_dim),
                    nn.ReLU(),
                    nn.Linear(config.embed_dim, config.encoder_dim[v][0]),
                )
                for u, v in self.cross_pairs
            ]
        )


class MultiViewStudent(TDPPStudent):
    def __init__(self, config):
        if config.n_views not in (3, 4):
            raise ValueError(
                "MultiViewStudent requires three or four views with MLP encoders"
            )
        super().__init__(config)

    def encode_observed(self, views, mask, augment=False):
        if mask.dtype != torch.bool or mask.shape != (views[0].shape[0], self.n_views):
            raise ValueError("Expected a boolean (batch, n_views) mask")
        if not mask.any(dim=1).all():
            raise ValueError("Every sample must retain at least one observed view")
        latents = []
        for v, encoder in enumerate(self.encoders):
            observed = mask[:, v].nonzero(as_tuple=True)[0]
            z = self.missing_placeholder.unsqueeze(0).expand(mask.shape[0], -1).clone()
            if observed.numel():
                with singleton_batchnorm(encoder, observed.numel()):
                    encoded = encoder.encode(views[v][observed])
                if augment and self.training and (self.aug_noise > 0):
                    encoded = encoded + torch.randn_like(encoded) * self.aug_noise
                z = z.index_copy(0, observed, encoded)
            latents.append(F.layer_norm(z, (z.shape[-1],)))
        return latents

    def forward(
        self,
        views,
        mask,
        teacher_features,
        teacher_prototypes,
        feat_complete=None,
        batch_indices=None,
    ):
        device = views[0].device
        if batch_indices is not None:
            batch_indices = batch_indices.to(device)
        refined = self.cvp(
            self.encode_observed(views, mask, augment=True),
            teacher_prototypes,
            mask,
            iterations=self.cvp_iterations,
        )
        if feat_complete is None:
            feat_complete = mask.all(dim=1)
        l_feat = torch.tensor(0.0, device=device)
        l_qfeat = torch.tensor(0.0, device=device)
        if feat_complete.any() and teacher_features is not None:
            student_complete = [z[feat_complete] for z in refined]
            teacher_complete = [z[feat_complete] for z in teacher_features]
            l_feat = self.criterion_feat(student_complete, teacher_complete)
            if self.quality_weights is not None and batch_indices is not None:
                positions = [
                    self.complete_idx_map[int(idx.item())]
                    for idx in batch_indices[feat_complete]
                ]
                l_qfeat = self.criterion_qfeat(
                    student_complete, teacher_complete, self.quality_weights, positions
                )
        return dict(
            loss=self.lambda_feat * l_feat + self.lambda_q_feat * l_qfeat,
            l_feat=l_feat.item(),
            l_qfeat=l_qfeat.item(),
            features=refined,
        )

    @torch.no_grad()
    def extract_features(self, views, mask, teacher_prototypes):
        refined = self.cvp(
            self.encode_observed(views, mask),
            teacher_prototypes,
            mask,
            iterations=self.cvp_iterations,
        )
        return [F.normalize(z, dim=-1) for z in refined]


@contextmanager
def multiview_models():
    import teacher
    import student

    original_teacher, original_student = (teacher.Teacher, student.Student)
    teacher.Teacher, student.Student = (MultiViewTeacher, MultiViewStudent)
    try:
        yield
    finally:
        teacher.Teacher, student.Student = (original_teacher, original_student)
