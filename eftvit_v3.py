import torch
from torch import nn
from torchvision.models.video import (
    swin3d_t, Swin3D_T_Weights
)


class EFTViTSwin3D(nn.Module):

    def __init__(
        self,
        num_classes=101,
        pretrained=True
    ):

        super().__init__()

        weights = (
            Swin3D_T_Weights.DEFAULT
            if pretrained else None
        )

        model = swin3d_t(weights=weights)

        self.patch_embed = model.patch_embed
        self.pos_drop = model.pos_drop

        self.local_module = nn.Sequential(
            *list(model.features.children())[:3]
        )

        self.global_module = nn.Sequential(
            *list(model.features.children())[3:]
        )

        self.local_head = nn.Linear(
            192, num_classes
        )

        self.norm = model.norm

        self.global_head = nn.Linear(
            768, num_classes
        )

    def extract_features(self, x):

        x = self.patch_embed(x)
        x = self.pos_drop(x)

        return self.local_module(x)

    def forward_local(self, x):

        features = self.extract_features(x)

        pooled = features.mean(
            dim=(1, 2, 3)
        )

        return self.local_head(pooled)

    def forward_global(self, features):

        x = self.global_module(features)
        x = self.norm(x)

        x = x.mean(dim=(1, 2, 3))

        return self.global_head(x)

    def forward(self, x):

        return self.forward_global(
            self.extract_features(x)
        )


def parameter_bytes(module):

    return sum(
        p.numel() * p.element_size()
        for p in module.parameters()
    )


def mask_patch_grid(x, mask_ratio=0.75):

    assert x.ndim == 5
    assert 0 <= mask_ratio < 1

    b, t, h, w, c = x.shape

    n = t * h * w

    keep = max(
        1, int(n * (1 - mask_ratio))
    )

    scores = torch.rand(
        b, n, device=x.device
    )

    indices = scores.topk(
        keep, dim=1
    ).indices

    mask = torch.zeros(
        b, n,
        dtype=torch.bool,
        device=x.device
    )

    mask.scatter_(1, indices, True)

    mask = mask.reshape(
        b, t, h, w, 1
    )

    return x * mask.to(x.dtype), mask


class EFTViTSwin3DMasked(EFTViTSwin3D):

    def extract_features(
        self, x, mask_ratio=0.0
    ):

        x = self.patch_embed(x)

        if mask_ratio > 0:

            x, _ = mask_patch_grid(
                x, mask_ratio
            )

        x = self.pos_drop(x)

        return self.local_module(x)

    def forward_local(
        self, x, mask_ratio=0.75
    ):

        features = self.extract_features(
            x, mask_ratio
        )

        pooled = features.mean(
            dim=(1, 2, 3)
        )

        return self.local_head(pooled)


def median_sample_indices(labels, seed=42):

    labels = torch.as_tensor(
        labels, dtype=torch.long
    ).cpu()

    assert labels.ndim == 1
    assert labels.numel() > 0

    classes, counts = torch.unique(
        labels, return_counts=True
    )

    median = max(
        1,
        int(torch.quantile(
            counts.float(), 0.5
        ).item())
    )

    generator = torch.Generator()
    generator.manual_seed(seed)

    selected = []
    report = {}

    for cls, count in zip(classes, counts):

        indices = torch.where(
            labels == cls
        )[0]

        permutation = torch.randperm(
            len(indices),
            generator=generator
        )

        keep = min(
            int(count.item()), median
        )

        chosen = indices[
            permutation[:keep]
        ]

        selected.append(chosen)

        report[int(cls.item())] = {
            "original": int(count.item()),
            "selected": keep
        }

    selected = torch.cat(selected)

    selected = selected[
        torch.randperm(
            len(selected),
            generator=generator
        )
    ]

    assert len(selected.unique()) == len(selected)

    return selected, median, report


def feature_payload_bytes(features, labels):

    return (
        features.numel() * features.element_size()
        + labels.numel() * labels.element_size()
    )

