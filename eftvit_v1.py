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

