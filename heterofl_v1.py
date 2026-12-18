import torch

from torchvision.models.video.swin_transformer import (
    SwinTransformer3d
)

def build_heterofl_model(level, num_classes=101):

    if level not in (1, 2, 3):
        raise ValueError("Invalid width level")

    return SwinTransformer3d(
        patch_size=[2, 4, 4],
        embed_dim=32 * level,
        depths=[2, 2, 6, 2],
        num_heads=[
            level,
            2 * level,
            4 * level,
            8 * level,
        ],
        window_size=[8, 7, 7],
        stochastic_depth_prob=0.1,
        num_classes=num_classes,
    )


def parameter_bytes(model):
    return sum(
        p.numel() * p.element_size()
        for p in model.parameters()
        if p.requires_grad
    )
