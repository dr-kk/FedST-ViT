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

def parameter_indices(name, full, local):

    indices = [
        torch.arange(n)
        for n in local.shape
    ]

    if ".attn.qkv." in name:

        assert full.shape[0] % 3 == 0
        assert local.shape[0] % 3 == 0

        d_full = full.shape[0] // 3
        d_local = local.shape[0] // 3

        indices[0] = torch.cat([
            torch.arange(d_local) + j * d_full
            for j in range(3)
        ])

    elif name.endswith(".reduction.weight"):

        assert full.shape[1] % 4 == 0
        assert local.shape[1] % 4 == 0

        d_full = full.shape[1] // 4
        d_local = local.shape[1] // 4

        indices[1] = torch.cat([
            torch.arange(d_local) + j * d_full
            for j in range(4)
        ])

    elif name in [
        f"features.{stage}.norm.{kind}"
        for stage in (1, 3, 5)
        for kind in ("weight", "bias")
    ]:

        d_full = full.shape[0] // 4
        d_local = local.shape[0] // 4

        indices[0] = torch.cat([
            torch.arange(d_local) + j * d_full
            for j in range(4)
        ])

    for axis, idx in enumerate(indices):

        assert idx.numel() == local.shape[axis]
        assert idx.max().item() < full.shape[axis]
        assert idx.unique().numel() == idx.numel()

    return indices


@torch.no_grad()
def distribute_submodel(global_model, local_model):

    global_params = dict(
        global_model.named_parameters()
    )

    for name, local in local_model.named_parameters():

        full = global_params[name].detach().cpu()

        indices = parameter_indices(
            name, full, local
        )

        selected = full

        for axis, idx in enumerate(indices):
            selected = selected.index_select(
                axis, idx
            )

        assert selected.shape == local.shape

        local.copy_(
            selected.to(
                local.device,
                dtype=local.dtype
            )
        )

    return local_model


@torch.no_grad()
def heterofl_aggregate(
    global_model,
    client_params,
    client_sizes=None,
):

    assert len(client_params) > 0

    if client_sizes is None:
        client_sizes = [1] * len(client_params)

    assert len(client_params) == len(client_sizes)
    assert all(n > 0 for n in client_sizes)

    for name, param in global_model.named_parameters():

        full = param.detach().cpu().float()

        numerator = torch.zeros_like(full)
        denominator = torch.zeros_like(full)

        for params, weight in zip(
            client_params, client_sizes
        ):

            local = params[name].detach().cpu().float()

            idx = parameter_indices(
                name, full, local
            )

            mesh = torch.meshgrid(
                *idx, indexing="ij"
            )

            numerator[mesh] += local * weight
            denominator[mesh] += weight

        covered = denominator > 0

        updated = full.clone()

        updated[covered] = (
            numerator[covered]
            / denominator[covered]
        )

        assert torch.isfinite(updated).all(), name

        param.copy_(
            updated.to(
                param.device,
                dtype=param.dtype
            )
        )

    return global_model

