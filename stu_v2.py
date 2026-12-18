import math
import torch

from exp2b_fedstvit_stageprotected_ucf101 import normalize_dict


def block_response(x):
    if not torch.is_tensor(x) or x.ndim != 5:
        raise ValueError("Expected [B,T,H,W,C] activation")

    x = x.detach().float()

    energy = x.square().mean().item() + 1e-12

    spatial = (
        x.var(dim=(2, 3), unbiased=False).mean().item()
        / energy
    )

    temporal = (
        (x[:, 1:] - x[:, :-1]).square().mean().item()
        / energy
        if x.shape[1] > 1 else 0.0
    )

    return spatial, temporal


@torch.no_grad()
def estimate_block_responses(model, batch, device, groups):
    responses = {}
    handles = []
    modules = dict(model.named_modules())

    def make_hook(name):
        def hook(module, inputs, output):
            responses[name] = block_response(output)
        return hook

    was_training = model.training

    try:
        for group in groups:
            if group in ("norm", "head"):
                continue

            if group not in modules:
                raise KeyError(f"Missing module: {group}")

            handles.append(
                modules[group].register_forward_hook(
                    make_hook(group)
                )
            )

        model.eval()
        videos = batch[0].to(device)

        with torch.autocast(
            device_type="cuda",
            dtype=torch.float16,
            enabled=(device.type == "cuda"),
        ):
            model(videos)

        expected = set(groups) - {"norm", "head"}

        if set(responses) != expected:
            raise RuntimeError("Incomplete block responses")

        return responses

    finally:
        for handle in handles:
            handle.remove()

        model.train(was_training)


def compute_block_utilities(
    model, global_params, groups, responses, alpha
):
    if not 0 <= alpha <= 1:
        raise ValueError("Invalid alpha")

    params = dict(model.named_parameters())

    s_norm = normalize_dict({
        g: v[0] for g, v in responses.items()
    })

    t_norm = normalize_dict({
        g: v[1] for g, v in responses.items()
    })

    updates = {}
    utilities = {}
    magnitudes = {}

    for group, names in groups.items():
        group_update = {}
        delta_sq = 0.0
        base_sq = 0.0

        for name in names:
            local = params[name].detach().cpu()
            base = global_params[name]
            delta = local - base

            group_update[name] = delta

            delta_sq += delta.float().square().sum().item()
            base_sq += base.float().square().sum().item()

        G = math.sqrt(delta_sq) / (
            math.sqrt(base_sq) + 1e-12
        )

        if group in ("norm", "head"):
            response = 1.0
        else:
            response = 0.1 + 0.9 * (
                alpha * s_norm[group]
                + (1.0 - alpha) * t_norm[group]
            )

        updates[group] = group_update
        utilities[group] = G * response
        magnitudes[group] = G

        if not math.isfinite(utilities[group]):
            raise RuntimeError(f"Invalid utility: {group}")

    return updates, utilities, magnitudes
