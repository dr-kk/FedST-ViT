import torch

@torch.no_grad()
def fednova_aggregate(
    model,
    global_params,
    client_params,
    client_sizes,
    client_steps,
):
    assert len(client_params) == len(client_sizes) == len(client_steps)
    assert all(t > 0 for t in client_steps)
    assert all(n > 0 for n in client_sizes)

    total = float(sum(client_sizes))
    weights = [n / total for n in client_sizes]

    tau_eff = sum(
        w * t for w, t in zip(weights, client_steps)
    )

    for name, p in model.named_parameters():

        if not p.requires_grad:
            continue

        base = global_params[name].detach().cpu().float()
        normalized = torch.zeros_like(base)

        for params, w, tau in zip(
            client_params, weights, client_steps
        ):
            delta = base - params[name].detach().cpu().float()

            normalized.add_(
                delta,
                alpha=w / tau
            )

        updated = base - tau_eff * normalized

        p.copy_(
            updated.to(p.device, dtype=p.dtype)
        )

    return tau_eff
