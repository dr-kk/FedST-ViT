import torch
from fedvit_v3 import (
    integrate_gradient,
    is_head,
    extract_body,
    restore_parameters,
)


def set_trainable(model, mode):

    for name, p in model.named_parameters():

        if mode == "head":
            p.requires_grad_(is_head(name))

        elif mode == "body":
            p.requires_grad_(not is_head(name))

        elif mode == "all":
            p.requires_grad_(True)

        else:
            raise ValueError(mode)


def train_stage(
    model, loader, criterion,
    device, epochs, lr, wd, mode
):

    set_trainable(model, mode)

    model.train()

    if mode == "head":
        model.eval()
        model.head.train()

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters()
         if p.requires_grad],
        lr=lr,
        weight_decay=wd,
    )

    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=(device.type == "cuda")
    )

    loss_sum = 0.0
    seen = 0

    for _ in range(epochs):

        for videos, labels in loader:

            videos = videos.to(device)
            labels = labels.to(device)

            optimizer.zero_grad(set_to_none=True)

            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=(device.type == "cuda")
            ):
                loss = criterion(
                    model(videos), labels
                )

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            loss_sum += loss.item() * labels.size(0)
            seen += labels.size(0)

    set_trainable(model, "all")

    return loss_sum / max(seen, 1)


def body_gradient(model, videos, labels, criterion):

    set_trainable(model, "body")

    model.eval()

    params = [
        p for p in model.parameters()
        if p.requires_grad
    ]

    with torch.autocast(
        device_type=videos.device.type,
        dtype=torch.float16,
        enabled=(videos.device.type == "cuda")
    ):
        loss = criterion(model(videos), labels)

    grads = torch.autograd.grad(
        loss, params
    )

    flat = torch.cat([
        g.detach().float().reshape(-1)
        for g in grads
    ])

    if not torch.isfinite(flat).all():
        raise RuntimeError("Nonfinite gradient")

    return flat


def post_aggregate_train(
    model, loader, criterion, device,
    local_body, global_body, lr
):

    conflicts = 0
    steps = 0

    local_body = {
        n: p.to(device)
        for n, p in local_body.items()
    }

    restore_parameters(model, global_body)

    for videos, labels in loader:

        videos = videos.to(device)
        labels = labels.to(device)

        current_body = {
            n: p.detach().clone()
            for n, p in model.named_parameters()
            if not is_head(n)
        }

        restore_parameters(model, local_body)

        g_before = body_gradient(
            model, videos, labels, criterion
        )

        restore_parameters(model, current_body)

        g_after = body_gradient(
            model, videos, labels, criterion
        )

        if torch.dot(g_before, g_after).item() < 0:
            conflicts += 1

        # Original FedViT uses the pre-aggregation
        # gradient as the projection objective.
        integrated = integrate_gradient(
            g_before, [g_after]
        )

        offset = 0

        with torch.no_grad():

            for name, p in model.named_parameters():

                if is_head(name):
                    continue

                n = p.numel()

                update = integrated[
                    offset:offset+n
                ].reshape_as(p)

                p.add_(update.to(p.dtype), alpha=-lr)

                offset += n

        assert offset == integrated.numel()

        steps += 1

    set_trainable(model, "all")

    return {
        "steps": steps,
        "conflicts": conflicts,
        "conflict_rate": conflicts / max(steps, 1),
    }

