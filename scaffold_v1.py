import math
import torch


def init_controls(model):
    return {
        n: torch.zeros_like(p, device="cpu")
        for n, p in model.named_parameters()
        if p.requires_grad
    }


def train_client_scaffold(
    model, loader, criterion, device,
    local_epochs, lr,
    server_control, client_control
):
    if not math.isfinite(lr) or lr <= 0:
        raise ValueError("Invalid learning rate")

    model.train()

    params = {
        n: p for n, p in model.named_parameters()
        if p.requires_grad
    }

    reference = {
        n: p.detach().cpu().clone()
        for n, p in params.items()
    }

    correction = {
        n: (server_control[n] - client_control[n]).to(device)
        for n in params
    }

    optimizer = torch.optim.SGD(
        params.values(),
        lr=lr,
        momentum=0.0,
        weight_decay=0.0
    )

    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=(device.type == "cuda")
    )

    running_loss = 0.0
    seen = 0
    steps = 0

    for _ in range(local_epochs):
        for videos, labels in loader:

            videos = videos.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)

            with torch.autocast(
                device_type="cuda",
                dtype=torch.float16,
                enabled=(device.type == "cuda")
            ):
                loss = criterion(model(videos), labels)

            scaler.scale(loss).backward()

            scale = scaler.get_scale()

            with torch.no_grad():
                for n, p in params.items():
                    if p.grad is None:
                        raise RuntimeError(
                            f"Missing gradient: {n}"
                        )

                    p.grad.add_(
                        correction[n],
                        alpha=scale
                    )

            scaler.unscale_(optimizer)

            if not scaler.is_enabled():
                if not all(
                    torch.isfinite(p.grad).all().item()
                    for p in params.values()
                ):
                    raise RuntimeError("Nonfinite gradient")

            scaler.step(optimizer)
            scaler.update()

            if scaler.get_scale() >= scale:
                steps += 1

            b = labels.size(0)
            running_loss += loss.item() * b
            seen += b

    if steps == 0:
        raise RuntimeError("No successful SGD steps")

    new_control = {}

    for n, p in params.items():

        delta = reference[n] - p.detach().cpu()

        new_control[n] = (
            client_control[n]
            - server_control[n]
            + delta / (steps * lr)
        )

        if not torch.isfinite(new_control[n]).all():
            raise RuntimeError(
                f"Nonfinite control: {n}"
            )

    return (
        running_loss / max(seen, 1),
        new_control,
        steps
    )
