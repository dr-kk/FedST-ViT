import math
import torch


def train_client_fedprox(
    model, loader, criterion, device,
    local_epochs, lr, weight_decay,
    mu=0.01
):
    if not math.isfinite(mu) or mu < 0:
        raise ValueError("Invalid FedProx mu")

    model.train()

    reference = {
        name: p.detach().clone()
        for name, p in model.named_parameters()
        if p.requires_grad
    }

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=lr,
        weight_decay=weight_decay
    )

    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=(device.type == "cuda")
    )

    running_loss, seen = 0.0, 0

    for _ in range(local_epochs):
        for videos, labels in loader:

            videos = videos.to(
                device, non_blocking=True
            )
            labels = labels.to(
                device, non_blocking=True
            )

            optimizer.zero_grad(set_to_none=True)

            with torch.autocast(
                device_type="cuda",
                dtype=torch.float16,
                enabled=(device.type == "cuda")
            ):
                logits = model(videos)
                ce_loss = criterion(logits, labels)

            if mu > 0:
                proximal = sum(
                    (p.float() - reference[name].float())
                    .square().sum()
                    for name, p in model.named_parameters()
                    if p.requires_grad
                )

                loss = ce_loss + 0.5 * mu * proximal
            else:
                loss = ce_loss

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            b = labels.size(0)
            running_loss += ce_loss.item() * b
            seen += b

    return running_loss / max(seen, 1)
