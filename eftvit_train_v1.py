import torch
from torch.utils.data import DataLoader, Subset
from eftvit_v3 import (
    median_sample_indices,
    feature_payload_bytes,
)


def configure_stage(model, stage):

    for name, p in model.named_parameters():

        local = name.startswith((
            "patch_embed.",
            "local_module.",
            "local_head."
        ))

        p.requires_grad_(
            local if stage == "local" else not local
        )

    model.eval()

    if stage == "local":
        model.patch_embed.train()
        model.pos_drop.train()
        model.local_module.train()
        model.local_head.train()

    elif stage == "global":
        model.global_module.train()
        model.norm.train()
        model.global_head.train()

    else:
        raise ValueError(stage)


def train_stage(
    model, loader, criterion, device,
    epochs, lr, wd, stage
):

    configure_stage(model, stage)

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters()
         if p.requires_grad],
        lr=lr,
        weight_decay=wd
    )

    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=(device.type == "cuda")
    )

    total_loss = 0.0
    seen = 0

    for _ in range(epochs):

        for inputs, labels in loader:

            inputs = inputs.to(device)
            labels = labels.to(device)

            optimizer.zero_grad(set_to_none=True)

            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=(device.type == "cuda")
            ):

                if stage == "local":
                    logits = model.forward_local(
                        inputs, 0.75
                    )
                else:
                    logits = model.forward_global(
                        inputs.float()
                    )

                loss = criterion(logits, labels)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            total_loss += loss.item() * labels.size(0)
            seen += labels.size(0)

    return total_loss / max(seen, 1)


@torch.no_grad()
def extract_selected_features(
    model, dataset, labels,
    device, batch_size, workers, seed
):

    assert len(dataset) == len(labels)

    indices, median, report = median_sample_indices(
        labels, seed
    )

    loader = DataLoader(
        Subset(dataset, indices.tolist()),
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers
    )

    model.eval()

    features = []
    targets = []

    for videos, y in loader:

        videos = videos.to(device)

        with torch.autocast(
            device_type=device.type,
            dtype=torch.float16,
            enabled=(device.type == "cuda")
        ):

            z = model.extract_features(
                videos, 0.75
            )

        z = z.detach().to(
            device="cpu",
            dtype=torch.float16
        )

        assert torch.isfinite(z).all()

        features.append(z)
        targets.append(y.long().cpu())

    features = torch.cat(features)
    targets = torch.cat(targets)

    expected = torch.as_tensor(
        labels, dtype=torch.long
    ).cpu()[indices]

    assert torch.equal(targets, expected)

    payload = feature_payload_bytes(
        features, targets
    )

    return features, targets, {
        "original_samples": len(dataset),
        "selected_samples": len(targets),
        "median": median,
        "payload_bytes": payload,
        "class_report": report
    }

