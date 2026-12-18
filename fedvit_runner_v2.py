import csv
import time
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision.models.video import (
    swin3d_t, Swin3D_T_Weights
)

from fedvit_v3 import (
    extract_body,
    extract_head,
    restore_parameters,
    aggregate_body,
    payload_bytes,
)

from fedvit_train_v2 import (
    train_stage,
    post_aggregate_train,
)


def run_fedvit(
    args, train_dataset, val_dataset,
    partitions, output_dir, device, base
):

    start = time.perf_counter()

    model = swin3d_t(
        weights=Swin3D_T_Weights.DEFAULT
    )

    model.head = nn.Linear(
        model.head.in_features,
        args.num_classes
    )

    global_body = extract_body(model)

    heads = [
        extract_head(model)
        for _ in range(args.clients)
    ]

    body_mb = payload_bytes(global_body) / 1024**2

    full_mb = body_mb + (
        payload_bytes(heads[0]) / 1024**2
    )

    sizes = [
        len(partitions[k])
        for k in range(args.clients)
    ]

    criterion = nn.CrossEntropyLoss(
        label_smoothing=0.1
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=(device.type == "cuda")
    )

    model.to(device)

    best_top1 = -1.0
    cumulative_up = 0.0
    cumulative_down = 0.0

    metrics_path = output_dir / "round_metrics.csv"
    clients_path = output_dir / "fedvit_clients.csv"

    for rnd in range(1, args.rounds + 1):

        round_start = time.perf_counter()
        bodies = []
        loaders = []
        losses = []

        for k in range(args.clients):

            loader = DataLoader(
                Subset(
                    train_dataset,
                    partitions[k]
                ),
                batch_size=args.batch_size,
                shuffle=True,
                num_workers=args.workers,
                pin_memory=(device.type == "cuda")
            )

            loaders.append(loader)

            restore_parameters(model, global_body)
            restore_parameters(model, heads[k])

            head_loss = train_stage(
                model, loader, criterion,
                device, args.local_epochs,
                args.lr, args.weight_decay,
                "head"
            )

            body_loss = train_stage(
                model, loader, criterion,
                device, args.local_epochs,
                args.lr, args.weight_decay,
                "body"
            )

            heads[k] = extract_head(model)
            bodies.append(extract_body(model))
            losses.append(body_loss)

            print(
                f"Round {rnd} Client {k+1} "
                f"head_loss={head_loss:.4f} "
                f"body_loss={body_loss:.4f}",
                flush=True
            )

        global_body = aggregate_body(
            bodies, sizes
        )

        scores = []
        personalized_bodies = []

        for k in range(args.clients):

            restore_parameters(model, heads[k])

            stats = post_aggregate_train(
                model, loaders[k],
                criterion, device,
                bodies[k], global_body,
                args.lr
            )

            personalized_bodies.append(
                extract_body(model)
            )

            score = base.evaluate(
                model, val_loader,
                criterion, device
            )

            scores.append(score)

            row = {
                "round": rnd,
                "client": k + 1,
                "samples": sizes[k],
                "body_loss": losses[k],
                "top1": score["top1"],
                "top5": score["top5"],
                **stats
            }

            with open(
                clients_path, "a",
                newline="", encoding="utf-8"
            ) as f:

                writer = csv.DictWriter(
                    f, fieldnames=list(row)
                )

                if f.tell() == 0:
                    writer.writeheader()

                writer.writerow(row)

            print(
                f"Round {rnd} Client {k+1} "
                f"Top1={score['top1']:.2f} "
                f"conflicts={stats['conflicts']}",
                flush=True
            )

        top1 = sum(
            s["top1"] for s in scores
        ) / args.clients

        top5 = sum(
            s["top5"] for s in scores
        ) / args.clients

        val_loss = sum(
            s["loss"] for s in scores
        ) / args.clients

        up = body_mb * args.clients
        down = body_mb * args.clients

        cumulative_up += up
        cumulative_down += down

        row = {
            "round": rnd,
            "top1": top1,
            "top5": top5,
            "val_loss": val_loss,
            "uplink_mb": up,
            "downlink_mb": down,
            "cumulative_uplink_mb": cumulative_up,
            "cumulative_downlink_mb": cumulative_down,
            "round_seconds": (
                time.perf_counter() - round_start
            )
        }

        with open(
            metrics_path, "a",
            newline="", encoding="utf-8"
        ) as f:

            writer = csv.DictWriter(
                f, fieldnames=list(row)
            )

            if f.tell() == 0:
                writer.writeheader()

            writer.writerow(row)

        checkpoint = {
            "round": rnd,
            "global_body": global_body,
            "personalized_bodies": personalized_bodies,
            "heads": heads,
            "args": vars(args),
            "evaluation": "mean_personalized_global_validation",
            "top1": top1
        }

        torch.save(
            checkpoint,
            output_dir / "latest.tmp"
        )

        (output_dir / "latest.tmp").replace(
            output_dir / "latest.pt"
        )

        if top1 > best_top1:

            best_top1 = top1

            torch.save(
                checkpoint,
                output_dir / "best.tmp"
            )

            (output_dir / "best.tmp").replace(
                output_dir / "best.pt"
            )

        print(
            f"ROUND {rnd}: "
            f"Mean personalized Top1={top1:.2f}% "
            f"Top5={top5:.2f}% "
            f"Up={up:.2f} MiB "
            f"Down={down:.2f} MiB",
            flush=True
        )

    return {
        "method": "FedViT-Stationary",
        "beta": args.beta,
        "best_top1": best_top1,
        "final_top1": top1,
        "final_top5": top5,
        "cumulative_uplink_mb": cumulative_up,
        "cumulative_downlink_mb": cumulative_down,
        "total_communication_mb": (
            cumulative_up + cumulative_down
        ),
        "communication_saving_pct": (
            100 * (1 - body_mb / full_mb)
        ),
        "runtime_seconds": (
            time.perf_counter() - start
        ),
        "evaluation": "mean_personalized_global_validation",
        "exact_reproduction": False
    }

