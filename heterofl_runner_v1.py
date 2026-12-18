import csv
import time
import torch
import numpy as np

from torch import nn
from torch.utils.data import DataLoader, Subset

from torchvision.models.video import (
    swin3d_t,
    Swin3D_T_Weights,
)

from heterofl_v3 import (
    build_heterofl_model,
    distribute_submodel,
    heterofl_aggregate,
    parameter_bytes,
)

def run_heterofl(
    args, train_dataset, val_dataset,
    partitions, output_dir, device, base
):

    if args.resume:
        raise ValueError("Resume not supported")

    if args.clients not in (3, 5):
        raise ValueError("Use 3 or 5 clients")

    levels = (
        [1, 2, 3] if args.clients == 3
        else [1, 1, 2, 2, 3]
    )

    model = swin3d_t(
        weights=Swin3D_T_Weights.DEFAULT
    )

    model.head = nn.Linear(
        model.head.in_features,
        args.num_classes
    )

    model = model.to(device)

    criterion = nn.CrossEntropyLoss(
        label_smoothing=0.1
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=(device.type == "cuda"),
    )

    full_bytes = parameter_bytes(model)

    best_top1 = -1.0
    cumulative_up = 0.0
    cumulative_down = 0.0
    start_all = time.time()

    metrics = output_dir / "round_metrics.csv"
    client_log = output_dir / "heterofl_clients.csv"

    with open(metrics, "w", newline="") as f:
        csv.writer(f).writerow([
            "round", "mean_client_loss", "val_loss",
            "top1", "top5", "uplink_mb_round",
            "cumulative_uplink_mb",
            "downlink_mib_round", "total_mib_round",
            "cumulative_downlink_mib",
            "cumulative_total_mib",
            "total_reduction_pct",
            "round_sec", "peak_gpu_mb"
        ])

    with open(client_log, "w", newline="") as f:
        csv.writer(f).writerow([
            "round", "client", "samples", "level",
            "width_ratio", "parameter_bytes",
            "loss", "training_sec", "peak_gpu_mb"
        ])

    for r in range(1, args.rounds + 1):

        print(f"\nHeteroFL Round {r}/{args.rounds}")

        t_round = time.time()

        model.cpu()

        client_params = []
        client_losses = []
        payload_bytes = 0
        round_peak = 0.0

        for k, level in enumerate(levels):

            local = build_heterofl_model(
                level, args.num_classes
            )

            distribute_submodel(model, local)

            local = local.to(device)

            ds = Subset(
                train_dataset, partitions[k]
            )

            loader = DataLoader(
                ds,
                batch_size=args.batch_size,
                shuffle=True,
                num_workers=args.workers,
                pin_memory=(device.type == "cuda"),
            )

            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats()

            t0 = time.time()

            loss = base.train_client(
                local,
                loader,
                criterion,
                device,
                args.local_epochs,
                args.lr,
                args.weight_decay,
            )

            sec = time.time() - t0

            peak = (
                torch.cuda.max_memory_allocated()
                / 1024**2
                if device.type == "cuda" else 0.0
            )

            round_peak = max(round_peak, peak)

            size = parameter_bytes(local)
            payload_bytes += size

            client_params.append({
                n: p.detach().cpu().clone()
                for n, p in local.named_parameters()
            })

            client_losses.append(loss)

            with open(client_log, "a", newline="") as f:
                csv.writer(f).writerow([
                    r, k+1, len(ds), level,
                    level/3, size, loss, sec, peak
                ])

            print(
                f"Client {k+1} | Level={level} | "
                f"Samples={len(ds)} | "
                f"Payload={size/1024**2:.2f} MiB | "
                f"Loss={loss:.4f} | Time={sec:.1f}s"
            )

            del local, loader

            if device.type == "cuda":
                torch.cuda.empty_cache()

        heterofl_aggregate(
            model,
            client_params
        )

        del client_params

        model = model.to(device)

        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()

        val = base.evaluate(
            model, val_loader, criterion, device
        )

        if device.type == "cuda":
            round_peak = max(
                round_peak,
                torch.cuda.max_memory_allocated()
                / 1024**2
            )

        uplink = payload_bytes / 1024**2
        downlink = uplink

        cumulative_up += uplink
        cumulative_down += downlink

        cumulative_total = (
            cumulative_up + cumulative_down
        )

        reduction = 100 * (
            1 - payload_bytes
            / (full_bytes * args.clients)
        )

        mean_loss = float(np.mean(client_losses))

        print(f"Validation Top-1: {val['top1']:.2f}%")
        print(f"Validation Top-5: {val['top5']:.2f}%")
        print(f"Uplink: {uplink:.2f} MiB")
        print(f"Downlink: {downlink:.2f} MiB")
        print(f"Total payload: {2*uplink:.2f} MiB")
        print(f"Reduction: {reduction:.2f}%")

        with open(metrics, "a", newline="") as f:
            csv.writer(f).writerow([
                r, mean_loss, val["loss"],
                val["top1"], val["top5"],
                uplink, cumulative_up,
                downlink, uplink + downlink,
                cumulative_down, cumulative_total,
                reduction, time.time()-t_round,
                round_peak
            ])

        improved = val["top1"] > best_top1

        if improved:
            best_top1 = val["top1"]

        checkpoint = {
            "round": r,
            "model_state_dict": model.state_dict(),
            "best_top1": best_top1,
            "args": vars(args),
            "beta": args.beta,
            "levels": levels,
        }

        if improved:
            torch.save(
                checkpoint, output_dir / "best.pt"
            )

        tmp = output_dir / "latest.tmp"
        torch.save(checkpoint, tmp)
        tmp.replace(output_dir / "latest.pt")

    return {
        "method": "HeteroFL-Swin3D",
        "beta": args.beta,
        "best_top1": best_top1,
        "final_top1": val["top1"],
        "uplink_mb_per_round": uplink,
        "cumulative_uplink_mb": cumulative_up,
        "cumulative_downlink_mib": cumulative_down,
        "cumulative_total_mib": cumulative_total,
        "total_reduction_pct": reduction,
        "runtime_sec": time.time()-start_all,
        "levels": levels,
    }
