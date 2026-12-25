from fednova_v1 import fednova_aggregate
from scaffold_v1 import init_controls, train_client_scaffold
from fedprox_v1 import train_client_fedprox
from haa_v2 import aggregation_weights
from acb_v2 import bandwidth_profiles, adaptive_budget
from selector_v2 import select_groups_v2, minimum_budget_bytes
from selector_v3 import select_groups_exact
from selector_v4 import select_groups_rotating
from selector_v5 import select_groups_matched
from stu_v2 import estimate_block_responses, compute_block_utilities
from dataset_ucf101_v2 import UCF101DatasetV2
import argparse
import csv
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision.models.video import swin3d_t, Swin3D_T_Weights

import exp2b_fedstvit_stageprotected_ucf101 as base


def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_labels(dataset):
    if isinstance(dataset, Subset):
        base_ds = dataset.dataset
        return [base_ds.samples[i][1] for i in dataset.indices]
    return [sample[1] for sample in dataset.samples]



def iid_partition(dataset, num_clients, seed=42):
    if not 1 <= num_clients <= len(dataset):
        raise ValueError("Invalid number of clients")

    rng = np.random.default_rng(seed)
    indices = rng.permutation(len(dataset))
    chunks = np.array_split(indices, num_clients)

    partitions = {
        k: chunk.tolist()
        for k, chunk in enumerate(chunks)
    }

    flat = [
        i for chunk in partitions.values()
        for i in chunk
    ]

    assert sorted(flat) == list(range(len(dataset)))

    sizes = [len(v) for v in partitions.values()]
    assert max(sizes) - min(sizes) <= 1

    return partitions


def dirichlet_partition(
    dataset,
    num_clients,
    beta,
    seed=42,
    min_client_samples=100,
    max_tries=200,
):
    """
    Label-skew Dirichlet partition.

    For each class c:
        p_c ~ Dir(beta)
    and class samples are allocated according to p_c.

    Retries until every client has at least min_client_samples.
    """
    labels = np.asarray(get_labels(dataset))
    rng = np.random.default_rng(seed)

    classes = np.unique(labels)

    for attempt in range(max_tries):
        client_indices = [[] for _ in range(num_clients)]

        for cls in classes:
            cls_idx = np.where(labels == cls)[0]
            rng.shuffle(cls_idx)

            proportions = rng.dirichlet(
                np.repeat(beta, num_clients)
            )

            # Convert probabilities to integer split points.
            split_points = (
                np.cumsum(proportions)[:-1] * len(cls_idx)
            ).astype(int)

            chunks = np.split(cls_idx, split_points)

            for k, chunk in enumerate(chunks):
                client_indices[k].extend(chunk.tolist())

        sizes = [len(v) for v in client_indices]

        if min(sizes) >= min_client_samples:
            for k in range(num_clients):
                rng.shuffle(client_indices[k])

            return {
                k: client_indices[k]
                for k in range(num_clients)
            }

    raise RuntimeError(
        f"Could not create Dirichlet partition with "
        f"min_client_samples={min_client_samples} after {max_tries} attempts."
    )


def normalized_label_entropy(dataset, indices, num_classes=None):
    if num_classes is None:
        num_classes = len(set(get_labels(dataset)))
    labels = np.asarray(get_labels(dataset))
    local = labels[np.asarray(indices, dtype=int)]

    counts = np.bincount(
        local,
        minlength=num_classes,
    ).astype(np.float64)

    p = counts / max(counts.sum(), 1.0)
    p = p[p > 0]

    entropy = -np.sum(p * np.log(p))

    return float(
        entropy / np.log(num_classes)
    )


def active_class_count(dataset, indices):
    labels = np.asarray(get_labels(dataset))
    return int(
        np.unique(
            labels[np.asarray(indices, dtype=int)]
        ).size
    )


def restore_global_parameters(model, global_params):
    with torch.no_grad():
        for name, p in model.named_parameters():
            p.copy_(
                global_params[name].to(
                    p.device,
                    dtype=p.dtype,
                )
            )


def clone_local_parameters(model):
    return {
        name: p.detach().cpu().clone()
        for name, p in model.named_parameters()
    }


def fedavg_parameter_aggregate(
    global_model,
    client_params,
    client_sizes,
):
    """
    Sample-count weighted FedAvg over trainable parameters.
    Video Swin has no BatchNorm running-statistics dependency,
    so parameter-only aggregation is appropriate here and
    matches the communication accounting definition.
    """
    total = float(sum(client_sizes))
    named_global = dict(global_model.named_parameters())

    with torch.no_grad():
        for name, p in named_global.items():
            acc = torch.zeros_like(
                client_params[0][name],
                dtype=torch.float32,
                device="cpu",
            )

            for params, n_k in zip(
                client_params,
                client_sizes,
            ):
                acc.add_(
                    params[name].float(),
                    alpha=n_k / total,
                )

            p.copy_(
                acc.to(
                    p.device,
                    dtype=p.dtype,
                )
            )


def save_partition_report(
    path,
    dataset,
    partitions,
    num_classes=None,
):
    if num_classes is None:
        num_classes = len(set(get_labels(dataset)))
    labels = np.asarray(get_labels(dataset))

    with open(
        path,
        "w",
        newline="",
        encoding="utf-8",
    ) as f:
        writer = csv.writer(f)

        writer.writerow([
            "client",
            "samples",
            "active_classes",
            "normalized_entropy",
            "top_class",
            "top_class_samples",
        ])

        for k, indices in partitions.items():
            local = labels[
                np.asarray(indices, dtype=int)
            ]

            counts = np.bincount(
                local,
                minlength=num_classes,
            )

            top_class = int(np.argmax(counts))
            top_count = int(counts[top_class])

            writer.writerow([
                k + 1,
                len(indices),
                int(np.count_nonzero(counts)),
                normalized_label_entropy(
                    dataset,
                    indices,
                    num_classes,
                ),
                top_class,
                top_count,
            ])


def run_fedavg(
    args,
    train_dataset,
    val_dataset,
    partitions,
    output_dir,
    device,
):
    method_name = (
        "FedProx" if args.method == "fedprox"
        else "SCAFFOLD" if args.method == "scaffold"
        else "FedNova" if args.method == "fednova"
        else "FedAvg"
    )

    weights = Swin3D_T_Weights.DEFAULT

    model = swin3d_t(weights=weights)
    model.head = nn.Linear(
        model.head.in_features,
        args.num_classes,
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

    groups = base.build_group_map(model)
    costs = base.group_costs_bytes(
        model,
        groups,
    )

    full_param_mb = (
        sum(costs.values()) / (1024 ** 2)
    )

    uplink_ref = (
        full_param_mb * args.clients
    )

    is_scaffold = args.method == "scaffold"
    is_fednova = args.method == "fednova"

    if is_fednova:
        if args.resume:
            raise ValueError("FedNova resume not supported")

        if args.weight_decay != 0:
            raise ValueError("FedNova requires zero weight decay")

        zero_control = init_controls(model)

        # One int64 successful-step count per client.
        uplink_ref += 8 * args.clients / (1024 ** 2)

    if is_scaffold:
        if args.resume:
            raise ValueError("SCAFFOLD resume not supported yet")

        server_control = init_controls(model)

        client_controls = [
            init_controls(model)
            for _ in range(args.clients)
        ]

        control_mib = sum(
            t.numel() * t.element_size()
            for t in server_control.values()
        ) / (1024 ** 2)

        uplink_ref += control_mib * args.clients

    metrics_path = (
        output_dir / "round_metrics.csv"
    )

    with open(
        metrics_path,
        "w",
        newline="",
        encoding="utf-8",
    ) as f:
        csv.writer(f).writerow([
            "round",
            "mean_client_loss",
            "val_loss",
            "top1",
            "top5",
            "uplink_mb_round",
            "cumulative_uplink_mb",
            "downlink_mib_round",
            "total_mib_round",
            "cumulative_downlink_mib",
            "cumulative_total_mib",
            "total_reduction_pct",
            "round_sec",
            "peak_gpu_mb",
        ])

    cumulative = 0.0
    best_top1 = -1.0
    start_all = time.time()
    start_round = 1
    legacy_resume = False

    import shutil
    import random

    if args.resume is not None:
        if args.method != "fedavg":
            raise ValueError("Only FedAvg resume supported here")

        source = Path(args.resume)
        checkpoint = torch.load(
            source, map_location="cpu",
            weights_only=False
        )

        saved = checkpoint["args"]

        for key in (
            "method", "dataset", "beta", "clients",
            "seed", "local_epochs", "batch_size",
            "num_frames", "workers", "lr",
            "weight_decay", "root", "splits"
        ):
            if saved.get(key) != getattr(args, key):
                raise ValueError(f"Resume mismatch: {key}")

        completed = int(checkpoint["round"])

        if not 0 < completed < args.rounds:
            raise ValueError("Invalid checkpoint round")

        with open(
            source.parent / "round_metrics.csv",
            newline="", encoding="utf-8-sig"
        ) as f:
            reader = csv.DictReader(f)
            fields = reader.fieldnames
            history = [
                row for row in reader
                if int(row["round"]) <= completed
            ]

        if [int(x["round"]) for x in history] != list(
            range(1, completed + 1)
        ):
            raise ValueError("Incomplete round history")

        model.load_state_dict(
            checkpoint["model_state_dict"], strict=True
        )

        cumulative = float(
            history[-1]["cumulative_uplink_mb"]
        )
        best_top1 = float(checkpoint["best_top1"])
        start_round = completed + 1

        with open(
            output_dir / "round_metrics.csv",
            "w", newline="", encoding="utf-8"
        ) as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(history)

        shutil.copy2(
            source.parent / "best.pt",
            output_dir / "best.pt"
        )

        rng = checkpoint.get("rng_state")
        legacy_resume = checkpoint.get("legacy_resume", False)

        if rng is not None:
            random.setstate(rng["python"])
            np.random.set_state(rng["numpy"])
            torch.set_rng_state(rng["torch"])
            if torch.cuda.is_available() and rng["cuda"] is not None:
                torch.cuda.set_rng_state_all(rng["cuda"])
        else:
            legacy_resume = True
            print("WARNING: Legacy checkpoint without RNG state")

        print(f"Resuming FedAvg from round {start_round}")
        print(f"Restored uplink: {cumulative:.2f} MiB")

    for r in range(start_round, args.rounds + 1):
        print("")
        print("=" * 88)
        print(
            f"{method_name} Non-IID Round "
            f"{r}/{args.rounds}"
        )
        print("=" * 88)

        round_start = time.time()

        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()

        global_params = (
            base.clone_named_parameters(model)
        )

        client_params = []
        client_sizes = []
        client_losses = []
        client_steps = []

        for k in range(args.clients):
            indices = partitions[k]

            client_ds = Subset(
                train_dataset,
                indices,
            )

            loader = DataLoader(
                client_ds,
                batch_size=args.batch_size,
                shuffle=True,
                num_workers=args.workers,
                pin_memory=(device.type == "cuda"),
            )

            restore_global_parameters(
                model,
                global_params,
            )

            t0 = time.time()

            if is_scaffold:

                loss, new_control, steps = train_client_scaffold(
                    model,
                    loader,
                    criterion,
                    device,
                    args.local_epochs,
                    args.lr,
                    server_control,
                    client_controls[k],
                )

                client_controls[k] = new_control

                print(f"SCAFFOLD successful steps: {steps}")

            elif is_fednova:

                loss, _, steps = train_client_scaffold(
                    model,
                    loader,
                    criterion,
                    device,
                    args.local_epochs,
                    args.lr,
                    zero_control,
                    zero_control,
                )

                client_steps.append(steps)

                print(f"FedNova successful steps: {steps}")

            elif args.method == "fedprox":
                loss = train_client_fedprox(
                    model,
                    loader,
                    criterion,
                    device,
                    args.local_epochs,
                    args.lr,
                    args.weight_decay,
                    mu=args.mu,
                )
            else:
                loss = base.train_client(
                    model,
                    loader,
                    criterion,
                    device,
                    args.local_epochs,
                    args.lr,
                    args.weight_decay,
                )

            sec = time.time() - t0

            client_params.append(
                clone_local_parameters(model)
            )
            client_sizes.append(
                len(client_ds)
            )
            client_losses.append(
                loss
            )

            print(
                f"Client {k+1}/{args.clients} "
                f"| samples={len(client_ds)} "
                f"| H={normalized_label_entropy(train_dataset, indices):.3f} "
                f"| classes={active_class_count(train_dataset, indices)} "
                f"| loss={loss:.4f} "
                f"| time={sec:.1f}s"
            )

        if is_scaffold:

            fedavg_parameter_aggregate(
                model,
                client_params,
                [1] * args.clients,
            )

            with torch.no_grad():
                for name in server_control:
                    server_control[name].zero_()

                    for ci in client_controls:
                        server_control[name].add_(
                            ci[name],
                            alpha=1.0 / args.clients
                        )

        elif is_fednova:

            tau_eff = fednova_aggregate(
                model,
                global_params,
                client_params,
                client_sizes,
                client_steps,
            )

            print(f"FedNova effective steps: {tau_eff:.6f}")

            with open(
                output_dir / "fednova_steps.csv",
                "a",
                newline="",
                encoding="utf-8",
            ) as log:

                writer = csv.writer(log)

                if r == 1:
                    writer.writerow([
                        "round", "client", "samples",
                        "successful_steps", "tau_eff"
                    ])

                for k, (n, t) in enumerate(
                    zip(client_sizes, client_steps)
                ):
                    writer.writerow([
                        r, k + 1, n, t, tau_eff
                    ])

        else:
            fedavg_parameter_aggregate(
                model,
                client_params,
                client_sizes,
            )

        val = base.evaluate(
            model,
            val_loader,
            criterion,
            device,
        )

        cumulative += uplink_ref

        downlink_mib = (
            full_param_mb * args.clients
            if is_fednova else uplink_ref
        )
        total_mib = uplink_ref + downlink_mib
        cumulative_downlink = r * downlink_mib
        cumulative_total = cumulative + cumulative_downlink
        fedavg_total = (
            2 * full_param_mb * args.clients
        )

        total_reduction = 100.0 * (
            1.0 - total_mib / fedavg_total
        )
        round_sec = (
            time.time() - round_start
        )

        peak_gpu_mb = (
            torch.cuda.max_memory_allocated()
            / (1024 ** 2)
            if device.type == "cuda"
            else 0.0
        )

        mean_loss = float(
            np.mean(client_losses)
        )

        print("")
        print("Round Results")
        print(f"Downlink: {downlink_mib:.2f} MiB")
        print(f"Total payload: {total_mib:.2f} MiB")
        print(f"Cumulative total: {cumulative_total:.2f} MiB")
        print(f"Total reduction: {total_reduction:.2f}%")
        print("-" * 88)
        print(
            f"Mean client loss  : "
            f"{mean_loss:.4f}"
        )
        print(
            f"Validation Top-1  : "
            f"{val['top1']:.2f} %"
        )
        print(
            f"Validation Top-5  : "
            f"{val['top5']:.2f} %"
        )
        print(
            f"Uplink / round    : "
            f"{uplink_ref:.2f} MB"
        )
        print(
            f"Cumulative uplink : "
            f"{cumulative:.2f} MB"
        )

        with open(
            metrics_path,
            "a",
            newline="",
            encoding="utf-8",
        ) as f:
            csv.writer(f).writerow([
                r,
                mean_loss,
                val["loss"],
                val["top1"],
                val["top5"],
                uplink_ref,
                cumulative,
                downlink_mib,
                total_mib,
                cumulative_downlink,
                cumulative_total,
                total_reduction,
                round_sec,
                peak_gpu_mb,
            ])

        if val["top1"] > best_top1:
            best_top1 = val["top1"]

            torch.save(
                {
                    "round": r,
                    "model_state_dict":
                        model.state_dict(),
                    "best_top1":
                        best_top1,
                    "beta":
                        args.beta,
                    "args":
                        vars(args),
                },
                output_dir / "best.pt",
            )

        if args.method == "fedavg":
            latest = {
                "round": r,
                "model_state_dict": model.state_dict(),
                "best_top1": best_top1,
                "args": vars(args),
                "legacy_resume": legacy_resume,
                "rng_state": {
                    "python": random.getstate(),
                    "numpy": np.random.get_state(),
                    "torch": torch.get_rng_state(),
                    "cuda": torch.cuda.get_rng_state_all()
                    if torch.cuda.is_available() else None
                }
            }

            tmp = output_dir / "latest.tmp"
            torch.save(latest, tmp)
            tmp.replace(output_dir / "latest.pt")

        if is_fednova:
            checkpoint = {
                "round": r,
                "model_state_dict": model.state_dict(),
                "best_top1": best_top1,
                "args": vars(args),
                "client_steps": client_steps,
                "tau_eff": tau_eff,
            }

            tmp = output_dir / "latest.tmp"
            torch.save(checkpoint, tmp)
            tmp.replace(output_dir / "latest.pt")

        if is_scaffold:
            checkpoint = {
                "round": r,
                "model_state_dict": model.state_dict(),
                "server_control": server_control,
                "client_controls": client_controls,
                "best_top1": best_top1,
                "args": vars(args),
            }

            tmp = output_dir / "latest.tmp"
            torch.save(checkpoint, tmp)
            tmp.replace(output_dir / "latest.pt")

    return {
        "method":
            method_name,
        "beta":
            args.beta,
        "best_top1":
            best_top1,
        "uplink_mb_per_round":
            uplink_ref,
        "cumulative_uplink_mb":
            cumulative,
        "cumulative_downlink_mib":
            cumulative_downlink,
        "cumulative_total_mib":
            cumulative_total,
        "total_reduction_pct":
            total_reduction,
        "runtime_sec":
            time.time() - start_all,
    }


def run_fedst(
    args,
    train_dataset,
    val_dataset,
    partitions,
    output_dir,
    device,
):
    weights = Swin3D_T_Weights.DEFAULT

    model = swin3d_t(weights=weights)
    model.head = nn.Linear(
        model.head.in_features,
        args.num_classes,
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

    groups = base.build_group_map(model)
    costs = base.group_costs_bytes(
        model,
        groups,
    )

    full_param_bytes = sum(
        costs.values()
    )

    full_param_mb = (
        full_param_bytes
        / (1024 ** 2)
    )

    fedavg_uplink = (
        full_param_mb * args.clients
    )

    metrics_path = (
        output_dir / "round_metrics.csv"
    )

    selection_path = (
        output_dir / "client_selection.csv"
    )

    if args.resume is None:
        with open(
            metrics_path,
            "w",
            newline="",
            encoding="utf-8",
        ) as f:
            csv.writer(f).writerow([
                "round",
                "mean_client_loss",
                "val_loss",
                "top1",
                "top5",
                "uplink_mb_round",
                "fedavg_reference_mb",
                "comm_reduction_pct",
                "cumulative_uplink_mb",
                "downlink_mib_round",
                "total_mib_round",
                "cumulative_downlink_mib",
                "cumulative_total_mib",
                "total_reduction_pct",
                "round_sec",
                "peak_gpu_mb",
            ])

        with open(
            selection_path,
            "w",
            newline="",
            encoding="utf-8",
        ) as f:
            csv.writer(f).writerow([
                "round",
                "client",
                "samples",
                "heterogeneity_entropy",
                "quality_raw",
                "quality_norm",
                "gamma",
                "selected_mb",
                "bandwidth_score",
                "budget_bytes",
                "selected_bytes",
                "budget_utilization",
                "selection_ms",
                "aggregation_weight",
                "selected_groups",
            ])

    cumulative = 0.0
    best_top1 = -1.0
    start_all = time.time()

    import random
    import shutil

    start_round = 1
    legacy_resume = False

    if args.resume is not None:

        source = Path(args.resume)
        checkpoint = torch.load(
            source, map_location="cpu",
            weights_only=False
        )

        for key, value in checkpoint["args"].items():
            if key not in {"output", "resume", "rounds"}:
                if vars(args).get(key) != value:
                    raise ValueError(
                        f"Resume configuration mismatch: {key}"
                    )

        completed = int(checkpoint["round"])

        if not 0 < completed < args.rounds:
            raise ValueError("Invalid resume round")

        model.load_state_dict(
            checkpoint["model_state_dict"],
            strict=True
        )

        for filename in [
            "round_metrics.csv",
            "client_selection.csv",
        ]:
            with open(
                source.parent / filename,
                encoding="utf-8-sig",
                newline=""
            ) as f:
                reader = csv.DictReader(f)
                fields = reader.fieldnames
                rows = [
                    row for row in reader
                    if int(row["round"]) <= completed
                ]

            expected = (
                completed if filename == "round_metrics.csv"
                else completed * args.clients
            )

            if len(rows) != expected:
                raise ValueError("Incomplete CSV history")

            with open(
                output_dir / filename,
                "w", newline="", encoding="utf-8"
            ) as f:
                writer = csv.DictWriter(f, fieldnames=fields)
                writer.writeheader()
                writer.writerows(rows)

        with open(metrics_path, newline="") as f:
            history = list(csv.DictReader(f))

        cumulative = float(
            history[-1]["cumulative_uplink_mb"]
        )

        best_top1 = float(checkpoint["best_top1"])
        start_round = completed + 1

        shutil.copy2(
            source.parent / "best.pt",
            output_dir / "best.pt"
        )

        legacy_resume = checkpoint.get(
            "legacy_resume", False
        )

        if "rng_state" in checkpoint:
            rng = checkpoint["rng_state"]
            random.setstate(rng["python"])
            np.random.set_state(rng["numpy"])
            torch.set_rng_state(rng["torch"])

            if device.type == "cuda":
                torch.cuda.set_rng_state_all(rng["cuda"])
        else:
            legacy_resume = True
            print("WARNING: Legacy checkpoint without RNG states")

        print(f"Resuming from round {start_round}")

    for r in range(start_round, args.rounds + 1):
        print("")
        print("=" * 88)
        print(
            f"FedST-ViT Non-IID Round "
            f"{r}/{args.rounds}"
        )
        print("=" * 88)

        round_start = time.time()

        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()

        global_params = (
            base.clone_named_parameters(model)
        )

        client_records = []

        for k in range(args.clients):
            indices = partitions[k]

            client_ds = Subset(
                train_dataset,
                indices,
            )

            loader = DataLoader(
                client_ds,
                batch_size=args.batch_size,
                shuffle=True,
                num_workers=args.workers,
                pin_memory=(device.type == "cuda"),
            )

            restore_global_parameters(
                model,
                global_params,
            )

            t0 = time.time()

            loss = base.train_client(
                model,
                loader,
                criterion,
                device,
                args.local_epochs,
                args.lr,
                args.weight_decay,
            )

            calibration_batch = next(
                iter(loader)
            )

            block_responses = estimate_block_responses(
                model,
                calibration_batch,
                device,
                groups,
            )

            updates, utilities, magnitudes = compute_block_utilities(
                model,
                global_params,
                groups,
                block_responses,
                args.alpha,
            )

            from e10_mask_diagnostic import log_mask_diagnostic
            log_mask_diagnostic(
                output_dir, r, k + 1, utilities, magnitudes, costs, args.seed
            )

            H = normalized_label_entropy(
                train_dataset,
                indices,
                num_classes=args.num_classes,
            )

            quality = float(
                np.mean(
                    list(
                        utilities.values()
                    )
                )
            )

            sec = time.time() - t0

            client_records.append({
                "samples":
                    len(client_ds),
                "loss":
                    loss,
                "updates":
                    updates,
                "utilities":
                    utilities,
                "magnitudes":
                    magnitudes,
                "diversity":
                    H,
                "quality_raw":
                    quality,
            })

            print(
                f"Client {k+1}/{args.clients} "
                f"| samples={len(client_ds)} "
                f"| H={H:.3f} "
                f"| classes={active_class_count(train_dataset, indices)} "
                f"| Q={quality:.6e} "
                f"| loss={loss:.4f} "
                f"| time={sec:.1f}s"
            )

        q_norm = base.minmax_list([
            rec["quality_raw"]
            for rec in client_records
        ])

        bandwidth = bandwidth_profiles(
            args.clients,
            args.resource_mode,
            args.seed,
        )

        for i, rec in enumerate(
            client_records
        ):
            minimum = minimum_budget_bytes(costs)
            floor = minimum / full_param_bytes

            if args.fixed_gamma is not None:
                gamma = args.fixed_gamma

                if not floor <= gamma <= 1.0:
                    raise ValueError("Fixed budget is infeasible")

                budget = max(
                    minimum,
                    int(gamma * full_param_bytes),
                )
            else:
                gamma, budget = adaptive_budget(
                    bandwidth[i],
                    q_norm[i],
                    rec["diversity"],
                    args.eta_b,
                    args.eta_q,
                    args.eta_h,
                    args.gamma_min,
                    args.gamma_max,
                    minimum,
                    full_param_bytes,
                )

            rec["bandwidth"] = bandwidth[i]

            scores = (
                rec["magnitudes"]
                if args.selection == "magnitude"
                else rec["utilities"]
            )

            selection_start = time.perf_counter()

            if args.selector == "matched":

                if args.fixed_gamma is None:
                    raise ValueError("Matched selector requires fixed gamma")

                selected, selected_bytes = select_groups_matched(
                    scores,
                    costs,
                    budget,
                    r,
                    mode=args.selection,
                    seed=args.seed + 1009 * r + i,
                )

            elif args.selector == "rotating" and args.selection != "random":
                selected, selected_bytes = select_groups_rotating(
                    scores, costs, budget, r
                )
            elif args.selector == "exact" and args.selection != "random":
                selected, selected_bytes = select_groups_exact(
                    scores, costs, budget
                )
            else:
                selected, selected_bytes = select_groups_v2(
                    scores,
                    costs,
                    budget,
                    mode=args.selection,
                    seed=args.seed + 1009 * r + i,
                )

            rec["selection_ms"] = (
                time.perf_counter() - selection_start
            ) * 1000.0

            assert selected_bytes <= budget

            rec["budget_bytes"] = budget
            rec["budget_utilization"] = selected_bytes / budget

            rec["quality_norm"] = (
                q_norm[i]
            )
            rec["gamma"] = gamma
            rec["selected_groups"] = (
                selected
            )
            rec["selected_bytes"] = (
                selected_bytes
            )
            rec["mean_selected_utility"] = float(
                np.mean([
                    rec["utilities"][g]
                    for g in selected
                ])
            )

        omegas = aggregation_weights(
            client_records,
            mode=args.aggregation,
            lambda_q=args.lambda_q,
            lambda_h=args.lambda_h,
        )

        restore_global_parameters(
            model,
            global_params,
        )

        base.apply_sparse_aggregation(
            model,
            client_records,
            omegas,
        )

        val = base.evaluate(
            model,
            val_loader,
            criterion,
            device,
        )

        uplink_mb = (
            sum(
                rec["selected_bytes"]
                for rec in client_records
            )
            / (1024 ** 2)
        )

        reduction = (
            100.0
            * (
                1.0
                - uplink_mb
                / fedavg_uplink
            )
        )

        cumulative += uplink_mb

        downlink_mib = fedavg_uplink
        total_mib = uplink_mb + downlink_mib
        cumulative_downlink = r * downlink_mib
        cumulative_total = cumulative + cumulative_downlink

        total_reduction = 100.0 * (
            1.0 - total_mib / (2.0 * fedavg_uplink)
        )
        round_sec = (
            time.time() - round_start
        )

        peak_gpu_mb = (
            torch.cuda.max_memory_allocated()
            / (1024 ** 2)
            if device.type == "cuda"
            else 0.0
        )

        mean_loss = float(
            np.mean([
                rec["loss"]
                for rec in client_records
            ])
        )

        print("")
        print("Round Results")
        print(f"Downlink: {downlink_mib:.2f} MiB")
        print(f"Total payload: {total_mib:.2f} MiB")
        print(f"Cumulative total: {cumulative_total:.2f} MiB")
        print(f"Total reduction: {total_reduction:.2f}%")
        print("-" * 88)
        print(
            f"Mean client loss   : "
            f"{mean_loss:.4f}"
        )
        print(
            f"Validation Top-1   : "
            f"{val['top1']:.2f} %"
        )
        print(
            f"Validation Top-5   : "
            f"{val['top5']:.2f} %"
        )
        print(
            f"FedST uplink       : "
            f"{uplink_mb:.2f} MB"
        )
        print(
            f"FedAvg reference   : "
            f"{fedavg_uplink:.2f} MB"
        )
        print(
            f"Comm. reduction    : "
            f"{reduction:.2f} %"
        )
        print(
            f"Cumulative uplink  : "
            f"{cumulative:.2f} MB"
        )

        for i, rec in enumerate(
            client_records
        ):
            print(
                f"  C{i+1}: "
                f"H={rec['diversity']:.3f}, "
                f"gamma={rec['gamma']:.3f}, "
                f"selected={rec['selected_bytes']/(1024**2):.2f} MB, "
                f"omega={omegas[i]:.3f}"
            )

        with open(
            metrics_path,
            "a",
            newline="",
            encoding="utf-8",
        ) as f:
            csv.writer(f).writerow([
                r,
                mean_loss,
                val["loss"],
                val["top1"],
                val["top5"],
                uplink_mb,
                fedavg_uplink,
                reduction,
                cumulative,
                downlink_mib,
                total_mib,
                cumulative_downlink,
                cumulative_total,
                total_reduction,
                round_sec,
                peak_gpu_mb,
            ])

        with open(
            selection_path,
            "a",
            newline="",
            encoding="utf-8",
        ) as f:
            writer = csv.writer(f)

            for i, rec in enumerate(
                client_records
            ):
                writer.writerow([
                    r,
                    i + 1,
                    rec["samples"],
                    rec["diversity"],
                    rec["quality_raw"],
                    rec["quality_norm"],
                    rec["gamma"],
                    rec["selected_bytes"]
                    / (1024 ** 2),
                    rec["bandwidth"],
                    rec["budget_bytes"],
                    rec["selected_bytes"],
                    rec["budget_utilization"],
                    rec["selection_ms"],
                    omegas[i],
                    ";".join(
                        rec["selected_groups"]
                    ),
                ])

        if val["top1"] > best_top1:
            best_top1 = val["top1"]

            torch.save(
                {
                    "round":
                        r,
                    "model_state_dict":
                        model.state_dict(),
                    "best_top1":
                        best_top1,
                    "beta":
                        args.beta,
                    "args":
                        vars(args),
                },
                output_dir / "best.pt",
            )

        latest = {
            "round": r,
            "model_state_dict": model.state_dict(),
            "best_top1": best_top1,
            "args": vars(args),
            "cumulative_uplink_mb": cumulative,
            "cumulative_downlink_mib": cumulative_downlink,
            "cumulative_total_mib": cumulative_total,
            "legacy_resume": legacy_resume,
            "rng_state": {
                "python": random.getstate(),
                "numpy": np.random.get_state(),
                "torch": torch.get_rng_state(),
                "cuda": (
                    torch.cuda.get_rng_state_all()
                    if device.type == "cuda" else []
                ),
            },
        }

        temporary = output_dir / "latest.tmp"
        torch.save(latest, temporary)
        temporary.replace(output_dir / "latest.pt")

        del latest
        del client_records

        if device.type == "cuda":
            torch.cuda.empty_cache()

    return {
        "method":
            "FedST-ViT",
        "beta":
            args.beta,
        "best_top1":
            best_top1,
        "fedavg_reference_mb_per_round":
            fedavg_uplink,
        "cumulative_uplink_mb":
            cumulative,
        "cumulative_downlink_mib":
            cumulative_downlink,
        "cumulative_total_mib":
            cumulative_total,
        "total_reduction_pct":
            total_reduction,
        "runtime_sec":
            time.time() - start_all,
    }


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Exp-3: Non-IID UCF101/HMDB51 comparison "
            "for FedAvg and FedST-ViT"
        )
    )

    parser.add_argument(
        "--root",
        required=True,
    )

    parser.add_argument(
        "--splits",
        required=True,
    )

    parser.add_argument(
        "--method",
        choices=["fedavg", "fedprox", "fedst", "scaffold", "fednova", "heterofl", "fedvit", "eftvit"],
        required=True,
    )

    parser.add_argument(
        "--partition",
        choices=["iid", "dirichlet"],
        default="dirichlet",
    )

    parser.add_argument(
        "--beta",
        type=float,
        default=0.1,
    )

    parser.add_argument(
        "--clients",
        type=int,
        default=5,
    )

    parser.add_argument(
        "--rounds",
        type=int,
        default=5,
    )

    parser.add_argument(
        "--local-epochs",
        type=int,
        default=1,
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=2,
    )

    parser.add_argument(
        "--num-frames",
        type=int,
        default=16,
    )

    parser.add_argument(
        "--workers",
        type=int,
        default=2,
    )

    parser.add_argument(
        "--lr",
        type=float,
        default=1e-4,
    )

    parser.add_argument(
        "--weight-decay",
        type=float,
        default=0.05,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    parser.add_argument(
        "--alpha",
        type=float,
        default=0.5,
    )

    parser.add_argument(
        "--eta-b",
        type=float,
        default=0.35,
    )

    parser.add_argument(
        "--eta-q",
        type=float,
        default=0.45,
    )

    parser.add_argument(
        "--eta-h",
        type=float,
        default=0.20,
    )

    parser.add_argument(
        "--gamma-min",
        type=float,
        default=0.35,
    )

    parser.add_argument(
        "--gamma-max",
        type=float,
        default=0.65,
    )

    parser.add_argument(
        "--output",
        default=None,
    )

    parser.add_argument(
        "--smoke",
        action="store_true",
    )

    parser.add_argument(
        "--selection",
        choices=["stu", "magnitude", "random"],
        default="stu",
    )

    parser.add_argument(
        "--selector",
        choices=["greedy", "exact", "rotating", "matched"],
        default="greedy",
    )

    parser.add_argument(
        "--fixed-gamma",
        type=float,
        default=None,
    )

    parser.add_argument(
        "--resource-mode",
        choices=["homogeneous", "heterogeneous"],
        default="heterogeneous",
    )

    parser.add_argument(
        "--aggregation",
        choices=["sample", "haa"],
        default="haa",
    )

    parser.add_argument(
        "--lambda-q",
        type=float,
        default=0.5,
    )

    parser.add_argument(
        "--lambda-h",
        type=float,
        default=0.5,
    )

    parser.add_argument("--resume", default=None)

    parser.add_argument(
        "--mu", type=float, default=0.01
    )

    parser.add_argument(
        "--dataset",
        choices=["ucf101", "hmdb51"],
        default="ucf101"
    )

    args = parser.parse_args()

    args.num_classes = (
        101 if args.dataset == "ucf101" else 51
    )

    if args.resume is not None:
        if args.method not in ("fedst", "fedavg") or args.smoke:
            raise ValueError(
                "Resume supports full FedST and FedAvg runs"
            )

    split_dir = Path(args.splits)

    expected_split = {
        "ucf101": "ucf101_v2",
        "hmdb51": "hmdb51_v1",
    }[args.dataset]

    if split_dir.resolve().name != expected_split:
        raise ValueError(
            f"Corrected {expected_split} split required"
        )

    for filename in [
        "trainlist01.txt",
        "vallist01.txt",
        "testlist01.txt",
        "classInd.txt",
        "split_audit.json",
    ]:
        if not (split_dir / filename).is_file():
            raise FileNotFoundError(split_dir / filename)

    seed_everything(args.seed)

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    weights = Swin3D_T_Weights.DEFAULT
    transform = weights.transforms()

    train_dataset = UCF101DatasetV2(
        args.root,
        args.splits,
        mode="train",
        split=1,
        num_frames=args.num_frames,
        transform=transform,
    )

    val_dataset = UCF101DatasetV2(
        args.root,
        args.splits,
        mode="val",
        split=1,
        num_frames=args.num_frames,
        transform=transform,
    )

    print(f"Training samples: {len(train_dataset)}")
    print(f"Validation samples: {len(val_dataset)}")
    print("Official test set excluded from training")

    if args.smoke:
        import random
        rng = random.Random(args.seed)

        train_dataset = Subset(
            train_dataset,
            rng.sample(range(len(train_dataset)), min(250, len(train_dataset))),
        )

        val_dataset = Subset(
            val_dataset,
            rng.sample(range(len(val_dataset)), min(50, len(val_dataset))),
        )

        args.rounds = 1

        print("SMOKE MODE ENABLED")
        print("Smoke train:", len(train_dataset))
        print("Smoke validation:", len(val_dataset))

    if args.partition == "iid":
        if args.resume is not None:
            raise ValueError("IID resume not enabled")
        partitions = iid_partition(
            train_dataset,
            args.clients,
            args.seed,
        )
    else:
        partitions = dirichlet_partition(
            train_dataset,
            args.clients,
            args.beta,
            args.seed,
            min_client_samples=(
                10 if args.smoke else 100
            ),
        )

    if args.output is None:
        raise ValueError("Explicit --output required")

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=False)

    save_partition_report(
        output_dir
        / "partition_summary.csv",
        train_dataset,
        partitions,
    )

    print("=" * 88)
    print(f"Exp-3: {args.partition.upper()} {args.dataset.upper()}")
    print("=" * 88)
    print(
        f"Method       : {args.method}"
    )
    print(
        f"Partition: {args.partition}, beta: {args.beta if args.partition == chr(100)+chr(105)+chr(114)+chr(105)+chr(99)+chr(104)+chr(108)+chr(101)+chr(116) else None}"
    )
    print(
        f"Clients      : {args.clients}"
    )
    print(
        f"Rounds       : {args.rounds}"
    )
    print(
        f"GPU          : "
        f"{torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}"
    )
    print("=" * 88)

    print("")
    print("Partition summary:")

    for k in range(
        args.clients
    ):
        print(
            f"  Client {k+1}: "
            f"samples={len(partitions[k])}, "
            f"classes={active_class_count(train_dataset, partitions[k])}, "
            f"H={normalized_label_entropy(train_dataset, partitions[k]):.3f}"
        )

    if args.method == "eftvit":
        from eftvit_runner_v1 import run_eftvit

        summary = run_eftvit(
            args,
            train_dataset,
            val_dataset,
            partitions,
            output_dir,
            device,
            base,
            get_labels,
        )

    elif args.method == "fedvit":
        from fedvit_runner_v2 import run_fedvit

        summary = run_fedvit(
            args,
            train_dataset,
            val_dataset,
            partitions,
            output_dir,
            device,
            base,
        )

    elif args.method == "heterofl":
        from heterofl_runner_v1 import run_heterofl

        summary = run_heterofl(
            args,
            train_dataset,
            val_dataset,
            partitions,
            output_dir,
            device,
            base,
        )

    elif args.method in {"fedavg", "fedprox", "scaffold", "fednova"}:
        summary = run_fedavg(
            args,
            train_dataset,
            val_dataset,
            partitions,
            output_dir,
            device,
        )
    else:
        summary = run_fedst(
            args,
            train_dataset,
            val_dataset,
            partitions,
            output_dir,
            device,
        )

    with open(
        output_dir / "summary.json",
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            summary,
            f,
            indent=2,
        )

    print("")
    print("=" * 88)
    print("EXP-3 COMPLETED")
    print("=" * 88)
    print(
        f"Method   : {summary['method']}"
    )
    print(
        f"Beta     : {summary['beta']}"
    )
    print(
        f"Best Top-1: {summary['best_top1']:.2f} %"
    )
    print(
        f"Output   : {output_dir.resolve()}"
    )
    print("=" * 88)


if __name__ == "__main__":
    main()
