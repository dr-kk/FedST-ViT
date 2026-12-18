import argparse
import csv
import json
import math
import random
import time
from collections import defaultdict
from pathlib import Path

import av
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, Subset
from torchvision.models.video import swin3d_t, Swin3D_T_Weights


def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def decode_video_pyav(path: Path) -> torch.Tensor:
    frames = []
    container = av.open(str(path), metadata_errors="replace")
    try:
        for frame in container.decode(video=0):
            frames.append(frame.to_ndarray(format="rgb24"))
    finally:
        container.close()
    if not frames:
        raise RuntimeError(f"No frames decoded from: {path}")
    return torch.from_numpy(np.stack(frames, axis=0))


class UCF101Dataset(Dataset):
    def __init__(self, root, split_dir, train=True, split=1,
                 num_frames=16, transform=None):
        self.root = Path(root)
        self.split_dir = Path(split_dir)
        self.num_frames = num_frames
        self.transform = transform
        if not self.root.exists():
            raise FileNotFoundError(f"Dataset root not found: {self.root}")
        if not self.split_dir.exists():
            raise FileNotFoundError(f"Split folder not found: {self.split_dir}")

        class_file = self.split_dir / "classInd.txt"
        self.class_to_idx = {}
        with open(class_file, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    idx, name = line.strip().split()
                    self.class_to_idx[name] = int(idx) - 1

        self.samples = []
        if train:
            list_file = self.split_dir / f"trainlist0{split}.txt"
            with open(list_file, "r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        rel, label = line.strip().split()
                        self.samples.append((self.root / Path(rel), int(label) - 1))
        else:
            list_file = self.split_dir / f"testlist0{split}.txt"
            with open(list_file, "r", encoding="utf-8") as f:
                for line in f:
                    rel = line.strip()
                    if rel:
                        rp = Path(rel)
                        self.samples.append(
                            (self.root / rp, self.class_to_idx[rp.parts[0]])
                        )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, label = self.samples[index]
        try:
            video = decode_video_pyav(path)
            ids = torch.linspace(
                0, video.shape[0] - 1, self.num_frames
            ).round().long()
            video = video[ids].permute(0, 3, 1, 2)
            if self.transform is not None:
                video = self.transform(video)
            return video, label
        except Exception as e:
            print(f"[WARN] Decode failed: {path} | {e}")
            return self.__getitem__((index + 1) % len(self.samples))


def accuracy_topk(logits, targets, topk=(1, 5)):
    _, pred = logits.topk(max(topk), 1, True, True)
    pred = pred.t()
    correct = pred.eq(targets.view(1, -1).expand_as(pred))
    return [
        correct[:k].reshape(-1).float().sum().item()
        for k in topk
    ]


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    loss_sum = top1 = top5 = total = 0.0
    for videos, labels in loader:
        videos = videos.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        with torch.autocast(
            device_type="cuda", dtype=torch.float16,
            enabled=(device.type == "cuda")
        ):
            logits = model(videos)
            loss = criterion(logits, labels)
        b = labels.size(0)
        c1, c5 = accuracy_topk(logits, labels)
        loss_sum += loss.item() * b
        top1 += c1
        top5 += c5
        total += b
    return {
        "loss": loss_sum / max(total, 1),
        "top1": 100.0 * top1 / max(total, 1),
        "top5": 100.0 * top5 / max(total, 1),
    }


def iid_partition(n, k, seed):
    rng = np.random.default_rng(seed)
    idx = np.arange(n)
    rng.shuffle(idx)
    chunks = np.array_split(idx, k)
    return {i: chunks[i].tolist() for i in range(k)}


def parameter_group_name(name):
    parts = name.split(".")
    if name.startswith("patch_embed."):
        return "patch_embed"
    if name.startswith("features.") and len(parts) >= 2:
        if len(parts) >= 3 and parts[2].isdigit():
            return ".".join(parts[:3])
        return ".".join(parts[:2])
    if name.startswith("norm."):
        return "norm"
    if name.startswith("head."):
        return "head"
    return parts[0]


def build_group_map(model):
    groups = defaultdict(list)
    for name, _ in model.named_parameters():
        groups[parameter_group_name(name)].append(name)
    return dict(groups)


def group_costs_bytes(model, groups):
    named = dict(model.named_parameters())
    return {
        g: sum(named[n].numel() * named[n].element_size() for n in names)
        for g, names in groups.items()
    }


def clone_named_parameters(model):
    return {
        n: p.detach().cpu().clone()
        for n, p in model.named_parameters()
    }


def response_from_tensor(x):
    if not torch.is_tensor(x) or x.ndim != 5:
        return 1.0, 1.0
    x = x.detach().float()
    # torchvision Swin3D intermediate representation is [B,T,H,W,C]
    spatial = x.var(dim=(2, 3), unbiased=False).mean().item()
    temporal = (
        (x[:, 1:] - x[:, :-1]).abs().mean().item()
        if x.shape[1] > 1 else 0.0
    )
    return float(spatial), float(temporal)


@torch.no_grad()
def estimate_stage_responses(model, batch, device):
    responses, handles = {}, []

    def mk(tag):
        def hook(_m, _i, out):
            responses[tag] = response_from_tensor(out)
        return hook

    handles.append(
        model.patch_embed.register_forward_hook(mk("patch_embed"))
    )
    for i, module in enumerate(model.features):
        handles.append(
            module.register_forward_hook(mk(f"features.{i}"))
        )

    model.eval()
    videos = batch[0].to(device, non_blocking=True)
    with torch.autocast(
        device_type="cuda", dtype=torch.float16,
        enabled=(device.type == "cuda")
    ):
        _ = model(videos)

    for h in handles:
        h.remove()
    return responses


def normalize_dict(d):
    if not d:
        return {}
    vals = np.asarray(list(d.values()), dtype=np.float64)
    lo, hi = float(vals.min()), float(vals.max())
    if abs(hi - lo) < 1e-12:
        return {k: 1.0 for k in d}
    return {k: float((v - lo) / (hi - lo)) for k, v in d.items()}


def stage_for_group(group):
    if group == "patch_embed":
        return "patch_embed"
    if group.startswith("features."):
        return ".".join(group.split(".")[:2])
    return "final"


def train_client(model, loader, criterion, device, local_epochs, lr, weight_decay):
    model.train()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=lr, weight_decay=weight_decay
    )
    scaler = torch.amp.GradScaler(
        "cuda", enabled=(device.type == "cuda")
    )
    running_loss, seen = 0.0, 0

    for _ in range(local_epochs):
        for videos, labels in loader:
            videos = videos.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)

            with torch.autocast(
                device_type="cuda", dtype=torch.float16,
                enabled=(device.type == "cuda")
            ):
                logits = model(videos)
                loss = criterion(logits, labels)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            b = labels.size(0)
            running_loss += loss.item() * b
            seen += b

    return running_loss / max(seen, 1)


def compute_group_updates_and_utilities(
    model, global_params, groups, stage_responses, alpha
):
    local_params = dict(model.named_parameters())

    s_norm = normalize_dict({
        tag: st[0] for tag, st in stage_responses.items()
    })
    t_norm = normalize_dict({
        tag: st[1] for tag, st in stage_responses.items()
    })

    updates, utilities = {}, {}
    eps = 1e-12

    for group, names in groups.items():
        group_update = {}
        delta_sq, base_sq = 0.0, 0.0

        for name in names:
            local = local_params[name].detach().cpu()
            base = global_params[name]
            delta = local - base
            group_update[name] = delta
            delta_sq += float(torch.sum(delta.float() ** 2).item())
            base_sq += float(torch.sum(base.float() ** 2).item())

        G = math.sqrt(delta_sq) / (math.sqrt(base_sq) + eps)

        stage = stage_for_group(group)
        if stage == "final":
            As = At = 1.0
        else:
            As = s_norm.get(stage, 1.0)
            At = t_norm.get(stage, 1.0)

        response = (
            alpha * (0.1 + 0.9 * As)
            + (1.0 - alpha) * (0.1 + 0.9 * At)
        )

        updates[group] = group_update
        utilities[group] = G * response

    return updates, utilities


def label_diversity(dataset, indices, num_classes=101):
    if isinstance(dataset, Subset):
        base = dataset.dataset
        resolved = [dataset.indices[i] for i in indices]
    else:
        base = dataset
        resolved = indices

    labels = [base.samples[i][1] for i in resolved]
    counts = np.bincount(labels, minlength=num_classes).astype(np.float64)
    p = counts / max(counts.sum(), 1.0)
    p = p[p > 0]
    entropy = -np.sum(p * np.log(p))
    return float(entropy / np.log(num_classes))


def minmax_list(values):
    arr = np.asarray(values, dtype=np.float64)
    lo, hi = float(arr.min()), float(arr.max())
    if abs(hi - lo) < 1e-12:
        return [1.0] * len(values)
    return [float((v - lo) / (hi - lo)) for v in values]


def select_groups_under_budget(utilities, costs, budget_bytes):
    """Stage-protected selective communication.

    Protect classifier/normalization/patch embedding, retain the
    highest-utility block from each major Swin stage, then fill the
    remaining budget by raw spatio-temporal utility.
    """
    selected = []
    used = 0

    always_keep = ["patch_embed", "norm", "head"]
    stage_prefixes = [
        "features.0.",
        "features.2.",
        "features.4.",
        "features.6.",
    ]

    mandatory = []
    for g in always_keep:
        if g in utilities:
            mandatory.append(g)

    for prefix in stage_prefixes:
        candidates = [g for g in utilities if g.startswith(prefix)]
        if candidates:
            mandatory.append(max(candidates, key=lambda g: utilities[g]))

    mandatory = list(dict.fromkeys(mandatory))

    for g in mandatory:
        if g not in selected:
            selected.append(g)
            used += costs[g]

    remaining = sorted(
        [g for g in utilities if g not in selected],
        key=lambda g: utilities[g],
        reverse=True
    )

    for g in remaining:
        if used + costs[g] <= budget_bytes:
            selected.append(g)
            used += costs[g]

    return selected, used


def apply_sparse_aggregation(global_model, client_records, omegas):
    """Group-wise normalized sparse aggregation.

    For each transmitted group, weights are re-normalized across only
    the clients that selected that group. This prevents sparse groups
    from receiving artificially shrunken updates.
    """
    named_global = dict(global_model.named_parameters())

    all_groups = sorted({
        g
        for record in client_records
        for g in record["selected_groups"]
    })

    with torch.no_grad():
        for group in all_groups:
            active = [
                i for i, record in enumerate(client_records)
                if group in record["selected_groups"]
            ]

            denom = sum(omegas[i] for i in active)
            if denom <= 0:
                local_weights = {i: 1.0 / len(active) for i in active}
            else:
                local_weights = {i: omegas[i] / denom for i in active}

            for i in active:
                record = client_records[i]
                weight = local_weights[i]
                for name, delta in record["updates"][group].items():
                    named_global[name].add_(
                        delta.to(
                            named_global[name].device,
                            dtype=named_global[name].dtype
                        ),
                        alpha=weight
                    )


def restore_global_parameters(model, global_params):
    with torch.no_grad():
        for name, p in model.named_parameters():
            p.copy_(
                global_params[name].to(
                    p.device, dtype=p.dtype
                )
            )


def main():
    parser = argparse.ArgumentParser(
        description="Exp-2B: Stage-Protected FedST-ViT Video Swin-T on UCF101"
    )
    parser.add_argument("--root", required=True)
    parser.add_argument("--splits", required=True)
    parser.add_argument("--split", type=int, default=1, choices=[1, 2, 3])
    parser.add_argument("--clients", type=int, default=5)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--local-epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--num-frames", type=int, default=16)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--eta-b", type=float, default=0.35)
    parser.add_argument("--eta-q", type=float, default=0.45)
    parser.add_argument("--eta-h", type=float, default=0.20)
    parser.add_argument("--gamma-min", type=float, default=0.25)
    parser.add_argument("--gamma-max", type=float, default=0.65)

    parser.add_argument(
        "--output",
        default="runs/exp2b_fedstvit_stageprotected_k5_iid_ucf101"
    )
    parser.add_argument("--smoke", action="store_true")

    args = parser.parse_args()

    if abs(args.eta_b + args.eta_q + args.eta_h - 1.0) > 1e-6:
        raise ValueError("eta-b + eta-q + eta-h must equal 1.")

    seed_everything(args.seed)

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("=" * 88)
    print("Exp-2B: Stage-Protected FedST-ViT + Video Swin-T + UCF101")
    print("=" * 88)
    print(f"PyTorch      : {torch.__version__}")
    print(f"CUDA         : {torch.cuda.is_available()}")
    print(f"CUDA runtime : {torch.version.cuda}")
    print(f"GPU          : {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")
    print(f"Clients      : {args.clients}")
    print(f"Rounds       : {args.rounds}")
    print(f"Local epochs : {args.local_epochs}")
    print("Partition    : IID")
    print(f"alpha        : {args.alpha}")
    print(f"eta(B,Q,H)   : ({args.eta_b}, {args.eta_q}, {args.eta_h})")
    print(f"gamma range  : [{args.gamma_min}, {args.gamma_max}]")
    print("=" * 88)

    weights = Swin3D_T_Weights.DEFAULT
    transform = weights.transforms()

    train_dataset = UCF101Dataset(
        args.root, args.splits, True, args.split,
        args.num_frames, transform
    )
    val_dataset = UCF101Dataset(
        args.root, args.splits, False, args.split,
        args.num_frames, transform
    )

    if args.smoke:
        train_dataset = Subset(
            train_dataset,
            range(min(50, len(train_dataset)))
        )
        val_dataset = Subset(
            val_dataset,
            range(min(20, len(val_dataset)))
        )
        args.rounds = 1
        args.local_epochs = 1
        print("*** SMOKE MODE: 50 train / 20 val / 1 round ***")

    partitions = iid_partition(
        len(train_dataset), args.clients, args.seed
    )

    print("\nClient sample counts:")
    for k in range(args.clients):
        print(f"  Client {k+1}: {len(partitions[k])}")

    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=(device.type == "cuda")
    )

    global_model = swin3d_t(weights=weights)
    in_features = global_model.head.in_features
    global_model.head = nn.Linear(in_features, 101)
    global_model = global_model.to(device)

    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

    groups = build_group_map(global_model)
    costs = group_costs_bytes(global_model, groups)

    full_param_bytes = sum(costs.values())
    full_param_mb = full_param_bytes / (1024 ** 2)
    fedavg_uplink_mb_round = full_param_mb * args.clients

    total_params = sum(
        p.numel() for p in global_model.parameters()
    )

    print(f"\nModel parameters       : {total_params / 1e6:.2f} M")
    print(f"Trainable payload      : {full_param_mb:.2f} MB")
    print(f"Parameter groups       : {len(groups)}")
    print(f"FedAvg uplink reference: {fedavg_uplink_mb_round:.2f} MB/round")

    metrics_csv = output_dir / "round_metrics.csv"
    with open(metrics_csv, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow([
            "round", "mean_client_loss", "val_loss", "top1", "top5",
            "uplink_mb_round", "fedavg_uplink_mb_round",
            "comm_reduction_pct", "cumulative_uplink_mb",
            "round_sec", "peak_gpu_mb"
        ])

    selection_csv = output_dir / "client_selection.csv"
    with open(selection_csv, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow([
            "round", "client", "samples", "diversity",
            "quality_raw", "quality_norm", "bandwidth_norm",
            "gamma", "budget_mb", "selected_mb", "selected_ratio",
            "mean_selected_utility", "aggregation_weight",
            "selected_groups"
        ])

    cumulative_uplink_mb = 0.0
    best_top1 = -1.0
    total_start = time.time()

    for round_idx in range(1, args.rounds + 1):
        print("\n" + "=" * 88)
        print(f"Federated Round {round_idx}/{args.rounds}")
        print("=" * 88)

        round_start = time.time()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()

        global_params = clone_named_parameters(global_model)
        client_records = []

        for client_id in range(args.clients):
            indices = partitions[client_id]
            client_dataset = Subset(train_dataset, indices)
            client_loader = DataLoader(
                client_dataset,
                batch_size=args.batch_size,
                shuffle=True,
                num_workers=args.workers,
                pin_memory=(device.type == "cuda")
            )

            restore_global_parameters(
                global_model, global_params
            )

            client_start = time.time()

            client_loss = train_client(
                global_model,
                client_loader,
                criterion,
                device,
                args.local_epochs,
                args.lr,
                args.weight_decay
            )

            calibration_batch = next(iter(client_loader))
            stage_responses = estimate_stage_responses(
                global_model,
                calibration_batch,
                device
            )

            updates, utilities = compute_group_updates_and_utilities(
                global_model,
                global_params,
                groups,
                stage_responses,
                args.alpha
            )

            diversity = label_diversity(
                train_dataset,
                indices,
                num_classes=101
            )

            quality_raw = float(
                np.mean(list(utilities.values()))
            )

            elapsed = time.time() - client_start

            client_records.append({
                "client_id": client_id,
                "samples": len(client_dataset),
                "loss": client_loss,
                "updates": updates,
                "utilities": utilities,
                "diversity": diversity,
                "quality_raw": quality_raw,
                "time": elapsed
            })

            print(
                f"Client {client_id+1}/{args.clients} "
                f"| samples={len(client_dataset)} "
                f"| loss={client_loss:.4f} "
                f"| Q={quality_raw:.6e} "
                f"| D={diversity:.3f} "
                f"| time={elapsed:.1f}s"
            )

        q_norm = minmax_list([
            r["quality_raw"] for r in client_records
        ])

        # Homogeneous-resource experiment: normalized bandwidth = 1.
        bandwidth_norm = [1.0] * args.clients

        for i, rec in enumerate(client_records):
            H = rec["diversity"]

            gamma_raw = (
                args.eta_b * bandwidth_norm[i]
                + args.eta_q * q_norm[i]
                + args.eta_h * H
            )

            gamma = min(
                args.gamma_max,
                max(args.gamma_min, gamma_raw)
            )

            budget_bytes = gamma * full_param_bytes

            selected_groups, selected_bytes = (
                select_groups_under_budget(
                    rec["utilities"],
                    costs,
                    budget_bytes
                )
            )

            rec["quality_norm"] = q_norm[i]
            rec["bandwidth_norm"] = bandwidth_norm[i]
            rec["gamma"] = gamma
            rec["budget_bytes"] = budget_bytes
            rec["selected_groups"] = selected_groups
            rec["selected_bytes"] = selected_bytes
            rec["mean_selected_utility"] = float(
                np.mean([
                    rec["utilities"][g]
                    for g in selected_groups
                ])
            )

        raw_agg = []
        for rec in client_records:
            raw_agg.append(
                rec["samples"]
                * max(rec["mean_selected_utility"], 1e-12)
                * max(rec["diversity"], 1e-6)
            )

        denom = sum(raw_agg)

        if denom <= 0:
            omegas = [1.0 / args.clients] * args.clients
        else:
            omegas = [x / denom for x in raw_agg]

        restore_global_parameters(
            global_model, global_params
        )

        apply_sparse_aggregation(
            global_model,
            client_records,
            omegas
        )

        val_metrics = evaluate(
            global_model,
            val_loader,
            criterion,
            device
        )

        selected_total_bytes = sum(
            rec["selected_bytes"]
            for rec in client_records
        )

        uplink_mb_round = (
            selected_total_bytes / (1024 ** 2)
        )

        comm_reduction_pct = (
            100.0
            * (1.0 - uplink_mb_round / fedavg_uplink_mb_round)
        )

        cumulative_uplink_mb += uplink_mb_round
        round_sec = time.time() - round_start

        peak_gpu_mb = (
            torch.cuda.max_memory_allocated() / (1024 ** 2)
            if device.type == "cuda"
            else 0.0
        )

        mean_client_loss = float(
            np.mean([r["loss"] for r in client_records])
        )

        print("\nRound Results")
        print("-" * 88)
        print(f"Mean client loss   : {mean_client_loss:.4f}")
        print(f"Validation loss    : {val_metrics['loss']:.4f}")
        print(f"Validation Top-1   : {val_metrics['top1']:.2f} %")
        print(f"Validation Top-5   : {val_metrics['top5']:.2f} %")
        print(f"FedST uplink       : {uplink_mb_round:.2f} MB")
        print(f"FedAvg reference   : {fedavg_uplink_mb_round:.2f} MB")
        print(f"Comm. reduction    : {comm_reduction_pct:.2f} %")
        print(f"Cumulative uplink  : {cumulative_uplink_mb:.2f} MB")
        print(f"Round time         : {round_sec:.1f} sec")
        print(f"Peak GPU           : {peak_gpu_mb:.0f} MB")

        for i, rec in enumerate(client_records):
            print(
                f"  C{i+1}: gamma={rec['gamma']:.3f}, "
                f"selected={rec['selected_bytes']/(1024**2):.2f} MB, "
                f"omega={omegas[i]:.3f}, "
                f"groups={len(rec['selected_groups'])}"
            )

        with open(metrics_csv, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([
                round_idx,
                mean_client_loss,
                val_metrics["loss"],
                val_metrics["top1"],
                val_metrics["top5"],
                uplink_mb_round,
                fedavg_uplink_mb_round,
                comm_reduction_pct,
                cumulative_uplink_mb,
                round_sec,
                peak_gpu_mb
            ])

        with open(selection_csv, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            for i, rec in enumerate(client_records):
                writer.writerow([
                    round_idx,
                    i + 1,
                    rec["samples"],
                    rec["diversity"],
                    rec["quality_raw"],
                    rec["quality_norm"],
                    rec["bandwidth_norm"],
                    rec["gamma"],
                    rec["budget_bytes"] / (1024**2),
                    rec["selected_bytes"] / (1024**2),
                    rec["selected_bytes"] / full_param_bytes,
                    rec["mean_selected_utility"],
                    omegas[i],
                    ";".join(rec["selected_groups"])
                ])

        if val_metrics["top1"] > best_top1:
            best_top1 = val_metrics["top1"]

            torch.save(
                {
                    "round": round_idx,
                    "model_state_dict": global_model.state_dict(),
                    "best_top1": best_top1,
                    "args": vars(args),
                    "fedavg_uplink_mb_round": fedavg_uplink_mb_round,
                    "fedst_uplink_mb_round": uplink_mb_round,
                    "comm_reduction_pct": comm_reduction_pct
                },
                output_dir / "best.pt"
            )

            print(
                f"Saved best checkpoint "
                f"(Top-1={best_top1:.2f}%)"
            )

        del client_records
        if device.type == "cuda":
            torch.cuda.empty_cache()

    total_sec = time.time() - total_start

    summary = {
        "experiment": "Exp-2B Stage-Protected FedST-ViT Video Swin-T UCF101",
        "partition": "IID",
        "clients": args.clients,
        "rounds": args.rounds,
        "local_epochs": args.local_epochs,
        "best_top1": best_top1,
        "fedavg_uplink_mb_per_round": fedavg_uplink_mb_round,
        "cumulative_fedst_uplink_mb": cumulative_uplink_mb,
        "total_runtime_sec": total_sec,
        "gpu": (
            torch.cuda.get_device_name(0)
            if torch.cuda.is_available()
            else None
        ),
        "config": vars(args)
    }

    with open(
        output_dir / "summary.json",
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 88)
    print("EXP-2B FEDST-VIT COMPLETED")
    print("=" * 88)
    print(f"Best Top-1        : {best_top1:.2f} %")
    print(f"Cumulative uplink : {cumulative_uplink_mb:.2f} MB")
    print(f"Total runtime     : {total_sec / 3600:.2f} h")
    print(f"Results directory : {output_dir.resolve()}")
    print("=" * 88)


if __name__ == "__main__":
    main()
