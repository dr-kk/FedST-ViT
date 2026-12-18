import csv
import time
import torch

from torch import nn
from torch.utils.data import (
    DataLoader, Subset, Dataset
)

from eftvit_v3 import (
    EFTViTSwin3DMasked,
    parameter_bytes
)

from eftvit_train_v1 import (
    train_stage,
    extract_selected_features
)


def local_state(model):

    return {
        n: p.detach().cpu().clone()
        for n, p in model.named_parameters()
        if n.startswith((
            "patch_embed.",
            "local_module.",
            "local_head."
        ))
    }


@torch.no_grad()
def restore_local(model, state):

    for n, p in model.named_parameters():

        if n in state:
            p.copy_(state[n].to(p.device))


class DiskFeatures(Dataset):

    def __init__(self, paths):

        self.paths = paths
        self.index = []

        for path in paths:

            data = torch.load(
                path,
                map_location="cpu",
                weights_only=True,
                mmap=True
            )

            for i in range(len(data["labels"])):
                self.index.append((path, i))

            del data

        self.cache = {}

    def __len__(self):
        return len(self.index)

    def __getitem__(self, idx):

        path, i = self.index[idx]

        if path not in self.cache:

            self.cache[path] = torch.load(
                path,
                map_location="cpu",
                weights_only=True,
                mmap=True
            )

        data = self.cache[path]

        return (
            data["features"][i],
            data["labels"][i]
        )


def append_csv(path, row):

    with open(
        path, "a",
        newline="", encoding="utf-8"
    ) as f:

        writer = csv.DictWriter(
            f, fieldnames=list(row)
        )

        if f.tell() == 0:
            writer.writeheader()

        writer.writerow(row)


def run_eftvit(
    args, train_dataset, val_dataset,
    partitions, output_dir, device,
    base, get_labels
):

    start = time.perf_counter()

    model = EFTViTSwin3DMasked(
        num_classes=args.num_classes,
        pretrained=True
    ).to(device)

    client_states = [
        local_state(model)
        for _ in range(args.clients)
    ]

    global_bytes = sum(
        parameter_bytes(m)
        for m in [
            model.global_module,
            model.norm,
            model.global_head
        ]
    )

    criterion = nn.CrossEntropyLoss(
        label_smoothing=0.1
    )

    all_labels = torch.as_tensor(
        get_labels(train_dataset),
        dtype=torch.long
    )

    assert len(all_labels) == len(train_dataset)

    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers
    )

    cache_dir = output_dir / "feature_cache"
    cache_dir.mkdir()

    best_top1 = -1.0
    cumulative_up = 0.0
    cumulative_down = 0.0

    for rnd in range(1, args.rounds + 1):

        round_start = time.perf_counter()

        paths = []
        uploaded_bytes = 0
        selected_total = 0

        for k in range(args.clients):

            restore_local(
                model, client_states[k]
            )

            ids = list(partitions[k])

            dataset = Subset(
                train_dataset, ids
            )

            labels = all_labels[ids]

            loader = DataLoader(
                dataset,
                batch_size=args.batch_size,
                shuffle=True,
                num_workers=args.workers
            )

            loss = train_stage(
                model, loader, criterion,
                device, args.local_epochs,
                args.lr, args.weight_decay,
                "local"
            )

            client_states[k] = local_state(model)

            features, targets, stats = (
                extract_selected_features(
                    model, dataset, labels,
                    device, args.batch_size,
                    args.workers,
                    args.seed + rnd*100 + k
                )
            )

            path = cache_dir / f"client_{k+1}.pt"

            torch.save({
                "features": features,
                "labels": targets
            }, path)

            paths.append(path)

            uploaded_bytes += stats["payload_bytes"]
            selected_total += stats["selected_samples"]

            append_csv(
                output_dir / "eftvit_clients.csv",
                {
                    "round": rnd,
                    "client": k+1,
                    "samples": len(dataset),
                    "selected": stats["selected_samples"],
                    "median": stats["median"],
                    "local_loss": loss,
                    "uplink_bytes": stats["payload_bytes"]
                }
            )

            print(
                f"Round {rnd} Client {k+1}: "
                f"loss={loss:.4f} "
                f"selected={stats['selected_samples']} "
                f"upload={stats['payload_bytes']/1024**2:.2f} MiB",
                flush=True
            )

            del features, targets, loader

        server_dataset = DiskFeatures(paths)

        server_loader = DataLoader(
            server_dataset,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=0
        )

        server_loss = train_stage(
            model, server_loader, criterion,
            device, 1,
            args.lr, args.weight_decay,
            "global"
        )

        del server_loader, server_dataset

        for path in paths:
            path.unlink()

        scores = []

        for k in range(args.clients):

            restore_local(
                model, client_states[k]
            )

            score = base.evaluate(
                model, val_loader,
                criterion, device
            )

            scores.append(score)

            print(
                f"Round {rnd} Client {k+1}: "
                f"Top1={score['top1']:.2f}",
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

        up = uploaded_bytes / 1024**2

        down = (
            global_bytes * args.clients / 1024**2
        )

        cumulative_up += up
        cumulative_down += down

        append_csv(
            output_dir / "round_metrics.csv",
            {
                "round": rnd,
                "top1": top1,
                "top5": top5,
                "val_loss": val_loss,
                "server_loss": server_loss,
                "selected_features": selected_total,
                "uplink_mb": up,
                "downlink_mb": down,
                "cumulative_uplink_mb": cumulative_up,
                "cumulative_downlink_mb": cumulative_down,
                "round_seconds": (
                    time.perf_counter()-round_start
                )
            }
        )

        checkpoint = {
            "round": rnd,
            "model": model.state_dict(),
            "client_states": client_states,
            "args": vars(args),
            "top1": top1,
            "evaluation": "mean_personalized_global_validation"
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
            f"Top1={top1:.2f}% "
            f"Top5={top5:.2f}% "
            f"Up={up:.2f} MiB "
            f"Down={down:.2f} MiB",
            flush=True
        )

    return {
        "method": "EFTViT-Swin3D-Adapted",
        "beta": args.beta,
        "best_top1": best_top1,
        "final_top1": top1,
        "final_top5": top5,
        "cumulative_uplink_mb": cumulative_up,
        "cumulative_downlink_mb": cumulative_down,
        "total_communication_mb": (
            cumulative_up+cumulative_down
        ),
        "runtime_seconds": (
            time.perf_counter()-start
        ),
        "mask_ratio": 0.75,
        "feature_dtype": "float16",
        "physical_token_removal": False,
        "exact_reproduction": False,
        "evaluation": "mean_personalized_global_validation"
    }

