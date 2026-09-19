import argparse
import csv
import json
import random
import time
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


def decode_video_pyav(path):
    frames = []
    container = av.open(str(path))
    try:
        for frame in container.decode(video=0):
            frames.append(frame.to_ndarray(format="rgb24"))
    finally:
        container.close()
    if not frames:
        raise RuntimeError(f"No frames decoded from: {path}")
    return torch.from_numpy(np.stack(frames, axis=0))


class UCF101Dataset(Dataset):
    def __init__(self, root, split_dir, train=True, split=1, num_frames=16, transform=None):
        self.root = Path(root)
        self.split_dir = Path(split_dir)
        self.train = train
        self.split = split
        self.num_frames = num_frames
        self.transform = transform

        if not self.root.exists():
            raise FileNotFoundError(f"Dataset root not found: {self.root}")
        if not self.split_dir.exists():
            raise FileNotFoundError(f"Split folder not found: {self.split_dir}")

        class_file = self.split_dir / "classInd.txt"
        if not class_file.exists():
            raise FileNotFoundError(f"Missing: {class_file}")

        self.class_to_idx = {}
        with open(class_file, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    idx, name = line.split()
                    self.class_to_idx[name] = int(idx) - 1

        self.samples = []
        if train:
            list_file = self.split_dir / f"trainlist0{split}.txt"
            if not list_file.exists():
                raise FileNotFoundError(f"Missing: {list_file}")
            with open(list_file, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        rel, label = line.split()
                        self.samples.append((self.root / Path(rel), int(label) - 1))
        else:
            list_file = self.split_dir / f"testlist0{split}.txt"
            if not list_file.exists():
                raise FileNotFoundError(f"Missing: {list_file}")
            with open(list_file, "r", encoding="utf-8") as f:
                for line in f:
                    rel = line.strip()
                    if rel:
                        relp = Path(rel)
                        cls = relp.parts[0]
                        self.samples.append((self.root / relp, self.class_to_idx[cls]))

        if not self.samples:
            raise RuntimeError("No samples found.")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, label = self.samples[index]
        try:
            video = decode_video_pyav(path)
            t = video.shape[0]
            idx = torch.linspace(0, t - 1, steps=self.num_frames).round().long()
            video = video[idx].permute(0, 3, 1, 2)  # T,C,H,W
            if self.transform is not None:
                video = self.transform(video)
            return video, label
        except Exception as e:
            print(f"[WARN] {path}: {e}")
            return self.__getitem__((index + 1) % len(self.samples))


def accuracy_topk(logits, targets, topk=(1, 5)):
    _, pred = logits.topk(max(topk), dim=1, largest=True, sorted=True)
    pred = pred.t()
    correct = pred.eq(targets.view(1, -1).expand_as(pred))
    return [correct[:k].reshape(-1).float().sum().item() for k in topk]


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    loss_sum = top1 = top5 = total = 0.0
    for videos, labels in loader:
        videos = videos.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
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
        "top1": 100 * top1 / max(total, 1),
        "top5": 100 * top5 / max(total, 1),
    }


def iid_partition(num_samples, num_clients, seed=42):
    rng = np.random.default_rng(seed)
    idx = np.arange(num_samples)
    rng.shuffle(idx)
    parts = np.array_split(idx, num_clients)
    return {k: p.tolist() for k, p in enumerate(parts)}


def clone_state_to_cpu(model):
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def state_dict_size_bytes(state):
    return sum(v.numel() * v.element_size() for v in state.values() if torch.is_tensor(v))


def weighted_fedavg(states, sizes):
    total = float(sum(sizes))
    result = {}
    for key in states[0].keys():
        first = states[0][key]
        if torch.is_floating_point(first):
            acc = torch.zeros_like(first, dtype=torch.float32, device="cpu")
            for state, n in zip(states, sizes):
                acc.add_(state[key].float(), alpha=n / total)
            result[key] = acc.to(first.dtype)
        else:
            result[key] = first.clone()
    return result


def train_local(model, loader, criterion, device, local_epochs, lr, weight_decay):
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))
    loss_sum = 0.0
    seen = 0

    for _ in range(local_epochs):
        for videos, labels in loader:
            videos = videos.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
                logits = model(videos)
                loss = criterion(logits, labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            b = labels.size(0)
            loss_sum += loss.item() * b
            seen += b

    return loss_sum / max(seen, 1)


def main():
    p = argparse.ArgumentParser(description="Exp-1 FedAvg: Video Swin-T + UCF101")
    p.add_argument("--root", required=True)
    p.add_argument("--splits", required=True)
    p.add_argument("--split", type=int, default=1, choices=[1, 2, 3])
    p.add_argument("--clients", type=int, default=5)
    p.add_argument("--rounds", type=int, default=5)
    p.add_argument("--local-epochs", type=int, default=1)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--num-frames", type=int, default=16)
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output", default="runs/exp1_fedavg_k5_iid_ucf101")
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()

    seed_everything(args.seed)
    outdir = Path(args.output)
    outdir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=" * 84)
    print("Exp-1: FedAvg + Video Swin-T + UCF101")
    print("=" * 84)
    print("PyTorch      :", torch.__version__)
    print("CUDA         :", torch.cuda.is_available())
    print("CUDA runtime :", torch.version.cuda)
    if torch.cuda.is_available():
        print("GPU          :", torch.cuda.get_device_name(0))
    print("Clients      :", args.clients)
    print("Rounds       :", args.rounds)
    print("Local epochs :", args.local_epochs)
    print("Partition    : IID")
    print("=" * 84)

    weights = Swin3D_T_Weights.DEFAULT
    transform = weights.transforms()

    train_ds = UCF101Dataset(args.root, args.splits, True, args.split, args.num_frames, transform)
    val_ds = UCF101Dataset(args.root, args.splits, False, args.split, args.num_frames, transform)

    if args.smoke:
        train_ds = Subset(train_ds, range(min(50, len(train_ds))))
        val_ds = Subset(val_ds, range(min(20, len(val_ds))))
        args.rounds = 1
        args.local_epochs = 1
        print("*** SMOKE MODE: 50 train / 20 val / 1 round ***")

    parts = iid_partition(len(train_ds), args.clients, args.seed)

    print("\nClient sample counts:")
    for k in range(args.clients):
        print(f"  Client {k+1}: {len(parts[k])}")

    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=(device.type == "cuda"),
    )

    model = swin3d_t(weights=weights)
    model.head = nn.Linear(model.head.in_features, 101)
    model = model.to(device)

    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    global_state = clone_state_to_cpu(model)

    model_mb = state_dict_size_bytes(global_state) / (1024 ** 2)
    params_m = sum(p.numel() for p in model.parameters()) / 1e6

    print(f"\nModel parameters : {params_m:.2f} M")
    print(f"Model payload    : {model_mb:.2f} MB")

    csv_path = outdir / "round_metrics.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow([
            "round", "mean_client_loss", "val_loss", "top1", "top5",
            "uplink_mb_round", "downlink_mb_round", "total_comm_mb_round",
            "cumulative_uplink_mb", "cumulative_total_comm_mb",
            "round_sec", "peak_gpu_mb"
        ])

    best_top1 = -1.0
    cumulative_uplink = 0.0
    cumulative_total = 0.0
    exp_start = time.time()

    for rnd in range(1, args.rounds + 1):
        print("\n" + "=" * 84)
        print(f"Federated Round {rnd}/{args.rounds}")
        print("=" * 84)

        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()

        round_start = time.time()
        states, sizes, losses = [], [], []

        for cid in range(args.clients):
            client_ds = Subset(train_ds, parts[cid])
            client_loader = DataLoader(
                client_ds,
                batch_size=args.batch_size,
                shuffle=True,
                num_workers=args.workers,
                pin_memory=(device.type == "cuda"),
                drop_last=False,
            )

            model.load_state_dict(global_state)
            t0 = time.time()
            loss = train_local(
                model, client_loader, criterion, device,
                args.local_epochs, args.lr, args.weight_decay
            )
            elapsed = time.time() - t0

            states.append(clone_state_to_cpu(model))
            sizes.append(len(client_ds))
            losses.append(loss)

            print(
                f"Client {cid+1}/{args.clients} | samples={len(client_ds)} "
                f"| loss={loss:.4f} | time={elapsed:.1f}s"
            )

        global_state = weighted_fedavg(states, sizes)
        model.load_state_dict(global_state)
        del states

        if device.type == "cuda":
            torch.cuda.empty_cache()

        val = evaluate(model, val_loader, criterion, device)

        uplink = model_mb * args.clients
        downlink = model_mb * args.clients
        total_comm = uplink + downlink
        cumulative_uplink += uplink
        cumulative_total += total_comm

        round_sec = time.time() - round_start
        peak_gpu = (
            torch.cuda.max_memory_allocated() / (1024 ** 2)
            if device.type == "cuda" else 0.0
        )
        mean_client_loss = float(np.mean(losses))

        print("\nRound Results")
        print("-" * 84)
        print(f"Mean client loss   : {mean_client_loss:.4f}")
        print(f"Validation loss    : {val['loss']:.4f}")
        print(f"Validation Top-1   : {val['top1']:.2f} %")
        print(f"Validation Top-5   : {val['top5']:.2f} %")
        print(f"Uplink / round     : {uplink:.2f} MB")
        print(f"Downlink / round   : {downlink:.2f} MB")
        print(f"Total comm / round : {total_comm:.2f} MB")
        print(f"Cumulative uplink  : {cumulative_uplink:.2f} MB")
        print(f"Round time         : {round_sec:.1f} sec")
        print(f"Peak GPU           : {peak_gpu:.0f} MB")

        with open(csv_path, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([
                rnd, mean_client_loss, val["loss"], val["top1"], val["top5"],
                uplink, downlink, total_comm, cumulative_uplink,
                cumulative_total, round_sec, peak_gpu
            ])

        if val["top1"] > best_top1:
            best_top1 = val["top1"]
            torch.save({
                "round": rnd,
                "global_model_state_dict": global_state,
                "best_top1": best_top1,
                "model_payload_mb": model_mb,
                "args": vars(args),
            }, outdir / "best.pt")
            print(f"Saved best global checkpoint (Top-1={best_top1:.2f}%)")

    total_sec = time.time() - exp_start

    summary = {
        "experiment": "Exp-1 FedAvg Video Swin-T UCF101",
        "partition": "IID",
        "clients": args.clients,
        "rounds": args.rounds,
        "local_epochs": args.local_epochs,
        "best_top1": best_top1,
        "model_payload_mb": model_mb,
        "uplink_mb_per_round": model_mb * args.clients,
        "total_comm_mb_per_round": model_mb * args.clients * 2,
        "cumulative_uplink_mb": cumulative_uplink,
        "cumulative_total_comm_mb": cumulative_total,
        "total_runtime_sec": total_sec,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "config": vars(args),
    }

    with open(outdir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 84)
    print("EXP-1 FEDAVG COMPLETED")
    print("=" * 84)
    print(f"Best Top-1        : {best_top1:.2f} %")
    print(f"Model payload     : {model_mb:.2f} MB")
    print(f"Uplink / round    : {model_mb * args.clients:.2f} MB")
    print(f"Cumulative uplink : {cumulative_uplink:.2f} MB")
    print(f"Total runtime     : {total_sec / 3600:.2f} h")
    print(f"Results directory : {outdir.resolve()}")
    print("=" * 84)


if __name__ == "__main__":
    main()
