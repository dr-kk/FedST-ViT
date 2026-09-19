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


def seed_everything(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def decode_video_pyav(path: Path) -> torch.Tensor:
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
    def __init__(
        self,
        root,
        split_dir,
        train=True,
        split=1,
        num_frames=16,
        transform=None,
    ):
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
                if not line:
                    continue
                idx, class_name = line.split()
                self.class_to_idx[class_name] = int(idx) - 1

        self.samples = []

        if train:
            list_file = self.split_dir / f"trainlist0{split}.txt"
            if not list_file.exists():
                raise FileNotFoundError(f"Missing: {list_file}")

            with open(list_file, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    rel_path, label = line.split()
                    self.samples.append((self.root / Path(rel_path), int(label) - 1))
        else:
            list_file = self.split_dir / f"testlist0{split}.txt"
            if not list_file.exists():
                raise FileNotFoundError(f"Missing: {list_file}")

            with open(list_file, "r", encoding="utf-8") as f:
                for line in f:
                    rel_path = line.strip()
                    if not rel_path:
                        continue

                    rel = Path(rel_path)
                    class_name = rel.parts[0]
                    if class_name not in self.class_to_idx:
                        raise KeyError(f"Class '{class_name}' not present in classInd.txt")

                    self.samples.append((self.root / rel, self.class_to_idx[class_name]))

        if not self.samples:
            raise RuntimeError("No samples found. Check dataset and split paths.")

    def __len__(self):
        return len(self.samples)

    def _sample_frames(self, video: torch.Tensor) -> torch.Tensor:
        total_frames = video.shape[0]
        if total_frames <= 0:
            raise RuntimeError("Video contains zero frames.")

        indices = torch.linspace(0, total_frames - 1, steps=self.num_frames).round().long()
        return video[indices]

    def __getitem__(self, index):
        path, label = self.samples[index]

        try:
            video = decode_video_pyav(path)
            video = self._sample_frames(video)
            video = video.permute(0, 3, 1, 2)

            if self.transform is not None:
                video = self.transform(video)

            return video, label

        except Exception as exc:
            print(f"[WARN] Failed to decode: {path}")
            print(f"       {type(exc).__name__}: {exc}")

            next_index = (index + 1) % len(self.samples)
            if next_index == index:
                raise RuntimeError("Unable to decode dataset sample.") from exc

            return self.__getitem__(next_index)


def accuracy_topk(logits, targets, topk=(1, 5)):
    max_k = max(topk)
    _, pred = logits.topk(max_k, dim=1, largest=True, sorted=True)
    pred = pred.t()
    correct = pred.eq(targets.view(1, -1).expand_as(pred))

    out = []
    for k in topk:
        out.append(correct[:k].reshape(-1).float().sum().item())
    return out


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()

    total_loss = 0.0
    total = 0
    top1 = 0.0
    top5 = 0.0

    for videos, labels in loader:
        videos = videos.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        with torch.autocast(
            device_type="cuda",
            dtype=torch.float16,
            enabled=(device.type == "cuda"),
        ):
            logits = model(videos)
            loss = criterion(logits, labels)

        batch_size = labels.size(0)
        c1, c5 = accuracy_topk(logits, labels, topk=(1, 5))

        total_loss += loss.item() * batch_size
        total += batch_size
        top1 += c1
        top5 += c5

    return {
        "loss": total_loss / max(total, 1),
        "top1": 100.0 * top1 / max(total, 1),
        "top5": 100.0 * top5 / max(total, 1),
    }


def main():
    parser = argparse.ArgumentParser(
        description="Exp-0: Centralized Video Swin-T baseline on UCF101"
    )

    parser.add_argument("--root", required=True)
    parser.add_argument("--splits", required=True)
    parser.add_argument("--split", type=int, default=1, choices=[1, 2, 3])
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--num-frames", type=int, default=16)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", default="runs/exp0_swin_t_ucf101")
    parser.add_argument("--smoke", action="store_true", help="Tiny one-epoch sanity test")

    args = parser.parse_args()
    seed_everything(args.seed)

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("=" * 80)
    print("Exp-0: Video Swin-T + UCF101 Centralized Baseline")
    print("=" * 80)
    print(f"PyTorch      : {torch.__version__}")
    print(f"CUDA         : {torch.cuda.is_available()}")
    print(f"CUDA runtime : {torch.version.cuda}")
    if torch.cuda.is_available():
        print(f"GPU          : {torch.cuda.get_device_name(0)}")
    print(f"Device       : {device}")
    print(f"Dataset root : {args.root}")
    print(f"Split folder : {args.splits}")
    print("=" * 80)

    print("Loading pretrained Video Swin-T weights...")
    weights = Swin3D_T_Weights.DEFAULT
    transform = weights.transforms()

    train_dataset = UCF101Dataset(
        root=args.root,
        split_dir=args.splits,
        train=True,
        split=args.split,
        num_frames=args.num_frames,
        transform=transform,
    )

    val_dataset = UCF101Dataset(
        root=args.root,
        split_dir=args.splits,
        train=False,
        split=args.split,
        num_frames=args.num_frames,
        transform=transform,
    )

    print(f"Train clips : {len(train_dataset)}")
    print(f"Val clips   : {len(val_dataset)}")

    if args.smoke:
        train_dataset = Subset(train_dataset, range(min(16, len(train_dataset))))
        val_dataset = Subset(val_dataset, range(min(8, len(val_dataset))))
        args.epochs = 1

        print("")
        print("*** SMOKE TEST MODE ***")
        print(f"Train samples : {len(train_dataset)}")
        print(f"Val samples   : {len(val_dataset)}")
        print("Epochs        : 1")
        print("")

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=(device.type == "cuda"),
        drop_last=False,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=(device.type == "cuda"),
        drop_last=False,
    )

    model = swin3d_t(weights=weights)
    in_features = model.head.in_features
    model.head = nn.Linear(in_features, 101)
    model = model.to(device)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print(f"Total parameters     : {total_params / 1e6:.2f} M")
    print(f"Trainable parameters : {trainable_params / 1e6:.2f} M")

    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=max(args.epochs, 1),
    )
    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=(device.type == "cuda"),
    )

    metrics_path = output_dir / "metrics.csv"
    with open(metrics_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "epoch",
            "train_loss",
            "val_loss",
            "top1",
            "top5",
            "lr",
            "epoch_sec",
            "peak_gpu_mb",
        ])

    best_top1 = -1.0
    total_start = time.time()

    for epoch in range(1, args.epochs + 1):
        print("")
        print("=" * 80)
        print(f"Epoch {epoch}/{args.epochs}")
        print("=" * 80)

        model.train()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()

        epoch_start = time.time()
        running_loss = 0.0
        seen = 0

        for batch_idx, (videos, labels) in enumerate(train_loader, start=1):
            videos = videos.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)

            with torch.autocast(
                device_type="cuda",
                dtype=torch.float16,
                enabled=(device.type == "cuda"),
            ):
                logits = model(videos)
                loss = criterion(logits, labels)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            batch_size = labels.size(0)
            running_loss += loss.item() * batch_size
            seen += batch_size

            if batch_idx % 10 == 0 or batch_idx == len(train_loader):
                print(
                    f"Batch {batch_idx}/{len(train_loader)} "
                    f"| Loss: {running_loss / max(seen, 1):.4f} "
                    f"| LR: {optimizer.param_groups[0]['lr']:.2e}"
                )

        train_loss = running_loss / max(seen, 1)
        val_metrics = evaluate(model, val_loader, criterion, device)
        epoch_sec = time.time() - epoch_start

        peak_gpu_mb = (
            torch.cuda.max_memory_allocated() / (1024 ** 2)
            if device.type == "cuda"
            else 0.0
        )

        current_lr = optimizer.param_groups[0]["lr"]

        print("")
        print(f"Train loss       : {train_loss:.4f}")
        print(f"Validation loss  : {val_metrics['loss']:.4f}")
        print(f"Validation Top-1 : {val_metrics['top1']:.2f} %")
        print(f"Validation Top-5 : {val_metrics['top5']:.2f} %")
        print(f"Epoch time       : {epoch_sec:.1f} sec")
        print(f"Peak GPU         : {peak_gpu_mb:.0f} MB")

        with open(metrics_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([
                epoch,
                train_loss,
                val_metrics["loss"],
                val_metrics["top1"],
                val_metrics["top5"],
                current_lr,
                epoch_sec,
                peak_gpu_mb,
            ])

        if val_metrics["top1"] > best_top1:
            best_top1 = val_metrics["top1"]
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "best_top1": best_top1,
                    "args": vars(args),
                },
                output_dir / "best.pt",
            )
            print(f"Saved new best checkpoint (Top-1={best_top1:.2f}%)")

        scheduler.step()

    total_time = time.time() - total_start

    summary = {
        "experiment": "Exp-0 Video Swin-T UCF101",
        "best_top1": best_top1,
        "total_time_sec": total_time,
        "total_parameters": total_params,
        "trainable_parameters": trainable_params,
        "parameters_m": total_params / 1e6,
        "device": str(device),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "pytorch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "config": vars(args),
    }

    with open(output_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("")
    print("=" * 80)
    print("EXP-0 COMPLETED")
    print("=" * 80)
    print(f"Best validation Top-1 : {best_top1:.2f} %")
    print(f"Total runtime          : {total_time:.1f} sec")
    print(f"Results directory      : {output_dir.resolve()}")
    print("=" * 80)


if __name__ == "__main__":
    main()
