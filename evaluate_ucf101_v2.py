import argparse
import json
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision.models.video import swin3d_t, Swin3D_T_Weights

from dataset_ucf101_v2 import UCF101DatasetV2
from exp2b_fedstvit_stageprotected_ucf101 import evaluate


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()

    path = Path(args.checkpoint)
    output = path.parent / "test_metrics.json"

    if output.exists():
        raise RuntimeError("Test metrics already exist")

    checkpoint = torch.load(
        path, map_location="cpu", weights_only=True
    )

    config = checkpoint["args"]

    if config.get("smoke", False):
        raise RuntimeError("Smoke checkpoint not allowed")

    if Path(config["splits"]).name != "ucf101_v2":
        raise RuntimeError("Not a corrected V2 checkpoint")

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    transform = Swin3D_T_Weights.DEFAULT.transforms()

    dataset = UCF101DatasetV2(
        config["root"],
        config["splits"],
        mode="test",
        split=1,
        num_frames=config["num_frames"],
        transform=transform,
    )

    assert len(dataset) == 3783

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=(device.type == "cuda"),
    )

    model = swin3d_t(weights=None)
    model.head = nn.Linear(model.head.in_features, 101)
    model.load_state_dict(
        checkpoint["model_state_dict"], strict=True
    )
    model = model.to(device)

    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

    metrics = evaluate(model, loader, criterion, device)

    report = {
        "method": config["method"],
        "seed": config["seed"],
        "beta": config["beta"],
        "selected_round": checkpoint["round"],
        "validation_top1": checkpoint["best_top1"],
        "test_samples": len(dataset),
        "test_top1": metrics["top1"],
        "test_top5": metrics["top5"],
        "test_loss": metrics["loss"],
        "checkpoint": str(path),
    }

    output.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
