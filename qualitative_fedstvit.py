
#!/usr/bin/env python3
"""
FedST-ViT: checkpoint-grounded qualitative analysis for UCF101 Split 1.

Uses the ORIGINAL dataset class from:
    exp2b_fedstvit_stageprotected_ucf101.py

Compares:
    FedAvg, beta=0.5, K=5, best checkpoint
    FedST-ViT, beta=0.5, K=5, best checkpoint

Outputs:
    qualitative_outputs/sample_predictions.csv
    qualitative_outputs/qualitative_cases.csv
    qualitative_outputs/qualitative_comparison.png
    qualitative_outputs/qualitative_comparison.pdf
    qualitative_outputs/analysis_summary.txt

No training is performed. No predictions or examples are fabricated.
"""

import argparse
import csv
import gc
import json
import random
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torchvision.models.video import swin3d_t, Swin3D_T_Weights

import exp2b_fedstvit_stageprotected_ucf101 as base


FEDAVG_CKPT = Path(
    "runs/exp3_fedavg_beta05_k5_ucf101/best.pt"
)
FEDST_CKPT = Path(
    "runs/exp3_fedst_beta05_k5_ucf101/best.pt"
)

# Normalization used by torchvision Swin3D-T default video transforms.
# Read from the transform itself when available.
FALLBACK_MEAN = (0.43216, 0.394666, 0.37645)
FALLBACK_STD = (0.22803, 0.22145, 0.216989)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--fedavg-ckpt",
        type=Path,
        default=FEDAVG_CKPT,
    )
    parser.add_argument(
        "--fedst-ckpt",
        type=Path,
        default=FEDST_CKPT,
    )
    parser.add_argument(
        "--max-videos",
        type=int,
        default=300,
        help="Number of test videos to inspect; 0 means full test split.",
    )
    parser.add_argument(
        "--frames-per-case",
        type=int,
        default=4,
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("qualitative_outputs"),
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )
    return parser.parse_args()


def load_checkpoint(path):
    if not path.is_file():
        raise FileNotFoundError(
            f"Checkpoint not found: {path.resolve()}"
        )

    ckpt = torch.load(
        path,
        map_location="cpu",
        weights_only=False,
    )

    if "model_state_dict" not in ckpt:
        raise KeyError(
            f"{path}: missing model_state_dict"
        )

    return ckpt


def make_model(ckpt, device):
    # The saved checkpoint supplies all weights; no pretrained
    # weights need to be downloaded again.
    model = swin3d_t(weights=None)
    model.head = nn.Linear(
        model.head.in_features,
        101,
    )

    model.load_state_dict(
        ckpt["model_state_dict"],
        strict=True,
    )

    model = model.to(device)
    model.eval()
    return model


def unpack_sample(sample):
    """
    Supports dataset returns such as:
        (video, label)
        (video, label, path)
        {"video": ..., "label": ...}

    Fails explicitly if the original dataset uses another format.
    """
    if isinstance(sample, dict):
        video = next(
            (
                sample[k]
                for k in ("video", "frames", "clip")
                if k in sample
            ),
            None,
        )
        label = next(
            (
                sample[k]
                for k in ("label", "target", "class_id")
                if k in sample
            ),
            None,
        )
        if video is None or label is None:
            raise ValueError(
                "Dataset dictionary must contain video and label."
            )
        return video, label

    if isinstance(sample, (tuple, list)) and len(sample) >= 2:
        return sample[0], sample[1]

    raise TypeError(
        "Unexpected dataset item format. "
        "Inspect UCF101Dataset.__getitem__ in the base file."
    )


def scalar_label(label):
    if isinstance(label, torch.Tensor):
        if label.numel() != 1:
            raise ValueError(
                f"Expected scalar label, got shape {tuple(label.shape)}"
            )
        return int(label.item())

    if isinstance(label, np.ndarray):
        if label.size != 1:
            raise ValueError("Expected scalar label.")
        return int(label.item())

    return int(label)


def prepare_video(video):
    if not isinstance(video, torch.Tensor):
        video = torch.as_tensor(video)

    video = video.detach().cpu()

    # Expected original transformed format: [C, T, H, W].
    if video.ndim != 4:
        raise ValueError(
            "Expected transformed video [C,T,H,W], "
            f"got {tuple(video.shape)}"
        )

    if video.shape[0] != 3:
        raise ValueError(
            "Expected RGB video [3,T,H,W], "
            f"got {tuple(video.shape)}. "
            "Check original dataset output before proceeding."
        )

    return video.float().contiguous()


def class_names_from_file(splits):
    """
    UCF101 classInd.txt uses 1-based class IDs.
    Convert to a zero-based name list.
    """
    path = Path(splits) / "classInd.txt"

    if not path.is_file():
        print(
            f"[WARN] Class-name file not found: {path}. "
            "Using numeric class IDs."
        )
        return [f"Class {i}" for i in range(101)]

    names = [f"Class {i}" for i in range(101)]

    with path.open(
        "r",
        encoding="utf-8-sig",
    ) as handle:
        for line in handle:
            fields = line.strip().split(maxsplit=1)
            if len(fields) != 2:
                continue

            class_id = int(fields[0]) - 1
            if 0 <= class_id < 101:
                names[class_id] = fields[1]

    return names


def resolve_normalization(transform):
    mean = getattr(transform, "mean", FALLBACK_MEAN)
    std = getattr(transform, "std", FALLBACK_STD)

    mean = torch.as_tensor(
        mean,
        dtype=torch.float32,
    ).flatten()
    std = torch.as_tensor(
        std,
        dtype=torch.float32,
    ).flatten()

    if mean.numel() != 3 or std.numel() != 3:
        raise ValueError(
            "Could not resolve three-channel video normalization."
        )

    return mean, std


def frames_for_display(video, frame_count, mean, std):
    """
    Invert the model-input normalization to display the ACTUAL
    sampled and preprocessed video frames used for inference.

    These are not raw original-resolution video frames.
    """
    total = video.shape[1]
    indices = np.linspace(
        0,
        total - 1,
        num=min(frame_count, total),
        dtype=int,
    )

    mean = mean.reshape(3, 1, 1)
    std = std.reshape(3, 1, 1)

    frames = []

    for index in indices:
        frame = video[:, int(index)]
        frame = frame * std + mean
        frame = frame.clamp(0, 1)
        frame = frame.permute(1, 2, 0).numpy()
        frames.append(frame)

    return frames, indices.tolist()


@torch.inference_mode()
def predict(model, video, device):
    logits = model(
        video.unsqueeze(0).to(
            device,
            non_blocking=True,
        )
    )

    probabilities = torch.softmax(
        logits.float(),
        dim=1,
    )[0]

    confidence, prediction = probabilities.max(dim=0)

    return (
        int(prediction.item()),
        float(confidence.item()),
    )


def classify_case(label, fedavg_pred, fedst_pred):
    avg_correct = fedavg_pred == label
    st_correct = fedst_pred == label

    if avg_correct and st_correct:
        return "A_both_correct"

    if not avg_correct and st_correct:
        return "B_fedst_correct_fedavg_wrong"

    if not st_correct and avg_correct:
        return "C_fedst_wrong_fedavg_correct"

    if not st_correct and not avg_correct:
        return "D_both_wrong"

    raise RuntimeError("Unreachable case.")


def save_csv(path, rows, fieldnames):
    with path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=fieldnames,
        )
        writer.writeheader()
        writer.writerows(rows)


def label_text(class_id, names):
    return f"{names[class_id]} ({class_id})"


def select_cases(rows):
    """
    Prefer three informative cases:
      A: both correct
      B: FedST correct, FedAvg wrong
      C: FedST wrong, FedAvg correct

    If a preferred case is absent, use both-wrong as an
    explicitly labelled alternative. Never invent a case.
    """
    preferred = [
        "A_both_correct",
        "B_fedst_correct_fedavg_wrong",
        "C_fedst_wrong_fedavg_correct",
    ]

    selected = []
    used_indices = set()

    for category in preferred:
        matches = [
            row
            for row in rows
            if row["case"] == category
            and row["dataset_index"] not in used_indices
        ]

        if matches:
            # Highest disagreement in confidence first.
            matches.sort(
                key=lambda row: abs(
                    row["fedst_confidence"]
                    - row["fedavg_confidence"]
                ),
                reverse=True,
            )
            chosen = matches[0]
            selected.append(chosen)
            used_indices.add(chosen["dataset_index"])

    if len(selected) < 3:
        alternatives = [
            row
            for row in rows
            if row["dataset_index"] not in used_indices
        ]

        # Explicitly retain the true case label.
        alternatives.sort(
            key=lambda row: (
                row["case"] != "D_both_wrong",
                -abs(
                    row["fedst_confidence"]
                    - row["fedavg_confidence"]
                ),
            )
        )

        for row in alternatives:
            if len(selected) == 3:
                break

            selected.append(row)
            used_indices.add(row["dataset_index"])

    return selected


def render_figure(
    dataset,
    selected,
    names,
    mean,
    std,
    frame_count,
    output,
):
    if not selected:
        print("[WARN] No cases available for figure.")
        return

    nrows = len(selected)
    nframes = min(frame_count, 16)

    fig, axes = plt.subplots(
        nrows,
        nframes,
        figsize=(13.5, 3.15 * nrows),
        squeeze=False,
        constrained_layout=True,
    )

    stage_names = {
        "A_both_correct": "A | Both models correct",
        "B_fedst_correct_fedavg_wrong":
            "B | FedST-ViT correct; FedAvg incorrect",
        "C_fedst_wrong_fedavg_correct":
            "C | FedST-ViT incorrect; FedAvg correct",
        "D_both_wrong": "D | Both models incorrect",
    }

    for row_idx, record in enumerate(selected):
        sample = dataset[record["dataset_index"]]
        raw_video, raw_label = unpack_sample(sample)
        video = prepare_video(raw_video)

        if scalar_label(raw_label) != record["ground_truth_id"]:
            raise RuntimeError(
                "Dataset label changed between inference "
                "and figure generation."
            )

        frames, frame_indices = frames_for_display(
            video,
            nframes,
            mean,
            std,
        )

        for col_idx, ax in enumerate(axes[row_idx]):
            if col_idx < len(frames):
                ax.imshow(frames[col_idx])
                ax.set_title(
                    f"Sampled frame {frame_indices[col_idx] + 1}",
                    fontsize=9,
                )
            ax.axis("off")

        gt = label_text(
            record["ground_truth_id"],
            names,
        )
        avg = label_text(
            record["fedavg_prediction_id"],
            names,
        )
        st = label_text(
            record["fedst_prediction_id"],
            names,
        )

        heading = stage_names[record["case"]]

        details = (
            f"{heading}  |  Test index: "
            f"{record['dataset_index']}\n"
            f"Ground truth: {gt}\n"
            f"FedAvg: {avg} "
            f"({record['fedavg_confidence']:.1%})"
            f"    |    "
            f"FedST-ViT: {st} "
            f"({record['fedst_confidence']:.1%})"
        )

        axes[row_idx, 0].text(
            0,
            1.22,
            details,
            transform=axes[row_idx, 0].transAxes,
            fontsize=9,
            va="bottom",
            ha="left",
        )

    fig.suptitle(
        "UCF101 Split 1 | FedAvg versus FedST-ViT "
        "| Non-IID β = 0.5, K = 5",
        fontsize=12,
        fontweight="bold",
    )

    png_path = output / "qualitative_comparison.png"
    pdf_path = output / "qualitative_comparison.pdf"

    fig.savefig(
        png_path,
        dpi=300,
        bbox_inches="tight",
        facecolor="white",
    )
    fig.savefig(
        pdf_path,
        bbox_inches="tight",
        facecolor="white",
    )
    plt.close(fig)

    print(f"[SAVED] {png_path.resolve()}")
    print(f"[SAVED] {pdf_path.resolve()}")


def main():
    args = parse_args()

    if args.max_videos < 0:
        raise ValueError("--max-videos must be >= 0")

    if not 1 <= args.frames_per_case <= 16:
        raise ValueError(
            "--frames-per-case must be between 1 and 16"
        )

    args.output.mkdir(
        parents=True,
        exist_ok=True,
    )

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("=" * 72)
    print("FedST-ViT qualitative analysis")
    print(f"Device: {device}")
    print("=" * 72)

    avg_ckpt = load_checkpoint(args.fedavg_ckpt)
    st_ckpt = load_checkpoint(args.fedst_ckpt)

    avg_args = avg_ckpt["args"]
    st_args = st_ckpt["args"]

    required_matching_keys = [
        "root",
        "splits",
        "num_frames",
        "beta",
        "clients",
        "seed",
    ]

    for key in required_matching_keys:
        if avg_args.get(key) != st_args.get(key):
            raise ValueError(
                f"Checkpoint mismatch for {key}: "
                f"{avg_args.get(key)!r} versus "
                f"{st_args.get(key)!r}"
            )

    if int(avg_args["num_frames"]) != 16:
        raise ValueError(
            "Expected the verified 16-frame experiment."
        )

    print(
        f"FedAvg: round {avg_ckpt['round']}, "
        f"saved best Top-1 {avg_ckpt['best_top1']:.4f}%"
    )
    print(
        f"FedST:  round {st_ckpt['round']}, "
        f"saved best Top-1 {st_ckpt['best_top1']:.4f}%"
    )

    weights = Swin3D_T_Weights.DEFAULT
    transform = weights.transforms()
    mean, std = resolve_normalization(transform)

    # Exactly the original experiment's evaluation-dataset call.
    dataset = base.UCF101Dataset(
        avg_args["root"],
        avg_args["splits"],
        False,
        1,
        int(avg_args["num_frames"]),
        transform,
    )

    names = class_names_from_file(
        avg_args["splits"]
    )

    total = len(dataset)
    limit = (
        total
        if args.max_videos == 0
        else min(args.max_videos, total)
    )

    print(
        f"Official evaluation dataset: {total} videos"
    )
    print(
        f"Videos selected for qualitative screening: {limit}"
    )

    # Cache the SAME transformed tensors for both models.
    # This avoids a second decoding/sampling pass that might
    # otherwise change the input clip.
    samples = []

    for index in range(limit):
        video, label = unpack_sample(dataset[index])
        video = prepare_video(video)
        label = scalar_label(label)

        if not 0 <= label < 101:
            raise ValueError(
                f"Invalid zero-based class label {label} "
                f"at dataset index {index}"
            )

        samples.append(
            {
                "dataset_index": index,
                "video": video,
                "ground_truth_id": label,
            }
        )

        if (index + 1) % 50 == 0:
            print(
                f"Decoded {index + 1}/{limit} videos"
            )

    # Sequential model loading keeps GPU memory usage low.
    print("\nRunning FedAvg inference...")
    avg_model = make_model(avg_ckpt, device)
    del avg_ckpt
    gc.collect()

    for i, sample in enumerate(samples):
        prediction, confidence = predict(
            avg_model,
            sample["video"],
            device,
        )
        sample["fedavg_prediction_id"] = prediction
        sample["fedavg_confidence"] = confidence

        if (i + 1) % 50 == 0:
            print(
                f"FedAvg: {i + 1}/{limit}"
            )

    del avg_model
    gc.collect()

    if device.type == "cuda":
        torch.cuda.empty_cache()

    print("\nRunning FedST-ViT inference...")
    st_model = make_model(st_ckpt, device)
    del st_ckpt
    gc.collect()

    for i, sample in enumerate(samples):
        prediction, confidence = predict(
            st_model,
            sample["video"],
            device,
        )
        sample["fedst_prediction_id"] = prediction
        sample["fedst_confidence"] = confidence

        if (i + 1) % 50 == 0:
            print(
                f"FedST-ViT: {i + 1}/{limit}"
            )

    del st_model
    gc.collect()

    if device.type == "cuda":
        torch.cuda.empty_cache()

    rows = []

    for sample in samples:
        label = sample["ground_truth_id"]
        avg_pred = sample["fedavg_prediction_id"]
        st_pred = sample["fedst_prediction_id"]

        rows.append(
            {
                "dataset_index": sample["dataset_index"],
                "ground_truth_id": label,
                "ground_truth": names[label],
                "fedavg_prediction_id": avg_pred,
                "fedavg_prediction": names[avg_pred],
                "fedavg_confidence":
                    sample["fedavg_confidence"],
                "fedst_prediction_id": st_pred,
                "fedst_prediction": names[st_pred],
                "fedst_confidence":
                    sample["fedst_confidence"],
                "case": classify_case(
                    label,
                    avg_pred,
                    st_pred,
                ),
            }
        )

    fields = [
        "dataset_index",
        "ground_truth_id",
        "ground_truth",
        "fedavg_prediction_id",
        "fedavg_prediction",
        "fedavg_confidence",
        "fedst_prediction_id",
        "fedst_prediction",
        "fedst_confidence",
        "case",
    ]

    save_csv(
        args.output / "sample_predictions.csv",
        rows,
        fields,
    )

    selected = select_cases(rows)

    save_csv(
        args.output / "qualitative_cases.csv",
        selected,
        fields,
    )

    # Free the screening cache before reloading only the
    # selected clips for the final figure.
    del samples
    gc.collect()

    render_figure(
        dataset,
        selected,
        names,
        mean,
        std,
        args.frames_per_case,
        args.output,
    )

    counts = {
        category: sum(
            row["case"] == category
            for row in rows
        )
        for category in [
            "A_both_correct",
            "B_fedst_correct_fedavg_wrong",
            "C_fedst_wrong_fedavg_correct",
            "D_both_wrong",
        ]
    }

    summary = {
        "evaluated_videos": limit,
        "total_test_videos": total,
        "fedavg_checkpoint": str(args.fedavg_ckpt),
        "fedst_checkpoint": str(args.fedst_ckpt),
        "fedavg_saved_round": 4,
        "fedst_saved_round": 5,
        "screened_fedavg_accuracy_percent": (
            100.0
            * sum(
                row["fedavg_prediction_id"]
                == row["ground_truth_id"]
                for row in rows
            )
            / len(rows)
        ),
        "screened_fedst_accuracy_percent": (
            100.0
            * sum(
                row["fedst_prediction_id"]
                == row["ground_truth_id"]
                for row in rows
            )
            / len(rows)
        ),
        "case_counts": counts,
        "selected_dataset_indices": [
            row["dataset_index"]
            for row in selected
        ],
    }

    summary_path = (
        args.output / "analysis_summary.txt"
    )

    summary_path.write_text(
        json.dumps(
            summary,
            indent=2,
        ),
        encoding="utf-8",
    )

    print("\n" + "=" * 72)
    print("QUALITATIVE ANALYSIS COMPLETE")
    print("=" * 72)
    print(
        json.dumps(
            summary,
            indent=2,
        )
    )
    print(
        f"\nAll outputs: {args.output.resolve()}"
    )


if __name__ == "__main__":
    main()