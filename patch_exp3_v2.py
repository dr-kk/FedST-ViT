from pathlib import Path

src = Path("exp3_noniid_ucf101.py")
dst = Path("exp3_noniid_ucf101_v2.py")

code = src.read_text(encoding="utf-8-sig")

old = """    train_dataset = base.UCF101Dataset(
        args.root,
        args.splits,
        True,
        1,
        args.num_frames,
        transform,
    )

    val_dataset = base.UCF101Dataset(
        args.root,
        args.splits,
        False,
        1,
        args.num_frames,
        transform,
    )"""

new = """    train_dataset = UCF101DatasetV2(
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
    print("Official test set excluded from training")"""

assert code.count(old) == 1, "Dataset block mismatch"

code = code.replace(old, new)

code = (
    "from dataset_ucf101_v2 import UCF101DatasetV2\n"
    + code
)

code = code.replace(
    'f"runs/exp3_{args.method}_"',
    'f"runs/exp3_v2_{args.method}_"'
)

compile(code, str(dst), "exec")
dst.write_text(code, encoding="utf-8")

print("V2 TRAINING SCRIPT CREATED")
print("Original script preserved")
print("Syntax check passed")
