from dataset_ucf101_v2 import UCF101DatasetV2

root = r"D:\RnD\ST-EdgeViT\datasets\UCF101"
splits = r"splits\ucf101_v2"

expected = {
    "train": 8463,
    "val": 1074,
    "test": 3783,
}

for mode in ("train", "val", "test"):
    ds = UCF101DatasetV2(
        root, splits, mode=mode, num_frames=16
    )

    missing = sum(not p.is_file() for p, _ in ds.samples)
    classes = len({label for _, label in ds.samples})

    print(f"{mode}: samples={len(ds)}, classes={classes}, missing={missing}")

    assert len(ds) == expected[mode]
    assert missing == 0
    assert classes == 101

    if mode != "test":
        video, label = ds[0]
        print(f"Video shape: {video.shape}, label={label}")

print("DATASET SANITY CHECK PASSED")
