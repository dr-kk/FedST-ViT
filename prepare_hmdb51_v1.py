from pathlib import Path
import random
import json

root = Path(r"D:\RnD\ST-EdgeViT\datasets\HMDB51")
source = Path(r"D:\RnD\ST-EdgeViT\splits\hmdb51")
out = Path("splits/hmdb51_v1")

files = sorted(source.glob("*_test_split1.txt"))
assert len(files) == 51, len(files)

rng = random.Random(42)

train, val, test, classes = [], [], [], []
missing = []

for label, f in enumerate(files, 1):

    cls = f.name.replace("_test_split1.txt", "")
    classes.append(f"{label} {cls}")

    pool, heldout = [], []

    for line in f.read_text().splitlines():

        if not line.strip():
            continue

        name, flag = line.rsplit(maxsplit=1)
        flag = int(flag)

        assert flag in (0, 1, 2)

        rel = f"{cls}/{cls}/{name}"

        if flag in (1, 2):
            if not (root / rel).is_file():
                missing.append(rel)

        if flag == 1:
            pool.append(rel)
        elif flag == 2:
            heldout.append(rel)

    assert len(pool) == 70, (cls, len(pool))
    assert len(heldout) == 30, (cls, len(heldout))

    rng.shuffle(pool)

    train.extend(f"{p} {label}" for p in pool[10:])
    val.extend(f"{p} {label}" for p in pool[:10])
    test.extend(heldout)

assert not missing, missing[:10]

tr = {x.rsplit(maxsplit=1)[0] for x in train}
va = {x.rsplit(maxsplit=1)[0] for x in val}
te = set(test)

assert len(tr) == len(train) == 3060
assert len(va) == len(val) == 510
assert len(te) == len(test) == 1530

assert not tr.intersection(va)
assert not tr.intersection(te)
assert not va.intersection(te)

out.mkdir(parents=True, exist_ok=False)

for name, rows in [
    ("trainlist01.txt", train),
    ("vallist01.txt", val),
    ("testlist01.txt", test),
    ("classInd.txt", classes),
]:
    (out / name).write_text(
        "\n".join(rows) + "\n",
        encoding="utf-8"
    )

audit = {
    "dataset": "HMDB51",
    "official_split": 1,
    "seed": 42,
    "classes": len(classes),
    "train": len(train),
    "validation": len(val),
    "test": len(test),
    "missing_files": len(missing),
    "video_overlap": 0
}

(out / "split_audit.json").write_text(
    json.dumps(audit, indent=2)
)

print(json.dumps(audit, indent=2))
print("HMDB51 SPLIT PREPARATION PASSED")

