from pathlib import Path
from collections import defaultdict
import random
import re
import json

root = Path("splits/ucfTrainTestlist")
out = Path("splits/ucf101_v2")
out.mkdir(parents=True, exist_ok=True)

rng = random.Random(42)
classes = defaultdict(lambda: defaultdict(list))

def group_key(path):
    name = Path(path).stem
    match = re.search(r"_g(\d+)_c\d+$", name)
    if not match:
        raise ValueError(f"Invalid UCF101 filename: {path}")
    return (Path(path).parent.name, match.group(1))

lines = (root / "trainlist01.txt").read_text().splitlines()

for line in lines:
    if not line.strip():
        continue
    path, label = line.split()
    key = group_key(path)
    classes[label][key].append(line)

train, val = [], []

for label in sorted(classes, key=int):
    groups = classes[label]
    keys = sorted(groups)
    rng.shuffle(keys)

    n_val = max(1, round(len(keys) * 0.10))
    assert n_val < len(keys)

    for key in keys[:n_val]:
        val.extend(groups[key])

    for key in keys[n_val:]:
        train.extend(groups[key])

test = [
    x.strip()
    for x in (root / "testlist01.txt").read_text().splitlines()
    if x.strip()
]

train_groups = {group_key(x.split()[0]) for x in train}
val_groups = {group_key(x.split()[0]) for x in val}
test_groups = {group_key(x) for x in test}

assert not train_groups & val_groups
assert not train_groups & test_groups
assert not val_groups & test_groups
assert len(train) + len(val) == len([x for x in lines if x.strip()])
assert len({x.split()[1] for x in train}) == 101
assert len({x.split()[1] for x in val}) == 101

(out / "trainlist01.txt").write_text("\n".join(train) + "\n")
(out / "vallist01.txt").write_text("\n".join(val) + "\n")
(out / "testlist01.txt").write_text("\n".join(test) + "\n")
(out / "classInd.txt").write_bytes(
    (root / "classInd.txt").read_bytes()
)

report = {
    "split_seed": 42,
    "train_samples": len(train),
    "validation_samples": len(val),
    "test_samples": len(test),
    "train_classes": 101,
    "validation_classes": 101,
    "group_overlap": 0
}

(out / "split_audit.json").write_text(json.dumps(report, indent=2))
print(json.dumps(report, indent=2))
print("SPLIT AUDIT PASSED")
