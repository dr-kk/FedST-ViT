import time
import json
import statistics
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision.models.video import swin3d_t, Swin3D_T_Weights

import exp2b_fedstvit_stageprotected_ucf101 as base
from dataset_ucf101_v2 import UCF101DatasetV2
from stu_v2 import estimate_block_responses, compute_block_utilities
from selector_v5 import select_groups_matched

torch.manual_seed(42)
device = torch.device("cuda")

checkpoint = Path(
    "runs/E7G_UCF101_FEDST_B05_K5_S42_R20/latest.pt"
)

model = swin3d_t(weights=None)
model.head = torch.nn.Linear(model.head.in_features, 101)

ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
model.load_state_dict(ckpt["model_state_dict"], strict=True)
model = model.to(device).eval()

global_params = base.clone_named_parameters(model)

groups = base.build_group_map(model)
costs = base.group_costs_bytes(model, groups)
budget = int(0.55 * sum(costs.values()))

# Synthetic parameter differences for profiling only.
# No training or checkpoint modification.
with torch.no_grad():
    for p in model.parameters():
        p.add_(torch.randn_like(p) * 1e-5)

dataset = UCF101DatasetV2(
    r"D:\RnD\ST-EdgeViT\datasets\UCF101",
    r".\splits\ucf101_v2",
    mode="train",
    split=1,
    num_frames=16,
    transform=Swin3D_T_Weights.DEFAULT.transforms()
)

loader = DataLoader(
    dataset, batch_size=2, shuffle=True, num_workers=0
)

batches = []
for batch in loader:
    batches.append(batch)
    if len(batches) == 12:
        break

def timed(fn):
    torch.cuda.synchronize()
    start = time.perf_counter()
    output = fn()
    torch.cuda.synchronize()
    return output, (time.perf_counter() - start) * 1000

def forward(batch):
    with torch.no_grad():
        with torch.autocast("cuda", dtype=torch.float16):
            return model(batch[0].to(device))

records = []

for i, batch in enumerate(batches):

    torch.cuda.reset_peak_memory_stats()

    _, forward_ms = timed(lambda: forward(batch))

    responses, calibration_ms = timed(
        lambda: estimate_block_responses(
            model, batch, device, groups
        )
    )

    result, utility_ms = timed(
        lambda: compute_block_utilities(
            model, global_params, groups, responses, 0.5
        )
    )

    updates, utilities, magnitudes = result

    selection, selection_ms = timed(
        lambda: select_groups_matched(
            utilities, costs, budget, 1,
            mode="stu", seed=42
        )
    )

    selected, selected_bytes = selection
    assert selected_bytes <= budget

    record = {
        "forward_ms": forward_ms,
        "calibration_ms": calibration_ms,
        "utility_ms": utility_ms,
        "selection_ms": selection_ms,
        "combined_overhead_ms": (
            calibration_ms + utility_ms + selection_ms
        ),
        "peak_gpu_mib": (
            torch.cuda.max_memory_allocated() / 1048576
        )
    }

    del result, updates, utilities, magnitudes, responses

    if i >= 2:
        records.append(record)

    print(f"Batch {i+1}/12 completed", flush=True)

summary = {
    key: {
        "mean": statistics.mean(r[key] for r in records),
        "std": statistics.stdev(r[key] for r in records),
        "min": min(r[key] for r in records),
        "max": max(r[key] for r in records)
    }
    for key in records[0]
}

report = {
    "gpu": torch.cuda.get_device_name(0),
    "batch_size": 2,
    "frames": 16,
    "warmup_batches": 2,
    "measured_batches": len(records),
    "synthetic_parameter_updates": True,
    "summary": summary,
    "records": records
}

Path("analysis").mkdir(exist_ok=True)

with open("analysis/computational_overhead.json", "x") as f:
    json.dump(report, f, indent=2)

print(json.dumps(summary, indent=2))
print("OVERHEAD PROFILING COMPLETE")
