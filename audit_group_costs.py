from torchvision.models.video import swin3d_t
from exp2b_fedstvit_stageprotected_ucf101 import (
    build_group_map,
    group_costs_bytes,
)
from selector_v2 import protected_groups
import torch.nn as nn

model = swin3d_t(weights=None)
model.head = nn.Linear(model.head.in_features, 101)

groups = build_group_map(model)
costs = group_costs_bytes(model, groups)

mandatory = protected_groups(costs)
total = sum(costs.values())
budget = int(0.55 * total)
protected = sum(costs[g] for g in mandatory)
remaining = budget - protected

print(f"Total model: {total/2**20:.4f} MiB")
print(f"Budget: {budget/2**20:.4f} MiB")
print(f"Protected: {protected/2**20:.4f} MiB")
print(f"Residual: {remaining/2**20:.4f} MiB")

print("\nGroup          Cost(MiB)   Protected   Feasible")
for g, c in sorted(costs.items()):
    print(
        f"{g:15s} {c/2**20:9.4f}   "
        f"{str(g in mandatory):9s}   "
        f"{g in mandatory or c <= remaining}"
    )
