import random
import torch
import torch.nn as nn
from torchvision.models.video import swin3d_t

from exp2b_fedstvit_stageprotected_ucf101 import (
    build_group_map,
    group_costs_bytes,
)

from selector_v2 import (
    protected_groups,
    minimum_budget_bytes,
    select_groups_v2,
)

model = swin3d_t(weights=None)
model.head = nn.Linear(model.head.in_features, 101)

groups = build_group_map(model)
costs = group_costs_bytes(model, groups)

total = sum(costs.values())
minimum = minimum_budget_bytes(costs)

print("Total groups:", len(groups))
print("Total MiB:", round(total / 2**20, 3))
print("Minimum MiB:", round(minimum / 2**20, 3))
print("Minimum budget ratio:", round(minimum / total, 4))
print("Protected groups:", protected_groups(costs))

rng = random.Random(42)
scores = {g: rng.random() for g in groups}

for gamma in [0.25, 0.30, 0.40, 0.50, 0.65, 1.0]:
    budget = int(gamma * total)

    if budget < minimum:
        print(f"Gamma={gamma:.2f}: INFEASIBLE")
        continue

    for mode in ["stu", "magnitude", "random"]:
        selected, used = select_groups_v2(
            scores, costs, budget, mode=mode
        )

        assert used <= budget
        assert set(protected_groups(costs)) <= set(selected)

        print(
            f"Gamma={gamma:.2f} "
            f"Mode={mode:9s} "
            f"Groups={len(selected):2d} "
            f"Used={used/total:.4f}"
        )

print("SELECTOR SANITY CHECK PASSED")
