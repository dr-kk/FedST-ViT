from torchvision.models.video import swin3d_t
import torch.nn as nn
import random
import time

from exp2b_fedstvit_stageprotected_ucf101 import (
    build_group_map,
    group_costs_bytes,
)
from selector_v2 import select_groups_v2, protected_groups
from selector_v3 import select_groups_exact

model = swin3d_t(weights=None)
model.head = nn.Linear(model.head.in_features, 101)

groups = build_group_map(model)
costs = group_costs_bytes(model, groups)
total = sum(costs.values())

rng = random.Random(42)
utilities = {g: rng.random() for g in costs}

for gamma in [0.35, 0.40, 0.50, 0.55, 0.65, 1.0]:

    budget = int(gamma * total)

    old, old_bytes = select_groups_v2(
        utilities, costs, budget
    )

    start = time.perf_counter()

    new, new_bytes = select_groups_exact(
        utilities, costs, budget
    )

    elapsed = (time.perf_counter() - start) * 1000

    old_score = sum(utilities[g] for g in old)
    new_score = sum(utilities[g] for g in new)

    assert new_bytes <= budget
    assert new_score >= old_score - 1e-10
    assert set(protected_groups(costs)).issubset(new)
    assert len(new) == len(set(new))

    print(f"\nGamma: {gamma:.2f}")
    print(f"Greedy utility: {old_score:.6f}")
    print(f"Exact utility:  {new_score:.6f}")
    print(f"Greedy utilization: {100*old_bytes/budget:.2f}%")
    print(f"Exact utilization:  {100*new_bytes/budget:.2f}%")
    print(f"Exact selection time: {elapsed:.3f} ms")
    print(f"Selected: {new}")

print("\nALL SANITY TESTS PASSED")
