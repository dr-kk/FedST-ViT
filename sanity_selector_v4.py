from torchvision.models.video import swin3d_t
import torch.nn as nn
import random

from exp2b_fedstvit_stageprotected_ucf101 import (
    build_group_map,
    group_costs_bytes,
)
from selector_v4 import (
    rotating_anchors,
    select_groups_rotating,
)

model = swin3d_t(weights=None)
model.head = nn.Linear(model.head.in_features, 101)

groups = build_group_map(model)
costs = group_costs_bytes(model, groups)
total = sum(costs.values())

rng = random.Random(42)
utilities = {g: rng.random() for g in costs}

for gamma in [0.35, 0.55, 0.65]:

    budget = int(gamma * total)
    covered = set()

    print(f"\nGamma: {gamma}")

    for r in range(1, 7):

        mandatory = rotating_anchors(costs, r)

        selected, used = select_groups_rotating(
            utilities, costs, budget, r
        )

        anchor = [
            g for g in mandatory
            if g.startswith("features.6.")
        ][0]

        expected = f"features.6.{(r-1)%2}"

        assert anchor == expected
        assert used <= budget
        assert set(mandatory).issubset(selected)
        assert len(selected) == len(set(selected))

        covered.update(selected)

        print(
            f"Round {r} | Anchor={anchor} | "
            f"Payload={used/2**20:.4f} MiB | "
            f"Utilization={100*used/budget:.2f}%"
        )

    assert "features.6.0" in covered
    assert "features.6.1" in covered

    print(f"Group coverage: {len(covered)}/{len(costs)}")
    print(f"Never selected: {sorted(set(costs)-covered)}")

print("\nALL ROTATION TESTS PASSED")
