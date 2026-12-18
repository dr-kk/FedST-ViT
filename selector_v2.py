import math
import random


def protected_groups(costs):
    mandatory = ["patch_embed", "norm", "head"]

    prefixes = [
        "features.0.",
        "features.2.",
        "features.4.",
        "features.6.",
    ]

    for g in mandatory:
        if g not in costs:
            raise KeyError(f"Missing protected group: {g}")

    for prefix in prefixes:
        candidates = [
            g for g in costs if g.startswith(prefix)
        ]

        if not candidates:
            raise RuntimeError(f"Missing stage: {prefix}")

        mandatory.append(
            min(candidates, key=lambda g: (costs[g], g))
        )

    return mandatory


def minimum_budget_bytes(costs):
    return sum(costs[g] for g in protected_groups(costs))


def select_groups_v2(
    utilities,
    costs,
    budget_bytes,
    mode="stu",
    seed=42,
):
    if set(utilities) != set(costs):
        raise ValueError("Utility and cost groups mismatch")

    if mode not in ("stu", "magnitude", "random"):
        raise ValueError(f"Invalid selection mode: {mode}")

    for g in costs:
        if costs[g] <= 0:
            raise ValueError(f"Invalid cost: {g}")

        if not math.isfinite(utilities[g]) or utilities[g] < 0:
            raise ValueError(f"Invalid utility: {g}")

    budget_bytes = int(budget_bytes)

    selected = protected_groups(costs)
    used = sum(costs[g] for g in selected)

    if used > budget_bytes:
        raise ValueError(
            f"Infeasible budget: {budget_bytes}; "
            f"minimum required: {used}"
        )

    remaining = sorted(
        g for g in utilities if g not in selected
    )

    if mode == "random":
        random.Random(seed).shuffle(remaining)
    else:
        remaining.sort(
            key=lambda g: (
                -utilities[g] / costs[g], g
            )
        )

    for g in remaining:
        if used + costs[g] <= budget_bytes:
            selected.append(g)
            used += costs[g]

    assert used <= budget_bytes
    assert len(selected) == len(set(selected))

    return selected, used
