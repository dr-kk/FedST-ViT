import math
import random

from itertools import combinations
from selector_v4 import rotating_anchors


def select_groups_matched(
    utilities, costs, budget_bytes,
    round_id, mode="stu", seed=42
):

    if set(utilities) != set(costs):
        raise ValueError("Group mismatch")

    if mode not in {"stu", "magnitude", "random"}:
        raise ValueError("Invalid selection mode")

    for g in costs:

        if costs[g] <= 0:
            raise ValueError("Invalid cost")

        if not math.isfinite(utilities[g]):
            raise ValueError("Invalid utility")

    mandatory = rotating_anchors(
        costs, round_id
    )

    used = sum(costs[g] for g in mandatory)
    residual = int(budget_bytes) - used

    if residual < 0:
        raise ValueError("Infeasible budget")

    optional = sorted(
        g for g in costs
        if g not in mandatory
        and costs[g] <= residual
    )

    best_cost = -1
    candidates = []

    for k in range(len(optional) + 1):

        for subset in combinations(optional, k):

            cost = sum(costs[g] for g in subset)

            if cost > residual:
                continue

            if cost > best_cost:

                best_cost = cost
                candidates = [subset]

            elif cost == best_cost:

                candidates.append(subset)

    if mode == "random":

        rng = random.Random(seed)
        best_subset = rng.choice(candidates)

    else:

        best_subset = max(
            candidates,
            key=lambda subset: sum(
                utilities[g] for g in subset
            )
        )

    selected = mandatory + list(best_subset)
    total = sum(costs[g] for g in selected)

    assert total == used + best_cost
    assert total <= budget_bytes
    assert len(selected) == len(set(selected))
    assert set(mandatory).issubset(selected)

    return selected, total

