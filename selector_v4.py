from itertools import combinations
from selector_v2 import protected_groups


def rotating_anchors(costs, round_id):

    mandatory = protected_groups(costs)

    candidates = sorted(
        g for g in costs
        if g.startswith("features.6.")
    )

    if not candidates:
        raise ValueError("Stage-4 blocks missing")

    anchor = candidates[
        (round_id - 1) % len(candidates)
    ]

    mandatory = [
        g for g in mandatory
        if not g.startswith("features.6.")
    ]

    mandatory.append(anchor)

    return mandatory


def select_groups_rotating(
    utilities, costs, budget_bytes, round_id
):
    mandatory = rotating_anchors(costs, round_id)

    used = sum(costs[g] for g in mandatory)
    residual = int(budget_bytes) - used

    if residual < 0:
        raise ValueError("Infeasible rotating budget")

    optional = sorted(
        g for g in costs
        if g not in mandatory
        and costs[g] <= residual
    )

    best_subset = ()
    best_score = 0.0
    best_cost = 0

    for k in range(len(optional) + 1):
        for subset in combinations(optional, k):

            cost = sum(costs[g] for g in subset)

            if cost > residual:
                continue

            score = sum(utilities[g] for g in subset)

            if (score, cost) > (best_score, best_cost):
                best_subset = subset
                best_score = score
                best_cost = cost

    selected = mandatory + list(best_subset)
    total = used + best_cost

    assert total <= budget_bytes
    assert len(selected) == len(set(selected))

    return selected, total
