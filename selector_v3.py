import math
from itertools import combinations
from selector_v2 import protected_groups


def select_groups_exact(utilities, costs, budget_bytes):

    if set(utilities) != set(costs):
        raise ValueError("Group mismatch")

    for g in costs:
        if costs[g] <= 0:
            raise ValueError("Invalid cost")

        if not math.isfinite(utilities[g]) or utilities[g] < 0:
            raise ValueError("Invalid utility")

    mandatory = protected_groups(costs)
    used = sum(costs[g] for g in mandatory)
    budget_bytes = int(budget_bytes)

    if used > budget_bytes:
        raise ValueError("Infeasible budget")

    residual = budget_bytes - used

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
