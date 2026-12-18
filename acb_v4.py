import math
from itertools import combinations
from bisect import bisect_left

import numpy as np

from selector_v4 import rotating_anchors
from selector_v5 import select_groups_matched


def matched_adaptive_budgets(
    costs, round_id, bandwidth, quality, diversity,
    fixed_gamma=0.55,
    eta_b=0.35, eta_q=0.45, eta_h=0.20,
    gamma_max=0.65,
):

    k = len(bandwidth)

    assert k > 0
    assert len(quality) == len(diversity) == k
    assert math.isclose(eta_b + eta_q + eta_h, 1.0)

    full = sum(costs.values())

    mandatory = rotating_anchors(costs, round_id)
    minimum = sum(costs[g] for g in mandatory)
    upper = int(gamma_max * full)

    optional = sorted(set(costs) - set(mandatory))

    _, reference = select_groups_matched(
        {g: 1.0 for g in costs},
        costs,
        int(fixed_gamma * full),
        round_id,
    )

    feasible = set()

    for n in range(len(optional) + 1):
        for subset in combinations(optional, n):

            value = minimum + sum(
                costs[g] for g in subset
            )

            if value <= upper:
                feasible.add(value)

    feasible = sorted(feasible)
    feasible_set = set(feasible)

    assert reference in feasible_set

    scores = (
        eta_b * np.asarray(bandwidth)
        + eta_q * np.asarray(quality)
        + eta_h * np.asarray(diversity)
    )

    assert np.all(np.isfinite(scores))
    assert np.all((scores >= 0) & (scores <= 1))

    targets = reference + (
        upper - minimum
    ) * (scores - scores.mean())

    targets = np.clip(targets, minimum, upper)

    budgets = [reference] * k

    def error(i, b):
        return abs(b - targets[i])

    passes = 0

    for iteration in range(100):

        changed = False

        for i, j in combinations(range(k), 2):

            pair_total = budgets[i] + budgets[j]

            best = (budgets[i], budgets[j])

            best_error = (
                error(i, best[0])
                + error(j, best[1])
            )

            for a in feasible:

                b = pair_total - a

                if b not in feasible_set:
                    continue

                candidate_error = (
                    error(i, a) + error(j, b)
                )

                if candidate_error < best_error - 1e-6:

                    best = (a, b)
                    best_error = candidate_error

            if best != (budgets[i], budgets[j]):

                budgets[i], budgets[j] = best
                changed = True

        passes += 1

        if not changed:
            break

    assert sum(budgets) == k * reference

    assert all(
        b in feasible_set for b in budgets
    )

    return budgets, {
        "reference_bytes": reference,
        "total_bytes": sum(budgets),
        "targets": targets.tolist(),
        "scores": scores.tolist(),
        "passes": passes,
        "feasible_payloads": len(feasible),
        "solver_optimal": False,
        "allocation_method": "pairwise_discrete"
    }
