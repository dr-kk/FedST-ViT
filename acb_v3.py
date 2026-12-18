import math
import numpy as np

from scipy.optimize import milp, Bounds, LinearConstraint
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

    full = sum(costs.values())

    mandatory = rotating_anchors(costs, round_id)
    minimum = sum(costs[g] for g in mandatory)

    optional = sorted(set(costs) - set(mandatory))

    _, reference = select_groups_matched(
        {g: 1.0 for g in costs},
        costs,
        int(fixed_gamma * full),
        round_id,
    )

    total = k * reference
    upper = int(gamma_max * full)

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

    m = len(optional)
    n = k * m + k

    scale = math.gcd(*costs.values())

    group_costs = np.array(
        [costs[g] / scale for g in optional]
    )

    objective = np.zeros(n)
    objective[k*m:] = 1.0

    integrality = np.zeros(n)
    integrality[:k*m] = 1

    lower = np.zeros(n)
    limits = np.full(n, np.inf)
    limits[:k*m] = 1

    A, lb, ub = [], [], []

    row = np.zeros(n)

    for i in range(k):
        row[i*m:(i+1)*m] = group_costs

    residual = (total - k * minimum) / scale

    A.append(row)
    lb.append(residual)
    ub.append(residual)

    for i in range(k):

        row = np.zeros(n)
        row[i*m:(i+1)*m] = group_costs

        A.append(row.copy())
        lb.append(0)
        ub.append((upper - minimum) / scale)

        target = (targets[i] - minimum) / scale

        row[k*m+i] = -1

        A.append(row.copy())
        lb.append(-np.inf)
        ub.append(target)

        row = -row
        row[k*m+i] = -1

        A.append(row.copy())
        lb.append(-np.inf)
        ub.append(-target)

    result = milp(
        c=objective,
        integrality=integrality,
        bounds=Bounds(lower, limits),
        constraints=LinearConstraint(
            np.asarray(A), lb, ub
        ),
        options={"time_limit": 30.0},
    )

    if result.x is None:
        raise RuntimeError(
            "No feasible adaptive allocation"
        )

    budgets = []

    for i in range(k):

        chosen = np.rint(
            result.x[i*m:(i+1)*m]
        ).astype(int)

        budget = minimum + sum(
            costs[g] * int(x)
            for g, x in zip(optional, chosen)
        )

        budgets.append(budget)

    assert sum(budgets) == total
    assert all(
        minimum <= b <= upper for b in budgets
    )

    return budgets, {
        "reference_bytes": reference,
        "total_bytes": total,
        "targets": targets.tolist(),
        "scores": scores.tolist(),
        "solver_status": int(result.status),
        "solver_optimal": bool(result.success),
    }
