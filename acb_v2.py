import math
import random


def bandwidth_profiles(clients, mode, seed=42):
    if clients < 1:
        raise ValueError("Invalid client count")

    if mode == "homogeneous":
        return [1.0] * clients

    if mode != "heterogeneous":
        raise ValueError("Invalid resource mode")

    if clients == 1:
        return [1.0]

    profiles = [
        0.2 + 0.8 * i / (clients - 1)
        for i in range(clients)
    ]

    random.Random(seed).shuffle(profiles)

    return profiles


def adaptive_budget(
    bandwidth,
    quality,
    diversity,
    eta_b,
    eta_q,
    eta_h,
    gamma_min,
    gamma_max,
    minimum_bytes,
    full_bytes,
):
    values = [bandwidth, quality, diversity]
    weights = [eta_b, eta_q, eta_h]

    if not all(math.isfinite(v) and 0 <= v <= 1 for v in values):
        raise ValueError("Invalid normalized input")

    if not all(math.isfinite(w) and w >= 0 for w in weights):
        raise ValueError("Invalid weights")

    if not math.isclose(sum(weights), 1.0, abs_tol=1e-8):
        raise ValueError("Weights must sum to one")

    if not 0 < minimum_bytes <= full_bytes:
        raise ValueError("Invalid payload sizes")

    floor = max(
        gamma_min,
        minimum_bytes / full_bytes,
    )

    if not 0 <= floor <= gamma_max <= 1:
        raise ValueError("Infeasible gamma interval")

    score = sum(
        w * v for w, v in zip(weights, values)
    )

    gamma = floor + (gamma_max - floor) * score

    budget = max(
        minimum_bytes,
        int(gamma * full_bytes),
    )

    assert budget <= int(gamma_max * full_bytes)

    return gamma, budget
