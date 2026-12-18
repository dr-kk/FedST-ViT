import math


def aggregation_weights(
    records,
    mode="sample",
    lambda_q=0.5,
    lambda_h=0.5,
):
    if not records:
        raise ValueError("No client records")

    if mode not in ("sample", "haa"):
        raise ValueError("Invalid aggregation mode")

    if not 0 <= lambda_q <= 1:
        raise ValueError("Invalid lambda_q")

    if not 0 <= lambda_h <= 1:
        raise ValueError("Invalid lambda_h")

    raw = []

    for rec in records:
        n = float(rec["samples"])

        if not math.isfinite(n) or n <= 0:
            raise ValueError("Invalid sample count")

        if mode == "sample":
            weight = n
        else:
            q = float(rec["quality_norm"])
            h = float(rec["diversity"])

            if not 0 <= q <= 1 or not 0 <= h <= 1:
                raise ValueError("Invalid quality or diversity")

            weight = (
                n
                * (1.0 + lambda_q * q)
                * (1.0 + lambda_h * h)
            )

        raw.append(weight)

    total = sum(raw)
    weights = [w / total for w in raw]

    assert abs(sum(weights) - 1.0) < 1e-10

    return weights
