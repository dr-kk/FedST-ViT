import numpy as np
import torch
from scipy.optimize import minimize


@torch.no_grad()
def integrate_gradient(g, references):

    if not references:
        return g.clone()

    assert g.ndim == 1
    assert torch.isfinite(g).all()

    refs = []

    for r in references:

        assert r.shape == g.shape
        assert torch.isfinite(r).all()

        r = r.to(device=g.device, dtype=g.dtype)
        norm = torch.linalg.vector_norm(r)

        if norm.item() > 1e-12:
            refs.append(r / norm)

    if not refs:
        return g.clone()

    G = torch.stack(refs)

    q = (G @ g).cpu().double().numpy()

    if np.all(q >= 0):
        return g.clone()

    P = (G @ G.T).cpu().double().numpy()
    P = 0.5 * (P + P.T)

    def objective(v):
        return 0.5 * v @ P @ v + q @ v

    def jacobian(v):
        return P @ v + q

    result = minimize(
        objective,
        np.zeros(len(refs)),
        jac=jacobian,
        bounds=[(0.0, None)] * len(refs),
        method="L-BFGS-B",
        options={
            "ftol": 1e-12,
            "gtol": 1e-9,
            "maxiter": 1000,
        },
    )

    if not result.success:
        raise RuntimeError(result.message)

    v = torch.as_tensor(
        result.x,
        device=g.device,
        dtype=g.dtype,
    )

    projected = g + G.T @ v

    tolerance = 1e-5 * max(
        1.0, g.norm().item()
    )

    if (G @ projected).min().item() < -tolerance:
        raise RuntimeError(
            "Gradient constraints violated"
        )

    assert torch.isfinite(projected).all()

    return projected

