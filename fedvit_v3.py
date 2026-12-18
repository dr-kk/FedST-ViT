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


def is_head(name):
    return name.startswith("head.")


@torch.no_grad()
def extract_body(model):

    return {
        n: p.detach().cpu().clone()
        for n, p in model.named_parameters()
        if not is_head(n)
    }


@torch.no_grad()
def extract_head(model):

    return {
        n: p.detach().cpu().clone()
        for n, p in model.named_parameters()
        if is_head(n)
    }


@torch.no_grad()
def restore_parameters(model, params):

    named = dict(model.named_parameters())

    for name, value in params.items():

        p = named[name]

        assert p.shape == value.shape

        p.copy_(
            value.to(
                device=p.device,
                dtype=p.dtype
            )
        )


@torch.no_grad()
def aggregate_body(client_bodies, client_sizes):

    assert len(client_bodies) > 0
    assert len(client_bodies) == len(client_sizes)
    assert all(n > 0 for n in client_sizes)

    total = float(sum(client_sizes))

    result = {}

    for name in client_bodies[0]:

        assert not is_head(name)

        value = torch.zeros_like(
            client_bodies[0][name],
            dtype=torch.float32
        )

        for body, size in zip(
            client_bodies, client_sizes
        ):

            value.add_(
                body[name].float(),
                alpha=size / total
            )

        assert torch.isfinite(value).all()

        result[name] = value

    return result


def payload_bytes(params):

    return sum(
        p.numel() * p.element_size()
        for p in params.values()
    )


integrate_gradient_general = integrate_gradient


@torch.no_grad()
def integrate_gradient(g, references):

    if len(references) != 1:
        return integrate_gradient_general(g, references)

    r = references[0].to(
        device=g.device,
        dtype=g.dtype
    )

    assert r.shape == g.shape
    assert torch.isfinite(g).all()
    assert torch.isfinite(r).all()

    norm = torch.linalg.vector_norm(r)

    if norm.item() <= 1e-12:
        return g.clone()

    r = r / norm

    dot = torch.dot(g, r)

    if dot.item() >= 0:
        return g.clone()

    projected = g - dot * r

    tolerance = 1e-5 * max(
        1.0, g.norm().item()
    )

    assert torch.dot(
        projected, r
    ).item() >= -tolerance

    assert torch.isfinite(projected).all()

    return projected

