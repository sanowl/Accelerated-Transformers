"""
Muon optimizer for hidden-layer weight matrices.

Implements the Muon optimizer (Jordan et al., 2024) which applies
Newton-Schulz iterations to orthogonalize the momentum before each
update step.  Used for non-embedding 2D+ weight matrices.

Reference: https://kellerjordan.github.io/posts/muon/
"""

import torch
from torch.optim import Optimizer


def _newton_schulz5(G: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """Approximate the polar factor via Newton-Schulz iteration.

    Given G (m x n), computes an orthogonal approximation.
    Transposes tall matrices (m > n) to run the iteration on the
    smaller dimension, then transposes back.
    """
    assert G.ndim == 2
    a, b, c = (3.4445, -4.7750, 2.0315)
    transposed = False
    if G.shape[0] > G.shape[1]:
        G = G.T
        transposed = True
    X = G / (G.norm() + 1e-7)
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * A @ A
        X = a * X + B @ X
    if transposed:
        X = X.T
    return X


class Muon(Optimizer):
    """Muon optimizer: momentum + Newton-Schulz orthogonalisation.

    Args:
        params: parameters to optimize (should be 2D weight matrices)
        lr: learning rate
        momentum: momentum coefficient (default 0.95)
        ns_steps: number of Newton-Schulz iteration steps (default 5)
    """

    def __init__(self, params, lr: float = 0.02, momentum: float = 0.95, ns_steps: int = 5):
        defaults = dict(lr=lr, momentum=momentum, ns_steps=ns_steps)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            momentum = group["momentum"]
            ns_steps = group["ns_steps"]

            for p in group["params"]:
                if p.grad is None:
                    continue

                g = p.grad
                if g.ndim < 2:
                    # Muon is only for 2D+ weight matrices; skip 1D params
                    continue
                state = self.state[p]

                if len(state) == 0:
                    state["momentum_buffer"] = torch.zeros_like(g)

                buf = state["momentum_buffer"]
                buf.mul_(momentum).add_(g)

                # Reshape to 2D for Newton-Schulz if needed
                original_shape = buf.shape
                if buf.ndim > 2:
                    buf_2d = buf.view(buf.shape[0], -1)
                else:
                    buf_2d = buf

                # Newton-Schulz orthogonalization
                update = _newton_schulz5(buf_2d, steps=ns_steps)

                if buf.ndim > 2:
                    update = update.view(original_shape)

                # Scale by sqrt(max(m, n) / min(m, n)) per Muon paper
                m, n = buf_2d.shape
                scale = (max(m, n) / min(m, n)) ** 0.5

                p.add_(update, alpha=-lr * scale)

        return loss
