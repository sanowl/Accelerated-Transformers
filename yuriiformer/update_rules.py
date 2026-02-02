"""
Update-rule variants for YuriiFormer.

Implements six update rules from the paper (Section 3 & 6):
  - GD + Euler           (standard parallel, like PaLM)
  - GD + Lie-Trotter     (standard sequential, like GPT-2/nanoGPT)
  - Nesterov + Euler
  - Nesterov + Lie-Trotter
  - Polyak + Euler
  - Polyak + Lie-Trotter

Momentum variants maintain an auxiliary velocity stream V alongside
the token configuration X. Learned per-layer scalars (mu, beta, gamma)
are constrained via sigmoid/softplus reparameterization.
"""

from enum import Enum

import torch
import torch.nn as nn


class UpdateRule(str, Enum):
    GD_EULER = "gd_euler"
    GD_LIE_TROTTER = "gd_lie_trotter"
    NESTEROV_EULER = "nesterov_euler"
    NESTEROV_LIE_TROTTER = "nesterov_lie_trotter"
    POLYAK_EULER = "polyak_euler"
    POLYAK_LIE_TROTTER = "polyak_lie_trotter"

    @property
    def has_velocity(self) -> bool:
        return self not in (UpdateRule.GD_EULER, UpdateRule.GD_LIE_TROTTER)

    @property
    def has_lookahead(self) -> bool:
        return self in (
            UpdateRule.NESTEROV_EULER,
            UpdateRule.NESTEROV_LIE_TROTTER,
        )


class LearnedScalar(nn.Module):
    """A single learned scalar with constrained reparameterization.

    - mode='sigmoid': output in (0, 1), stored as logit.  For mu, beta.
    - mode='softplus': output in (0, inf), stored as raw.  For gamma.
    """

    def __init__(self, init_value: float = 0.5, mode: str = "sigmoid"):
        super().__init__()
        self.mode = mode
        if mode == "sigmoid":
            # inverse sigmoid to get logit initialisation
            init_value = max(min(init_value, 1 - 1e-6), 1e-6)
            logit = torch.log(torch.tensor(init_value / (1.0 - init_value)))
            self.param = nn.Parameter(logit.clone())
        else:
            # softplus: beta_sp * log(exp(x / beta_sp) - 1) ≈ x for large x
            inv = torch.log(torch.exp(torch.tensor(init_value)) - 1.0)
            self.param = nn.Parameter(inv.clone())

    def forward(self) -> torch.Tensor:
        if self.mode == "sigmoid":
            return torch.sigmoid(self.param)
        return nn.functional.softplus(self.param)


# ---------------------------------------------------------------------------
# Gradient-Descent blocks (no velocity stream)
# ---------------------------------------------------------------------------

class GDEulerBlock(nn.Module):
    """X <- X + Attn(X) + MLP(X)  (parallel / Euler discretization)."""

    def __init__(self, attn: nn.Module, mlp: nn.Module, ln1: nn.Module, ln2: nn.Module):
        super().__init__()
        self.attn = attn
        self.mlp = mlp
        self.ln1 = ln1
        self.ln2 = ln2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x)) + self.mlp(self.ln2(x))
        return x


class GDLieTrotterBlock(nn.Module):
    """X <- X + Attn(X);  X <- X + MLP(X)  (sequential / Lie-Trotter)."""

    def __init__(self, attn: nn.Module, mlp: nn.Module, ln1: nn.Module, ln2: nn.Module):
        super().__init__()
        self.attn = attn
        self.mlp = mlp
        self.ln1 = ln1
        self.ln2 = ln2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


# ---------------------------------------------------------------------------
# Nesterov blocks (velocity stream + lookahead)
# ---------------------------------------------------------------------------

class NesterovEulerBlock(nn.Module):
    """Nesterov + Euler (parallel Attn & MLP on lookahead).

    X_in  = X + mu * V
    V'    = beta * V + gamma * Attn(LN1(X_in)) + gamma * MLP(LN2(X_in))
    V_new = LN_v(V')
    X_new = X + V_new
    """

    def __init__(self, attn, mlp, ln1, ln2, d_model):
        super().__init__()
        self.attn = attn
        self.mlp = mlp
        self.ln1 = ln1
        self.ln2 = ln2
        self.ln_v = nn.LayerNorm(d_model, bias=False)
        self.mu = LearnedScalar(0.9, "sigmoid")
        self.beta = LearnedScalar(0.9, "sigmoid")
        self.gamma = LearnedScalar(1.0, "softplus")

    def forward(self, x: torch.Tensor, v: torch.Tensor):
        mu = self.mu()
        beta = self.beta()
        gamma = self.gamma()

        x_in = x + mu * v
        v_new = beta * v + gamma * self.attn(self.ln1(x_in)) + gamma * self.mlp(self.ln2(x_in))
        v_new = self.ln_v(v_new)
        x_new = x + v_new
        return x_new, v_new


class NesterovLieTrotterBlock(nn.Module):
    """Nesterov + Lie-Trotter (sequential Attn then MLP, each with lookahead).

    X_in      = X + mu_1 * V
    V_half    = beta_1 * V   + gamma_1 * Attn(LN1(X_in))
    V_half    = LN_v1(V_half)
    X_half    = X + V_half

    X_in_half = X_half + mu_2 * V_half
    V_new     = beta_2 * V_half + gamma_2 * MLP(LN2(X_in_half))
    V_new     = LN_v2(V_new)
    X_new     = X_half + V_new
    """

    def __init__(self, attn, mlp, ln1, ln2, d_model):
        super().__init__()
        self.attn = attn
        self.mlp = mlp
        self.ln1 = ln1
        self.ln2 = ln2
        self.ln_v1 = nn.LayerNorm(d_model, bias=False)
        self.ln_v2 = nn.LayerNorm(d_model, bias=False)
        # substep 1 (attention)
        self.mu1 = LearnedScalar(0.9, "sigmoid")
        self.beta1 = LearnedScalar(0.9, "sigmoid")
        self.gamma1 = LearnedScalar(1.0, "softplus")
        # substep 2 (MLP)
        self.mu2 = LearnedScalar(0.9, "sigmoid")
        self.beta2 = LearnedScalar(0.9, "sigmoid")
        self.gamma2 = LearnedScalar(1.0, "softplus")

    def forward(self, x: torch.Tensor, v: torch.Tensor):
        mu1 = self.mu1()
        beta1 = self.beta1()
        gamma1 = self.gamma1()
        mu2 = self.mu2()
        beta2 = self.beta2()
        gamma2 = self.gamma2()

        # Attention substep
        x_in = x + mu1 * v
        v_half = beta1 * v + gamma1 * self.attn(self.ln1(x_in))
        v_half = self.ln_v1(v_half)
        x_half = x + v_half

        # MLP substep
        x_in_half = x_half + mu2 * v_half
        v_new = beta2 * v_half + gamma2 * self.mlp(self.ln2(x_in_half))
        v_new = self.ln_v2(v_new)
        x_new = x_half + v_new

        return x_new, v_new


# ---------------------------------------------------------------------------
# Polyak (heavy-ball) blocks — same as Nesterov but mu=0 (no lookahead)
# ---------------------------------------------------------------------------

class PolyakEulerBlock(nn.Module):
    """Polyak + Euler (parallel, no lookahead).

    V' = beta * V + gamma * Attn(LN1(X)) + gamma * MLP(LN2(X))
    V_new = LN_v(V')
    X_new = X + V_new
    """

    def __init__(self, attn, mlp, ln1, ln2, d_model):
        super().__init__()
        self.attn = attn
        self.mlp = mlp
        self.ln1 = ln1
        self.ln2 = ln2
        self.ln_v = nn.LayerNorm(d_model, bias=False)
        self.beta = LearnedScalar(0.9, "sigmoid")
        self.gamma = LearnedScalar(1.0, "softplus")

    def forward(self, x: torch.Tensor, v: torch.Tensor):
        beta = self.beta()
        gamma = self.gamma()

        v_new = beta * v + gamma * self.attn(self.ln1(x)) + gamma * self.mlp(self.ln2(x))
        v_new = self.ln_v(v_new)
        x_new = x + v_new
        return x_new, v_new


class PolyakLieTrotterBlock(nn.Module):
    """Polyak + Lie-Trotter (sequential, no lookahead).

    V_half = beta_1 * V + gamma_1 * Attn(LN1(X))
    V_half = LN_v1(V_half)
    X_half = X + V_half

    V_new  = beta_2 * V_half + gamma_2 * MLP(LN2(X_half))
    V_new  = LN_v2(V_new)
    X_new  = X_half + V_new
    """

    def __init__(self, attn, mlp, ln1, ln2, d_model):
        super().__init__()
        self.attn = attn
        self.mlp = mlp
        self.ln1 = ln1
        self.ln2 = ln2
        self.ln_v1 = nn.LayerNorm(d_model, bias=False)
        self.ln_v2 = nn.LayerNorm(d_model, bias=False)
        self.beta1 = LearnedScalar(0.9, "sigmoid")
        self.gamma1 = LearnedScalar(1.0, "softplus")
        self.beta2 = LearnedScalar(0.9, "sigmoid")
        self.gamma2 = LearnedScalar(1.0, "softplus")

    def forward(self, x: torch.Tensor, v: torch.Tensor):
        beta1 = self.beta1()
        gamma1 = self.gamma1()
        beta2 = self.beta2()
        gamma2 = self.gamma2()

        # Attention substep
        v_half = beta1 * v + gamma1 * self.attn(self.ln1(x))
        v_half = self.ln_v1(v_half)
        x_half = x + v_half

        # MLP substep
        v_new = beta2 * v_half + gamma2 * self.mlp(self.ln2(x_half))
        v_new = self.ln_v2(v_new)
        x_new = x_half + v_new

        return x_new, v_new


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

BLOCK_REGISTRY = {
    UpdateRule.GD_EULER: GDEulerBlock,
    UpdateRule.GD_LIE_TROTTER: GDLieTrotterBlock,
    UpdateRule.NESTEROV_EULER: NesterovEulerBlock,
    UpdateRule.NESTEROV_LIE_TROTTER: NesterovLieTrotterBlock,
    UpdateRule.POLYAK_EULER: PolyakEulerBlock,
    UpdateRule.POLYAK_LIE_TROTTER: PolyakLieTrotterBlock,
}


def build_block(
    update_rule: UpdateRule,
    attn: nn.Module,
    mlp: nn.Module,
    ln1: nn.Module,
    ln2: nn.Module,
    d_model: int,
) -> nn.Module:
    cls = BLOCK_REGISTRY[update_rule]
    if update_rule.has_velocity:
        return cls(attn, mlp, ln1, ln2, d_model)
    return cls(attn, mlp, ln1, ln2)
