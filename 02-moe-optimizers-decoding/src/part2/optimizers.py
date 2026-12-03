"""
src/part2/optimizers.py — Custom optimizer implementations for Part 2.

Rules:
  - Each class subclasses torch.optim.Optimizer directly (base class only).
  - NO use of torch.optim.Adam, torch.optim.SGD, torch.optim.AdamW, lr_schedulers, etc.

One optimizer per category of Table 1 in "Fantastic Pretraining Optimizers and Where to Find Them"
(arXiv:2509.02046); the pseudocode is in the paper's appendix (algorithm number in brackets):

  Category 1  AdamW                          (Algorithm 1)
  Category 2  Variance-reduced AdamW variant: MARS (approximate version)   (Algorithm 5)
  Category 3  Memory-efficient:              Lion                          (Algorithm 3)
  Category 4  Matrix-based:                  Muon (+ AdamW for embeddings / LayerNorm)   (Algorithm 8)
  Bonus       Hessian-based:                 Sophia-G (Gauss-Newton-Bartlett estimator)  (Algorithm 4)

The global gradient clipping (g_norm in the paper) is done in the training loop.
"""

import torch
from torch.optim import Optimizer

from src.utils import make_param_groups


# =============================================================================
# Category 1: AdamW
# =============================================================================

class AdamW(Optimizer):
    """
    AdamW optimizer — Adam with decoupled weight decay.

    Reference: Loshchilov & Hutter (2019), "Decoupled Weight Decay Regularization".

    Args:
        params:       Model parameters (or param groups).
        lr:           Learning rate.
        betas:        (beta1, beta2) — exponential decay rates for moment estimates.
        eps:          Epsilon for numerical stability in denominator.
        weight_decay: Decoupled L2 coefficient (applied OUTSIDE the Adam update).
    """

    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01):
        defaults = dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            beta1, beta2 = group["betas"]
            lr = group["lr"]
            eps = group["eps"]
            wd = group["weight_decay"]

            for p in group["params"]:
                if p.grad is None:
                    continue

                grad = p.grad
                state = self.state[p]

                # Initialize state on first step
                if len(state) == 0:
                    state["step"] = 0
                    state["m"] = torch.zeros_like(p)   # first moment
                    state["v"] = torch.zeros_like(p)   # second moment

                state["step"] += 1
                t = state["step"]
                m, v = state["m"], state["v"]

                # Update moments
                m.mul_(beta1).add_(grad, alpha=1 - beta1)
                v.mul_(beta2).addcmul_(grad, grad, value=1 - beta2)

                # Bias correction
                m_hat = m / (1 - beta1 ** t)
                v_hat = v / (1 - beta2 ** t)

                # Decoupled weight decay, then the Adam step
                p.mul_(1 - lr * wd)
                p.addcdiv_(m_hat, v_hat.sqrt().add_(eps), value=-lr)

        return loss


# =============================================================================
# Category 2: MARS (variance-reduced AdamW variant)
# =============================================================================

class Mars(Optimizer):
    """
    MARS-AdamW (approximate version) — AdamW applied to a variance-reduced gradient estimate.

    Reference: Yuan et al. (2025), "MARS: Unleashing the Power of Variance Reduction for Training
    Large Models". Paper appendix, Algorithm 5.

    Instead of the raw gradient g_t, the moments are fed with the corrected gradient
        c_t = g_t + gamma * beta1/(1-beta1) * (g_t - g_{t-1})        (STORM-style control variate)
    which is then clipped to norm g_norm. g_{t-1} is the gradient of the PREVIOUS step (the "approx" version:
    no second backward pass on the same batch is needed). The rest is exactly AdamW.
    """

    def __init__(self, params, lr=1e-3, betas=(0.95, 0.99), gamma=0.025, eps=1e-8, weight_decay=0.1,
                 g_norm=1.0):
        defaults = dict(lr=lr, betas=betas, gamma=gamma, eps=eps, weight_decay=weight_decay, g_norm=g_norm)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            beta1, beta2 = group["betas"]
            lr, eps, wd = group["lr"], group["eps"], group["weight_decay"]
            gamma, g_norm = group["gamma"], group["g_norm"]

            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad
                state = self.state[p]
                if len(state) == 0:
                    state["step"] = 0
                    state["m"] = torch.zeros_like(p)
                    state["v"] = torch.zeros_like(p)
                    state["prev_grad"] = grad.clone()      # first step: g_{t-1} := g_t  =>  c_1 = g_1

                state["step"] += 1
                t = state["step"]
                m, v, prev = state["m"], state["v"], state["prev_grad"]

                # variance-reduced gradient c_t, clipped to norm g_norm
                c = grad + (gamma * beta1 / (1 - beta1)) * (grad - prev)
                c_norm = c.norm()
                if c_norm > g_norm:
                    c = c * (g_norm / c_norm)
                prev.copy_(grad)

                # AdamW on c_t
                m.mul_(beta1).add_(c, alpha=1 - beta1)
                v.mul_(beta2).addcmul_(c, c, value=1 - beta2)
                m_hat = m / (1 - beta1 ** t)
                v_hat = v / (1 - beta2 ** t)

                p.mul_(1 - lr * wd)
                p.addcdiv_(m_hat, v_hat.sqrt().add_(eps), value=-lr)

        return loss


# =============================================================================
# Category 3: Lion (memory-efficient)
# =============================================================================

class Lion(Optimizer):
    """
    Lion — EvoLved Sign Momentum. Keeps a SINGLE momentum buffer (AdamW keeps two) and every coordinate moves
    by exactly +-lr (the update is a sign), so the learning rate should be ~3-10x smaller than AdamW's and the
    weight decay correspondingly larger.

    Reference: Chen et al. (2023), "Symbolic Discovery of Optimization Algorithms". Paper appendix, Algorithm 3.

        update = sign(beta1 * m + (1 - beta1) * g)
        p     <- p - lr * (update + wd * p)
        m     <- beta2 * m + (1 - beta2) * g
    """

    def __init__(self, params, lr=1.5e-4, betas=(0.9, 0.99), weight_decay=0.3):
        defaults = dict(lr=lr, betas=betas, weight_decay=weight_decay)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            beta1, beta2 = group["betas"]
            lr, wd = group["lr"], group["weight_decay"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad
                state = self.state[p]
                if len(state) == 0:
                    state["m"] = torch.zeros_like(p)
                m = state["m"]

                update = (m * beta1 + grad * (1 - beta1)).sign_()
                p.mul_(1 - lr * wd)
                p.add_(update, alpha=-lr)
                m.mul_(beta2).add_(grad, alpha=1 - beta2)

        return loss


# =============================================================================
# Category 4: Muon (matrix-based)
# =============================================================================

def newton_schulz(G: torch.Tensor, steps: int = 5, eps: float = 1e-7) -> torch.Tensor:
    """
    Approximate orthogonalisation of a matrix G (the closest semi-orthogonal matrix U V^T of its SVD
    U S V^T) with a quintic Newton-Schulz iteration whose coefficients are tuned so that, after only a few
    steps, all singular values land in roughly [0.7, 1.2] (Jordan et al. 2024).

    The iteration always works on the "wide" orientation (rows <= cols) so that the Gram matrix X X^T is small
    (an embedding table of 32000 x 512 would otherwise create a 32000 x 32000 matrix).
    """
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G.float()
    X = X / (X.norm() + eps)                  # spectral norm <= Frobenius norm <= 1
    transpose = X.size(0) > X.size(1)
    if transpose:
        X = X.T
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    return X.T if transpose else X


class Muon(Optimizer):
    """
    Muon — MomentUm Orthogonalized by Newton-schulz.

    Hidden-layer weight MATRICES (param-group flag use_muon=True): Nesterov momentum, then the update is
    orthogonalised with Newton-Schulz, scaled by sqrt(max(1, rows/cols)) and applied with decoupled weight decay.
    Every other parameter (embeddings / LM head, LayerNorm, biases: use_muon=False) is updated with AdamW,
    as prescribed in the paper's appendix, Algorithm 8. Use `build_muon_param_groups` to create the groups.

    Reference: Jordan et al. (2024), "Muon: An optimizer for hidden layers in neural networks".
    """

    def __init__(self, params, lr=0.02, momentum=0.95, weight_decay=0.01, ns_steps=5,
                 betas=(0.9, 0.95), eps=1e-8):
        defaults = dict(lr=lr, momentum=momentum, weight_decay=weight_decay, ns_steps=ns_steps,
                        betas=betas, eps=eps, use_muon=True)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr, wd = group["lr"], group["weight_decay"]

            if group["use_muon"]:
                mu, ns_steps = group["momentum"], group["ns_steps"]
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    assert p.ndim == 2, "use_muon=True is only valid for 2-D weight matrices"
                    state = self.state[p]
                    if len(state) == 0:
                        state["m"] = torch.zeros_like(p)
                    m = state["m"]
                    m.mul_(mu).add_(p.grad)                      # m_t = mu * m_{t-1} + g_t
                    u = p.grad + mu * m                          # Nesterov look-ahead
                    u = newton_schulz(u, steps=ns_steps)
                    u = u * max(1.0, p.size(0) / p.size(1)) ** 0.5
                    p.mul_(1 - lr * wd)
                    p.add_(u.to(p.dtype), alpha=-lr)
            else:
                beta1, beta2 = group["betas"]
                eps = group["eps"]
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    grad = p.grad
                    state = self.state[p]
                    if len(state) == 0:
                        state["step"] = 0
                        state["m"] = torch.zeros_like(p)
                        state["v"] = torch.zeros_like(p)
                    state["step"] += 1
                    t = state["step"]
                    m, v = state["m"], state["v"]
                    m.mul_(beta1).add_(grad, alpha=1 - beta1)
                    v.mul_(beta2).addcmul_(grad, grad, value=1 - beta2)
                    p.mul_(1 - lr * wd)
                    p.addcdiv_(m / (1 - beta1 ** t), (v / (1 - beta2 ** t)).sqrt().add_(eps), value=-lr)

        return loss


def build_muon_param_groups(model: torch.nn.Module, muon_lr, muon_wd, adam_lr, adam_wd):
    """Hidden 2-D matrices of the transformer blocks -> Muon; embeddings / LM head / LayerNorm / biases -> AdamW."""
    muon, adam_decay, adam_no_decay = [], [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim == 2 and name.startswith("blocks.") and "router" not in name:
            muon.append(p)
        elif p.ndim >= 2:
            adam_decay.append(p)
        else:
            adam_no_decay.append(p)
    return [
        {"params": muon, "use_muon": True, "lr": muon_lr, "weight_decay": muon_wd},
        {"params": adam_decay, "use_muon": False, "lr": adam_lr, "weight_decay": adam_wd},
        {"params": adam_no_decay, "use_muon": False, "lr": adam_lr, "weight_decay": 0.0},
    ]


# =============================================================================
# (Bonus) Hessian-based: Sophia
# =============================================================================

class Sophia(Optimizer):
    """
    Sophia-G — second-order clipped optimizer with a cheap diagonal-Hessian estimate.

    Reference: Liu et al. (2024), "Sophia: A Scalable Stochastic Second-order Optimizer for Language Model
    Pre-training". Paper appendix, Algorithm 4 (that algorithm shows the Hutchinson estimator "Sophia-H"; here we
    use the Gauss-Newton-Bartlett estimator "Sophia-G", which only needs one extra forward/backward pass).

        m_t = beta1 * m_{t-1} + (1 - beta1) * g_t                       (every step)
        h_t = beta2 * h_{t-k} + (1 - beta2) * B * g_hat^2               (every k steps, update_hessian())
        theta <- theta - lr * wd * theta
        theta <- theta - lr * clip(m_t / max(gamma * h_t, eps), 1)

    where g_hat is the gradient of the loss computed against labels SAMPLED from the model's own predictive
    distribution and B is the number of tokens in the batch (the Gauss-Newton-Bartlett estimator of the diagonal
    Hessian). The per-coordinate clipping makes the step at most `lr` in size wherever the curvature is tiny.
    The training loop is responsible for calling `update_hessian` every k steps (see part2/train.py).
    """

    needs_hessian = True

    def __init__(self, params, lr=4e-4, betas=(0.965, 0.99), rho=0.04, weight_decay=0.1, eps=1e-15,
                 hessian_update_interval=10):
        defaults = dict(lr=lr, betas=betas, rho=rho, weight_decay=weight_decay, eps=eps)
        super().__init__(params, defaults)
        self.hessian_update_interval = hessian_update_interval

    @torch.no_grad()
    def update_hessian(self, bs: int, grad_scale: float = 1.0):
        """
        Call right after backward() on the loss of SAMPLED labels (grads = g_hat, possibly multiplied by the
        AMP loss scale `grad_scale`). `bs` = number of tokens the loss was averaged over.
        """
        params = [p for g in self.param_groups for p in g["params"] if p.grad is not None]
        if not all(bool(torch.isfinite(p.grad).all()) for p in params):
            return False                                    # fp16 overflow in the estimator pass: skip it
        for group in self.param_groups:
            beta2 = group["betas"][1]
            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[p]
                if "h" not in state:
                    state["h"] = torch.zeros_like(p)
                g = p.grad / grad_scale
                state["h"].mul_(beta2).addcmul_(g, g, value=(1 - beta2) * bs)
        return True

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            beta1 = group["betas"][0]
            lr, rho, wd, eps = group["lr"], group["rho"], group["weight_decay"], group["eps"]

            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[p]
                if "m" not in state:
                    state["m"] = torch.zeros_like(p)
                if "h" not in state:
                    state["h"] = torch.zeros_like(p)        # before the first estimate: update is just sign(m)*lr
                m, h = state["m"], state["h"]

                m.mul_(beta1).add_(p.grad, alpha=1 - beta1)
                p.mul_(1 - lr * wd)
                update = (m / torch.clamp(rho * h, min=eps)).clamp_(-1.0, 1.0)
                p.add_(update, alpha=-lr)

        return loss


# =============================================================================
# Factory function
# =============================================================================

# category names used in the README / notebook -> implementation
ALIASES = {"variance_reduced": "mars", "memory_efficient": "lion", "matrix_based": "muon"}


def get_optimizer(name: str, model: torch.nn.Module, config: dict) -> Optimizer:
    """
    Instantiate an optimizer by name using values from configs/part2.yaml.

    Args:
        name:   adamw | mars (= variance_reduced) | lion (= memory_efficient) | muon (= matrix_based) | sophia
        model:  the model (parameters are split into decay / no-decay groups here).
        config: Full config dict (from configs/part2.yaml).
    """
    name = ALIASES.get(name, name)
    cfg = config["optimizers"].get(name, {})
    lr = cfg.get("lr", 6e-4)
    wd = cfg.get("weight_decay", 0.1)

    if name == "adamw":
        return AdamW(make_param_groups(model, wd), lr=lr, weight_decay=wd,
                     betas=tuple(cfg.get("betas", [0.9, 0.95])), eps=cfg.get("eps", 1e-8))
    if name == "mars":
        return Mars(make_param_groups(model, wd), lr=lr, weight_decay=wd,
                    betas=tuple(cfg.get("betas", [0.95, 0.99])), gamma=cfg.get("gamma", 0.025),
                    eps=cfg.get("eps", 1e-8), g_norm=cfg.get("g_norm", 1.0))
    if name == "lion":
        return Lion(make_param_groups(model, wd), lr=lr, weight_decay=wd,
                    betas=tuple(cfg.get("betas", [0.9, 0.99])))
    if name == "muon":
        groups = build_muon_param_groups(model, muon_lr=lr, muon_wd=wd, adam_lr=cfg.get("adam_lr", 6e-4),
                                         adam_wd=cfg.get("adam_weight_decay", 0.1))
        return Muon(groups, momentum=cfg.get("momentum", 0.95), ns_steps=cfg.get("ns_steps", 5),
                    betas=tuple(cfg.get("adam_betas", [0.9, 0.95])), eps=cfg.get("eps", 1e-8))
    if name == "sophia":
        return Sophia(make_param_groups(model, wd), lr=lr, weight_decay=wd,
                      betas=tuple(cfg.get("betas", [0.965, 0.99])), rho=cfg.get("rho", 0.04),
                      hessian_update_interval=cfg.get("hessian_update_interval", 10))
    raise ValueError(f"Unknown optimizer: {name}")
