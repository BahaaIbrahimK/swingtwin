"""Neural-network surrogate: a deep ensemble of multilayer perceptrons.

Training uses PyTorch (CPU); prediction uses NumPy only, so a fitted model pickles and predicts
without torch (the decision layer never imports it, and torch's first import is slow on the
development laptop).

Model (one ``NNConfig``):

* inputs standardised (mean/std of the rows passed to ``fit``); target standardised, optionally
  after a log transform;
* weights and biases initialised uniformly, ``init="torch"`` (PyTorch's default, +-1/sqrt(fan_in))
  or ``"xavier"`` (Glorot, +-sqrt(6/(fan_in+fan_out)), as scikit-learn's MLP);
* ``depth`` hidden layers of ``width`` units with one ``activation``; optional LayerNorm and
  optional pre-norm residual connections for the hidden-to-hidden layers::

      h1 = act(LN(W1 x + b1))                      first layer
      hl = act(LN(Wl h + bl))                      plain layer, l >= 2
      hl = h + act(Wl LN(h) + bl)                  residual layer, l >= 2

* a linear head: one output (the mean, trained with the squared error, ``head="mse"``) or two
  outputs (mean and variance = softplus(raw) + 1e-6, trained with the Gaussian negative
  log-likelihood ``"nll"`` or the beta-NLL of Seitzer et al. 2022 with beta = 0.5,
  ``"beta_nll"``);
* an ensemble of ``members`` networks. Phase 1 is a K-fold committee: the rows passed to ``fit``
  are dealt into K = ``members`` seeded folds; member m trains on the other K-1 folds and
  early-stops on fold m (an inner split of the *training* rows; no other data are used).
  With ``refit_full`` a phase 2 follows: every member is re-initialised and trained on *all*
  rows for the median early-stopped length of phase 1 (in epochs), without a held-out split.
  With few, noise-free rows each row matters: holding 20 % out costs accuracy.
* optimisers: Adam (L2 penalty in the gradient) or AdamW (decoupled weight decay), both on the
  weight matrices only, cosine learning-rate decay to ``min_lr_frac`` x lr over ``max_steps``
  steps, mini-batches of ``batch_size`` rows (0 = full batch); every max(1 epoch, 10 steps) each
  member's inner-split loss is evaluated and its best weights are kept; phase 1 ends at
  ``max_steps`` or when no member has improved for ``patience_frac`` x ``max_steps`` steps.
  Or full-batch L-BFGS (``optimizer="lbfgs"``, float64, strong-Wolfe line search, L2 penalty
  weight_decay x sum W^2, ``max_steps`` iterations; ``lr`` and ``batch_size`` unused), one member
  after the other, with the same early stopping every 10 iterations. Quasi-Newton full-batch
  training is the classic choice for small, noise-free regression data.

With Adam/AdamW all members are trained simultaneously as one batched network (weights of shape
members x fan_in x fan_out): their parameters, Adam states, data orders and early stopping are
independent; only the step counter and learning-rate schedule are shared.

Predictive distribution (``predict(X, return_std=True)``), in standardised target units:

* ``nll`` / ``beta_nll`` heads: the moments of the members' Gaussian mixture,
  mean = avg mu_m, var = avg(var_m + mu_m^2) - mean^2 (Lakshminarayanan et al. 2017);
* ``mse`` head: var = spread of the member means + the phase-1 out-of-fold mean squared error
  (each training row predicted by the one member that did not train on it): an input-dependent
  epistemic part plus a homoscedastic residual part, like the GP's white-noise term.

With a log target the mean and std are back-transformed like ``models.LogTarget``: the median
exp(mu) and the delta-method std exp(mu) sd.
"""

from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass

import numpy as np
from scipy.special import erf, expit

ACTIVATIONS = ("relu", "gelu", "silu", "tanh")
HEADS = ("mse", "nll", "beta_nll")
OPTIMIZERS = ("adam", "adamw", "lbfgs")
INITS = ("torch", "xavier")
BETA_NLL = 0.5
VAR_FLOOR = 1e-6  # added to softplus(raw), standardised target units
LN_EPS = 1e-5
LBFGS_EVAL_EVERY = 10


@dataclass(frozen=True)
class NNConfig:
    depth: int = 2
    width: int = 64
    activation: str = "silu"
    residual: bool = False
    layernorm: bool = False
    head: str = "mse"
    optimizer: str = "adamw"
    lr: float = 1e-3
    weight_decay: float = 1e-4
    batch_size: int = 64  # 0 = full batch
    max_steps: int = 8000
    log_target: bool = False
    refit_full: bool = False
    init: str = "torch"
    members: int = 5
    patience_frac: float = 0.25
    min_lr_frac: float = 0.01

    def __post_init__(self):
        if not 1 <= self.depth <= 8:
            raise ValueError("depth must be 1..8")
        if self.width < 1 or self.members < 2:
            raise ValueError("width >= 1 and members >= 2 required (members = inner folds)")
        if self.activation not in ACTIVATIONS:
            raise ValueError(f"activation must be one of {ACTIVATIONS}")
        if self.head not in HEADS:
            raise ValueError(f"head must be one of {HEADS}")
        if self.optimizer not in OPTIMIZERS:
            raise ValueError(f"optimizer must be one of {OPTIMIZERS}")
        if self.init not in INITS:
            raise ValueError(f"init must be one of {INITS}")

    @property
    def out_dim(self) -> int:
        return 1 if self.head == "mse" else 2

    def n_params(self, d_in: int) -> int:
        """Trainable parameters of one member."""
        w = self.width
        n = d_in * w + w + (self.depth - 1) * (w * w + w) + w * self.out_dim + self.out_dim
        return n + (2 * w * self.depth if self.layernorm else 0)

    def to_dict(self) -> dict:
        return asdict(self)


# ----------------------------------------------------------------------------- NumPy forward
def _act_np(z, name):
    if name == "relu":
        return np.maximum(z, 0.0)
    if name == "tanh":
        return np.tanh(z)
    if name == "silu":
        return z * expit(z)
    return 0.5 * z * (1.0 + erf(z / np.float32(math.sqrt(2.0))))  # exact GELU, as torch


def _ln_np(z, g, b):
    m = z.mean(-1, keepdims=True)
    v = z.var(-1, keepdims=True)
    return (z - m) / np.sqrt(v + np.float32(LN_EPS)) * g + b


def forward_numpy(weights: dict, cfg: NNConfig, Xs: np.ndarray) -> np.ndarray:
    """Outputs (members x n x out_dim) for standardised float inputs Xs (n x d)."""
    h = np.asarray(Xs, np.float32)[None]
    for layer in range(cfg.depth):
        W, b = weights["W"][layer], weights["b"][layer]
        if layer == 0 or not cfg.residual:
            z = np.matmul(h, W) + b
            if cfg.layernorm:
                z = _ln_np(z, weights["ln_g"][layer], weights["ln_b"][layer])
            h = _act_np(z, cfg.activation)
        else:
            z = _ln_np(h, weights["ln_g"][layer], weights["ln_b"][layer]) if cfg.layernorm else h
            h = h + _act_np(np.matmul(z, W) + b, cfg.activation)
    return np.matmul(h, weights["W_out"]) + weights["b_out"]


# ----------------------------------------------------------------------------- torch training
def _build_torch(cfg: NNConfig, d_in: int, generator, members: int):
    import torch

    class BatchedMLP(torch.nn.Module):
        """``members`` independent MLPs evaluated with batched matrix products."""

        def __init__(self):
            super().__init__()
            M, w = members, cfg.width
            dims = [d_in] + [w] * cfg.depth

            def uniform(shape, fan_in, fan_out):
                # "torch": torch.nn.Linear's default U(+-1/sqrt(fan_in)); "xavier": Glorot
                # uniform U(+-sqrt(6/(fan_in+fan_out))) for weights and biases, as scikit-learn
                bound = (1.0 / math.sqrt(fan_in) if cfg.init == "torch"
                         else math.sqrt(6.0 / (fan_in + fan_out)))
                return torch.nn.Parameter((torch.rand(shape, generator=generator) * 2 - 1) * bound)

            pairs = list(zip(dims[:-1], dims[1:]))
            self.W = torch.nn.ParameterList(uniform((M, a, b), a, b) for a, b in pairs)
            self.b = torch.nn.ParameterList(uniform((M, 1, b), a, b) for a, b in pairs)
            self.W_out = uniform((M, w, cfg.out_dim), w, cfg.out_dim)
            self.b_out = uniform((M, 1, cfg.out_dim), w, cfg.out_dim)
            if cfg.layernorm:
                self.ln_g = torch.nn.ParameterList(torch.nn.Parameter(torch.ones(M, 1, w))
                                                   for _ in range(cfg.depth))
                self.ln_b = torch.nn.ParameterList(torch.nn.Parameter(torch.zeros(M, 1, w))
                                                   for _ in range(cfg.depth))
            self.act = {"relu": torch.relu, "tanh": torch.tanh,
                        "silu": torch.nn.functional.silu,
                        "gelu": torch.nn.functional.gelu}[cfg.activation]

        def _ln(self, z, layer):
            m = z.mean(-1, keepdim=True)
            v = z.var(-1, keepdim=True, unbiased=False)
            return (z - m) / torch.sqrt(v + LN_EPS) * self.ln_g[layer] + self.ln_b[layer]

        def forward(self, x):  # x: members x batch x d_in
            h = x
            for layer in range(cfg.depth):
                if layer == 0 or not cfg.residual:
                    z = torch.baddbmm(self.b[layer], h, self.W[layer])
                    if cfg.layernorm:
                        z = self._ln(z, layer)
                    h = self.act(z)
                else:
                    z = self._ln(h, layer) if cfg.layernorm else h
                    h = h + self.act(torch.baddbmm(self.b[layer], z, self.W[layer]))
            return torch.baddbmm(self.b_out, h, self.W_out)

        def decay_params(self):
            return list(self.W) + [self.W_out]

        def other_params(self):
            out = list(self.b) + [self.b_out]
            if cfg.layernorm:
                out += list(self.ln_g) + list(self.ln_b)
            return out

    return BatchedMLP()


def _row_loss(out, y, head, train: bool):
    """Per-row loss (members x rows). Early stopping uses the plain NLL for both NLL heads."""
    import torch

    mu = out[..., 0]
    if head == "mse":
        return (mu - y) ** 2
    var = torch.nn.functional.softplus(out[..., 1]) + VAR_FLOOR
    nll = 0.5 * (torch.log(var) + (mu - y) ** 2 / var)
    if head == "beta_nll" and train:
        return nll * var.detach() ** BETA_NLL
    return nll


def _export(net, cfg: NNConfig) -> dict:
    named = dict(net.named_parameters())

    def arr(name):
        return named[name].detach().numpy().astype(np.float32).copy()

    weights = {"W": [arr(f"W.{i}") for i in range(cfg.depth)],
               "b": [arr(f"b.{i}") for i in range(cfg.depth)],
               "W_out": arr("W_out"), "b_out": arr("b_out")}
    if cfg.layernorm:
        weights["ln_g"] = [arr(f"ln_g.{i}") for i in range(cfg.depth)]
        weights["ln_b"] = [arr(f"ln_b.{i}") for i in range(cfg.depth)]
    return weights


def _stack(member_weights: list[dict]) -> dict:
    out = {}
    for k, v in member_weights[0].items():
        out[k] = ([np.concatenate([w[k][i] for w in member_weights]) for i in range(len(v))]
                  if isinstance(v, list) else np.concatenate([w[k] for w in member_weights]))
    return out


def _train_lbfgs(cfg: NNConfig, Xs, ys, folds, seed: int, stop_at: int | None):
    import torch

    t0 = time.perf_counter()
    g = torch.Generator().manual_seed(int(seed))
    X = torch.as_tensor(np.asarray(Xs, np.float64))
    Y = torch.as_tensor(np.asarray(ys, np.float64))
    patience = max(int(cfg.patience_frac * cfg.max_steps), LBFGS_EVAL_EVERY)
    limit = cfg.max_steps if stop_at is None else int(stop_at)
    nets, history, best_steps, best_losses, iters = [], [], [], [], []
    for m in range(cfg.members):
        tr = np.arange(len(Y)) if folds is None else np.where(folds != m)[0]
        va = None if folds is None else np.where(folds == m)[0]
        net = _build_torch(cfg, X.shape[1], g, members=1).double()
        Xtr, Ytr = X[tr][None], Y[tr][None]
        opt = torch.optim.LBFGS(net.parameters(), lr=1.0, max_iter=LBFGS_EVAL_EVERY,
                                history_size=20, line_search_fn="strong_wolfe",
                                tolerance_grad=1e-10, tolerance_change=1e-14)

        def closure():
            opt.zero_grad(set_to_none=True)
            loss = _row_loss(net(Xtr), Ytr, cfg.head, train=True).mean()
            loss = loss + cfg.weight_decay * sum((W**2).sum() for W in net.decay_params())
            loss.backward()
            return loss

        best, best_it, done = float("inf"), 0, 0
        best_state = [p.detach().clone() for p in net.parameters()]
        while done < limit:
            opt.param_groups[0]["max_iter"] = min(LBFGS_EVAL_EVERY, limit - done)
            loss = float(opt.step(closure).detach())
            n_iter = int(opt.state[next(iter(net.parameters()))].get("n_iter", 0))
            stalled, done = n_iter == done, n_iter
            if va is not None:
                with torch.no_grad():
                    v = float(_row_loss(net(X[va][None]), Y[va][None], cfg.head, False).mean())
                if np.isfinite(v) and v < best:
                    best, best_it = v, done
                    best_state = [p.detach().clone() for p in net.parameters()]
                history.append((m, done, loss, v))
                if done - best_it >= patience:
                    break
            else:
                history.append((m, done, loss, math.nan))
            if stalled or not np.isfinite(loss):
                break
        if va is not None:
            with torch.no_grad():
                for p, bp in zip(net.parameters(), best_state):
                    p.copy_(bp)
        nets.append(_export(net, cfg))
        best_steps.append(best_it if va is not None else done)
        best_losses.append(best)
        iters.append(done)
    info = {"steps": int(max(iters)), "best_step": [int(s) for s in best_steps],
            "best_inner_loss": best_losses, "history": np.array(history, float),
            "train_s": time.perf_counter() - t0, "batch_size": 0,
            "eval_every": LBFGS_EVAL_EVERY, "steps_per_epoch": 1}
    return _stack(nets), info


def _train_adam(cfg: NNConfig, Xs, ys, folds, seed: int, stop_at: int | None,
                t_max: int | None):
    import torch

    t0 = time.perf_counter()
    g = torch.Generator().manual_seed(int(seed))
    M = cfg.members
    X = torch.as_tensor(np.asarray(Xs, np.float32))
    Y = torch.as_tensor(np.asarray(ys, np.float32))
    n = len(Y)
    if folds is None:
        train_idx = [torch.arange(n)] * M
    else:
        train_idx = [torch.as_tensor(np.where(folds != m)[0]) for m in range(M)]
        val_mask = torch.as_tensor(np.stack([folds == m for m in range(M)]).astype(np.float32))
        n_val = val_mask.sum(1)
    n_tr = min(len(i) for i in train_idx)
    B = n_tr if cfg.batch_size <= 0 or cfg.batch_size >= n_tr else int(cfg.batch_size)
    steps_per_epoch = n_tr // B
    eval_every = max(steps_per_epoch, 10)
    patience = max(int(cfg.patience_frac * cfg.max_steps), eval_every)
    limit = cfg.max_steps if stop_at is None else int(stop_at)

    net = _build_torch(cfg, X.shape[1], g, members=M)
    opt_cls = torch.optim.AdamW if cfg.optimizer == "adamw" else torch.optim.Adam
    opt = opt_cls([{"params": net.decay_params(), "weight_decay": cfg.weight_decay},
                   {"params": net.other_params(), "weight_decay": 0.0}], lr=cfg.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=t_max or cfg.max_steps,
                                                       eta_min=cfg.lr * cfg.min_lr_frac)
    params = list(net.parameters())
    best_state = [p.detach().clone() for p in params]
    best = torch.full((M,), float("inf"))
    last_improve = torch.zeros(M)
    Xall, Yall = X.expand(M, n, X.shape[1]), Y.expand(M, n)
    history = []
    step, stop = 0, False
    while not stop:
        perms = torch.stack([idx[torch.randperm(len(idx), generator=g)[:n_tr]] for idx in train_idx])
        for k in range(steps_per_epoch):
            ib = perms[:, k * B:(k + 1) * B]
            loss_m = _row_loss(net(X[ib]), Y[ib], cfg.head, train=True).mean(1)
            opt.zero_grad(set_to_none=True)
            torch.nan_to_num(loss_m, nan=0.0, posinf=0.0).sum().backward()
            opt.step()
            sched.step()
            step += 1
            if folds is not None and (step % eval_every == 0 or step >= limit):
                with torch.no_grad():
                    vl = _row_loss(net(Xall), Yall, cfg.head, train=False)
                    vloss = (vl * val_mask).sum(1) / n_val
                    better = torch.isfinite(vloss) & (vloss < best)
                    for p, bp in zip(params, best_state):
                        bp[better] = p.detach()[better]
                    best = torch.where(better, vloss, best)
                    last_improve = torch.where(better, torch.tensor(float(step)), last_improve)
                history.append((step, float(loss_m.detach().mean()), *vloss.tolist()))
                if bool(torch.all(step - last_improve >= patience)):
                    stop = True
            elif folds is None and step % eval_every == 0:
                history.append((step, float(loss_m.detach().mean())))
            if step >= limit:
                stop = True
            if stop:
                break
    if folds is not None:
        with torch.no_grad():
            for p, bp in zip(params, best_state):
                p.copy_(bp)
    info = {"steps": step,
            "best_step": ([int(s) for s in last_improve.tolist()] if folds is not None
                          else [step] * M),
            "best_inner_loss": best.tolist(), "history": np.array(history, float),
            "train_s": time.perf_counter() - t0, "batch_size": B, "eval_every": eval_every,
            "steps_per_epoch": steps_per_epoch}
    return _export(net, cfg), info


def train_ensemble(cfg: NNConfig, Xs: np.ndarray, ys: np.ndarray, folds: np.ndarray | None,
                   seed: int = 0, stop_at: int | None = None, t_max: int | None = None):
    """Train the ensemble on standardised data and return (numpy weights, info).

    ``folds[i]`` is the member that holds row i out for early stopping (phase 1). With
    ``folds=None`` every member trains on all rows for ``stop_at`` steps, without early stopping
    (phase 2); ``t_max`` is then the length of the cosine schedule (Adam/AdamW)."""
    if cfg.optimizer == "lbfgs":
        return _train_lbfgs(cfg, Xs, ys, folds, seed, stop_at)
    return _train_adam(cfg, Xs, ys, folds, seed, stop_at, t_max)


def kfold_assignment(n: int, k: int, seed: int) -> np.ndarray:
    """Fold id of every row: a seeded permutation dealt round-robin (fold sizes differ by <= 1)."""
    folds = np.empty(n, int)
    folds[np.random.default_rng(seed).permutation(n)] = np.arange(n) % k
    return folds


# ----------------------------------------------------------------------------- the surrogate
class NnEnsembleSurrogate:
    """``fit(X, y)`` / ``predict(X, return_std)`` like the other surrogates in ``models``."""

    name = "nn"

    def __init__(self, config: NNConfig | None = None, seed: int = 0, **overrides):
        cfg = config or NNConfig()
        self.config = NNConfig(**{**cfg.to_dict(), **overrides}) if overrides else cfg
        self.seed = int(seed)

    def fit(self, X, y):
        cfg = self.config
        X, y = np.asarray(X, float), np.asarray(y, float)
        if cfg.log_target and np.any(y <= 0):
            raise ValueError("log target needs y > 0")
        t = np.log(y) if cfg.log_target else y
        self.x_mean, self.x_std = X.mean(0), X.std(0)
        self.x_std = np.where(self.x_std > 0, self.x_std, 1.0)
        self.t_mean, self.t_std = float(t.mean()), float(t.std() or 1.0)
        Xs = (X - self.x_mean) / self.x_std
        ts = (t - self.t_mean) / self.t_std
        n = len(y)
        self.folds = kfold_assignment(n, cfg.members, self.seed)
        weights, info = train_ensemble(cfg, Xs, ts, self.folds, self.seed)
        out = forward_numpy(weights, cfg, Xs)
        oof = out[self.folds, np.arange(n), 0]  # each row by the member that held it out
        self.oof_mse = float(np.mean((oof - ts) ** 2))  # standardised units
        self.history = info.pop("history")
        self.train_info = {"phase1": info}
        if cfg.refit_full:
            # the phase-1 length in epochs (median over members), on all rows
            epochs = float(np.median(info["best_step"])) / info["steps_per_epoch"]
            n_tr = n - int(np.ceil(n / cfg.members))
            spe_full = (1 if cfg.optimizer == "lbfgs" or info["batch_size"] >= n_tr
                        else n // info["batch_size"])
            scale = spe_full / info["steps_per_epoch"]
            stop_at = max(int(np.ceil(epochs * spe_full)), 1)
            t_max = int(np.ceil(cfg.max_steps * scale))
            weights, info2 = train_ensemble(cfg, Xs, ts, None, self.seed + 7919, stop_at, t_max)
            self.history_refit = info2.pop("history")
            self.train_info["phase2"] = info2
        self.weights = weights
        return self

    @property
    def n_params(self) -> int:
        return self.config.n_params(len(self.x_mean))

    def member_outputs(self, X):
        """Member means and variances (members x n), standardised target units (var 0 for mse)."""
        Xs = ((np.atleast_2d(np.asarray(X, float)) - self.x_mean) / self.x_std).astype(np.float32)
        out = forward_numpy(self.weights, self.config, Xs).astype(float)
        mu = out[..., 0]
        if self.config.head == "mse":
            return mu, np.zeros_like(mu)
        return mu, np.logaddexp(0.0, out[..., 1]) + VAR_FLOOR

    def predict(self, X, return_std=False):
        mu_m, var_m = self.member_outputs(X)
        mu = mu_m.mean(0)
        mean_t = mu * self.t_std + self.t_mean
        if not return_std:
            return np.exp(mean_t) if self.config.log_target else mean_t
        if self.config.head == "mse":
            var = mu_m.var(0) + self.oof_mse
        else:
            var = np.maximum((var_m + mu_m**2).mean(0) - mu**2, 0.0)
        sd_t = np.sqrt(var) * self.t_std
        if self.config.log_target:
            med = np.exp(mean_t)
            return med, med * sd_t
        return mean_t, sd_t
