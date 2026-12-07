"""Merging fine-tuned models that share a base, one tensor at a time.

A fine-tune θ_t of a base θ₀ defines a **task vector** τ_t = θ_t − θ₀ (Ilharco et al.
2023). Every method here returns θ₀ + (some combination of the τ_t).

- **Task arithmetic:** θ₀ + λ Σ_t τ_t.
- **TIES** (Yadav et al. 2023), in three steps:
  1. *trim* each τ_t to its top-k fraction by magnitude, since most of a fine-tune's
     update is small noise;
  2. *elect* one sign per parameter, the sign of Σ_t trimmed τ_t (the sign with more
     total mass);
  3. *disjoint mean*: average only the task values that agree with that sign.
  This removes the interference where task A's +0.3 and task B's −0.3 cancel to
  nothing.
- **DARE** (Yu et al. 2024): drop each delta entry with probability p, and rescale the
  survivors by 1/(1 − p). The result equals τ in expectation, and it is sparse enough
  that deltas from different tasks rarely collide. It is a pre-processing step for
  task arithmetic or TIES.
- **SLERP**: spherical interpolation of two *models* (not deltas), flattened per
  tensor. Linear averaging shrinks the norm when the two directions differ; SLERP
  follows the arc and keeps it.
"""

from __future__ import annotations

import math

import torch


def task_vector(base: torch.Tensor, ft: torch.Tensor) -> torch.Tensor:
    return ft.float() - base.float()


def task_arithmetic(base, taus, lam=1.0):
    return base.float() + lam * torch.stack(taus).sum(0)


def trim(tau, k):
    """Keep the top-k fraction of entries by magnitude (per tensor), zero the rest."""
    if k >= 1:
        return tau.clone()
    n = int(round(k * tau.numel()))
    if n == 0:
        return torch.zeros_like(tau)
    thr = tau.abs().flatten().kthvalue(tau.numel() - n + 1).values
    return torch.where(tau.abs() >= thr, tau, torch.zeros_like(tau))


def ties(base, taus, k=0.2, lam=1.0):
    T = torch.stack([trim(t, k) for t in taus])
    sign = torch.sign(T.sum(0))
    agree = (torch.sign(T) == sign) & (T != 0)
    num = (T * agree).sum(0)
    cnt = agree.sum(0).clamp(min=1)
    return base.float() + lam * num / cnt


def dare(tau, p=0.9, generator=None):
    if p <= 0:
        return tau.clone()
    keep = torch.rand(tau.shape, generator=generator, device=tau.device) >= p
    return tau * keep / (1 - p)


def slerp(a, b, t, eps=1e-6):
    """Spherical interpolation between two tensors; linear when nearly parallel."""
    a32, b32 = a.float().flatten(), b.float().flatten()
    na, nb = a32.norm(), b32.norm()
    if na < eps or nb < eps:
        return ((1 - t) * a.float() + t * b.float()).reshape(a.shape)
    cos = torch.clamp((a32 / na) @ (b32 / nb), -1.0, 1.0)
    omega = torch.arccos(cos)
    if omega < 1e-4:
        out = (1 - t) * a32 + t * b32
    else:
        so = torch.sin(omega)
        out = (torch.sin((1 - t) * omega) / so) * a32 + (torch.sin(t * omega) / so) * b32
    return out.reshape(a.shape)


def merge_state_dicts(base_sd, ft_sds, method, *, lam=1.0, k=0.2, p=0.9, t=0.5, seed=0,
                      skip=lambda name: False):  # fmt: skip
    """Merge every floating-point tensor; tensors named by ``skip`` come from the base."""
    g = torch.Generator().manual_seed(seed)
    out = {}
    for name, w0 in base_sd.items():
        if not torch.is_floating_point(w0) or skip(name):
            out[name] = w0.clone()
            continue
        fts = [sd[name] for sd in ft_sds]
        if method == "slerp":
            if len(fts) != 2:
                raise ValueError("slerp merges exactly two models")
            m = slerp(fts[0], fts[1], t)
        else:
            taus = [task_vector(w0, f) for f in fts]
            if method.startswith("dare"):
                taus = [dare(x, p, g) for x in taus]
            if method in ("ta", "dare_ta"):
                m = task_arithmetic(w0, taus, lam)
            elif method in ("ties", "dare_ties"):
                m = ties(w0, taus, 1.0 if method == "dare_ties" else k, lam)
            elif method == "average":
                m = torch.stack([f.float() for f in fts]).mean(0)
            else:
                raise ValueError(method)
        out[name] = m.to(w0.dtype)
    return out


def interference(taus):
    """Fraction of parameters where both tasks move by a non-negligible amount, and the
    fraction of those whose signs disagree (two tasks)."""
    a, b = taus
    thr_a, thr_b = a.abs().median(), b.abs().median()
    both = (a.abs() > thr_a) & (b.abs() > thr_b)
    conflict = both & (torch.sign(a) != torch.sign(b))
    n = both.sum()
    return float(both.float().mean()), float(conflict.sum() / n) if n else math.nan
