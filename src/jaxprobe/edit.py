"""Fit a low-rank weight edit to a layer's inputs and outputs: steer one set of prompts, preserve another.

Arbitrary-Rank Ablation (ARA) is Heretic's default modifier (P. E. Weidmann 2026; github.com/p-e-w/heretic,
pull request 211). Where abliteration removes one direction from every write, ARA learns, for each matrix that
writes to the residual stream, a rank-r update ΔW = A B from that matrix's own inputs and outputs on two prompt
sets. No gradient ever flows through the rest of the model: one capture pass, then a small optimization per
matrix. This is a JAX implementation of the objective described there (written from the description and the
published math, not copied):

    keep:  the outputs on "good" prompts should not move:     mean ‖y'_good − y_good‖²
    pull:  each "bad" output should land near good outputs:   mean distance to its k nearest y_good
    push:  ... and away from where bad outputs were:          − overcorrect · mean distance to its k nearest y_bad
    loss = keep_weight · keep + steer_weight · (pull + push)

    W = layer.wo                                       # (d_in, d) in JAX layout: y = x @ W
    _, io = jaxprobe.run(model, params, toks, capture={"layers.attn_z": ..., "layers.attn_out": ...})
    A, B, W_new, losses = edit.fit_lowrank(W, x_good, y_good, x_bad, y_bad, rank=50, key=jax.random.key(0))

The y's are the matrix's outputs *without* bias (pass bias= to fit against biased outputs). preserve_norm keeps
each output coordinate's weight norm, as in `steer.orthogonalize(preserve_norm=True)`; its rescaling is part of
the objective. Needs optax (`pip install jaxprobe[edit]`).
"""
from __future__ import annotations

import jax
import jax.numpy as jnp


def knn_mean_distance(a, b, k: int):
    """For each row of a (N, d): the mean Euclidean distance to its k nearest rows of b (M, d). Returns (N,)."""
    a, b = a.astype(jnp.float32), b.astype(jnp.float32)
    d2 = jnp.sum(a * a, -1)[:, None] + jnp.sum(b * b, -1)[None, :] - 2 * a @ b.T
    d = jnp.sqrt(jnp.maximum(d2, 1e-12))
    return -jax.lax.top_k(-d, k)[0].mean(-1)


def ara_loss(y_good, y_bad, new_good, new_bad, *, keep_weight=1.0, steer_weight=0.1, overcorrect=0.5, k: int = 5):
    """The ARA objective (see the module docstring)."""
    keep = jnp.mean((new_good - y_good) ** 2)
    pull = knn_mean_distance(new_bad, y_good, k).mean()
    push = -overcorrect * knn_mean_distance(new_bad, y_bad, k).mean()
    return keep_weight * keep + steer_weight * (pull + push)


def apply_lowrank(W, A, B, preserve_norm: bool = False):
    """W + A B (W: (d_in, d), A: (d_in, r), B: (r, d)), optionally rescaled so every output coordinate keeps the
    norm of its column of W."""
    Wf = jnp.asarray(W, jnp.float32)
    out = Wf + A @ B
    if preserve_norm:
        out = out * (jnp.linalg.norm(Wf, axis=0) / jnp.maximum(jnp.linalg.norm(out, axis=0), 1e-12))
    return out.astype(jnp.asarray(W).dtype)


def fit_lowrank(W, x_good, y_good, x_bad, y_bad, *, rank: int = 50, keep_weight: float = 1.0,
                steer_weight: float = 0.1, overcorrect: float = 0.5, k: int = 5, preserve_norm: bool = True,
                bias=None, steps: int = 100, key=None):
    """Fit A (d_in, r), B (r, d) so x @ (W + A B) steers bad prompts' outputs and keeps good ones.

    x_*: the matrix's inputs, one row per prompt (N, d_in); y_*: its original outputs (N, d) (y = x @ W [+ bias]).
    k is capped at the number of good / bad rows. B starts at zero (the edit starts as the identity) and A at a
    seeded Kaiming-uniform draw, as PEFT initializes LoRA. steps L-BFGS iterations (optax.lbfgs with its zoom line
    search; Heretic runs 5 × 20). Returns (A, B, W_edited, losses) with W_edited = apply_lowrank(W, A, B,
    preserve_norm) and losses the objective after each step."""
    try:
        import optax
    except ImportError as e:  # pragma: no cover
        raise ImportError("jaxprobe.edit needs optax: pip install jaxprobe[edit]") from e
    Wf = jnp.asarray(W, jnp.float32)
    xg, yg, xb, yb = (jnp.asarray(a, jnp.float32) for a in (x_good, y_good, x_bad, y_bad))
    k = int(min(k, xg.shape[0], xb.shape[0]))
    d_in, d = Wf.shape
    key = jax.random.key(0) if key is None else key
    bound = 1.0 / jnp.sqrt(d_in)                                        # kaiming_uniform(a=√5) on (r, d_in)
    A0 = jax.random.uniform(key, (d_in, rank), jnp.float32, -bound, bound)
    B0 = jnp.zeros((rank, d), jnp.float32)
    base_g, base_b = xg @ Wf, xb @ Wf
    col = jnp.linalg.norm(Wf, axis=0)
    bvec = 0.0 if bias is None else jnp.asarray(bias, jnp.float32)

    def objective(p):
        A, B = p
        ng = base_g + (xg @ A) @ B
        nb = base_b + (xb @ A) @ B
        if preserve_norm:
            s = col / jnp.maximum(jnp.linalg.norm(Wf + A @ B, axis=0), 1e-12)
            ng, nb = ng * s, nb * s
        return ara_loss(yg, yb, ng + bvec, nb + bvec, keep_weight=keep_weight, steer_weight=steer_weight,
                        overcorrect=overcorrect, k=k)

    opt = optax.lbfgs()
    value_and_grad = optax.value_and_grad_from_state(objective)

    @jax.jit
    def step(p, state):
        v, g = value_and_grad(p, state=state)
        u, state = opt.update(g, state, p, value=v, grad=g, value_fn=objective)
        return optax.apply_updates(p, u), state, v

    p = (A0, B0)
    state = opt.init(p)
    losses = []
    for _ in range(steps):
        p, state, v = step(p, state)
        losses.append(float(v))
    A, B = p
    return A, B, apply_lowrank(W, A, B, preserve_norm), losses
