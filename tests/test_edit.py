"""Heretic-style editing: norm-preserving and per-layer ablation, layer kernels, projected and interpolated
directions, winsorized means, and the ARA-style low-rank fit (jaxprobe.edit)."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxprobe import directions, edit, steer

K = jax.random.key(7)


def _r(i, shape):
    return jax.random.normal(jax.random.fold_in(K, i), shape)


# ---------------------------------------------------------------- orthogonalize: preserve_norm, per-layer
def test_preserve_norm_keeps_each_coordinates_norm_and_shrinks_u():
    W, u = _r(0, (32, 16)), _r(1, (16,))
    e = steer.orthogonalize(W, u, preserve_norm=True)
    np.testing.assert_allclose(jnp.linalg.norm(e, axis=0), jnp.linalg.norm(W, axis=0), rtol=1e-5)
    assert jnp.linalg.norm(e @ steer.unit(u)) < 0.6 * jnp.linalg.norm(W @ steer.unit(u))
    # PyTorch layout (d, in), stream axis 0: the same edit, transposed
    e2 = steer.orthogonalize(W.T, u, axis=0, preserve_norm=True)
    np.testing.assert_allclose(e2.T, e, rtol=1e-5, atol=1e-6)


def test_preserve_norm_leaves_biases_alone_except_projection():
    b, u = _r(2, (16,)), _r(3, (16,))
    np.testing.assert_allclose(steer.orthogonalize(b, u, preserve_norm=True), steer.orthogonalize(b, u), atol=1e-6)


def test_per_layer_alpha_and_direction():
    W, U = _r(4, (3, 10, 8)), _r(5, (3, 8))
    e = steer.orthogonalize(W, U, alpha=jnp.array([1.0, 0.0, 2.0]))
    assert float(jnp.abs(e[0] @ steer.unit(U[0])).max()) < 1e-5            # removed
    np.testing.assert_allclose(e[1], W[1])                                  # untouched
    np.testing.assert_allclose(e[2] @ steer.unit(U[2]), -(W[2] @ steer.unit(U[2])), rtol=1e-4, atol=1e-5)  # reflected
    one = steer.orthogonalize(W, U[0])                                      # a single u still broadcasts
    np.testing.assert_allclose(one[1], steer.orthogonalize(W[1], U[0]), atol=1e-6)


def test_layer_kernel():
    k = np.asarray(steer.layer_kernel(10, peak=5.0, width=2.0, max_weight=1.0, min_weight=0.5))
    np.testing.assert_allclose(k, [0, 0, 0, 0.5, 0.75, 1.0, 0.75, 0.5, 0, 0], atol=1e-6)
    assert np.asarray(steer.layer_kernel(4, 1.5, 0.25)).sum() == 0          # no layer within 0.25 of 1.5
    np.testing.assert_allclose(steer.layer_kernel(3, 1.0, 1.0, 2.0, 2.0), [2, 2, 2])


# ---------------------------------------------------------------- directions
def test_projected_candidates_are_orthogonal_to_the_harmless_mean():
    pos = directions.Stats(_r(6, (4, 8)) * 3 + 1.0, 3.0)
    neg = directions.Stats(_r(7, (4, 8)) * 3 + 1.0, 3.0)
    c = directions.candidates(pos, neg, projected=True)
    np.testing.assert_allclose(jnp.sum(c * neg.mean, -1), 0.0, atol=1e-4)
    raw = directions.candidates(pos, neg)
    np.testing.assert_allclose(directions.orthogonal_to(raw, neg.mean), c, atol=1e-6)


def test_interpolate():
    D = jnp.eye(4)
    np.testing.assert_allclose(directions.interpolate(D, 2.0), D[2])
    np.testing.assert_allclose(directions.interpolate(D, 1.5), (D[1] + D[2]) / jnp.sqrt(2.0), atol=1e-6)
    np.testing.assert_allclose(directions.interpolate(D, 3.0), D[3], atol=1e-6)      # the last layer is reachable


def test_winsorize():
    x = jnp.array([[1.0, -2.0, 3.0, 100.0], [0.5, 0.5, 0.5, 0.5]])
    y = np.asarray(directions.winsorize(0.75)(x))
    c = float(np.quantile(np.abs([1.0, -2.0, 3.0, 100.0]), 0.75))
    np.testing.assert_allclose(y[0], np.clip([1.0, -2.0, 3.0, 100.0], -c, c), rtol=1e-6)
    np.testing.assert_allclose(y[1], 0.5)
    np.testing.assert_allclose(directions.winsorize(1.0)(x), x)


def test_abliterate_per_layer_and_preserve_norm():
    P = {"embed": _r(8, (20, 8)), "layers": {"w2": _r(9, (3, 12, 8))}}
    u = _r(10, (8,))
    k = jnp.array([0.0, 1.0, 0.5])
    e = directions.abliterate(P, u, writers={"layers.w2": -1}, alpha=k)
    np.testing.assert_allclose(e["layers"]["w2"][0], P["layers"]["w2"][0])
    assert float(jnp.abs(e["layers"]["w2"][1] @ steer.unit(u)).max()) < 1e-5
    np.testing.assert_allclose(e["embed"], P["embed"])                       # not a listed writer
    m = directions.abliterate(P, u, writers={"layers.w2": -1}, preserve_norm=True)
    np.testing.assert_allclose(jnp.linalg.norm(m["layers"]["w2"], axis=1), jnp.linalg.norm(P["layers"]["w2"], axis=1),
                               rtol=1e-5)


def test_hf_edit_per_layer_alpha_by_writer():
    u = np.asarray(_r(11, (8,)))
    k = np.array([0.0, 1.0])
    ed, _ = directions.hf_edit(u, alpha=1.0, alpha_by_writer={"*o_proj.weight": k})
    o0 = np.asarray(_r(12, (8, 6)), np.float32)                               # PyTorch (out = d, in)
    assert ed("model.layers.0.self_attn.o_proj.weight", o0) is o0             # strength 0: unchanged
    o1 = ed("model.layers.1.self_attn.o_proj.weight", o0)
    np.testing.assert_allclose(u / np.linalg.norm(u) @ o1, 0.0, atol=1e-5)
    d1 = ed("model.layers.0.mlp.down_proj.weight", o0)                        # falls back to alpha = 1
    np.testing.assert_allclose(u / np.linalg.norm(u) @ d1, 0.0, atol=1e-5)
    edn, _ = directions.hf_edit(u, preserve_norm=True)
    on = edn("model.layers.0.self_attn.o_proj.weight", o0)
    np.testing.assert_allclose(np.linalg.norm(on, axis=1), np.linalg.norm(o0, axis=1), rtol=1e-5)
    with pytest.raises(ValueError):
        directions.hf_edit(u, alpha=k)[0]("model.embed_tokens.weight", np.ones((5, 8), np.float32))


# ---------------------------------------------------------------- edit: ARA-style low-rank fit
def test_knn_mean_distance():
    a = jnp.array([[0.0, 0.0]])
    b = jnp.array([[3.0, 4.0], [1.0, 0.0], [0.0, 2.0]])
    np.testing.assert_allclose(edit.knn_mean_distance(a, b, 1), [1.0], rtol=1e-5)
    np.testing.assert_allclose(edit.knn_mean_distance(a, b, 2), [1.5], rtol=1e-5)


def test_apply_lowrank_preserves_column_norms():
    W, A, B = _r(13, (10, 6)), _r(14, (10, 2)), _r(15, (2, 6))
    np.testing.assert_allclose(edit.apply_lowrank(W, A, B), W + A @ B, rtol=1e-6)
    e = edit.apply_lowrank(W, A, B, preserve_norm=True)
    np.testing.assert_allclose(jnp.linalg.norm(e, axis=0), jnp.linalg.norm(W, axis=0), rtol=1e-5)


@pytest.mark.parametrize("preserve_norm", [False, True])
def test_fit_lowrank_steers_bad_and_keeps_good(preserve_norm):
    """Good and bad inputs differ along one input direction. After the fit, bad outputs should sit inside the cloud
    of good outputs (closer to their nearest good ones than good outputs are to each other) while good outputs
    barely move."""
    d_in, d = 24, 16
    W = _r(16, (d_in, d)) / jnp.sqrt(d_in)
    base = _r(17, (64, d_in))
    flag = jnp.zeros(d_in).at[0].set(10.0)
    x_good, x_bad = base[:32], base[32:] + flag
    y_good, y_bad = x_good @ W, x_bad @ W
    A, B, W2, losses = edit.fit_lowrank(W, x_good, y_good, x_bad, y_bad, rank=4, steer_weight=0.1, overcorrect=0.3,
                                        k=3, preserve_norm=preserve_norm, steps=60, key=jax.random.key(1))
    assert losses[-1] < losses[0]
    pair = jnp.sqrt(jnp.maximum(((y_good[:, None] - y_good[None]) ** 2).sum(-1), 1e-12))
    within = float((-jax.lax.top_k(-pair, 4)[0][:, 1:]).mean())               # k=3 nearest, not counting itself
    before = float(edit.knn_mean_distance(y_bad, y_good, 3).mean())
    after = float(edit.knn_mean_distance(x_bad @ W2, y_good, 3).mean())
    assert before > 1.5 * within and after < within
    drift = float(jnp.mean((x_good @ W2 - y_good) ** 2)) / float(jnp.mean(y_good ** 2))
    assert drift < 0.1
    assert A.shape == (d_in, 4) and B.shape == (4, d)
    if preserve_norm:
        np.testing.assert_allclose(jnp.linalg.norm(W2, axis=0), jnp.linalg.norm(W, axis=0), rtol=1e-5)
