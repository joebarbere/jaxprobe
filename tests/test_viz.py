"""viz.structure: an architecture read from the jaxpr, grouped by jaxprobe's names."""
import json
import math

import jax
import jax.numpy as jnp
import numpy as np

import jaxprobe as jp
from jaxprobe import viz

D, H, L, V, T = 16, 2, 3, 40, 8


def _params(mlp="gelu", key=0):
    ks = jax.random.split(jax.random.key(key), 6)
    n = lambda k, s: jax.random.normal(k, s) * 0.02
    up = 2 * 4 * D if mlp == "swiglu" else 4 * D
    return {"wte": n(ks[0], (V, D)), "ln_f": jnp.ones(D),
            "layers": {"ln1": jnp.ones((L, D)), "qkv": n(ks[1], (L, D, 3 * D)), "o": n(ks[2], (L, D, D)),
                       "ln2": jnp.ones((L, D)), "up": n(ks[3], (L, D, up)), "down": n(ks[4], (L, 4 * D, D))}}


def _rms(x, g):
    return x * jax.lax.rsqrt((x * x).mean(-1, keepdims=True) + 1e-6) * g


def _rope(x):
    t = jnp.arange(x.shape[0])[:, None] / 10000 ** (jnp.arange(x.shape[-1] // 2) / (x.shape[-1] // 2))
    c, s = jnp.cos(t)[:, None], jnp.sin(t)[:, None]
    a, b = jnp.split(x, 2, -1)
    return jnp.concatenate([a * c - b * s, a * s + b * c], -1)


def _model(mlp="gelu", rope=False, scope_loop=False):
    def block(x, lp):
        q, k, v = jnp.split(_rms(x, lp["ln1"]) @ lp["qkv"], 3, -1)
        sh = lambda a: a.reshape(T, H, D // H)
        q, k = (_rope(sh(q)), _rope(sh(k))) if rope else (sh(q), sh(k))
        s = jnp.einsum("qhd,khd->hqk", q, k) / math.sqrt(D // H)
        p = jp.tap("attn", jax.nn.softmax(jnp.where(jnp.tril(jnp.ones((T, T), bool)), s, -1e9), -1))
        x = x + jp.tap("attn_out", jnp.einsum("hqk,khd->qhd", p, sh(v)).reshape(T, D) @ lp["o"])
        h = _rms(x, lp["ln2"]) @ lp["up"]
        if mlp == "gelu":
            h = jax.nn.gelu(h)
        elif mlp == "relu2":
            h = jnp.square(jax.nn.relu(h))
        else:
            g, u = jnp.split(h, 2, -1)
            h = jax.nn.silu(g) * u
        return jp.tap("resid", x + jp.tap("mlp_out", h @ lp["down"])), None

    def model(p, t):
        x = jp.tap("embed", p["wte"][t])
        if scope_loop:
            for i in range(L):
                with jp.scope(f"layer{i}"):
                    x, _ = block(x, jax.tree.map(lambda a, i=i: a[i], p["layers"]))
        else:
            x, _ = jp.scan(block, x, p["layers"])
        return _rms(x, p["ln_f"]) @ p["wte"].T
    return model


def _labels(st, **want):
    return [n["label"] for n in st["nodes"] if all(n.get(k) == v for k, v in want.items())]


def _edge(st, a, b):
    lab = {n["id"]: n["label"] for n in st["nodes"]}
    return [e for e in st["edges"] if lab[e["src"]] == a and lab[e["dst"]] == b]


def test_named_scope_only_inside_run():
    m, p, t = _model(), _params(), jnp.arange(T)
    names = lambda j: {str(e.source_info.name_stack) for e in j.jaxpr.eqns}
    assert names(jax.make_jaxpr(m)(p, t)) == {""}                 # outside run: plain lax.scan, no names
    traced = jax.make_jaxpr(lambda p, t: jp.run(m, p, t, capture=True))(p, t)
    scan = next(e for e in traced.jaxpr.eqns if e.primitive.name == "scan")
    assert any("layers" in str(e.source_info.name_stack) for e in scan.params["jaxpr"].eqns)
    np.testing.assert_array_equal(jp.run(m, p, t)[0], m(p, t))   # same numbers either way


def test_structure_of_a_pre_norm_transformer():
    p = _params()
    st = viz.structure(_model(), p, jnp.arange(T), name="toy")
    assert _labels(st, kind="matmul") == ["qkv", "o", "up", "down", "wte"]
    assert _labels(st, kind="lookup") == ["wte"] and _labels(st, kind="scale") == ["ln1", "ln2", "ln_f"]
    assert _labels(st, kind="mix") == ["scores q·k", "mix values ·v"]
    assert len(_labels(st, kind="merge")) == 2                    # attention and MLP residuals, nothing else
    layer = [n for n in st["nodes"] if n["path"] == "layers"]
    assert layer and all(n["repeat"] == L for n in layer)
    assert {"path": "layers", "repeat": L} in st["groups"]
    assert st["totals"]["params"] == sum(x.size for x in jax.tree.leaves(p))
    per_layer = 2 * T * (D * 3 * D + D * D + D * 4 * D + 4 * D * D) + 2 * 2 * H * T * T * (D // H)
    assert st["totals"]["flops"] == L * per_layer + 2 * T * D * V
    by = {n["label"]: n for n in st["nodes"]}
    assert by["qkv"]["weight"] == "layers.qkv" and by["qkv"]["weight_params"] == D * 3 * D
    assert "layers.attn_out" in by["o"]["taps"] and "layers.mlp_out" in by["down"]["taps"]
    assert "embed" in next(n for n in st["nodes"] if n["kind"] == "lookup")["taps"]   # not the tied unembedding
    assert _edge(st, "scores q·k", "attn")[0]["label"] == "softmax"
    assert _edge(st, "up", "down")[0]["label"] == "gelu"
    assert _edge(st, "wte", "ln1")[0]["label"] == "norm"
    assert _edge(st, "wte", "+"), "the residual skip from the embedding to the first merge"
    assert st["taps"] == ["embed", "layers.attn", "layers.attn_out", "layers.mlp_out", "layers.resid"]


def test_abstract_inputs_give_the_same_structure():
    p = _params()
    a = viz.structure(_model(), p, jnp.arange(T))
    s = viz.structure(_model(), jax.tree.map(lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype), p),
                      jax.ShapeDtypeStruct((T,), jnp.int32))
    assert a == s


def test_activation_functions_and_rotary():
    st = viz.structure(_model("relu2", rope=True), _params(), jnp.arange(T))
    assert _edge(st, "up", "down")[0]["label"] == "relu²"
    assert all("rotary" in e["label"] for e in _edge(st, "qkv", "scores q·k"))
    st = viz.structure(_model("swiglu"), _params("swiglu"), jnp.arange(T))
    assert "SiLU" in _edge(st, "up", "down")[0]["label"]


def test_a_loss_is_not_a_residual_merge():
    m = _model()

    def loss(p, b):
        lg = m(p, b[:-1])
        return (jax.nn.logsumexp(lg, -1) - jnp.take_along_axis(lg, b[1:, None], -1)[:, 0]).mean()
    st = viz.structure(loss, _params(), jnp.arange(T + 1))
    assert len(_labels(st, kind="merge")) == 2
    assert any(e["label"] == "log-sum-exp" for e in st["edges"])


def test_scope_loop_groups_each_layer():
    st = viz.structure(_model(scope_loop=True), _params(), jnp.arange(T))
    assert [g["path"] for g in st["groups"]] == [f"layer{i}" for i in range(L)]
    assert all(n["repeat"] == 1 for n in st["nodes"])
    assert len(_labels(st, kind="merge")) == 2 * L
    assert st["taps"][:3] == ["embed", "layer0.attn", "layer0.attn_out"]


def test_summary_and_html(tmp_path):
    st = viz.structure(_model(), _params(), jnp.arange(T), name="toy </script>")
    txt = viz.summary(st)
    assert txt.startswith("toy </script>:") and "scores q·k" in txt
    out = viz.to_html(tmp_path / "m.html", st)
    page = out.read_text()
    assert page.count("</script>") == 1 and "&lt;/script&gt;" in page   # data can't close the script tag
    blob = page[page.index("const S=") + 8: page.index(";\nconst $=")]
    assert json.loads(blob.replace("<\\/", "</"))["totals"] == st["totals"]
