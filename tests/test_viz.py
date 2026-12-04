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


def _model(mlp="gelu", rope=False, scope_loop=False, attn_tap=True):
    def block(x, lp):
        q, k, v = jnp.split(_rms(x, lp["ln1"]) @ lp["qkv"], 3, -1)
        sh = lambda a: a.reshape(T, H, D // H)
        q, k = (_rope(sh(q)), _rope(sh(k))) if rope else (sh(q), sh(k))
        s = jnp.einsum("qhd,khd->hqk", q, k) / math.sqrt(D // H)
        p = jax.nn.softmax(jnp.where(jnp.tril(jnp.ones((T, T), bool)), s, -1e9), -1)
        p = jp.tap("attn", p) if attn_tap else p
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


def test_a_python_loop_of_layers_collapses_like_a_scan():
    p, t = _params(), jnp.arange(T)
    loop = viz.structure(_model(scope_loop=True), p, t)
    scan = viz.structure(_model(), p, t)
    assert [g["path"] for g in loop["groups"]] == ["layer0–2"] and loop["groups"][0]["repeat"] == L
    key = lambda st: [(n["kind"], n["label"], n["repeat"], n["out_shape"]) for n in st["nodes"]]
    assert key(loop) == key(scan)
    assert [(e["src"], e["dst"], e["label"]) for e in loop["edges"]] == [(e["src"], e["dst"], e["label"])
                                                                       for e in scan["edges"]]
    assert {k: loop["totals"][k] for k in ("params", "flops", "anchors")} == \
        {k: scan["totals"][k] for k in ("params", "flops", "anchors")}   # "ops" differs: the loop is unrolled
    qkv = next(n for n in loop["nodes"] if n["label"] == "qkv")
    assert len(qkv["ops"]) == L and len(set(qkv["ops"])) == L       # one jaxpr op per layer, in order
    assert "layer#.attn_out" in next(n for n in loop["nodes"] if n["label"] == "o")["taps"]
    flat = viz.structure(_model(scope_loop=True), p, t, collapse=False)
    assert [g["path"] for g in flat["groups"]] == [f"layer{i}" for i in range(L)]
    assert len(_labels(flat, kind="merge")) == 2 * L


def test_linear_attention_and_routing_ops():
    def model(p, t):
        x = p["wte"][t]
        q, k, v = (jax.nn.elu(x @ p[n]) + 1 for n in ("wq", "wk", "wv"))
        a = jnp.tril(q @ k.T) @ v                                      # causal linear attention: no softmax
        gate = x @ p["router"]
        _, top = jax.lax.top_k(gate, 1)                                # a one-expert router
        y = jnp.take_along_axis(jnp.stack([a @ p["e0"], a @ p["e1"]], 1), top[:, :, None], 1)[:, 0]
        return x + y
    k = jax.random.split(jax.random.key(0), 6)
    p = {"wte": jax.random.normal(k[0], (V, D)), "router": jax.random.normal(k[1], (D, 2)),
         **{n: jax.random.normal(k[i + 2], (D, D)) for i, n in enumerate(("wq", "wk", "wv"))},
         "e0": jnp.eye(D), "e1": jnp.eye(D)}
    st = viz.structure(model, p, jnp.arange(T))
    assert _labels(st, kind="mix") == ["scores q·k", "mix values ·v"]
    assert _labels(st, kind="op") == ["top k"]
    assert _edge(st, "router", "top k")


def test_summary_and_html(tmp_path):
    st = viz.structure(_model(), _params(), jnp.arange(T), name="toy </script>")
    txt = viz.summary(st)
    assert txt.startswith("toy </script>:") and "scores q·k" in txt
    out = viz.to_html(tmp_path / "m.html", st)
    page = out.read_text()
    assert page.count("</script>") == 1 and "&lt;/script&gt;" in page   # data can't close the script tag
    assert ":root{color-scheme:dark;" in page and ":root.light{" in page and 'id="theme"' in page  # dark default
    blob = page[page.index("const S=") + 8: page.index(";\nconst $=")]
    assert json.loads(blob.replace("<\\/", "</"))["totals"] == st["totals"]


# ---------------------------------------------------------------- record
def _u8(s, shape):
    import base64
    return np.frombuffer(base64.b64decode(s), np.uint8).reshape(shape) / 255


def test_the_interpreter_computes_the_model():
    m, p, t = _model(), _params(), jnp.arange(T)
    _, closed, flat, _ = viz._analyse(m, (p, t), 0, "m", True, {})
    seen = []
    out = viz._eval(closed.jaxpr, closed.consts, jax.tree.leaves((p, t)), flat,
                    lambda i, lin, ins, outs: seen.append((i, lin)))
    np.testing.assert_allclose(out[0], m(p, t), rtol=1e-5, atol=1e-6)
    layer_ops = [i for i, op in enumerate(flat.ops) if op["repeat"] == L]
    assert {lin for i, lin in seen if i in layer_ops} == set(range(L))   # each layer's ops, once per layer


def test_record_matches_the_models_own_activations():
    m, p, t = _model(), _params(), jnp.arange(T)
    st = viz.record(m, p, t, decode=lambda i: f"<{i}>")
    a, nodes = st["activity"], {n["id"]: n for n in st["nodes"]}
    _, caps = jp.run(m, p, t, capture=True)
    by_tap = {tp: nid for nid, n in nodes.items() for tp in n["taps"]}

    e = a["nodes"][by_tap["layers.resid"]]
    rms = np.sqrt((np.asarray(caps["layers.resid"]) ** 2).mean(-1))                  # (L, T)
    np.testing.assert_allclose(_u8(e["act"], (L, T)) * e["max"], rms, atol=e["max"] / 255)
    e = a["nodes"][by_tap["layers.attn"]]
    assert e["attn_shape"] == [L, H, T, T]
    np.testing.assert_allclose(_u8(e["attn"], (L, H, T, T)), np.asarray(caps["layers.attn"]), atol=1 / 255)
    down = next(nid for nid, n in nodes.items() if n["label"] == "down")
    np.testing.assert_allclose(a["nodes"][down]["active"], [0.5] * L, atol=0.1)      # gelu input: about half > 0
    merge = next(nid for nid, n in nodes.items() if n["kind"] == "merge")
    w = _u8(a["nodes"][merge]["write"], (L, 2, T)) * a["nodes"][merge]["write_max"]
    attn_out = np.sqrt((np.asarray(caps["layers.attn_out"]) ** 2).mean(-1))
    np.testing.assert_allclose(w[:, 1], attn_out, atol=a["nodes"][merge]["write_max"] / 255)
    assert a["tokens"] == [f"<{i}>" for i in range(T)]
    top = np.argsort(-np.asarray(m(p, t))[-1])[:5]
    assert [x[0] for x in a["predictions"][-1]] == [f"<{i}>" for i in top]


def test_record_of_a_python_loop_equals_the_scan():
    p, t = _params(), jnp.arange(T)
    a = viz.record(_model(), p, t)["activity"]["nodes"]
    b = viz.record(_model(scope_loop=True), p, t)["activity"]["nodes"]
    assert a.keys() == b.keys()
    for k in a:
        np.testing.assert_allclose(_u8(a[k]["act"], (a[k]["layers"], -1)) * a[k]["max"],
                                   _u8(b[k]["act"], (b[k]["layers"], -1)) * b[k]["max"], atol=2 * a[k]["max"] / 255)


def test_recorded_page_has_the_player(tmp_path):
    st = viz.record(_model(), _params(), jnp.arange(T))
    page = viz.to_html(tmp_path / "r.html", st).read_text()
    assert '"activity":' in page and 'id="play"' in page


def test_generate_matches_greedy_decoding_and_the_lens():
    m, p = _model(), _params()
    U = lambda h: _rms(h, p["ln_f"]) @ p["wte"].T
    prompt = jnp.arange(3)
    st = viz.generate(lambda p, t: m(p, jnp.pad(t, (0, T - t.shape[0])))[: t.shape[0]], p, prompt, T - 3,
                      decode=str, unembed=U)
    a = st["activity"]
    seq = [int(x) for x in a["tokens"]]
    for i in range(3, T):                                               # each token is the argmax at i - 1
        lg = m(p, jnp.pad(jnp.asarray(seq[:i]), (0, T - i)))
        assert seq[i] == int(jnp.argmax(lg[i - 1]))
    assert a["kind"] == "generate" and a["prompt_len"] == 3
    assert a["lens"]["layers"] == ["embed"] + [f"layer {i + 1}" for i in range(L)]
    _, caps = jp.run(m, p, jnp.asarray(seq), capture=["layers.resid"])
    want = int(jnp.argmax(U(caps["layers.resid"][1, 4])))                # layer 2's guess after position 4
    assert a["lens"]["top"][4][2][0][0] == str(want)
    final = int(jnp.argmax(m(p, jnp.asarray(seq))[4]))
    assert a["lens"]["top"][4][-1][0][0] == str(final)                   # the last layer's lens is the model


# ---------------------------------------------------------------- training
def test_training_reads_both_log_layouts(tmp_path):
    from jaxprobe import monitor
    st = viz.structure(_model(), _params(), jnp.arange(T))
    rms = np.arange(4 * L, dtype=float).reshape(4, L)
    with monitor.JsonlWriter(tmp_path / "m.jsonl") as w:                  # jaxprobe's own layout
        for i in range(4):
            w.write(100 * (i + 1), {"layers.resid": {"rms": rms[i]}, "layers.nowhere": {"x": [1.0] * L}}, loss=5 - i)
    a = viz.training(st, monitor.read_jsonl(tmp_path / "m.jsonl"))["training"]
    flat = [{"step": 100 * (i + 1), "loss": 5 - i, "resid.rms": rms[i].tolist(), "tokens": 10 * i} for i in range(4)]
    b = viz.training(viz.structure(_model(), _params(), jnp.arange(T)), flat)["training"]
    for tr in (a, b):
        assert tr["steps"] == [100, 200, 300, 400] and tr["scalars"]["loss"] == [5, 4, 3, 2]
        (m,) = [m for m in tr["metrics"] if m["metric"] == "rms"]
        assert st["nodes"][m["node"]]["taps"] == ["layers.resid"] and m["layers"] == L
        assert (m["min"], m["max"]) == (0.0, 4 * L - 1.0)
        np.testing.assert_allclose(_u8(m["values"], (4, L)) * (m["max"] - m["min"]) + m["min"], rms, atol=0.1)
    assert a["unmatched"] == ["layers.nowhere.x"] and b["tokens"] == [0, 10, 20, 30]


def test_training_page(tmp_path):
    st = viz.training(viz.structure(_model(), _params(), jnp.arange(T)),
                      [{"step": s, "loss": 1.0, "resid.rms": [1.0, None, 2.0]} for s in (1, 2)])
    assert st["training"]["metrics"][0]["missing"] == 2                  # None (a NaN in the log) is kept missing
    page = viz.to_html(tmp_path / "t.html", st).read_text()
    assert '"training":' in page and 'id="tplay"' in page


def test_attention_without_a_tap_is_read_from_the_value_mix():
    p, t = _params(), jnp.arange(T)
    st = viz.record(_model(attn_tap=False), p, t)
    nodes = {n["id"]: n for n in st["nodes"]}
    (k,) = [k for k, v in st["activity"]["nodes"].items() if "attn" in v]
    assert nodes[k]["label"] == "mix values ·v"
    _, caps = jp.run(_model(), p, t, capture=["layers.attn"])
    e = st["activity"]["nodes"][k]
    np.testing.assert_allclose(_u8(e["attn"], (L, H, T, T)), np.asarray(caps["layers.attn"]), atol=1 / 255)


def test_one_page_with_a_recording_and_a_training_timeline(tmp_path):
    st = viz.record(_model(), _params(), jnp.arange(T))
    st = viz.training(st, [{"step": s, "loss": 1.0 / s, "resid.rms": [1.0, 2.0, 3.0]} for s in (1, 2, 3)])
    page = viz.to_html(tmp_path / "b.html", st).read_text()
    assert '"activity":' in page and '"training":' in page and "setMode" in page
