"""See a model's architecture, derived from its JAX code, as one self-contained HTML page.

    st = jaxprobe.viz.structure(model, params, tokens)        # trace once: blocks, weights, shapes, FLOPs, dataflow
    jaxprobe.viz.to_html("model.html", st)                    # an interactive diagram, no network needed

`structure` traces the function under `jaxprobe.run` (so every tap is seen) to a jaxpr and keeps the operations
that matter for reading the architecture, the **anchors**:

* matmuls and lookups that use a weight (labelled with the weight's name in the params pytree), and the
  elementwise gains and biases that use one (norm scales);
* matmuls of two activations (attention scores and the weighted sum of values);
* residual merges: an add whose two inputs come from different anchors;
* taps.

Everything between two anchors (normalisation arithmetic, softmax, activation functions, rotary embedding,
reshapes) is summarised on the edge between them, with a guess at what it is ("norm", "softmax", "gelu", ...).
A `jaxprobe.scan` body appears once, marked with how many times it repeats; `jaxprobe.scope`, `jaxprobe.scan`
and `jax.named_scope` names group the anchors. Nothing runs on the device: abstract inputs
(`jax.ShapeDtypeStruct`) work, so a model's structure needs no weights.
"""
from __future__ import annotations

import collections
import contextlib
import html
import json
import math
import re
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import jax
import numpy as np

from . import _theme, core
from . import lens as _lens

__all__ = ["generate", "record", "structure", "summary", "to_html", "training"]

# Ops that only move or retype data: a weight passed through them is still that weight.
_LAYOUT = {"convert_element_type", "reshape", "transpose", "broadcast_in_dim", "squeeze", "expand_dims", "copy",
           "copy_p", "slice", "dynamic_slice", "split", "concatenate", "rev", "reduce_precision", "pad"}
_ELEMENTWISE_PARAM = {"mul": "scale", "add": "bias", "sub": "bias", "div": "scale"}
_LOOKUP = {"gather", "dynamic_slice", "take", "take_along_axis"}
_MATMUL = {"dot_general", "conv_general_dilated", "ragged_dot", "ragged_dot_general"}
# Ops with their own block even without a weight: routing, scatter/combine, control flow, fused kernels.
_OPAQUE = {"top_k", "argsort", "sort", "scatter", "scatter-add", "scatter_add", "cumsum", "cumprod", "cummax",
           "while", "cond", "custom_call", "pure_callback", "io_callback", "argmax", "argmin"}


# ---------------------------------------------------------------- flattening the jaxpr
class _Flat:
    """The jaxpr's equations with scan/jit/remat bodies inlined. Variables are canonicalised through a
    union-find, so a body's input is the same variable as the outer value it stands for."""

    def __init__(self):
        self.ops: list[dict] = []
        self.parent: dict[int, int] = {}
        self.aval: dict[int, Any] = {}
        self.const: set[int] = set()
        self.index: dict[int, int] = {}          # id(eqn) -> index in ops, for record()'s interpreter

    def find(self, v: int) -> int:
        while self.parent.get(v, v) != v:
            self.parent[v] = self.parent.get(self.parent[v], self.parent[v])
            v = self.parent[v]
        return v

    def alias(self, inner, outer):
        if _is_lit(inner) or _is_lit(outer):
            return
        a, b = self.find(id(inner)), self.find(id(outer))
        if a != b:
            self.parent[a] = b
        self.aval.setdefault(id(inner), inner.aval)
        self.aval.setdefault(id(outer), outer.aval)

    def var(self, v):
        if _is_lit(v):
            return None
        self.aval.setdefault(id(v), v.aval)
        return id(v)


def _is_lit(v) -> bool:
    return hasattr(v, "val") and not hasattr(v, "suffix") and type(v).__name__ == "Literal"


def _subjaxpr(eqn):
    for k in ("jaxpr", "call_jaxpr", "fun_jaxpr"):
        j = eqn.params.get(k)
        if j is None:
            continue
        inner = getattr(j, "jaxpr", j)
        if hasattr(inner, "eqns"):
            return inner, list(getattr(j, "consts", []))
    return None, None


def _path(name_stack) -> str:
    parts = [p for p in str(name_stack).split("/") if p and "(" not in p and "," not in p and "->" not in p]
    return "/".join(parts)


def _flatten(jaxpr, flat: _Flat, prefix: str = "", repeat: int = 1):
    for v in jaxpr.constvars:
        flat.const.add(flat.var(v))
    for e in jaxpr.eqns:
        name = e.primitive.name
        path = "/".join(p for p in (prefix, _path(e.source_info.name_stack)) if p)
        if name == "scan":
            body = e.params["jaxpr"]
            inner = body if hasattr(body, "eqns") else body.jaxpr      # a Jaxpr (JAX 0.12) or a ClosedJaxpr
            for v in inner.constvars:
                flat.const.add(flat.var(v))
            assert len(inner.invars) == len(e.invars) and len(inner.outvars) == len(e.outvars)
            for bi, oi in zip(inner.invars, e.invars):
                flat.alias(bi, oi)           # consts and carry-in are the outer values; xs slices stand for xs
            _flatten(inner, flat, path, repeat * e.params["length"])
            for bo, oo in zip(inner.outvars, e.outvars):
                flat.alias(bo, oo)           # final carry and stacked ys stand for the body's outputs
            continue
        sub, _ = _subjaxpr(e)
        if sub is not None and len(sub.invars) == len(e.invars) and len(sub.outvars) == len(e.outvars):
            for v in sub.constvars:
                flat.const.add(flat.var(v))
            for bi, oi in zip(sub.invars, e.invars):
                flat.alias(bi, oi)
            _flatten(sub, flat, path, repeat)
            for bo, oo in zip(sub.outvars, e.outvars):
                flat.alias(bo, oo)
            continue
        flat.index[id(e)] = len(flat.ops)
        flat.ops.append({"prim": name, "path": path, "repeat": repeat, "params": e.params,
                         "ins": [flat.var(v) for v in e.invars], "outs": [flat.var(v) for v in e.outvars],
                         "in_avals": [v.aval for v in e.invars], "out_avals": [v.aval for v in e.outvars]})


# ---------------------------------------------------------------- FLOPs
def _flops(op, aval) -> int:
    prim, ins, outs = op["prim"], op["ins"], op["outs"]
    if prim == "dot_general" and None not in ins[:2]:
        (lc, _), _ = op["params"]["dimension_numbers"]
        a = aval[ins[0]]
        k = math.prod(a.shape[d] for d in lc)
        return 2 * k * math.prod(aval[outs[0]].shape)
    if prim == "conv_general_dilated" and None not in ins[:2]:
        w = aval[ins[1]]
        return 2 * math.prod(aval[outs[0]].shape) * math.prod(w.shape) // max(w.shape[0], 1)
    return 0


# ---------------------------------------------------------------- edge summaries
def _describe(prims: collections.Counter, rotary: bool) -> str:
    has = prims.__contains__
    tags = []
    if has("rsqrt") or (has("sqrt") and has("div")):
        tags.append("norm")
    if has("exp") and has("log") and has("reduce_sum"):
        tags.append("log-sum-exp")
    elif has("exp") and (has("reduce_max") or has("reduce_sum")) and (has("div") or has("mul")):
        tags.append("softmax")
    if has("tanh") or has("erf"):
        tags.append("gelu")
    if has("logistic"):
        tags.append("sigmoid / SiLU")
    if has("max") and (has("square") or has("integer_pow")) and not has("tanh"):
        tags.append("relu²")
    elif has("max") and not (has("reduce_max") or has("exp") or tags):
        tags.append("relu")
    if rotary:
        tags.append("rotary")
    return ", ".join(tags)


def _shape_str(a) -> str:
    return "×".join(str(d) for d in a.shape) or "scalar"


# ---------------------------------------------------------------- structure
def _analyse(fn, args, params_argnum, name, collapse, kwargs):
    def traced(*a):
        return core.run(fn, *a, capture=True, **kwargs)

    closed, shape = jax.make_jaxpr(traced, return_shape=True)(*args)
    jaxpr = closed.jaxpr
    flat = _Flat()
    for v in jaxpr.constvars:
        flat.const.add(flat.var(v))
    in_vars = [flat.var(v) for v in jaxpr.invars]
    _flatten(jaxpr, flat)
    find = flat.find

    # which inputs are weights, and their names
    leaves_per_arg = [len(jax.tree.leaves(a)) for a in args]
    start = sum(leaves_per_arg[:params_argnum])
    pnames = {}
    for i, (kp, leaf) in enumerate(jax.tree_util.tree_flatten_with_path(args[params_argnum])[0]):
        pnames[find(in_vars[start + i])] = (_dotted(kp), tuple(leaf.shape), int(np.prod(leaf.shape)))
    inputs = []
    for ai, n in enumerate(leaves_per_arg):
        if ai == params_argnum:
            continue
        s = sum(leaves_per_arg[:ai])
        inputs += [find(in_vars[s + j]) for j in range(n)]

    # outputs: the model's own outputs, then the captures (tap name -> variable)
    out_leaves = jax.tree_util.tree_flatten_with_path(shape)[0]
    model_out, taps = [], {}
    for (kp, _), v in zip(out_leaves, jaxpr.outvars):
        if _is_lit(v):
            continue
        if kp and getattr(kp[0], "idx", None) == 1:          # (out, captures)[1]
            taps.setdefault(find(id(v)), []).append(_dotted(kp[1:]))
        else:
            model_out.append(find(id(v)))

    # classify variables in program order: weight-derived, constant, activation
    kind: dict[int, str] = {}
    weight_of: dict[int, str] = {}
    trig: set[int] = set()                 # constants computed with sin/cos (rotary tables)
    for v, (pname, _, _) in pnames.items():
        kind[v], weight_of[v] = "P", pname
    for v in inputs:
        kind[v] = "A"
    for c in flat.const:
        kind[find(c)] = "C"
    ops = flat.ops
    # each variable's shape where it is made (a scan body's value, not the stacked capture it aliases)
    aval = {find(k): a for k, a in flat.aval.items()}
    for v, a in zip(in_vars, jaxpr.invars):
        aval[find(v)] = a.aval
    for op in ops:
        op["ins"] = [None if v is None else find(v) for v in op["ins"]]
        op["outs"] = [None if v is None else find(v) for v in op["outs"]]
    made = set()
    for op in ops:
        for o, a in zip(op["outs"], op["out_avals"]):
            if o is not None and o not in made:
                aval[o] = a
                made.add(o)
        ks = [kind.get(v, "C") for v in op["ins"] if v is not None]
        if "A" in ks:
            out = "A"
        elif "P" in ks and (op["prim"] in _LAYOUT or op["prim"] in ("mul", "add", "sub", "div", "neg")):
            out = "P"
        elif "P" in ks:
            out = "A" if op["prim"] in _LOOKUP else "C"
        else:
            out = "C"
        if out == "C" and (op["prim"] in ("sin", "cos") or any(v in trig for v in op["ins"] if v is not None)):
            for o in op["outs"]:
                if o is not None:
                    trig.add(o)
        for o in op["outs"]:
            if o is not None:
                kind[o] = out
                if out == "P":
                    src = next(weight_of[v] for v in op["ins"] if v is not None and v in weight_of)
                    weight_of[o] = src
        op["kinds"] = ks

    # anchors
    producer = {o: i for i, op in enumerate(ops) for o in op["outs"] if o is not None}
    upstream: dict[int, frozenset] = {v: frozenset([f"in{j}"]) for j, v in enumerate(inputs)}
    nodes, anchor_of_op = [], {}

    def add_node(**kw):
        kw["id"] = len(nodes)
        nodes.append(kw)
        return kw["id"]

    for j, v in enumerate(inputs):
        add_node(kind="input", label=f"input {j}" if len(inputs) > 1 else "input", path="", prim="", ops=[],
                 out_shape=_shape_str(aval[v]), repeat=1, flops=0, taps=taps.get(v, []))
    for i, op in enumerate(ops):
        prim, ins = op["prim"], op["ins"]
        act = [v for v in ins if v is not None and kind.get(v) == "A"]
        wts = [v for v in ins if v is not None and kind.get(v) == "P"]
        ups = frozenset().union(*(upstream.get(v, frozenset()) for v in act)) if act else frozenset()
        node = None
        out0 = op["outs"][0] if op["outs"] else None
        if wts and (prim in _MATMUL or (prim in _LOOKUP and act)):
            w = weight_of[wts[0]]
            node = {"kind": "lookup" if prim in _LOOKUP else "matmul", "label": w.split(".")[-1], "weight": w}
        elif wts and act and prim in _ELEMENTWISE_PARAM:
            w = weight_of[wts[0]]
            node = {"kind": _ELEMENTWISE_PARAM[prim], "label": w.split(".")[-1], "weight": w}
        elif prim in _MATMUL and len(act) >= 2:
            node = {"kind": "mix", "label": "act × act"}
        elif prim in ("add", "sub") and len(act) == 2 \
                and upstream.get(act[0], frozenset()).isdisjoint(upstream.get(act[1], frozenset())) \
                and aval[act[0]].shape == aval[act[1]].shape == aval[out0].shape:   # two separate branches meet
            node = {"kind": "merge", "label": "+"}
        elif act and (prim in _OPAQUE or "attention" in prim):
            node = {"kind": "op", "label": prim.replace("_", " ")}
        elif out0 is not None and out0 in taps and kind.get(out0) == "A":
            node = {"kind": "tap", "label": taps[out0][0].split(".")[-1]}
        if node is not None:
            w = node.get("weight")
            if w is not None:
                pn = next(p for p in pnames.values() if p[0] == w)
                per = pn[2] // op["repeat"] if pn[1] and pn[1][0] == op["repeat"] and op["repeat"] > 1 else pn[2]
                node["weight_shape"] = list(pn[1])
                node["weight_params"] = per
            nid = add_node(path=op["path"], prim=prim, repeat=op["repeat"], flops=_flops(op, aval), ops=[i],
                           out_shape=_shape_str(aval[out0]) if out0 is not None else "",
                           taps=[t for o in op["outs"] if o is not None for t in taps.get(o, [])], **node)
            anchor_of_op[i] = nid
            for o in op["outs"]:
                if o is not None:
                    upstream[o] = frozenset([nid])
        else:
            for o in op["outs"]:
                if o is not None:
                    upstream[o] = ups
    out_ids = []
    for j, v in enumerate(model_out):
        out_ids.append(add_node(kind="output", label="output" if len(model_out) == 1 else f"output {j}", path="",
                                prim="", out_shape=_shape_str(aval[v]), repeat=1, flops=0, taps=[], ops=[]))

    # edges: from each anchor's outputs, walk forward through non-anchor ops to the next anchors
    consumers = collections.defaultdict(list)
    for i, op in enumerate(ops):
        for v in op["ins"]:
            if v is not None:
                consumers[v].append(i)
    def ops_between(src_vars, stop_at):
        """Forward from src_vars through non-anchor ops: {anchor or ("out", v): set of op indices on some path}."""
        fwd, frontier, hits = set(), list(src_vars), collections.defaultdict(set)
        entry = collections.defaultdict(set)              # anchor -> non-anchor ops (or None) feeding it directly
        while frontier:
            v = frontier.pop()
            if v in stop_at:
                entry[stop_at[v]].add(("var", v))
            for i in consumers.get(v, ()):
                if i in anchor_of_op:
                    entry[anchor_of_op[i]].add(("var", v))
                    continue
                if i in fwd:
                    continue
                fwd.add(i)
                frontier += [o for o in ops[i]["outs"] if o is not None and kind.get(o) == "A"]
        for dst, starts_ in entry.items():                # backward from what dst reads, staying inside fwd
            stack = [v for _, v in starts_]
            while stack:
                v = stack.pop()
                i = producer.get(v)
                if i is None or i not in fwd or i in hits[dst]:
                    continue
                hits[dst].add(i)
                stack += [w for w in ops[i]["ins"] if w is not None]
        return {dst: hits[dst] for dst in entry}

    out_at = {v: out_ids[j] for j, v in enumerate(model_out)}
    edge_list = []
    for src, vs in [(j, [v]) for j, v in enumerate(inputs)] + \
            [(nid, [o for o in ops[i]["outs"] if o is not None]) for i, nid in anchor_of_op.items()]:
        for dst, between in ops_between(vs, out_at).items():
            if dst == src:
                continue
            prims = collections.Counter(ops[i]["prim"] for i in between)
            if nodes[dst]["kind"] == "tap":   # a tap-only node is just its op: it belongs to the edge's story
                prims[nodes[dst]["prim"]] += 1
            rot = any(w in trig for i in between for w in ops[i]["ins"] if w is not None)
            edge_list.append({"src": src, "dst": dst, "shape": _shape_str(aval[vs[0]]), "ops": dict(prims.most_common()),
                              "label": _describe(prims, rot)})
    edge_list.sort(key=lambda e: (e["src"], e["dst"]))
    soft_out = {e["src"] for e in edge_list if "softmax" in e["label"]}
    soft_in = {e["dst"] for e in edge_list if "softmax" in e["label"]}
    for n in nodes:                       # name the two matmuls of attention by where the softmax sits
        if n["kind"] != "mix":
            continue
        if n["id"] in soft_out:
            n["label"] = "scores q·k"
        elif any(e["dst"] == n["id"] and (e["src"] in soft_in or "softmax" in e["label"]) for e in edge_list):
            n["label"] = "mix values ·v"
    succ = collections.defaultdict(list)
    for e in edge_list:
        succ[e["src"]].append(e["dst"])
    for n in nodes:      # no softmax (e.g. linear attention): a mix feeding another mix, at most through taps
        if n["kind"] != "mix" or n["label"] != "act × act":
            continue
        stack, seen = list(succ[n["id"]]), set()
        while stack:
            m = stack.pop()
            if m in seen:
                continue
            seen.add(m)
            if nodes[m]["kind"] == "mix" and nodes[m]["label"] == "act × act":
                n["label"], nodes[m]["label"] = "scores q·k", "mix values ·v"
                break
            if nodes[m]["kind"] == "tap":
                stack += succ[m]
    total_flops = sum(n["flops"] * n["repeat"] for n in nodes)
    if collapse:
        nodes, edge_list = _collapse(nodes, edge_list)

    # groups and totals
    groups = {}
    for n in nodes:
        parts = n["path"].split("/") if n["path"] else []
        for d in range(1, len(parts) + 1):
            g = "/".join(parts[:d])
            groups.setdefault(g, {"path": g, "repeat": 1})
    for n in nodes:
        if n["path"]:
            groups[n["path"]]["repeat"] = max(groups[n["path"]]["repeat"], n["repeat"])
    for g in sorted(groups, key=len, reverse=True):          # a parent repeats if all its children do
        kids = [groups[k]["repeat"] for k in groups if k.startswith(g + "/")]
        if kids and groups[g]["repeat"] == 1:
            groups[g]["repeat"] = min(kids)
    total_params = sum(p[2] for p in pnames.values())
    st = {"name": name, "nodes": nodes, "edges": edge_list, "groups": sorted(groups.values(), key=lambda g: g["path"]),
            "taps": sorted({t for ts in taps.values() for t in ts}),
            "weights": {p[0]: {"shape": list(p[1]), "params": p[2]} for p in pnames.values()},
            "totals": {"params": int(total_params), "flops": int(total_flops), "anchors": len(nodes),
                       "ops": len(ops)}}
    return st, closed, flat, inputs


def structure(fn: Callable, *args, params_argnum: int = 0, name: str = "model", collapse: bool = True,
              **kwargs) -> dict:
    """Trace fn(*args, **kwargs) and return its architecture as a JSON-ready dict: anchors ("nodes"), dataflow
    between them ("edges"), the groups that scopes and scans make ("groups"), the taps, and totals. Arguments
    may be arrays or `jax.ShapeDtypeStruct`s. `params_argnum` says which argument holds the weights; the
    others are inputs. FLOPs count matmuls only (2 × multiply-adds), per call, all repeats included in totals.

    collapse=True folds identical sibling groups whose names differ only by a number (layers written as a Python
    loop under `jaxprobe.scope(f"layer{i}")`) into one group drawn once, as `scan` layers are. Each node lists
    the jaxpr op behind each of its instances in "ops"."""
    return _analyse(fn, args, params_argnum, name, collapse, kwargs)[0]


# ---------------------------------------------------------------- recording a forward pass
def _scan_counts(params, n_in) -> tuple[int, int]:
    if "num_consts" in params:
        return params["num_consts"], params["num_carry"]
    groups = params["ft_in"].unpack()                     # JAX 0.12: a FlatTree of (consts, carry, xs)
    return len(groups[0]), len(groups[1])


def _eval(jaxpr, consts, args, flat: _Flat, hook, it: tuple = (), lens: tuple = ()):
    """Evaluate a jaxpr eagerly, equation by equation, in the order `_flatten` saw them, calling
    hook(op_index, iteration, inputs, outputs) on every flattened op. Scan bodies run one iteration at a time
    (`iteration` is the linear index over nested scans), so each layer's values can be looked at."""
    env = {}

    def read(v):
        return v.val if _is_lit(v) else env[v]

    for v, c in zip(jaxpr.constvars, consts):
        env[v] = c
    for v, a in zip(jaxpr.invars, args):
        env[v] = a
    lin = 0
    for i, n in zip(it, lens):
        lin = lin * n + i
    for e in jaxpr.eqns:
        vals = [read(v) for v in e.invars]
        name = e.primitive.name
        if name == "scan":
            body = e.params["jaxpr"]
            inner, bconsts = (body, []) if hasattr(body, "eqns") else (body.jaxpr, list(body.consts))
            nc, ncar = _scan_counts(e.params, len(vals))
            cs, carry, xs = vals[:nc], list(vals[nc:nc + ncar]), vals[nc + ncar:]
            n, ys = e.params["length"], {}
            for k in (reversed(range(n)) if e.params.get("reverse") else range(n)):
                out = _eval(inner, bconsts, [*cs, *carry, *(x[k] for x in xs)], flat, hook, (*it, k), (*lens, n))
                carry, ys[k] = out[:ncar], out[ncar:]
            outs = [*carry, *(jax.numpy.stack([ys[k][j] for k in range(n)]) for j in range(len(e.outvars) - ncar))]
        else:
            sub, sconsts = _subjaxpr(e)
            if sub is not None and len(sub.invars) == len(e.invars) and len(sub.outvars) == len(e.outvars):
                outs = _eval(sub, sconsts, vals, flat, hook, it, lens)
            else:
                bp = e.primitive.get_bind_params(e.params)
                subfuns, bp = bp if isinstance(bp, tuple) else ((), bp)     # older JAX: (subfuns, params)
                with getattr(getattr(e, "ctx", None), "manager", contextlib.nullcontext()):
                    outs = e.primitive.bind(*subfuns, *vals, **bp)
                outs = list(outs) if e.primitive.multiple_results else [outs]
                if id(e) in flat.index:
                    hook(flat.index[id(e)], lin, vals, outs)
        for v, o in zip(e.outvars, outs):
            if not _is_lit(v):
                env[v] = o
    return [read(v) for v in jaxpr.outvars]


def _u8(a) -> str:
    """float array in [0, 1] -> base64 of uint8 (the page decodes it with atob)."""
    import base64
    return base64.b64encode(np.clip(np.rint(np.asarray(a, np.float32) * 255), 0, 255).astype(np.uint8)
                            .tobytes()).decode("ascii")


def _rms_pos(x, tok_shape) -> np.ndarray:
    """Per-position RMS of x when its leading axes are the token axes (batch row 0), else one overall RMS."""
    x = np.asarray(x, np.float32)
    k = len(tok_shape)
    if x.ndim > k and tuple(x.shape[:k]) == tuple(tok_shape):
        x = x.reshape(*tok_shape, -1)
        x = x[0] if k == 2 else x
        return np.sqrt((x * x).mean(-1))
    return np.array([float(np.sqrt((x * x).mean()))]) if x.size else np.zeros(1)


def record(fn: Callable, *args, params_argnum: int = 0, name: str = "model", collapse: bool = True,
           decode: Callable[[int], str] | None = None, max_heads: int = 16, max_len: int = 128, top: int = 5,
           unembed: Callable | None = None, stream: str | Sequence[str] | None = None, lens_top: int = 3,
           **kwargs) -> dict:
    """`structure`, plus a recording of one forward pass on real inputs, for `to_html` to animate.

    The traced program runs op by op (scan bodies one layer at a time, eagerly: meant for one prompt, not a
    benchmark), and at every block it keeps, per layer instance:

    * "act": the RMS of the block's output at each token position (batch row 0), what the page shows as glow
      and flow. Blocks whose output has no token axes get one overall value.
    * "attn" for taps right after a softmax: the pattern, heads × query × key (up to max_heads and max_len).
    * "active" for a weight matmul fed through relu, relu² or gelu: the fraction of its input units above zero.
    * "write" for residual merges: RMS of each of its two inputs, so the page can show how much a block adds to
      the stream it joins.

    With `decode`, it also keeps the input tokens and the model's `top` predictions at each position (if the
    output's last axis looks like a vocabulary). Values are stored as bytes of each block's maximum.

    With `unembed` (h -> logits, e.g. `jaxprobe.lens.rms_unembed(...)`) and `decode`, it adds the **logit lens**:
    the `lens_top` tokens each layer would predict at each position. `stream` names the residual-stream taps to
    read (default: an "embed" tap if there is one, then the first tap ending in "resid")."""
    st, closed, flat, _ = _analyse(fn, args, params_argnum, name, collapse, kwargs)
    tok = next(a for i, a in enumerate(args) if i != params_argnum)
    tok_shape = tuple(np.shape(tok))
    P = tok_shape[-1] if tok_shape else 1
    want = {op: n for n in st["nodes"] for op in n["ops"]}
    in_label = collections.defaultdict(str)
    for e in st["edges"]:
        in_label[e["dst"]] += " " + e["label"]
    raw = collections.defaultdict(dict)                    # op index -> {iteration: summary}

    def hook(i, lin, ins, outs):
        n = want.get(i)
        if n is None:
            return
        rec = {"act": _rms_pos(outs[0], tok_shape)}
        lab = in_label[n["id"]]
        o = np.asarray(outs[0], np.float32)
        if "softmax" in lab:
            # the pattern: a tap right after the softmax, or (no tap between) the probabilities the value mix
            # reads; either way rows that are distributions, batch row 0's heads first
            cands = [o] if n["kind"] != "mix" else [np.asarray(x, np.float32) for x in ins]
            for x in cands:
                if x.ndim >= 3 and x.min() >= 0 and np.allclose(x.sum(-1), 1, atol=2e-2):
                    rec["attn"] = x.reshape(-1, x.shape[-2], x.shape[-1])[:max_heads, :max_len, :max_len]
                    break
        if n["kind"] == "matmul" and any(t in lab for t in ("relu", "gelu")):
            x = np.asarray(ins[0], np.float32)
            rec["active"] = float((x > 0).mean())
        if n["kind"] == "merge" and len(ins) == 2:
            rec["write"] = [_rms_pos(x, tok_shape) for x in ins]
        raw[i][lin] = rec

    _eval(closed.jaxpr, closed.consts, jax.tree.leaves(args), flat, hook)

    act = {}
    for n in st["nodes"]:
        seq = [raw[op][k] for op in n["ops"] for k in sorted(raw.get(op, {}))]
        if not seq:
            continue
        a = np.stack([np.resize(r["act"], P) if r["act"].size > 1 else np.full(P, r["act"][0]) for r in seq])
        mx = float(a.max()) or 1.0
        entry = {"layers": len(seq), "positions": P, "max": mx, "act": _u8(a / mx),
                 "per_position": bool(seq[0]["act"].size > 1)}
        if "attn" in seq[0]:
            at = np.stack([r["attn"] for r in seq])                         # (layers, heads, T, S)
            entry["attn"], entry["attn_shape"] = _u8(at), list(at.shape)
        if "active" in seq[0]:
            entry["active"] = [round(r["active"], 4) for r in seq]
        if "write" in seq[0]:
            w = np.stack([np.stack(r["write"]) for r in seq])               # (layers, 2, P)
            wmx = float(w.max()) or 1.0
            entry["write"], entry["write_max"] = _u8(w / wmx), wmx
        act[n["id"]] = entry
    st["activity"] = {"kind": "forward", "nodes": act, "positions": P}
    if decode is not None:
        ids = np.asarray(tok).reshape(-1, P)[0]
        st["activity"]["tokens"] = [decode(int(t)) for t in ids]
        out = jax.tree.leaves(core.run(fn, *args, **kwargs)[0])[0]
        o = np.asarray(out, np.float32)
        if o.ndim >= 2 and o.shape[-1] > 1 and o.reshape(-1, o.shape[-1]).shape[0] >= P:
            lg = o.reshape(-1, P, o.shape[-1])[0]
            pr = np.exp(lg - lg.max(-1, keepdims=True))
            pr /= pr.sum(-1, keepdims=True)
            idx = np.argsort(-pr, -1)[:, :top]
            st["activity"]["predictions"] = [[[decode(int(j)), round(float(pr[p, j]), 4)] for j in idx[p]]
                                             for p in range(P)]
        if unembed is not None:
            st["activity"]["lens"] = _logit_lens(fn, args, kwargs, st["taps"], unembed, stream, decode, P, lens_top,
                                                 len(tok_shape))
    return st


def _logit_lens(fn, args, kwargs, taps, unembed, stream, decode, P, k, tok_ndim) -> dict:
    if stream is None:
        stream = [t for t in taps if t == "embed"][:1] + [t for t in taps if t.endswith("resid")][:1]
    names = [stream] if isinstance(stream, str) else list(stream)
    if not names:
        raise ValueError("no residual-stream tap found for the logit lens: pass stream=")
    _, caps = core.run(fn, *args, capture=names, **kwargs)
    rows, labels = [], []
    for nm in names:
        c = jax.numpy.asarray(caps[nm])
        if c.ndim == tok_ndim + 2:                                   # stacked over layers by a scan
            rows += list(c)
            short = "layer" if sum(n.endswith("resid") for n in names) <= 1 and nm.endswith("resid") else nm
            labels += [f"{short} {i + 1}" for i in range(c.shape[0])]
        else:
            rows.append(c)
            labels.append(nm)
    R = jax.numpy.stack(rows)
    if tok_ndim == 1:
        R = R[:, None]
    ls = _lens.stats(unembed, R, top=k)
    ids, lp = np.asarray(ls["top_ids"])[:, 0], np.exp(np.asarray(ls["top_logprobs"], np.float64))[:, 0]   # (n, T, k)
    return {"layers": labels,
            "top": [[[[decode(int(ids[n, p, j])), round(float(lp[n, p, j]), 4)] for j in range(k)]
                     for n in range(len(labels))] for p in range(P)]}


def generate(fn: Callable, params, prompt, n_new: int, *, decode: Callable[[int], str], unembed: Callable | None = None,
             stream: str | Sequence[str] | None = None, temperature: float = 0.0, seed: int = 0, name: str = "model",
             **record_kwargs) -> dict:
    """Generate `n_new` tokens after `prompt` with fn(params, tokens) -> logits (greedy, or sampled at
    `temperature`), then `record` the whole sequence, for a page that plays the generation token by token.

    A causal model computes position p from positions <= p only, so one recorded pass over the final sequence
    holds exactly what the model computed when it chose each token. Generation uses one fixed-length buffer, so
    fn compiles once. With `unembed`, the page shows the logit lens: each layer's guess at the next token."""
    prompt = np.asarray(prompt)
    p0 = prompt.shape[-1]
    buf = np.zeros((*prompt.shape[:-1], p0 + n_new), prompt.dtype)
    buf[..., :p0] = prompt
    f = jax.jit(lambda p, t: jax.tree.leaves(fn(p, t))[0])
    key = jax.random.key(seed)
    for i in range(n_new):
        last = jax.numpy.asarray(f(params, jax.numpy.asarray(buf)), jax.numpy.float32)[..., p0 + i - 1, :]
        if temperature > 0:
            key, sub = jax.random.split(key)
            nxt = jax.random.categorical(sub, last / temperature)
        else:
            nxt = last.argmax(-1)
        buf[..., p0 + i] = np.asarray(nxt)
    st = record(fn, params, jax.numpy.asarray(buf), name=name, decode=decode, unembed=unembed, stream=stream,
                **record_kwargs)
    st["activity"]["kind"] = "generate"
    st["activity"]["prompt_len"] = p0
    return st


# ---------------------------------------------------------------- training timelines
def training(st: dict, rows: Sequence[dict], *, scalars: Sequence[str] = ("loss",), step_key: str = "step") -> dict:
    """Attach per-layer metrics logged during training to a structure, for a page that plays them over steps.

    `rows` are log records, e.g. `jaxprobe.monitor.read_jsonl(path)`. Two layouts are read: jaxprobe's
    `JsonlWriter` ({"step", "metrics": {"layers.resid": {"rms": [one per layer], ...}}}) and flat keys
    ("resid.rms": [one per layer], as smallrun logs them). Each metric goes to the block whose tap it was
    measured at (a tap named "resid" matches "layers.resid"); `scalars` (e.g. the loss) are kept as curves.
    Returns `st` with a "training" section; metrics whose tap matches no block are listed under "unmatched"."""
    def series(row):
        out = {}
        for tap, d in (row.get("metrics") or {}).items():
            if isinstance(d, dict):
                for m, v in d.items():
                    out[(tap, m)] = v
        for k, v in row.items():
            if k != "metrics" and isinstance(v, list) and "." in k:
                tap, m = k.rsplit(".", 1)
                out[(tap, m)] = v
        return out

    rows = [r for r in rows if step_key in r]
    if not rows:
        raise ValueError(f"no rows with {step_key!r}")
    per = [series(r) for r in rows]
    keys = sorted({k for s in per for k in s})

    def node_for(tap):
        for n in st["nodes"]:
            if any(t == tap or t.endswith("." + tap) or _canon(t) == _canon(tap) for t in n["taps"]):
                return n
        return None

    metrics, unmatched = [], []
    for tap, m in keys:
        n = node_for(tap)
        vals = [s.get((tap, m)) for s in per]
        width = max((len(v) for v in vals if isinstance(v, list)), default=0)
        if n is None or width == 0:
            unmatched.append(f"{tap}.{m}")
            continue
        a = np.full((len(rows), width), np.nan, np.float64)
        for i, v in enumerate(vals):
            if isinstance(v, list):
                a[i, :len(v)] = [np.nan if x is None else x for x in v]
        ok = np.isfinite(a)
        lo, hi = (float(a[ok].min()), float(a[ok].max())) if ok.any() else (0.0, 1.0)
        norm = np.where(ok, (a - lo) / ((hi - lo) or 1.0), 0.0)
        metrics.append({"node": n["id"], "tap": tap, "metric": m, "layers": width, "min": lo, "max": hi,
                        "values": _u8(norm), "missing": int((~ok).sum())})
    st["training"] = {"steps": [r[step_key] for r in rows],
                      "scalars": {s: [r.get(s) for r in rows] for s in scalars if any(s in r for r in rows)},
                      "metrics": metrics, "unmatched": unmatched}
    if any("tokens" in r for r in rows):
        st["training"]["tokens"] = [r.get("tokens") for r in rows]
    return st


_DIGITS = re.compile(r"\d+")


def _canon(s: str) -> str:
    return _DIGITS.sub("#", s or "")


def _collapse(nodes: list[dict], edges: list[dict]) -> tuple[list[dict], list[dict]]:
    """Fold runs of identical sibling groups named like layer0, layer1, ... into the first of them."""
    while True:
        members = collections.defaultdict(dict)          # (parent, canonical segment) -> {member path: [node ids]}
        for n in nodes:
            parts = n["path"].split("/") if n["path"] else []
            for d in range(len(parts)):
                if _DIGITS.search(parts[d]):
                    key = ("/".join(parts[:d]), _canon(parts[d]))
                    members[key].setdefault("/".join(parts[:d + 1]), []).append(n["id"])
                    break
        todo = None
        for key, mem in members.items():
            if len(mem) < 2:
                continue
            sig = {m: tuple((n["kind"], n["prim"], n["out_shape"], _canon(n.get("weight")), _canon(n["label"]),
                             _canon(n["path"][len(m):]), n["repeat"], n["flops"])
                            for n in (nodes[i] for i in sorted(ids))) for m, ids in mem.items()}
            if len(set(sig.values())) == 1:
                todo = (key, mem)
                break
        if todo is None:
            return nodes, edges
        (parent, _), mem = todo
        order = sorted(mem, key=lambda m: int(_DIGITS.findall(m.split("/")[-1])[0]))
        lists = [sorted(mem[m]) for m in order]
        first, last = (_DIGITS.findall(m.split("/")[-1])[0] for m in (order[0], order[-1]))
        seg = order[0].split("/")[-1]
        shown = (parent + "/" if parent else "") + seg.replace(first, f"{first}–{last}", 1)
        rep, layer_of = {}, {}
        for k, lst in enumerate(lists):
            for j, nid in enumerate(lst):
                rep[nid], layer_of[nid] = lists[0][j], k
        for j, nid in enumerate(lists[0]):
            n = nodes[nid]
            n["ops"] = [op for lst in lists for op in nodes[lst[j]]["ops"]]
            n["repeat"] *= len(lists)
            n["path"] = shown + n["path"][len(order[0]):]
            if n.get("weight"):
                n["weight"] = _canon(n["weight"])
            n["taps"] = sorted({_canon(t) for t in n["taps"]})
        new_edges = {}
        for e in edges:
            a, b = rep.get(e["src"], e["src"]), rep.get(e["dst"], e["dst"])
            if e["src"] in layer_of and e["dst"] in layer_of and layer_of[e["src"]] != layer_of[e["dst"]]:
                continue                                    # one layer into the next: that's the repeat
            if a != b:
                new_edges.setdefault((a, b), {**e, "src": a, "dst": b})
        gone = {nid for lst in lists[1:] for nid in lst}
        keep = [n for n in nodes if n["id"] not in gone]
        renum = {n["id"]: i for i, n in enumerate(keep)}
        for n in keep:
            n["id"] = renum[n["id"]]
        nodes = keep
        edges = sorted(({**e, "src": renum[e["src"]], "dst": renum[e["dst"]]} for e in new_edges.values()),
                       key=lambda e: (e["src"], e["dst"]))


def _dotted(kp) -> str:
    out = []
    for k in kp:
        for attr in ("key", "name", "idx"):
            if hasattr(k, attr):
                out.append(str(getattr(k, attr)))
                break
    return ".".join(out)


def summary(st: dict) -> str:
    """A plain-text listing of `structure`'s result: anchors in program order with their group, weight, output
    shape and FLOPs, then the totals."""
    lines = [(f"{st['name']}: {st['totals']['params']:,} parameters, {st['totals']['flops']:,} FLOPs per call, "
              f"{len(st['nodes'])} anchors from {st['totals']['ops']} ops")]
    for n in st["nodes"]:
        rep = f" ×{n['repeat']}" if n["repeat"] > 1 else ""
        w = f" [{n['weight']} {'×'.join(map(str, n['weight_shape']))}]" if n.get("weight") else ""
        t = f" taps={','.join(n['taps'])}" if n["taps"] else ""
        lines.append(f"{n['id']:>4} {n['kind']:<7} {n['label']:<14} {n['path'] or '-':<16}{rep:<5} "
                     f"-> {n['out_shape']:<14} {n['flops']:>14,}{w}{t}")
    return "\n".join(lines)


# ---------------------------------------------------------------- page
def to_html(path, st: dict, *, title: str | None = None) -> Path:
    """Write the architecture as one self-contained HTML page (no network needed): a layered diagram of the
    anchors, grouped by scope (repeated groups marked ×N), with the operations between anchors on each edge.
    Click a block for its weight, shapes, FLOPs and taps; hover an edge for what happens along it."""
    blob = json.dumps(st, separators=(",", ":"), ensure_ascii=False).replace("</", "<\\/")
    page = _PAGE.replace("__TITLE__", html.escape(title or st["name"])).replace("__DATA__", blob)
    path = Path(path)
    path.write_text(page, encoding="utf-8")
    return path


_PAGE = r"""<!doctype html>
<html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>__TITLE__</title>
<style>
:root{color-scheme:dark;--bg:#161614;--fg:#ecebe6;--muted:#9c9a92;--line:#3a3935;--panel:#1f1f1c;
 --matmul:#7aa4e0;--lookup:#b394dd;--scale:#cbbd8a;--bias:#cbbd8a;--mix:#e98d68;--merge:#5cc4a2;--tap:#aaa;--op:#e07aab;
 --io:#ecebe6;--group:#24231f}
:root.light{color-scheme:light;--bg:#fbfaf7;--fg:#1d1d1b;--muted:#6b6a64;--line:#d9d6cc;--panel:#ffffff;
 --matmul:#3b6fb6;--lookup:#7a5aa8;--scale:#9a8c5b;--bias:#9a8c5b;--mix:#c0603a;--merge:#2e8a6e;--tap:#888;--op:#a8326e;
 --io:#1d1d1b;--group:#efece4}
__THEME_CSS__
*{box-sizing:border-box}body{margin:0;font:14px/1.45 system-ui,sans-serif;background:var(--bg);color:var(--fg);
 display:flex;flex-direction:column;height:100vh}
header{padding:14px 20px;border-bottom:1px solid var(--line);display:flex;gap:24px;align-items:baseline;flex-wrap:wrap}
h1{font-size:18px;margin:0}.stat{color:var(--muted)}.stat b{color:var(--fg);font-variant-numeric:tabular-nums}
main{display:grid;grid-template-columns:1fr 360px;flex:1;min-height:0}
#wrap{overflow:auto;position:relative}svg{display:block}
aside{border-left:1px solid var(--line);background:var(--panel);padding:16px;overflow:auto}
aside h2{font-size:15px;margin:0 0 8px}aside table{border-collapse:collapse;width:100%}
aside td{padding:3px 0;vertical-align:top}aside td:first-child{color:var(--muted);width:42%}
.legend{display:flex;gap:12px;flex-wrap:wrap;margin-top:14px;font-size:12px;color:var(--muted)}
.sw{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:4px;vertical-align:-1px}
.node rect{stroke-width:1.5;cursor:pointer}.node text{font-size:12px;pointer-events:none;fill:var(--fg)}
.node .sub{font-size:10px;fill:var(--muted)}.node.sel rect{stroke-width:3}
.edge{fill:none;stroke:var(--line);stroke-width:1.6}.edge.hl{stroke:var(--fg)}
.elabel{font-size:10px;fill:var(--muted)}.group rect{fill:var(--group);stroke:var(--line)}
.group text{font-size:11px;fill:var(--muted);font-weight:600}
#tip{position:fixed;pointer-events:none;background:var(--panel);border:1px solid var(--line);padding:6px 8px;
 border-radius:6px;font-size:12px;display:none;max-width:320px}
code{font:12px ui-monospace,monospace}
#bar{display:none;padding:8px 20px;border-bottom:1px solid var(--line);gap:14px;align-items:center;flex-wrap:wrap}
#bar button{font:inherit;padding:3px 10px;border:1px solid var(--line);border-radius:6px;background:var(--panel);
 color:var(--fg);cursor:pointer}#bar input[type=range]{width:180px}
#toks{display:flex;flex-wrap:wrap;gap:2px;max-height:56px;overflow:auto;flex:1;min-width:200px}
.tk{font:12px ui-monospace,monospace;padding:1px 4px;border-radius:4px;cursor:pointer;white-space:pre;
 border:1px solid transparent}.tk:hover{border-color:var(--line)}.tk.on{background:var(--fg);color:var(--bg)}
#pred{color:var(--muted);font-size:12px;width:100%}#pred b{color:var(--fg)}
#tbar{display:none;padding:8px 20px;border-bottom:1px solid var(--line);gap:14px;align-items:center;flex-wrap:wrap}
#tbar button{font:inherit;padding:3px 10px;border:1px solid var(--line);border-radius:6px;background:var(--panel);
 color:var(--fg);cursor:pointer}#tbar canvas{margin:0;cursor:pointer}
.glow{pointer-events:none;transition:fill-opacity .15s}.node.dim{opacity:.45}
.pulse{pointer-events:none}canvas{display:block;margin:6px 0;image-rendering:pixelated;cursor:crosshair}
.hb{font:11px ui-monospace,monospace;padding:1px 6px;margin:0 2px 2px 0;border:1px solid var(--line);
 border-radius:4px;background:var(--panel);color:var(--fg);cursor:pointer}.hb.on{background:var(--fg);color:var(--bg)}
.bars{display:flex;align-items:flex-end;gap:1px;height:46px;margin:6px 0}.bars div{flex:1;background:var(--fg);opacity:.6}
.bars div.cur{opacity:1;background:var(--mix)}
.tk.fut{opacity:.15}.tk.gen{text-decoration:underline;text-decoration-color:var(--mix);text-underline-offset:3px}
#lensbox table{border-collapse:collapse;width:100%;font-size:12px;margin:4px 0 14px}#lensbox td{padding:0 4px;white-space:pre}
#lensbox tr.cur{background:var(--group);font-weight:600}#lensbox .pb{height:6px;background:var(--mix);border-radius:2px}
</style></head><body>
<header><h1 id="title"></h1><span class="stat">parameters <b id="np"></b></span>
<span class="stat">FLOPs per call <b id="nf"></b></span><span class="stat">blocks <b id="nb"></b></span>
__THEME_BUTTON__</header>
<div id="bar"><button id="play">▶ play</button><span class="stat">layer <b id="lyr"></b></span>
<input type="range" id="slide" min="0" value="0"><select id="speed"><option value="600">slow</option>
<option value="260" selected>normal</option><option value="90">fast</option></select>
<label class="stat" title="log scale shows ordinary activity next to rare huge values (massive activations)">
<input type="checkbox" id="logs" checked> log scale</label>
<span class="tk on" id="allp">all positions</span><div id="toks"></div><div id="pred"></div></div>
<div id="tbar"><button id="tplay">▶ play</button><span class="stat">step <b id="tstep"></b></span>
<input type="range" id="tslide" min="0" value="0"><select id="tmetric"></select>
<span class="stat">layer <b id="tlyr"></b></span><input type="range" id="tlayer" min="0" value="0" style="width:120px">
<canvas id="tloss" width="260" height="40" title="loss"></canvas><span class="stat" id="tlossv"></span></div>
<main><div id="wrap"><svg id="svg"></svg></div>
<aside><div id="lensbox"></div><div id="side"><h2>Select a block</h2><p class="stat">Click any block for its weight,
shapes, FLOPs and taps. Hover an edge for the operations along it.</p><div class="legend" id="legend"></div></div>
</aside></main>
<div id="tip"></div>
<script>
const S=__DATA__;
const $=s=>document.querySelector(s),NS="http://www.w3.org/2000/svg";
__THEME_JS__
const esc=s=>String(s).replace(/[&<>"]/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));
const fmt=n=>n>=1e12?(n/1e12).toFixed(2)+" T":n>=1e9?(n/1e9).toFixed(2)+" G":n>=1e6?(n/1e6).toFixed(2)+" M":n>=1e3?(n/1e3).toFixed(1)+" k":String(n);
const KIND={input:"input",output:"output",matmul:"weight matmul",lookup:"lookup (embedding)",scale:"gain (×weight)",
 bias:"bias (+weight)",mix:"activation × activation",merge:"residual merge",tap:"tap",op:"other op"};
$("#title").textContent=S.name;$("#np").textContent=fmt(S.totals.params);$("#nf").textContent=fmt(S.totals.flops);
$("#nb").textContent=S.nodes.length;
for(const k of ["matmul","lookup","scale","mix","merge","tap"])$("#legend").insertAdjacentHTML("beforeend",
 `<span><span class="sw" style="background:var(--${k})"></span>${KIND[k]}</span>`);
// layering: longest path from the inputs
const N=S.nodes,E=S.edges,ins=N.map(()=>[]),outs=N.map(()=>[]);
for(const e of E){outs[e.src].push(e);ins[e.dst].push(e)}
const layer=N.map(()=>0);{const deg=N.map((_,i)=>ins[i].length),q=N.filter((_,i)=>!deg[i]).map(n=>n.id);
 while(q.length){const v=q.shift();for(const e of outs[v]){layer[e.dst]=Math.max(layer[e.dst],layer[v]+1);
 if(--deg[e.dst]===0)q.push(e.dst)}}}
// long edges get a placeholder in every layer they cross, so they take their own lane instead of running
// behind blocks (Sugiyama-style); placeholders are items with ids >= N.length
const W=156,H=40,GX=28,GY=34,DW=14,items=N.map((n,i)=>({id:i,w:W,layer:layer[i],preds:[]}));
for(const e of E){let prev=e.src;e.pts=[];
 for(let l=layer[e.src]+1;l<layer[e.dst];l++){const d={id:items.length,w:DW,layer:l,preds:[prev],dummy:true};items.push(d);
  e.pts.push(d.id);prev=d.id}
 items[e.dst].preds.push(prev)}
const nL=Math.max(...layer)+1,rows=[...Array(nL)].map(()=>[]);for(const it of items)rows[it.layer].push(it.id);
const pos=items.map(()=>0),xs=items.map(()=>0);
const place=()=>{for(const r of rows){let x=0;r.forEach((v,i)=>{pos[v]=i;xs[v]=x+items[v].w/2;x+=items[v].w+GX})}};
place();
for(let s=0;s<8;s++){for(let l=1;l<nL;l++){const r=rows[l];
  const b=v=>items[v].preds.length?items[v].preds.reduce((a,p)=>a+xs[p],0)/items[v].preds.length:xs[v];
  const key=new Map(r.map(v=>[v,b(v)+(items[v].dummy?0.5:0)]));r.sort((a,c)=>key.get(a)-key.get(c))}place()}
const rowW=r=>r.reduce((a,v)=>a+items[v].w+GX,-GX),maxW=Math.max(...rows.map(rowW));
const cx=v=>60+(maxW-rowW(rows[items[v].layer]))/2+xs[v],cy=l=>30+l*(H+GY);
const X=v=>cx(v)-W/2,Y=v=>cy(layer[v]);
const svg=$("#svg"),width=120+maxW,height=60+nL*(H+GY);svg.setAttribute("width",width);svg.setAttribute("height",height);
const mk=(t,a,p=svg)=>{const e=document.createElementNS(NS,t);for(const k in a)e.setAttribute(k,a[k]);p.appendChild(e);return e};
// groups: bounding boxes of their members, outermost first
const gs=S.groups.slice().sort((a,b)=>a.path.split("/").length-b.path.split("/").length);
const inG=(n,g)=>n.path===g.path||n.path.startsWith(g.path+"/");
for(const g of gs){const mem=N.filter(n=>inG(n,g));if(!mem.length)continue;
 const d=g.path.split("/").length,pad=14-3*Math.min(d,3);
 const lo=Math.min(...mem.map(n=>layer[n.id])),hi=Math.max(...mem.map(n=>layer[n.id]));
 const lanes=E.filter(e=>inG(N[e.src],g)||inG(N[e.dst],g))      // lanes of edges touching the group, inside its rows
  .flatMap(e=>e.pts.filter(d=>items[d].layer>=lo&&items[d].layer<=hi).map(cx));
 const x0=Math.min(...mem.map(n=>X(n.id)),...lanes.map(x=>x-DW))-pad,
  x1=Math.max(...mem.map(n=>X(n.id)+W),...lanes.map(x=>x+DW))+pad,y0=Math.min(...mem.map(n=>Y(n.id)))-pad-14,y1=Math.max(...mem.map(n=>Y(n.id)))+H+pad;
 const G=mk("g",{class:"group"});mk("rect",{x:x0,y:y0,width:x1-x0,height:y1-y0,rx:10},G);
 mk("text",{x:x0+8,y:y0+12},G).textContent=g.path.split("/").pop()+(g.repeat>1?"  ×"+g.repeat:"")}
const tip=$("#tip");
function showTip(ev,h){tip.innerHTML=h;tip.style.display="block";tip.style.left=(ev.clientX+12)+"px";tip.style.top=(ev.clientY+12)+"px"}
for(const e of E){const P=[[cx(e.src),Y(e.src)+H]];for(const d of e.pts){const y=cy(items[d].layer);P.push([cx(d),y],[cx(d),y+H])}
 P.push([cx(e.dst),Y(e.dst)]);
 let d=`M${P[0][0]},${P[0][1]}`;for(let k=1;k<P.length;k++){const [a,b]=P[k-1],[c,f]=P[k];
  d+=a===c?` L${c},${f}`:` C${a},${(b+f)/2} ${c},${(b+f)/2} ${c},${f}`}
 const p=mk("path",{class:"edge",d});e.el=p;
 const hit=mk("path",{d,stroke:"transparent","stroke-width":10,fill:"none"});
 const ops=Object.entries(e.ops).map(([k,v])=>v>1?`${k}×${v}`:k).join(", ");
 hit.addEventListener("mousemove",ev=>{p.classList.add("hl");showTip(ev,`<b>${esc(N[e.src].label)} → ${esc(N[e.dst].label)}</b><br>
  ${esc(e.shape)}${e.label?"<br><b>"+esc(e.label)+"</b>":""}${ops?"<br><code>"+esc(ops)+"</code>":""}`)});
 hit.addEventListener("mouseleave",()=>{p.classList.remove("hl");tip.style.display="none"});
 if(e.label){const [a,b]=P[P.length-2],[c,f]=P[P.length-1];mk("text",{class:"elabel",x:(a+c)/2+5,y:(b+f)/2+3}).textContent=e.label}}
let sel=null;
for(const n of N){const G=mk("g",{class:"node",transform:`translate(${X(n.id)},${Y(n.id)})`});
 const col=n.kind==="input"||n.kind==="output"?"var(--io)":`var(--${n.kind})`;
 mk("rect",{width:W,height:H,rx:n.kind==="merge"?20:6,fill:"var(--panel)",stroke:col},G);
 n.glow=mk("rect",{class:"glow",x:1.5,y:1.5,width:W-3,height:H-3,rx:n.kind==="merge"?18:5,fill:col,"fill-opacity":0},G);
 mk("text",{x:10,y:17},G).textContent=n.label.length>18?n.label.slice(0,17)+"…":n.label;
 mk("text",{x:10,y:31,class:"sub"},G).textContent=(KIND[n.kind]||n.kind)+(n.taps.length&&n.kind!=="tap"?" · tap":"");
 n.el=G;G.addEventListener("click",()=>select(n))}
function select(n){if(sel)sel.el.classList.remove("sel");sel=n;n.el.classList.add("sel");
 for(const e of E)e.el.classList.toggle("hl",e.src===n.id||e.dst===n.id);
 const r=[["kind",KIND[n.kind]||n.kind],["group",n.path||"(top level)"],["repeats",n.repeat>1?"×"+n.repeat:"once"],
  ["op",n.prim?`<code>${esc(n.prim)}</code>`:"—"],["output",esc(n.out_shape)]];
 if(n.weight)r.push(["weight",`<code>${esc(n.weight)}</code>`],["weight shape",n.weight_shape.join(" × ")],
  ["parameters",(n.repeat>1?fmt(n.weight_params)+" per repeat, ":"")+fmt(n.weight_params*n.repeat)+(n.repeat>1?" total":"")]);
 if(n.flops)r.push(["FLOPs",fmt(n.flops)+(n.repeat>1?" per repeat, "+fmt(n.flops*n.repeat)+" total":"")]);
 if(n.taps.length)r.push(["taps",n.taps.map(t=>`<code>${esc(t)}</code>`).join("<br>")]);
 const io=(l,arr,k)=>arr.length?`<p class="stat" style="margin:10px 0 4px">${l}</p>`+arr.map(e=>`<div>${esc(N[e[k]].label)}
  <span class="stat">${esc(e.label||"")}</span></div>`).join(""):"";
 $("#side").innerHTML=`<h2>${esc(n.label)}</h2><table>${r.map(([a,b])=>`<tr><td>${a}</td><td>${b}</td></tr>`).join("")}</table>`
  +`<div id="actp"></div>`+io("from",ins[n.id],"src")+io("to",outs[n.id],"dst");if(window.actPanel)actPanel(n)}

// ---------------------------------------------------------------- recorded forward pass (viz.record)
let MODE=S.activity?"forward":"training";
const A=S.activity;
if(A){
const b64=s=>{const b=atob(s),u=new Uint8Array(b.length);for(let i=0;i<b.length;i++)u[i]=b.charCodeAt(i);return u};
const AN={};for(const id in A.nodes){const a=A.nodes[id];AN[id]=Object.assign({},a,{actU:b64(a.act),
 attnU:a.attn?b64(a.attn):null,writeU:a.write?b64(a.write):null})}
const P=A.positions;let posSel=-1,head=0;
const has=n=>!!AN[n.id];
// display scale: log1p(v·K)/log1p(K), K = a block's max over its median, so a few huge values (massive
// activations) don't hide the rest; K≈1 (no outliers) is close to linear
for(const id in AN){const u=Array.from(AN[id].actU).filter(x=>x>0).sort((a,b)=>a-b);
 const med=u.length?u[u.length>>1]/255:1;AN[id].K=Math.max(1,1/Math.max(med,1/255)-1)}
const disp=(a,v)=>$("#logs").checked&&a.K>1.5?Math.log1p(v*a.K)/Math.log1p(a.K):v;
const raw=(id,i)=>{const a=AN[id];i=Math.max(0,Math.min(i,a.layers-1));const o=i*a.positions;
 if(posSel<0||!a.per_position){let s=0;for(let p=0;p<a.positions;p++)s+=a.actU[o+p];return s/a.positions/255}
 return a.actU[o+Math.min(posSel,a.positions-1)]/255};
const val=(id,i)=>disp(AN[id],raw(id,i));
// timeline: rows before the repeated layers fire once, the repeated rows once per layer, then the rest
const isLoop=n=>has(n)&&AN[n.id].layers>1,loopN=N.filter(isLoop);
const loopL=loopN.length?Math.max(...loopN.map(n=>AN[n.id].layers)):1;
const rmin=loopN.length?Math.min(...loopN.map(n=>layer[n.id])):nL,rmax=loopN.length?Math.max(...loopN.map(n=>layer[n.id])):nL-1;
const GEN=A.kind==="generate",steps=[];
if(GEN){for(let p=A.prompt_len-1;p<P-1;p++){       // one frame per generated token: whole layers at a time
  steps.push({r:rmin-1,i:0,ph:0,p});if(loopN.length)for(let i=0;i<loopL;i++)steps.push({r:rmax,i,ph:1,p});
  steps.push({r:nL-1,i:0,ph:2,p})}}
else{for(let r=0;r<rmin&&r<nL;r++)steps.push({r,i:0,ph:0});
 if(loopN.length)for(let i=0;i<loopL;i++)for(let r=rmin;r<=rmax;r++)steps.push({r,i,ph:1});
 for(let r=rmax+1;r<nL;r++)steps.push({r,i:0,ph:2})}
const phase=n=>isLoop(n)?1:(layer[n.id]<rmin?0:2);
let k=steps.length-1,timer=null;
// which instance of n has fired by step k (-1: not yet)
function fired(n){const s=steps[k],r=layer[n.id];
 if(isLoop(n)){const sc=i=>Math.floor(i*AN[n.id].layers/loopL);if(s.ph===0)return -1;if(s.ph===2)return AN[n.id].layers-1;
  return r<=s.r?sc(s.i):(s.i?sc(s.i-1):-1)}
 const ph=phase(n);return (s.ph>ph||(s.ph===ph&&r<=s.r))?0:-1}
const curLayer=()=>{const s=steps[k];return s.ph===0?0:s.ph===2?loopL-1:s.i};
function render(){if(GEN){posSel=steps[k].p;const shown=steps[k].ph===2?posSel+1:posSel;
  document.querySelectorAll("#toks .tk").forEach(t=>{const i=+t.dataset.p;t.classList.toggle("fut",i>shown);
   t.classList.toggle("on",i===posSel)})}
 showLens();
 for(const n of N){const f=fired(n);n.el.classList.toggle("dim",f<0);
  n.glow.setAttribute("fill-opacity",f<0||!has(n)?0:(0.08+0.7*val(n.id,f)).toFixed(3))}
 $("#lyr").textContent=`${curLayer()+1} / ${loopL}`;$("#slide").value=curLayer();
 if(sel)actPanel(sel);showPred()}
function pulse(e,v,dur){const path=e.el,len=path.getTotalLength(),n=N[e.src];
 const col=n.kind==="input"||n.kind==="output"?"var(--io)":`var(--${n.kind})`;
 const c=mk("circle",{class:"pulse",r:(2+5*v).toFixed(1),fill:col,"fill-opacity":.85}),t0=performance.now();
 const f=t=>{const u=Math.min(1,(t-t0)/dur),p=path.getPointAtLength(u*len);c.setAttribute("cx",p.x);c.setAttribute("cy",p.y);
  u<1?requestAnimationFrame(f):c.remove()};requestAnimationFrame(f)}
function step(){const before=k<0?N.map(()=>-1):N.map(fired);k=(k+1)%steps.length;const dur=+$("#speed").value*(GEN?1.6:1);
 if(k>0)for(const n of N){const f=fired(n);if(f>=0&&f!==before[n.id]){const v=has(n)?val(n.id,f):0.4;
  for(const e of outs[n.id])pulse(e,v,dur*0.95)}}
 render();timer=setTimeout(step,k===steps.length-1?dur*5:GEN&&steps[k].ph===2?dur*3:dur)}
function stop(){clearTimeout(timer);timer=null;$("#play").textContent="▶ play"}
$("#play").onclick=()=>{if(timer)stop();else{$("#play").textContent="⏸ pause";if(k===steps.length-1)k=-1;step()}};
const sl=$("#slide");sl.max=loopL-1;sl.oninput=()=>{stop();const i=+sl.value,cp=steps[k].p;
 const j=steps.findIndex(s=>s.ph===1&&s.i===i&&s.r===rmax&&s.p===cp);k=j<0?steps.length-1:j;render()};
// token positions
const setPos=p=>{if(GEN){stop();const q=Math.max(A.prompt_len-1,Math.min(P-2,p));    // jump to that token's frame
  k=steps.findIndex(s=>s.p===q&&s.ph===2);render();return}
 posSel=p;document.querySelectorAll(".tk").forEach(t=>t.classList.toggle("on",+t.dataset.p===p));
 $("#allp").classList.toggle("on",p<0);render()};
if(GEN)$("#allp").style.display="none";
$("#allp").dataset.p=-1;$("#allp").onclick=()=>setPos(-1);
const toks=A.tokens||[...Array(P)].map((_,i)=>String(i));
toks.forEach((t,i)=>{const sp=document.createElement("span");sp.className="tk"+(GEN&&i>=A.prompt_len?" gen":"");sp.dataset.p=i;
 sp.textContent=t.replace(/\n/g,"⏎")||"·";sp.title="position "+i;sp.onclick=()=>setPos(i);$("#toks").appendChild(sp)});
function showLens(){const L=A.lens,box=$("#lensbox");if(!L){box.innerHTML="";return}
 const p=posSel<0?P-1:posSel,s=steps[k],row=s.ph===0?0:s.ph===2?L.layers.length-1:Math.min(L.layers.length-1,s.i+1);
 box.innerHTML=`<h2>logit lens</h2><p class="stat" style="margin:0">each layer's guess at the token after
  <b>${esc(toks[p])}</b>${GEN&&p+1<P?` (the model chose <b>${esc(toks[p+1])}</b>)`:""}</p><table>`+L.top[p].map((c,i)=>
  `<tr class="${i===row?"cur":""}" title="${esc(c.map(([t,q])=>t+" "+(100*q).toFixed(1)+"%").join(" · "))}">
  <td class="stat">${esc(L.layers[i])}</td><td>${esc(c[0][0].replace(/\n/g,"⏎"))}</td>
  <td style="width:40%"><div class="pb" style="width:${(100*c[0][1]).toFixed(0)}%"></div></td></tr>`).join("")+"</table>"}
function showPred(){const pr=A.predictions;if(!pr){$("#pred").textContent="";return}
 const p=posSel<0?P-1:posSel;$("#pred").innerHTML=`after <b>${esc(toks[p])}</b> (position ${p}) the model predicts: `+
  pr[p].map(([t,q])=>`<b>${esc(t.replace(/\n/g,"⏎"))}</b> ${(100*q).toFixed(1)}%`).join(" · ")}
$("#bar").style.display="flex";$("#logs").onchange=()=>render();
// side panel: the selected block's activity
function heat(cv,rowsN,colsN,get,cur,curCol,cell){cv.width=colsN*cell;cv.height=rowsN*cell;const g=cv.getContext("2d");
 const fg=getComputedStyle(document.body).color;g.fillStyle=fg;
 for(let r=0;r<rowsN;r++)for(let c=0;c<colsN;c++){g.globalAlpha=Math.max(0.02,get(r,c));g.fillRect(c*cell,r*cell,cell,cell)}
 g.globalAlpha=1;g.strokeStyle=getComputedStyle(document.documentElement).getPropertyValue("--mix");g.lineWidth=2;
 if(cur>=0)g.strokeRect(1,cur*cell+1,colsN*cell-2,cell-2);if(curCol>=0)g.strokeRect(curCol*cell+1,1,cell-2,rowsN*cell-2)}
window.fpanel=n=>{const box=$("#actp");if(!box)return;const a=AN[n.id];
 if(!a){box.innerHTML=n.kind==="output"&&A.predictions?`<p class="stat">Top predictions are in the bar above; pick a token.</p>`:"";return}
 const f=fired(n),li=f<0?0:f,v=raw(n.id,li)*a.max;
 let h=`<p class="stat" style="margin:12px 0 2px">activity${a.layers>1?` · layer ${li+1} of ${a.layers}`:""}${posSel>=0&&a.per_position?` · position ${posSel}`:" · mean over positions"}</p>
  <div>RMS of the output <b>${v.toPrecision(3)}</b> <span class="stat">(max ${a.max.toPrecision(3)})</span></div>`;
 if(a.write){const o=li*2*a.positions,m=t=>{if(posSel>=0)return a.writeU[o+t*a.positions+posSel]/255*a.write_max;
   let s=0;for(let p=0;p<a.positions;p++)s+=a.writeU[o+t*a.positions+p];return s/a.positions/255*a.write_max};
  const x=m(0),y=m(1),sm=Math.min(x,y),lg=Math.max(x,y);
  h+=`<div>inputs: RMS <b>${lg.toPrecision(3)}</b> (stream) + <b>${sm.toPrecision(3)}</b> (branch): the branch adds
   <b>${(100*sm/lg).toFixed(0)}%</b> of the stream's size</div>`}
 if(a.active)h+=`<p class="stat" style="margin:10px 0 0">units above zero going in, per layer</p><div class="bars">${a.active.map((q,i)=>
  `<div class="${i===li?"cur":""}" style="height:${(100*q).toFixed(0)}%" title="layer ${i+1}: ${(100*q).toFixed(1)}%"></div>`).join("")}</div>
  <div>layer ${li+1}: <b>${(100*a.active[li]).toFixed(1)}%</b> of units active</div>`;
 if(a.per_position&&(a.layers>1||a.positions>1))h+=`<p class="stat" style="margin:10px 0 0">layer × position (click to jump)</p><canvas id="hm"></canvas>`;
 else if(a.layers>1)h+=`<div class="bars">${[...Array(a.layers)].map((_,i)=>`<div class="${i===li?"cur":""}"
  style="height:${(100*val(n.id,i)).toFixed(0)}%"></div>`).join("")}</div>`;
 if(a.attnU){const [Lx,Hh,T,Sx]=a.attn_shape;head=Math.min(head,Hh-1);
  h+=`<p class="stat" style="margin:10px 0 2px">attention pattern, layer ${li+1}, head ${head+1} (row: query, column: key)</p>
   <div>${[...Array(Hh)].map((_,i)=>`<button class="hb ${i===head?"on":""}" data-h="${i}">${i+1}</button>`).join("")}</div><canvas id="am"></canvas>`}
 box.innerHTML=h;
 const hm=$("#hm");if(hm){const cell=Math.max(2,Math.min(12,Math.floor(320/a.positions)));
  heat(hm,a.layers,a.positions,(r,c)=>disp(a,a.actU[r*a.positions+c]/255),li,posSel,cell);
  hm.onclick=ev=>{const r=Math.floor(ev.offsetY/cell),c=Math.floor(ev.offsetX/cell);stop();
   const j=steps.findIndex(s=>s.ph===1&&s.i===Math.floor(r*loopL/a.layers)&&s.r===rmax);if(j>=0)k=j;setPos(c)}}
 const am=$("#am");if(am){const [Lx,Hh,T,Sx]=a.attn_shape,cell=Math.max(2,Math.min(10,Math.floor(320/Sx)));
  const off=(Math.min(li,Lx-1)*Hh+head)*T*Sx;heat(am,T,Sx,(r,c)=>a.attnU[off+r*Sx+c]/255,posSel<T?posSel:-1,-1,cell);
  document.querySelectorAll(".hb").forEach(b=>b.onclick=()=>{head=+b.dataset.h;actPanel(n)})}};
if(GEN)k=0;
render();window.frender=render;window.fstop=stop;
}

// ---------------------------------------------------------------- training timeline (viz.training)
const TR=S.training;
if(TR){
const b64t=s=>{const b=atob(s),u=new Uint8Array(b.length);for(let i=0;i<b.length;i++)u[i]=b.charCodeAt(i);return u};
const M=TR.metrics.map(m=>Object.assign({},m,{u:b64t(m.values)})),nS=TR.steps.length;
const names=[...new Set(M.map(m=>m.metric))];let t=nS-1,ly=0,ttimer=null;
$("#tmetric").innerHTML=names.map(x=>`<option>${esc(x)}</option>`).join("");
const maxL=Math.max(1,...M.map(m=>m.layers));$("#tlayer").max=maxL-1;$("#tslide").max=nS-1;
const mv=(m,s,l)=>m.u[s*m.layers+Math.min(l,m.layers-1)]/255;                // 0..1 within the metric's range
const real=(m,s,l)=>m.min+mv(m,s,l)*(m.max-m.min);
const loss=TR.scalars.loss;
function drawLoss(){const cv=$("#tloss");if(!loss){cv.style.display="none";return}const g=cv.getContext("2d"),W=cv.width,Hh=cv.height;
 g.clearRect(0,0,W,Hh);const v=loss.filter(x=>x!=null),lo=Math.min(...v),hi=Math.max(...v);
 g.strokeStyle=getComputedStyle(document.body).color;g.lineWidth=1.2;g.beginPath();
 loss.forEach((x,i)=>{if(x==null)return;const X=i/(nS-1||1)*(W-4)+2,Y=Hh-3-(x-lo)/((hi-lo)||1)*(Hh-6);i?g.lineTo(X,Y):g.moveTo(X,Y)});g.stroke();
 const X=t/(nS-1||1)*(W-4)+2;g.strokeStyle=getComputedStyle(document.documentElement).getPropertyValue("--mix");g.beginPath();
 g.moveTo(X,0);g.lineTo(X,Hh);g.stroke();$("#tlossv").textContent=loss[t]!=null?"loss "+loss[t].toFixed(3):""}
$("#tloss").onclick=ev=>{tstop();t=Math.round(ev.offsetX/$("#tloss").width*(nS-1));trender()};
function trender(){const met=$("#tmetric").value;for(const n of N)n.el.classList.remove("dim");
 $("#tstep").textContent=TR.steps[t].toLocaleString()+(TR.tokens?` · ${fmt(TR.tokens[t])} tokens`:"");$("#tslide").value=t;
 $("#tlyr").textContent=`${ly+1} / ${maxL}`;$("#tlayer").value=ly;
 for(const n of N){const m=M.find(x=>x.node===n.id&&x.metric===met);
  n.glow.setAttribute("fill-opacity",m?(0.08+0.75*mv(m,t,ly)).toFixed(3):0)}
 drawLoss();if(sel)tpanel(sel)}
function tstep(){t=(t+1)%nS;trender();ttimer=setTimeout(tstep,t===nS-1?1500:180)}
function tstop(){clearTimeout(ttimer);ttimer=null;$("#tplay").textContent="▶ play"}
$("#tplay").onclick=()=>{if(ttimer)tstop();else{$("#tplay").textContent="⏸ pause";if(t===nS-1)t=-1;tstep()}};
$("#tslide").oninput=()=>{tstop();t=+$("#tslide").value;trender()};
$("#tlayer").oninput=()=>{ly=+$("#tlayer").value;trender()};$("#tmetric").onchange=trender;
function theat(cv,m){const cell=Math.max(3,Math.min(14,Math.floor(320/nS))),rh=Math.max(4,Math.min(12,Math.floor(200/m.layers)));
 cv.width=nS*cell;cv.height=m.layers*rh;const g=cv.getContext("2d"),fg=getComputedStyle(document.body).color;g.fillStyle=fg;
 for(let l=0;l<m.layers;l++)for(let s=0;s<nS;s++){g.globalAlpha=Math.max(0.03,mv(m,s,l));g.fillRect(s*cell,l*rh,cell,rh)}
 g.globalAlpha=1;g.strokeStyle=getComputedStyle(document.documentElement).getPropertyValue("--mix");g.lineWidth=2;
 g.strokeRect(t*cell+1,1,cell-2,m.layers*rh-2);g.strokeRect(1,Math.min(ly,m.layers-1)*rh+1,nS*cell-2,rh-2);
 cv.onclick=ev=>{tstop();t=Math.min(nS-1,Math.floor(ev.offsetX/cell));ly=Math.min(m.layers-1,Math.floor(ev.offsetY/rh));trender()}}
window.tpanel=n=>{const box=$("#actp");if(!box)return;const ms=M.filter(m=>m.node===n.id);
 if(!ms.length){box.innerHTML="";return}
 box.innerHTML=`<p class="stat" style="margin:12px 0 2px">logged during training · rows: layers, columns: steps</p>`+
  ms.map((m,i)=>`<div style="margin-top:8px"><b>${esc(m.metric)}</b> at layer ${Math.min(ly,m.layers-1)+1}, step
   ${TR.steps[t].toLocaleString()}: <b>${real(m,t,ly).toPrecision(4)}</b> <span class="stat">(range ${m.min.toPrecision(3)}
   – ${m.max.toPrecision(3)})</span></div><canvas id="th${i}"></canvas>`).join("");
 ms.forEach((m,i)=>theat($("#th"+i),m))};
window.trender=trender;window.tstop2=tstop;
if(TR.unmatched.length)$("#legend").insertAdjacentHTML("afterend",`<p class="stat">not matched to a block:
 ${TR.unmatched.map(esc).join(", ")}</p>`);
}
// both a recording and a training timeline: one view at a time
window.actPanel=n=>{if(MODE==="training"&&window.tpanel)tpanel(n);else if(window.fpanel)fpanel(n)};
function setMode(m){MODE=m;if(window.fstop)fstop();if(window.tstop2)tstop2();
 $("#bar").style.display=m==="forward"&&A?"flex":"none";$("#tbar").style.display=m==="training"&&TR?"flex":"none";
 $("#lensbox").style.display=m==="forward"?"":"none";
 if(m==="forward"&&window.frender)frender();if(m==="training"&&window.trender)trender();if(sel)actPanel(sel)}
if(A&&TR){$("header").insertAdjacentHTML("beforeend",`<select id="mode"><option value="forward">${A.kind==="generate"?
 "generation":"forward pass"}</option><option value="training">training</option></select>`);$("#mode").onchange=ev=>setMode(ev.target.value)}
if(A||TR)setMode(MODE);
</script></body></html>
"""
_PAGE = _theme.apply(_PAGE, on_change="if(typeof sel!=='undefined'&&sel&&window.actPanel)actPanel(sel);"
                     "if(typeof MODE!=='undefined'&&MODE==='training'&&window.trender)trender();")

