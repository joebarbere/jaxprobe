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
import html
import json
import math
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

import jax
import numpy as np

from . import core

__all__ = ["structure", "summary", "to_html"]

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
def structure(fn: Callable, *args, params_argnum: int = 0, name: str = "model", collapse: bool = True,
              **kwargs) -> dict:
    """Trace fn(*args, **kwargs) and return its architecture as a JSON-ready dict: anchors ("nodes"), dataflow
    between them ("edges"), the groups that scopes and scans make ("groups"), the taps, and totals. Arguments
    may be arrays or `jax.ShapeDtypeStruct`s. `params_argnum` says which argument holds the weights; the
    others are inputs. FLOPs count matmuls only (2 × multiply-adds), per call, all repeats included in totals.

    collapse=True folds identical sibling groups whose names differ only by a number (layers written as a Python
    loop under `jaxprobe.scope(f"layer{i}")`) into one group drawn once, as `scan` layers are. Each node lists
    the jaxpr op behind each of its instances in "ops"."""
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
    return {"name": name, "nodes": nodes, "edges": edge_list, "groups": sorted(groups.values(), key=lambda g: g["path"]),
            "taps": sorted({t for ts in taps.values() for t in ts}),
            "weights": {p[0]: {"shape": list(p[1]), "params": p[2]} for p in pnames.values()},
            "totals": {"params": int(total_params), "flops": int(total_flops), "anchors": len(nodes),
                       "ops": len(ops)}}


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
:root{--bg:#fbfaf7;--fg:#1d1d1b;--muted:#6b6a64;--line:#d9d6cc;--panel:#ffffff;
 --matmul:#3b6fb6;--lookup:#7a5aa8;--scale:#9a8c5b;--bias:#9a8c5b;--mix:#c0603a;--merge:#2e8a6e;--tap:#888;--op:#a8326e;
 --io:#1d1d1b;--group:#efece4}
@media (prefers-color-scheme:dark){:root{--bg:#161614;--fg:#ecebe6;--muted:#9c9a92;--line:#3a3935;--panel:#1f1f1c;
 --matmul:#7aa4e0;--lookup:#b394dd;--scale:#cbbd8a;--bias:#cbbd8a;--mix:#e98d68;--merge:#5cc4a2;--tap:#aaa;--op:#e07aab;
 --io:#ecebe6;--group:#24231f}}
*{box-sizing:border-box}body{margin:0;font:14px/1.45 system-ui,sans-serif;background:var(--bg);color:var(--fg)}
header{padding:14px 20px;border-bottom:1px solid var(--line);display:flex;gap:24px;align-items:baseline;flex-wrap:wrap}
h1{font-size:18px;margin:0}.stat{color:var(--muted)}.stat b{color:var(--fg);font-variant-numeric:tabular-nums}
main{display:grid;grid-template-columns:1fr 340px;height:calc(100vh - 56px)}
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
</style></head><body>
<header><h1 id="title"></h1><span class="stat">parameters <b id="np"></b></span>
<span class="stat">FLOPs per call <b id="nf"></b></span><span class="stat">blocks <b id="nb"></b></span></header>
<main><div id="wrap"><svg id="svg"></svg></div>
<aside id="side"><h2>Select a block</h2><p class="stat">Click any block for its weight, shapes, FLOPs and taps.
Hover an edge for the operations along it.</p><div class="legend" id="legend"></div></aside></main>
<div id="tip"></div>
<script>
const S=__DATA__;
const $=s=>document.querySelector(s),NS="http://www.w3.org/2000/svg";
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
  +io("from",ins[n.id],"src")+io("to",outs[n.id],"dst")}
</script></body></html>
"""
