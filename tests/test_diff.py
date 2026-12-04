"""io.diff: auditing weight edits (how many weights, which rows and columns, which layers, what rank)."""
import ml_dtypes
import numpy as np
import pytest

from jaxprobe import io, steer


def _tree(seed=0):
    r = np.random.default_rng(seed)
    return {"embed": r.normal(size=(50, 16)).astype(np.float32),
            "layers": {"w_down": r.normal(size=(4, 32, 16)).astype(np.float32),     # stacked (L, in, d)
                       "norm": np.ones((4, 16), np.float32)},
            "steps": np.arange(5, dtype=np.int32)}


def test_identical_is_empty():
    t = _tree()
    rep = io.diff(t, _tree())
    assert rep["changed"] == {} and rep["unchanged"] == 4 and rep["changed_elements"] == 0
    assert rep["params"] == 50 * 16 + 4 * 32 * 16 + 4 * 16 + 5


def test_orthogonalize_is_rank_one_everywhere_it_writes():
    t = _tree()
    u = np.random.default_rng(1).normal(size=16).astype(np.float32)
    e = {**t, "embed": np.asarray(steer.orthogonalize(t["embed"], u)),
         "layers": {**t["layers"], "w_down": np.asarray(steer.orthogonalize(t["layers"]["w_down"], u))}}
    rep = io.diff(t, e)
    assert set(rep["changed"]) == {"embed", "layers.w_down"}
    assert rep["changed"]["embed"]["rank"] == 1 and rep["changed"]["embed"]["fraction"] > 0.99
    w = rep["changed"]["layers.w_down"]
    assert w["rank"] == 1 and w["rank_per_slice"] == [1, 1, 1, 1] and w["slices"] == [0, 1, 2, 3]


def test_column_sparse_edit_reports_columns_and_rank():
    """Sparks-style: subtract one direction from a few output columns of one layer only."""
    t = _tree()
    w = t["layers"]["w_down"].copy()
    cols = [2, 5, 11]
    d = np.random.default_rng(2).normal(size=32).astype(np.float32)
    w[2][:, cols] -= 0.1 * d[:, None]
    rep = io.diff(t, {**t, "layers": {**t["layers"], "w_down": w}})
    s = rep["changed"]["layers.w_down"]
    assert s["slices"] == [2] and s["cols"] == 3 and s["col_idx"] == cols and s["rows"] == 32
    assert s["rank"] == 1 and s["changed"] == 32 * 3
    assert rep["changed_elements"] == 96


def test_bf16_rounding_noise_does_not_inflate_rank():
    r = np.random.default_rng(3)
    w = r.normal(size=(64, 96)).astype(ml_dtypes.bfloat16)
    u = r.normal(size=96).astype(np.float32)
    e = np.asarray(steer.orthogonalize(w, u))                # computed in float32, cast back to bfloat16
    s = io.diff({"w": w}, {"w": e})["changed"]["w"]
    assert s["rank"] == 1 and s["sv"][1] < 0.1 * s["sv"][0]   # the noise floor is there, but small


def test_dense_full_rank_change_and_int_tensors():
    t = _tree()
    r = np.random.default_rng(4)
    e = {**t, "embed": t["embed"] + 0.01 * r.normal(size=t["embed"].shape).astype(np.float32),
         "steps": t["steps"] + np.array([0, 0, 1, 0, 0], np.int32)}
    rep = io.diff(t, e)
    assert rep["changed"]["embed"]["rank"] >= 14                 # a random 50 x 16 change is (nearly) full rank
    assert abs(rep["changed"]["embed"]["rel_norm"] - 0.01) < 0.003
    assert rep["changed"]["steps"] == {"shape": [5], "dtype": "int32", "changed": 1, "fraction": 0.2}


def test_paths_match_pytrees_and_report_structure_changes(tmp_path):
    t = _tree()
    e = {**t, "embed": t["embed"].copy(), "extra": np.zeros(3, np.float32),
         "layers": {**t["layers"], "norm": np.ones((4, 8), np.float32)}}
    e["embed"][7, 3] += 1.0
    io.save(tmp_path / "a", t)
    io.save(tmp_path / "b", e, shard_size=600)                    # sharded differently from a
    rp, rt = io.diff(tmp_path / "a", tmp_path / "b"), io.diff(t, e)
    assert rp == rt
    assert rp["only_b"] == ["extra"] and list(rp["mismatched"]) == ["layers.norm"]
    s = rp["changed"]["embed"]
    assert s["changed"] == 1 and s["row_idx"] == [7] and s["col_idx"] == [3] and s["rank"] == 1
    assert io.diff(tmp_path / "a", tmp_path / "b", match="layers.*")["changed"] == {}
    txt = io.summary(rp)
    assert "1 tensors changed" in txt and "only in b: extra" in txt and "embed" in txt


def test_hf_flat_names_and_svd_cap():
    a = {"model.layers.0.mlp.down_proj.weight": np.zeros((8, 12), np.float32)}
    b = {"model.layers.0.mlp.down_proj.weight": np.ones((8, 12), np.float32)}
    assert io.diff(a, b)["changed"]["model.layers.0.mlp.down_proj.weight"]["rank"] == 1
    assert io.diff(a, b, max_svd=4)["changed"]["model.layers.0.mlp.down_proj.weight"]["rank"] is None
    with pytest.raises(ValueError):
        io.diff({"a": {"b.c": np.ones(1)}}, {"a": {"b.c": np.ones(1)}})   # a nested key with a dot is ambiguous
