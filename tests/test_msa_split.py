"""data/msa_split.py: the one msa-split-v1 hash of the package."""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from masked_stellar_autoencoder.data import msa_split as M

ROOT = Path(__file__).resolve().parents[1]


def _builder():
    # reuse the module test_msa_split_v1 registered: replacing it in sys.modules
    # would break the pickling of its pool workers
    if "build_msa_split_v1" in sys.modules:
        return sys.modules["build_msa_split_v1"]
    if str(ROOT / "scripts") not in sys.path:
        sys.path.insert(0, str(ROOT / "scripts"))
    spec = importlib.util.spec_from_file_location(
        "build_msa_split_v1", ROOT / "scripts" / "build_msa_split_v1.py"
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_spec_test_vectors_and_salt():
    M.check_test_vectors()
    assert hex(M.SALT64) == "0xb6f6e5353645106b"


def test_agrees_with_frozen_builder_and_v11():
    from masked_stellar_autoencoder.v11 import data as v11

    B = _builder()
    rng = np.random.default_rng(0)
    keys = (rng.integers(0, 12 * 4**12, 20000) << 35) + rng.integers(0, 2**30, 20000)
    np.testing.assert_array_equal(M.unit(keys), B.unit(keys))
    np.testing.assert_array_equal(M.hash_partition(keys), B.partition_of(B.unit(keys)))
    np.testing.assert_array_equal(
        M.unit(keys, M.REC_SALT64), B.unit(keys, B.salt64(B.REC_SALT))
    )
    assert v11.split_unit is M.unit and v11.split_partition is M.partition_of
    frac = np.bincount(M.hash_partition(keys), minlength=4) / len(keys)
    np.testing.assert_allclose(frac, [0.75, 0.05, 0.08, 0.12], atol=0.01)


def test_float_ids_are_refused():
    with pytest.raises(TypeError):
        M.unit(np.array([1.0e18]))


def test_overrides_take_precedence(tmp_path):
    keys = np.array([4185355646116022528, 4398046511104, 4295806720, 4295806753])
    assert M.hash_partition(keys).tolist() == [0, 1, 2, 3]
    pd.DataFrame(
        dict(
            source_id=keys[:2], partition=np.array([3, 4], np.uint8),
            group_id=np.array([7, -1], np.int32), input_class=np.array([0, 1], np.uint8),
            reserved_reason=["", "gbs_v3"],
        )
    ).to_parquet(tmp_path / "overrides.parquet")  # fmt: skip
    split = M.MsaSplit.from_freeze(tmp_path)
    assert split.partition(keys).tolist() == [3, 4, 2, 3]
    assert split.group_id(keys).tolist() == [7, -1, -1, -1]
    assert split.reserved_reason(keys).tolist() == ["", "gbs_v3", "", ""]


def test_string_keys_match_the_spec_vector():
    u = M.string_unit(["grp:hr23:Melotte_22"])
    assert u[0] == pytest.approx(0.440677168076, abs=1e-12)
    B = _builder()
    assert int(M.string_key64(["gdr4:42"])[0]) == B.key64("gdr4:42")


def test_dr4_partition_routes():
    # DR3 ids with known hash partitions; overrides put 7 in TEST and 8 in QA_RESERVED
    dr3 = np.arange(1, 400, dtype=np.int64) * 7919
    hp = M.hash_partition(dr3)
    fit3 = dr3[hp == M.FIT][:4]
    test3 = dr3[hp == M.TEST][:1]
    split = M.MsaSplit([fit3[2]], [M.RESERVED])
    m4 = [10, 11, 12, 13, 13, 14, 14, 15]
    m3 = [fit3[0], test3[0], test3[0], fit3[0], test3[0], fit3[1], fit3[2], fit3[3]]
    dr4 = np.array([10, 11, 12, 13, 14, 99, 15], np.int64)
    part, route = M.dr4_partition(split, dr4, m4, m3)
    # 10: fit3[0] also parents 13, so 10 is one of its split children
    assert part[0] == M.FIT and route[0] == M.SPLIT
    # 15: one-to-one
    assert part[6] == M.FIT and route[6] == M.UNIQUE
    # 11, 12: children of a split TEST source: both TEST
    assert part[1] == part[2] == M.TEST
    assert route[1] == route[2] == M.SPLIT
    # 13: merge of FIT and TEST -> TEST; 14: merge of FIT and reserved -> reserved
    assert part[3] == M.TEST and route[3] == M.MERGED
    assert part[4] == M.RESERVED and route[4] == M.MERGED
    # 99: DR4-only -> hash of the string key
    assert route[5] == M.GDR4
    assert part[5] == M.partition_of(M.string_unit(["gdr4:99"]))[0]


def test_dr4_partition_never_leaves_held_out():
    rng = np.random.default_rng(3)
    dr3 = rng.integers(1, 2**62, 5000)
    m4 = rng.integers(1, 3000, 5000)  # many merges and splits
    split = M.MsaSplit([], [])
    part, _ = M.dr4_partition(split, np.unique(m4), m4, dr3)
    for d4, p in zip(np.unique(m4), part):
        assert p == M.hash_partition(dr3[m4 == d4]).max()
