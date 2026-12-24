"""data/sensus.py: a small release read back, with its pins, filters and split roles."""

import hashlib
import json

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from masked_stellar_autoencoder.data import msa_split as M
from masked_stellar_autoencoder.data import sensus as S

BIG = 4295806753  # hashes to TEST (msa_split.TEST_VECTORS)
DR4 = 5853498713190525696  # not exactly representable as a float


def _labels(ids, fe_h, q, **more):
    n = len(ids)
    return pa.table({
        "measurement_id": pa.array(range(n), pa.int64()),
        "gaia_dr4_source_id": pa.array(ids, pa.int64()),
        "catalogue_id": ["survey_a"] * n,
        "independence_key": [f"s{i}" for i in range(n)],
        "snr": pa.array([30.0] * n, pa.float32()),
        "fe_h": pa.array(fe_h, pa.float32()),
        "fe_h_err": pa.array([0.1] * n, pa.float32()),
        "fe_h_q": pa.array(q, pa.int8()),
        **more,
    })  # fmt: skip


@pytest.fixture
def release(tmp_path):
    root = tmp_path / "20260101"
    files = {
        "catalogues.parquet": pa.table({
            "catalogue_id": ["survey_a", "held", "absent", "from_xp"],
            "role": ["survey", "reserved", "survey", "comparator"],
            "has_labels": [True, True, False, True],
        }),
        "catalogue_labels.parquet": pa.table({
            "catalogue_id": ["survey_a", "survey_a", "held", "absent", "from_xp"],
            "label": ["fe_h", "age", "fe_h", "fe_h", "fe_h"],
            "l1_column": ["fe_h", "age", "fe_h", "fe_h", "fe_h"],
            "msa_trainable": [True, True, True, True, False],
        }),
        "dr3_relation.parquet": pa.table({
            "source_id": [DR4 + 1, DR4 + 3],
            "dr3_source_id": [BIG, BIG],
            "probable_match": [True, False],
        }),
        "labels/survey_a/dataset/Norder=0/Dir=0/Npix=1.parquet": _labels(
            [DR4 + 1, None, DR4 + 2, DR4 + 3], [-2.5, -1.0, None, 0.1], [0, 0, 0, 3]
        ),
        "labels/survey_a/dataset/Norder=0/Dir=0/Npix=2.parquet": _labels(
            [DR4 + 4], [-0.2], [1]
        ),
    }  # fmt: skip
    lock = {"files": {}}
    for name, table in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(table, path)
        sha = hashlib.sha256(path.read_bytes()).hexdigest()
        lock["files"][name] = {"sha256": sha, "bytes": path.stat().st_size}
    (root / "lock.json").write_text(json.dumps(lock))
    return root


def _open(root):
    sha = hashlib.sha256((root / "lock.json").read_bytes()).hexdigest()
    return S.open_release(root.name, sha, root=root.parent)


def test_only_the_pinned_release_opens(release):
    with pytest.raises(ValueError, match="the config pins"):
        S.open_release(release.name, "0" * 64, root=release.parent)
    r = _open(release)
    pq.write_table(pa.table({"catalogue_id": ["x"]}), release / "catalogues.parquet")
    with pytest.raises(ValueError, match="differs from the release's lock"):
        r.trainable()


def test_trainable_leaves_out_reserved_absent_and_xp_derived(release):
    use = _open(release).trainable()
    assert use.values.tolist() == [["survey_a", "fe_h"]]


def test_measurements_keep_ids_exact_and_drop_what_is_not_a_label(release):
    r = _open(release)
    rows = pa.concat_tables(r.measurements(r.trainable()))
    assert rows["gaia_dr4_source_id"].to_pylist() == [DR4 + 1]
    assert rows["value"].to_pylist() == [-2.5]
    assert rows["label"].to_pylist() == ["fe_h"]
    assert rows["survey"].to_pylist() == [None]  # a column the table does not have
    rows = pa.concat_tables(r.measurements(r.trainable(), (S.GOOD, S.WARN)))
    assert rows["gaia_dr4_source_id"].to_pylist() == [DR4 + 1, DR4 + 4]


def test_a_missing_file_raises(release):
    r = _open(release)
    (release / "labels/survey_a/dataset/Norder=0/Dir=0/Npix=2.parquet").unlink()
    with pytest.raises(FileNotFoundError):
        list(r.measurements(r.trainable()))


def test_roles_go_through_the_dr3_counterpart(release):
    split = M.MsaSplit([], [])
    role = _open(release).partition(split, np.array([DR4 + 1, DR4 + 3]))
    assert role[0] == M.TEST  # its DR3 star is a TEST star
    assert role[1] == M.partition_of(M.string_unit([f"gdr4:{DR4 + 3}"]))[0]
