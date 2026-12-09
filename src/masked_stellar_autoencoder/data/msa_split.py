"""``msa-split-v1`` partitions for Gaia DR3 source ids, and Gaia DR4 sources.

Spec: ``docs/programme/data.md`` section 3, ``docs/programme/datasets.yaml``;
frozen at ``/arc/projects/astroai/msa/runs/msa_split_v1`` by
``scripts/build_msa_split_v1.py``. The base partition is a pure function of the
key (salted splitmix64 of ``source_id``); the freeze stores only the objects it
moved, in ``overrides.parquet`` (co-natal group members, which take their
group's partition, and reserved QA objects). So a star's frozen partition is
its override when it has one, else its hash partition: exactly what the
per-pixel ``assignment/`` files hold, without reading 1.8B rows.

Partition codes: 0 FIT, 1 DEV, 2 CAL, 3 TEST, 4 QA_RESERVED. Input classes
(from the freeze where listed): 0 X, 1 P, 2 G, 3 N.

This is the one implementation of the hash in the package (the v11 data
streamer and the evaluator import it); the frozen builder
``scripts/build_msa_split_v1.py`` keeps its own copy, whose script checksum is
part of the freeze, and ``tests/test_msa_split.py`` checks the two agree.

Gaia DR4 (data.md sections 3.3 and 3.8, ``dr4_partition``): a DR4 source matched
to DR3 takes its DR3 star's frozen partition; every child of a DR3 source split
in DR4 takes the parent's; a DR4 source merging several DR3 sources takes the
most held-out of theirs (QA_RESERVED > TEST > CAL > DEV > FIT); a DR4 source
without a DR3 counterpart hashes the string key ``gdr4:<source_id>``. Nothing
moves out of a held-out role, so this is a minor version of the spec.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

SPEC = "msa-split-v1"
FREEZE = Path("/arc/projects/astroai/msa/runs/msa_split_v1")
EDGES = (0.75, 0.80, 0.88)
PARTITIONS = ("FIT", "DEV", "CAL", "TEST", "QA_RESERVED")
FIT, DEV, CAL, TEST, RESERVED = range(5)
INPUT_CLASSES = ("X", "P", "G", "N")
# datasets.yaml hash.test_vectors (integer keys)
TEST_VECTORS = (
    (4185355646116022528, 0.662500593453, FIT),
    (4398046511104, 0.798229566688, DEV),
    (4295806720, 0.852028592613, CAL),
    (4295806753, 0.882257348434, TEST),
)


def salt64(salt: bytes = b"msa-split-v1") -> int:
    return int.from_bytes(hashlib.sha256(salt).digest()[:8], "little")


SALT64 = salt64()
REC_SALT64 = salt64(b"msa-rec-v1")  # nested REC samples: unit(key, REC_SALT64) < rate


def unit(source_id, salt: int = SALT64) -> np.ndarray:
    """Salted splitmix64 finaliser: Gaia ids -> float64 in [0, 1)."""
    a = np.asarray(source_id)
    if a.dtype.kind == "f":
        raise TypeError("source ids stored as float lose precision")
    a = a.astype(np.int64)
    if np.any(a < 0):
        raise ValueError("negative source id")
    return _unit64(a.view(np.uint64), salt)


def string_key64(keys) -> np.ndarray:
    """String keys (``gdr4:...``, ``grp:...``) -> uint64 with the top bit set."""
    top = np.uint64(1 << 63)
    return np.fromiter(
        (
            np.uint64(int.from_bytes(hashlib.sha256(k.encode()).digest()[:8], "little"))
            | top
            for k in keys
        ),
        np.uint64,
    )


def string_unit(keys, salt: int = SALT64) -> np.ndarray:
    return _unit64(string_key64(keys), salt)


def _unit64(z, salt: int) -> np.ndarray:
    z = np.asarray(z, np.uint64) ^ np.uint64(salt)
    with np.errstate(over="ignore"):
        z = z + np.uint64(0x9E3779B97F4A7C15)
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    z = z ^ (z >> np.uint64(31))
    return (z >> np.uint64(11)).astype(np.float64) * 2.0**-53


def partition_of(u) -> np.ndarray:
    """Partition code (0 FIT .. 3 TEST) of unit-hash values."""
    return np.searchsorted(np.asarray(EDGES), np.asarray(u), side="right").astype(
        np.uint8
    )


def hash_partition(source_id) -> np.ndarray:
    """Partition from the hash alone (no groups, no reservations)."""
    return partition_of(unit(source_id))


class MsaSplit:
    """Frozen ``msa-split-v1`` assignment: hash partition + freeze overrides."""

    def __init__(self, override_ids, override_partition, override_group=None,
                 override_class=None, reason=None):  # fmt: skip
        ids = np.asarray(override_ids, np.int64)
        order = np.argsort(ids, kind="stable")
        self._ids = ids[order]
        self._part = np.asarray(override_partition, np.uint8)[order]
        n = len(ids)
        self._group = (
            np.asarray(override_group, np.int64)[order]
            if override_group is not None
            else np.full(n, -1, np.int64)
        )
        self._cls = (
            np.asarray(override_class, np.int16)[order]
            if override_class is not None
            else np.full(n, -1, np.int16)
        )
        self._reason = (
            np.asarray(reason, object)[order]
            if reason is not None
            else np.full(n, "", object)
        )

    @classmethod
    def from_freeze(cls, freeze=FREEZE) -> MsaSplit:
        import pandas as pd

        o = pd.read_parquet(
            Path(freeze) / "overrides.parquet",
            columns=[
                "source_id",
                "partition",
                "group_id",
                "input_class",
                "reserved_reason",
            ],
        )
        return cls(
            o["source_id"].to_numpy(np.int64), o["partition"].to_numpy(np.uint8),
            o["group_id"].to_numpy(np.int64), o["input_class"].to_numpy(np.int16),
            o["reserved_reason"].fillna("").to_numpy(object),
        )  # fmt: skip

    def _lookup(self, source_id):
        sid = np.asarray(source_id, np.int64)
        if not len(self._ids):
            return sid, np.zeros(len(sid), np.int64), np.zeros(len(sid), bool)
        pos = np.searchsorted(self._ids, sid).clip(max=len(self._ids) - 1)
        return sid, pos, self._ids[pos] == sid

    def partition(self, source_id) -> np.ndarray:
        """Frozen partition code (0-4) per id."""
        sid, pos, hit = self._lookup(source_id)
        out = hash_partition(sid)
        out[hit] = self._part[pos[hit]]
        return out

    def group_id(self, source_id) -> np.ndarray:
        """Row of ``groups.parquet`` (-1 when the star is in no group)."""
        sid, pos, hit = self._lookup(source_id)
        out = np.full(len(sid), -1, np.int64)
        out[hit] = self._group[pos[hit]]
        return out

    def reserved_reason(self, source_id) -> np.ndarray:
        sid, pos, hit = self._lookup(source_id)
        out = np.full(len(sid), "", object)
        out[hit] = self._reason[pos[hit]]
        return out


def check_test_vectors() -> None:
    for key, u_spec, part in TEST_VECTORS:
        u = float(unit(np.array([key]))[0])
        if abs(u - u_spec) > 1e-12 or int(hash_partition(np.array([key]))[0]) != part:
            raise AssertionError(f"msa-split-v1 test vector failed for {key}")


# dr4_partition routes
DR4_ROUTES = ("gdr4", "unique", "split", "merged")
GDR4, UNIQUE, SPLIT, MERGED = range(4)


def dr4_partition(split: MsaSplit, dr4_source_id, match_dr4, match_dr3):
    """Partition and key route of Gaia DR4 sources (data.md section 3.8).

    ``match_dr4``/``match_dr3`` are the accepted DR3<->DR4 match pairs (from
    ``dr4_dr3_neighbourhood``, after the caller's separation and magnitude cuts);
    pass every pair touching the requested sources so splits and merges are seen.
    Returns ``(partition uint8, route uint8)``, routes indexing ``DR4_ROUTES``.
    """
    dr4 = np.asarray(dr4_source_id, np.int64)
    part = np.zeros(len(dr4), np.uint8)
    route = np.full(len(dr4), GDR4, np.uint8)
    m4 = np.asarray(match_dr4, np.int64)
    m3 = np.asarray(match_dr3, np.int64)
    if len(m4) != len(m3):
        raise ValueError("match_dr4 and match_dr3 differ in length")
    hit = np.zeros(len(dr4), bool)
    if len(m4):
        pairs = np.unique(np.stack([m4, m3], axis=1), axis=0)
        m4, m3 = pairs[:, 0], pairs[:, 1]
        role = split.partition(m3)
        u3, inv3, n_children = np.unique(m3, return_inverse=True, return_counts=True)
        u4, inv4, n_parents = np.unique(m4, return_inverse=True, return_counts=True)
        best = np.zeros(len(u4), np.uint8)
        np.maximum.at(best, inv4, role)  # codes are ordered FIT < ... < QA_RESERVED
        is_split = np.zeros(len(u4), bool)
        np.logical_or.at(is_split, inv4, n_children[inv3] > 1)
        r = np.where(n_parents > 1, MERGED, np.where(is_split, SPLIT, UNIQUE))
        pos = np.searchsorted(u4, dr4).clip(max=len(u4) - 1)
        hit = u4[pos] == dr4
        part[hit] = best[pos[hit]]
        route[hit] = r[pos[hit]]
    new = ~hit
    if new.any():
        part[new] = partition_of(string_unit(f"gdr4:{i}" for i in dr4[new]))
    return part, route
