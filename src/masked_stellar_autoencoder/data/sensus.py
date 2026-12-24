"""Read stellar labels from a sensus release, with their msa-split-v1 roles.

A release (``/arc/projects/hats/sensus/<tag>``) holds one HATS table per
published catalogue, one row per measurement, matched by position to Gaia DR4.
Values stay as published; nothing is averaged here. ``lock.json`` lists the
sha256 of every file, so its own sha256 pins the release: ``open_release``
refuses any other, and a registry file is checked against the lock when read.

    release = open_release("20261224", lock_sha256="...")
    use = release.trainable(("teff", "logg", "fe_h", "m_h", "alpha"))
    for rows in release.measurements(use):      # one long table per parquet file
        role = release.partition(split, rows["gaia_dr4_source_id"])

``trainable`` keeps the labels the registry marks ``msa_trainable``: measured or
compiled from measurements, and not derived from XP, photometry or astrometry,
which are MSA's inputs. Catalogues reserved for evaluation are left out.

``partition`` goes through the release's own DR4-DR3 table, because the split is
keyed on DR3 ids: a DR4 id hashed as if it were new could move a TEST star into
FIT.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from masked_stellar_autoencoder.data.msa_split import dr4_partition

RELEASES = Path("/arc/projects/hats/sensus")
LABELS = ("teff", "logg", "fe_h", "m_h", "alpha")
GOOD, WARN, CENSORED, BAD, UNKNOWN = range(5)  # sensus's quality codes
# the columns of ``measurements``: the row's own, then the label's (``value`` + suffix)
ROW = {
    "measurement_id": pa.int64(),
    "gaia_dr4_source_id": pa.int64(),
    "catalogue_id": pa.string(),
    "survey": pa.string(),
    "pipeline": pa.string(),
    "dependency_group": pa.string(),
    "independence_key": pa.string(),
    "snr": pa.float64(),
}
VALUE = {
    "": pa.float64(),
    "_err": pa.float64(),
    "_err_kind": pa.string(),
    "_bound": pa.string(),
    "_kind": pa.string(),
    "_q": pa.int64(),
}


def _sha256(path: Path) -> str:
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def open_release(tag: str, lock_sha256: str, root: Path = RELEASES) -> Release:
    path = Path(root) / tag
    found = _sha256(path / "lock.json")
    if found != lock_sha256:
        raise ValueError(
            f"{path}/lock.json has sha256 {found}, the config pins {lock_sha256}"
        )
    return Release(path, json.loads((path / "lock.json").read_text()))


@dataclass
class Release:
    path: Path
    lock: dict

    def table(self, name: str) -> pd.DataFrame:
        """A registry file of the release, checked against the lock."""
        if _sha256(self.path / name) != self.lock["files"][name]["sha256"]:
            raise ValueError(f"{self.path / name} differs from the release's lock.json")
        return pq.read_table(self.path / name).to_pandas(integer_object_nulls=True)

    def trainable(self, labels=LABELS) -> pd.DataFrame:
        """The (catalogue, label) pairs MSA may train on: ``catalogue_id``, ``label``."""
        cats = self.table("catalogues.parquet")
        cats = cats[cats["has_labels"] & (cats["role"] != "reserved")]
        pairs = self.table("catalogue_labels.parquet")
        pairs = pairs[
            pairs["msa_trainable"]
            & pairs["l1_column"].isin(labels)
            & pairs["catalogue_id"].isin(cats["catalogue_id"])
        ]
        out = pairs[["catalogue_id", "l1_column"]].drop_duplicates()
        return out.rename(columns={"l1_column": "label"}).reset_index(drop=True)

    def files(self, catalogue: str) -> list[Path]:
        """The parquet files of a labels table that the lock lists; all must exist."""
        head = f"labels/{catalogue}/dataset/"
        found = [
            self.path / f
            for f in sorted(self.lock["files"])
            if f.startswith(head) and Path(f).name.startswith("Npix=")
        ]
        if not found:
            raise FileNotFoundError(f"{self.path}: no labels table of {catalogue}")
        return found

    def measurements(self, use: pd.DataFrame, grades=(GOOD,)) -> Iterator[pa.Table]:
        """The labels in ``use``, one row per measurement and label, for stars with a
        Gaia DR4 source and a label of one of the ``grades``.

        Columns: ``ROW``, then ``label``, ``value``, ``value_err``, ``value_err_kind``,
        ``value_bound``, ``value_kind`` and ``value_q``. ``fe_h`` and ``m_h`` stay two
        labels, and rows with one ``independence_key`` analyse the same data.
        """
        for catalogue, pairs in use.groupby("catalogue_id"):
            for path in self.files(catalogue):
                rows = pa.concat_tables(_long(path, catalogue, pairs["label"], grades))
                if len(rows):
                    yield rows

    def dr3_pairs(self) -> tuple[np.ndarray, np.ndarray]:
        """The probable DR4-DR3 matches of the release's stars (DR4 ids, DR3 ids)."""
        if not hasattr(self, "_pairs"):
            t = self.table("dr3_relation.parquet")
            t = t[t["probable_match"].fillna(False).astype(bool)]
            self._pairs = tuple(
                t[c].to_numpy(np.int64) for c in ("source_id", "dr3_source_id")
            )
        return self._pairs

    def partition(self, split, dr4_source_id) -> np.ndarray:
        """msa-split-v1 role of each DR4 source (docs/programme/data.md, 3.8)."""
        return dr4_partition(split, dr4_source_id, *self.dr3_pairs())[0]


def _long(path: Path, catalogue: str, labels, grades) -> list[pa.Table]:
    """For each label, the rows of a labels file with a value, in the common columns."""
    file = pq.ParquetFile(path)
    have = set(file.schema_arrow.names)
    needed = {"measurement_id", "gaia_dr4_source_id"}
    needed |= {f"{x}{s}" for x in labels for s in ("", "_q")}
    if missing := sorted(needed - have):
        raise KeyError(f"{path}: no column {missing}")
    wanted = needed | set(ROW) | {f"{x}{s}" for x in labels for s in VALUE}
    table = file.read(columns=sorted(wanted & have))
    table = table.filter(pc.is_valid(table["gaia_dr4_source_id"]))

    def column(rows, name, kind):
        if name in have:
            return rows[name].cast(kind)
        return pa.nulls(len(rows), kind)

    parts = []
    for label in labels:
        value = pc.fill_null(table[label].cast(pa.float64()), np.nan)
        grade = pc.is_in(
            table[f"{label}_q"].cast(pa.int64()), pa.array(grades, pa.int64())
        )
        rows = table.filter(pc.and_(pc.is_finite(value), grade))
        out = {c: column(rows, c, kind) for c, kind in ROW.items()}
        out["catalogue_id"] = pa.array([catalogue] * len(rows), pa.string())
        out["label"] = pa.array([label] * len(rows), pa.string())
        out |= {f"value{s}": column(rows, f"{label}{s}", k) for s, k in VALUE.items()}
        parts.append(pa.table(out))
    return parts
