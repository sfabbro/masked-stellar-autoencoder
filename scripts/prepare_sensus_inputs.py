"""Collect the inputs of the label training from HATS catalogues.

usage: prepare_sensus_inputs.py --out DIR --gaia TREE --xp TREE [--sfd DIR]
                                [--pensus DIR] [--workers N]

``--out`` is the folder of ``train_labels_v11.py --stages records``: its ``stars.npz``
lists the labelled stars (Gaia DR4 ids, sorted, and their roles). This step writes beside
it, one row per star and one column per input:

* ``x.npy``, ``e.npy``: values and errors, NaN where missing. The Gaia magnitudes,
  astrometry and XP coefficients are read through the ``gaia_dr4`` contract of v11, which
  corrects the coefficients once per star and normalises them to G = 8.5. DR4 has 51 BP
  coefficients: ``bp_52`` to ``bp_55`` are NaN. E(B-V) is that of the SFD map.
* ``donors.npz``: faint training stars for ``training/degrade.py``. The table of spectra
  has no correlations, so theirs come from ``data/xp_noise.py``.
* ``columns.json``: the names of the columns, written last. With it the folder is complete.

``--pensus`` adds the magnitudes of the surveys in a Pensus build. There a star is an
object with a ``pensus_id``; the table of each survey has its rows under that id, in the
survey's own column names, on the same tiles. The ``gaia_master_v2`` contract reads them.

Each partition of a tree is read once and what it gives is kept in ``parts/``, so that a
job that was stopped goes on from there. ``parts/`` is removed at the end.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
from concurrent.futures import ProcessPoolExecutor
from functools import cache
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import torch
from astropy import units
from astropy.coordinates import SkyCoord
from build_photometry_v1a import SFD
from pretraining_control import TRAIN, log, save
from train_labels_v11 import band_of

from masked_stellar_autoencoder.data.gaia_dr4 import overlapping
from masked_stellar_autoencoder.data.xp_noise import error_correlations
from masked_stellar_autoencoder.training.degrade import (
    Columns,
    FaintDonors,
    cholesky,
)
from masked_stellar_autoencoder.v11.data import (
    _listed_files,
    assemble,
    hats_partitions,
    partition_files,
)
from masked_stellar_autoencoder.v11.schema import (
    XP_WIDTH,
    ContractReader,
    load_registry,
)

ID_SHIFT = 35  # a Gaia source_id starts with its HEALPix pixel of order 12
GAIA = ["G", "BP", "RP", "PARALLAX", "pmra", "pmdec"]
GAIA += [f"{b}_{i}" for b in ("bp", "rp") for i in range(1, 56)]
PLACE = ["EBV", "RA", "DEC"]
# survey of the contract: its tag in Pensus
PENSUS = dict(
    galex="galex", sdss="sdss", skymapper="skymapper", ps1="ps1", ls_dr11="ls",
    des="des", delve="delve", splus="splus", twomass="twomass", uhs="uhs", vhs="vhs",
    ukidss=dict(tag="ukidss_las", tag2="ukidss_gcs"), viking="viking", vvvx="vvvx",
    catwise="catwise", allwise="allwise",
)  # fmt: skip
# How Pensus says that a row is the object's own: in ``match_kind``, or in ``assoc_kind``
# for surveys with broad beams. A ``near`` row may be of a neighbour, and a ``blend`` has
# the light of two objects.
KINDS = ("match_kind", "assoc_kind")
SURE = ("gate", "same_row", "seed", "single")


@cache
def registry():
    return load_registry()


@cache
def reader(contract: str) -> ContractReader:
    if contract == "gaia_dr4":
        return ContractReader(registry(), contract)
    surveys = registry().contracts[contract]["surveys"]
    bands = [b for s in PENSUS for b in surveys[s]["bands"]]
    return ContractReader(registry(), contract, survey_tags=PENSUS, bands=bands)


@cache
def dust(folder):
    return SFD(folder)


def tags() -> list[str]:
    return [t for v in PENSUS.values() for t in (v.values() if isinstance(v, dict) else [v])]  # fmt: skip


def read_rows(files, columns, ids, key="source_id") -> pa.Table:
    """The rows of ``files`` whose ``key`` is in ``ids`` (sorted)."""
    parts = []
    for path in files:
        with pq.ParquetFile(path) as f:
            want = [key, *(c for c in columns if c in f.schema_arrow.names and c != key)]  # fmt: skip
            for g in range(f.num_row_groups):
                have = f.read_row_group(g, [key])[key].to_numpy()
                at = np.searchsorted(ids, have).clip(max=len(ids) - 1)
                hit = np.flatnonzero(ids[at] == have)
                if len(hit):
                    parts.append(f.read_row_group(g, want).take(hit))
    if not parts:
        return pa.table({key: pa.array([], pa.int64())})
    return pa.concat_tables(parts).combine_chunks()


def join(left: pa.Table, right: pa.Table, on="source_id") -> pa.Table:
    """``left`` with the columns of ``right``; null where ``right`` has no such row."""
    if not len(right):
        return left
    key = right[on].to_numpy()
    order = np.argsort(key)
    want = left[on].to_numpy()
    at = np.searchsorted(key[order], want).clip(max=len(key) - 1)
    rows = right.take(pa.array(order[at], mask=key[order][at] != want))
    for name in right.column_names:
        if name not in left.column_names:
            left = left.append_column(name, rows[name])
    return left


def gaia_partition(job):
    """Values and errors of the stars ``ids`` in one partition of the spectra."""
    out, (gaia, xp, sfd), order, npix, ids = job
    if out.exists():
        return
    torch.set_num_threads(1)
    read = reader("gaia_dr4")
    near = [
        f
        for part in overlapping(hats_partitions(gaia), order, npix)
        for f in _listed_files(gaia, *part)
    ]
    columns = set(read.columns())
    stars = read_rows(near, columns | {"ra", "dec"}, ids)
    lists = {c for c in columns if "coefficient" in c and "correlation" not in c}
    table = join(stars, read_rows(_listed_files(xp, order, npix), lists, ids))
    if not len(table):
        return save(out, source_id=np.zeros(0, np.int64))
    sid, g = (table[c].to_numpy() for c in ("source_id", "phot_g_mean_mag"))
    rows = assemble(read.read(table), g, sid, np.zeros(len(sid)), registry(), None)
    use = [registry().index(band_of(c)) for c in GAIA]
    ra, dec = (table[c].to_numpy() for c in ("ra", "dec"))
    sky = SkyCoord(ra * units.deg, dec * units.deg).galactic
    place = np.stack([dust(sfd)(sky.l.deg, sky.b.deg), ra, dec], 1).astype("f4")
    save(
        out,
        source_id=sid,
        values=np.concatenate([rows.values[:, use], place], 1),
        errors=np.concatenate([rows.errors[:, use], np.full_like(place, np.nan)], 1),
    )


def pensus_partition(job):
    """Magnitudes and errors of the stars ``ids`` on one tile of Pensus."""
    out, (root,), order, npix, ids = job
    if out.exists():
        return
    gaia = pa.concat_tables(
        pq.read_table(f, columns=["pensus_id", "native_id"], partitioning=None)
        for f in _listed_files(root / "surveys" / "gaia", order, npix)
    )
    sid = pc.cast(gaia["native_id"], pa.int64()).to_numpy()
    on = np.isin(sid, ids)
    table = pa.table({"source_id": sid[on], "pensus_id": gaia["pensus_id"].to_numpy()[on]})  # fmt: skip
    read = reader("gaia_master_v2")
    columns, objects = set(read.columns()), np.sort(table["pensus_id"].to_numpy())
    for tag in tags():
        files = partition_files(root / "surveys" / tag, order, npix)
        if not files or not len(objects):
            continue
        own = {c.removesuffix(f"_{tag}") for c in columns if c.endswith(f"_{tag}")}
        rows = read_rows(files, own.union(KINDS), objects, "pensus_id")
        if len(rows):
            kind = next((k for k in KINDS if k in rows.column_names), None)
            if kind is None:
                raise ValueError(f"{files[0]}: an older build, without {' or '.join(KINDS)}")  # fmt: skip
            names = [c if c == "pensus_id" else f"{c}_{tag}" for c in rows.column_names]
            sure = pc.is_in(rows[kind], pa.array(SURE))
            rows = rows.rename_columns(names)
            rows = rows.append_column(f"{tag}_quality", pc.if_else(sure, "good", "near"))  # fmt: skip
            table = join(table, rows, "pensus_id")
    got = read.read(table)
    use = [i for i, *_ in read.plan]
    save(out, source_id=sid[on], values=got.values[:, use], errors=got.errors[:, use])


def in_partitions(kind, tree, trees, parts: Path, ids) -> list:
    """A job per partition of ``tree`` with stars in it: the stars of its pixels."""
    pixel, jobs = ids >> ID_SHIFT, []
    for order, npix in hats_partitions(tree):
        width = 2 * (12 - order)
        lo, hi = np.searchsorted(pixel, (npix << width, (npix + 1) << width))
        if hi > lo:
            jobs.append((parts / f"{kind}-{order}-{npix}.npz", trees, order, npix, ids[lo:hi]))  # fmt: skip
    log(f"{sum(len(j[-1]) for j in jobs)} of {len(ids)} stars in {len(jobs)} partitions of {tree}")  # fmt: skip
    return jobs


def run(what, jobs, workers: int):
    with ProcessPoolExecutor(workers, get_context("spawn")) as pool:
        for k, _ in enumerate(pool.map(what, jobs), 1):
            if k % 100 == 0 or k == len(jobs):
                log(f"{k} of {len(jobs)} partitions read")


class Rows:
    """An ``.npy`` file of float32 rows, written from the first to the last."""

    def __init__(self, path: Path, shape):
        self.path, self.shape, self.done = path, shape, 0
        self.file = open(path.with_name(path.name + ".tmp"), "wb")
        head = dict(descr="<f4", fortran_order=False, shape=shape)
        np.lib.format.write_array_header_1_0(self.file, head)

    def add(self, block):
        block.astype("<f4").tofile(self.file)
        self.done += len(block)

    def close(self):
        self.file.close()
        if self.done != self.shape[0]:
            raise RuntimeError(f"{self.path}: {self.done} rows, not {self.shape[0]}")
        os.replace(self.file.name, self.path)


def put(block, part: Path, ids, first: int):
    """Write the stars of ``part`` into the rows of ``ids`` they belong to."""
    with np.load(part) as z:
        sid = z["source_id"]
        if not len(sid):
            return 0
        at = np.searchsorted(ids, sid).clip(max=len(ids) - 1)
        hit = ids[at] == sid
        for b, name in zip(block, ("values", "errors"), strict=True):
            v = z[name][hit]
            b[at[hit], first : first + v.shape[1]] = v
    return int(hit.sum())


def faint_donors(x, e, role, names, n, chunk=512) -> dict:
    """Inputs, errors and Cholesky factors of about ``n`` training stars."""
    columns = Columns(names)
    used = {b: columns.xp[b][:w] for b, w in zip(("bp", "rp"), XP_WIDTH["dr4"], strict=True)}  # fmt: skip
    both = [*used["bp"], *used["rp"]]
    size = 1 << 18
    fit = np.concatenate([
        lo + np.flatnonzero((role[lo : lo + size] == TRAIN)
                            & np.isfinite(x[lo : lo + size][:, both]).all(1)
                            & (e[lo : lo + size][:, both] > 0).all(1))
        for lo in range(0, len(x), size)
    ])  # fmt: skip
    colour = x[fit, columns.BP] - x[fit, columns.RP]
    bank = np.sort(fit[FaintDonors.choose_rows(x[fit, columns.G], colour, n)])
    out = dict(x=np.array(x[bank]), e=np.array(e[bank]))
    for band, idx in used.items():
        w = len(idx)
        out[band] = np.zeros((len(bank), *(2 * [len(columns.xp[band])])), np.float32)
        for lo in range(0, len(bank), chunk):
            rows = slice(lo, lo + chunk)
            sd = out["e"][rows][:, idx].astype(np.float64)
            r = error_correlations(out["x"][rows][:, idx], sd, band, "dr4")
            out[band][rows, :w, :w] = cholesky(r * sd[:, :, None] * sd[:, None])
    return out


def prepare(a):
    done = a.out / "columns.json"
    if done.exists():
        return log(f"{done} exists: nothing to do")
    with np.load(a.out / "stars.npz") as z:
        ids, role = z["source_id"], z["role"]
    names, parts = [*GAIA, *PLACE], a.out / "parts"
    jobs = in_partitions("gaia", a.xp, (a.gaia, a.xp, a.sfd), parts, ids)
    run(gaia_partition, jobs, a.workers)
    tiles = []
    if a.pensus:
        names += [registry().names[i] for i, *_ in reader("gaia_master_v2").plan]
        root = a.pensus / "surveys" / "gaia"
        tiles = in_partitions("pensus", root, (a.pensus,), parts, ids)
        run(pensus_partition, tiles, a.workers)

    files = [Rows(a.out / f"{k}.npy", (len(ids), len(names))) for k in "xe"]
    found, matched, at = 0, 0, 0
    jobs.sort(key=lambda j: j[-1][0])
    for part, _, order, npix, wanted in [*jobs, (None, None, 0, 0, ids[:0])]:
        lo = np.searchsorted(ids, wanted[0]) if len(wanted) else len(ids)
        for f in files:  # stars that no partition covers
            f.add(np.full((lo - at, len(names)), np.nan, "f4"))
        at = lo + len(wanted)
        block = np.full((2, len(wanted), len(names)), np.nan, "f4")
        if part is not None:
            found += put(block, part, wanted, 0)
        near = overlapping([t[2:4] for t in tiles], order, npix) if part else []
        for o, p in near:
            matched += put(block, parts / f"pensus-{o}-{p}.npz", wanted, len(GAIA) + len(PLACE))  # fmt: skip
        for f, b in zip(files, block, strict=True):
            f.add(b)
    for f in files:
        f.close()
    x, e = (np.load(a.out / f"{k}.npy", mmap_mode="r") for k in "xe")
    bank = faint_donors(x, e, role, names, a.donors)
    save(a.out / "donors.npz", **bank)
    size = 1 << 18
    count = sum(np.isfinite(x[i : i + size]).sum(0) for i in range(0, len(x), size))
    summary = dict(stars=len(ids), found=found, in_pensus=matched, donors=len(bank["x"]),
                   values=dict(zip(names, count.tolist(), strict=True)))  # fmt: skip
    (a.out / "inputs.json").write_text(json.dumps(summary, indent=1))
    done.write_text(json.dumps(names))
    shutil.rmtree(parts)
    summary["values"] = {k: v for k, v in summary["values"].items() if k[:3] not in ("bp_", "rp_") or k.endswith("_1")}  # fmt: skip
    log(json.dumps(summary))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    for name in ("out", "gaia", "xp"):
        p.add_argument(f"--{name}", type=Path, required=True)
    p.add_argument("--sfd", type=Path, default=Path("/arc/projects/astroai/msa/catalogues/sfd"))  # fmt: skip
    p.add_argument("--pensus", type=Path, help="a Pensus build: has surveys/<tag>")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--donors", type=int, default=40_000)
    prepare(p.parse_args(argv))


if __name__ == "__main__":
    main()
