"""Put Gaia DR4 into the prepared inputs of the label training.

usage: prepare_dr4_inputs.py --prepared DIR --config CFG --gaia TREE --xp TREE
                             --neighbourhood TREE --out DIR [--workers N]

``--prepared`` holds the arrays of ``pretraining_control.py`` (``x.npy``, ``e.npy``,
``stars.npz``), made from a table of Gaia DR3 stars. The same stars come out, in the same
order and with the same roles and labels, with the DR4 values of the Gaia columns: the
magnitudes, the astrometry and the XP coefficients, normalised to G = 8.5 like DR3's. The
other surveys' columns do not change.

* A star's DR4 id comes from the neighbourhood table (``gaia_dr4.resolve_dr3_keys``). A
  star without one, or whose DR4 row is not found, keeps its DR3 magnitudes and loses its
  spectrum, since coefficients of the two releases cannot be mixed. ``stars.npz`` gets
  ``dr4_source_id``, 0 for these.
* The coefficients are read through the ``gaia_dr4`` contract of v11, which corrects them
  once per star. DR4 has 51 BP coefficients: ``bp_52`` to ``bp_55`` are NaN.
* The trees are HATS catalogues. Each partition of the spectra is read once, and what it
  gives is kept in ``parts/``, so that a job that was stopped goes on from there.
* ``donors.npz``: faint training stars for ``training/degrade.py``, chosen anew. The table
  of spectra has no correlations, so theirs come from ``data/xp_noise.py``.
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
import yaml
from pretraining_control import TRAIN, log, save
from score_all_the_stars import NBHD, dr4_ids
from train_labels_v11 import band_of

from masked_stellar_autoencoder.data.gaia_dr4 import overlapping
from masked_stellar_autoencoder.data.xp_noise import error_correlations
from masked_stellar_autoencoder.training.degrade import (
    UNCHANGED,
    Columns,
    FaintDonors,
    cholesky,
)
from masked_stellar_autoencoder.v11.data import (
    _listed_files,
    assemble,
    hats_partitions,
)
from masked_stellar_autoencoder.v11.schema import (
    XP_WIDTH,
    ContractReader,
    load_registry,
)

ID_SHIFT = 35  # a Gaia source_id starts with its HEALPix pixel of order 12
CONTRACT = "gaia_dr4"


def read_rows(files, columns, ids) -> pa.Table:
    """The rows of ``files`` whose ``source_id`` is in ``ids`` (sorted)."""
    parts = []
    for path in files:
        with pq.ParquetFile(path) as f:
            want = ["source_id", *(c for c in columns if c in f.schema_arrow.names)]
            for g in range(f.num_row_groups):
                sid = f.read_row_group(g, ["source_id"])["source_id"].to_numpy()
                at = np.searchsorted(ids, sid).clip(max=len(ids) - 1)
                hit = np.flatnonzero(ids[at] == sid)
                if len(hit):
                    parts.append(f.read_row_group(g, want).take(hit))
    if not parts:
        return pa.table({"source_id": pa.array([], pa.int64())})
    return pa.concat_tables(parts).combine_chunks()


def join(left: pa.Table, right: pa.Table) -> pa.Table:
    """``left`` with the columns of ``right``; null where ``right`` has no such star."""
    key = right["source_id"].to_numpy()
    order = np.argsort(key)
    sid = left["source_id"].to_numpy()
    at = np.searchsorted(key[order], sid).clip(max=max(len(key) - 1, 0))
    if not len(key):
        return left
    found = key[order][at] == sid
    rows = right.take(pa.array(order[at], mask=~found))
    for name in right.column_names:
        if name not in left.column_names:
            left = left.append_column(name, rows[name])
    return left


def one_partition(job):
    """Values and errors of the stars ``ids`` in one partition of the spectra."""
    out, gaia, xp, order, npix, ids = job
    if out.exists():
        return
    torch.set_num_threads(1)
    registry = load_registry()
    reader = ContractReader(registry, CONTRACT)
    columns = set(reader.columns())
    near = [
        f
        for part in overlapping(hats_partitions(gaia), order, npix)
        for f in _listed_files(gaia, *part)
    ]
    stars = read_rows(near, columns, ids)
    lists = {c for c in columns if "coefficient" in c and "correlation" not in c}
    spectra = read_rows(_listed_files(xp, order, npix), lists, ids)
    table = join(stars, spectra)
    sid = table["source_id"].to_numpy()
    g = table["phot_g_mean_mag"].to_numpy() if len(sid) else np.zeros(0)
    rows = assemble(reader.read(table), g, sid, np.zeros(len(sid)), registry, None)
    save(out, source_id=sid, values=rows.values, errors=rows.errors)


def faint_donors(x, e, role, names, n, chunk=512) -> dict:
    """Inputs, errors and Cholesky factors of about ``n`` training stars."""
    columns = Columns(names)
    used = {b: columns.xp[b][:w] for b, w in zip(("bp", "rp"), XP_WIDTH["dr4"], strict=True)}  # fmt: skip
    both = [*used["bp"], *used["rp"]]
    fit = np.flatnonzero(role == TRAIN)
    fit = fit[np.isfinite(x[fit][:, both]).all(1) & (e[fit][:, both] > 0).all(1)]
    colour = x[fit, columns.BP] - x[fit, columns.RP]
    bank = np.sort(fit[FaintDonors.choose_rows(x[fit, columns.G], colour, n)])
    out = dict(x=x[bank], e=e[bank])
    for band, idx in used.items():
        w = len(idx)
        out[band] = np.zeros((len(bank), *(2 * [len(columns.xp[band])])), np.float32)
        for lo in range(0, len(bank), chunk):
            rows = bank[lo : lo + chunk]
            sd = e[rows][:, idx].astype(np.float64)
            r = error_correlations(x[rows][:, idx], sd, band, "dr4")
            out[band][lo : lo + chunk, :w, :w] = cholesky(
                r * sd[:, :, None] * sd[:, None]
            )
    return out


def prepare(a):
    names = yaml.safe_load(a.config.read_text())["data"]["feature_cols"]
    registry = load_registry()
    read = {b for s in registry.contracts[CONTRACT]["surveys"].values() for b in s["bands"]}  # fmt: skip
    read |= {registry.names[i] for i in registry.xp_indices}
    band = {j: band_of(n) for j, n in enumerate(names) if n not in UNCHANGED}
    band = {j: registry.index(b) for j, b in band.items() if b in read}
    spectrum = [j for j, i in band.items() if i in set(registry.xp_indices)]

    with np.load(a.prepared / "stars.npz") as z:
        stars = {k: z[k] for k in z.files}
    dr3 = stars["source_id"]
    key = dr4_ids(dr3, a.neighbourhood, a.workers).set_index("dr3_source_id")
    # a fill value, because a missing one would turn the ids into rounded floats
    dr4 = np.array(key["source_id"].reindex(dr3, fill_value=0), np.int64)
    ids = np.unique(dr4[dr4 > 0])
    pixel = ids >> ID_SHIFT
    jobs = []
    for order, npix in hats_partitions(a.xp):
        width = 2 * (12 - order)
        lo, hi = np.searchsorted(pixel, (npix << width, (npix + 1) << width))
        if hi > lo:
            part = a.out / "parts" / f"{order}-{npix}.npz"
            jobs.append((part, a.gaia, a.xp, order, npix, ids[lo:hi]))
    log(f"{len(ids)} DR4 stars in {len(jobs)} partitions of the spectra")
    with ProcessPoolExecutor(a.workers, get_context("spawn")) as pool:
        for k, _ in enumerate(pool.map(one_partition, jobs), 1):
            if k % 100 == 0 or k == len(jobs):
                log(f"{k} of {len(jobs)} partitions read")

    x, e = np.load(a.prepared / "x.npy"), np.load(a.prepared / "e.npy")
    old = x[:, names.index("G")].copy()
    x[:, spectrum], e[:, spectrum] = np.nan, np.nan
    order = np.argsort(dr4, kind="stable")
    found = np.zeros(len(dr4), bool)
    into, take = (np.array(v) for v in zip(*band.items(), strict=True))
    for part, *_, wanted in jobs:
        with np.load(part) as z:
            sid, values, errors = z["source_id"], z["values"], z["errors"]
        if not len(sid):
            continue
        lo = np.searchsorted(dr4, wanted[0], "left", sorter=order)
        hi = np.searchsorted(dr4, wanted[-1], "right", sorter=order)
        rows, by_id = order[lo:hi], np.argsort(sid)
        at = by_id[np.searchsorted(sid, dr4[rows], sorter=by_id).clip(max=len(sid) - 1)]
        hit = sid[at] == dr4[rows]
        rows, at = rows[hit], at[hit]
        found[rows] = True
        x[rows[:, None], into] = values[at[:, None], take]
        e[rows[:, None], into] = errors[at[:, None], take]
    dr4[~found] = 0
    a.out.mkdir(parents=True, exist_ok=True)
    np.save(a.out / "x.npy", x)
    np.save(a.out / "e.npy", e)
    bank = faint_donors(x, e, stars["role"], names, a.donors)
    save(a.out / "donors.npz", **bank)
    save(
        a.out / "stars.npz", **stars, dr4_source_id=dr4
    )  # last: the folder is complete
    had = np.isfinite(np.load(a.prepared / "x.npy", mmap_mode="r")[:, spectrum[0]])
    has = np.isfinite(x[:, spectrum[0]])
    moved = np.abs(x[:, names.index("G")] - old)[found]
    summary = dict(
        stars=len(dr4), with_dr4_id=int(len(ids)), found=int(found.sum()),
        spectrum_dr3=int(had.sum()), spectrum_dr4=int(has.sum()),
        lost=int((had & ~has).sum()), gained=int((has & ~had).sum()),
        donors=len(bank["x"]),
        g_moved_median=float(np.nanmedian(moved)),
        g_moved_over_0p1=int((moved > 0.1).sum()),
    )  # fmt: skip
    (a.out / "summary.json").write_text(json.dumps(summary, indent=1))
    log(json.dumps(summary))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    for name in ("prepared", "config", "gaia", "xp", "out"):
        p.add_argument(f"--{name}", type=Path, required=True)
    p.add_argument("--neighbourhood", type=Path, default=NBHD)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--donors", type=int, default=40_000)
    prepare(p.parse_args(argv))


if __name__ == "__main__":
    main()
