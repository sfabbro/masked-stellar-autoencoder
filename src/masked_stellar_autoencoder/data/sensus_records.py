"""Records for ``v11/labels.py`` from a sensus release: one per star and catalogue.

``read`` takes the labels of all usable catalogues as published. It adds [C/Fe] and, for
high-resolution catalogues, the mean of [Mg, Si, Ca, Ti / Fe] from the catalogues' own
tables, whose rows are found by position: both tables keep the published one. What an
abundance column holds, and where its errors and flags are, comes from the registry.

A star keeps the row with the best signal to noise of each catalogue. [M/H] stands for
[Fe/H] where a catalogue has no [Fe/H]; its map can tell the two apart.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from masked_stellar_autoencoder.data.sensus import GOOD, UNKNOWN, Release
from masked_stellar_autoencoder.v11.labels import CENTRE, FE_H, LABELS, UNIT

ORDER = 22  # HEALPix order at which two copies of a position agree (0.05 arcsec)
LARGEST_ERROR = 1.5  # scaled; larger errors stand for no measurement
_SHARED: dict = {}  # abundances for the worker processes


def _numbers(column) -> np.ndarray:
    if pa.types.is_string(column.type) or pa.types.is_large_string(column.type):
        text = column.to_pandas()
        return pd.to_numeric(text, errors="coerce").to_numpy(np.float64)
    column = pc.fill_null(column.cast(pa.float64()), np.nan)
    return np.array(column.to_numpy(), np.float64)


def abundances(release: Release, catalogue: str, columns, good, solar, workers=8):
    """{"pixel", "value", "error", "over"}: per position the mean over the usable rows
    and over ``columns`` of [X/Fe] (``over`` "Fe") or [X/H] ("H")."""
    a = release.table("catalogue_abundances.parquet")
    a = a[(a["catalogue_id"] == catalogue) & (a["table_id"] == catalogue)]
    rows = []
    for c in columns:
        found = a[(a["column"] == c) & a["index"].isna()]
        if len(found) != 1:
            raise KeyError(f"{catalogue}: {len(found)} abundance columns {c!r}")
        rows.append(found.iloc[0].fillna(""))
        if rows[-1]["flag"] and good is None:
            raise ValueError(f"{catalogue}: {c} has flags, say which value is good")
    over = {{"H": "H", "": "H"}.get(r["relative_to"], "Fe") for r in rows}
    if len(over) > 1:
        raise ValueError(f"{catalogue}: columns relative to H and to Fe")
    folder = Path(rows[0]["faithful_table"])
    folder = folder if folder.is_absolute() else release.path / folder
    files = sorted((folder / "dataset").rglob("Npix=*.parquet"))
    if not files:
        raise FileNotFoundError(f"{catalogue}: no table at {folder}")
    names = [r[k] for r in rows for k in ("column", "err", "flag", "limit") if r[k]]
    names = list(dict.fromkeys(["_healpix_29", *names]))

    def part(path):
        t = pq.read_table(path, columns=names, partitioning=None)
        value, error = [], []
        for r in rows:
            v = _numbers(t[r["column"]])
            e = _numbers(t[r["err"]]) if r["err"] else np.zeros(len(v))
            if r["relative_to"] == "":  # A(X)
                v = np.where(v > 0, v - solar[r["element"]], np.nan)
            ok = (np.abs(v) < 8) & (v != 0) & ~(e > LARGEST_ERROR * UNIT[-1])
            if r["flag"]:
                ok &= _numbers(t[r["flag"]]) == good
            if r["limit"]:
                text = t[r["limit"]].to_pandas().fillna("").astype(str).str.strip()
                ok &= text.isin(["", "0", "=", "nan"]).to_numpy()
            value.append(np.where(ok, v, np.nan))
            error.append(np.where(ok & (e > 0), e, 0.0))
        pixel = t["_healpix_29"].to_numpy().astype(np.int64) >> 2 * (29 - ORDER)
        return pixel, np.stack(value, 1), np.stack(error, 1)

    with ThreadPoolExecutor(workers) as pool:
        parts = list(pool.map(part, files))
    pixel, value, error = (np.concatenate(p) for p in zip(*parts, strict=True))
    n = np.isfinite(value).sum(1)
    ok = n >= min(3, len(rows))  # three of the four elements
    pixel, value, error, n = pixel[ok], value[ok], error[ok], n[ok]
    d = pd.DataFrame({
        "pixel": pixel, "value": np.nansum(value, 1) / n,
        "error": np.sqrt((error**2).sum(1)) / n,
    }).groupby("pixel").mean()  # fmt: skip
    if d.empty:
        raise ValueError(f"{catalogue}: no usable value in {list(columns)}")
    return dict(pixel=d.index.to_numpy(), value=d["value"].to_numpy("f4"),
                error=d["error"].to_numpy("f4"), over=over.pop())  # fmt: skip


def _look_up(table: dict, pixel):
    at = np.minimum(np.searchsorted(table["pixel"], pixel), len(table["pixel"]) - 1)
    hit = table["pixel"][at] == pixel
    return tuple(np.where(hit, table[k][at], np.nan) for k in ("value", "error"))


def _part(task):
    """The usable rows of one labels file, scaled."""
    path, cat, name, labels, cfg = task
    file = pq.ParquetFile(path)
    have = set(file.schema_arrow.names)
    labels = [x for x in labels if x in have]
    need = ["gaia_dr4_source_id", "snr", "ra", "dec"]
    need += [f"{x}{s}" for x in labels for s in ("", "_err", "_q")]
    t = file.read(columns=[c for c in need if c in have])
    # before pandas: one blank id would turn the ids into floats, which round them
    t = t.filter(pc.is_valid(t["gaia_dr4_source_id"]))
    n = len(t)

    def label(x):
        if x not in labels:
            return np.full(n, np.nan), np.zeros(n)
        v = _numbers(t[x])
        q = pc.fill_null(t[f"{x}_q"].cast(pa.int64()), -1).to_numpy()
        e = _numbers(t[f"{x}_err"]) if f"{x}_err" in have else np.zeros(n)
        return np.where((q == GOOD) | (q == UNKNOWN), v, np.nan), e

    got = {x: label(x) for x in ("teff", "logg", "fe_h", "m_h", "alpha")}
    iron = np.isfinite(got["fe_h"][0])
    fe_h = tuple(
        np.where(iron, a, b) for a, b in zip(got["fe_h"], got["m_h"], strict=True)
    )
    out = {
        "teff": got["teff"],
        "logg": got["logg"],
        "fe_h": fe_h,
        "alpha": got["alpha"],
    }
    out["c_fe"] = np.full(n, np.nan), np.zeros(n)
    for x in ("alpha", "c_fe"):
        table = _SHARED.get((name, x))
        if table is None or not n:
            continue
        import healpy as hp

        ra, dec = _numbers(t["ra"]), _numbers(t["dec"])
        there = np.isfinite(ra) & np.isfinite(dec)
        pixel = np.full(n, -1)
        pixel[there] = hp.ang2pix(1 << ORDER, ra[there], dec[there], nest=True, lonlat=True)  # fmt: skip
        v, e = _look_up(table, pixel)
        out[x] = (v - fe_h[0] if table["over"] == "H" else v), e
    y = np.stack([out[x][0] for x in LABELS], 1)
    e = np.stack([out[x][1] for x in LABELS], 1) / UNIT
    e = np.where(np.isfinite(e) & (e > 0), e, 0.0)
    low, high = np.array([cfg["range"][x] for x in LABELS], float).T
    high = high.copy()
    high[0] = min(high[0], (cfg.get("hottest") or {}).get(name, np.inf))
    seen = np.isfinite(y)
    outside = seen & ((y < low) | (y > high))
    keep = ~outside[:, :2].any(1)
    y = np.where(outside | (e > LARGEST_ERROR), np.nan, y)
    limit = (cfg.get("floor") or {}).get(name, -np.inf)
    under = y[:, FE_H] < limit
    y[under, FE_H] = np.nan
    floor = np.where(under, (limit - CENTRE[FE_H]) / UNIT[FE_H], np.nan)
    keep &= np.isfinite(y).any(1) | under
    snr = _numbers(t["snr"]) if "snr" in have else np.zeros(n)
    y = (y - np.array(CENTRE)) / np.array(UNIT)
    return dict(
        cat=np.full(keep.sum(), cat, np.int16),
        source_id=t["gaia_dr4_source_id"].cast(pa.int64()).to_numpy()[keep],
        snr=np.nan_to_num(snr[keep]).astype("f4"), y=y[keep].astype("f4"),
        e=np.where(np.isfinite(y), e, 0.0)[keep].astype("f4"), floor=floor[keep].astype("f4"),
    )  # fmt: skip


def _groups(names, registry, same) -> np.ndarray:
    """A number per catalogue, equal where the spectra are the same."""
    leader = {g: members[0] for members in same for g in members}
    group = registry.set_index("catalogue_id")["dependency_group"]
    key = [leader.get(group[c], group[c]) or c for c in names]
    return np.unique(key, return_inverse=True)[1]


def votes(star, cat, y, group, compilation) -> np.ndarray:
    """The group of each record. A record of a ``compilation`` (flag per catalogue) is a
    copy if another catalogue has the same [Fe/H] for the star, and the same Teff if both
    have one, or the same Teff and log g. A copy shares that catalogue's vote."""
    vote = np.asarray(group)[cat].astype(np.int64)
    copy = np.asarray(compilation)[cat]
    teff, logg, fe_h = (y[:, k].astype(np.float64) for k in range(3))
    for value in (np.round(fe_h * 1e4), np.round(teff * 1e3) * 1e6 + np.round(logg * 1e3)):  # fmt: skip
        at = np.flatnonzero(np.isfinite(value))
        at = at[np.lexsort((copy[at], value[at], star[at]))]
        new = np.ones(len(at), bool)
        new[1:] = (np.diff(star[at]) != 0) | (np.diff(value[at]) != 0)
        first = at[np.maximum.accumulate(np.where(new, np.arange(len(at)), 0))]
        apart = np.abs(teff[at] - teff[first]) > 1e-3  # 1 K; False without a Teff
        same = copy[at] & ~new & ~apart
        vote[at[same]] = vote[first[same]]
    return vote


def ranges(star, cat, y, n_cat: int):
    """1st and 99th percentile of the labels of each catalogue's stars ``[C, 5]``, where
    a star has the mean of its values: also of labels that the catalogue lacks."""
    ids, at = np.unique(star, return_inverse=True)
    seen = np.isfinite(y)
    mean = np.full((len(ids), y.shape[1]), np.nan)
    for k in range(y.shape[1]):
        n = np.bincount(at[seen[:, k]], minlength=len(ids))
        total = np.bincount(at[seen[:, k]], y[seen[:, k], k], minlength=len(ids))
        mean[n > 0, k] = total[n > 0] / n[n > 0]
    whole = np.nanpercentile(mean, (1, 99), axis=0)
    lo, hi = np.tile(whole[0], (n_cat, 1)), np.tile(whole[1], (n_cat, 1))
    order = np.argsort(cat, kind="stable")
    for c, own in enumerate(np.split(order, np.cumsum(np.bincount(cat, minlength=n_cat))[:-1])):  # fmt: skip
        for k in range(y.shape[1]):
            v = mean[at[own], k]
            v = v[np.isfinite(v)]
            if len(v) >= 10:
                lo[c, k], hi[c, k] = np.percentile(v, (1, 99))
    return lo.astype("f4"), hi.astype("f4")


def read(release: Release, cfg: dict, workers: int = 8, log=print) -> dict:
    """All records of the release: ``source_id`` (Gaia DR4), ``cat``, ``vote``, ``y``,
    ``e``, ``floor`` per record; ``names``, ``group``, ``reference``, ``lo``, ``hi`` per
    catalogue (``lo``, ``hi``: the scaled range of its stars)."""
    use = release.trainable(("teff", "logg", "fe_h", "m_h", "alpha"))
    refs = cfg["references"]
    # a reference may use photometry, as the infrared flux method does
    extra = [(c, x) for x in ("teff", "logg", "fe_h") for c in refs[x]]
    use = pd.concat([use, pd.DataFrame(extra, columns=["catalogue_id", "label"])])
    use = use.drop_duplicates()
    use = use[~use["catalogue_id"].isin(cfg["exclude"])]
    by = use.groupby("catalogue_id")["label"].agg(list)
    names = list(by.index)
    for x, wanted in (("alpha", cfg["alpha_columns"]), ("c_fe", cfg["carbon_columns"])):
        for c, what in wanted.items():
            if c not in by.index:
                raise KeyError(f"{c} has no label to train on")
            columns = [what["column"]] if x == "c_fe" else what
            good = what.get("good") if x == "c_fe" else None
            t = abundances(release, c, columns, good, cfg["solar"], workers)
            _SHARED[c, x] = t
            log(f"  {x} of {c}: {len(t['pixel'])} places")
    missing = [c for x in LABELS for c in refs[x] if c not in names]
    if missing:
        raise KeyError(f"references without labels in the release: {missing}")
    tasks = [
        (f, i, c, by[c], cfg) for i, c in enumerate(names) for f in release.files(c)
    ]
    # the workers are forked after the abundances are read, and so have them
    with ProcessPoolExecutor(workers, get_context("fork")) as pool:
        parts = list(pool.map(_part, tasks, chunksize=4))
    _SHARED.clear()
    d = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    del parts
    log(f"  {len(d['cat'])} usable rows of {len(names)} catalogues")
    order = np.lexsort((-d["snr"], d["cat"], d["source_id"]))
    same = np.zeros(len(order), bool)
    for k in ("source_id", "cat"):
        v = d[k][order]
        same[1:] = (v[1:] == v[:-1]) & (same[1:] if k == "cat" else True)
    order = order[~same]
    d = {k: v[order] for k, v in d.items() if k != "snr"}
    n = np.bincount(d["cat"], minlength=len(names))
    keep = np.flatnonzero(n >= cfg["fewest"])
    new = np.full(len(names), -1)
    new[keep] = np.arange(len(keep))
    d = (
        {k: v[new[d["cat"]] >= 0] for k, v in d.items()}
        if len(keep) < len(names)
        else d
    )
    d["cat"] = new[d["cat"]].astype(np.int16)
    names = [names[i] for i in keep]
    reference = np.array([[c in refs[x] for x in LABELS] for c in names])
    lo, hi = ranges(d["source_id"], d["cat"], d["y"], len(names))
    group = _groups(names, release.table("catalogues.parquet"), cfg["same_data"])
    copies = np.isin(names, cfg.get("compilations") or [])
    vote = votes(d["source_id"], d["cat"], d["y"], group, copies)
    return d | dict(names=np.array(names), group=group, vote=vote.astype(np.int16),
                    reference=reference, lo=lo, hi=hi)  # fmt: skip


def shared(star, cat, vote, n_cat: int, enough: int, seed: int = 0) -> np.ndarray:
    """Stars with records of two votes or more, thinned so that a catalogue keeps about
    ``enough`` of them; a star of a small catalogue always stays."""
    pairs = np.unique(np.int64(star) * (vote.max() + 1) + vote)
    ids, n = np.unique(pairs // (vote.max() + 1), return_counts=True)
    ids = ids[n > 1]
    on = np.isin(star, ids)
    star, cat = star[on], cat[on]
    size = np.bincount(cat, minlength=n_cat)
    chance = np.minimum(1.0, enough / np.maximum(size, 1))[cat]
    at = np.searchsorted(ids, star)
    best = np.zeros(len(ids))
    np.maximum.at(best, at, chance)
    return ids[np.random.default_rng(seed).random(len(ids)) < best]
