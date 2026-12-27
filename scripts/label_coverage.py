#!/usr/bin/env python
"""How many stars have each label in a sensus release, how well catalogues agree, and
how the errors of different labels are related.

usage: label_coverage.py --release DIR --out DIR [--workers 8] [--predictions RUN]

Reads the labels tables of the release (values as published) and writes to ``--out``:

* ``coverage.csv``: distinct Gaia DR4 stars per label, basis, grade and stratum (G,
  metallicity, gravity). Basis ``independent``: the registry's ``msa_trainable``, so not
  derived from XP, photometry or astrometry. ``any``: also the labels that use these or
  stellar models, but no transfer from XP (category 4) and none with XP in its basis.
* ``pairs.csv``: stars that have both labels of a pair, in any catalogues.
* ``catalogues.csv``: rows and stars per catalogue and label.
* ``agreement.csv``: for each two catalogues with stars in common, the median and the
  NMAD of the difference per label (of log10 for age, mass, radius, dist; on at most
  300,000 stars), and
  ``error_corr.csv``: the rank correlation between two labels' differences.
* ``elements.csv``: rows with a finite value, and with flag 0, per abundance column of
  the catalogues whose abundances come from spectra.
* ``residual_corr.csv`` (``--predictions``, a run of ``pretraining_control.py``): the
  rank correlation of the residuals of Teff, log g and [Fe/H] on its scoring stars.
"""

from __future__ import annotations

import argparse
import itertools
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.parquet as pq

LABELS = ("teff", "logg", "fe_h", "m_h", "alpha", "vmic", "vbroad", "mass", "radius",
          "logl", "age", "dist", "ext")  # fmt: skip
LOG = {"mass", "radius", "age", "dist"}
GOOD, UNKNOWN = 0, 4  # sensus's quality codes
G_EDGES = (-np.inf, 13.0, 15.0, 16.0, 17.65, 19.0, np.inf)
G_NAMES = ("G<13", "13-15", "15-16", "16-17.65", "17.65-19", "G>19", "no G")
M_EDGES = (-np.inf, -3.0, -2.0, -1.0, np.inf)
M_NAMES = ("[Fe/H]<-3", "-3 to -2", "-2 to -1", ">-1", "no metallicity")
MIN_COMMON = 200
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:7.0f} s]", *a, flush=True)


def nmad(x):
    return 1.4826 * float(np.median(np.abs(x - np.median(x))))


def read_part(task):
    """One labels file: ids, G, and per label the value where GOOD or ungraded."""
    path, basis = task  # basis: label -> 1 (any) or 3 (any and independent)
    have = set(pq.read_schema(path).names)
    use = [x for x in LABELS if x in basis and x in have]
    cols = ["gaia_dr4_source_id", "gaia_g"] + use + [f"{x}_q" for x in use]
    t = pq.read_table(path, columns=[c for c in cols if c in have], partitioning=None)
    # Before pandas: with one blank id it reads the column as floats and rounds ids.
    d = t.filter(pc.is_valid(t["gaia_dr4_source_id"])).to_pandas()
    out = {
        "sid": d["gaia_dr4_source_id"].to_numpy(np.int64),
        "g": d["gaia_g"].to_numpy(np.float32)
        if "gaia_g" in d
        else np.full(len(d), np.nan, np.float32),
        "any": np.zeros(len(d), np.uint16),
        "ind": np.zeros(len(d), np.uint16),
        "good": np.zeros(len(d), np.uint16),
    }
    for x in use:
        v = d[x].to_numpy(np.float64, na_value=np.nan)
        q = d[f"{x}_q"].fillna(9).to_numpy(np.int64)
        ok = np.isfinite(v) & ((q == GOOD) | (q == UNKNOWN))
        bit = np.uint16(1 << LABELS.index(x))
        out["any"][ok] |= bit
        out["good"][ok & (q == GOOD)] |= bit
        if basis[x] == 3:
            out["ind"][ok] |= bit
        out[x] = np.where(ok, v, np.nan).astype(np.float32)
    keep = out["any"] > 0
    return {k: v[keep] for k, v in out.items()}


def load(tasks, pool):
    """{catalogue: arrays} of every catalogue."""
    parts = {}
    for (cat, _, _), r in zip(
        tasks, pool.map(read_part, [t[1:] for t in tasks], chunksize=4), strict=True
    ):
        parts.setdefault(cat, []).append(r)
    out = {}
    for cat, rs in parts.items():
        keys = set().union(*rs)
        out[cat] = {
            k: np.concatenate(
                [r.get(k, np.full(len(r["sid"]), np.nan, np.float32)) for r in rs]
            )
            for k in keys
        }
    return out


def star_table(cats):
    """One row per DR4 star: bit masks, G, mean [Fe/H] (else [M/H]) and mean log g."""
    sid = np.concatenate([c["sid"] for c in cats.values()])
    order = np.argsort(sid, kind="stable")
    sid = sid[order]
    start = np.flatnonzero(np.r_[True, sid[1:] != sid[:-1]])
    out = {"sid": sid[start]}
    for k in ("any", "ind", "good"):
        v = np.concatenate([c[k] for c in cats.values()])[order]
        out[k] = np.bitwise_or.reduceat(v, start)

    def mean(name):
        v = np.concatenate(
            [c.get(name, np.full(len(c["sid"]), np.nan, "f4")) for c in cats.values()]
        )[order]
        ok = np.isfinite(v)
        n = np.add.reduceat(ok.astype(np.int32), start)
        s = np.add.reduceat(np.where(ok, v, 0).astype(np.float64), start)
        return np.where(n > 0, s / np.maximum(n, 1), np.nan)

    out["g"], out["logg"] = mean("g"), mean("logg")
    feh, mh = mean("fe_h"), mean("m_h")
    out["feh"] = np.where(np.isfinite(feh), feh, mh)
    return out


def bins(v, edges, names):
    i = np.digitize(v, edges[1:-1])
    return np.where(np.isfinite(v), i, len(names) - 1)


def coverage(s):
    gb, mb = bins(s["g"], G_EDGES, G_NAMES), bins(s["feh"], M_EDGES, M_NAMES)
    giant = s["logg"] < 3.5
    rows, pairs = [], []
    masks = {
        ("any", "good or ungraded"): s["any"],
        ("independent", "good or ungraded"): s["ind"],
        ("any", "good"): s["good"],
        ("independent", "good"): s["good"] & s["ind"],
    }
    for (basis, grade), m in masks.items():
        for i, x in enumerate(LABELS):
            on = (m >> i) & 1 == 1
            row = dict(label=x, basis=basis, grade=grade, stars=int(on.sum()))
            row |= dict(
                zip(G_NAMES, np.bincount(gb[on], minlength=7).tolist(), strict=True)
            )
            row |= dict(
                zip(M_NAMES, np.bincount(mb[on], minlength=5).tolist(), strict=True)
            )
            row["log g<3.5"] = int((on & giant).sum())
            row["G>16 and [Fe/H]<-2"] = int(
                (on & (s["g"] > 16) & (s["feh"] < -2)).sum()
            )
            rows.append(row)
        for i, j in itertools.combinations(range(len(LABELS)), 2):
            both = int(((m >> i) & (m >> j) & 1).sum())
            pairs.append(
                dict(a=LABELS[i], b=LABELS[j], basis=basis, grade=grade, stars=both)
            )
    return pd.DataFrame(rows), pd.DataFrame(pairs)


def one_per_star(c):
    """First row of each star of a catalogue."""
    _, first = np.unique(c["sid"], return_index=True)
    return {k: v[first] for k, v in c.items()}


def common(a, b):
    """Places of the shared values of two sorted unique arrays."""
    if len(a) > len(b):
        return common(b, a)[::-1]
    j = np.minimum(np.searchsorted(b, a), len(b) - 1)
    i = np.flatnonzero(b[j] == a)
    return i, j[i]


def agreement(cats, top=12, most=300_000):
    """Differences between the largest catalogues of each label."""
    names = set()
    for x in LABELS:
        n = {k: int(np.isfinite(c[x]).sum()) for k, c in cats.items() if x in c}
        names |= {
            k for k in sorted(n, key=n.get, reverse=True)[:top] if n[k] >= MIN_COMMON
        }
    single = {k: one_per_star(cats[k]) for k in sorted(names)}
    rows, corr = [], []
    for a, b in itertools.combinations(single, 2):
        A, B = single[a], single[b]
        i, j = common(A["sid"], B["sid"])
        if len(i) > most:  # enough for a median, a scatter and a correlation
            pick = np.random.default_rng(0).choice(len(i), most, replace=False)
            i, j = i[pick], j[pick]
        if len(i) < MIN_COMMON:
            continue
        diff = {}
        for x in LABELS:
            if x not in A or x not in B:
                continue
            u, v = A[x][i].astype(float), B[x][j].astype(float)
            if x in LOG:
                with np.errstate(divide="ignore", invalid="ignore"):
                    u, v = np.log10(u), np.log10(v)
            d = u - v
            ok = np.isfinite(d)
            if ok.sum() < MIN_COMMON:
                continue
            diff[x] = d
            rows.append(dict(a=a, b=b, label=x, stars=int(ok.sum()),
                             median=float(np.median(d[ok])), nmad=nmad(d[ok])))  # fmt: skip
        for x, y in itertools.combinations(diff, 2):
            ok = np.isfinite(diff[x]) & np.isfinite(diff[y])
            if ok.sum() >= MIN_COMMON:
                r = pd.Series(diff[x][ok]).corr(
                    pd.Series(diff[y][ok]), method="spearman"
                )
                corr.append(
                    dict(a=a, b=b, x=x, y=y, stars=int(ok.sum()), spearman=float(r))
                )
    return pd.DataFrame(rows), pd.DataFrame(corr)


def element_part(task):
    """Finite values, and those with flag 0, of the plain columns of one table file."""
    path, columns = task  # [(value column, flag column)]
    have = set(pq.read_schema(path).names)
    need = {c for pair in columns for c in pair if c in have}
    if not need:
        return {}
    t = pq.read_table(path, columns=sorted(need), partitioning=None)
    out = {}
    for value, flag in columns:
        if value not in have:
            continue
        v = pd.to_numeric(t[value].to_pandas(), errors="coerce").to_numpy(np.float64)
        ok = np.isfinite(v) & (np.abs(v) < 90)  # -9999, 99.99 and the like are no value
        good = -1
        if flag and flag in have:
            f = pd.to_numeric(t[flag].to_pandas(), errors="coerce").to_numpy(np.float64)
            good = int((ok & (f == 0)).sum()) if np.isfinite(f).any() else -1
        out[value] = (int(ok.sum()), good)
    return out


def elements(root, registry, pool):
    a = registry["abundances"]
    a = a[a["index"].isna() & (a["rows_column"].fillna("") == "")]
    a = a.assign(flag=a["flag"].fillna(""))
    tasks, owner = [], []
    for (cat, table), g in a.groupby(["catalogue_id", "faithful_table"]):
        folder = Path(table) if str(table).startswith("/") else root / table
        cols = list(dict.fromkeys(zip(g["column"], g["flag"], strict=True)))
        for f in sorted((folder / "dataset").rglob("Npix=*.parquet")):
            tasks.append((str(f), cols))
            owner.append((cat, table))
    total = {}
    for key, r in zip(owner, pool.map(element_part, tasks, chunksize=4), strict=True):
        for c, (n, good) in r.items():
            o = total.setdefault((*key, c), [0, 0, False])
            o[0] += n
            o[1] += max(good, 0)
            o[2] |= good >= 0
    rows = []
    for r in a.itertuples():
        t = total.get((r.catalogue_id, r.faithful_table, r.column))
        if t:
            rows.append(dict(element=r.element, quantity=r.quantity, variant=r.variant,
                             catalogue_id=r.catalogue_id, column=r.column, values=t[0],
                             flag0=t[1] if t[2] else None))  # fmt: skip
    return pd.DataFrame(rows)


def residual_corr(run):
    """Rank correlation of the seed-averaged residuals between the three targets."""
    with np.load(run / "data/stars.npz") as z:
        y, role = z["y"], z["role"]
    held = np.flatnonzero(role != 0)
    score = role[held] == 2
    rows, names = [], ("teff", "logg", "fe_h")
    for arm in ("random", "pretrained", "trees"):
        files = sorted((run / "preds").glob(f"{arm}_s*.npz"))
        if not files:
            continue
        for scenario in ("seen", "hidden"):
            ps = []
            for f in files:
                with np.load(f) as z:
                    ps.append(z[f"mean_{scenario}"])
            d = np.mean(ps, 0) - y[held]
            t = y[held]
            for cell, m in {
                "all": np.ones(len(d), bool),
                "giants": t[:, 1] < 3.5,
                "dwarfs, Teff<5000": (t[:, 1] >= 3.5) & (t[:, 0] < 5000),
                "dwarfs, Teff 5000-6500": (t[:, 1] >= 3.5) & (t[:, 0] >= 5000) & (t[:, 0] < 6500),
                "Teff>6500": t[:, 0] >= 6500,
                "[Fe/H]<-2": t[:, 2] < -2,
            }.items():  # fmt: skip
                ok = m & score & np.isfinite(d).all(1)
                if ok.sum() < MIN_COMMON:
                    continue
                c = pd.DataFrame(d[ok], columns=names).corr(method="spearman")
                rows.append(dict(arm=arm, xp=scenario, cell=cell, stars=int(ok.sum()),
                                 teff_logg=c.loc["teff", "logg"], teff_feh=c.loc["teff", "fe_h"],
                                 logg_feh=c.loc["logg", "fe_h"]))  # fmt: skip
    return pd.DataFrame(rows)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--release", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--predictions", type=Path)
    a = p.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    root = a.release
    if a.predictions:
        residual_corr(a.predictions).to_csv(a.out / "residual_corr.csv", index=False)
        log("residual correlations")
    lock = json.loads((root / "lock.json").read_text())
    reg = pd.read_parquet(root / "catalogue_labels.parquet")
    cats = pd.read_parquet(root / "catalogues.parquet")
    registry = {"abundances": pd.read_parquet(root / "catalogue_abundances.parquet")}
    xp = reg["data_basis"].fillna("").str.contains(r"\bxp\b") | (reg["category"] == "4")
    reg = reg[
        ~xp & reg["catalogue_id"].isin(cats.loc[cats["has_labels"], "catalogue_id"])
    ]
    basis = {}
    for r in reg.itertuples():
        b = basis.setdefault(r.catalogue_id, {})
        b[r.l1_column] = max(b.get(r.l1_column, 0), 3 if r.msa_trainable else 1)
    tasks = [
        (c, str(root / f), basis[c])
        for f in sorted(lock["files"])
        if f.startswith("labels/") and Path(f).name.startswith("Npix=")
        for c in [f.split("/")[1]]
        if c in basis
    ]
    log(len(basis), "catalogues,", len(tasks), "files")
    with ProcessPoolExecutor(a.workers) as pool:
        data = load(tasks, pool)
        rows = [
            dict(catalogue_id=c, label=x, rows=int(np.isfinite(d[x]).sum()),
                 stars=int(len(np.unique(d["sid"][np.isfinite(d[x])]))),
                 independent=basis[c].get(x) == 3)
            for c, d in data.items() for x in LABELS if x in d
        ]  # fmt: skip
        pd.DataFrame(rows).to_csv(a.out / "catalogues.csv", index=False)
        log(sum(len(d["sid"]) for d in data.values()), "rows read")
        cov, pairs = coverage(star_table(data))
        cov.to_csv(a.out / "coverage.csv", index=False)
        pairs.to_csv(a.out / "pairs.csv", index=False)
        log("coverage")
        agree, corr = agreement(data)
        agree.to_csv(a.out / "agreement.csv", index=False)
        corr.to_csv(a.out / "error_corr.csv", index=False)
        log("agreement")
        del data
        spectra = cats.loc[
            ~cats["data_basis"].fillna("").str.contains(r"\bxp\b"), "catalogue_id"
        ]
        table = registry["abundances"]
        registry["abundances"] = table[table["catalogue_id"].isin(spectra)]
        elements(root, registry, pool).to_csv(a.out / "elements.csv", index=False)
    log("done")


if __name__ == "__main__":
    main()
