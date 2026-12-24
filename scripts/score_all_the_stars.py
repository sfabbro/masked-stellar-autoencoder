"""Score the All The Stars catalogue on the frozen ``msa-split-v1`` TEST stars.

usage: score_all_the_stars.py --out DIR [--catalogue PATH] [--set-column KEY=NAME ...]
       score_all_the_stars.py --inspect [--catalogue PATH]
       score_all_the_stars.py --out DIR --staged DIR/staged       (rescore, no big reads)

All The Stars (Ji et al. 2026, Zenodo 10.5281/zenodo.25065851) gives Teff, log g
and [M/H] for 300 M Gaia DR4 sources with G < 18. No model is run here: published
values are compared with survey labels, and optionally with saved predictions.

* **Stars.** TEST rows of the labelled table. Their DR3 ids go to DR4 through
  ``dr4_dr3_neighbourhood`` (probable matches, ``gaia_dr4.resolve_dr3_keys``).
* **Unseen by the catalogue.** Its training list is APOGEE / SDSS-V pipelines,
  SAGA, JINAbase, H3, HotPayne and wide binaries. A star with a record from one of
  ``SEEN_BY_CATALOGUE``, or that the catalogue marks as a training star, is not
  scored, and those surveys are never references. H3, HotPayne and the binaries
  are not in our records, so some overlap can remain.
* **References.** One survey value per star and parameter, the first in
  ``REFERENCES``. [Fe/H] below a survey's ``censor`` floor (fine-tune config) is
  not used. Below [Fe/H] = -2 the cells are chosen on a noisy reference.
* **Zero points.** A survey's median offset from a catalogue, over its stars with
  [Fe/H] > -1 and E(B-V) < 0.3, is removed when it has ``MIN_OFFSET`` such stars.
  This is done alike for every catalogue, so no label scale is favoured. Surveys of
  metal-poor stars only have no such stars and keep their raw difference.
* **[M/H] and [Fe/H]** are compared directly.
* **Gravity.** Seismic log g is scored on the out-of-fold values, because nearly
  all seismic stars are in APOGEE.

``--predictions`` sets (``qa/predictions.py``; rows a model has seen are dropped
with ``--exclude-table-splits``) and ``--competitor`` files (``qa/competitors.py``)
are compared with All The Stars on the same stars, with a bootstrap interval on
the ratio of the scatters. A model fitted to other stars of the reference surveys
has learned their label scales beyond a zero point, which All The Stars has not:
read those ratios with the high-resolution cells, where many papers are mixed.

Column names: the archive page names only some columns, so names are matched to
``CANDIDATES`` and the run stops, printing the file's columns, when a required one
is not found. ``--set-column fe_h=NAME`` settles it.

Outputs: ``staged/`` (catalogue rows of the scored stars, references),
``metrics.json``, ``report.md``.
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from masked_stellar_autoencoder.data import gaia_dr4 as G4
from masked_stellar_autoencoder.data.msa_split import FREEZE, TEST, MsaSplit
from masked_stellar_autoencoder.qa.competitors import load_competitor
from masked_stellar_autoencoder.qa.core import ORDER
from masked_stellar_autoencoder.qa.physical import SEISMIC
from masked_stellar_autoencoder.qa.predictions import load_predictions
from masked_stellar_autoencoder.qa.stats import MIN_N, STRATA, assign, nmad

RUNS = Path("/arc/projects/astroai/msa/runs")
TABLE = RUNS / "multisurvey_table_20261117_v5"
CATALOGUE = Path(
    "/arc/projects/astroai/msa/catalogues/labels/all_the_stars2026/original"
)
NBHD = Path("/arc/projects/hats/gaia/dr4_dr3_neighbourhood")
NBHD_COLS = ["source_id", "dr3_source_id", "angular_distance", "probable_match"]

PARAMS = ("teff", "logg", "fe_h")
UNITS = dict(teff="K", logg="dex", fe_h="dex")
BAD = dict(teff=300.0, logg=0.5, fe_h=0.3)  # |difference| that counts as badly wrong
MIN_OFFSET = 100

SEEN_BY_CATALOGUE = ("apogee_", "sdss_dr17_aspcap", "sdss_dr19_", "sdss_dr20_",
                     "saga_", "jinabase_")  # fmt: skip
HIGH_RES = tuple(s for s in ORDER if not s.startswith(SEEN_BY_CATALOGUE))
# second pipelines on the same spectra (training/stopgap_labels.py)
DUPLICATES = ("desi_dr1_sp", "lamost_dr12_mrs_cnn")
# survey-name prefixes, first choice first
REFERENCES = (
    *HIGH_RES, "kirby2010_dsph", "gaia_eso", "galah", "lamost_vmp_li2018", "pristine_aguado2019",
    "bestbrightest_placco2019", "smss_dacosta2019", "desi_dr1", "lamost_dr12_mrs",
    "lamost_dr12_lrs", "sdss_dr12_sspp", "gaia_dr3_gspspec", "rave_dr6",
)  # fmt: skip

# our name -> names to try (case-insensitive). Step-2 (FGKM) labels are scored.
CANDIDATES = {
    "source_id": ("source_id", "gaia_dr4_source_id"),
    "teff": ("s2_teff",),
    "logg": ("s2_logg",),
    "fe_h": ("s2_mh", "s2_m_h", "s2_feh", "s2_fe_h"),
    "e_teff": ("s2_teff_sigma",),
    "e_logg": ("s2_logg_sigma",),
    "e_fe_h": ("s2_mh_sigma", "s2_m_h_sigma", "s2_feh_sigma", "s2_fe_h_sigma"),
    "oof_teff": ("s2_teff_oof",),
    "oof_logg": ("s2_logg_oof",),
    "oof_fe_h": ("s2_mh_oof", "s2_m_h_oof", "s2_feh_oof", "s2_fe_h_oof"),
    "tier_teff": ("s2_teff_tier",),
    "tier_logg": ("s2_logg_tier",),
    "tier_fe_h": ("s2_mh_tier",),
    "ebv": ("ebvm2_d0",),
    "clean": ("c_star_clean",),
    "teff_cool": ("teff_cool",),
    "teff_cool_std": ("teff_cool_std",),
    "wise": ("wise_used",),
    "twomass": ("tmass_used",),
    "variable": ("phot_variable",),
    "yso": ("yso_flag",),
    "qso": ("qso",),
    "p_wd": ("p_wd",),
    "in_training": ("in_training",),
    "in_training_src": ("in_training_src",),
}
# errors and out-of-fold values are required: the seen-star rule and seismic check use them
REQUIRED = ("source_id", *PARAMS, *(f"e_{p}" for p in PARAMS), *(f"oof_{p}" for p in PARAMS))  # fmt: skip


def log(msg):
    print(msg, flush=True)


# ── the catalogue ───────────────────────────────────────────────────────────


def catalogue_files(path) -> list[Path]:
    path = Path(path)
    files = [path] if path.is_file() else sorted(path.rglob("*.parquet"))
    if not files:
        raise SystemExit(f"no parquet file under {path}")
    return files


def resolve_columns(names, overrides=None) -> dict[str, str]:
    """Our column names -> the file's; stops with the file's columns if one is missing."""
    low = {n.lower(): n for n in names}
    out = {}
    for key, options in CANDIDATES.items():
        hit = next((low[o] for o in options if o in low), None)
        if hit:
            out[key] = hit
    for key, name in (overrides or {}).items():
        if key not in CANDIDATES:
            raise SystemExit(f"--set-column {key}: choose from {', '.join(CANDIDATES)}")
        if name not in names:
            raise SystemExit(f"--set-column {key}={name}: no such column")
        out[key] = name
    missing = [k for k in REQUIRED if k not in out]
    if missing:
        raise SystemExit(
            f"columns not found for: {', '.join(missing)}. Pass --set-column KEY=NAME.\n"
            f"The file has: {', '.join(names)}"
        )
    return out


def _truthy(v) -> np.ndarray | None:
    """Boolean flag from a boolean or 0/1 column; None when it is something else."""
    v = pd.Series(v)
    x = pd.to_numeric(v, errors="coerce").to_numpy(np.float64, na_value=np.nan)
    if not np.isin(x[np.isfinite(x)], (0.0, 1.0)).all() or not np.isfinite(x).any():
        return None
    return x == 1.0


def recommended_cut(t: pd.DataFrame) -> tuple[np.ndarray, list[str], list[str]]:
    """The authors' suggested default selection, from the columns that resolved.

    Returns (mask, conditions applied, conditions that could not be applied).
    """
    ok, used, absent = np.ones(len(t), bool), [], []

    def add(label, cond):
        nonlocal ok
        if cond is None:
            absent.append(label)
        else:
            ok &= np.asarray(cond, bool)
            used.append(label)

    add("E(B-V) < 0.3", t["ebv"].to_numpy() < 0.3 if "ebv" in t else None)
    add("clean colour excess", _truthy(t["clean"]) if "clean" in t else None)
    has_cool = "teff_cool" in t and "teff_cool_std" in t
    add("cool-star Teff error < 1%",
        (t["teff_cool_std"] / t["teff_cool"]).to_numpy() < 0.01 if has_cool else None)  # fmt: skip
    add("WISE photometry", _truthy(t["wise"]) if "wise" in t else None)
    add("2MASS photometry", _truthy(t["twomass"]) if "twomass" in t else None)
    for label, c in (("not variable", "variable"), ("not a YSO", "yso"), ("not a QSO", "qso")):
        flag = _truthy(t[c]) if c in t else None
        add(label, None if flag is None else ~flag)
    # the authors give no white-dwarf threshold; a missing probability passes
    add("white-dwarf probability < 0.5", ~(t["p_wd"].to_numpy() >= 0.5) if "p_wd" in t else None)
    tiers = all(f"tier_{p}" in t for p in PARAMS)
    (used if tiers else absent).append("tier 1 of each label")
    return ok, used, absent


def recommended(cat: pd.DataFrame) -> tuple[pd.DataFrame, list[str], list[str]]:
    """Rows in the default selection, each label blanked where it is not tier 1."""
    ok, used, absent = recommended_cut(cat)
    out = cat[ok].copy()
    for p in PARAMS:
        if f"tier_{p}" in out:
            tier = pd.to_numeric(out[f"tier_{p}"], errors="coerce").to_numpy(np.float64)
            out[p] = np.where(tier == 1, out[p].to_numpy(np.float64), np.nan)
    return out, used, absent


def read_catalogue(files, columns: dict, ids, batch: int = 2_000_000):
    """Rows whose DR4 ``source_id`` is in ``ids``, renamed; and whole-file counts."""
    import pyarrow.parquet as pq

    ids = np.unique(np.asarray(ids, np.int64))
    rename = {v: k for k, v in columns.items()}
    parts, total, with_feh = [], 0, 0
    for f in files:
        pf = pq.ParquetFile(f)
        for b in pf.iter_batches(batch_size=batch, columns=list(columns.values())):
            sid = b.column(columns["source_id"]).to_numpy(zero_copy_only=False)
            feh = b.column(columns["fe_h"]).to_numpy(zero_copy_only=False)
            total += len(sid)
            with_feh += int(np.isfinite(feh.astype(np.float64)).sum())
            pos = np.searchsorted(ids, sid).clip(max=len(ids) - 1)
            hit = np.flatnonzero(ids[pos] == sid)
            if len(hit):
                parts.append(b.take(hit).to_pandas().rename(columns=rename))
        log(f"{f.name}: {total} rows read, {sum(map(len, parts))} matched")
    if not parts:
        raise SystemExit("no scored star is in the catalogue: check the id release")
    return pd.concat(parts, ignore_index=True), dict(rows=total, with_feh=with_feh)


def _neighbourhood_part(args):
    import pyarrow.parquet as pq

    path, ids = args
    nb = pq.read_table(path, columns=NBHD_COLS).to_pandas()
    nb = nb[nb["probable_match"].fillna(False).astype(bool)]
    mine = np.isin(nb["dr3_source_id"].to_numpy(np.int64), ids)
    dr4 = nb["source_id"].to_numpy(np.int64)
    # keep every DR3 match of those DR4 sources, so that merges are recognised
    return nb.loc[np.isin(dr4, dr4[mine]), NBHD_COLS[:3]]


def dr4_ids(dr3_ids, nbhd, workers: int = 4) -> pd.DataFrame:
    """DR4 ``source_id`` per DR3 id (closest child of a split; merges dropped)."""
    ids = np.unique(np.asarray(dr3_ids, np.int64))
    files = [G4.partition_path(nbhd, k, p) for k, p in G4.read_partition_info(nbhd)]
    with ThreadPoolExecutor(workers) as pool:
        nb = pd.concat(
            pool.map(_neighbourhood_part, [(f, ids) for f in files]), ignore_index=True
        )
    keys, info = G4.resolve_dr3_keys(nb)
    keys = keys[np.isin(keys["dr3_source_id"].to_numpy(np.int64), ids)]
    log(f"DR4 ids for {len(keys)} of {len(ids)} stars ({info})")
    return keys[["source_id", "dr3_source_id"]]


# ── references ──────────────────────────────────────────────────────────────


def load_table(path) -> pd.DataFrame:
    """Row-ordered ``source_id``, G, SFD E(B-V) and |b| of the labelled table."""
    from astropy.coordinates import SkyCoord
    from astropy.io import fits

    with fits.open(path, memmap=True) as h:
        d = h[1].data
        get = {c: np.array(d[c], np.float64) for c in ("G", "EBV", "RA", "DEC")}
        sid = np.array(d["source_id"], np.int64)
    b = np.full(len(sid), np.nan)
    ok = np.isfinite(get["RA"]) & np.isfinite(get["DEC"])
    b[ok] = SkyCoord(get["RA"][ok], get["DEC"][ok], unit="deg").galactic.b.deg
    return pd.DataFrame(
        dict(source_id=sid, G=get["G"], ebv_sfd=get["EBV"], abs_b=np.abs(b))
    )


def build_references(rec, table: pd.DataFrame, part, censor=None) -> pd.DataFrame:
    """Long table (source_id, param, ref, e_ref, survey, covariates) of TEST stars.

    ``seen`` marks stars with a record from a survey the catalogue trains on.
    """
    names = [str(n) for n in rec["survey_names"]]
    row, code = np.asarray(rec["row"]), np.asarray(rec["survey"])
    seen_code = [i for i, n in enumerate(names) if n.startswith(SEEN_BY_CATALOGUE)]
    seen = np.zeros(len(table), bool)
    seen[row[np.isin(code, seen_code)]] = True
    test = np.asarray(part) == TEST
    params = [str(p) for p in rec["parameters"]]
    usable = [(i, n) for i, n in enumerate(names) if n not in DUPLICATES]
    order = [i for r in REFERENCES for i, n in usable if n.startswith(r)]
    seismic = [i for i, n in enumerate(names) if n in SEISMIC]
    parts = []
    for param, codes in (*((p, order) for p in PARAMS), ("logg_seismic", seismic)):
        j = params.index(param.split("_seismic")[0])
        ref = np.full(len(table), np.nan)
        err, src = ref.copy(), np.full(len(table), -1)
        for c in reversed(codes):  # earlier in the list overwrites later
            v, e = rec["value"][:, j], rec["error"][:, j]
            m = (code == c) & np.isfinite(v) & test[row]
            floor = (censor or {}).get(names[c], {}).get(param)
            if floor is not None:
                m &= v > floor
            ref[row[m]], err[row[m]], src[row[m]] = v[m], e[m], c
        k = np.flatnonzero(np.isfinite(ref))
        t = table.iloc[k].reset_index(drop=True)
        parts.append(t.assign(param=param, ref=ref[k], e_ref=err[k], seen=seen[k],
                              survey=np.array(names, object)[src[k]]))  # fmt: skip
    out = pd.concat(parts, ignore_index=True)
    feh = out[out.param == "fe_h"].set_index("source_id")["ref"]
    out["feh_ref"] = out["source_id"].map(feh)
    return out


# ── scoring ─────────────────────────────────────────────────────────────────


def attach(refs: pd.DataFrame, cat: pd.DataFrame, param: str) -> pd.DataFrame:
    """Reference rows of ``param`` with the catalogue's value ``x`` and error ``e_x``."""
    p = param.split("_seismic")[0]
    c = cat.drop_duplicates("source_id").set_index("source_id")
    d = refs[(refs.param == param) & refs.source_id.isin(c.index)].copy()
    d["x"] = c[p].reindex(d.source_id).to_numpy(np.float64)
    d["e_x"] = (
        c[f"e_{p}"].reindex(d.source_id).to_numpy(np.float64)
        if f"e_{p}" in c
        else np.nan
    )
    return d[np.isfinite(d.x)]


def residual(d: pd.DataFrame, x: str = "x") -> tuple[np.ndarray, dict]:
    """``x`` - reference with each survey's zero point removed (module docstring)."""
    r = (d[x] - d.ref).to_numpy(np.float64)
    clean = ((d.feh_ref > -1) & (d.ebv_sfd < 0.3)).to_numpy()
    survey, offsets = d.survey.to_numpy(), {}
    out = r.copy()
    for s in np.unique(survey):
        m = survey == s
        k = m & clean
        off = float(np.median(r[k])) if k.sum() >= MIN_OFFSET else 0.0
        offsets[str(s)] = dict(n=int(m.sum()), n_clean=int(k.sum()), offset=off)
        out[m] -= off
    return out, offsets


def _bootstrap(fn, *arrays, seed=0):
    """95 % percentile interval of ``fn`` over star resamples."""
    n = len(arrays[0])
    if n < MIN_N:
        return [float("nan")] * 2
    rng = np.random.default_rng(seed)
    v = [
        fn(*(a[i] for a in arrays))
        for i in (rng.integers(0, n, n) for _ in range(200 if n < 20_000 else 50))
    ]
    return [float(q) for q in np.percentile(v, (2.5, 97.5))]


def cells(d: pd.DataFrame) -> dict[str, np.ndarray]:
    """Masks of the reported cells: all, headline combinations, then QA strata."""
    G, z = d.G.to_numpy(np.float64), d.feh_ref.to_numpy(np.float64)
    high_res = d.survey.isin(HIGH_RES).to_numpy()
    out = {
        "all": np.ones(len(d), bool),
        "G < 15": G < 15,
        "G 16-18": (G >= 16) & (G < 18),
        "[Fe/H] < -2": z < -2,
        "[Fe/H] < -2, G < 16": (z < -2) & (G < 16),
        "[Fe/H] < -2, G >= 16": (z < -2) & (G >= 16),
        "high-resolution reference": high_res,
        "high-resolution reference, [Fe/H] < -2": high_res & (z < -2),
    }
    for axis, col in (
        ("G", "G"),
        ("feh_ref", "feh_ref"),
        ("ebv_sfd", "ebv_sfd"),
        ("abs_b", "abs_b"),
    ):
        lab = assign(axis, d[col].to_numpy(np.float64))
        out |= {f"{axis} {s}": lab == s for s in STRATA[axis][1]}
    return out


def cell_metrics(r, e_x, e_ref, bad: float) -> dict:
    """Bias, robust and total scatter, badly wrong fraction and 68 % coverage."""
    n = len(r)
    out = dict(n=n, descriptive=n < MIN_N)
    if not n:
        return out
    q = np.isfinite(e_x) & np.isfinite(e_ref) & (e_x > 0) & (e_ref >= 0)
    s = np.hypot(e_x[q], e_ref[q])
    return out | dict(
        bias=float(np.median(r)),
        nmad=nmad(r),
        nmad_95=_bootstrap(nmad, r),
        std=float(np.std(r)),
        bad_fraction=float(np.mean(np.abs(r) > bad)),
        median_e_ref=float(np.nanmedian(e_ref)) if np.isfinite(e_ref).any() else None,
        n_coverage=int(q.sum()),
        coverage_68=float(np.mean(np.abs(r[q]) <= s)) if q.any() else None,
    )


def score(refs: pd.DataFrame, cat: pd.DataFrame, params=PARAMS) -> dict:
    """One catalogue alone, per parameter and cell."""
    out = {}
    for param in params:
        d = attach(refs, cat, param)
        r, offsets = residual(d)
        bad = BAD[param.split("_seismic")[0]]
        out[param] = dict(
            offsets=offsets,
            cells={
                k: cell_metrics(r[m], d.e_x.to_numpy()[m], d.e_ref.to_numpy()[m], bad)
                for k, m in cells(d).items()
            },
        )
    return out


def paired(refs: pd.DataFrame, cat: pd.DataFrame, other: pd.DataFrame) -> dict:
    """Another catalogue against All The Stars on the stars both have."""
    out = {}
    for param in PARAMS:
        if param not in other:
            continue
        d = attach(refs, cat, param).merge(
            attach(refs, other, param)[["source_id", "x"]], on="source_id", suffixes=("", "_o")
        )  # fmt: skip
        ra, ro = residual(d)[0], residual(d, "x_o")[0]
        out[param] = {}
        for k, m in cells(d).items():
            a, o = ra[m], ro[m]
            c = dict(n=len(a), descriptive=len(a) < MIN_N)
            if len(a):
                c |= dict(
                    nmad_ats=nmad(a), nmad_other=nmad(o),
                    bias_ats=float(np.median(a)), bias_other=float(np.median(o)),
                    bad_ats=float(np.mean(np.abs(a) > BAD[param])),
                    bad_other=float(np.mean(np.abs(o) > BAD[param])),
                    ratio=nmad(o) / nmad(a) if nmad(a) else None,
                    ratio_95=_bootstrap(lambda x, y: nmad(y) / max(nmad(x), 1e-9), a, o),
                )  # fmt: skip
            out[param][k] = c
    return out


def training_flags(cat: pd.DataFrame) -> pd.DataFrame:
    """Per parameter, whether the star is in the catalogue's training labels.

    ``s2_<L>_oof`` is a boolean: true where the published value is the out-of-fold
    prediction of a labelled star.
    """
    flags = {p: _truthy(cat[f"oof_{p}"]) for p in PARAMS}
    bad = [p for p, f in flags.items() if f is None]
    if bad:
        raise SystemExit(f"out-of-fold column is not a flag for: {', '.join(bad)}")
    return pd.DataFrame(flags, index=cat.index)


def training_stars(cat: pd.DataFrame) -> np.ndarray:
    """Stars with any out-of-fold flag or a non-zero ``in_training``."""
    trained = training_flags(cat).to_numpy().any(1)
    if "in_training" in cat:
        trained |= pd.to_numeric(cat["in_training"], errors="coerce").to_numpy(np.float64) > 0
    return trained


def out_of_fold(cat: pd.DataFrame) -> pd.DataFrame:
    """The training stars alone, whose published values are out-of-fold."""
    flags, out = training_flags(cat), cat[["source_id"]].copy()
    for p in PARAMS:
        out[p] = np.where(flags[p], cat[p].to_numpy(np.float64), np.nan)
        out[f"e_{p}"] = cat[f"e_{p}"].to_numpy(np.float64)
    return out


# ── report ──────────────────────────────────────────────────────────────────


def _f(x, nd=3, sign=False):
    if x is None or not np.isfinite(x):
        return "–"
    return f"{x:+.{nd}f}" if sign else f"{x:.{nd}f}"


def _clean(o):
    """Plain JSON values, with null for non-finite numbers."""
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, list | tuple):
        return [_clean(v) for v in o]
    if isinstance(o, np.generic):
        o = o.item()
    return None if isinstance(o, float) and not np.isfinite(o) else o


def _table(res: dict, param: str) -> list[str]:
    nd = 0 if param == "teff" else 3
    p = param.split("_seismic")[0]
    L = [
        f"| cell | n | bias | NMAD (95 %) | total | wrong by > {BAD[p]:g} {UNITS[p]} "
        "| reference error | 68 % coverage |",
        "|---|--:|--:|---|--:|--:|--:|--:|",
    ]
    for k, c in res["cells"].items():
        if not c["n"]:
            continue
        lo, hi = c["nmad_95"]
        L.append(f"| {k}{'*' if c['descriptive'] else ''} | {c['n']} | {_f(c['bias'], nd, True)} "
                 f"| {_f(c['nmad'], nd)} ({_f(lo, nd)}–{_f(hi, nd)}) | {_f(c['std'], nd)} "
                 f"| {_f(100 * c['bad_fraction'], 1)} % | {_f(c['median_e_ref'], nd)} "
                 f"| {_f(c['coverage_68'], 2)} |")  # fmt: skip
    return L


def write_report(m: dict) -> str:
    c, s = m["catalogue"], m["stars"]
    L = [
        "# All The Stars on the msa-split-v1 TEST stars", "",
        f"Catalogue: {c['rows']} rows, {c['with_feh']} with a step-2 [M/H]. TEST stars with a "
        f"reference: {s['test_with_reference']}; with a DR4 id: {s['with_dr4_id']}; in the "
        f"catalogue: {s['in_catalogue']}, {s['catalogue_training_stars']} of them with an "
        f"out-of-fold flag or a training mark (training stars). Scored (neither those nor stars with a record "
        f"from a survey it trains on): {s['scored']}; in the recommended selection: "
        f"{s['recommended']} (fewer per label after its tier cut).", "",
        "Differences are catalogue − reference after removing each survey's zero point (script "
        "docstring). NMAD and total scatter include the reference error. Cells marked * hold "
        f"fewer than {MIN_N} stars. Coverage uses the catalogue's recalibrated errors added in "
        "quadrature to the published reference errors, which some surveys underestimate.", "",
        "Recommended selection: " + "; ".join(c["cut_used"] or ["none"])
        + (". **Not applied, column not found: " + "; ".join(c["cut_absent"]) + ".**"
           if c["cut_absent"] else "."), "",
    ]  # fmt: skip
    for title, key in (
        ("Every scored star", "all"),
        ("Recommended selection", "recommended"),
    ):
        L += [f"## {title}", ""]
        for param, res in m["scores"][key].items():
            L += [f"### {param}", "", *_table(res, param), ""]
    L += ["## Seismic log g, out-of-fold values", ""]
    L += [*_table(m["seismic"], "logg_seismic"), ""]
    if m["paired"]:
        L += ["## Same-star comparisons", "",
              "Each catalogue has its own zero points removed. A model fitted to other stars of "
              "the reference surveys knows their label scales beyond a zero point, and All The "
              "Stars does not; the high-resolution cells are the least affected.", ""]  # fmt: skip
    for name, res in m["paired"].items():
        L += [f"## {name} against All The Stars, same stars", ""]
        for param, cs in res.items():
            nd = 0 if param == "teff" else 3
            L += [f"### {param}", "",
                  f"| cell | n | bias ATS | bias {name} | NMAD ATS | NMAD {name} | ratio (95 %) "
                  f"| badly wrong ATS | badly wrong {name} |",
                  "|---|--:|--:|--:|--:|--:|---|--:|--:|"]  # fmt: skip
            for k, x in cs.items():
                if not x["n"]:
                    continue
                lo, hi = x["ratio_95"]
                L.append(f"| {k}{'*' if x['descriptive'] else ''} | {x['n']} | {_f(x['bias_ats'], nd, True)} "
                         f"| {_f(x['bias_other'], nd, True)} | {_f(x['nmad_ats'], nd)} | {_f(x['nmad_other'], nd)} "
                         f"| {_f(x['ratio'], 2)} ({_f(lo, 2)}–{_f(hi, 2)}) | {_f(100 * x['bad_ats'], 1)} % "
                         f"| {_f(100 * x['bad_other'], 1)} % |")  # fmt: skip
            L.append("")
    L += ["## Survey zero points (every scored star)", "",
          "| parameter | survey | stars | clean stars | offset removed |", "|---|---|--:|--:|--:|"]  # fmt: skip
    for param, res in m["scores"]["all"].items():
        for sv, o in sorted(res["offsets"].items(), key=lambda kv: -kv[1]["n"]):
            L.append(f"| {param} | {sv} | {o['n']} | {o['n_clean']} "
                     f"| {_f(o['offset'], 0 if param == 'teff' else 3, True)} |")  # fmt: skip
    return "\n".join(L) + "\n"


# ── driver ──────────────────────────────────────────────────────────────────


def _kv(items) -> dict:
    out = {}
    for it in items:
        k, sep, v = it.partition("=")
        if not sep or not v:
            raise SystemExit(f"expected KEY=VALUE, got {it!r}")
        out[k] = v
    return out


def stage(a, columns, files, out: Path) -> None:
    """References of the TEST stars and their catalogue rows, as slim parquet files."""
    import yaml

    table = load_table(a.table)
    part = MsaSplit.from_freeze(a.split_dir).partition(table.source_id.to_numpy())
    censor = yaml.safe_load(Path(a.config).read_text())["multisurvey"].get("censor", {})
    with np.load(a.records, allow_pickle=False) as z:
        rec = {k: z[k] for k in z.files}
    refs = build_references(rec, table, part, censor)
    log(f"{refs.source_id.nunique()} TEST stars with a reference")
    keys = dr4_ids(refs.source_id.unique(), a.nbhd, a.workers)
    rows, counts = read_catalogue(files, columns, keys.source_id)
    rows = rows.rename(columns=dict(source_id="dr4_source_id")).merge(
        keys.rename(columns=dict(source_id="dr4_source_id", dr3_source_id="source_id")),
        on="dr4_source_id",
    )
    out.mkdir(parents=True, exist_ok=True)
    refs.to_parquet(out / "references.parquet", index=False)
    rows.to_parquet(out / "all_the_stars.parquet", index=False)
    counts |= dict(columns=columns, with_dr4_id=len(keys))
    (out / "staged.json").write_text(json.dumps(counts, indent=2) + "\n")


def restage(columns, files, old: Path, out: Path) -> None:
    """Re-read the catalogue for the stars of a finished staged/ folder (more columns)."""
    info = json.loads((old / "staged.json").read_text())
    keys = pd.read_parquet(old / "all_the_stars.parquet", columns=["dr4_source_id", "source_id"])
    rows, counts = read_catalogue(files, columns, keys.dr4_source_id)
    rows = rows.rename(columns=dict(source_id="dr4_source_id")).merge(keys, on="dr4_source_id")
    out.mkdir(parents=True, exist_ok=True)
    pd.read_parquet(old / "references.parquet").to_parquet(out / "references.parquet", index=False)
    rows.to_parquet(out / "all_the_stars.parquet", index=False)
    info |= counts | dict(columns=columns)
    (out / "staged.json").write_text(json.dumps(info, indent=2) + "\n")


def unseen_predictions(name: str, spec: str, exclude) -> pd.DataFrame:
    """Medians of a prediction set (PATH[:ADAPTER]) on rows the model has not seen."""
    path, _, adapter = spec.partition(":")
    pred = load_predictions(path, adapter or "auto", model=name)
    if "table_split" not in pred.extra:
        raise SystemExit(f"{name}: no table_split, so seen rows cannot be dropped")
    ok = ~np.isin(np.asarray(pred.extra["table_split"]), exclude)
    frame = pd.DataFrame({p: pred.median(p) for p in PARAMS if p in pred.q})
    return frame.assign(source_id=pred.source_id)[ok]


def evaluate(a, staged: Path, models: dict[str, pd.DataFrame]) -> dict:
    refs = pd.read_parquet(staged / "references.parquet")
    cat = pd.read_parquet(staged / "all_the_stars.parquet")
    info = json.loads((staged / "staged.json").read_text())
    rec, used, absent = recommended(cat)
    trained = training_stars(cat)
    unseen = refs[~refs.seen & ~refs.source_id.isin(cat.source_id[trained])]
    labels = unseen[unseen.param != "logg_seismic"]
    if not cat.source_id.isin(labels.source_id).any():
        raise SystemExit(
            f"no star left to score: {trained.sum()} of {len(cat)} have an out-of-fold flag"
        )
    seismic = score(refs, out_of_fold(cat), ("logg_seismic",))["logg_seismic"]
    m = dict(
        catalogue=dict(rows=info["rows"], with_feh=info["with_feh"], columns=info["columns"],
                       cut_used=used, cut_absent=absent),
        stars=dict(test_with_reference=refs.source_id.nunique(), with_dr4_id=info["with_dr4_id"],
                   in_catalogue=len(cat), catalogue_training_stars=int(trained.sum()),
                   scored=int(cat.source_id.isin(labels.source_id).sum()),
                   recommended=int(rec.source_id.isin(labels.source_id).sum())),
        scores=dict(all=score(labels, cat), recommended=score(labels, rec)),
        seismic=seismic,
        paired={},
    )  # fmt: skip
    ids = labels.source_id.unique()
    for name, frame in models.items():
        m["paired"][name] = paired(labels, cat, frame)
        m["paired"][f"{name} (recommended selection)"] = paired(labels, rec, frame)
    for name, path in _kv(a.competitor).items():
        frame = load_competitor(name, path, ids)
        if "in_training" in frame:
            frame = frame[~frame.in_training.astype(bool)]
        m["paired"][name] = paired(labels, cat, frame)
    return m


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--catalogue", type=Path, default=CATALOGUE)
    p.add_argument("--inspect", action="store_true", help="print the columns and exit")
    p.add_argument("--set-column", action="append", default=[], metavar="KEY=NAME")
    p.add_argument("--table", type=Path, default=TABLE / "finetune.fits")
    p.add_argument("--records", type=Path, default=TABLE / "records.npz")
    p.add_argument("--config", default="configs/finetune-multisurvey-20261121-v10.yaml")
    p.add_argument("--nbhd", type=Path, default=NBHD)
    p.add_argument("--split-dir", type=Path, default=FREEZE)
    p.add_argument("--predictions", action="append", default=[], help="NAME=PATH[:ADAPTER]")  # fmt: skip
    p.add_argument("--competitor", action="append", default=[], help="NAME=PATH")
    p.add_argument(
        "--exclude-table-splits",
        type=lambda s: [int(x) for x in s.split(",")],
        default=[0, 1],
        help="table splits the --predictions models have seen (default 0,1)",
    )
    p.add_argument("--staged", type=Path, help="score a finished staged/ folder")
    p.add_argument("--restage", type=Path, help="re-read the catalogue rows of a staged/ folder")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--out", type=Path)
    a = p.parse_args(argv)
    if not a.inspect and a.out is None:
        raise SystemExit("--out is required")
    models = {}
    if not a.inspect:  # fail on a bad input before the long read
        for name, spec in _kv(a.predictions).items():
            models[name] = unseen_predictions(name, spec, a.exclude_table_splits)
        for name, path in _kv(a.competitor).items():
            if not Path(path).exists():
                raise SystemExit(f"{name}: {path} does not exist")
    staged = a.staged
    if staged is None:
        import pyarrow.parquet as pq

        files = catalogue_files(a.catalogue)
        schema = pq.read_schema(files[0])
        if a.inspect:
            for f in schema:
                log(f"{f.name}\t{f.type}")
        columns = resolve_columns(schema.names, _kv(a.set_column))
        log(f"columns: {columns}")
        log(f"not found: {[k for k in CANDIDATES if k not in columns]}")
        if a.inspect:
            return
        staged = a.out / "staged"
        if a.restage:
            restage(columns, files, a.restage, staged)
        else:
            stage(a, columns, files, staged)
    a.out.mkdir(parents=True, exist_ok=True)
    m = _clean(evaluate(a, staged, models))
    (a.out / "metrics.json").write_text(json.dumps(m, indent=1) + "\n")
    (a.out / "report.md").write_text(write_report(m))
    log(f"scored {m['stars']['scored']} stars: {a.out}/report.md")


if __name__ == "__main__":
    sys.exit(main())
