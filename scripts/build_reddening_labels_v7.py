#!/usr/bin/env python
"""E(B-V) labels v7: every colour of photometry_v1a (training/reddening_sed.py).

Stages (``--stages``, default all, in order):

records     master label records -> one record per (star, survey), one survey per
            dependency group (same spectra), quality and sentinel cuts
            -> ``records_selected.parquet``
dr4         Gaia DR4 (v7.2): DR3 keys of labelled stars through dr3_neighbourhood
            (probable_match; split -> closest child, merges dropped), DR4 G/BP/RP and
            neighbour (blending) features from all DR4 sources within 16"
            -> ``dr4_labelled.parquet``, ``dr4_info.json``
photometry  photometry_v1a partitions -> rows of labelled stars, contract quality
            rules applied (``v11/contract.yaml``, ``gaia_keyed_v1a``)
            -> ``photometry_labelled.parquet``
fit         fit intrinsic colours, reddening vector and noise on msa-split-v1 FIT
            stars; estimate E(B-V) for every labelled star
            -> ``ebv_labels.parquet``, ``model.npz``, ``fit_diagnostics.json``
qa          calibration checks (held-out low-dust stars against the map, chi^2,
            wide binaries, cluster members, v6 comparison) -> ``qa.json``,
            ``report.md``

Outputs go to ``--out`` (on CANFAR a run directory under
/arc/projects/astroai/msa/runs/). Labels are E(B-V) on the SFD scale of the
Casagrande et al. (2021) law; see the module docstring for the model.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from masked_stellar_autoencoder.training import reddening_sed as R  # noqa: E402

STAGES = ("records", "dr4", "photometry", "fit", "qa")
REF = "gaia_g"
BANDS = [
    "gaia_g", "gaia_bp", "gaia_rp",
    "sdss_u", "sdss_g", "sdss_r", "sdss_i", "sdss_z",
    "skymapper_u", "skymapper_v", "skymapper_g", "skymapper_r", "skymapper_i", "skymapper_z",
    "ps1_g", "ps1_r", "ps1_i", "ps1_z", "ps1_y",
    "catwise_w1", "catwise_w2",
]  # fmt: skip
# One survey per dependency group (same spectra): the first listed wins. Order of
# finetune-multisurvey-20261121-v10.yaml spectra_groups, plus DESI and LAMOST MRS.
PRIORITY = [
    "sdss_dr19_astra_aspcap", "apogee_dr17", "sdss_dr19_astra_astronn",
    "sdss_dr19_astra_thepayne", "sdss_dr19_astra_apogeenet",
    "sdss_dr20_bossnet", "sdss_dr20_astra_slam",
    "lamost_vmp_li2018", "lamost_cat_li2025", "lamost_dr12_lrs",
    "lamost_dr12_mrs", "lamost_dr12_mrs_cnn", "desi_dr1", "desi_dr1_sp",
]  # fmt: skip
# Excluded in v10 (their [Fe/H] floors and scale problems); kept out here too.
# desi_dr1_sp (FERRE on the DESI spectra) is dropped since v7.1: its stars without an
# RVSpecFit record had fitted label noise of 1,240 K / 2.8 dex and pull NMAD 4.8 (v7).
EXCLUDE = [
    "sdss_dr19_astra_thepayne",
    "sdss_dr19_astra_apogeenet",
    "sdss_dr19_astra_astronn",
    "desi_dr1_sp",
]
RECORD_CUTS = {"sdss_dr20_astra_slam": {"teff": (None, 3800.0)}}
# Known placeholder ids: 0 (no match, most surveys) and 999999 (DESI DR1 and its SP
# twin: 1,033,535 records each). Ids with many records in one survey are only
# reported: AMBRE FEROS and JINAbase hold real stars observed > 100 times.
SENTINEL_IDS = [0, 999999]
MAX_RECORDS_PER_ID = 100  # report ids with more records than this in one survey
# Quoted label errors above these are failed fits (records dropped); non-finite or
# non-positive quoted errors are unknown (NaN: only the fitted noise floor applies).
# Seen in the master: e_teff up to 1e20 K (LAMOST MRS, SLAM, DESI SP, S5, GSP-Spec).
MAX_QUOTED_ERROR = {"e_teff": 1000.0, "e_logg": 1.5, "e_fe_h": 1.5}
RECORD_COLUMNS = ["survey", "dependency_group", "source_id", "teff", "e_teff",
                  "logg", "e_logg", "fe_h", "e_fe_h", "fit_ok", "snr"]  # fmt: skip


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ---------------------------------------------------------------------------
# records
# ---------------------------------------------------------------------------


def select_records(frames) -> tuple[pd.DataFrame, dict]:
    """Quality cuts, sentinel ids, best record per (star, survey), one survey per
    dependency group. ``frames`` may be a generator (one survey file at a time:
    44M raw records do not fit in a small session)."""
    info: dict = {"surveys": {}}
    keep = []
    for t in frames:
        s = str(t["survey"].iloc[0]) if len(t) else "?"
        n0 = len(t)
        if s in EXCLUDE:
            info["surveys"][s] = {"records": n0, "excluded": True}
            continue
        ok = t["fit_ok"].fillna(False).to_numpy(bool) & (t["source_id"].to_numpy() > 0)
        for c in ("teff", "logg", "fe_h"):
            ok &= np.isfinite(t[c].to_numpy("f8"))
        ok &= (t["teff"].to_numpy("f8") > 2500) & (t["teff"].to_numpy("f8") < 12000)
        n_err_unknown = 0
        failed = np.zeros(len(t), bool)
        for c, cap in MAX_QUOTED_ERROR.items():
            e = t[c].to_numpy("f8").copy()
            failed |= np.isfinite(e) & (e > cap)
            unknown = ~np.isfinite(e) | (e <= 0)
            n_err_unknown += int((unknown & ok).sum())
            e[unknown] = np.nan
            t[c] = e
        ok &= ~failed
        for col, (lo, hi) in RECORD_CUTS.get(s, {}).items():
            v = t[col].to_numpy("f8")
            if lo is not None:
                ok &= v >= lo
            if hi is not None:
                ok &= v < hi
        sid = t["source_id"].to_numpy("i8")
        vc = pd.Series(sid).value_counts()
        bad_ids = set(SENTINEL_IDS)
        heavy = sorted(
            int(i) for i in vc.index[vc > MAX_RECORDS_PER_ID] if i not in bad_ids
        )
        sent = np.isin(sid, list(bad_ids))
        u = t[ok & ~sent]
        # best record per star within the survey: highest S/N, else first
        u = u.assign(_snr=u["snr"].fillna(-np.inf)).sort_values(
            ["source_id", "_snr"], ascending=[True, False], kind="stable"
        )
        u = u.drop_duplicates("source_id").drop(columns="_snr")
        info["surveys"][s] = {
            "records": n0, "pass_quality": int(ok.sum()),
            "sentinel_records": int(sent.sum()),
            "sentinel_ids": sorted(int(i) for i in bad_ids if i in set(vc.index)),
            "ids_over_max_records": heavy,
            "stars": int(len(u)),
            "dropped_error_over_cap": int(failed.sum()),
            "errors_set_unknown": n_err_unknown,
        }  # fmt: skip
        for c in ("survey", "dependency_group"):
            v = u[c].astype(object)
            u[c] = v.where(v.notna(), "").astype(str).astype("category")
        keep.append(u.drop(columns=["fit_ok"]))
        del t, u
    from pandas.api.types import union_categoricals

    cats = {
        c: union_categoricals([k[c] for k in keep])
        for c in ("survey", "dependency_group")
    }
    r = pd.concat([k.drop(columns=list(cats)) for k in keep], ignore_index=True)
    for c, v in cats.items():
        r[c] = v
    rank = {s: i for i, s in enumerate(PRIORITY)}
    scat = r["survey"].cat.categories
    r["_rank"] = np.array([rank.get(c, len(rank)) for c in scat])[r["survey"].cat.codes]
    # same-spectra key: the dependency group, or the survey itself when it has none
    dep = r["dependency_group"]
    empty = np.array([c == "" for c in dep.cat.categories])[dep.cat.codes]
    r["_grp"] = np.where(
        empty, -1 - r["survey"].cat.codes.to_numpy("i8"), dep.cat.codes.to_numpy("i8")
    )
    r = r.sort_values(["source_id", "_grp", "_rank"], kind="stable")
    before = len(r)
    r = r.drop_duplicates(["source_id", "_grp"]).drop(columns=["_rank", "_grp"])
    info["dropped_same_spectra"] = int(before - len(r))
    info["records"] = int(len(r))
    info["stars"] = int(r["source_id"].nunique())
    return r.reset_index(drop=True), info


def stage_records(a, out: Path):
    files = sorted(Path(a.records).glob("*.parquet"))
    if not files:
        raise SystemExit(f"no record files in {a.records}")

    def frames():
        import pyarrow.parquet as pq

        for f in files:
            t = pq.read_table(f, columns=RECORD_COLUMNS).to_pandas(
                strings_to_categorical=True
            )
            log(f"read {f.name}: {len(t)} records")
            if len(t):
                yield t

    r, info = select_records(frames())
    r.to_parquet(out / "records_selected.parquet", index=False)
    (out / "records_info.json").write_text(json.dumps(info, indent=1) + "\n")
    np.save(out / "label_ids.npy", np.unique(r["source_id"].to_numpy("i8")))
    log(f"records: {info['records']} records of {info['stars']} stars")


# ---------------------------------------------------------------------------
# Gaia DR4
# ---------------------------------------------------------------------------

DR4_COLS = [
    "source_id", "ra", "dec", "_healpix_29",
    "phot_g_mean_mag", "phot_g_mean_flux_over_error",
    "phot_bp_mean_mag", "phot_bp_mean_flux_over_error",
    "phot_rp_mean_mag", "phot_rp_mean_flux_over_error",
    "blended", "ipd_frac_multi_peak", "phot_proc_flag",
]  # fmt: skip
NBHD_COLS = ["source_id", "dr3_source_id", "angular_distance", "probable_match"]
GAIA_DR4_BANDS = {"gaia_g": "g", "gaia_bp": "bp", "gaia_rp": "rp"}


def _dr4_partition(args):
    order, npix, dr4_root, nbhd_root, nbhd_parts, ids_path, out_dir = args
    import pyarrow.parquet as pq

    from masked_stellar_autoencoder.data import gaia_dr4 as G4

    ids = np.load(ids_path)
    lo, hi = G4.hpx_range(order, npix)
    filt = [("_healpix_29", ">=", lo), ("_healpix_29", "<", hi)]
    tabs = []
    for k2, p2 in G4.overlapping(nbhd_parts, order, npix):
        f = G4.partition_path(nbhd_root, k2, p2)
        tabs.append(pq.read_table(f, columns=NBHD_COLS, filters=filt).to_pandas())
    if not tabs:
        return (order, npix), 0
    nb = pd.concat(tabs, ignore_index=True)
    nb = nb[nb["probable_match"].fillna(False).astype(bool)]
    d3 = nb["dr3_source_id"].to_numpy("i8")
    pos = np.minimum(np.searchsorted(ids, d3), len(ids) - 1)
    labelled = ids[pos] == d3
    # every probable DR3 match of a DR4 source that has a labelled one (merges)
    cand = np.unique(nb["source_id"].to_numpy("i8")[labelled])
    if not len(cand):
        return (order, npix), 0
    nb = nb[np.isin(nb["source_id"].to_numpy("i8"), cand)]
    t = pq.read_table(
        G4.partition_path(dr4_root, order, npix), columns=DR4_COLS
    ).to_pandas()
    sid = t["source_id"].to_numpy("i8")
    q = np.flatnonzero(np.isin(sid, cand))
    feats = G4.neighbour_features(
        t["ra"].to_numpy(), t["dec"].to_numpy(), t["phot_g_mean_mag"].to_numpy(), q
    )
    df = t.iloc[q].reset_index(drop=True)
    for k, v in feats.items():
        df[k] = v
    df["near_edge"] = G4.near_partition_edge(
        df["ra"].to_numpy(), df["dec"].to_numpy(), order, npix
    )
    df.to_parquet(Path(out_dir) / f"dr4_{order}_{npix}.parquet", index=False)
    nb.to_parquet(Path(out_dir) / f"nbhd_{order}_{npix}.parquet", index=False)
    return (order, npix), len(df)


def stage_dr4(a, out: Path):
    from masked_stellar_autoencoder.data import gaia_dr4 as G4

    ids_path = out / "label_ids.npy"
    if not ids_path.exists():
        r = pd.read_parquet(out / "records_selected.parquet", columns=["source_id"])
        np.save(ids_path, np.unique(r["source_id"].to_numpy("i8")))
    parts = G4.read_partition_info(a.dr4_root)
    nbhd_parts = G4.read_partition_info(a.dr4_nbhd)
    if a.max_partitions:
        parts = parts[: a.max_partitions]
    work = out / "dr4_parts"
    work.mkdir(exist_ok=True)
    log(f"dr4: {len(parts)} DR4 partitions, {len(nbhd_parts)} neighbourhood partitions")
    jobs = [
        (k, p, a.dr4_root, a.dr4_nbhd, nbhd_parts, str(ids_path), str(work))
        for k, p in parts
    ]
    n = 0
    with ProcessPoolExecutor(a.workers) as ex:
        for i, (_p, k) in enumerate(ex.map(_dr4_partition, jobs)):
            n += k
            if i % 100 == 0:
                log(f"  {i + 1}/{len(jobs)} partitions, {n} candidate DR4 sources")
    d4 = pd.concat(
        [pd.read_parquet(f) for f in sorted(work.glob("dr4_*.parquet"))],
        ignore_index=True,
    )
    nb = pd.concat(
        [pd.read_parquet(f) for f in sorted(work.glob("nbhd_*.parquet"))],
        ignore_index=True,
    )
    ids = np.load(ids_path)
    keys, info = G4.resolve_dr3_keys(nb)
    keys = keys[np.isin(keys["dr3_source_id"].to_numpy("i8"), ids)]
    d4 = keys.merge(d4.drop_duplicates("source_id"), on="source_id", how="inner")
    d4.to_parquet(out / "dr4_labelled.parquet", index=False)
    info.update({
        "labelled_dr3_ids": int(len(ids)), "keyed": int(len(d4)),
        "near_edge": int(d4["near_edge"].sum()), "capped_neighbours": int(d4["n_capped"].sum()),
        "with_neighbour_8arcsec": int((d4["n_nb8"] > 0).sum()),
    })  # fmt: skip
    (out / "dr4_info.json").write_text(json.dumps(info, indent=1) + "\n")
    log(f"dr4: {info}")


# ---------------------------------------------------------------------------
# photometry
# ---------------------------------------------------------------------------


def _reader():
    from masked_stellar_autoencoder.v11.schema import ContractReader, load_registry

    reg = load_registry()
    return reg, ContractReader(reg, "gaia_keyed_v1a", bands=BANDS)


def _phot_partition(args):
    path, ids_path, out_dir = args
    import pyarrow.parquet as pq

    reg, rd = _reader()
    ids = np.load(ids_path)
    pf = pq.ParquetFile(path)
    have = set(pf.schema_arrow.names)
    cols = sorted(set(rd.columns(have)) | {"source_id", "sfd_ebv", "_healpix_29"})
    t = pf.read(columns=cols)
    sid = t.column("source_id").to_numpy()
    pos = np.searchsorted(ids, sid)
    hit = (pos < len(ids)) & (ids[np.minimum(pos, len(ids) - 1)] == sid)
    if not hit.any():
        return path, 0
    t = t.filter(hit)
    arr = rd.read(t)
    bi = [reg.index(b) for b in BANDS]
    df = pd.DataFrame({"source_id": t.column("source_id").to_numpy(),
                       "sfd_ebv": t.column("sfd_ebv").to_numpy(zero_copy_only=False),
                       "hpx29": t.column("_healpix_29").to_numpy()})  # fmt: skip
    for b, i in zip(BANDS, bi, strict=True):
        df[f"m_{b}"] = arr.values[:, i]
        df[f"e_{b}"] = arr.errors[:, i]
    name = Path(path).with_suffix("").name
    norder = Path(path).parent.parent.name
    df.to_parquet(Path(out_dir) / f"{norder}_{name}.parquet", index=False)
    return path, len(df)


def stage_photometry(a, out: Path):
    r = pd.read_parquet(out / "records_selected.parquet", columns=["source_id"])
    ids = np.unique(r["source_id"].to_numpy("i8"))
    ids_path = out / "label_ids.npy"
    np.save(ids_path, ids)
    files = sorted(Path(a.phot_root).glob("Norder=*/Dir=*/Npix=*.parquet"))
    if a.max_partitions:
        files = files[: a.max_partitions]
    work = out / "photometry_parts"
    work.mkdir(exist_ok=True)
    log(f"photometry: {len(files)} partitions, {len(ids)} labelled ids")
    jobs = [(str(f), str(ids_path), str(work)) for f in files]
    n = 0
    with ProcessPoolExecutor(a.workers) as ex:
        for i, (_p, k) in enumerate(ex.map(_phot_partition, jobs)):
            n += k
            if i % 100 == 0:
                log(f"  {i + 1}/{len(jobs)} partitions, {n} rows")
    parts = sorted(work.glob("*.parquet"))
    df = pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True)
    df = df.drop_duplicates("source_id")
    df.to_parquet(out / "photometry_labelled.parquet", index=False)
    log(f"photometry: {len(df)} labelled stars with photometry")


# ---------------------------------------------------------------------------
# fit and estimate
# ---------------------------------------------------------------------------


def healpix_map_values(hpx29: np.ndarray, path, frame: str | None = None) -> np.ndarray:
    """Values of a full-sky HEALPix map at stars given by their HATS
    ``_healpix_29`` (NESTED order-29 index in ICRS; the cell is ~0.4 mas, so
    its centre is the position).

    The map's pixel order (RING/NESTED) and frame come from its header
    (``COORDSYS``: G Galactic, C equatorial); ``frame`` overrides a missing
    COORDSYS. Dust maps (SFD, CSFD) are Galactic and the CSFD release has no
    COORDSYS, hence the default ``"G"``. Nearest map pixel, no interpolation.
    """
    import healpy as hp
    from astropy.io import fits

    with fits.open(path) as h:
        hdr = h[1].header
        nested = str(hdr.get("ORDERING", "RING")).upper().startswith("NEST")
        cs = str(hdr.get("COORDSYS", frame or "G")).strip().upper()[:1]
    if cs not in ("G", "C"):
        raise ValueError(f"{path}: unsupported COORDSYS {cs!r}")
    m = hp.read_map(path, nest=nested, dtype=np.float64)
    nside = hp.npix2nside(len(m))
    hpx29 = np.asarray(hpx29, "i8")
    out = np.empty(len(hpx29))
    rot = hp.Rotator(coord=["C", "G"]) if cs == "G" else None
    for lo in range(0, len(hpx29), 5_000_000):
        theta, phi = hp.pix2ang(2**29, hpx29[lo : lo + 5_000_000], nest=True)
        if rot is not None:
            theta, phi = rot(theta, phi)
        out[lo : lo + len(theta)] = m[hp.ang2pix(nside, theta, phi, nest=nested)]
    out[~np.isfinite(out) | (out == hp.UNSEEN)] = np.nan
    return out


def attach_maps(ph: pd.DataFrame, a) -> dict:
    """Add ``map_ebv`` (the calibration and instrument map) and, with CSFD,
    ``csfd_ebv`` and its mask bits; returns provenance."""
    info = {"map": a.map}
    if a.map == "sfd":
        ph["map_ebv"] = ph["sfd_ebv"].astype("f8")
        info["path"] = "photometry_v1a sfd_ebv (SFD98, dustmaps-equivalent)"
        return info
    d = Path(a.csfd_dir)
    ph["csfd_ebv"] = healpix_map_values(ph["hpx29"].to_numpy(), d / "csfd_ebv.fits")
    ph["map_ebv"] = ph["csfd_ebv"]
    info["path"] = str(d / "csfd_ebv.fits")
    if (d / "mask.fits").exists():
        ph["csfd_mask"] = np.nan_to_num(
            healpix_map_values(ph["hpx29"].to_numpy(), d / "mask.fits")
        ).astype("i4")
    if (d / "sfd_ebv.fits").exists():
        # consistency: the HEALPix SFD of the CSFD release against our SFD column
        s_hp = healpix_map_values(ph["hpx29"].to_numpy(), d / "sfd_ebv.fits")
        diff = s_hp - ph["sfd_ebv"].to_numpy("f8")
        ok = np.isfinite(diff)
        info["sfd_healpix_minus_column"] = {
            "median": float(np.median(diff[ok])), "nmad": _nmad(diff[ok]),
            "median_ratio": float(np.median(s_hp[ok] / np.maximum(ph["sfd_ebv"].to_numpy("f8")[ok], 1e-4))),
            "corr": float(np.corrcoef(s_hp[ok], ph["sfd_ebv"].to_numpy("f8")[ok])[0, 1]),
        }  # fmt: skip
    return info


def _roles(source_id, freeze):
    from masked_stellar_autoencoder.data.msa_split import MsaSplit

    return MsaSplit.from_freeze(freeze).partition(source_id)


BLEND_COLS = ("f_1", "f_3", "f_8")


def attach_dr4(ph: pd.DataFrame, out: Path) -> tuple[pd.DataFrame, dict]:
    """Replace the DR3 Gaia bands by DR4's (stars without a DR4 key are dropped)
    and add the DR4 source_id, key route and neighbour features."""
    d4 = pd.read_parquet(out / "dr4_labelled.parquet")
    n0 = len(ph)
    ph = ph.merge(d4.rename(columns={"source_id": "dr4_source_id"}),
                  left_on="source_id", right_on="dr3_source_id", how="inner")  # fmt: skip
    for b, k in GAIA_DR4_BANDS.items():
        m = ph[f"phot_{k}_mean_mag"].to_numpy("f8")
        foe = ph[f"phot_{k}_mean_flux_over_error"].to_numpy("f8")
        with np.errstate(invalid="ignore", divide="ignore"):
            e = 1.0857 / foe
        bad = ~np.isfinite(m) | ~np.isfinite(e) | (e <= 0) | (e > 0.5)
        ph[f"m_{b}"] = np.where(bad, np.nan, m).astype("f4")
        ph[f"e_{b}"] = np.where(bad, np.nan, e).astype("f4")
    info = {"stars_v1a": n0, "stars_with_dr4_key": int(len(ph)),
            "key_routes": ph["key_route"].value_counts().to_dict()}  # fmt: skip
    return ph, info


def load_joined(out: Path, gaia: str = "dr4"):
    ph = pd.read_parquet(out / "photometry_labelled.parquet")
    rec = pd.read_parquet(out / "records_selected.parquet")
    dr4_info = None
    if gaia == "dr4":
        ph, dr4_info = attach_dr4(ph, out)
        log(f"dr4 join: {dr4_info}")
    ph = ph.sort_values("source_id", kind="stable").reset_index(drop=True)
    pos = np.searchsorted(ph["source_id"].to_numpy(), rec["source_id"].to_numpy())
    pos = np.minimum(pos, len(ph) - 1)
    hit = ph["source_id"].to_numpy()[pos] == rec["source_id"].to_numpy()
    rec = rec[hit].reset_index(drop=True)
    rec["star"] = pos[hit]
    mags = ph[[f"m_{b}" for b in BANDS]].to_numpy("f4")
    errs = ph[[f"e_{b}" for b in BANDS]].to_numpy("f4")
    blend = ph[list(BLEND_COLS)].to_numpy("f8") if gaia == "dr4" else None
    return ph, rec, mags, errs, blend, dr4_info


def stage_fit(a, out: Path):
    ph, rec, mags, errs, blend, dr4_info = load_joined(out, a.gaia)
    log(f"fit: {len(rec)} records of {rec['star'].nunique()} stars with photometry")
    sv = rec["survey"].astype("category")
    surveys = sorted(str(c) for c in sv.cat.categories)
    groups = ["_pooled", *surveys]
    code_to_group = np.array([surveys.index(str(c)) + 1 for c in sv.cat.categories])
    gidx = code_to_group[sv.cat.codes.to_numpy()]
    role = _roles(ph["source_id"].to_numpy("i8"), a.split_freeze)
    map_info = attach_maps(ph, a)
    log(f"map: {map_info}")
    ph["role"] = role
    star = rec["star"].to_numpy("i8")
    fit = role[star] == 0
    rng = np.random.default_rng(a.seed)
    if fit.sum() > a.max_fit_records:
        idx = np.flatnonzero(fit)
        fit = np.zeros(len(rec), bool)
        fit[rng.choice(idx, a.max_fit_records, replace=False)] = True
    sub = np.flatnonzero(fit)
    e_lab = rec[["e_teff", "e_logg", "e_fe_h"]].to_numpy("f8")
    cfg = R.SedReddeningConfig(max_map_ebv=a.max_map_ebv, degree=a.degree,
                               noise_max_stars=a.noise_max_stars, seed=a.seed)  # fmt: skip
    model, diag = R.fit_model(
        mags[star[sub]], errs[star[sub]], BANDS, REF,
        rec["teff"].to_numpy("f8")[sub], rec["logg"].to_numpy("f8")[sub],
        rec["fe_h"].to_numpy("f8")[sub], e_lab[sub], gidx[sub], groups,
        ph["map_ebv"].to_numpy("f8")[star[sub]], np.ones(len(sub), bool),
        config=cfg, blend=None if blend is None else blend[star[sub]], log=log,
    )  # fmt: skip
    np.savez(out / "model.npz", **model.to_dict())
    log("estimate: all labelled stars")
    est = R.estimate(
        model, mags, errs, rec["teff"].to_numpy("f8"), rec["logg"].to_numpy("f8"),
        rec["fe_h"].to_numpy("f8"), e_lab, gidx, star, len(ph), blend=blend,
    )  # fmt: skip
    std_resid = est.pop("std_resid")
    if a.gaia == "dr4":
        res = pd.DataFrame({"source_id": ph["dr4_source_id"].to_numpy("i8"),
                            "dr3_source_id": ph["source_id"].to_numpy("i8"),
                            "key_route": ph["key_route"].to_numpy()})  # fmt: skip
        for c in (*BLEND_COLS, "n_nb8", "sep_nn", "dg_nn", "near_edge", "blended"):
            res[c] = ph[c].to_numpy()
    else:
        res = pd.DataFrame({"source_id": ph["source_id"].to_numpy("i8")})
    for k, v in est.items():
        res[k] = v.astype("f4") if v.dtype.kind == "f" else v
    res["sfd_ebv"] = ph["sfd_ebv"].to_numpy("f4")
    res["map_ebv"] = ph["map_ebv"].to_numpy("f4")
    for c in ("csfd_ebv", "csfd_mask"):
        if c in ph:
            res[c] = ph[c].to_numpy()
    res["role"] = role.astype("i1")
    res["phot_g_mean_mag"] = ph[f"m_{REF}"].to_numpy("f4")
    tw = np.bincount(star, weights=rec["teff"].to_numpy("f8"), minlength=len(ph))
    nr = np.bincount(star, minlength=len(ph))
    with np.errstate(invalid="ignore", divide="ignore"):
        res["teff_mean"] = (tw / nr).astype("f4")
    first = rec.drop_duplicates("star")
    res["survey_first"] = ""
    res.loc[first["star"].to_numpy(), "survey_first"] = first["survey"].to_numpy()
    res.to_parquet(out / "ebv_labels.parquet", index=False)
    cr = colour_residuals(
        res, std_resid, model.colour_names, a.max_map_ebv, mags[:, model.colour_band]
    )
    (out / "colour_residuals.json").write_text(json.dumps(cr, indent=1) + "\n")
    diag["map"] = map_info
    diag["gaia"] = a.gaia
    if dr4_info is not None:
        diag["dr4_join"] = dr4_info
    if model.noise.blend_b is not None:
        diag["blend_b"] = {c: np.round(model.noise.blend_b[j], 4).tolist()
                           for j, c in enumerate(model.colour_names)}  # fmt: skip
    if model.noise.sig_slope is not None:
        diag["label_noise_slope"] = {g: np.round(model.noise.sig_slope[i], 3).tolist()
                                     for i, g in enumerate(groups)}  # fmt: skip
    rc = res["rejected_colour"].to_numpy()
    diag["rejected_colour_counts"] = {
        model.colour_names[j]: int((rc == j).sum())
        for j in range(len(model.colour_names))
    }
    if model.mag_terms is not None:
        diag["magnitude_terms"] = {
            "knots": model.mag_terms.knots.tolist(),
            **{c: np.round(model.mag_terms.values[j], 4).tolist()
               for j, c in enumerate(model.colour_names)},
        }  # fmt: skip
    diag["groups"] = groups
    diag["colours"] = model.colour_names
    diag["n_stars"] = int(len(res))
    diag["n_labelled"] = int(np.isfinite(res["ebv"]).sum())
    diag["kappa"] = dict(
        zip(BANDS, np.round(model.noise.kappa, 3).tolist(), strict=True)
    )
    diag["label_noise"] = {
        g: {"lambda": np.round(model.noise.lam[i], 3).tolist(),
            "sigma": np.round(model.noise.sig[i], 4).tolist()}
        for i, g in enumerate(groups)
    }  # fmt: skip
    diag["groups_with_own_model"] = [
        g for i, g in enumerate(groups) if np.isfinite(model.intrinsic.coef[i]).any()
    ]
    (out / "fit_diagnostics.json").write_text(json.dumps(diag, indent=1) + "\n")
    log(f"fit: {diag['n_labelled']} of {diag['n_stars']} stars labelled")


MAG_EDGES = (-np.inf, 12, 13, 14, 15, 16, 17, 18, 19, 20, np.inf)


def colour_residuals(
    res: pd.DataFrame, std_resid, names, max_map: float, band_mags=None
) -> dict:
    """Median and NMAD of each colour's standardised residual (r - k E)/sqrt(C_jj)
    on held-out stars, overall and by G: a band with a bias or under-quoted
    errors in some magnitude range stands out (calibrated: median 0, NMAD <= 1,
    below 1 where other colours carry the same error)."""
    held = (res["role"].to_numpy() != 0) & np.isfinite(res["ebv"].to_numpy())
    g = res["phot_g_mean_mag"].to_numpy()
    out = {}
    for name, sel in (
        ("held_out", held),
        ("held_out_low_dust", held & (res["map_ebv"].to_numpy() < max_map)),
    ):
        t = {}
        for j, c in enumerate(names):
            x = std_resid[sel, j]
            ok = np.isfinite(x)
            if ok.sum() < 50:
                continue
            row = {
                "n": int(ok.sum()),
                "median": round(float(np.median(x[ok])), 3),
                "nmad": round(_nmad(x[ok]), 3),
            }
            by = {}
            for lo, hi in zip(G_EDGES[:-1], G_EDGES[1:], strict=True):
                m = ok & (g[sel] >= lo) & (g[sel] < hi)
                if m.sum() >= 30:
                    by[f"{lo:g}-{hi:g}"] = [
                        round(float(np.median(x[m])), 2),
                        round(_nmad(x[m]), 2),
                        int(m.sum()),
                    ]
            row["by_G"] = by
            if band_mags is not None:
                bm = np.asarray(band_mags[sel, j], "f8")
                by_m = {}
                for lo, hi in zip(MAG_EDGES[:-1], MAG_EDGES[1:], strict=True):
                    m = ok & (bm >= lo) & (bm < hi)
                    if m.sum() >= 30:
                        by_m[f"{lo:g}-{hi:g}"] = [
                            round(float(np.median(x[m])), 2),
                            round(_nmad(x[m]), 2),
                            int(m.sum()),
                        ]
                row["by_band_mag"] = by_m
            t[c] = row
        out[name] = t
    return out


# ---------------------------------------------------------------------------
# QA
# ---------------------------------------------------------------------------

G_EDGES = (-np.inf, 13.5, 15, 16, 17, 18, np.inf)
TEFF_EDGES = (0, 4000, 4500, 5000, 5500, 6000, 6500, 7500, np.inf)
MAP_EDGES = (0.0, 0.02, 0.05, 0.1, 0.3, 1.0, 5.0)
F_EDGES = (0.0, 1e-4, 0.01, 0.1, 1.0, np.inf)  # neighbour contamination f_3


def _nmad(x):
    x = np.asarray(x, "f8")
    x = x[np.isfinite(x)]
    return (
        float(1.4826 * np.median(np.abs(x - np.median(x)))) if len(x) else float("nan")
    )


def _pull_stats(pull):
    pull = pull[np.isfinite(pull)]
    if not len(pull):
        return {"n": 0}
    return {"n": int(len(pull)), "median": round(float(np.median(pull)), 3),
            "nmad": round(_nmad(pull), 3),
            "within_1": round(float(np.mean(np.abs(pull) < 1)), 3)}  # fmt: skip


def _binned(df, col, edges, fn):
    out = {}
    for lo, hi in zip(edges[:-1], edges[1:], strict=True):
        m = (df[col] >= lo) & (df[col] < hi)
        if m.sum():
            out[f"{lo:g}-{hi:g}"] = fn(df[m])
    return out


def qa_tables(e: pd.DataFrame, max_map: float = 0.02, mcol: str = "map_ebv") -> dict:
    """Checks that need no other input. Held out = not FIT."""
    q: dict = {}
    ok = np.isfinite(e["ebv"]) & np.isfinite(e["e_ebv"])
    held = e[ok & (e["role"] != 0)]
    low = held[held[mcol] < max_map]
    # At low map E(B-V) the star is behind (nearly) all the dust: E ~ map.
    pull = lambda d: _pull_stats(((d["ebv"] - d[mcol]) / d["e_ebv"]).to_numpy())  # noqa: E731
    q["low_dust_pull_vs_map"] = {
        "all": pull(low),
        "by_G": _binned(low, "phot_g_mean_mag", G_EDGES, pull),
        "by_teff": _binned(low, "teff_mean", TEFF_EDGES, pull),
        "by_survey": {
            s: pull(d) for s, d in low.groupby("survey_first") if len(d) >= 200
        },
        "note": "map error not included: an NMAD a little above 1 is expected",
    }
    q["low_dust_residual"] = {
        "median": round(float(np.median(low["ebv"] - low[mcol])), 4),
        "nmad": round(_nmad(low["ebv"] - low[mcol]), 4),
        "median_sigma": round(float(np.median(low["e_ebv"])), 4),
        "median_sigma_bprp": round(float(np.nanmedian(low["e_ebv_bprp"])), 4),
        "nmad_bprp": round(_nmad(low["ebv_bprp"] - low[mcol]), 4),
    }
    dof = held["dof"].clip(lower=1)
    from scipy.stats import chi2 as chi2_dist

    p = chi2_dist.sf(held["chi2"], dof)
    q["chi2"] = {
        "median_chi2_per_dof": round(float(np.median(held["chi2"] / dof)), 3),
        "frac_p_below_1e-3": round(float(np.mean(p < 1e-3)), 4),
        "frac_rejected_colour": round(float(np.mean(held["flags"] & R.FLAG_REJECTED > 0)), 4),
        "by_n_colours": {
            int(k): round(float(np.median(d["chi2"] / d["dof"].clip(lower=1))), 3)
            for k, d in held.groupby("n_colours") if len(d) >= 100
        },
    }  # fmt: skip
    ratio = lambda d: round(float(np.median(d["ebv"] / d[mcol])), 3)  # noqa: E731
    q["ratio_to_map"] = _binned(held[held[mcol] > 0], mcol, MAP_EDGES, ratio)
    above = held["ebv"] - held[mcol] > 3 * held["e_ebv"]
    q["frac_above_map_3sigma"] = round(float(above.mean()), 4)
    if "f_3" in held:
        q["low_dust_pull_by_f3"] = _binned(low, "f_3", F_EDGES, pull)
        q["held_out_chi2_by_f3"] = _binned(
            held, "f_3", F_EDGES,
            lambda d: round(float(np.median(d["chi2"] / d["dof"].clip(lower=1))), 3),
        )  # fmt: skip
        q["low_dust_pull_near_edge"] = {
            "near": pull(low[low["near_edge"].astype(bool)]),
            "inside": pull(low[~low["near_edge"].astype(bool)]),
        }
    q["sigma_by_G"] = _binned(held, "phot_g_mean_mag", G_EDGES,
                              lambda d: round(float(np.median(d["e_ebv"])), 4))  # fmt: skip
    q["n"] = {"stars": int(len(e)), "labelled": int(ok.sum()), "held_out": int(len(held)),
              "held_out_low_dust": int(len(low))}  # fmt: skip
    return q


SEP_EDGES = (0.0, 2.0, 4.0, 8.0, 16.0, 32.0, np.inf)  # arcsec
DG_EDGES = (0.0, 1.0, 2.0, 3.0, 5.0, np.inf)


def qa_pairs(
    e: pd.DataFrame, pair1, pair2, pair_r=None, r_max=0.1, sep_arcsec=None, dg=None
) -> dict:
    """Wide binaries share E(B-V): z = dE / sqrt(s1^2 + s2^2) should be N(0, 1).
    Also by angular separation (blending in ground-based and WISE photometry grows
    as pairs get closer) and by the magnitude difference of the two stars."""
    key = (
        "dr3_source_id" if "dr3_source_id" in e else "source_id"
    )  # El-Badry ids are DR3
    idx = pd.Series(np.arange(len(e)), index=e[key].to_numpy())
    keep = (
        np.ones(len(pair1), bool)
        if pair_r is None
        else (np.nan_to_num(pair_r, nan=1) < r_max)
    )
    i1 = idx.reindex(pair1[keep]).to_numpy()
    i2 = idx.reindex(pair2[keep]).to_numpy()
    both = np.isfinite(i1) & np.isfinite(i2)
    i1, i2 = i1[both].astype(int), i2[both].astype(int)
    sep = None if sep_arcsec is None else np.asarray(sep_arcsec, "f8")[keep][both]
    dgv = None if dg is None else np.abs(np.asarray(dg, "f8"))[keep][both]
    E, s = e["ebv"].to_numpy("f8"), e["e_ebv"].to_numpy("f8")
    d = E[i1] - E[i2]
    z = d / np.hypot(s[i1], s[i2])
    good = np.isfinite(z)
    out = {"pairs": int(good.sum()), "median_dE": round(float(np.median(d[good])), 4) if good.any() else None,
           "z": _pull_stats(z)}  # fmt: skip
    zb = None
    if "ebv_bprp" in e:
        Eb, sb = e["ebv_bprp"].to_numpy("f8"), e["e_ebv_bprp"].to_numpy("f8")
        zb = (Eb[i1] - Eb[i2]) / np.hypot(sb[i1], sb[i2])
        out["z_bprp_only"] = _pull_stats(zb)
    for key, v, edges in (("by_sep_arcsec", sep, SEP_EDGES), ("by_dG", dgv, DG_EDGES)):
        if v is None:
            continue
        tab = {}
        for lo, hi in zip(edges[:-1], edges[1:], strict=True):
            m = (v >= lo) & (v < hi)
            if m.sum() >= 30:
                row = {"z": _pull_stats(z[m])}
                if zb is not None:
                    row["z_bprp_only"] = _pull_stats(zb[m])
                tab[f"{lo:g}-{hi:g}"] = row
        out[key] = tab
    return out


def qa_compare(e: pd.DataFrame, path) -> dict:
    v = np.load(path)
    other = pd.DataFrame({"source_id": v["source_id"], "ebv_old": v["ebv_star"],
                          "e_old": v["e_ebv_star"]})  # fmt: skip
    m = e.merge(other, on="source_id", how="inner")
    ok = np.isfinite(m["ebv"]) & np.isfinite(m["ebv_old"])
    m = m[ok]
    d = m["ebv"] - m["ebv_old"]
    return {"n": int(len(m)), "median_diff": round(float(np.median(d)), 4),
            "nmad_diff": round(_nmad(d), 4),
            "median_sigma_new": round(float(np.median(m["e_ebv"])), 4),
            "median_sigma_old": round(float(np.median(m["e_old"])), 4),
            "diff_by_map": _binned(m.assign(_d=d), "map_ebv", MAP_EDGES,
                                   lambda x: round(float(np.median(x["_d"])), 4))}  # fmt: skip


def stage_qa(a, out: Path):
    e = pd.read_parquet(out / "ebv_labels.parquet")
    q = {"tables": qa_tables(e, a.max_map_ebv)}
    if "csfd_ebv" in e:
        # the same checks against the original SFD, for comparison
        q["tables_vs_sfd"] = qa_tables(e, a.max_map_ebv, "sfd_ebv")
    cdir = a.conatal_dir
    if a.conatal_tar and not cdir:
        import tarfile

        dest = out / "conatal"
        dest.mkdir(exist_ok=True)
        with tarfile.open(a.conatal_tar) as tf:
            tf.extractall(dest, filter="data")
        hits = sorted(dest.rglob("elbadry.tsv"))
        cdir = str(hits[0].parent) if hits else None
    if cdir:
        from masked_stellar_autoencoder.qa.conatal import (
            read_vizier_tsv,
            targets_from_vizier,
        )

        t = targets_from_vizier(cdir)
        # the same rows targets_from_vizier keeps, for separation and dG
        b = read_vizier_tsv(f"{cdir}/elbadry.tsv")
        b = b[
            (b.Source1 != "") & ~b.Source1.str.startswith("-") & (b.BinType == "MSMS")
        ]
        num = lambda c: pd.to_numeric(b.get(c), errors="coerce").to_numpy("f8")  # noqa: E731
        sep = num("sepAU") * num("Plx1") / 1000.0  # arcsec
        dg = num("Gmag2") - num("Gmag1")
        q["wide_binaries"] = qa_pairs(
            e, t["pair1"], t["pair2"], t["pair_r"], sep_arcsec=sep, dg=dg
        )
    if a.compare:
        q["compare_v6"] = qa_compare(e, a.compare)
    (out / "qa.json").write_text(json.dumps(q, indent=1) + "\n")
    (out / "report.md").write_text(report(q, out))
    log("qa written")


def report(q: dict, out: Path) -> str:
    t = q["tables"]
    lines = ["# E(B-V) labels v7: QA", "",
             f"Stars {t['n']['stars']}, labelled {t['n']['labelled']}, held out (not FIT) {t['n']['held_out']}.", "",
             f"Map: {json.loads((out / 'fit_diagnostics.json').read_text()).get('map', {}).get('map', '?') if (out / 'fit_diagnostics.json').exists() else '?'}.", "",
             "## Low-dust held-out stars (map < 0.02): pull (E - map) / sigma", "",
             "| set | n | median | NMAD | \\|pull\\| < 1 |", "|---|--:|--:|--:|--:|"]  # fmt: skip

    def row(name, s):
        if s.get("n"):
            lines.append(
                f"| {name} | {s['n']} | {s['median']} | {s['nmad']} | {s['within_1']} |"
            )

    lp = t["low_dust_pull_vs_map"]
    row("all", lp["all"])
    for k, s in lp["by_G"].items():
        row(f"G {k}", s)
    for k, s in lp["by_teff"].items():
        row(f"Teff {k}", s)
    for k, s in lp["by_survey"].items():
        row(k, s)
    r = t["low_dust_residual"]
    lines += ["", f"Residual E - map: median {r['median']}, NMAD {r['nmad']}; median sigma {r['median_sigma']} "
              f"(BP-RP alone: NMAD {r['nmad_bprp']}, sigma {r['median_sigma_bprp']}).", "",
              "## chi^2 of the colour fit (held out)", "", f"```\n{json.dumps(t['chi2'], indent=1)}\n```", "",
              "## E / map by map bin (held out)", "", f"```\n{json.dumps(t['ratio_to_map'], indent=1)}\n```",
              f"Fraction above the map by > 3 sigma: {t['frac_above_map_3sigma']}.", "",
              "## Median sigma by G", "", f"```\n{json.dumps(t['sigma_by_G'], indent=1)}\n```"]  # fmt: skip
    if "tables_vs_sfd" in q:
        v = q["tables_vs_sfd"]
        r2 = v["low_dust_residual"]
        lines += ["", "## The same against the original SFD", "",
                  f"Low-dust pull (SFD < 0.02): `{json.dumps(v['low_dust_pull_vs_map']['all'])}`; "
                  f"residual E - SFD median {r2['median']}, NMAD {r2['nmad']}.", "",
                  f"E / SFD by SFD bin: `{json.dumps(v['ratio_to_map'])}`; above SFD by > 3 sigma: "
                  f"{v['frac_above_map_3sigma']}."]  # fmt: skip
    if "wide_binaries" in q:
        lines += ["", "## Wide binaries (El-Badry+2021 MSMS, R < 0.1): z = dE / sqrt(s1^2 + s2^2)", "",
                  f"```\n{json.dumps(q['wide_binaries'], indent=1)}\n```"]  # fmt: skip
    cr = out / "colour_residuals.json"
    if cr.exists():
        c = json.loads(cr.read_text()).get("held_out_low_dust", {})
        lines += ["", "## Standardised colour residuals, held-out low-dust stars (median / NMAD by G)", "",
                  "| colour | n | median | NMAD | by G: median, NMAD, n |", "|---|--:|--:|--:|---|"]  # fmt: skip
        for name, r in c.items():
            byg = "; ".join(
                f"{k}: {v[0]}, {v[1]}, {v[2]}" for k, v in r["by_G"].items()
            )
            lines.append(f"| {name} | {r['n']} | {r['median']} | {r['nmad']} | {byg} |")
    if "compare_v6" in q:
        lines += ["", "## Against the v6 labels (BP-RP only)", "",
                  f"```\n{json.dumps(q['compare_v6'], indent=1)}\n```"]  # fmt: skip
    fd = out / "fit_diagnostics.json"
    if fd.exists():
        d = json.loads(fd.read_text())
        lines += ["", "## Fitted model", "", f"Colours: {', '.join(d['colours'])}", "",
                  f"Photometric error scales kappa: `{json.dumps(d['kappa'])}`", "",
                  f"Groups with their own intrinsic-colour model: {', '.join(d['groups_with_own_model'])}", "",
                  "Reddening ratios rho_j = E(c_j)/E(BP-RP) at x = 1 (last iteration): "
                  f"`{np.round(d['iterations'][-1]['rho_a'], 3).tolist()}`"]  # fmt: skip
    return "\n".join(lines) + "\n"


def main(argv=None):
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--records", help="master records/ directory")
    p.add_argument("--phot-root", help="photometry_v1a dataset/ directory")
    p.add_argument(
        "--split-freeze", default="/arc/projects/astroai/msa/runs/msa_split_v1"
    )
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--stages", default=",".join(STAGES))
    p.add_argument("--workers", type=int, default=8)
    p.add_argument(
        "--max-partitions", type=int, default=0, help="debug: first N partitions"
    )
    p.add_argument("--max-map-ebv", type=float, default=0.02)
    p.add_argument(
        "--gaia",
        choices=["dr3", "dr4"],
        default="dr4",
        help="Gaia photometry and keys: dr4 (v7.2) needs the dr4 stage",
    )
    p.add_argument("--dr4-root", default="/arc/projects/hats/gaia/dr4")
    p.add_argument(
        "--dr4-nbhd", default="/arc/projects/hats/gaia/dr4_dr3_neighbourhood"
    )
    p.add_argument(
        "--map",
        choices=["sfd", "csfd"],
        default="csfd",
        help="line-of-sight map for calibration stars and the vector instrument",
    )
    p.add_argument(
        "--csfd-dir",
        default="/arc/projects/astroai/msa/catalogues/csfd",
        help="CSFD release (Chiang 2023): csfd_ebv.fits, mask.fits, sfd_ebv.fits",
    )
    p.add_argument("--degree", type=int, default=4)
    p.add_argument("--max-fit-records", type=int, default=6_000_000)
    p.add_argument("--noise-max-stars", type=int, default=200_000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--conatal-dir", help="directory with elbadry.tsv and hr23_members.tsv"
    )
    p.add_argument(
        "--conatal-tar", help="tar.gz of those VizieR dumps (extracted into --out)"
    )
    p.add_argument("--compare", help="v6 labels npz (source_id, ebv_star, e_ebv_star)")
    a = p.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    stages = [s for s in a.stages.split(",") if s]
    bad = sorted(set(stages) - set(STAGES))
    if bad:
        raise SystemExit(f"unknown stages {bad}")
    for s in STAGES:
        if s in stages:
            log(f"stage {s}")
            globals()[f"stage_{s}"](a, a.out)


if __name__ == "__main__":
    main()
