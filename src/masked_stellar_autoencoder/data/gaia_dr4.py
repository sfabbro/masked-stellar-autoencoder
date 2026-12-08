"""Gaia DR4 helpers: DR3 keys through the DPAC neighbourhood table, neighbour
(blending) features, and HATS partition arithmetic.

DR3 keys (docs/programme/data.md section 3.8): DR4 inherits each object's DR3
``source_id`` through ``dr3_neighbourhood`` rows with ``probable_match`` (< 60 mas,
small |dG|). A DR3 source split into several DR4 sources keeps its labels on the
closest child (``key_route = "split_best"``; the other children are not keyed
here). A DR4 source with several probable DR3 matches (a merge) is ambiguous and
gets no key (``"merged"``, dropped by the caller). Unique pairs are ``"unique"``.

Neighbour features: for each query source, every DR4 source within ``radius``
arcsec, weighted by flux ratio w = 10^(-0.4 (G_nb - G)) and a Gaussian of the
separation at a few scales s_k:  f_k = sum w exp(-sep^2 / 2 s_k^2). They measure
how much light from neighbours can fall in a ground-based or WISE aperture at
that scale; the noise model fits how much each colour suffers per unit f_k.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

BLEND_SCALES = (1.0, 3.0, 8.0)  # arcsec
NB_RADIUS = 16.0  # arcsec
NB_MAX = 64  # neighbours considered per source (crowded fields are capped)
ARCSEC = np.pi / (180.0 * 3600.0)


def hpx_range(order: int, npix: int) -> tuple[int, int]:
    """[lo, hi) of order-29 NESTED indices inside HEALPix pixel (order, npix)."""
    shift = 2 * (29 - int(order))
    return int(npix) << shift, (int(npix) + 1) << shift


def overlapping(
    parts: list[tuple[int, int]], order: int, npix: int
) -> list[tuple[int, int]]:
    """Partitions (order2, npix2) of another HATS tree that overlap (order, npix)."""
    out = []
    for k2, p2 in parts:
        if k2 <= order:
            if npix >> (2 * (order - k2)) == p2:
                out.append((k2, p2))
        elif p2 >> (2 * (k2 - order)) == npix:
            out.append((k2, p2))
    return out


def partition_path(root, order: int, npix: int) -> str:
    return f"{root}/dataset/Norder={order}/Dir={(npix // 10000) * 10000}/Npix={npix}.parquet"


def read_partition_info(root) -> list[tuple[int, int]]:
    t = pd.read_csv(f"{root}/partition_info.csv")
    return list(zip(t["Norder"].astype(int), t["Npix"].astype(int), strict=True))


def _xyz(ra, dec) -> np.ndarray:
    ra = np.radians(np.asarray(ra, "f8"))
    dec = np.radians(np.asarray(dec, "f8"))
    c = np.cos(dec)
    return np.column_stack([c * np.cos(ra), c * np.sin(ra), np.sin(dec)])


def neighbour_features(
    ra, dec, gmag, query: np.ndarray, *, radius: float = NB_RADIUS,
    scales=BLEND_SCALES, k_max: int = NB_MAX,
) -> dict[str, np.ndarray]:  # fmt: skip
    """Features of the sources ``query`` (indices into ra/dec/gmag) from all
    sources given. Returns f_<s> per scale, ``n_nb8`` (neighbours within 8"),
    ``sep_nn`` and ``dg_nn`` (nearest neighbour, arcsec and G_nb - G) and
    ``n_capped`` (True where k_max neighbours were found inside ``radius``)."""
    from scipy.spatial import cKDTree

    xyz = _xyz(ra, dec)
    g = np.asarray(gmag, "f8")
    query = np.asarray(query, "i8")
    chord = 2 * np.sin(radius * ARCSEC / 2)
    tree = cKDTree(xyz)
    k = min(k_max + 1, len(xyz))
    dist, idx = tree.query(xyz[query], k=k, distance_upper_bound=chord)
    dist = np.atleast_2d(dist)
    idx = np.atleast_2d(idx)
    valid = np.isfinite(dist) & (idx < len(xyz)) & (idx != query[:, None])
    sep = 2 * np.arcsin(np.clip(np.where(valid, dist, 0) / 2, 0, 1)) / ARCSEC
    gi = np.where(valid, g[np.minimum(idx, len(xyz) - 1)], np.nan)
    dg = gi - g[query][:, None]
    w = np.where(valid & np.isfinite(dg), 10.0 ** (-0.4 * np.nan_to_num(dg)), 0.0)
    out = {}
    for s in scales:
        out[f"f_{s:g}"] = (w * np.exp(-(sep**2) / (2 * s * s))).sum(1)
    out["n_nb8"] = (valid & (sep < 8.0)).sum(1).astype("i2")
    sep_m = np.where(valid, sep, np.inf)
    j = np.argmin(sep_m, axis=1)
    rows = np.arange(len(query))
    has = np.isfinite(sep_m[rows, j])
    out["sep_nn"] = np.where(has, sep_m[rows, j], np.nan)
    out["dg_nn"] = np.where(has, dg[rows, j], np.nan)
    out["n_capped"] = valid.sum(1) >= k_max
    return out


def near_partition_edge(
    ra, dec, order: int, npix: int, radius: float = NB_RADIUS
) -> np.ndarray:
    """True where a disc of ``radius`` arcsec around the source leaves HEALPix pixel
    (order, npix) (tested at 8 points on the disc): its neighbours across the
    partition edge are missing from features computed within the partition."""
    import healpy as hp

    ra = np.asarray(ra, "f8")
    dec = np.asarray(dec, "f8")
    nside = 2 ** int(order)
    r = radius / 3600.0
    out = np.zeros(len(ra), bool)
    cosd = np.maximum(np.cos(np.radians(dec)), 1e-6)
    for ang in np.radians(np.arange(0, 360, 45)):
        dra = r * np.cos(ang) / cosd
        ddec = r * np.sin(ang)
        pix = hp.ang2pix(
            nside, ra + dra, np.clip(dec + ddec, -90, 90), nest=True, lonlat=True
        )
        out |= pix != npix
    return out


def resolve_dr3_keys(nb: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """One DR4 source per DR3 key from probable-match rows.

    ``nb`` columns: ``source_id`` (DR4), ``dr3_source_id``, ``angular_distance``.
    Returns (source_id, dr3_source_id, angular_distance, key_route) for unique and
    split-best keys, and counts of each route (merged DR4 sources dropped).
    """
    nb = nb.drop_duplicates(["source_id", "dr3_source_id"])
    n_dr3_per_dr4 = nb.groupby("source_id")["dr3_source_id"].transform("size")
    merged = n_dr3_per_dr4 > 1
    info = {"merged_dr4_sources": int(nb.loc[merged, "source_id"].nunique())}
    ok = nb[~merged]
    n_dr4_per_dr3 = ok.groupby("dr3_source_id")["source_id"].transform("size")
    best = ok.sort_values(
        ["dr3_source_id", "angular_distance", "source_id"]
    ).drop_duplicates("dr3_source_id")
    split = set(ok.loc[n_dr4_per_dr3 > 1, "dr3_source_id"].tolist())
    best = best.assign(
        key_route=np.where(best["dr3_source_id"].isin(split), "split_best", "unique")
    )
    info["split_dr3_sources"] = int(len(split))
    info["unique"] = int((best["key_route"] == "unique").sum())
    return best[
        ["source_id", "dr3_source_id", "angular_distance", "key_route"]
    ].reset_index(drop=True), info
