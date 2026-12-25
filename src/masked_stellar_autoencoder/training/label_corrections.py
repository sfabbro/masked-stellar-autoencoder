"""Per-catalogue label corrections fitted from star overlaps alone, no network.

A catalogue ``c`` reports label ``l`` of a star with parameters ``x`` = (Teff,
log g, [Fe/H]) as

    y = x_l + beta_cl . phi(x) + e,     var(e) = lambda_cl^2 sigma^2 + tau_cl^2,

with ``phi`` the ten terms 1, t, g, m, t^2, g^2, m^2, tg, tm, gm of the scaled
parameters, ``sigma`` the quoted error, and Student-t weights against outliers.
``x`` is a free value for every star, so nothing a network predicts can leak
into ``beta``.

What fixes the scale: the ``scale`` catalogues of each label have ``beta = 0``.
Everything else is measured against them, directly or through other catalogues.
A catalogue with no chain of shared stars to them is ``unlinked`` and gets no
correction.

Every term has a zero-mean prior of width ``PRIOR_SD``. A term that the shared stars
do not constrain stays near zero and keeps the prior's width in the covariance:
50,000 dwarfs do not buy a log g term, and the error of the correction says so.

Same data, one vote: catalogues of one ``dependency_group``, or rows with one
``independence_key``, analyse the same observation. For each star and label one
of them is drawn (``one_per_observation``): a scale catalogue first, then an
original analysis before a compilation, then at random.

Co-natal pairs (open-cluster members, wide binaries) share one [Fe/H] to
``PAIR_SD``. They are data like the overlaps, and constrain how a correction
changes from dwarfs to giants and from cool to warm stars.

Fit: Gauss-Newton on the joint least-squares objective of star values and
corrections. The star values are eliminated exactly (Schur complement), so the
corrections of all catalogues are solved together and errors on both axes do
not flatten the slopes. The inverse of the reduced matrix is their covariance.
The noise terms come from the differences between catalogues, which do not depend
on the star values; two catalogues' noise can only be told apart where a third
one overlaps.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve, cholesky, solve_triangular
from scipy.optimize import lsq_linear
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

LABELS = ("teff", "logg", "fe_h")
CENTRE = np.array([5000.0, 3.0, -0.5])
UNIT = np.array([1000.0, 1.0, 1.0])
TERMS = ("1", "t", "g", "m", "tt", "gg", "mm", "tg", "tm", "gm")
P = len(TERMS)
PRIOR_SD = np.array([0.3] + [0.2] * 3 + [0.1] * 6)  # scaled units, mean zero
METAL_POOR = -1.0
PAIR_SD = 0.05  # dex; [Fe/H] scatter and diffusion within a co-natal pair
NU = 5.0
LAMBDA2 = (0.04, 25.0)
TAU_MIN = 0.003
CLIP = 2.0
CLIPPED = 0.9205  # mean of min(z^2, CLIP^2) for a normal z
SEED = 20261225


def scaled(x):
    return (np.asarray(x, float) - CENTRE) / UNIT


def basis(x) -> np.ndarray:
    """``phi(x)`` for scaled ``x`` (n, 3): (n, 10)."""
    t, g, m = np.moveaxis(np.asarray(x, float), -1, 0)
    return np.stack(
        [np.ones_like(t), t, g, m, t * t, g * g, m * m, t * g, t * m, g * m], -1
    )


def slopes(x) -> np.ndarray:
    """d phi / d x: (n, 10, 3)."""
    t, g, m = np.moveaxis(np.asarray(x, float), -1, 0)
    o, i = np.zeros_like(t), np.ones_like(t)
    return np.stack(
        [
            np.stack([o, i, o, o, 2 * t, o, o, g, m, o], -1),
            np.stack([o, o, i, o, o, 2 * g, o, t, o, m], -1),
            np.stack([o, o, o, i, o, o, 2 * m, o, t, g], -1),
        ],
        -1,
    )


# --------------------------------------------------------------------------- #
# From measurements to independent records
# --------------------------------------------------------------------------- #
def one_per_star(rows: pd.DataFrame) -> pd.DataFrame:
    """One row per star, catalogue and label: smallest quoted error, then highest
    S/N. A catalogue's ``m_h`` stands in for [Fe/H] only where it has no ``fe_h``."""
    has_fe = rows.loc[rows.label == "fe_h", "catalogue_id"].unique()
    rows = rows[(rows.label != "m_h") | ~rows.catalogue_id.isin(has_fe)]
    rows = rows.assign(label=rows.label.replace({"m_h": "fe_h"}))
    rows = rows[rows.label.isin(LABELS)]
    err = rows.value_err.where(rows.value_err > 0, np.inf)
    rows = rows.assign(_e=err, _s=-rows.snr.fillna(-np.inf))
    rows = rows.sort_values(
        ["star", "catalogue_id", "label", "_e", "_s"], kind="stable"
    )
    rows = rows.drop_duplicates(["star", "catalogue_id", "label"])
    return rows.drop(columns=["_e", "_s"]).reset_index(drop=True)


def observations(rows: pd.DataFrame, compilations=(), tol=(0.51, 0.0051, 0.0051)):
    """Which rows of a star rest on the same observation: an integer per row.

    Rows are joined when they share a dependency group or an independence key (null:
    none).
    A compilation's rows join another catalogue's when at least two labels repeat
    its values to rounding; a single one can agree by chance."""
    n = len(rows)
    star = rows.star.to_numpy()
    links = []
    for name in ("dependency_group", "independence_key"):
        key = rows[name]
        ok = key.notna().to_numpy()
        code = pd.factorize(key[ok])[0]
        node = pd.DataFrame({"s": star[ok], "k": code}).groupby(["s", "k"]).ngroup()
        links.append((np.flatnonzero(ok), node.to_numpy()))
    compiled = rows.catalogue_id.isin(list(compilations)).to_numpy()
    if compiled.any():
        near = np.flatnonzero(rows.star.isin(star[compiled]).to_numpy())
        lab = rows.label.map({x: i for i, x in enumerate(LABELS)}).to_numpy()
        cat = pd.factorize(rows.catalogue_id)[0]
        value = rows.value.to_numpy(float)
        key = pd.factorize(star[near])[0] * len(LABELS) + lab[near]
        a, b = (near[k] for k in _pairs(key))
        ok = compiled[a] | compiled[b]
        a, b = a[ok], b[ok]
        a, b = np.where(cat[a] < cat[b], a, b), np.where(cat[a] < cat[b], b, a)
        agree = np.abs(value[a] - value[b]) <= np.asarray(tol)[lab[a]]
        both = pd.DataFrame({"s": star[a], "a": cat[a], "b": cat[b], "agree": agree})
        copy = (both.groupby(["s", "a", "b"]).agree.transform("sum") >= 2).to_numpy()
        a, b = a[copy], b[copy]
        links.append((np.concatenate([a, b]), np.tile(np.arange(len(a)), 2)))
    r, c, start = [], [], n
    for row, node in links:
        r.append(row)
        c.append(node + start)
        start += int(node.max()) + 1 if len(node) else 0
    r, c = np.concatenate(r), np.concatenate(c)
    graph = coo_matrix((np.ones(len(r), np.int8), (r, c)), shape=(start, start))
    return connected_components(graph, directed=False)[1][:n]


def one_per_observation(rows: pd.DataFrame, scale: dict, compilations=(), seed=SEED):
    """One row per star, label and observation (see the module docstring)."""
    pairs = {(c, x) for x, cats in scale.items() for c in cats}
    in_scale = np.fromiter(
        ((c, x) in pairs for c, x in zip(rows.catalogue_id, rows.label, strict=True)),
        bool, len(rows),
    )  # fmt: skip
    rank = np.where(in_scale, 0, 1 + rows.catalogue_id.isin(list(compilations)))
    out = rows.assign(
        observation=observations(rows, compilations),
        _rank=rank,
        _u=np.random.default_rng(seed).random(len(rows)),
    ).sort_values(["star", "label", "observation", "_rank", "_u"], kind="stable")
    out = out.drop_duplicates(["star", "label", "observation"])
    return out.drop(columns=["_rank", "_u"]).reset_index(drop=True)


def thin(rows: pd.DataFrame, enough: int, group=None, seed=SEED) -> pd.DataFrame:
    """Fewer stars of the largest catalogues, from ``one_per_observation``'s rows.

    A star stays with probability ``enough`` / (shared stars of its rarest
    catalogue and label), so every catalogue keeps about ``enough`` of them.
    Membership alone decides, never a value. Co-natal stars (``group``) all stay."""
    votes = rows.groupby(["star", "label"]).star.transform("size")
    unit = rows.groupby(["catalogue_id", "label"]).ngroup()
    n = np.bincount(unit[votes > 1], minlength=unit.max() + 1)[unit]
    rarest = pd.Series(np.where(votes > 1, n, np.inf)).groupby(rows.star.to_numpy())
    rarest = rarest.min()
    keep = np.random.default_rng(seed).random(len(rarest)) * rarest.to_numpy() < enough
    if group is not None:
        keep |= np.asarray(group(rarest.index.to_numpy())) >= 0
    return rows[rows.star.isin(rarest.index[keep])].reset_index(drop=True)


# --------------------------------------------------------------------------- #
# The fit's data
# --------------------------------------------------------------------------- #
@dataclass
class Data:
    """Records sorted by system. A system is one star, or a co-natal pair whose two
    stars share [Fe/H]; its free values are (t, g, m) or (t1, g1, m, t2, g2)."""

    system: np.ndarray  # (R,)
    member: np.ndarray  # (R,) 0 or 1
    unit: np.ndarray  # (R,) row of ``units``
    label: np.ndarray  # (R,) 0 Teff, 1 log g, 2 [Fe/H]
    y: np.ndarray  # (R,) scaled value
    var: np.ndarray  # (R,) scaled quoted variance, never 0 (see ``build``)
    votes: np.ndarray  # (R,) independent records of the same star and label
    start: np.ndarray  # (R,) state of the star, (R, 3) scaled, before the fit
    units: pd.DataFrame  # catalogue_id, label
    star: np.ndarray  # (R,) the caller's star key
    extra: np.ndarray  # (R,) scaled variance that is the pair's, not the catalogue's

    @property
    def n_system(self) -> int:
        return int(self.system[-1]) + 1 if len(self.system) else 0


def pair_up(stars: np.ndarray, group: np.ndarray, logg: np.ndarray):
    """Co-natal pairs within each group, highest with lowest log g first, so that
    a cluster's giants meet its dwarfs. Every star is used at most once."""
    order = np.lexsort((logg, group))
    order = order[group[order] >= 0]
    g = group[order]
    if not len(g):
        return np.empty((0, 2), stars.dtype)
    first = np.flatnonzero(np.r_[True, g[1:] != g[:-1]])
    size = np.diff(np.r_[first, len(g)])
    begin = np.repeat(first, size)
    rank = np.arange(len(g)) - begin
    n = np.repeat(size, size)
    low = rank < n // 2
    a = np.flatnonzero(low)
    return np.stack([stars[order[a]], stars[order[begin[a] + n[a] - 1 - rank[a]]]], 1)


def build(rows: pd.DataFrame, units: pd.DataFrame | None = None, group=None,
          valid: dict | None = None) -> Data:  # fmt: skip
    """The records that can inform the fit, from ``one_per_observation``'s rows.

    Kept: stars with all three labels, and either a label with two independent
    records or a co-natal partner. ``group`` maps a star key to its co-natal
    group (-1: none). ``valid`` = {(catalogue, label): (low, high)} drops a
    catalogue's label for stars whose *other* catalogues put it outside the
    range (e.g. below the floor of a model grid)."""
    rows = rows.sort_values(["star", "label"], kind="stable").reset_index(drop=True)
    lab = rows.label.map({x: i for i, x in enumerate(LABELS)}).to_numpy()
    y = (rows.value.to_numpy(float) - CENTRE[lab]) / UNIT[lab]

    def per_star(keep):
        """Star index and its mean value and record count per label."""
        key, inv = np.unique(rows.star.to_numpy(), return_inverse=True)
        at = inv[keep] * 3 + lab[keep]
        n = np.bincount(at, minlength=3 * len(key)).reshape(-1, 3)
        s = np.bincount(at, y[keep], 3 * len(key)).reshape(-1, 3)
        return key, inv, n, s

    keep = np.ones(len(rows), bool)
    if valid:
        _, inv, n, s = per_star(keep)
        others = s[inv, lab] - y
        count = n[inv, lab] - 1
        mean = np.where(count > 0, others / np.maximum(count, 1), y)
        cat = rows.catalogue_id.to_numpy()
        for (c, x), (lo, hi) in valid.items():
            i = LABELS.index(x)
            m = (cat == c) & (lab == i)
            value = mean * UNIT[i] + CENTRE[i]
            low = -np.inf if lo is None else lo
            high = np.inf if hi is None else hi
            keep &= ~m | ((value >= low) & (value <= high))
    key, inv, n, s = per_star(keep)
    state = s / np.maximum(n, 1)
    full = (n > 0).all(1)
    gid = np.full(len(key), -1, np.int64)
    if group is not None:
        gid = np.asarray(group(key), np.int64)
    pairs = pair_up(np.flatnonzero(full), gid[full], state[full, 1])
    use = full & (n > 1).any(1)
    use[pairs.ravel()] = True
    # systems: pairs first, then the other stars
    system = np.full(len(key), -1, np.int64)
    member = np.zeros(len(key), np.int64)
    system[pairs[:, 0]] = system[pairs[:, 1]] = np.arange(len(pairs))
    member[pairs[:, 1]] = 1
    single = use & (system < 0)
    system[single] = len(pairs) + np.arange(single.sum())
    keep &= use[inv]

    sub = rows[keep]
    if units is None:
        units = sub[["catalogue_id", "label"]].drop_duplicates()
        units = units.sort_values(["label", "catalogue_id"]).reset_index(drop=True)
    index = pd.MultiIndex.from_frame(units[["catalogue_id", "label"]])
    unit = index.get_indexer(pd.MultiIndex.from_frame(sub[["catalogue_id", "label"]]))
    known = unit >= 0
    r = np.flatnonzero(keep)[known]
    unit = unit[known]
    err = rows.value_err.to_numpy(float)[r] / UNIT[lab[r]]
    err[~(err > 0)] = np.nan
    middle = pd.Series(err).groupby(unit).transform("median").to_numpy()
    err = np.where(np.isfinite(err), err, np.where(np.isfinite(middle), middle, 0.1))
    order = np.lexsort((member[inv[r]], system[inv[r]]))
    r, unit, err = r[order], unit[order], err[order]
    s = inv[r]
    return Data(
        np.unique(system[s], return_inverse=True)[1], member[s], unit, lab[r], y[r],
        err**2, n[s, lab[r]], state[s], units, rows.star.to_numpy()[r],
        np.where((lab[r] == 2) & (system[s] < len(pairs)), PAIR_SD**2, 0.0),
    )  # fmt: skip


# --------------------------------------------------------------------------- #
# Which catalogues can be tied to the scale
# --------------------------------------------------------------------------- #
@dataclass
class Rules:
    link: int = 20  # shared stars that tie two catalogues
    metal_poor: float = 0.95  # share of [Fe/H] < -1 that makes a metal-poor list


def classify(d: Data, scale: dict, rules: Rules | None = None) -> pd.DataFrame:
    """``d.units`` with ``status`` and the counts behind it.

    ``scale``: fixed at zero correction. ``fitted``: tied to the scale by a chain of
    shared stars. ``unlinked``: not tied. ``held``: a list of metal-poor stars whose
    [Fe/H] is not compared with the scale directly; its offset could stand for a
    metallicity trend of every other catalogue."""
    rules = rules or Rules()
    units = d.units.copy()
    U = len(units)
    names = zip(units.catalogue_id, units.label, strict=True)
    in_scale = np.array([c in scale.get(x, ()) for c, x in names], bool)
    n = np.bincount(d.unit[d.votes > 1], minlength=U)
    key = d.system * 6 + d.member * 3 + d.label
    has = np.bincount(key, in_scale[d.unit], 6 * d.n_system) > 0
    direct = np.bincount(d.unit, has[key] & ~in_scale[d.unit], U).astype(int)
    a, b = _pairs(key)
    links = np.bincount(d.unit[a] * U + d.unit[b], minlength=U * U).reshape(U, U)
    # a component holds one label only, so the scales do not mix
    part = connected_components(links + links.T >= rules.link, directed=False)[1]
    linked = np.isin(part, part[in_scale]) & (n >= rules.link)
    many = d.votes > 1
    low = d.start[many, 2] < METAL_POOR - CENTRE[2]
    poor = np.bincount(d.unit[many], low, U) >= rules.metal_poor * np.maximum(n, 1)
    held = poor & (units.label == "fe_h").to_numpy() & (direct < rules.link)
    status = np.select(
        [in_scale, ~linked, held], ["scale", "unlinked", "held"], "fitted"
    )
    return units.assign(status=status, n_shared=n, n_with_scale=direct)


def _subset(d: Data, keep) -> Data:
    """The records ``keep`` of the systems whose stars still have all three labels."""
    key = d.system * 6 + d.member * 3 + d.label
    n = np.bincount(key, keep, 6 * d.n_system).reshape(-1, 2, 3)
    pair = np.bincount(d.system, d.member, d.n_system) > 0
    whole = (n[:, 0] > 0).all(1) & ((n[:, 1] > 0).all(1) | ~pair)
    total = np.bincount(key, keep * d.y, 6 * d.n_system).reshape(-1, 2, 3)
    start = (total / np.maximum(n, 1))[d.system, d.member]
    keep = keep & whole[d.system]
    system = np.unique(d.system[keep], return_inverse=True)[1]
    votes = n.ravel()[key].astype(int)
    return Data(system, d.member[keep], d.unit[keep], d.label[keep], d.y[keep],
                d.var[keep], votes[keep], start[keep], d.units, d.star[keep],
                d.extra[keep])  # fmt: skip


def tied(d: Data, scale: dict, rules: Rules | None = None):
    """``d`` without the catalogues that cannot be tied to the scale, whose values
    then inform no star, and the ``classify`` table."""
    units = classify(d, scale, rules)
    while True:
        out = units.status.isin(["unlinked", "held"]).to_numpy()
        if not out[d.unit].any():
            return d, units
        d = _subset(d, ~out[d.unit])
        now = classify(d, scale, rules)
        now.loc[out] = units.loc[out]
        units = now


def _pairs(key: np.ndarray):
    """Index pairs of records with equal ``key``, each pair once."""
    order = np.argsort(key, kind="stable")
    k = key[order]
    first = np.flatnonzero(np.r_[True, k[1:] != k[:-1]]) if len(k) else np.empty(0, int)
    size = np.diff(np.r_[first, len(k)])
    out_a, out_b = [np.empty(0, np.int64)], [np.empty(0, np.int64)]
    for s in np.unique(size[size > 1]):
        i, j = np.triu_indices(s, 1)
        f = first[size == s][:, None]
        out_a.append(order[(f + i).ravel()])
        out_b.append(order[(f + j).ravel()])
    return np.concatenate(out_a), np.concatenate(out_b)


# --------------------------------------------------------------------------- #
# Fit
# --------------------------------------------------------------------------- #
@dataclass
class Fit:
    units: pd.DataFrame  # one row per (catalogue, label): status, counts, noise
    beta: np.ndarray  # (U, 10) scaled
    cov: np.ndarray  # covariance of the free terms, in ``free`` order
    free: np.ndarray  # (F,) flat index into beta
    x: np.ndarray | None = None  # (S, 5) star values of the fit's systems
    history: list = field(default_factory=list)  # per step: move in sigma, noise
    converged: bool = True

    def sd(self) -> np.ndarray:
        out = np.zeros(self.beta.size)
        out[self.free] = np.sqrt(np.diag(self.cov))
        return out.reshape(self.beta.shape)

    def correction(self, unit: int, teff, logg, fe_h):
        """(correction, its error) of a unit in label units, at star parameters
        clipped to the range of the unit's shared stars."""
        x = np.stack(np.broadcast_arrays(teff, logg, fe_h), -1).astype(float)
        row = self.units.iloc[unit]
        lo = row[["teff_lo", "logg_lo", "fe_h_lo"]].to_numpy(float)
        hi = row[["teff_hi", "logg_hi", "fe_h_hi"]].to_numpy(float)
        phi = basis(scaled(np.clip(x, lo, hi)))
        size = UNIT[LABELS.index(row.label)]
        at = np.flatnonzero(self.free // P == unit)
        c = self.cov[np.ix_(at, at)]
        q = phi[..., self.free[at] % P]
        var = np.einsum("...i,ij,...j->...", q, c, q)
        return phi @ self.beta[unit] * size, np.sqrt(np.maximum(var, 0)) * size


def _own_star(d: Data, x) -> np.ndarray:
    """(t, g, m) of each record's star, from the systems' values."""
    second = d.member[:, None] == 1
    return np.where(second, x[d.system][:, [3, 4, 2]], x[d.system][:, :3])


def _rows_of_a(d: Data, x, beta, lab_eye=np.eye(3)):
    """Model value (without noise) and its derivative in the system's values."""
    star = _own_star(d, x)
    phi = basis(star)
    f = star[np.arange(len(star)), d.label] + np.einsum("rp,rp->r", phi, beta[d.unit])
    da = lab_eye[d.label] + np.einsum("rpk,rp->rk", slopes(star), beta[d.unit])
    A = np.zeros((len(star), 5))
    one = d.member == 0
    A[:, 2] = da[:, 2]
    A[one, 0:2] = da[one, 0:2]
    A[~one, 3:5] = da[~one, 0:2]
    return f, A, phi


def _solve_systems(d: Data, A, w, r):
    """Inverse of each system's normal matrix, and its solution for ``r``."""
    S = d.n_system
    M = np.zeros((S, 5, 5))
    b = np.zeros((S, 5))
    for i in range(5):
        b[:, i] = np.bincount(d.system, w * A[:, i] * r, S)
        for j in range(i, 5):
            M[:, i, j] = M[:, j, i] = np.bincount(d.system, w * A[:, i] * A[:, j], S)
    # single stars have no second member; elsewhere this only guards round-off
    M[:, range(5), range(5)] += np.where(M[:, range(5), range(5)] > 0, 1e-9, 1.0)
    inv = np.linalg.inv(M)
    return inv, np.einsum("sij,sj->si", inv, b)


def _start(d: Data) -> np.ndarray:
    x = np.zeros((d.n_system, 5))
    one = d.member == 0
    x[d.system[one], 0:3] = d.start[one]
    two = d.system[~one]
    x[two, 3:5] = d.start[~one, :2]
    mean = np.bincount(d.system, d.start[:, 2], d.n_system)
    x[:, 2] = mean / np.bincount(d.system, minlength=d.n_system)
    return x


def _by_units(d: Data, fitted) -> list:
    """The pairs (i, i) and (i, j) of one system's records with a free correction, as
    (unit of i, unit of j, i, j): one entry per combination of units."""
    own = np.flatnonzero(fitted[d.unit])
    a, b = _pairs(d.system[own])
    out = []
    for i, j in ((own, own), (own[a], own[b])):
        same = i is j
        key = d.unit[i] * len(fitted) + d.unit[j]
        order = np.argsort(key, kind="stable")
        i, j, key = i[order], j[order], key[order]
        first = np.flatnonzero(np.r_[True, key[1:] != key[:-1]]) if len(key) else []
        for lo, hi in zip(first, np.r_[first[1:], len(key)], strict=True):
            k = i[lo:hi]
            m = k if same else j[lo:hi]  # ``k is m`` marks the pairs (i, i)
            out.append((*divmod(int(key[lo]), len(fitted)), k, m))
    return out


def _sum_pairs(groups, phi, free, U, weight) -> np.ndarray:
    """sum of weight(i, j) phi_i phi_j^T over all ordered pairs of ``_by_units``, for
    the free terms. ``weight`` is symmetric."""
    N = np.zeros((U, P, U, P))
    for u, v, i, j in groups:
        block = (phi[i] * weight(i, j)[:, None]).T @ phi[j]
        N[u, :, v] += block
        if i is not j:
            N[v, :, u] += block.T
    return N.reshape(U * P, U * P)[np.ix_(free, free)]


def fit(d: Data, scale: dict, rules: Rules | None = None, iterations: int = 60,
        tol: float = 0.05, begin: Fit | None = None,
        log=None) -> Fit:  # fmt: skip
    """Fit all corrections and noise terms (module docstring).

    It stops when a step moves no combination of coefficients by more than ``tol``
    of its error; a fit that never does has ``converged`` False. ``begin``: a fit
    with the same units to start from."""
    d, units = tied(d, scale, rules)
    for x, cats in scale.items():
        if not ((units.label == x) & units.catalogue_id.isin(cats)).any():
            raise ValueError(f"no star of the fit has a scale catalogue for {x}")
    U = len(units)
    fitted = (units.status == "fitted").to_numpy()
    free = np.flatnonzero(np.repeat(fitted, P))
    groups = _by_units(d, fitted)
    first, second = _pairs(d.system * 6 + d.member * 3 + d.label)
    prior = 1.0 / np.tile(PRIOR_SD**2, U)[free]
    beta = np.zeros((U, P))
    lam2, tau2 = np.ones(U), np.full(U, TAU_MIN**2)
    if begin is not None:
        beta[fitted] = begin.beta[fitted]
        lam2, tau2 = _noise_terms(begin.units)
    tw = np.ones(len(d.y))
    x = _start(d)
    history = []
    for step in range(iterations):
        v = lam2[d.unit] * d.var + tau2[d.unit] + d.extra
        w = tw / v
        f, A, phi = _rows_of_a(d, x, beta)
        r = d.y - f
        inv, dx = _solve_systems(d, A, w, r)
        # reduced normal equations of the free terms
        left = w[:, None] * np.einsum("rij,ri->rj", inv[d.system], A)  # w a M^-1
        res = w * (r - np.einsum("ri,ri->r", A, dx[d.system]))
        N = _sum_pairs(groups, phi, free, U, lambda i, j: (
            w[i] * (i is j) - np.einsum("ri,ri->r", left[i], A[j]) * w[j]
        ))  # fmt: skip
        rhs = np.stack([np.bincount(d.unit, res * phi[:, p], U) for p in range(P)], 1)
        old = beta.ravel()[free]
        H = N + np.diag(prior)
        factor = cho_factor(0.5 * (H + H.T))
        delta = cho_solve(factor, rhs.ravel()[free] - prior * old)
        beta.ravel()[free] += delta
        # star values at the new corrections
        f, A, phi = _rows_of_a(d, x, beta)
        inv, dx = _solve_systems(d, A, w, d.y - f)
        x = x + dx
        f, A, _ = _rows_of_a(d, x, beta)
        r = d.y - f
        hat = np.einsum("ri,rij,rj->r", A, inv[d.system], A)  # variance of A x
        change = [float(np.sqrt(delta @ H @ delta))]
        new = _noise(d, r, first, second, lam2, tau2)
        change.append(float(np.abs(np.log(new[1] + new[0] * 1e-4) - np.log(tau2 + lam2 * 1e-4)).max()))  # fmt: skip
        lam2, tau2 = new
        v = lam2[d.unit] * d.var + tau2[d.unit] + d.extra
        # expected squared error, the star's own uncertainty included: with the bare
        # residual the most precise catalogue would draw all the weight to itself
        tw = (NU + 1) / (NU + (r**2 + hat) / v)
        history.append(change)
        if log:
            log(f"step {step}: moved {change[0]:.3g} sigma, noise {change[1]:.2g}")
        converged = change[0] < tol
        if converged:
            break
    # error bars from the scatter of the systems' own contributions ("sandwich"), so
    # they hold when the noise is not exactly the model's. ``keep``: the outlier
    # weights fall as a residual grows, which leaves less curvature than ``H`` has
    B = _sum_pairs(groups, phi, free, U, lambda i, j: res[i] * res[j])
    many = d.votes > 1
    lost = 2 * tw**2 * r**2 / v / (NU + 1)
    keep = 1 - lost[many].sum() / (tw * (1 - np.minimum(w * hat, 1)))[many].sum()
    inverse = cho_solve(factor, np.eye(len(free))) / keep
    cov = inverse @ (B + np.diag(prior)) @ inverse
    units = _describe(d, units, lam2, tau2)
    return Fit(units, beta, cov, free, x, history, converged)


def _noise(d: Data, r, a, b, lam2, tau2):
    """New (lambda^2, tau^2) per unit from the differences of corrected values.

    For independent records i, j of one star and label, (r_i - r_j)^2 has the
    expectation v_i + v_j whatever the star's value is. The squares, clipped at
    ``CLIP`` standard deviations, are regressed on the quoted variances of all
    catalogues together. Catalogues that never meet in threes cannot be told
    apart; there a weak pull keeps the quoted errors."""
    U = len(lam2)
    mean = np.bincount(d.unit, d.var, U) / np.maximum(
        np.bincount(d.unit, minlength=U), 1
    )
    typical = np.where(mean > 0, mean, 1.0)
    v = lam2[d.unit] * d.var + tau2[d.unit]  # one star's records: ``extra`` cancels
    V = v[a] + v[b]
    e = np.minimum((r[a] - r[b]) ** 2, CLIP**2 * V) / CLIPPED
    # columns: lambda^2 and tau^2 / typical variance of either catalogue
    col = np.stack([d.unit[a], d.unit[a] + U, d.unit[b], d.unit[b] + U])
    val = np.stack([d.var[a], typical[d.unit[a]], d.var[b], typical[d.unit[b]]]) / V
    G, h = np.zeros(4 * U * U), np.zeros(2 * U)
    for i in range(4):
        h += np.bincount(col[i], val[i] * e / V, 2 * U)
        for j in range(4):
            G += np.bincount(col[i] * 2 * U + col[j], val[i] * val[j], 4 * U * U)
    G = G.reshape(2 * U, 2 * U) + np.eye(2 * U)
    h[:U] += 1.0
    low = np.r_[np.full(U, LAMBDA2[0]), TAU_MIN**2 / typical]
    high = np.r_[np.full(U, LAMBDA2[1]), np.full(U, np.inf)]
    root = cholesky(G)  # G = root' root
    out = lsq_linear(root, solve_triangular(root, h, trans="T"), (low, high)).x
    return out[:U], out[U:] * typical


def _noise_terms(units: pd.DataFrame):
    """(lambda^2, scaled tau^2) of a fit's units."""
    size = UNIT[units.label.map({x: i for i, x in enumerate(LABELS)}).to_numpy()]
    floor = units.error_floor.to_numpy(float) / size
    return units.error_scale.to_numpy(float) ** 2, floor**2


def _describe(d: Data, units, lam2, tau2) -> pd.DataFrame:
    size = UNIT[units.label.map({x: i for i, x in enumerate(LABELS)}).to_numpy()]
    out = units.assign(error_scale=np.sqrt(lam2), error_floor=np.sqrt(tau2) * size)
    shared = d.votes > 1
    state = pd.DataFrame(d.start[shared] * UNIT + CENTRE, columns=list(LABELS))
    edge = state.groupby(d.unit[shared]).quantile([0.005, 0.995]).unstack()
    edge = edge.reindex(range(len(units)))
    for x in LABELS:
        out[f"{x}_lo"] = edge[(x, 0.005)].to_numpy()
        out[f"{x}_hi"] = edge[(x, 0.995)].to_numpy()
    three = np.bincount(d.unit, d.votes > 2, len(units)).astype(int)
    return out.assign(n_three=three)


def save(f: Fit, folder) -> None:
    """``corrections.parquet`` (one row per catalogue and label) and
    ``covariance.npz`` (of the free terms), read back by ``load``."""
    out, sd = f.units.copy(), f.sd()
    for i, name in enumerate(TERMS):
        out[f"beta_{name}"], out[f"sd_{name}"] = f.beta[:, i], sd[:, i]
    out.to_parquet(Path(folder) / "corrections.parquet", index=False)
    np.savez(Path(folder) / "covariance.npz", cov=f.cov, free=f.free)


def load(folder) -> Fit:
    units = pd.read_parquet(Path(folder) / "corrections.parquet")
    beta = units[[f"beta_{x}" for x in TERMS]].to_numpy(float)
    with np.load(Path(folder) / "covariance.npz") as z:
        cov, free = z["cov"], z["free"]
    units = units.drop(columns=[f"{a}_{x}" for a in ("beta", "sd") for x in TERMS])
    return Fit(units, beta, cov, free)


# --------------------------------------------------------------------------- #
# Checks
# --------------------------------------------------------------------------- #
REGIMES = {
    "dwarfs": lambda t, g, m: (g >= 3.8) & (t >= 4500) & (t < 7000) & (m >= -1),
    "cool dwarfs": lambda t, g, m: (g >= 3.8) & (t < 4500),
    "giants": lambda t, g, m: (g < 3.5) & (t < 5500) & (m >= -1),
    "hot": lambda t, g, m: t >= 7000,
    "metal-poor": lambda t, g, m: m < -1,
}


def residuals(d: Data, f: Fit, mute=()) -> pd.DataFrame:
    """Every record against its star's value from the *other* records only.

    ``d``: any stars, usually held-out ones, built with ``units=f.units``.
    ``mute``: catalogues that are compared but inform no star.
    ``diff`` is in label units, ``z`` in units of its expected error (unit width
    when the noise terms are right), ``raw`` is the difference without the
    record's own correction, ``sd`` the correction's error. Only records with an
    independent partner count."""
    good = f.units.status.isin(["scale", "fitted"]).to_numpy()
    votes = good & ~f.units.catalogue_id.isin(list(mute)).to_numpy()
    stars = np.unique(_subset(d, votes[d.unit]).star)
    d = _subset(d, good[d.unit] & np.isin(d.star, stars))
    lab = d.label
    lam2, tau2 = _noise_terms(f.units)
    v = lam2[d.unit] * d.var + tau2[d.unit] + d.extra
    w = np.where(votes[d.unit], 1.0 / v, 0.0)
    x = _start(d)
    for _ in range(4):
        value, A, _ = _rows_of_a(d, x, f.beta)
        inv, dx = _solve_systems(d, A, w, d.y - value)
        x = x + dx
    value, A, phi = _rows_of_a(d, x, f.beta)
    r = d.y - value
    hat = np.einsum("ri,rij,rj->r", A, inv[d.system], A)
    rest = np.maximum(1.0 - w * hat, 1e-9)
    ok = d.votes > 1
    star = _own_star(d, x) * UNIT + CENTRE
    own = np.einsum("rp,rp->r", phi, f.beta[d.unit])
    diff = r / rest
    error = np.sqrt(np.where(w > 0, v / rest, v + hat))
    sd = np.zeros(len(r))
    for u in np.unique(d.unit[ok]):
        at, own_u = np.flatnonzero(f.free // P == u), d.unit == u
        q = phi[np.ix_(own_u, f.free[at] % P)]
        sd[own_u] = np.sqrt(np.einsum("ri,ij,rj->r", q, f.cov[np.ix_(at, at)], q))
    return pd.DataFrame({
        "unit": d.unit[ok], "diff": (diff * UNIT[lab])[ok],
        "raw": ((diff + own) * UNIT[lab])[ok], "z": (diff / error)[ok],
        "sd": (sd * UNIT[lab])[ok],
        "teff": star[ok, 0], "logg": star[ok, 1], "fe_h": star[ok, 2],
    })  # fmt: skip


def reach(d: Data, units: pd.DataFrame) -> pd.DataFrame:
    """Per label and regime, how many stars of a scale catalogue another catalogue
    shares. Where there are none, corrections rest on co-natal pairs or on the
    smoothness of the model."""
    scale = (units.status == "scale").to_numpy()[d.unit] & (d.votes > 1)
    x = pd.DataFrame(d.start * UNIT + CENTRE, columns=list(LABELS))
    out = []
    for name, inside in REGIMES.items():
        keep = scale & inside(x.teff, x.logg, x.fe_h).to_numpy()
        n = [len(np.unique(d.star[keep & (d.label == i)])) for i in range(3)]
        out.append({"regime": name, **dict(zip(LABELS, n, strict=True))})
    return pd.DataFrame(out)


def nmad(z) -> float:
    z = np.asarray(z, float)
    return float(1.4826 * np.median(np.abs(z - np.median(z)))) if len(z) else np.nan


def summary(res: pd.DataFrame, units: pd.DataFrame, least: int = 30) -> pd.DataFrame:
    """Per catalogue, label and regime: median difference from the other catalogues
    before and after the correction, the error of that median, the error of the
    correction, the width of ``z`` and the share beyond 4 sigma."""
    out = []
    cut = {"all": np.ones(len(res), bool)}
    cut |= {k: f(res.teff, res.logg, res.fe_h).to_numpy() for k, f in REGIMES.items()}
    for name, keep in cut.items():
        for u, g in res[keep].groupby("unit"):
            if len(g) < least:
                continue
            out.append(dict(
                catalogue_id=units.catalogue_id[u], label=units.label[u], regime=name,
                n=len(g), before=g.raw.median(), after=g["diff"].median(),
                error=1.2533 * nmad(g["diff"]) / np.sqrt(len(g)), known_to=g.sd.median(),
                width=nmad(g.z), beyond_4sigma=float((g.z.abs() > 4).mean()),
            ))  # fmt: skip
    return pd.DataFrame(out)


def leave_one_out(d: Data, scale: dict, catalogue: str, full: Fit, **options):
    """Refit without ``catalogue``, then measure its corrections on its own stars
    from the others' star values. Returns per label the median difference from the
    full fit's correction over those stars, and its error."""
    mine = (d.units.catalogue_id == catalogue).to_numpy()
    others = {x: [c for c in cats if c != catalogue] for x, cats in scale.items()}
    part = fit(_subset(d, ~mine[d.unit]), others, begin=full, **options)
    units = part.units.copy()
    units.loc[mine] = full.units.loc[mine]
    beta = np.where(mine[:, None], full.beta, part.beta)
    both = Fit(units, beta, part.cov, part.free)
    res = residuals(d, both, mute=[catalogue])
    out = []
    for u, g in res[mine[res.unit]].groupby("unit"):
        if len(g) >= 30:
            error = 1.2533 * nmad(g["diff"]) / np.sqrt(len(g))
            out.append(dict(catalogue_id=catalogue, label=d.units.label[u], n=len(g),
                            shift=g["diff"].median(), error=error))  # fmt: skip
    return pd.DataFrame(out, columns=["catalogue_id", "label", "n", "shift", "error"])
