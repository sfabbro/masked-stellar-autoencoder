"""Make a bright labelled star look like a real faint one (noise-degraded training).

Labels are bright and the catalogue is faint, so a model trained on the labels as
they are never sees faint-star noise. ``FaintDonors`` moves a star away from us: it
picks a real star (the donor) of the same BP-RP colour and a fainter G, and gives the
labelled star the donor's brightness, errors and missing bands. Teff, log g and
[Fe/H] do not change.

For a star at G and a donor at G_d, with dG = G_d - G:

* **XP coefficients** (normalised to G, so the signal does not move): correlated noise
  a L_d n, with L_d the Cholesky factor of the donor's published BP or RP covariance
  and a^2 = 1 - (sum of the star's variances) / (sum of the donor's), at least 0.
* **Magnitudes**: + dG, plus independent noise sqrt(e_d^2 - e^2) where the donor's error
  is larger. A band that the donor lacks becomes missing.
* **Parallax and proper motion**: x 10^(-0.2 dG), plus noise up to the donor's error.
* **Everything else** (E(B-V), position): unchanged. A star moved away would gain dust
  in reality; here its reddening stays that of its own sight line.

A missing error counts as zero, so that column gets the donor's full noise when the
star's error is missing and none when the donor's is.
"""

from __future__ import annotations

import numpy as np
import torch

from masked_stellar_autoencoder.data.covariance_sidecar import BANDS, N_COEFF
from masked_stellar_autoencoder.qa.stats import nmad

ASTROMETRY = ("PARALLAX", "pmra", "pmdec")
UNCHANGED = ("EBV", "RA", "DEC")


class Columns:
    """Positions of each kind of input in ``feature_cols``."""

    def __init__(self, feature_cols):
        self.names = list(feature_cols)
        at = self.names.index
        self.xp = {
            b: [at(f"{b}_{i}") for i in range(1, N_COEFF + 1)]
            for b in BANDS
            if f"{b}_1" in self.names
        }
        self.all_xp = [i for idx in self.xp.values() for i in idx]
        self.astrometry = [at(c) for c in ASTROMETRY if c in self.names]
        other = {*self.all_xp, *self.astrometry}
        self.mags = [
            i for i, c in enumerate(self.names) if i not in other and c not in UNCHANGED
        ]
        self.G, self.BP, self.RP = at("G"), at("BP"), at("RP")


def wise_errors(w1, w2, width: float = 0.5, min_n: int = 200) -> np.ndarray:
    """W2 error (mag) from the growth of the W1-W2 scatter with W2.

    The training tables carry no WISE errors. The scatter (NMAD) of W1-W2 in bins of
    W2, with its smallest value subtracted in quadrature, is put on W2, the noisier
    band. An empirical stand-in until the inputs carry the catalogue errors.
    """
    w1, w2 = np.asarray(w1, np.float64), np.asarray(w2, np.float64)
    out = np.full(len(w2), np.nan)
    ok = np.isfinite(w1) & np.isfinite(w2)
    if ok.sum() < min_n:
        return out
    b = np.floor(w2[ok] / width).astype(np.int64)
    bins = [k for k in np.unique(b) if (b == k).sum() >= min_n]
    if not bins:
        return out
    colour = (w1 - w2)[ok]
    s = np.array([nmad(colour[b == k]) for k in bins])
    grow = np.sqrt(np.clip(np.square(s) - np.min(s) ** 2, 0.0, None))
    grow = np.maximum.accumulate(np.where(np.arange(len(s)) < np.argmin(s), 0.0, grow))
    out[ok] = np.interp(w2[ok], (np.array(bins) + 0.5) * width, grow)
    return out


def cholesky(cov: np.ndarray) -> np.ndarray:
    """Lower Cholesky factors (float32), through the correlation matrix for scale."""
    cov = np.asarray(cov, np.float64)
    d = np.sqrt(np.einsum("...ii->...i", cov))
    r = cov / (d[..., :, None] * d[..., None, :])
    r = r + 1e-6 * np.eye(cov.shape[-1])
    return (np.linalg.cholesky(r) * d[..., :, None]).astype(np.float32)


class FaintDonors:
    """Donor stars on a (G, BP-RP) grid, and the degradation they define.

    ``x``, ``e`` (D, F): donor inputs and errors in table units, NaN where missing.
    ``chol``: {"bp": (D, 55, 55), "rp": ...} Cholesky factors in table units.
    """

    G_STEP = 0.25
    COLOUR = (0.2, 3.0, 0.2)  # first edge, last edge, step of BP-RP

    def __init__(self, x, e, chol, columns: Columns, device="cpu"):
        self.columns = columns
        self.device = torch.device(device)
        x = np.asarray(x, np.float32)
        g = x[:, columns.G]
        gi, ci = self.cell(g, x[:, columns.BP] - x[:, columns.RP])
        order = np.lexsort((ci, gi))
        self.g0 = int(gi.min())
        n_g, n_c = int(gi.max()) - self.g0 + 1, self.n_colours()
        count = np.zeros((n_g, n_c), np.int64)
        np.add.at(count, (gi - self.g0, ci), 1)
        start = np.concatenate([[0], np.cumsum(count.ravel())[:-1]]).reshape(n_g, n_c)
        # an empty colour cell borrows the nearest filled one at the same G; an empty
        # G bin borrows the next fainter one
        for i in reversed(range(n_g)):
            full = np.flatnonzero(count[i])
            if not len(full):
                count[i], start[i] = count[i + 1], start[i + 1]
                continue
            near = full[np.abs(np.arange(n_c)[:, None] - full).argmin(1)]
            count[i], start[i] = count[i, near], start[i, near]
        self.g_max = float(g.max())

        def t(a, dtype=torch.float32):
            return torch.as_tensor(np.asarray(a), dtype=dtype, device=self.device)

        self.x, self.e = t(x[order]), t(np.nan_to_num(np.asarray(e)[order]))
        self.chol = {b: t(np.asarray(chol[b])[order]) for b in columns.xp}
        self.start, self.count = t(start, torch.long), t(count, torch.long)

    @classmethod
    def n_colours(cls) -> int:
        lo, hi, step = cls.COLOUR
        return int(round((hi - lo) / step))

    @classmethod
    def cell(cls, g, colour):
        """(G bin, colour bin) of numpy arrays or tensors; colours outside are clipped."""
        lo, _, step = cls.COLOUR
        if isinstance(g, torch.Tensor):
            c = torch.floor((colour - lo) / step).clamp(0, cls.n_colours() - 1)
            return torch.floor(g / cls.G_STEP).long(), c.long()
        c = np.clip(np.floor((colour - lo) / step), 0, cls.n_colours() - 1)
        return np.floor(g / cls.G_STEP).astype(np.int64), c.astype(np.int64)

    @classmethod
    def choose_rows(cls, g, colour, n: int, seed: int = 0) -> np.ndarray:
        """About ``n`` row positions spread evenly over the occupied (G, colour) cells."""
        g, colour = np.asarray(g, np.float64), np.asarray(colour, np.float64)
        ok = np.flatnonzero(np.isfinite(g) & np.isfinite(colour))
        gi, ci = cls.cell(g[ok], colour[ok])
        cell = gi * cls.n_colours() + ci
        shuffled = np.random.default_rng(seed).permutation(len(ok))
        order = shuffled[np.argsort(cell[shuffled], kind="stable")]
        _, first, size = np.unique(cell[order], return_index=True, return_counts=True)
        rank = np.arange(len(order)) - np.repeat(first, size)
        # the largest even share per cell that keeps the total at or below n
        share = max(
            (k for k in np.unique(size) if np.minimum(size, k).sum() <= n),
            default=0,
        )
        left = n - np.minimum(size, share).sum()
        share += left // max(int((size > share).sum()), 1)
        return np.sort(ok[order[rank < max(int(share), 1)]])

    def degrade(self, x, e, generator=None):
        """Degraded copies of ``x``, ``e`` (N, F) in table units; NaN is missing.

        The target G is uniform between the star's G and the faintest donor's. Stars
        without G, BP or RP, and stars fainter than every donor, come back unchanged.
        """
        c = self.columns
        e = torch.nan_to_num(e)

        def rand(*shape, normal=True):
            f = torch.randn if normal else torch.rand
            return f(*shape, device=self.device, generator=generator)

        g, colour = x[:, c.G], x[:, c.BP] - x[:, c.RP]
        move = torch.isfinite(g) & torch.isfinite(colour) & (g < self.g_max)
        g0 = torch.where(move, g, self.g_max)
        target = g0 + rand(len(x), normal=False) * (self.g_max - g0)
        gi, ci = self.cell(target, torch.nan_to_num(colour))
        gi = (gi - self.g0).clamp(0, len(self.count) - 1)
        pick = (rand(len(x), normal=False) * self.count[gi, ci]).long()
        d = self.start[gi, ci] + torch.minimum(pick, self.count[gi, ci] - 1)
        dx, de = self.x[d], self.e[d]
        dg = (dx[:, c.G] - g0)[:, None]
        y, ey = x.clone(), e.clone()
        for b, idx in c.xp.items():
            own, donor = e[:, idx].square().sum(1), de[:, idx].square().sum(1)
            a2 = torch.nan_to_num(1 - own / donor, nan=0.0, neginf=0.0).clamp(0, 1)
            noise = torch.einsum("nij,nj->ni", self.chol[b][d], rand(len(x), len(idx)))
            y[:, idx] = x[:, idx] + a2.sqrt()[:, None] * noise
            ey[:, idx] = (e[:, idx].square() + a2[:, None] * de[:, idx].square()).sqrt()
        for idx, value, own in (
            (c.mags, x[:, c.mags] + dg, e[:, c.mags]),
            (c.astrometry, x[:, c.astrometry] * 10 ** (-0.2 * dg),
             e[:, c.astrometry] * 10 ** (-0.2 * dg)),
        ):  # fmt: skip
            add = (de[:, idx].square() - own.square()).clamp_min(0).sqrt()
            value = value + add * rand(len(x), len(idx))
            y[:, idx] = torch.where(torch.isfinite(dx[:, idx]), value, torch.nan)
            ey[:, idx] = torch.maximum(own, de[:, idx])
        y[:, c.G], ey[:, c.G] = dx[:, c.G], de[:, c.G]  # G is the donor's, no noise
        return torch.where(move[:, None], y, x), torch.where(move[:, None], ey, e)
