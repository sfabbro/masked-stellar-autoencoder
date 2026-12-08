"""Per-star E(B-V) labels from every colour of the star's SED.

Successor of ``reddening_labels.py`` (one colour, BP-RP). No stellar model and
no Galactic model: intrinsic colours, the reddening vector and every noise term
are fitted to the data. Per star the observed colours are

    c_j = m_j - m_G = c0_j(theta_s) + k_j(x) E + n_j,      j = 1..J

with theta_s the star's spectroscopic labels (Teff, log g, [Fe/H]) on the scale
of its survey s, x its intrinsic BP-RP and E its E(B-V).

1. Intrinsic colours ``c0_j`` (``IntrinsicColours``): a degree-``d`` polynomial
   in (5040/Teff, log g, [Fe/H]) per *label group* (one survey, or the pool of
   the small surveys) and colour, fitted with sigma clipping on calibration stars
   (line-of-sight map E(B-V) < ``max_map_ebv``; the small map value is removed
   with the current reddening vector). One model per survey absorbs the survey's
   own Teff/log g/[Fe/H] scale, so no common-scale map is needed.
2. Reddening vector (``ReddeningVector``): k_j(x) = r(x) rho_j(x), where
   r(x) = R_BP(x) - R_RP(x) is the Casagrande et al. (2021) E(BP-RP)/E(B-V)
   (the scale anchor: E stays on the SFD scale of that law) and
   rho_j(x) = a_j + b_j (x - 1) is the fitted ratio E(c_j)/E(BP-RP)
   (rho_BP - rho_RP = 1 exactly). The ratios are fitted by instrumental variables
   (two-stage least squares): regressor u = E(BP-RP)/r(x) of the star, instrument
   the map E(B-V), whose errors are independent of the star's photometry and
   labels, so the noise of u does not bias the slopes.
3. Noise (``NoiseModel``), fitted on calibration stars where E is known:
       C = Cphot + diag(tau_j(Teff)^2) + A Sigma_theta A^T,
   Cphot from the quoted band errors times a fitted scale kappa_b (colours share
   the G error); tau_j an intrinsic scatter per colour and Teff bin; A the
   Jacobian dc0/dtheta and Sigma_theta = diag((lambda_gp e_p)^2 + sigma_gp^2) a
   fitted label noise per group g and parameter p (quoted error e_p times a
   scale, plus a floor). Label noise moves all colours together (along A),
   intrinsic scatter does not, so the two are separable with >= 3 colours.
4. Per star (``gls_ebv``): generalised least squares
       E = k^T C^-1 r / k^T C^-1 k,  sigma_E^2 = 1 / k^T C^-1 k,
   r = c - c0, with chi^2 = r^T C^-1 r - E^2 / sigma_E^2 on n_colours - 1 dof.
   When chi^2 has p < ``reject_p`` the colour with the largest standardised
   residual is dropped once and the fit repeated (flag ``FLAG_REJECTED``).

Several records of one star (independent spectra) are averaged in colour space
before step 4 (``combine_records``); the photometric and intrinsic terms are
counted once.

Values may be negative for unreddened stars (noise kept unbiased). Stars whose
labels fall outside the calibration cover of their group get NaN.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .reddening_labels import _design, extinction_coefficients

LABELS = ("teff", "logg", "fe_h")
FD_STEPS = (50.0, 0.1, 0.1)  # finite-difference steps for dc0/dtheta
FLAG_REJECTED = 1  # one colour rejected as an outlier
FLAG_CHI2 = 2  # chi^2 still has p < reject_p after the rejection
FLAG_POOLED = 4  # labels outside the group's cover: pooled model used
FLAG_FEW_COLOURS = 8  # fewer than min_colours colours


def bprp_ratio(x: np.ndarray) -> np.ndarray:
    """E(BP-RP)/E(B-V) of Casagrande et al. (2021) at intrinsic BP-RP x."""
    return extinction_coefficients(np.asarray(x, "f8"))[:, 0]


# ---------------------------------------------------------------------------
# Reddening vector
# ---------------------------------------------------------------------------


@dataclass
class ReddeningVector:
    """k_j(x) = r(x) (a_j + b_j (x - 1)); colours ``m_j - m_ref``."""

    a: np.ndarray  # (J,)
    b: np.ndarray  # (J,)
    i_bp: int
    i_rp: int

    @classmethod
    def initial(cls, n_colours: int, i_bp: int, i_rp: int) -> ReddeningVector:
        a = np.zeros(n_colours)
        a[i_bp], a[i_rp] = 0.5, -0.5  # BP-RP exact; G-relative split refined by fit
        return cls(a, np.zeros(n_colours), i_bp, i_rp)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, "f8")
        return bprp_ratio(x)[:, None] * (
            self.a[None] + self.b[None] * (x[:, None] - 1.0)
        )


def fit_reddening_vector(
    excess: np.ndarray, x: np.ndarray, instrument: np.ndarray, i_bp: int, i_rp: int,
    *, clip: float = 4.0, iterations: int = 5, min_stars: int = 200,
) -> tuple[ReddeningVector, dict]:  # fmt: skip
    """Two-stage least squares for rho_j(x) = a_j + b_j (x - 1).

    ``excess`` (N, J) = c - c0, ``x`` intrinsic BP-RP, ``instrument`` the map
    E(B-V) of the stars (use reddened stars, e.g. map 0.05-1.5). Per colour:
    y = excess_j / r(x), X = [u, u (x-1)], Z = [z, z (x-1)] with
    u = (excess_BP - excess_RP) / r(x); beta = (Z^T X)^-1 Z^T y, refitted after
    clipping |y - X beta| > clip * NMAD. Colours with < ``min_stars`` stars keep
    rho = NaN (unused).
    """
    excess = np.asarray(excess, "f8")
    x = np.asarray(x, "f8")
    z = np.asarray(instrument, "f8")
    n, n_col = excess.shape
    r = bprp_ratio(x)
    u = (excess[:, i_bp] - excess[:, i_rp]) / r
    base = np.isfinite(u) & np.isfinite(z) & np.isfinite(x)
    a = np.full(n_col, np.nan)
    b = np.full(n_col, np.nan)
    info: dict = {"n": {}}
    for j in range(n_col):
        y = excess[:, j] / r
        ok = base & np.isfinite(y)
        if ok.sum() < min_stars:
            continue
        X = np.column_stack([u[ok], u[ok] * (x[ok] - 1.0)])
        Z = np.column_stack([z[ok], z[ok] * (x[ok] - 1.0)])
        yy = y[ok]
        keep = np.ones(len(yy), bool)
        beta = np.zeros(2)
        for _ in range(iterations):
            beta = np.linalg.solve(Z[keep].T @ X[keep], Z[keep].T @ yy[keep])
            res = yy - X @ beta
            s = 1.4826 * np.median(np.abs(res[keep] - np.median(res[keep])))
            new = np.abs(res) < clip * max(s, 1e-6)
            if (new == keep).all():
                break
            keep = new
        a[j], b[j] = beta
        info["n"][j] = int(keep.sum())
    # BP-RP exactly 1 by construction of u (up to clipping); enforce it.
    shift_a = (a[i_bp] - a[i_rp]) - 1.0
    shift_b = b[i_bp] - b[i_rp]
    a[i_rp] += shift_a
    b[i_rp] += shift_b
    return ReddeningVector(a, b, i_bp, i_rp), info


# ---------------------------------------------------------------------------
# Intrinsic colours
# ---------------------------------------------------------------------------

COVER_TEFF = np.arange(3000.0, 10001.0, 100.0)
COVER_LOGG = np.arange(-0.5, 5.51, 0.25)


@dataclass
class IntrinsicColours:
    """Polynomial intrinsic colours per label group (row 0 = pooled)."""

    groups: list[str]  # groups[0] == "_pooled"
    coef: np.ndarray  # (G, J, n_terms), NaN rows for colours not fitted
    degree: int
    covered: np.ndarray  # (G, n_teff, n_logg) bool
    feh_range: np.ndarray  # (G, 2)
    scatter: np.ndarray  # (G, J) robust residual scatter of the calibration fit
    n_cal: np.ndarray  # (G, J) calibration stars kept

    def inside(self, teff, logg, feh, group) -> np.ndarray:
        teff, logg, feh = (np.asarray(v, "f8") for v in (teff, logg, feh))
        group = np.asarray(group, "i8")
        ok = np.isfinite(teff) & np.isfinite(logg) & np.isfinite(feh) & (teff > 0)
        ok &= (group >= 0) & (group < len(self.groups))
        g = np.where(ok, group, 0)
        ok &= (feh >= self.feh_range[g, 0]) & (feh <= self.feh_range[g, 1])
        i = np.searchsorted(COVER_TEFF, teff, side="right") - 1
        k = np.searchsorted(COVER_LOGG, logg, side="right") - 1
        ok &= (
            (i >= 0) & (i < len(COVER_TEFF) - 1) & (k >= 0) & (k < len(COVER_LOGG) - 1)
        )
        out = np.zeros(len(teff), bool)
        out[ok] = self.covered[g[ok], i[ok], k[ok]]
        return out

    def resolve_group(self, teff, logg, feh, group) -> tuple[np.ndarray, np.ndarray]:
        """Group used per star (own, else pooled, else -1) and a pooled flag."""
        group = np.asarray(group, "i8")
        own = self.inside(teff, logg, feh, group)
        pooled = ~own & self.inside(teff, logg, feh, np.zeros_like(group))
        used = np.where(own, group, np.where(pooled, 0, -1))
        return used, pooled

    def predict(self, teff, logg, feh, group) -> np.ndarray:
        """(N, J) intrinsic colours for the given (already resolved) groups."""
        teff, logg, feh = (np.asarray(v, "f8") for v in (teff, logg, feh))
        group = np.asarray(group, "i8")
        out = np.full((len(teff), self.coef.shape[1]), np.nan)
        for g in np.unique(group[group >= 0]):
            m = group == g
            out[m] = _design(teff[m], logg[m], feh[m], self.degree) @ self.coef[g].T
        return out

    def jacobian(self, teff, logg, feh, group) -> np.ndarray:
        """(N, J, 3) dc0/d(Teff, log g, [Fe/H]) by forward differences."""
        args = [np.asarray(v, "f8") for v in (teff, logg, feh)]
        c0 = self.predict(*args, group)
        jac = np.empty(c0.shape + (3,))
        for p, step in enumerate(FD_STEPS):
            moved = [a.copy() for a in args]
            moved[p] = moved[p] + step
            jac[..., p] = (self.predict(*moved, group) - c0) / step
        return jac


def fit_intrinsic_colours(
    colours: np.ndarray, teff, logg, feh, group: np.ndarray, groups: list[str],
    map_ebv: np.ndarray, vector: ReddeningVector, *, max_map_ebv: float = 0.02,
    degree: int = 4, clip: float = 3.0, iterations: int = 5, min_per_cell: int = 20,
    min_group_stars: int = 2000, terms_per_param: int = 10,
) -> IntrinsicColours:  # fmt: skip
    """Fit c0 per group and colour on calibration stars (map < max_map_ebv).

    ``group`` holds indices into ``groups`` (index 0 must be ``"_pooled"``; the
    pooled model is fitted on the calibration stars of every group). A group with
    fewer than ``min_group_stars`` calibration stars gets no model of its own
    (its stars fall back to the pooled one). A colour needs
    ``terms_per_param`` x n_terms stars, otherwise its row stays NaN.
    """
    if groups[0] != "_pooled":
        raise ValueError("groups[0] must be '_pooled'")
    colours = np.asarray(colours, "f8")
    teff, logg, feh, map_ebv = (np.asarray(v, "f8") for v in (teff, logg, feh, map_ebv))
    group = np.asarray(group, "i8")
    n_col = colours.shape[1]
    n_terms = _design(teff[:1], logg[:1], feh[:1], degree).shape[1]
    G = len(groups)
    coef = np.full((G, n_col, n_terms), np.nan)
    covered = np.zeros((G, len(COVER_TEFF) - 1, len(COVER_LOGG) - 1), bool)
    feh_range = np.tile([np.inf, -np.inf], (G, 1))
    scatter = np.full((G, n_col), np.nan)
    n_cal = np.zeros((G, n_col), "i8")
    cal = np.isfinite(teff) & np.isfinite(logg) & np.isfinite(feh) & (teff > 0)
    cal &= np.isfinite(map_ebv) & (map_ebv >= 0) & (map_ebv < max_map_ebv)
    # Remove the small map reddening; x from observed BP-RP is close enough here.
    x0 = colours[:, vector.i_bp] - colours[:, vector.i_rp]
    k = vector(np.where(np.isfinite(x0), x0, 1.0))
    y_all = colours - np.nan_to_num(k) * map_ebv[:, None]
    for g in range(G):
        sel = cal if g == 0 else cal & (group == g)
        if g > 0 and sel.sum() < min_group_stars:
            continue
        kept_any = np.zeros(len(teff), bool)
        for j in range(n_col):
            use = sel & np.isfinite(y_all[:, j])
            if use.sum() < terms_per_param * n_terms:
                continue
            X = _design(teff[use], logg[use], feh[use], degree)
            y = y_all[use, j]
            keep = np.ones(len(y), bool)
            beta = np.zeros(n_terms)
            for _ in range(iterations):
                beta, *_ = np.linalg.lstsq(X[keep], y[keep], rcond=None)
                res = y - X @ beta
                s = 1.4826 * np.median(np.abs(res[keep] - np.median(res[keep])))
                new = np.abs(res) < clip * max(s, 1e-4)
                if (new == keep).all():
                    break
                keep = new
            coef[g, j] = beta
            scatter[g, j] = s
            n_cal[g, j] = int(keep.sum())
            idx = np.flatnonzero(use)
            kept_any[idx[keep]] = True
        if not kept_any.any():
            continue
        n, _, _ = np.histogram2d(
            teff[kept_any], logg[kept_any], bins=[COVER_TEFF, COVER_LOGG]
        )
        covered[g] = n >= min_per_cell
        feh_range[g] = np.percentile(feh[kept_any], [0.1, 99.9])
    return IntrinsicColours(
        list(groups), coef, degree, covered, feh_range, scatter, n_cal
    )


# ---------------------------------------------------------------------------
# Magnitude terms (photometric non-linearity, saturation onset)
# ---------------------------------------------------------------------------

MAG_KNOTS = np.arange(10.0, 21.01, 1.0)
MAG_ANCHOR = 16.0
# A fitted offset larger than this is a failed band (saturation, wrong photometry),
# not a smooth non-linearity: the colour is masked there instead of corrected (v7.1
# local test: SDSS u +1.1 mag at u <= 14, PS1 and CatWISE terms <= 0.06 mag).
MAG_MAX_ABS = 0.1


@dataclass
class MagnitudeTerms:
    """delta_j(m): piecewise-linear offset of colour j in its own band magnitude m,
    zero at ``MAG_ANCHOR`` and constant beyond the end knots. Observed colours are
    corrected as c_j - delta_j(m_j) before every other step."""

    knots: np.ndarray  # (K,)
    values: np.ndarray  # (J, K)
    max_abs: float = MAG_MAX_ABS

    @classmethod
    def zeros(cls, n_colours: int, knots=MAG_KNOTS) -> MagnitudeTerms:
        k = np.asarray(knots, "f8")
        return cls(k, np.zeros((n_colours, len(k))))

    def __call__(self, band_mags: np.ndarray) -> np.ndarray:
        m = np.asarray(band_mags, "f8")
        out = np.zeros(m.shape)
        for j in range(m.shape[1]):
            ok = np.isfinite(m[:, j])
            out[ok, j] = np.interp(m[ok, j], self.knots, self.values[j])
        return out

    def correct(self, colours: np.ndarray, band_mags: np.ndarray) -> np.ndarray:
        """colours - delta, NaN where |delta| > max_abs (band unusable there)."""
        d = self(band_mags)
        out = np.asarray(colours, "f8") - d
        out[np.abs(d) > self.max_abs] = np.nan
        return out


def _hats(m: np.ndarray, knots: np.ndarray) -> np.ndarray:
    """(N, K) piecewise-linear basis (clamped beyond the end knots)."""
    m = np.clip(m, knots[0], knots[-1])
    eye = np.eye(len(knots))
    return np.stack([np.interp(m, knots, eye[i]) for i in range(len(knots))], axis=1)


def fit_magnitude_terms(
    resid: np.ndarray, band_mags: np.ndarray, knots=MAG_KNOTS, *,
    anchor: float = MAG_ANCHOR, clip: float = 4.0, iterations: int = 5,
    min_weight: float = 200.0,
) -> MagnitudeTerms:  # fmt: skip
    """Robust least squares of calibration residuals on the hat basis, per colour.
    Knots with total basis weight < ``min_weight`` stars are not fitted (their value
    is interpolated from the fitted ones, constant beyond them); the curve is then
    shifted to zero at ``anchor`` (a constant is the intrinsic-colour zero point's)."""
    knots = np.asarray(knots, "f8")
    resid = np.asarray(resid, "f8")
    band_mags = np.asarray(band_mags, "f8")
    vals = np.zeros((resid.shape[1], len(knots)))
    for j in range(resid.shape[1]):
        ok = np.isfinite(resid[:, j]) & np.isfinite(band_mags[:, j])
        if ok.sum() < min_weight:
            continue
        H = _hats(band_mags[ok, j], knots)
        live = H.sum(0) >= min_weight
        if live.sum() < 2:
            continue
        Hl, y = H[:, live], resid[ok, j]
        keep = np.ones(len(y), bool)
        beta = np.zeros(live.sum())
        for _ in range(iterations):
            beta, *_ = np.linalg.lstsq(Hl[keep], y[keep], rcond=None)
            r = y - Hl @ beta
            sc = 1.4826 * np.median(np.abs(r[keep] - np.median(r[keep])))
            new = np.abs(r) < clip * max(sc, 1e-4)
            if (new == keep).all():
                break
            keep = new
        v = np.interp(knots, knots[live], beta)
        vals[j] = v - np.interp(anchor, knots, v)
    return MagnitudeTerms(knots, vals)


@dataclass
class BlendShift:
    """Mean colour shift from neighbours' light: delta_j = sum_k a_jk f_k (signed),
    fitted on calibration stars; colours are corrected as c_j - delta_j. The scatter
    left about it is the noise model's blending variance."""

    coef: np.ndarray  # (J, F)

    def __call__(self, blend) -> np.ndarray:
        f = np.nan_to_num(np.asarray(blend, "f8"), nan=0.0)
        return f @ self.coef.T


def fit_blend_shift(
    resid: np.ndarray, blend: np.ndarray, *, clip: float = 4.0, iterations: int = 5,
    min_blended: int = 200, f_min: float = 1e-3,
) -> BlendShift:  # fmt: skip
    """Robust least squares (no intercept) of calibration residuals on the blend
    features, per colour, over stars with any feature above ``f_min`` (the
    unblended ones carry no information on a and only add noise to the clip)."""
    resid = np.asarray(resid, "f8")
    f = np.nan_to_num(np.asarray(blend, "f8"), nan=0.0)
    coef = np.zeros((resid.shape[1], f.shape[1]))
    hit = f.max(axis=1) > f_min
    for j in range(resid.shape[1]):
        ok = hit & np.isfinite(resid[:, j])
        if ok.sum() < min_blended:
            continue
        X, y = f[ok], resid[ok, j]
        keep = np.ones(len(y), bool)
        beta = np.zeros(f.shape[1])
        for _ in range(iterations):
            beta, *_ = np.linalg.lstsq(X[keep], y[keep], rcond=None)
            r = y - X @ beta
            sc = 1.4826 * np.median(np.abs(r[keep] - np.median(r[keep])))
            new = np.abs(r) < clip * max(sc, 1e-4)
            if (new == keep).all():
                break
            keep = new
        coef[j] = beta
    return BlendShift(coef)


# ---------------------------------------------------------------------------
# Noise model
# ---------------------------------------------------------------------------

TAU_EDGES = np.arange(3000.0, 10001.0, 250.0)
LABEL_NOISE_INIT = (30.0, 0.05, 0.03)  # Teff K, log g dex, [Fe/H] dex


@dataclass
class NoiseModel:
    """C = Cphot(kappa) + diag(tau(Teff)^2 + blend^2) + A Sigma_theta A^T.

    blend_j = sum_k b_jk f_k: contamination by neighbours, with f_k the star's
    flux-weighted neighbour features (``blend`` arrays, e.g. sum of
    10^(-0.4 dG) exp(-sep^2 / 2 s_k^2) at a few scales s_k). Label-noise floor
    sigma_gp exp(s_gp (theta - 0.9)), theta = 5040 / Teff of the record.
    """

    kappa: np.ndarray  # (B,) scale on quoted band errors
    tau: np.ndarray  # (J, n_bins) intrinsic scatter per colour and Teff bin
    lam: np.ndarray  # (G, 3) scale on quoted label errors
    sig: np.ndarray  # (G, 3) label-noise floor
    ref: int  # index of the reference band (G)
    colour_band: np.ndarray  # (J,) band index of each colour's first band
    edges: np.ndarray = field(default_factory=lambda: TAU_EDGES.copy())
    # error floor of the reference band (common to every colour; quoted Gaia G
    # errors omit the calibration floor, which a scale cannot model)
    ref_floor: float = 1e-3
    blend_b: np.ndarray | None = None  # (J, F) blending amplitudes (mag per unit f)
    sig_slope: np.ndarray | None = None  # (G, 3) d log sigma / d theta

    @classmethod
    def initial(cls, n_bands, colour_band, ref, n_groups) -> NoiseModel:
        J = len(colour_band)
        return cls(
            np.ones(n_bands), np.full((J, len(TAU_EDGES) - 1), 0.02),
            np.ones((n_groups, 3)), np.tile(LABEL_NOISE_INIT, (n_groups, 1)),
            ref, np.asarray(colour_band, "i8"),
        )  # fmt: skip

    def teff_bin(self, teff) -> np.ndarray:
        k = np.searchsorted(self.edges, np.asarray(teff, "f8"), side="right") - 1
        return np.clip(k, 0, len(self.edges) - 2)

    def covariance(self, errs, teff, jac, e_lab, group, blend=None) -> np.ndarray:
        """(N, J, J) colour covariance. ``jac`` (N, J, 3); ``e_lab`` (N, 3);
        ``blend`` (N, F) neighbour features or None."""
        return _covariance_np(self, errs, teff, jac, e_lab, group, blend)

    def label_var(self, group, e_lab, teff) -> np.ndarray:
        """(N, 3) label-noise variance of records."""
        g = np.asarray(group, "i8")
        slope = None if self.sig_slope is None else self.sig_slope[g]
        return _label_var(self.lam[g], self.sig[g], e_lab, teff, slope)

    def blend_sd(self, blend) -> np.ndarray | None:
        """(N, J) blending standard deviation, or None."""
        if blend is None or self.blend_b is None:
            return None
        f = np.nan_to_num(np.asarray(blend, "f8"), nan=0.0)
        return f @ self.blend_b.T


def _label_var(lam, sig, e_lab, teff=None, slope=None):
    e = np.nan_to_num(np.asarray(e_lab, "f8"), nan=0.0)
    if slope is not None and teff is not None:
        th = 5040.0 / np.asarray(teff, "f8")[:, None] - 0.9
        sig = sig * np.exp(np.asarray(slope) * np.nan_to_num(th))
    return (lam * e) ** 2 + sig**2


def _covariance_np(nm: NoiseModel, errs, teff, jac, e_lab, group, blend=None):
    errs = np.asarray(errs, "f8")
    e_c = nm.kappa[nm.colour_band][None] * errs[:, nm.colour_band]
    e_r2 = (nm.kappa[nm.ref] * np.nan_to_num(errs[:, nm.ref])) ** 2 + nm.ref_floor**2
    C = e_r2[:, None, None] * np.ones((1, len(nm.colour_band), len(nm.colour_band)))
    idx = np.arange(len(nm.colour_band))
    tau = nm.tau[:, nm.teff_bin(teff)].T  # (N, J)
    C[:, idx, idx] += np.nan_to_num(e_c) ** 2 + tau**2
    bsd = nm.blend_sd(blend)
    if bsd is not None:
        C[:, idx, idx] += bsd**2
    var = nm.label_var(group, e_lab, teff)  # (N, 3)
    A = np.nan_to_num(jac)
    C += np.einsum("njp,np,nkp->njk", A, var, A)
    return C


# Start well inside the identifiable range: with b = exp(theta) the variance
# gradient scales as b^2, so a tiny start (1e-3 in the first v7.2 test) never moves.
BLEND_INIT = 0.05
BLEND_PRIORITY_F = 0.01  # noise-fit sample keeps every star with max f above this


def fit_noise_model(
    nm: NoiseModel, resid: np.ndarray, errs, teff, jac, e_lab, group, *,
    blend=None, max_stars: int = 200_000, seed: int = 0,
    prior_log_scale: float = 1.0, max_iter: int = 200,
) -> tuple[NoiseModel, dict]:  # fmt: skip
    """Maximum likelihood of calibration residuals r ~ N(0, C) (missing colours
    marginalised exactly). Weak log-normal priors (sd ``prior_log_scale``) on
    kappa and lambda around 1 keep weakly identified scales finite. With ``blend``
    (N, F) the blending amplitudes b (J, F) >= 0 are fitted too; a sampled subset
    rich in blended stars would be ideal, but the calibration stars are used as
    drawn (blended ones are rare and take what weight they have)."""
    import torch

    rng = np.random.default_rng(seed)
    n = len(resid)
    if n > max_stars:
        # blended stars are rare among calibration stars: keep them all, fill at random
        pri = np.zeros(n, bool)
        if blend is not None:
            pri = np.nan_to_num(np.asarray(blend, "f8")).max(axis=1) > BLEND_PRIORITY_F
            if pri.sum() > max_stars // 2:
                pri[
                    rng.choice(
                        np.flatnonzero(pri), pri.sum() - max_stars // 2, replace=False
                    )
                ] = False
        rest = np.flatnonzero(~pri)
        fill = rng.choice(rest, size=max_stars - int(pri.sum()), replace=False)
        take = np.sort(np.concatenate([np.flatnonzero(pri), fill]))
    else:
        take = np.arange(n)
    dt = torch.float64
    r = torch.as_tensor(np.nan_to_num(resid[take]), dtype=dt)
    m = torch.as_tensor(np.isfinite(resid[take]), dtype=dt)
    E = torch.as_tensor(np.nan_to_num(np.asarray(errs, "f8")[take]), dtype=dt)
    A = torch.as_tensor(np.nan_to_num(jac[take]), dtype=dt)
    el = torch.as_tensor(
        np.nan_to_num(np.asarray(e_lab, "f8")[take], nan=0.0), dtype=dt
    )
    g = torch.as_tensor(np.asarray(group, "i8")[take])
    tb = torch.as_tensor(nm.teff_bin(np.asarray(teff)[take]))
    th = torch.as_tensor(
        np.nan_to_num(5040.0 / np.asarray(teff, "f8")[take] - 0.9)[:, None], dtype=dt
    )
    if blend is not None:
        F = np.asarray(blend, "f8").shape[1]
        fb = torch.as_tensor(
            np.nan_to_num(np.asarray(blend, "f8")[take], nan=0.0), dtype=dt
        )
    else:
        F, fb = 0, None
    cb = torch.as_tensor(nm.colour_band)
    J = len(nm.colour_band)
    # only parameters with data are fitted
    used_g = np.unique(np.asarray(group)[take])
    used_b = np.unique(np.concatenate([nm.colour_band, [nm.ref]]))
    p = {
        "log_kappa": torch.tensor(np.log(nm.kappa), dtype=dt, requires_grad=True),
        "log_tau": torch.tensor(np.log(nm.tau), dtype=dt, requires_grad=True),
        "log_lam": torch.tensor(np.log(nm.lam), dtype=dt, requires_grad=True),
        "log_sig": torch.tensor(np.log(nm.sig), dtype=dt, requires_grad=True),
        "log_floor": torch.tensor(np.log(nm.ref_floor), dtype=dt, requires_grad=True),
        "sig_slope": torch.tensor(
            nm.sig_slope if nm.sig_slope is not None else np.zeros(nm.sig.shape),
            dtype=dt, requires_grad=True,
        ),
    }  # fmt: skip
    if F:
        b0 = nm.blend_b if nm.blend_b is not None else np.full((J, F), BLEND_INIT)
        p["log_blend"] = torch.tensor(np.log(b0), dtype=dt, requires_grad=True)
    eye = torch.eye(J, dtype=dt)
    mm = m[:, :, None] * m[:, None, :]
    bad_rows = [0]

    def nll():
        kap = p["log_kappa"].exp()
        e_c = kap[cb][None] * E[:, cb]
        e_r2 = (kap[int(nm.ref)] * E[:, int(nm.ref)]) ** 2 + p["log_floor"].exp() ** 2
        C = e_r2[:, None, None] * torch.ones(1, J, J, dtype=dt)
        tau = p["log_tau"].exp()[:, tb].T
        diag = e_c**2 + tau**2
        if F:
            diag = diag + (fb @ p["log_blend"].exp().T) ** 2
        C = C + torch.diag_embed(diag)
        sig = p["log_sig"].exp()[g] * torch.exp(p["sig_slope"][g] * th)
        var = (p["log_lam"].exp()[g] * el) ** 2 + sig**2
        C = C + torch.einsum("njp,np,nkp->njk", A, var, A)
        C = C * mm + eye * (1 - m)[:, None, :]
        L, info = torch.linalg.cholesky_ex(C)
        good = (
            info == 0
        )  # numerically singular C (e.g. an extreme label error): skipped
        bad_rows[0] = int((~good).sum())
        L = torch.where(good[:, None, None], L, eye)
        z = torch.cholesky_solve(r[:, :, None], L)[..., 0]
        quad = (r * z).sum(1)
        logdet = 2 * torch.log(torch.diagonal(L, dim1=1, dim2=2)).sum(1)
        out = 0.5 * ((quad + logdet) * good).sum() / good.sum().clamp(min=1)
        prior = (p["log_kappa"][used_b] ** 2).sum() + (p["log_lam"][used_g] ** 2).sum()
        return out + 0.5 * prior / (prior_log_scale**2 * len(r))

    opt = torch.optim.LBFGS(
        list(p.values()), lr=1.0, max_iter=max_iter, line_search_fn="strong_wolfe"
    )

    def closure():
        opt.zero_grad()
        loss = nll()
        loss.backward()
        return loss

    with torch.no_grad():
        start = float(nll())
    opt.step(closure)
    with torch.no_grad():
        end = float(nll())
    out = NoiseModel(
        p["log_kappa"].exp().detach().numpy(), p["log_tau"].exp().detach().numpy(),
        p["log_lam"].exp().detach().numpy(), p["log_sig"].exp().detach().numpy(),
        nm.ref, nm.colour_band, nm.edges, float(p["log_floor"].detach().exp()),
        p["log_blend"].detach().exp().numpy() if F else None,
        p["sig_slope"].detach().numpy(),
    )  # fmt: skip
    # Teff bins without calibration stars keep their initial tau; report them.
    filled = np.zeros_like(nm.tau, bool)
    tbn = nm.teff_bin(np.asarray(teff)[take])
    for j in range(J):
        filled[j, np.unique(tbn[np.isfinite(resid[take, j])])] = True
    return out, {"nll_start": start, "nll_end": end, "n_stars": int(len(r)),
                 "n_not_positive_definite": bad_rows[0],
                 "tau_bins_with_data": filled.tolist()}  # fmt: skip


# ---------------------------------------------------------------------------
# Per-star estimate
# ---------------------------------------------------------------------------


def _gls(r, k, C, m):
    """Batched GLS on masked colours. Returns E, sigma, chi2, dof, std resid."""
    J = r.shape[1]
    eye = np.eye(J)
    mm = m[:, :, None] & m[:, None, :]
    Cm = np.where(mm, C, 0.0) + eye * (~m)[:, None, :]
    rm = np.where(m, r, 0.0)
    km = np.where(m, k, 0.0)
    w_r = np.linalg.solve(Cm, rm[..., None])[..., 0]
    w_k = np.linalg.solve(Cm, km[..., None])[..., 0]
    F = (km * w_k).sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        E = (km * w_r).sum(1) / F
        sig = 1.0 / np.sqrt(F)
    res = rm - km * np.nan_to_num(E)[:, None]
    chi2 = (res * np.linalg.solve(Cm, res[..., None])[..., 0]).sum(1)
    dof = m.sum(1) - 1
    std = np.where(m, res / np.sqrt(np.diagonal(Cm, axis1=1, axis2=2)), 0.0)
    return E, sig, chi2, dof, std


def gls_ebv(
    r: np.ndarray, k: np.ndarray, C: np.ndarray, *, reject_p: float = 1e-3,
    min_colours: int = 2,
) -> dict[str, np.ndarray]:  # fmt: skip
    """E(B-V), sigma, chi^2, dof and flags per star; one outlier colour may be
    rejected (p of chi^2 < ``reject_p``, at least 3 colours)."""
    from scipy.stats import chi2 as chi2_dist

    r = np.asarray(r, "f8")
    k = np.asarray(k, "f8")
    m = np.isfinite(r) & np.isfinite(k) & (k != 0)
    n_col = m.sum(1)
    flags = np.zeros(len(r), "i4")
    rej = np.full(len(r), -1, "i2")
    E, sig, chi2, dof, std = _gls(r, k, C, m)
    p = chi2_dist.sf(chi2, np.maximum(dof, 1))
    bad = (p < reject_p) & (n_col >= 3)
    if bad.any():
        m2 = m.copy()
        worst = np.argmax(np.abs(std[bad]), axis=1)
        m2[np.flatnonzero(bad), worst] = False
        rej[np.flatnonzero(bad)] = worst
        E2, s2, c2, d2, _ = _gls(r[bad], k[bad], C[bad], m2[bad])
        E[bad], sig[bad], chi2[bad], dof[bad] = E2, s2, c2, d2
        m[bad] = m2[bad]
        flags[bad] |= FLAG_REJECTED
        p2 = chi2_dist.sf(c2, np.maximum(d2, 1))
        flags[np.flatnonzero(bad)[p2 < reject_p]] |= FLAG_CHI2
    few = m.sum(1) < min_colours
    E[few] = np.nan
    sig[few] = np.nan
    flags[few] |= FLAG_FEW_COLOURS
    res = r - k * np.nan_to_num(E)[:, None]
    std_resid = np.where(m, res / np.sqrt(np.diagonal(C, axis1=1, axis2=2)), np.nan)
    return {"ebv": E, "e_ebv": sig, "chi2": chi2, "dof": dof, "flags": flags,
            "n_colours": m.sum(1).astype("i2"), "std_resid": std_resid.astype("f4"),
            "rejected_colour": rej}  # fmt: skip


def combine_records(
    c0: np.ndarray, label_cov: np.ndarray, star: np.ndarray, n_star: int
):
    """Average intrinsic colours of several records per star.

    ``c0`` (R, J), ``label_cov`` (R, J, J) label-noise covariance of each record in
    colour space, ``star`` (R,) star index. Weights per record and colour are
    1 / var_j (records independent), normalised per colour. Returns c0 (S, J) and
    its label covariance (S, J, J) = sum_r w_rj w_rk L_r,jk.
    """
    c0 = np.asarray(c0, "f8")
    ok = np.isfinite(c0)
    var = np.diagonal(label_cov, axis1=1, axis2=2)
    w = np.where(ok, 1.0 / np.maximum(var, 1e-12), 0.0)
    wsum = np.zeros((n_star, c0.shape[1]))
    np.add.at(wsum, star, w)
    with np.errstate(invalid="ignore", divide="ignore"):
        w = w / wsum[star]
    out = np.zeros((n_star, c0.shape[1]))
    np.add.at(out, star, w * np.nan_to_num(c0))
    out[wsum == 0] = np.nan
    cov = np.zeros((n_star, c0.shape[1], c0.shape[1]))
    np.add.at(cov, star, w[:, :, None] * w[:, None, :] * np.nan_to_num(label_cov))
    return out, cov


# ---------------------------------------------------------------------------
# Whole model: fit and apply
# ---------------------------------------------------------------------------


@dataclass
class SedReddeningConfig:
    max_map_ebv: float = 0.02  # calibration stars: map E(B-V) below this
    vector_map_range: tuple[float, float] = (0.05, 1.5)  # instrument range for rho
    degree: int = 4
    min_group_stars: int = 2000
    min_per_cell: int = 20
    iterations: int = 3  # intrinsic <-> magnitude terms <-> vector alternations
    magnitude_terms: bool = True
    noise_max_stars: int = 200_000
    reject_p: float = 1e-3
    min_colours: int = 2
    chunk: int = 100_000
    seed: int = 0


@dataclass
class SedReddeningModel:
    bands: list[str]
    ref: int  # reference band index
    colour_band: np.ndarray  # (J,) band index of each colour
    intrinsic: IntrinsicColours
    vector: ReddeningVector
    noise: NoiseModel
    config: SedReddeningConfig
    mag_terms: MagnitudeTerms | None = None
    blend_shift: BlendShift | None = None

    def corrected_colours(self, mags, errs, blend=None) -> np.ndarray:
        """Colours of ``mags`` minus the magnitude terms and the blending shift."""
        mags = np.asarray(mags, "f8")
        colours, _ = make_colours(mags, errs, self.ref)
        if self.mag_terms is not None:
            colours = self.mag_terms.correct(colours, mags[:, self.colour_band])
        if self.blend_shift is not None and blend is not None:
            colours = colours - self.blend_shift(blend)
        return colours

    @property
    def colour_names(self) -> list[str]:
        return [f"{self.bands[b]}-{self.bands[self.ref]}" for b in self.colour_band]

    def to_dict(self) -> dict:
        i, v, n = self.intrinsic, self.vector, self.noise
        return {
            "bands": np.array(self.bands), "ref": self.ref, "colour_band": self.colour_band,
            "groups": np.array(i.groups), "coef": i.coef, "degree": i.degree,
            "covered": i.covered, "feh_range": i.feh_range, "scatter": i.scatter,
            "n_cal": i.n_cal, "rho_a": v.a, "rho_b": v.b, "i_bp": v.i_bp, "i_rp": v.i_rp,
            "kappa": n.kappa, "tau": n.tau, "lam": n.lam, "sig": n.sig, "tau_edges": n.edges,
            "ref_floor": n.ref_floor,
            **({"blend_b": n.blend_b} if n.blend_b is not None else {}),
            **({"sig_slope": n.sig_slope} if n.sig_slope is not None else {}),
            **({"mag_knots": self.mag_terms.knots, "mag_values": self.mag_terms.values}
               if self.mag_terms is not None else {}),
            **({"blend_shift": self.blend_shift.coef} if self.blend_shift is not None else {}),
        }  # fmt: skip

    @classmethod
    def from_dict(
        cls, d, config: SedReddeningConfig | None = None
    ) -> SedReddeningModel:
        cb = np.asarray(d["colour_band"], "i8")
        ref = int(d["ref"])
        intr = IntrinsicColours(
            [str(g) for g in d["groups"]], d["coef"], int(d["degree"]), d["covered"],
            d["feh_range"], d["scatter"], d["n_cal"],
        )  # fmt: skip
        vec = ReddeningVector(d["rho_a"], d["rho_b"], int(d["i_bp"]), int(d["i_rp"]))
        nm = NoiseModel(d["kappa"], d["tau"], d["lam"], d["sig"], ref, cb, d["tau_edges"],
                        float(d["ref_floor"]), d.get("blend_b"), d.get("sig_slope"))  # fmt: skip
        mt = (MagnitudeTerms(np.asarray(d["mag_knots"]), np.asarray(d["mag_values"]))
              if "mag_knots" in d else None)  # fmt: skip
        bs = BlendShift(np.asarray(d["blend_shift"])) if "blend_shift" in d else None
        return cls([str(b) for b in d["bands"]], ref, cb, intr, vec, nm,
                   config or SedReddeningConfig(), mt, bs)  # fmt: skip


def make_colours(mags: np.ndarray, errs: np.ndarray, ref: int):
    """Colours m_b - m_ref for every band b != ref, and their band indices."""
    mags = np.asarray(mags, "f8")
    cb = np.array([b for b in range(mags.shape[1]) if b != ref])
    colours = mags[:, cb] - mags[:, [ref]]
    bad = ~np.isfinite(np.asarray(errs, "f8")[:, cb])
    colours[bad] = np.nan
    return colours, cb


def fit_model(
    mags, errs, bands: list[str], ref: str, teff, logg, feh, e_lab, group,
    groups: list[str], map_ebv, fit_mask, *, bp: str = "gaia_bp", rp: str = "gaia_rp",
    config: SedReddeningConfig | None = None, blend=None, log=print,
) -> tuple[SedReddeningModel, dict]:  # fmt: skip
    """Fit intrinsic colours, reddening vector and noise on record-level rows.

    Every array has one row per label record (the star's photometry repeated).
    ``fit_mask`` selects the rows the fit may use (msa-split FIT stars). ``group``
    indexes ``groups`` (``groups[0] == "_pooled"``). ``blend`` (N, F): neighbour
    contamination features per row (None: no blending term).
    """
    cfg = config or SedReddeningConfig()
    ref_i = bands.index(ref)
    colours, cb = make_colours(mags, errs, ref_i)
    i_bp = int(np.flatnonzero(cb == bands.index(bp))[0])
    i_rp = int(np.flatnonzero(cb == bands.index(rp))[0])
    teff, logg, feh, map_ebv = (np.asarray(a, "f8") for a in (teff, logg, feh, map_ebv))
    group = np.asarray(group, "i8")
    fit = np.asarray(fit_mask, bool)
    vec = ReddeningVector.initial(len(cb), i_bp, i_rp)
    diag: dict = {"iterations": []}
    intr = None
    raw = colours
    band_mags = np.asarray(mags, "f8")[:, cb]
    mt = MagnitudeTerms.zeros(len(cb))
    fb = None if blend is None else np.nan_to_num(np.asarray(blend, "f8"), nan=0.0)
    bs = None if fb is None else BlendShift(np.zeros((len(cb), fb.shape[1])))

    def corrected():
        c = mt.correct(raw, band_mags)
        return c if bs is None else c - bs(fb)

    for it in range(cfg.iterations):
        colours = corrected()
        intr = fit_intrinsic_colours(
            colours[fit], teff[fit], logg[fit], feh[fit], group[fit], groups,
            map_ebv[fit], vec, max_map_ebv=cfg.max_map_ebv, degree=cfg.degree,
            min_per_cell=cfg.min_per_cell, min_group_stars=cfg.min_group_stars,
        )  # fmt: skip
        used, _ = intr.resolve_group(teff, logg, feh, group)
        c0 = intr.predict(teff, logg, feh, used)
        x = c0[:, i_bp] - c0[:, i_rp]
        if cfg.magnitude_terms:
            # backfitting: delta from the raw-colour residuals of calibration stars
            cal_m = fit & (used >= 0) & np.isfinite(map_ebv) & (map_ebv >= 0)
            cal_m &= map_ebv < cfg.max_map_ebv
            xr = np.where(np.isfinite(x[cal_m]), x[cal_m], 1.0)
            unbl = raw if bs is None else raw - bs(fb)
            res_m = unbl[cal_m] - c0[cal_m] - vec(xr) * map_ebv[cal_m, None]
            mt = fit_magnitude_terms(res_m, band_mags[cal_m])
        if bs is not None:
            # backfitting: mean blending shift from the magnitude-corrected residuals
            cal_b = fit & (used >= 0) & np.isfinite(map_ebv) & (map_ebv >= 0)
            cal_b &= map_ebv < cfg.max_map_ebv
            xr = np.where(np.isfinite(x[cal_b]), x[cal_b], 1.0)
            res_b = (
                mt.correct(raw, band_mags)[cal_b]
                - c0[cal_b]
                - vec(xr) * map_ebv[cal_b, None]
            )
            bs = fit_blend_shift(res_b, fb[cal_b])
        colours = corrected()
        lo, hi = cfg.vector_map_range
        red = fit & (used >= 0) & (map_ebv >= lo) & (map_ebv <= hi)
        vec, vinfo = fit_reddening_vector(
            colours[red] - c0[red], x[red], map_ebv[red], i_bp, i_rp
        )
        diag["iterations"].append({"n_reddened": int(red.sum()), "rho_a": vec.a.tolist(),
                                   "rho_b": vec.b.tolist(),
                                   "mag_terms": np.round(mt.values, 4).tolist()})  # fmt: skip
        log(
            f"iteration {it}: {int(red.sum())} reddened stars; rho_a {np.round(vec.a, 3).tolist()}"
        )
    used, pooled = intr.resolve_group(teff, logg, feh, group)
    c0 = intr.predict(teff, logg, feh, used)
    x = c0[:, i_bp] - c0[:, i_rp]
    cal = (
        fit
        & (used >= 0)
        & np.isfinite(map_ebv)
        & (map_ebv >= 0)
        & (map_ebv < cfg.max_map_ebv)
    )
    resid = colours[cal] - c0[cal] - vec(x[cal]) * map_ebv[cal, None]
    jac = intr.jacobian(teff[cal], logg[cal], feh[cal], used[cal])
    nm0 = NoiseModel.initial(len(bands), cb, ref_i, len(groups))
    # clip what the intrinsic fit clipped: > 5 x its scatter in any colour
    s = intr.scatter[used[cal]]
    wild = (np.abs(resid) > 5 * s).any(axis=1)
    bl = None if blend is None else np.asarray(blend, "f8")[cal][~wild]
    nm, ninfo = fit_noise_model(
        nm0, resid[~wild], np.asarray(errs, "f8")[cal][~wild], teff[cal][~wild],
        jac[~wild], np.asarray(e_lab, "f8")[cal][~wild], used[cal][~wild],
        blend=bl, max_stars=cfg.noise_max_stars, seed=cfg.seed,
    )  # fmt: skip
    ninfo["n_calibration"] = int(cal.sum())
    ninfo["n_dropped_wild"] = int(wild.sum())
    diag["noise"] = ninfo
    log(
        f"noise fit: {ninfo['n_stars']} stars, nll {ninfo['nll_start']:.3f} -> {ninfo['nll_end']:.3f}"
    )
    diag["mag_knots"] = mt.knots.tolist()
    if bs is not None:
        diag["blend_shift"] = np.round(bs.coef, 4).tolist()
    return SedReddeningModel(list(bands), ref_i, cb, intr, vec, nm, cfg, mt, bs), diag


def estimate(
    model: SedReddeningModel, mags, errs, teff, logg, feh, e_lab, group, star,
    n_star: int, blend=None,
) -> dict[str, np.ndarray]:  # fmt: skip
    """Per-star E(B-V) from all its records.

    ``mags``/``errs`` (S, B) per star; label arrays per record with ``star`` (R,)
    the star index of each record. Returns per-star arrays (see ``gls_ebv``) plus
    ``ebv_bprp`` / ``e_ebv_bprp`` (BP-RP alone, same noise model), ``x0``
    (intrinsic BP-RP), ``n_records`` and ``pooled`` (every record used the pooled
    model).
    """
    cfg = model.config
    intr, vec, nm = model.intrinsic, model.vector, model.noise
    teff, logg, feh = (np.asarray(a, "f8") for a in (teff, logg, feh))
    e_lab = np.asarray(e_lab, "f8")
    star = np.asarray(star, "i8")
    used, pooled = intr.resolve_group(teff, logg, feh, group)
    order = np.argsort(star, kind="stable")
    star_s = star[order]
    bounds = np.searchsorted(star_s, np.arange(0, n_star + cfg.chunk, cfg.chunk))
    out: dict[str, list] = {}
    J = len(model.colour_band)
    for lo_s, (lo, hi) in enumerate(zip(bounds[:-1], bounds[1:], strict=True)):
        s0 = lo_s * cfg.chunk
        s1 = min(s0 + cfg.chunk, n_star)
        if s1 <= s0:
            break
        rec = order[lo:hi]
        rec = rec[used[rec] >= 0]
        loc = star[rec] - s0
        ns = s1 - s0
        c0 = intr.predict(teff[rec], logg[rec], feh[rec], used[rec])
        jac = intr.jacobian(teff[rec], logg[rec], feh[rec], used[rec])
        var = nm.label_var(used[rec], e_lab[rec], teff[rec])
        Lr = np.einsum("rjp,rp,rkp->rjk", np.nan_to_num(jac), var, np.nan_to_num(jac))
        c0s, Ls = combine_records(c0, Lr, loc, ns)
        n_rec = np.bincount(loc, minlength=ns)
        all_pooled = np.bincount(loc, weights=~pooled[rec], minlength=ns) == 0
        tw = np.bincount(loc, weights=teff[rec], minlength=ns)
        with np.errstate(invalid="ignore", divide="ignore"):
            teff_s = tw / n_rec
        x = c0s[:, vec.i_bp] - c0s[:, vec.i_rp]
        k = vec(np.where(np.isfinite(x), x, 1.0))
        k[~np.isfinite(x)] = np.nan
        e_s = np.asarray(errs[s0:s1], "f8")
        colours = model.corrected_colours(
            mags[s0:s1], e_s, None if blend is None else blend[s0:s1]
        )
        r = colours - c0s
        Cp = _covariance_np(
            nm, e_s, np.nan_to_num(teff_s, nan=5000.0),
            np.zeros((ns, J, 3)), np.zeros((ns, 3)), np.zeros(ns, "i8"),
            None if blend is None else blend[s0:s1],
        )  # fmt: skip
        # _covariance_np adds the group-0 label floor with zero Jacobian: no-op
        C = Cp + Ls
        res = gls_ebv(r, k, C, reject_p=cfg.reject_p, min_colours=cfg.min_colours)
        res["flags"][all_pooled & (n_rec > 0)] |= FLAG_POOLED
        none = n_rec == 0
        for key in ("ebv", "e_ebv"):
            res[key][none] = np.nan
        rb = r[:, vec.i_bp] - r[:, vec.i_rp]
        vb = (
            C[:, vec.i_bp, vec.i_bp]
            + C[:, vec.i_rp, vec.i_rp]
            - 2 * C[:, vec.i_bp, vec.i_rp]
        )
        rr = bprp_ratio(np.where(np.isfinite(x), x, 1.0))
        res["ebv_bprp"] = rb / rr
        res["e_ebv_bprp"] = np.sqrt(vb) / rr
        res["x0"] = x
        res["n_records"] = n_rec.astype("i2")
        for key, v in res.items():
            out.setdefault(key, []).append(v)
    return {k: np.concatenate(v) for k, v in out.items()}
