"""training/reddening_sed.py: multi-colour E(B-V) labels on a synthetic sky.

The sky has a known reddening vector, intrinsic colours, label noise per survey
(one survey on a Teff scale 80 K hotter), photometric error scales and intrinsic
scatter; the fit must recover them and return calibrated E(B-V).
"""

import numpy as np
import pytest

from masked_stellar_autoencoder.training import reddening_sed as R

BANDS = ["gaia_g", "gaia_bp", "gaia_rp", "b_u", "b_g", "b_i", "b_w1"]
# colour coefficients vs (theta-0.9, (theta-0.9)^2, logg-3.5, feh+0.3), per band - G
COEF = {
    "gaia_bp": (0.40, 0.90, 0.20, 0.00, 0.02),
    "gaia_rp": (-0.50, -0.90, -0.10, 0.00, -0.01),
    "b_u": (1.30, 2.60, 1.00, 0.06, 0.25),
    "b_g": (0.55, 1.20, 0.30, 0.02, 0.05),
    "b_i": (-0.70, -1.10, -0.10, -0.01, -0.01),
    "b_w1": (-1.30, -2.20, -0.40, -0.03, -0.02),
}
# true rho_j(x) = a + b (x - 1); BP - RP = 1 exactly
RHO = {
    "gaia_bp": (0.62, -0.04),
    "gaia_rp": (-0.38, -0.04),
    "b_u": (1.45, 0.05),
    "b_g": (0.75, -0.02),
    "b_i": (-0.55, -0.03),
    "b_w1": (-1.05, -0.06),
}
KAPPA_TRUE = {"b_g": 1.4}  # quoted errors of b_g are 1.4x too small
TAU_TRUE = 0.008
SURVEYS = {  # name: (Teff offset, true sigma_teff, quoted e_teff, sigma_logg, sigma_feh)
    "survey_a": (0.0, 60.0, 50.0, 0.10, 0.05),
    "survey_b": (80.0, 100.0, 100.0, 0.15, 0.08),
}


def intrinsic(teff, logg, feh):
    t = 5040.0 / teff - 0.9
    out = {}
    for b, (c, a1, a2, a3, a4) in COEF.items():
        out[b] = c + a1 * t + a2 * t * t + a3 * (logg - 3.5) + a4 * (feh + 0.3)
    return out


def sky(n=40_000, seed=1, missing=0.05, nonlin=None):
    rng = np.random.default_rng(seed)
    teff = rng.uniform(4000, 7000, n)
    logg = np.where(teff < 5200, rng.choice([2.5, 4.6], n), 4.3) + rng.normal(
        0, 0.15, n
    )
    feh = rng.normal(-0.3, 0.35, n)
    low = rng.random(n) < 0.5
    sfd = np.where(low, rng.uniform(0, 0.02, n), rng.uniform(0.05, 1.5, n))
    ebv = sfd * np.where(low, rng.uniform(0.8, 1.0, n), rng.uniform(0.0, 1.0, n))
    c0 = intrinsic(teff, logg, feh)
    x = c0["gaia_bp"] - c0["gaia_rp"]
    r = R.bprp_ratio(x)
    g_true = rng.uniform(10, 17, n)
    mags = np.full((n, len(BANDS)), np.nan)
    errs = np.full((n, len(BANDS)), np.nan)
    errs[:, 0] = 0.002
    mags[:, 0] = g_true + rng.normal(0, 0.002, n)
    for bi, b in enumerate(BANDS[1:], 1):
        e = rng.uniform(0.005, 0.03, n)
        true_e = e * KAPPA_TRUE.get(b, 1.0)
        a, bb = RHO[b]
        k = r * (a + bb * (x - 1.0))
        mags[:, bi] = (
            g_true
            + c0[b]
            + k * ebv
            + rng.normal(0, true_e)
            + rng.normal(0, TAU_TRUE, n)
        )
        if nonlin is not None and b in nonlin:
            mags[:, bi] += nonlin[b](mags[:, bi])
        errs[:, bi] = e
        gone = rng.random(n) < (missing if b.startswith("b_") else 0.0)
        mags[gone, bi] = np.nan
        errs[gone, bi] = np.nan
    survey = rng.integers(0, 2, n)
    names = list(SURVEYS)
    lab_t, lab_g, lab_f = np.empty(n), np.empty(n), np.empty(n)
    e_lab = np.empty((n, 3))
    for s, name in enumerate(names):
        m = survey == s
        off, st, et, sg, sf = SURVEYS[name]
        lab_t[m] = teff[m] + off + rng.normal(0, st, m.sum())
        lab_g[m] = logg[m] + rng.normal(0, sg, m.sum())
        lab_f[m] = feh[m] + rng.normal(0, sf, m.sum())
        e_lab[m] = (et, sg, sf)
    return dict(mags=mags, errs=errs, teff=lab_t, logg=lab_g, feh=lab_f, e_lab=e_lab,
                group=survey + 1, sfd=sfd, ebv=ebv, x=x)  # fmt: skip


GROUPS = ["_pooled", *SURVEYS]
CFG = R.SedReddeningConfig(degree=3, noise_max_stars=20_000, min_group_stars=1000)


@pytest.fixture(scope="module")
def fitted():
    d = sky()
    fit = np.random.default_rng(5).random(len(d["sfd"])) < 0.8
    model, diag = R.fit_model(
        d["mags"], d["errs"], BANDS, "gaia_g", d["teff"], d["logg"], d["feh"],
        d["e_lab"], d["group"], GROUPS, d["sfd"], fit, config=CFG, log=lambda *_: None,
    )  # fmt: skip
    n = len(d["sfd"])
    est = R.estimate(
        model, d["mags"], d["errs"], d["teff"], d["logg"], d["feh"], d["e_lab"],
        d["group"], np.arange(n), n,
    )  # fmt: skip
    return d, fit, model, diag, est


def test_reddening_vector_recovered(fitted):
    d, fit, model, diag, est = fitted
    for j, b in enumerate(model.colour_names):
        band = b.split("-")[0]
        a, bb = RHO[band]
        assert model.vector.a[j] == pytest.approx(a, abs=0.03), band
        assert model.vector.b[j] == pytest.approx(bb, abs=0.06), band
    assert model.vector.a[model.vector.i_bp] - model.vector.a[
        model.vector.i_rp
    ] == pytest.approx(1.0)


def test_instrumental_variables_beat_ols():
    """OLS of excess_j on the noisy BP-RP E is attenuated; 2SLS is not."""
    rng = np.random.default_rng(3)
    n = 30_000
    x = rng.uniform(0.6, 1.6, n)
    sfd = rng.uniform(0.05, 0.4, n)
    E = sfd * rng.uniform(0.2, 1.0, n)
    r = R.bprp_ratio(x)
    noise_t = rng.normal(0, 0.12, n)  # a label (Teff) error moves every colour
    exc = np.column_stack(
        [
            r * 0.6 * E + 0.5 * noise_t,
            r * -0.4 * E - 0.5 * noise_t,
            r * 1.5 * E + 1.2 * noise_t,
        ]
    )
    exc += rng.normal(0, 0.01, exc.shape)
    vec, _ = R.fit_reddening_vector(exc, x, sfd, 0, 1)
    assert vec.a[2] == pytest.approx(1.5, abs=0.05)
    u = (exc[:, 0] - exc[:, 1]) / r
    ols = np.sum(u * exc[:, 2] / r) / np.sum(u * u)
    assert abs(ols - 1.5) > 0.05  # the bias IV removes


def test_ebv_unbiased_per_survey_and_calibrated(fitted):
    d, fit, model, diag, est = fitted
    ok = np.isfinite(est["ebv"]) & ~fit
    res = est["ebv"][ok] - d["ebv"][ok]
    pull = res / est["e_ebv"][ok]
    for g in (1, 2):  # survey_b's 80 K Teff offset is absorbed by its own model
        m = d["group"][ok] == g
        assert abs(np.median(res[m])) < 0.004, g
    nmad = 1.4826 * np.median(np.abs(pull - np.median(pull)))
    assert 0.85 < nmad < 1.15
    assert 0.6 < np.mean(np.abs(pull) < 1) < 0.76
    # all colours beat BP-RP alone
    assert np.median(est["e_ebv"][ok]) < 0.8 * np.median(est["e_ebv_bprp"][ok])


def test_noise_model_recovered(fitted):
    d, fit, model, diag, est = fitted
    nm = model.noise
    assert nm.kappa[BANDS.index("b_g")] == pytest.approx(1.4, rel=0.2)
    assert nm.kappa[BANDS.index("b_i")] == pytest.approx(1.0, rel=0.2)
    sig_a = np.hypot(nm.lam[1, 0] * 50.0, nm.sig[1, 0])
    sig_b = np.hypot(nm.lam[2, 0] * 100.0, nm.sig[2, 0])
    assert sig_a == pytest.approx(60.0, rel=0.3)
    assert sig_b == pytest.approx(100.0, rel=0.3)


def test_pooled_model_would_be_biased(fitted):
    """Without a model per survey the 80 K offset leaks into E (why groups exist)."""
    d, fit, model, diag, est = fitted
    grp = np.zeros_like(d["group"])
    n = len(grp)
    pooled = R.estimate(model, d["mags"], d["errs"], d["teff"], d["logg"], d["feh"],
                        d["e_lab"], grp, np.arange(n), n)  # fmt: skip
    ok = np.isfinite(pooled["ebv"]) & ~fit
    m = ok & (d["group"] == 2)
    b = np.median(pooled["ebv"][m] - d["ebv"][m])
    a = np.median(
        pooled["ebv"][ok & (d["group"] == 1)] - d["ebv"][ok & (d["group"] == 1)]
    )
    assert abs(b - a) > 0.008
    assert (
        pooled["flags"][ok] & R.FLAG_POOLED == 0
    ).all()  # explicitly pooled, not fallback


def test_outlier_colour_rejected(fitted):
    d, fit, model, diag, est = fitted
    n = len(d["sfd"])
    mags = d["mags"].copy()
    hit = np.arange(0, n, 50)
    mags[hit, BANDS.index("b_u")] += 0.5  # a wrong cross-match in one band
    e2 = R.estimate(model, mags, d["errs"], d["teff"], d["logg"], d["feh"], d["e_lab"],
                    d["group"], np.arange(n), n)  # fmt: skip
    ok = np.isfinite(e2["ebv"][hit]) & (np.isfinite(mags[hit, BANDS.index("b_u")]))
    flagged = e2["flags"][hit][ok] & R.FLAG_REJECTED > 0
    assert flagged.mean() > 0.9
    res = e2["ebv"][hit][ok] - d["ebv"][hit][ok]
    assert abs(np.median(res)) < 0.01


def test_records_combine():
    rng = np.random.default_rng(0)
    c0 = rng.normal(size=(4, 3))
    L = np.stack([np.eye(3) * v for v in (1.0, 1.0, 4.0, 1.0)])
    star = np.array([0, 0, 1, 1])
    out, cov = R.combine_records(c0, L, star, 2)
    assert np.allclose(out[0], c0[:2].mean(0))
    assert np.allclose(np.diagonal(cov[0]), 0.5)
    w = np.array([0.25, 1.0]) / 1.25
    assert np.allclose(out[1], w[0] * c0[2] + w[1] * c0[3])
    assert np.allclose(np.diagonal(cov[1]), (w**2 * [4.0, 1.0]).sum())


def test_two_records_shrink_label_noise(fitted):
    d, fit, model, diag, est = fitted
    n = 2000
    idx = np.arange(n)
    star = np.concatenate([idx, idx])
    lab = {k: np.concatenate([d[k][:n], d[k][:n] + (40.0 if k == "teff" else 0.0)])
           for k in ("teff", "logg", "feh")}  # fmt: skip
    e1 = R.estimate(model, d["mags"][:n], d["errs"][:n], d["teff"][:n], d["logg"][:n],
                    d["feh"][:n], d["e_lab"][:n], d["group"][:n], idx, n)  # fmt: skip
    e2 = R.estimate(model, d["mags"][:n], d["errs"][:n], lab["teff"], lab["logg"], lab["feh"],
                    np.concatenate([d["e_lab"][:n]] * 2), np.concatenate([d["group"][:n]] * 2),
                    star, n)  # fmt: skip
    ok = np.isfinite(e1["e_ebv"]) & np.isfinite(e2["e_ebv"]) & (e2["n_records"] == 2)
    assert ok.mean() > 0.9  # the +40 K copy may leave the cover for a few stars
    assert np.median(e2["e_ebv"][ok]) < np.median(e1["e_ebv"][ok])


def test_model_roundtrip(fitted, tmp_path):
    d, fit, model, diag, est = fitted
    np.savez(tmp_path / "m.npz", **model.to_dict())
    back = R.SedReddeningModel.from_dict(dict(np.load(tmp_path / "m.npz")), CFG)
    n = 500
    a = R.estimate(model, d["mags"][:n], d["errs"][:n], d["teff"][:n], d["logg"][:n],
                   d["feh"][:n], d["e_lab"][:n], d["group"][:n], np.arange(n), n)  # fmt: skip
    b = R.estimate(back, d["mags"][:n], d["errs"][:n], d["teff"][:n], d["logg"][:n],
                   d["feh"][:n], d["e_lab"][:n], d["group"][:n], np.arange(n), n)  # fmt: skip
    assert np.allclose(a["ebv"], b["ebv"], equal_nan=True)
    assert back.colour_names == model.colour_names


def _builder():
    import importlib.util
    import sys
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location(
        "build_reddening_labels_v7", root / "scripts" / "build_reddening_labels_v7.py"
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules.setdefault(spec.name, mod)
    spec.loader.exec_module(mod)
    return mod


def test_select_records_sentinels_and_same_spectra():
    import pandas as pd

    B = _builder()

    def frame(survey, group, ids, teff=5000.0, snr=None):
        n = len(ids)
        return pd.DataFrame({
            "survey": survey, "dependency_group": group, "source_id": np.array(ids, "i8"),
            "teff": teff, "e_teff": 50.0, "logg": 4.0, "e_logg": 0.1, "fe_h": 0.0,
            "e_fe_h": 0.05, "fit_ok": True,
            "snr": np.arange(n, dtype="f8") if snr is None else snr,
        })  # fmt: skip

    desi = frame("desi_dr1", "desi", [999999] * 150 + [11, 11, 12])
    desi_sp = frame("desi_dr1_sp", "desi", [11, 13])
    lamost = frame("lamost_dr12_lrs", "lamost_lrs", [11, 14])
    payne = frame("sdss_dr19_astra_thepayne", "apogee", [15])
    r, info = B.select_records([desi, desi_sp, lamost, payne])
    assert 999999 not in set(r["source_id"])
    assert info["surveys"]["desi_dr1"]["sentinel_records"] == 150
    assert 15 not in set(r["source_id"])  # excluded survey
    # star 11: one DESI record (desi_dr1 beats desi_dr1_sp, same spectra; best S/N
    # of its two desi_dr1 spectra) plus one LAMOST record (independent spectra)
    s11 = r[r["source_id"] == 11]
    assert sorted(s11["survey"]) == ["desi_dr1", "lamost_dr12_lrs"]
    assert s11[s11["survey"] == "desi_dr1"]["snr"].iloc[0] == 151
    # desi_dr1_sp is excluded since v7.1: a star with only an SP record is dropped
    assert 13 not in set(r["source_id"])
    assert info["surveys"]["desi_dr1_sp"]["excluded"]


@pytest.mark.parametrize("nest", [False, True])
@pytest.mark.parametrize("coordsys", ["G", "C", None])
def test_healpix_map_lookup_from_hats_index(tmp_path, nest, coordsys):
    """HATS _healpix_29 is ICRS; dust maps are Galactic (CSFD has no COORDSYS)."""
    hp = pytest.importorskip("healpy")
    B = _builder()
    nside = 16
    m = np.arange(hp.nside2npix(nside), dtype="f8")
    path = tmp_path / "m.fits"
    extra = [("COORDSYS", coordsys)] if coordsys else []
    hp.write_map(str(path), m, nest=nest, dtype=np.float64, extra_header=extra)
    if coordsys is None:  # healpy writes no COORDSYS when none is given
        from astropy.io import fits

        assert "COORDSYS" not in fits.getheader(path, 1)
    # positions well inside their pixels in either frame
    rng = np.random.default_rng(2)
    ra, dec = rng.uniform(0, 360, 50), np.degrees(np.arcsin(rng.uniform(-1, 1, 50)))
    hpx29 = hp.ang2pix(2**29, ra, dec, nest=True, lonlat=True)
    if coordsys == "C":
        lon, lat = ra, dec
    else:
        lon, lat = hp.Rotator(coord=["C", "G"])(ra, dec, lonlat=True)
    want = hp.ang2pix(nside, lon, lat, nest=nest, lonlat=True).astype("f8")
    got = B.healpix_map_values(hpx29, path)
    assert np.mean(got == want) > 0.95  # pixel-edge cases from the 0.4 mas cell


def test_select_records_quoted_error_rules():
    import pandas as pd

    B = _builder()
    t = pd.DataFrame({
        "survey": "lamost_dr12_mrs", "dependency_group": "lamost_mrs",
        "source_id": np.array([21, 22, 23], "i8"), "teff": 5000.0,
        "e_teff": [1e20, -1.0, 80.0], "logg": 4.0, "e_logg": [0.1, np.nan, 0.1],
        "fe_h": 0.0, "e_fe_h": 0.05, "fit_ok": True, "snr": 50.0,
    })  # fmt: skip
    r, info = B.select_records([t])
    assert 21 not in set(r["source_id"])  # 1e20 K: a failed fit, dropped
    row = r[r["source_id"] == 22].iloc[0]
    assert np.isnan(row["e_teff"]) and np.isnan(row["e_logg"])  # unknown, kept
    assert r[r["source_id"] == 23]["e_teff"].iloc[0] == 80.0
    s = info["surveys"]["lamost_dr12_mrs"]
    assert s["dropped_error_over_cap"] == 1 and s["errors_set_unknown"] == 2


def _saturation(m):
    """+0.06 mag at m <= 11, fading to 0 at m = 13 (saturation onset)."""
    return 0.06 * np.clip((13.0 - m) / 2.0, 0.0, 1.0)


def test_magnitude_terms_absorb_saturation():
    d = sky(nonlin={"b_i": _saturation}, seed=4)
    n = len(d["sfd"])
    fit = np.random.default_rng(6).random(n) < 0.8
    bright = ~fit & (d["mags"][:, BANDS.index("b_i")] < 12.0)
    out = {}
    for on in (True, False):
        cfg = R.SedReddeningConfig(
            degree=3, noise_max_stars=20_000, min_group_stars=1000, magnitude_terms=on
        )
        model, _ = R.fit_model(
            d["mags"], d["errs"], BANDS, "gaia_g", d["teff"], d["logg"], d["feh"],
            d["e_lab"], d["group"], GROUPS, d["sfd"], fit, config=cfg, log=lambda *_: None,
        )  # fmt: skip
        est = R.estimate(model, d["mags"], d["errs"], d["teff"], d["logg"], d["feh"],
                         d["e_lab"], d["group"], np.arange(n), n)  # fmt: skip
        ok = bright & np.isfinite(est["ebv"])
        res = est["ebv"][ok] - d["ebv"][ok]
        jb = model.colour_names.index("b_i-gaia_g")
        tau = float(model.noise.tau[jb, model.noise.teff_bin(5500.0)])
        out[on] = (model, np.median(res), tau, np.median(est["e_ebv"][ok]))
    model, bias_on, tau_on, sig_on = out[True]
    _, bias_off, tau_off, sig_off = out[False]
    j = model.colour_names.index("b_i-gaia_g")
    mt = model.mag_terms
    assert np.interp(11.0, mt.knots, mt.values[j]) == pytest.approx(0.06, abs=0.015)
    assert abs(np.interp(15.0, mt.knots, mt.values[j])) < 0.01
    assert abs(bias_on) < 0.004
    # without the term the offset is absorbed as extra intrinsic scatter of b_i,
    # which widens every star's E(B-V) error
    assert tau_on == pytest.approx(TAU_TRUE, rel=0.5), (tau_on, tau_off)
    assert tau_on < 0.7 * tau_off, (tau_on, tau_off)
    assert sig_on <= 1.01 * sig_off, (sig_on, sig_off)


def test_magnitude_terms_mask_failed_band():
    mt = R.MagnitudeTerms(np.array([10.0, 16.0]), np.array([[0.5, 0.0], [0.05, 0.0]]))
    col = np.zeros((3, 2))
    mags = np.array([[10.0, 10.0], [15.0, 15.0], [16.0, 16.0]])
    out = mt.correct(col, mags)
    assert np.isnan(out[0, 0])  # |delta| 0.5 > 0.1: masked
    assert out[1, 0] == pytest.approx(-0.5 / 6)  # |delta| 0.083: corrected
    assert out[2, 0] == 0.0
    assert out[0, 1] == pytest.approx(-0.05) and np.isfinite(out[1, 1])


def _blend_sky(seed=8, shift=None):
    """A sky where 25 % of stars have a neighbour: feature f2 (the middle scale)
    drives extra noise b_j * f2 in the ground-based colours (Gaia BP/RP clean)."""
    d = sky(seed=seed)
    n = len(d["sfd"])
    rng = np.random.default_rng(seed + 1)
    f = np.zeros((n, 3))
    has = rng.random(n) < 0.25
    f[has, 1] = rng.lognormal(np.log(0.05), 1.0, has.sum())
    f[has, 0] = 0.3 * f[has, 1]
    f[has, 2] = 2.0 * f[has, 1]
    b_true = {"b_u": 0.5, "b_g": 0.4, "b_i": 0.4, "b_w1": 1.0}
    for b, amp in b_true.items():
        i = BANDS.index(b)
        d["mags"][:, i] += rng.normal(0, 1, n) * amp * f[:, 1]
    for b, a in (shift or {}).items():  # systematic contamination: redder light
        d["mags"][:, BANDS.index(b)] += a * f[:, 1]
    d["blend"] = f
    return d, b_true


def test_blending_term_calibrates_blended_stars():
    d, b_true = _blend_sky()
    n = len(d["sfd"])
    # an RNG independent of the one that chose the blended stars
    fit = np.random.default_rng(19).random(n) < 0.8
    out = {}
    for use in (True, False):
        bl = d["blend"] if use else None
        model, _ = R.fit_model(
            d["mags"], d["errs"], BANDS, "gaia_g", d["teff"], d["logg"], d["feh"],
            d["e_lab"], d["group"], GROUPS, d["sfd"], fit, config=CFG, blend=bl,
            log=lambda *_: None,
        )  # fmt: skip
        est = R.estimate(model, d["mags"], d["errs"], d["teff"], d["logg"], d["feh"],
                         d["e_lab"], d["group"], np.arange(n), n, blend=bl)  # fmt: skip
        heavy = ~fit & (d["blend"][:, 1] > 0.1) & np.isfinite(est["ebv"])
        pull = (est["ebv"][heavy] - d["ebv"][heavy]) / est["e_ebv"][heavy]
        out[use] = (model, 1.4826 * np.median(np.abs(pull - np.median(pull))))
    model, nmad_on = out[True]
    _, nmad_off = out[False]
    assert 0.8 < nmad_on < 1.2, nmad_on
    assert nmad_off > 1.3, nmad_off
    # the three synthetic features are collinear (0.3, 1, 2 x f2): only the effective
    # amplitude per unit f2 is identified; it is recovered, and Gaia BP stays clean
    ratio = np.array([0.3, 1.0, 2.0])
    j = model.colour_names.index("b_w1-gaia_g")
    assert model.noise.blend_b[j] @ ratio == pytest.approx(1.0, rel=0.35)
    jbp = model.colour_names.index("gaia_bp-gaia_g")
    assert model.noise.blend_b[jbp] @ ratio < 0.15


def test_label_noise_slope_and_rejected_colour_roundtrip(tmp_path):
    d, _ = _blend_sky(seed=10)
    n = len(d["sfd"])
    fit = np.random.default_rng(21).random(n) < 0.8
    model, _ = R.fit_model(
        d["mags"], d["errs"], BANDS, "gaia_g", d["teff"], d["logg"], d["feh"],
        d["e_lab"], d["group"], GROUPS, d["sfd"], fit, config=CFG, blend=d["blend"],
        log=lambda *_: None,
    )  # fmt: skip
    assert model.noise.sig_slope.shape == model.noise.sig.shape
    np.savez(tmp_path / "m.npz", **model.to_dict())
    back = R.SedReddeningModel.from_dict(dict(np.load(tmp_path / "m.npz")), CFG)
    assert np.allclose(back.noise.blend_b, model.noise.blend_b)
    est = R.estimate(back, d["mags"][:300], d["errs"][:300], d["teff"][:300],
                     d["logg"][:300], d["feh"][:300], d["e_lab"][:300],
                     d["group"][:300], np.arange(300), 300, blend=d["blend"][:300])  # fmt: skip
    rej = est["rejected_colour"]
    flagged = (est["flags"] & R.FLAG_REJECTED) > 0
    assert ((rej >= 0) == flagged).all()


def test_blend_shift_removes_contamination_bias():
    d, _ = _blend_sky(seed=12, shift={"b_w1": -0.6, "b_i": -0.3})
    n = len(d["sfd"])
    fit = np.random.default_rng(23).random(n) < 0.8
    model, _ = R.fit_model(
        d["mags"], d["errs"], BANDS, "gaia_g", d["teff"], d["logg"], d["feh"],
        d["e_lab"], d["group"], GROUPS, d["sfd"], fit, config=CFG, blend=d["blend"],
        log=lambda *_: None,
    )  # fmt: skip
    est = R.estimate(model, d["mags"], d["errs"], d["teff"], d["logg"], d["feh"],
                     d["e_lab"], d["group"], np.arange(n), n, blend=d["blend"])  # fmt: skip
    heavy = ~fit & (d["blend"][:, 1] > 0.1) & np.isfinite(est["ebv"])
    pull = (est["ebv"][heavy] - d["ebv"][heavy]) / est["e_ebv"][heavy]
    assert abs(np.median(pull)) < 0.3, np.median(pull)
    ratio = np.array([0.3, 1.0, 2.0])
    j = model.colour_names.index("b_w1-gaia_g")
    assert model.blend_shift.coef[j] @ ratio == pytest.approx(-0.6, abs=0.15)
