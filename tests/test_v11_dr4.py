"""Gaia DR4 spectra in v11, from known energy distributions through torchgaiaxp's
simulator of the DR4 instrument: 51 BP coefficients and an offset per star."""

from __future__ import annotations

import numpy as np
import pyarrow as pa
import pytest
import torch

pytest.importorskip("torchgaiaxp")
from torchgaiaxp import XPSpectra, generate  # noqa: E402
from torchgaiaxp.simulator import simulate_spectra  # noqa: E402

from masked_stellar_autoencoder.v11 import filters as F  # noqa: E402
from masked_stellar_autoencoder.v11.data import assemble  # noqa: E402
from masked_stellar_autoencoder.v11.schema import (  # noqa: E402
    N_XP,
    ContractReader,
    load_registry,
)

REG = load_registry()
WL = np.linspace(330.0, 1050.0, 721)
BANDS = ["ps1_r", "ps1_i", "ls_s_r", "splus_j0861", "cfis_r"]


def black_bodies(g):
    """Energy flux (W m^-2 nm^-1) of stars at about magnitude ``g``."""
    teff = np.linspace(4000.0, 9000.0, len(g))[:, None]
    lam = WL[None, :] * 1e-9
    f = 1 / (lam**5 * np.expm1(6.62607e-34 * 2.99792e8 / (lam * 1.380649e-23 * teff)))
    return f / f.mean(1, keepdims=True) * 2.5e-11 * 10 ** (-0.4 * g)[:, None]


def ab_magnitude(flux, name):
    """The band integral itself, without coefficients."""
    wl, t = F.load_svo_curve(REG[name].svo)
    t = np.interp(WL, wl, t, left=0, right=0)
    top, bottom = np.trapezoid(flux * t * WL, WL), np.trapezoid(t / WL, WL)
    return -2.5 * np.log10(top / bottom / F.C_NM_PER_S) + F.AB_ZP_SI


def table(xp: XPSpectra, g):
    """The archive's columns: lists as long as the release makes them."""
    cols = {
        "source_id": pa.array(np.arange(len(g))),
        "phot_g_mean_mag": pa.array(g.astype("f4")),
        "phot_g_mean_flux_over_error": pa.array(np.full(len(g), 1e3, "f4")),
    }
    for b, (band, w) in enumerate((("bp", 51), ("rp", 55))):
        parts = (
            (f"{band}_coefficients", xp.coefficients, w, "f8"),
            (f"{band}_coefficient_errors", xp.errors, w, "f4"),
            (
                f"{band}_coefficient_correlations",
                xp.correlations,
                w * (w - 1) // 2,
                "f4",
            ),
        )
        for name, v, n, kind in parts:
            rows = v[:, b, :n].numpy().astype(kind)
            cols[name] = pa.array([*rows[:-1], None])  # the last star has no spectrum
    return pa.table(cols)


@pytest.fixture(scope="module")
def stars():
    g = np.array([13.0, 15.0, 17.0, 19.0, 15.0])
    flux = black_bodies(g)
    xp = simulate_spectra(WL, flux, dtype=torch.float64)
    return g, flux, xp


def test_dr4_spectra_give_the_magnitudes_of_the_stars(stars):
    g, flux, xp = stars
    arrays = ContractReader(REG, "gaia_dr4").read(table(xp, g))
    op = F.build_operator(REG, BANDS, release="dr4")
    rows = assemble(arrays, g, np.arange(5), np.zeros(5), REG, op)
    s = rows.values[:, REG.xp_indices]
    assert np.isfinite(s[:4]).sum(1).tolist() == [106] * 4  # and no slot for BP 51-54
    assert np.isnan(s[:4, 51:N_XP]).all() and np.isnan(s[4]).all()
    mag = g[:, None] - 2.5 * np.log10(rows.xp_syn[:, : len(BANDS)])
    truth = np.stack([ab_magnitude(flux, b) for b in BANDS], 1)
    np.testing.assert_allclose(mag[:4], truth[:4], atol=0.002)
    # flux and error as torchgaiaxp has them from the archive's own coefficients
    ps1 = generate(xp, ["DR4_PanSTARRS1"])["DR4_PanSTARRS1"]
    np.testing.assert_allclose(mag[:4, 0], ps1["mag"][:4, 1], atol=1e-5)
    np.testing.assert_allclose(
        np.sqrt(rows.xp_var[:4, 0]) / rows.xp_syn[:4, 0],
        (ps1["flux_error"] / ps1["flux"])[:4, 1],
        rtol=1e-4,
    )


def test_a_table_of_another_release_is_an_error(stars):
    g, _, xp = stars
    with pytest.raises(ValueError, match="lists of \\[51\\] numbers, not 55"):
        ContractReader(REG, "gaia_keyed_v1a").read(table(xp, g))


def test_the_offset_of_dr4_matters_for_faint_stars(stars):
    """Without the correction the faintest star is off by ten times what the first test
    allows, so that test would see it missing."""
    g, flux, xp = stars
    op = F.build_operator(REG, BANDS, release="dr4")
    raw = op.magnitudes_raw(xp.coefficients.reshape(5, -1)).numpy()[:, : len(BANDS)]
    truth = np.stack([ab_magnitude(flux, b) for b in BANDS], 1)
    assert np.abs(raw - truth)[3].max() > 0.02
