"""Noise degradation: a star moved to a donor's distance has the donor's noise."""

import numpy as np
import pytest
import torch

from masked_stellar_autoencoder.training.degrade import (
    Columns,
    FaintDonors,
    cholesky,
    wise_errors,
)

XP = [f"{b}_{i}" for b in ("bp", "rp") for i in range(1, 56)]
COLS = ["W1", "W2", "G", "BP", "RP", *XP, "gmag", "zmag", "PARALLAX", "EBV"]


def _star(g, n=1):
    """``n`` copies of one star of BP-RP = 1 with small errors."""
    x = np.zeros((n, len(COLS)), np.float32)
    e = np.zeros_like(x)
    at = COLS.index
    x[:, [at("G"), at("BP"), at("RP")]] = g, g + 0.4, g - 0.6
    x[:, [at("W1"), at("W2"), at("gmag"), at("zmag")]] = (
        g - 1,
        g - 1.1,
        g + 0.2,
        g - 0.3,
    )
    x[:, at("PARALLAX")], x[:, at("EBV")] = 4.0, 0.2
    e[:, [at(c) for c in XP]] = 0.01
    e[:, [at("gmag"), at("zmag"), at("PARALLAX")]] = 0.003, 0.003, 0.02
    return x, e


def _covariance(rng, sd):
    a = rng.normal(size=(55, 55)) + 3 * np.eye(55)
    c = a @ a.T
    d = np.sqrt(np.diag(c))
    return c / np.outer(d, d) * sd**2


def test_degraded_star_has_the_donors_brightness_and_noise():
    rng = np.random.default_rng(0)
    columns, at = Columns(COLS), COLS.index
    dx, de = _star(17.0, 3)
    cov = {b: _covariance(rng, 0.05) for b in ("bp", "rp")}
    de[:, [at(c) for c in XP]] = 0.05
    de[:, [at("gmag"), at("PARALLAX")]] = 0.04, 0.1
    dx[:, at("zmag")] = np.nan  # a band the donors lack
    donors = FaintDonors(
        dx, de, {b: np.repeat(cholesky(c)[None], 3, 0) for b, c in cov.items()}, columns
    )
    n = 40_000
    x, e = (torch.from_numpy(v) for v in _star(12.0, n))
    y, ey = donors.degrade(x, e, torch.Generator().manual_seed(1))

    assert torch.all(y[:, at("G")] == 17.0)
    # XP: the extra noise and the star's own add up to the donor's covariance
    for band, c in cov.items():
        idx = columns.xp[band]
        added = np.cov((y - x)[:, idx].numpy().T)
        expected = c * (1 - 0.01**2 / 0.05**2)
        assert np.abs(added - expected).max() < 0.03 * 0.05**2
        assert torch.allclose(ey[:, idx], torch.tensor(0.05), rtol=1e-3)
    gmag = y[:, at("gmag")]
    assert float(gmag.mean()) == pytest.approx(17.2, abs=1e-3)
    assert float(gmag.std()) == pytest.approx(np.hypot(0.04, 0) * 0.9972, rel=0.02)
    assert torch.isnan(y[:, at("zmag")]).all()
    plx = y[:, at("PARALLAX")]
    assert float(plx.mean()) == pytest.approx(0.4, abs=2e-3)  # 5 mag: 10 x farther
    assert float(plx.std()) == pytest.approx(0.1, rel=0.02)
    assert torch.equal(y[:, at("EBV")], x[:, at("EBV")])
    # colours of bands without an error do not move
    assert torch.allclose(y[:, at("BP")] - y[:, at("RP")], torch.tensor(1.0), atol=1e-4)


def test_only_stars_that_can_move_are_changed():
    dx, de = _star(16.0, 2)
    eye = np.repeat(cholesky(0.05**2 * np.eye(55))[None], 2, 0)
    donors = FaintDonors(dx, de, {"bp": eye, "rp": eye}, Columns(COLS))
    faint, no_g = _star(16.5), _star(12.0)
    no_g[0][:, COLS.index("G")] = np.nan
    x = torch.from_numpy(np.concatenate([faint[0], no_g[0]]))
    e = torch.from_numpy(np.concatenate([faint[1], no_g[1]]))
    y, ey = donors.degrade(x, e)
    assert torch.equal(torch.nan_to_num(y), torch.nan_to_num(x))
    assert torch.equal(ey, e)


def test_target_brightness_spans_the_donors():
    g = np.repeat(np.arange(12.1, 17.6, 0.25), 20)
    parts = [_star(v) for v in g]
    dx, de = (np.concatenate([p[k] for p in parts]) for k in (0, 1))
    chol = np.repeat(cholesky(0.05**2 * np.eye(55))[None], len(g), 0)
    donors = FaintDonors(dx, de, {"bp": chol, "rp": chol}, Columns(COLS))
    x, e = (torch.from_numpy(v) for v in _star(14.0, 5000))
    got = donors.degrade(x, e, torch.Generator().manual_seed(0))[0][:, 2].numpy()
    assert got.min() < 14.3 and got.max() == pytest.approx(g.max(), abs=1e-3)
    assert np.median(got) == pytest.approx((14.0 + g.max()) / 2, abs=0.2)


def test_donor_rows_are_spread_over_brightness_and_colour():
    rng = np.random.default_rng(0)
    g = np.concatenate([rng.uniform(12, 13, 9000), rng.uniform(17, 17.5, 100)])
    colour = np.full(len(g), 0.9)
    colour[0] = np.nan
    rows = FaintDonors.choose_rows(g, colour, 1000)
    assert 900 <= len(rows) <= 1000 and 0 not in rows
    assert (g[rows] > 17).sum() == 100  # rare faint stars are all kept


def test_wise_errors_follow_the_growth_of_the_colour_scatter():
    rng = np.random.default_rng(0)
    w2 = rng.uniform(9, 16, 60_000)
    noise = 0.02 * 10 ** (0.3 * np.clip(w2 - 12, 0, None))
    w1 = w2 + 0.05 + rng.normal(0, np.hypot(0.03, noise))
    w1[:10] = np.nan
    e = wise_errors(w1, w2)
    assert np.isnan(e[:10]).all()
    faint = w2[10:] > 14.5
    assert np.median(e[10:][faint] / noise[10:][faint]) == pytest.approx(1, abs=0.15)
    assert np.median(e[10:][w2[10:] < 11]) < 0.01
