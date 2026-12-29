"""The modelled correlations against least-squares fits to noisy samples."""

import numpy as np
import pytest
import torch

pytest.importorskip("torchgaiaxp")
from torchgaiaxp.basis import internal_design  # noqa: E402

from masked_stellar_autoencoder.data.xp_noise import error_correlations  # noqa: E402


@pytest.mark.parametrize("band, release", [("bp", "dr4"), ("rp", "dr4"), ("bp", "dr3")])
def test_correlations_of_repeated_fits(band, release):
    rng = np.random.default_rng(0)
    u = np.sort(rng.uniform(0, 60, 3000))  # samples of 50 transits
    a = internal_design(torch.as_tensor(u), band, release=release).numpy()
    flux = 5 * np.exp(-0.5 * ((u - 28) / 7) ** 2) + 0.2
    sd = np.sqrt(flux + 0.1 * flux.mean())
    truth = np.linalg.lstsq(a, flux, rcond=None)[0]
    noisy = flux + sd * rng.standard_normal((6000, len(u)))
    fits = np.linalg.lstsq(a / sd[:, None], (noisy / sd).T, rcond=None)[0].T
    e = fits.std(0)
    seen = np.corrcoef(fits.T)
    got = error_correlations(truth[None], e[None], band, release)[0]
    assert np.abs(seen - np.eye(len(e))).max() > 0.25  # there is something to find
    assert np.sqrt(np.square(got - seen).mean()) < 0.03
