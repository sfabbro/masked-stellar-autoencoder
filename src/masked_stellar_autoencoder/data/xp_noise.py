"""How the errors of one XP spectrum's coefficients hang together, from its basis.

Gaia fits the coefficients of a band to the samples of many transits by weighted least
squares, so their covariance is ``(A^T W A)^-1``: ``A`` holds the basis functions on the
sampled range and ``W`` the inverse variances of the samples. The variance is taken as the
star's own flux (photon noise) plus a level that is the same everywhere (background and
read-out). The level is the one that reproduces the shape of the published errors, and
the published errors stay as they are: only the correlations come from here.

DR4 publishes its correlations apart from the coefficients, in far larger files. On 1,000
DR3 stars, where they are at hand, the error of a synthetic magnitude is 0.83 to 1.27
times the published one with these correlations, and 0.88 to 1.96 times without any
(medians for nine bands from 380 to 860 nm, G = 13 to 17).
"""

from __future__ import annotations

import numpy as np
import torch

LEVELS = (0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 1e3)  # of the mean flux
SAMPLES = 60.0  # length of the sampled window, in pseudo-wavelength


def error_correlations(coefficients, errors, band: str, release: str) -> np.ndarray:
    """Correlations ``[n, w, w]`` of the ``w`` coefficients of ``band`` (bp or rp).

    ``coefficients`` and ``errors`` are ``[n, w]`` in any common unit, all finite.
    """
    from torchgaiaxp.basis import internal_design

    c, e = (torch.as_tensor(np.asarray(v, np.float64)) for v in (coefficients, errors))
    u = torch.arange(0.05, SAMPLES, 0.1, dtype=torch.float64)
    a = internal_design(u, band, release=release)
    flux = (c @ a.T).clamp_min(0)
    flux = flux / flux.mean(1, keepdim=True)
    out = torch.eye(c.shape[1], dtype=torch.float64).repeat(len(c), 1, 1)
    best = torch.full((len(c),), torch.inf, dtype=torch.float64)
    for level in LEVELS:
        cov = torch.linalg.inv(torch.einsum("nu,ui,uj->nij", 1 / (flux + level), a, a))
        sd = cov.diagonal(dim1=1, dim2=2).sqrt()
        ratio = (sd / e).log()
        misfit = (ratio - ratio.median(1, keepdim=True).values).square().mean(1)
        on = misfit < best
        best = torch.where(on, misfit, best)
        out[on] = (cov / sd[:, :, None] / sd[:, None, :])[on]
    return out.numpy()
