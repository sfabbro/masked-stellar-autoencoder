"""Joint stellar labels on one scale, and the map from that scale to each catalogue.

A star has five labels x on a common scale (``LABELS``). The network gives their joint
distribution as a Gaussian mixture. Catalogue c publishes

    y = x + B_c phi(x) + noise,

with ``phi`` a few smooth terms of the star's own labels (``TERMS``). Reference
catalogues have B = 0 for the labels whose scale they are, so the scale stays fixed; the
other maps are learned. The noise has a full covariance, because the errors of a
catalogue's labels move together, and the published errors add to it.

``star_loglik`` is the likelihood of everything published for a star: any labels, from
any catalogues. The records enter one by one as Kalman updates of each component, with
the map linearised where the star is. Each record may, with a small learned probability,
be a failed fit. A value beyond the end of a catalogue's grid enters as "lower than".

``fit_shared`` learns maps and noise without any network, from stars that several
catalogues share. ``SurveyMaps.tether`` then keeps a later training near this fit, within
its uncertainty. The noise stays as fitted here: with one record per star, a network
could not tell a catalogue's noise from its own.

``bits`` is the information of a prediction beyond a guess: the Kullback-Leibler
divergence between their distributions of one label.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

LABELS = ("teff", "logg", "fe_h", "alpha", "c_fe")
D = len(LABELS)
FE_H = LABELS.index("fe_h")
CENTRE = (5000.0, 3.0, -0.5, 0.1, 0.0)
UNIT = (1000.0, 1.0, 1.0, 0.2, 0.2)
# terms of the maps: t, g, m, a, c are the scaled labels; s steps from dwarfs to giants
TERMS = ("1", "t", "g", "m", "tt", "tg", "tm", "gg", "gm", "mm", "a", "c", "s")
P = len(TERMS)
GIANT = 3.5  # log g
# the prior width of each label's constant term (scaled units); the slopes get half of
# it per unit, the curvatures 0.15
CONSTANT = (0.1, 0.15, 0.1, 0.4, 0.75)
EXTRA = {("fe_h", "a"): 0.05, ("alpha", "a"): 0.3, ("c_fe", "c"): 0.2, ("c_fe", "s"): 0.75}  # fmt: skip
FLOOR = (0.05, 0.08, 0.05, 0.2, 0.3)  # typical noise beyond the published errors
FAILED = (1.0, 1.0, 1.0, 2.0, 3.0)  # extra scatter of a failed fit
LOG2 = math.log(2)
LOG_2PI = math.log(2 * math.pi)


def to_scaled(values):
    """Physical labels ``[..., 5]`` in scaled units (numpy or torch)."""
    if isinstance(values, torch.Tensor):
        return (values - values.new_tensor(CENTRE)) / values.new_tensor(UNIT)
    return (np.asarray(values) - np.array(CENTRE)) / np.array(UNIT)


def to_physical(x):
    if isinstance(x, torch.Tensor):
        return x * x.new_tensor(UNIT) + x.new_tensor(CENTRE)
    return np.asarray(x) * np.array(UNIT) + np.array(CENTRE)


def basis(x, lo, hi):
    """``phi [..., P]`` and its derivative ``[..., P, 5]`` at scaled labels ``x``.

    Outside ``lo, hi`` (the range of the catalogue) the map keeps its value at the edge.
    """
    u = torch.maximum(torch.minimum(x, hi), lo)
    inside = ((x >= lo) & (x <= hi)).to(x.dtype)
    t, g, m, a, c = u.unbind(-1)
    o, z = torch.ones_like(t), torch.zeros_like(t)
    s = torch.sigmoid((GIANT - CENTRE[1] - g) / 0.1)
    phi = torch.stack(
        [o, t, g, m, t * t, t * g, t * m, g * g, g * m, m * m, a, c, s], -1
    )
    ds = -s * (1 - s) / 0.1
    dt = torch.stack([z, o, z, z, 2 * t, g, m, z, z, z, z, z, z], -1)
    dg = torch.stack([z, z, o, z, z, t, z, 2 * g, m, z, z, z, ds], -1)
    dm = torch.stack([z, z, z, o, z, z, t, z, g, 2 * m, z, z, z], -1)
    da = torch.stack([z] * 10 + [o, z, z], -1)
    dc = torch.stack([z] * 11 + [o, z], -1)
    return phi, torch.stack([dt, dg, dm, da, dc], -1) * inside.unsqueeze(-2)


def prior_width() -> torch.Tensor:
    """Prior standard deviation ``[5, P]`` of the map terms; 0 where a term is unused."""
    sd = torch.zeros(D, P)
    for k, c in enumerate(CONSTANT):
        sd[k, 0], sd[k, 1:4], sd[k, 4:10] = c, 0.5 * c, 0.15 * c
    for (label, term), w in EXTRA.items():
        sd[LABELS.index(label), TERMS.index(term)] = w
    return sd


@dataclass
class Batch:
    """The records of ``B`` stars, ``R`` at most each, padded with catalogue -1."""

    y: torch.Tensor  # [B, R, 5] scaled, NaN where nothing was published
    e: torch.Tensor  # [B, R, 5] published errors, 0 where missing
    cat: torch.Tensor  # [B, R]
    floor: torch.Tensor  # [B, R] scaled [Fe/H] that the value is below, NaN if none


class Records:
    """All records, sorted by star. ``group`` marks analyses of the same spectra."""

    def __init__(self, star, cat, group, y, e, floor, n_stars: int, device="cpu"):
        star = np.asarray(star)
        order = np.argsort(star, kind="stable")
        count = np.bincount(star, minlength=n_stars)

        def t(a, dtype):
            return torch.as_tensor(np.asarray(a)[order], dtype=dtype, device=device)

        self.count = torch.as_tensor(count, device=device)
        self.start = torch.as_tensor(np.cumsum(count) - count, device=device)
        self.cat, self.group = t(cat, torch.long), t(group, torch.long)
        self.y, self.e = t(y, torch.float32), t(e, torch.float32)
        self.floor = t(floor, torch.float32)
        self.device = torch.device(device)

    def draw(self, stars, generator=None) -> Batch:
        """The records of ``stars`` in random order, one (at random) per ``group``: the
        same spectra have one vote, however many pipelines read them."""
        stars = torch.as_tensor(stars, device=self.device)
        n = self.count[stars]
        slot = torch.arange(max(int(n.max()), 1), device=self.device)
        there = slot < n[:, None]
        at = torch.where(there, self.start[stars][:, None] + slot, 0)
        u = torch.rand(at.shape, device=self.device, generator=generator)
        u = torch.where(there, u, -1.0)
        group = self.group[at]
        same = (group[:, :, None] == group[:, None, :]) & there[:, None, :]
        best = torch.where(same, u[:, None, :], -1.0).amax(-1)
        keep = there & (u == best)
        order = torch.where(keep, u, -1.0).argsort(1, descending=True)
        order = order[:, : max(int(keep.sum(1).max()), 1)]
        keep, at = keep.gather(1, order), at.gather(1, order)
        gone = ~keep[..., None]
        return Batch(
            y=self.y[at].masked_fill(gone, torch.nan),
            e=self.e[at].masked_fill(gone, 0.0),
            cat=self.cat[at].masked_fill(~keep, -1),
            floor=self.floor[at].masked_fill(~keep, torch.nan),
        )


class SurveyMaps(nn.Module):
    """Maps and noise of every catalogue.

    ``reference [C, 5]``: labels whose scale the catalogue is. ``lo, hi [C, 5]``: the
    range of the catalogue's stars (scaled). ``mapped=False``: no map at all, only noise.
    ``published [C, 5]``: labels that need a map; all if None. ``tied``: the references
    of a label share one free map instead of having none (see ``on_references``).
    """

    def __init__(self, reference, lo, hi, mapped=True, published=None, tied=False):
        super().__init__()
        reference = torch.as_tensor(np.asarray(reference), dtype=torch.bool)
        n, sd = len(reference), prior_width()
        leader = torch.arange(n)[:, None].repeat(1, D)
        fixed = reference.clone()
        if tied:
            for k in range(D):
                at = reference[:, k].nonzero()[:, 0]
                leader[at, k] = at[:1]
                fixed[at[:1], k] = False
        if published is not None:
            fixed |= ~torch.as_tensor(np.asarray(published), dtype=torch.bool)
        free = (sd > 0) & ~fixed[..., None] & mapped
        self.register_buffer("free", free)
        self.register_buffer("reference", reference, persistent=False)
        self.register_buffer("leader", leader, persistent=False)
        self.register_buffer("sd", torch.where(sd > 0, sd, 1.0))
        self.register_buffer("lo", torch.as_tensor(np.asarray(lo), dtype=torch.float32))
        self.register_buffer("hi", torch.as_tensor(np.asarray(hi), dtype=torch.float32))
        self.own = nn.Parameter(torch.zeros(n, D, P))  # in units of ``sd``
        self.log_floor = nn.Parameter(torch.tensor(FLOOR).log().repeat(n, 1))
        self.mix = nn.Parameter(torch.zeros(n, D, D))  # below the diagonal: correlation
        self.log_error = nn.Parameter(torch.zeros(n, D))  # factor on published errors
        self.failed = nn.Parameter(torch.full((n,), -3.5))  # logit
        # set by ``tether``
        self.register_buffer("start", torch.zeros(n, D, P))
        self.register_buffer("at", torch.zeros(0, dtype=torch.long))
        self.register_buffer("spread", torch.zeros(0, 0))
        self.move = nn.Parameter(torch.zeros(0))

    def beta(self):
        """``[C, 5, P]``."""
        return self._terms()[self.leader, torch.arange(D, device=self.leader.device)]

    def index(self, c: int):
        """Where the terms of catalogue ``c`` are among all, flattened."""
        k = torch.arange(D, device=self.leader.device)
        p = torch.arange(P, device=self.leader.device)
        return (((self.leader[c] * D + k) * P)[:, None] + p).flatten()

    def _terms(self):
        beta = self.start + self.own * self.sd
        if len(self.at):
            moved = beta.new_zeros(beta.numel())
            moved = moved.index_add(0, self.at, self.spread @ self.move)
            beta = beta + moved.view_as(beta)
        return beta * self.free

    def noise(self):
        """Covariance ``[C, 5, 5]`` of the noise beyond the published errors."""
        eye = torch.eye(D, device=self.mix.device, dtype=self.mix.dtype)
        low = torch.tril(self.mix, -1) + eye
        low = low / low.square().sum(-1, keepdim=True).sqrt()
        low = low * self.log_floor.exp()[..., None]
        return low @ low.mT

    def log_prior(self):
        floor = self.log_floor - self.log_floor.new_tensor(FLOOR).log()
        return -0.5 * (
            (self._terms() / self.sd).square().sum()
            + (floor / 0.7).square().sum()
            + (torch.tril(self.mix, -1) / 0.5).square().sum()
            + (self.log_error / 0.4).square().sum()
            + (self.failed + 3.5).square().sum()
        )

    def tether(self, precision, learn):
        """Make the maps of the catalogues ``learn`` trainable around the present ones,
        in units of their uncertainty, and freeze everything else.

        ``precision``: that of all free terms together (from ``fit_shared``)."""
        free = self.free.flatten().nonzero()[:, 0]
        learn = torch.as_tensor(np.asarray(learn), device=free.device)
        on = learn[free // (D * P)]
        with torch.no_grad():
            self.start.copy_(self._terms())
            self.own.zero_()
            low = torch.linalg.cholesky(precision[on][:, on])
            eye = torch.eye(len(low), device=low.device, dtype=low.dtype)
            self.at = free[on]
            self.spread = torch.linalg.solve_triangular(low.mT, eye, upper=True).float()
        for p in self.parameters():
            p.requires_grad_(False)
        self.move = nn.Parameter(torch.zeros(len(self.at), device=free.device))

    def moved(self):
        """Half the squared distance from the start, in units of the uncertainty."""
        return 0.5 * self.move.square().sum()

    def look_up(self, cat, dtype):
        """Everything of the catalogues ``cat``, with neutral values where it is -1."""
        i = cat.clamp_min(0)
        return dict(
            beta=self.beta()[i].to(dtype),
            noise=self.noise()[i].to(dtype),
            factor=self.log_error[i].exp().to(dtype),
            failed=self.failed[i].to(dtype),
            lo=self.lo[i].to(dtype),
            hi=self.hi[i].to(dtype),
        )


def publish(x, beta, lo, hi):
    """What the catalogue would give, ``[..., 5]``, for scaled labels ``x``; its
    derivative ``[..., 5, 5]``; and ``phi``."""
    phi, dphi = basis(x, lo, hi)
    eye = torch.eye(D, device=x.device, dtype=x.dtype)
    return x + (beta @ phi[..., None])[..., 0], eye + beta @ dphi, phi


def _factor(s):
    return torch.linalg.cholesky_ex(s)[0]


def _gauss(nu, low, n, pjt=None):
    """Log density of ``nu``, and ``L^-1 [nu | pjt^T]``."""
    rhs = nu[..., None] if pjt is None else torch.cat([nu[..., None], pjt.mT], -1)
    w = torch.linalg.solve_triangular(low, rhs, upper=False)
    logdet = low.diagonal(dim1=-2, dim2=-1).log().sum(-1)
    return -0.5 * w[..., 0].square().sum(-1) - logdet - 0.5 * n * LOG_2PI, w


def star_loglik(mixture, batch: Batch, maps: SurveyMaps, iterations=1):
    """Log density of each record given the ones before it, ``[B, K, R + 1]``, for each
    component of ``mixture`` = (log weights ``[B, K]``, means ``[B, K, 5]``, covariances
    ``[B, K, 5, 5]``), and the updated means and covariances.

    The last column holds the values below a catalogue's floor. In double precision: after
    a value good to 0.001 dex, single precision leaves a covariance that is not positive.
    """
    mean, cov = (t.double() for t in mixture[1:])
    dtype, out = mean.dtype, []
    eye = torch.eye(D, device=mean.device, dtype=dtype)
    wide = torch.diag(mean.new_tensor(FAILED) ** 2)
    use = maps.look_up(batch.cat, dtype)
    for r in range(batch.cat.shape[1]):
        q = {k: v[:, r, None] for k, v in use.items()}  # [B, 1, ...]: all components
        y = batch.y[:, r, None].to(dtype)
        seen = torch.isfinite(y)
        y = torch.where(seen, y, 0.0)
        n = seen.sum(-1)
        on = seen.to(dtype)
        both = on[..., :, None] * on[..., None, :]
        e2 = (q["factor"] * batch.e[:, r, None].to(dtype)).square()
        noise = q["noise"] + torch.diag_embed(e2)
        off = eye * (1 - on)[..., None]

        def step(at, noise=noise, on=on, both=both, off=off, y=y, q=q):
            """Residual, its covariance and P J^T, with the map linearised at ``at``."""
            h, jac, _ = publish(at, q["beta"], q["lo"], q["hi"])
            pjt = cov @ jac.mT
            s = (jac @ pjt + noise) * both + off
            nu = (y - h - (jac @ (mean - at)[..., None])[..., 0]) * on
            return nu, s, pjt * on[..., None, :]

        # The gradient must follow ``at`` too: far from the prior's mean it matters.
        # After its first record, a component is already where the star is.
        at = mean
        for _ in range(iterations if r == 0 else 0):
            nu, s, pjt = step(at)
            _, w = _gauss(nu, _factor(s), n, pjt)
            at = mean + (w[..., 1:].mT @ w[..., :1])[..., 0]
        nu, s, pjt = step(at)
        low = _factor(s)
        fine, w = _gauss(nu, low, n, pjt)
        fine = fine + F.logsigmoid(-q["failed"])
        bad = _gauss(nu, _factor(s + wide * both), n)[0] + F.logsigmoid(q["failed"])
        lp = torch.logaddexp(fine, bad)
        gate = (fine - lp).exp()[..., None]
        half = w[..., 1:]
        k_nu = (half.mT @ w[..., :1])[..., 0]
        mean = mean + gate * k_nu
        outer = k_nu[..., :, None] * k_nu[..., None, :]
        gate = gate[..., None]
        cov = cov - gate * (half.mT @ half) + gate * (1 - gate) * outer
        cov = 0.5 * (cov + cov.mT)
        out.append(lp)
    out.append(_below(mean, cov, batch, use))
    return torch.stack(out, -1), mean, cov


def _below(mean, cov, batch, use):
    """Log probability of the [Fe/H] values known only to be below a floor."""
    under = torch.isfinite(batch.floor)
    total = torch.zeros(mean.shape[:2], device=mean.device, dtype=mean.dtype)
    if not bool(under.any()):
        return total
    star, slot = under.nonzero(as_tuple=True)
    q = {k: v[star, slot, None] for k, v in use.items()}
    h, jac, _ = publish(mean[star], q["beta"], q["lo"], q["hi"])
    var = (jac @ cov[star] @ jac.mT + q["noise"])[..., FE_H, FE_H]
    limit = batch.floor[star, slot, None].to(mean.dtype)
    lp = torch.special.log_ndtr((limit - h[..., FE_H]) / var.sqrt())
    return total.index_add(0, star, lp)


def total_loglik(mixture, batch, maps, **kw):
    """Log likelihood ``[B]`` of all records of each star."""
    lp, _, _ = star_loglik(mixture, batch, maps, **kw)
    return torch.logsumexp(mixture[0] + lp.sum(-1), 1)


# ---------------------------------------------------------------- mixtures


def _mixture(raw, k: int, mean0, log_sd0):
    """Log weights, means and covariances from ``[..., k (1 + 5 + 15)]`` numbers."""
    raw = raw.view(*raw.shape[:-1], k, 1 + D + D * (D + 1) // 2)
    logw = torch.log_softmax(raw[..., 0], -1)
    mean = mean0 + raw[..., 1 : 1 + D]
    log_sd = (log_sd0 + raw[..., 1 + D : 1 + 2 * D]).clamp(-5.0, 1.5)
    low = raw.new_zeros(*raw.shape[:-1], D, D)
    i, j = torch.tril_indices(D, D, -1, device=raw.device)
    low[..., i, j] = raw[..., 1 + 2 * D :]
    low = (low + torch.eye(D, device=raw.device, dtype=raw.dtype)) * log_sd.exp()[
        ..., None
    ]
    return logw, mean, low @ low.mT


class MixtureHead(nn.Module):
    """A small network from features to a Gaussian mixture over the five labels."""

    def __init__(self, n_in: int, components: int = 3, hidden: int = 256):
        super().__init__()
        self.k = components
        self.net = nn.Sequential(
            nn.LayerNorm(n_in), nn.Linear(n_in, hidden), nn.GELU(),
            nn.Linear(hidden, hidden), nn.GELU(),
            nn.Linear(hidden, components * (1 + D + D * (D + 1) // 2)),
        )  # fmt: skip
        nn.init.normal_(self.net[-1].weight, std=0.01)
        nn.init.zeros_(self.net[-1].bias)
        # the components start apart: a cool giant, a dwarf, a metal-poor star, ...
        first = torch.tensor(
            [[-0.2, -0.5, 0.2, 0, 0], [0.7, 1.2, 0.3, -0.2, 0], [0.0, -0.8, -1.0, 0.7, 0]]
        )  # fmt: skip
        self.mean0 = nn.Parameter(first.repeat(-(-components // 3), 1)[:components])
        self.log_sd0 = nn.Parameter(torch.full((components, D), math.log(0.4)))

    def forward(self, z):
        return _mixture(self.net(z.float()), self.k, self.mean0, self.log_sd0)


class Population:
    """A mixture that is the same for every star: the prior of ``fit_shared``."""

    def __init__(self, centres):
        self.mean = centres.double()
        self.weight = self.mean.new_full((len(centres),), 1 / len(centres))
        eye = torch.eye(D, device=centres.device, dtype=torch.float64)
        self.cov = (0.25 * eye).repeat(len(centres), 1, 1)
        self.sums = None

    def __call__(self, n: int):
        logw = self.weight.log()
        return tuple(a.expand(n, *a.shape) for a in (logw, self.mean, self.cov))

    @torch.no_grad()
    def learn(self, lp, mean, cov, rate: float):
        """An expectation-maximisation step from the stars' posteriors, averaged with
        the earlier ones (``rate`` = 1: these stars alone)."""
        w = torch.softmax(self.weight.log() + lp.sum(-1), 1)
        second = cov + mean[..., :, None] * mean[..., None, :]
        new = [w.sum(0) / len(w), torch.einsum("nk,nki->ki", w, mean) / len(w),
               torch.einsum("nk,nkij->kij", w, second) / len(w)]  # fmt: skip
        if self.sums is not None:
            new = [a + rate * (b - a) for a, b in zip(self.sums, new, strict=True)]
        self.sums = new
        n = new[0] + 1e-9
        self.weight = (n + 1e-4) / (n + 1e-4).sum()
        self.mean = new[1] / n[:, None]
        spread = new[2] / n[:, None, None]
        spread = spread - self.mean[..., :, None] * self.mean[..., None, :]
        # as if a thousandth of the stars had the first width
        eye = torch.eye(D, device=n.device, dtype=n.dtype)
        n = n[:, None, None]
        self.cov = (n * spread + 1e-3 * 0.25 * eye) / (n + 1e-3)


def moments(mixture):
    """Mean ``[B, 5]`` and covariance ``[B, 5, 5]`` of a mixture."""
    logw, mean, cov = mixture
    w = logw.exp()
    mu = (w[..., None] * mean).sum(1)
    d = mean - mu[:, None]
    return mu, (w[..., None, None] * (cov + d[..., None] * d[..., None, :])).sum(1)


# ---------------------------------------------------------------- shared stars


def _beyond_first(prior, b: Batch, maps):
    """Log density of all records of each star given its first one, and what
    ``star_loglik`` returns."""
    out = star_loglik(prior, b, maps, 2)
    joint = torch.logsumexp(prior[0] + out[0].sum(-1), 1)
    return joint - torch.logsumexp(prior[0] + out[0][..., 0], 1), out


def _pairs(prior, b: Batch, maps):
    """What each star says about pairs of maps: the catalogues ``[N], [N]``, the weight
    ``[N, 25]`` between their labels, and their terms ``[N, P], [N, P]``.

    The likeliest component of the star is taken, with the maps linearised at the star,
    and a record counts as much as it is likely to be no failed fit."""
    lp, mean, cov = star_loglik(prior, b, maps, 2)
    k = (prior[0] + lp.sum(-1)).argmax(1)
    row = torch.arange(len(k), device=k.device)
    x, after = mean[row, k][:, None], cov[row, k][:, None]
    before = prior[2][row, k][:, None]
    q = maps.look_up(b.cat, x.dtype)
    h, jac, phi = publish(x, q["beta"], q["lo"], q["hi"])
    seen = torch.isfinite(b.y)
    on = seen.to(x.dtype)
    eye = torch.eye(D, device=x.device, dtype=x.dtype)
    noise = q["noise"] + torch.diag_embed((q["factor"] * b.e).square())
    both = on[..., :, None] * on[..., None, :]
    nu = torch.where(seen, b.y.to(x.dtype) - h, 0.0)
    near = (noise + jac @ after @ jac.mT) * both + eye * (1 - on)[..., None]
    wide = near + torch.diag(x.new_tensor(FAILED) ** 2) * both
    n = seen.sum(-1)
    fine = _gauss(nu, _factor(near), n)[0] + F.logsigmoid(-q["failed"])
    bad = _gauss(nu, _factor(wide), n)[0] + F.logsigmoid(q["failed"])
    gate = torch.sigmoid(fine - bad).clamp_min(1e-6)

    def weight(first: bool):
        """Inverse covariance of the records' residuals: of the first, or of all."""
        r = 1 if first else b.cat.shape[1]
        j = (jac * on[..., None])[:, :r].flatten(1, 2)
        s = j @ before[:, 0] @ j.mT
        own = noise * both / gate[..., None, None] + eye * (1 - on)[..., None]
        own = own[:, :r]
        s = s.view(-1, r, D, r, D)
        i = torch.arange(r, device=x.device)
        s[:, i, :, i, :] += own.transpose(0, 1)
        w = torch.cholesky_inverse(_factor(s.reshape(-1, r * D, r * D)))
        out = on[:, :r].flatten(1)
        return (w * out[:, :, None] * out[:, None, :]).view(-1, r, D, r, D)

    w = weight(False)
    w[:, 0, :, 0, :] -= weight(True)[:, 0, :, 0, :]
    there = b.cat >= 0
    star, one, two = (there[:, :, None] & there[:, None, :]).nonzero(as_tuple=True)
    return (b.cat[star, one], b.cat[star, two],
            w[star, one, :, two, :].reshape(-1, D * D), phi[star, one], phi[star, two])  # fmt: skip


def _objective(records, stars, maps, people, batch: int, seed: int) -> float:
    """Minus the log posterior of the maps over all ``stars``; sets ``maps.own.grad``."""
    gen = torch.Generator(records.device).manual_seed(seed)
    maps.zero_grad(set_to_none=True)
    total = 0.0
    for part in stars.split(batch):
        b = records.draw(part, gen)
        loss = -_beyond_first(people(len(part)), b, maps)[0].sum()
        loss.backward()
        total += float(loss.detach())
    prior = -maps.log_prior()
    prior.backward()
    return total + float(prior.detach())


@torch.no_grad()
def _precision(records, stars, maps, people, batch: int, seed: int):
    """Precision of all free map terms together, from all ``stars`` and the prior."""
    n_cat = len(maps.lo)
    gen = torch.Generator(records.device).manual_seed(seed)
    blocks = {}
    for part in stars.split(batch):
        b = records.draw(part, gen)
        c1, c2, w, f1, f2 = _pairs(people(len(part)), b, maps)
        order = (c1 * n_cat + c2).argsort()
        pair, size = (c1 * n_cat + c2)[order].unique_consecutive(return_counts=True)
        size = size.tolist()
        terms = (f1[order][:, :, None] * f2[order][:, None, :]).flatten(1)
        for p, a, f in zip(
            pair.tolist(), w[order].split(size), terms.split(size), strict=True
        ):
            blocks[p] = blocks.get(p, 0) + a.mT @ f
    free = maps.free.flatten().nonzero()[:, 0]
    place = torch.full((maps.free.numel(),), -1, device=free.device)
    place[free] = torch.arange(len(free), device=free.device)
    a = torch.diag(maps.sd.flatten().double().repeat(n_cat)[free] ** -2)
    for p, block in blocks.items():
        c, d = divmod(p, n_cat)
        i, j = place[maps.index(c)], place[maps.index(d)]
        block = block.view(D, D, P, P).permute(0, 2, 1, 3).reshape(D * P, D * P)
        ki, kj = i >= 0, j >= 0
        if bool(ki.any()) and bool(kj.any()):
            a[i[ki][:, None], j[kj]] += block[ki][:, kj]
    return 0.5 * (a + a.mT)


def _settle(records, stars, maps, people, batch, seed, evaluations=15):
    """Move all maps to the best fit, by L-BFGS in units of their joint uncertainty.
    Returns the loss and the typical move in these units."""
    a = _precision(records, stars, maps, people, batch, seed)
    free = maps.free.flatten().nonzero()[:, 0]
    low = torch.linalg.cholesky(a)
    sd = maps.sd.flatten().double().repeat(len(maps.lo))[free]
    first = maps.own.detach().flatten().double()[free]
    move = torch.zeros(len(free), dtype=torch.float64, device=free.device, requires_grad=True)  # fmt: skip
    opt = torch.optim.LBFGS([move], max_iter=evaluations, max_eval=evaluations,
                            tolerance_change=1e-3, tolerance_grad=1e-2,
                            history_size=20, line_search_fn="strong_wolfe")  # fmt: skip

    def put():
        step = torch.linalg.solve_triangular(low.mT, move.detach()[:, None], upper=True)
        with torch.no_grad():
            maps.own.view(-1)[free] = (first + step[:, 0] / sd).float()

    def closure():
        put()
        loss = _objective(records, stars, maps, people, batch, seed)
        grad = (maps.own.grad.flatten().double()[free] / sd)[:, None]
        move.grad = torch.linalg.solve_triangular(low, grad, upper=False)[:, 0]
        return loss

    loss = opt.step(closure)
    put()
    return float(loss), float(move.detach().square().mean().sqrt())


def fit_shared(records: Records, stars, maps: SurveyMaps, steps=1000, batch=20_000,
               lr=0.03, components=12, rounds=10, seed=0, log=print):  # fmt: skip
    """Fit ``maps`` (in place) to ``stars``, whose records are of two or more groups.

    What counts is each record given the ones before it, in random order, so only
    differences between catalogues teach the maps. The distribution of the stars
    themselves (``Population``) is learned beside them, from all records: with a flat
    prior in its place, noisy values would bend the maps.

    Adam finds the noise and a first map; then all stars move all maps together
    (``_settle``), because a shift that all catalogues share is seen only against the few
    stars of the reference catalogues. Returns the ``Population`` and the precision of
    all free map terms (in the order of ``maps.free``).
    """
    gen = torch.Generator(records.device).manual_seed(seed)
    stars = torch.as_tensor(stars, device=records.device)
    # stars with equally many records together: ``_settle`` then pads little
    stars = stars[records.count[stars].argsort(stable=True)]
    some = stars[
        torch.randperm(len(stars), generator=gen, device=stars.device)[:20_000]
    ]
    y = records.draw(some, gen).y.flatten(0, 1)
    full = y[torch.isfinite(y[:, :3]).all(1)]
    people = Population(torch.nan_to_num(full[:components]))
    noise = [maps.log_floor, maps.mix, maps.log_error, maps.failed]
    mapped = bool(maps.free.any())
    n = min(batch, len(stars))

    def descend(steps, free):
        """Adam on the noise and, if ``free``, the maps; the population follows."""
        maps.own.requires_grad_(free)
        opt = torch.optim.Adam(noise + [maps.own] * free, lr=lr, betas=(0.9, 0.99))
        warm = max(steps // 20, 1)
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt,
            lambda s: min((s + 1) / warm, 0.5 * (1 + math.cos(math.pi * s / steps))),
        )
        for _ in range(steps):
            rows = torch.randint(len(stars), (n,), device=stars.device, generator=gen)
            opt.zero_grad(set_to_none=True)
            loss = -maps.log_prior() / len(stars)
            loss.backward()
            total, seen = float(loss.detach()), []
            for part in stars[rows.sort()[0]].chunk(4):  # little padding, as above
                b = records.draw(part, gen)
                gain, (lp, mean, cov) = _beyond_first(people(len(part)), b, maps)
                loss = -gain.sum() / n
                loss.backward()
                total += float(loss.detach())
                seen.append((lp.detach().sum(-1, keepdim=True), mean.detach(), cov.detach()))  # fmt: skip
            opt.step()
            sched.step()
            people.learn(*map(torch.cat, zip(*seen, strict=True)), rate=0.1)
        maps.own.requires_grad_(True)
        return total

    log(f"shared stars: {len(stars)}, loss {descend(steps, mapped):.4f}")
    if not mapped:
        return people, None
    for turn in range(rounds):
        loss, move = _settle(records, stars, maps, people, n, seed)
        log(
            f"  round {turn + 1}: loss per star {loss / len(stars):.5f}, moved {move:.2f} sigma"
        )
        if move < 0.1:
            break
        # a moved scale moves the population and the noise, and these the scale
        descend(max(steps // 4, 1), False)
    return people, _precision(records, stars, maps, people, n, seed)


@torch.no_grad()
def posterior(records, stars, maps, people, batch=20_000, seed=0):
    """Mean labels ``[N, 5]`` of ``stars`` from all their records."""
    out, gen = [], torch.Generator(records.device).manual_seed(seed)
    for part in torch.as_tensor(stars, device=records.device).split(batch):
        prior = people(len(part))
        lp, mean, cov = star_loglik(prior, records.draw(part, gen), maps, 2)
        out.append(moments((torch.log_softmax(prior[0] + lp.sum(-1), 1), mean, cov))[0])
    return torch.cat(out)


@torch.no_grad()
def on_references(records, stars, maps, people, most=5000):
    """The same fit with the references as the common scale: ``(maps, people)``.

    Hundreds of thousands of stars without a reference would bend a common scale that is
    tied to a few thousand reference stars, wherever quadratic maps and a Gaussian
    mixture describe them imperfectly. So ``fit_shared`` leaves the common scale free
    (``tied`` maps: the references of a label have a map too, one for all of them), and
    here that map becomes the scale: it is taken out of all other maps.
    """
    x = posterior(records, stars, maps, people)
    beta = maps.beta().double()
    at = records.start[stars].repeat_interleave(records.count[stars])
    nth = torch.arange(len(at), device=at.device)
    first = records.count[stars].cumsum(0) - records.count[stars]
    star = torch.arange(len(stars), device=at.device).repeat_interleave(records.count[stars])  # fmt: skip
    cat = records.cat[at + nth - first[star]]
    new = SurveyMaps(maps.reference.cpu(), maps.lo.cpu(), maps.hi.cpu()).to(x.device)
    new.load_state_dict(maps.state_dict())
    new.start.zero_()
    new.free &= ~new.reference[..., None]
    ties = []
    for k in range(D):
        of = maps.reference[:, k].nonzero()[:, 0]
        on = x[star[torch.isin(cat, of)]] if len(of) else x
        q = torch.tensor([0.01, 0.99], dtype=x.dtype, device=x.device)
        ties.append((beta[of[0], k] if len(of) else beta.new_zeros(P), *on.quantile(q, 0)))  # fmt: skip

    def to_scale(x):
        """Labels on the references' scale, and the derivative."""
        out, jac = [], []
        for k, (b, lo, hi) in enumerate(ties):
            phi, dphi = basis(x, lo, hi)
            out.append(x[..., k] + phi @ b)
            jac.append(torch.eye(D, device=x.device, dtype=x.dtype)[k] + b @ dphi)
        return torch.stack(out, -1), torch.stack(jac, -2)

    own = torch.zeros_like(beta)
    for c in range(len(beta)):
        own_stars = x[star[cat == c]]
        if not len(own_stars):
            continue
        own_stars = own_stars[:: -(-len(own_stars) // most)]
        there = to_scale(own_stars)[0]
        if len(there) >= 10:
            low, high = there.quantile(there.new_tensor([0.01, 0.99]), 0)
            new.lo[c], new.hi[c] = low.float(), high.float()
        gap = publish(own_stars, beta[c], maps.lo[c].double(), maps.hi[c].double())[0] - there  # fmt: skip
        phi = basis(there, new.lo[c].double(), new.hi[c].double())[0]
        for k in range(D):
            on = new.free[c, k]
            if on.any():
                f = phi[:, on] * new.sd[k, on]
                a = f.T @ f / 0.01**2 + torch.eye(int(on.sum()), device=f.device, dtype=f.dtype)  # fmt: skip
                own[c, k, on] = torch.linalg.solve(a, f.T @ gap[:, k] / 0.01**2)
    new.own.copy_(own.float())
    moved = Population(people.mean)
    moved.weight = people.weight
    moved.mean, jac = to_scale(people.mean)
    moved.cov = jac @ people.cov @ jac.mT
    return new, moved


# ---------------------------------------------------------------- one label at a time


@dataclass
class Published:
    """Distribution of the published values of one record per star: a mixture with
    ``mean``, ``star`` (variance of the prediction) and ``noise`` per label."""

    logw: torch.Tensor  # [B, K]
    mean: torch.Tensor  # [B, K, 5]
    star: torch.Tensor  # [B, K, 5]
    noise: torch.Tensor  # [B, 5]
    failed: torch.Tensor  # [B] logit

    def label(self, k: int, shrink=None, to=None, width=1.0):
        """Log weights, means and variances ``[B, 2K]`` of label ``k``: each component as
        it is and as a failed fit. With ``shrink``, the means move towards ``to``."""
        mean, var = self.mean[..., k], self.star[..., k] * width**2
        if shrink is not None:
            mean = to[:, None] + shrink * (mean - to[:, None])
        var = var + self.noise[:, None, k]
        ok, bad = F.logsigmoid(-self.failed), F.logsigmoid(self.failed)
        return (
            torch.cat([self.logw + ok[:, None], self.logw + bad[:, None]], 1),
            torch.cat([mean, mean], 1),
            torch.cat([var, var + FAILED[k] ** 2], 1),
        )

    def centre(self, k: int):
        return (self.logw.exp() * self.mean[..., k]).sum(1)


def published(mixture, cat, e, maps: SurveyMaps) -> Published:
    """What catalogue ``cat [B]`` would publish, with errors ``e [B, 5]``."""
    logw, mean, cov = mixture
    q = {k: v[:, None] for k, v in maps.look_up(cat, mean.dtype).items()}
    h, jac, _ = publish(mean, q["beta"], q["lo"], q["hi"])
    star = (jac @ cov @ jac.mT).diagonal(dim1=-2, dim2=-1)
    noise = q["noise"][:, 0].diagonal(dim1=-2, dim2=-1)
    noise = noise + (q["factor"][:, 0] * e).square()
    return Published(logw, h, star, noise, q["failed"][:, 0])


def log_density(mix1d, y):
    """Log density of a 1-d mixture at ``y [B, ...]``."""
    logw, mean, var = mix1d
    shape = (len(y),) + (1,) * (y.ndim - 1) + (-1,)
    logw, mean, var = (a.view(shape) for a in (logw, mean, var))
    lp = -0.5 * ((y[..., None] - mean).square() / var + var.log() + LOG_2PI)
    return torch.logsumexp(logw + lp, -1)


def bits(p, q, nodes: int = 24):
    """Kullback-Leibler divergence ``[B]`` of the 1-d mixture ``p`` from ``q``, in bits."""
    u, w = np.polynomial.hermite_e.hermegauss(nodes)
    u, w = (p[1].new_tensor(a) for a in (u, w / w.sum()))
    y = p[1][..., None] + p[2].sqrt()[..., None] * u  # [B, K, nodes]
    gain = log_density(p, y) - log_density(q, y)
    return ((p[0].exp()[..., None] * w * gain).sum((1, 2)) / LOG2).clamp_min(0)


def cdf(p, y):
    logw, mean, var = p
    return (logw.exp() * torch.special.ndtr((y[:, None] - mean) / var.sqrt())).sum(1)
