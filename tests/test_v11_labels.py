"""v11/labels.py on made-up stars: the likelihood against the exact one, the maps of
made-up catalogues, and the bits."""

import math

import numpy as np
import torch
from scipy.stats import multivariate_normal

from masked_stellar_autoencoder.data.sensus_records import votes
from masked_stellar_autoencoder.v11 import labels as L

WIDE = np.full((1, L.D), 9.0)


def _maps(n, **kw):
    ref = np.zeros((n, L.D), bool)
    return L.SurveyMaps(ref, np.repeat(-WIDE, n, 0), np.repeat(WIDE, n, 0), **kw)


def _records(star, cat, y, e=None, group=None, n=None):
    e = np.zeros_like(y) if e is None else e
    group = cat if group is None else group
    none = np.full(len(y), np.nan)
    return L.Records(star, cat, group, y, e, none, n or int(np.max(star)) + 1)


def test_likelihood_is_that_of_all_records_together():
    rng = np.random.default_rng(0)
    maps = _maps(3)
    with torch.no_grad():
        # linear maps and no failures: then the answer is a plain Gaussian
        maps.own[:, :, :4] = torch.from_numpy(rng.normal(0, 1, (3, L.D, 4)))
        maps.mix.copy_(torch.from_numpy(rng.normal(0, 0.5, (3, L.D, L.D))))
        maps.failed.fill_(-1e3)
    y = rng.normal(0, 0.5, (3, L.D)).astype("f4")
    e = np.full((3, L.D), 0.1, "f4")
    y[1, [0, 3]] = np.nan
    b = _records([0, 0, 0], np.arange(3), y, e).draw([0])
    mean = torch.from_numpy(rng.normal(0, 0.3, (1, 1, L.D)))
    low = torch.from_numpy(np.tril(rng.normal(0, 0.2, (L.D, L.D))) + 0.3 * np.eye(L.D))
    mix = torch.zeros(1, 1, dtype=torch.float64), mean, (low @ low.T)[None, None]
    got = L.total_loglik(mix, b, maps)[0].item()

    beta, noise = maps.beta().detach().double().numpy(), maps.noise().detach().numpy()
    jac = np.concatenate([np.eye(L.D) + np.pad(beta[c][:, 1:4], ((0, 0), (0, 2))) for c in range(3)])  # fmt: skip
    mu = jac @ mean[0, 0].numpy() + beta[:, :, 0].ravel()
    s = jac @ (low @ low.T).numpy() @ jac.T
    for c in range(3):
        at = slice(c * L.D, (c + 1) * L.D)
        s[at, at] += noise[c] + 0.01 * np.eye(L.D)
    ok = np.isfinite(y.ravel())
    want = multivariate_normal(mu[ok], s[np.ix_(ok, ok)]).logpdf(y.ravel()[ok])
    assert abs(got - want) < 1e-3


def test_one_vote_per_spectrum_and_floors():
    y = np.zeros((4, L.D), "f4") + np.arange(4)[:, None]
    r = _records([0, 0, 0, 1], np.array([0, 1, 2, 0]), y, group=np.array([5, 5, 6, 5]))
    seen = set()
    for seed in range(20):
        b = r.draw([1, 0], torch.Generator().manual_seed(seed))
        assert b.cat.shape == (2, 2) and b.cat[0].tolist() == [0, -1]
        assert 2 in b.cat[1].tolist()
        seen |= set(b.cat[1].tolist())
        assert (b.y[1, :, 0] == b.cat[1]).all()
    assert seen == {0, 1, 2}
    # a value known only to be below a floor pulls the star down
    b.y[:], b.floor[:] = torch.nan, torch.tensor(-1.0)
    mix = tuple(
        t.expand(2, *t.shape)
        for t in (torch.zeros(1), torch.zeros(1, L.D), torch.eye(L.D)[None])
    )
    low = tuple(t.clone() for t in mix)
    low[1][..., L.FE_H] = -2.0
    maps = _maps(3)
    assert (L.total_loglik(low, b, maps) > L.total_loglik(mix, b, maps)).all()


def made_up(n=40_000, seed=0):
    """Stars of four surveys and three small reference catalogues, with known maps."""
    rng = np.random.default_rng(seed)
    giant = rng.random(n) < 0.5
    x = np.where(
        giant[:, None],
        rng.normal([-0.3, -0.4, 0.2, 0.0, 0.0], [0.3, 0.6, 0.4, 0.4, 0.4], (n, 5)),
        rng.normal([0.7, 1.2, 0.4, -0.2, 0.0], [0.6, 0.2, 0.3, 0.3, 0.3], (n, 5)),
    )
    true = _maps(7)
    ref = np.zeros((7, L.D), bool)
    ref[4, 0] = ref[5, 1] = ref[6, 2:] = True
    with torch.no_grad():
        true.own[:4, :, :10] = torch.from_numpy(
            rng.normal(0, 0.7, (4, L.D, 10))
        ).float()
    beta = true.beta()
    share = [0.6, 0.5, 0.4, 0.3, 0.01, 0.02, 0.03]
    star, cat, y, e = [], [], [], []
    for c, p in enumerate(share):
        on = np.flatnonzero(rng.random(n) < p)
        low, hi = true.lo[c].double(), true.hi[c].double()
        h = L.publish(torch.from_numpy(x[on]), beta[c].double(), low, hi)[0]
        sd = np.array(L.FLOOR) * (0.5 if ref[c].any() else 1 + 0.2 * c)
        err = 0.5 * sd * rng.uniform(0.5, 1.5, (len(on), 1)) * np.ones(L.D)
        z = rng.normal(size=(len(on), L.D))
        z = 0.8 * z + 0.6 * z[:, :1]  # the errors of the labels move together
        v = h.detach().numpy() + sd * z + err * rng.normal(size=err.shape)
        bad = rng.random(len(on)) < 0.02
        v[bad] += rng.normal(0, L.FAILED, (bad.sum(), L.D))
        if ref[c].any():
            v[:, ~ref[c]] = np.nan
        star.append(on), cat.append(np.full(len(on), c)), y.append(v), e.append(err)
    star, cat = np.concatenate(star), np.concatenate(cat)
    y, e = np.concatenate(y).astype("f4"), np.concatenate(e).astype("f4")
    return x, _records(star, cat, y, e, n=n), true, ref


def test_shared_stars_give_the_maps_back():
    torch.manual_seed(0)
    x, records, true, ref = made_up()
    maps = L.SurveyMaps(ref, true.lo, true.hi, tied=True)
    shared = np.flatnonzero(records.count.numpy() > 1)
    people, precision = L.fit_shared(records, shared[:6000], maps, 60, 2000, components=4, rounds=3)  # fmt: skip
    free = maps.free
    maps, _ = L.on_references(records, torch.as_tensor(shared[:6000]), maps, people)
    assert not maps.beta()[torch.as_tensor(ref)].any()
    precision = precision[maps.free[free]][:, maps.free[free]]
    at = torch.tensor([[-0.3, -0.4, 0.2, 0, 0], [0.7, 1.2, 0.4, 0, 0], [0.2, 0.4, -0.4, 0, 0]])  # fmt: skip
    for c in range(4):
        with torch.no_grad():
            got = L.publish(at, maps.beta()[c], maps.lo[c], maps.hi[c])[0]
            want = L.publish(at, true.beta()[c], true.lo[c], true.hi[c])[0]
        off = L.to_physical(got) - L.to_physical(want)
        limit = torch.tensor([60.0, 0.08, 0.05, 0.04, 0.06])
        assert (off.abs() < limit).all(), (c, off)
    # a tethered map starts where the fit ended, and only the chosen ones can move
    before = maps.beta().detach().clone()
    maps.tether(precision, np.arange(7) < 2)
    torch.testing.assert_close(maps.beta(), before)
    with torch.no_grad():
        maps.move.fill_(1.0)
    moved = (maps.beta() - before).abs().amax((1, 2))
    assert (moved[:2] > 0).all() and (moved[2:] < 1e-6).all()


def test_bits_of_gaussians():
    def one(mean, sd):
        return torch.zeros(1, 1), torch.tensor([[mean]]), torch.tensor([[sd**2]])

    # half the width: 1 bit from the width, less what the narrower one loses
    want = (math.log(2) + 0.5 * (0.25 + 1.0) - 0.5) / math.log(2)
    assert abs(L.bits(one(1.0, 0.5), one(0.0, 1.0)).item() - want) < 1e-4
    assert L.bits(one(0.0, 1.0), one(0.0, 1.0)).item() == 0


def test_a_copied_value_shares_the_vote_of_its_source():
    star = np.array([0, 0, 0, 1, 1, 2, 2, 3, 3])
    cat = np.array([0, 1, 2, 0, 1, 0, 1, 0, 1])  # 0 is a compilation
    y = np.full((9, L.D), np.nan)
    y[:, L.FE_H] = [-1.0, -1.0, -1.1, 0.2, 0.3, 0.5, 0.5, -2.0, -2.2]
    y[:, 0] = [0.1, 0.1, 0.1, 0.0, 0.0, 0.4, 0.6, 0.3, 0.3]  # star 2 differs in Teff
    y[-2:, 1] = -1.4  # star 3 has the same Teff and log g
    vote = votes(star, cat, y, np.array([5, 6, 7]), np.array([True, False, False]))
    assert vote.tolist() == [6, 6, 7, 5, 6, 5, 6, 6, 6]


def test_very_precise_values_keep_the_likelihood_finite():
    torch.manual_seed(0)
    _, records, maps, _ = made_up()
    with torch.no_grad():
        maps.log_floor[:, :2], maps.log_error[:] = -8.0, -9.0
    stars = torch.arange(len(records.count))[records.count > 1]
    raw = torch.randn(len(stars), 3 * 21, requires_grad=True)
    mixture = L._mixture(3 * raw, 3, torch.zeros(5), torch.zeros(5))
    value = L.total_loglik(mixture, records.draw(stars), maps)
    assert torch.isfinite(value).all()
    assert torch.isfinite(torch.autograd.grad(value.sum(), raw)[0]).all()
