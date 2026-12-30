#!/usr/bin/env python
"""Train the v11 network on the labels of a sensus release, all surveys at once.

usage: train_labels_v11.py --labels CFG --config CFG --prepared DIR --out DIR
       [--freeze DIR] [--arms learned,frozen,none] [--device cuda] [--workers N]
       [--stages records,maps,train,score] [--give DIR]

The network gives each star one joint distribution of Teff, log g, [Fe/H], [alpha/Fe] and
[C/Fe] on a common scale. Every published value of the star is compared with it through
the map of its catalogue (``v11/labels.py``), so no survey has to be corrected first.
Three arms ask what the maps are worth:

* ``learned``: maps fitted to stars that catalogues share, which the network may then
  move within their uncertainty;
* ``frozen``: the same maps, fixed;
* ``none``: no maps; every catalogue is taken to be on the common scale.

Two small networks learn beside it what one would guess without the star's own data:
Teff, log g and [Fe/H] from brightness, sky position and dust; [alpha/Fe] and [C/Fe] from
the predicted Teff, log g and [Fe/H] with brightness, parallax and dust. The bits of a
value are the divergence of the prediction from this guess. They are right if they agree
with the gain in log2 likelihood of held-out labels, which the report compares.

``--prepared`` is the ``data`` folder of a run of ``pretraining_control.py``: inputs,
errors, faint donors and the stars' roles. Training stars are in FIT; one half of DEV
(CHOOSE) picks the best step and sets the small correction of widths and bits, the other
half (SCORE) is scored. CAL and TEST are not read. The network starts from random weights.

Every output is skipped when it exists: ``records.npz``, ``maps/*.pt``, ``train/*.pt``,
``preds/*.npz``; ``maps.json``, ``metrics.json`` and ``report.md`` are written each time.
A run without a GPU can do the records and maps for a later one: ``--give`` hands them to
the folder of that run, unless it has begun.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import shutil
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from pretraining_control import CHOOSE, HIDDEN, SCORE, TRAIN, typical_error

from masked_stellar_autoencoder.data import sensus, sensus_records
from masked_stellar_autoencoder.data.msa_split import FREEZE, PARTITIONS, MsaSplit
from masked_stellar_autoencoder.training.degrade import Columns, FaintDonors
from masked_stellar_autoencoder.v11 import labels as L
from masked_stellar_autoencoder.v11.config import ModelConfig
from masked_stellar_autoencoder.v11.model import MSAv11
from masked_stellar_autoencoder.v11.schema import load_registry

ARMS = ("learned", "frozen", "none")
LIGHTS = ("as observed", "made fainter", "without XP")
NAMES = dict(
    teff="Teff", logg="log g", fe_h="[Fe/H]", alpha="[alpha/Fe]", c_fe="[C/Fe]"
)
# Weight, at the start, of a plain regression on the most likely labels of each star. The
# likelihood alone first makes the encoder's output equal for all stars, and it then takes
# hundreds of steps to use its inputs.
START = 10.0
PLACES = {  # Teff, log g, [Fe/H], [alpha/Fe], [C/Fe]
    "red giant": (4800, 2.5, -0.3, 0.05, -0.1),
    "Sun": (5770, 4.44, 0.0, 0.0, 0.0),
    "metal-poor giant": (4900, 2.0, -2.0, 0.3, -0.2),
}
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:7.0f} s]", *a, flush=True)


# ---------------------------------------------------------------- records


def collect(a, cfg, out: Path):
    """``records.npz``: the records of the prepared stars (star = their row), and of
    further FIT stars that catalogues share (rows after them)."""
    path = out / "records.npz"
    if path.exists():
        return
    release = sensus.open_release(cfg["release"], cfg["lock_sha256"], a.releases)
    split = MsaSplit.from_freeze(a.freeze)
    log("reading", release.path)
    d = sensus_records.read(release, cfg, a.workers, log)
    ids, star = np.unique(d.pop("source_id"), return_inverse=True)
    part = release.partition(split, ids)
    with np.load(a.prepared / "stars.npz") as z:
        dr3, role = z["source_id"], z["role"]
    row = match(ids, dr3, *release.dr3_pairs())
    fit, dev = (part == PARTITIONS.index(p) for p in ("FIT", "DEV"))
    there = row >= 0
    row[there & ~np.where(role[row] == TRAIN, fit, dev)] = -1
    on = fit[star]
    n_cat = len(d["names"])
    both = sensus_records.shared(star[on], d["cat"][on], np.int64(d["vote"][on]), n_cat, cfg["enough"])  # fmt: skip
    extra = both[row[both] < 0]
    row[extra] = len(dr3) + np.arange(len(extra))
    keep = row[star] >= 0
    for k in ("cat", "vote", "y", "e", "floor"):
        d[k] = d[k][keep]
    star = row[star][keep]
    n = np.bincount(d["cat"][star < len(dr3)], minlength=n_cat)
    log(f"{len(star)} records of {len(np.unique(star[star < len(dr3)]))} prepared stars;"
        f" {len(both)} shared stars, {len(extra)} of them not prepared")  # fmt: skip
    tmp = path.with_name("records.tmp.npz")
    np.savez(tmp, star=star, shared=row[both], n_stars=len(dr3) + len(extra), n_records=n, **d)  # fmt: skip
    os.replace(tmp, path)


def match(ids, dr3, dr4_pair, dr3_pair) -> np.ndarray:
    """The row in ``dr3`` of each DR4 id, through the release's pairs; -1 without one."""
    order = np.argsort(dr3)
    at = np.minimum(np.searchsorted(dr3[order], dr3_pair), len(dr3) - 1)
    good = dr3[order][at] == dr3_pair
    to = order[at[good]]
    i = np.minimum(np.searchsorted(ids, dr4_pair[good]), len(ids) - 1)
    ok = ids[i] == dr4_pair[good]
    i, to = i[ok], to[ok]
    # one DR4 source per DR3 star, and the reverse
    _, first = np.unique(to, return_index=True)
    row = np.full(len(ids), -1)
    row[i[first]] = to[first]
    return row


def load_records(out: Path):
    with np.load(out / "records.npz") as z:
        return {k: z[k] for k in z.files}


def records_of(d, device, keep=None) -> L.Records:
    k = np.ones(len(d["star"]), bool) if keep is None else keep
    return L.Records(d["star"][k], d["cat"][k], d["vote"][k], d["y"][k], d["e"][k],
                     d["floor"][k], int(d["n_stars"]), device)  # fmt: skip


def new_maps(d, mapped: bool, tied=False) -> L.SurveyMaps:
    published = np.zeros(d["reference"].shape, bool)
    for k in range(L.D):
        published[np.unique(d["cat"][np.isfinite(d["y"][:, k])]), k] = True
    return L.SurveyMaps(d["reference"], d["lo"], d["hi"], mapped, published, tied)


# ---------------------------------------------------------------- first maps


def fit_maps(a, cfg, out: Path):
    """``maps/{mapped,none}.pt``: maps (or only noise) from the shared stars."""
    d = load_records(out)
    (out / "maps").mkdir(exist_ok=True)
    records = None
    for name in ("mapped", "none"):
        path = out / "maps" / f"{name}.pt"
        if path.exists():
            continue
        records = records or records_of(d, a.device)
        log(f"first maps: {name}")
        mapped = name == "mapped"
        maps = new_maps(d, mapped, tied=mapped).to(a.device)
        people, precision = L.fit_shared(records, d["shared"], maps, log=log, **cfg["shared"])  # fmt: skip
        if mapped:
            free = maps.free
            stars = torch.as_tensor(d["shared"], device=a.device)
            maps, people = L.on_references(records, stars, maps, people)
            on = maps.free[free]
            torch.save(precision[on][:, on], out / "maps" / "precision.pt")
        state = dict(maps=maps.state_dict())
        state["people"] = dict(weight=people.weight, mean=people.mean, cov=people.cov)
        torch.save(state, path)


def first_maps(a, d, out: Path, mapped: bool):
    state = torch.load(out / "maps" / f"{'mapped' if mapped else 'none'}.pt", a.device)
    maps = new_maps(d, mapped).to(a.device)
    maps.load_state_dict(state["maps"])
    people = L.Population(state["people"]["mean"])
    people.weight, people.cov = state["people"]["weight"], state["people"]["cov"]
    return maps, people


@torch.no_grad()
def describe_maps(a, d, out: Path, role):
    """``maps.json``: the check on held-out stars, and per catalogue its offset from the
    common scale at a few places, its noise beyond the published errors, its share of
    failed fits and its number of shared stars."""
    held = check_maps(a, d, out, role)
    maps, _ = first_maps(a, d, out, True)
    n = len(d["names"])
    use = np.isin(d["star"], d["shared"])
    seen = np.isfinite(d["y"])
    noise = maps.noise().diagonal(dim1=1, dim2=2).sqrt().cpu().numpy() * L.UNIT
    rows = []
    for c in np.argsort(-d["n_records"]):
        on = d["cat"] == c
        rows.append(dict(
            catalogue=str(d["names"][c]), group=int(d["group"][c]),
            records=int(d["n_records"][c]), shared=int((on & use).sum()),
            values=np.sum(seen[on & use], 0).tolist(), reference=d["reference"][c].tolist(),
            noise=noise[c].tolist(), failed=float(torch.sigmoid(maps.failed[c])),
            offset={k: offset(maps, c, x) for k, x in PLACES.items()},
        ))  # fmt: skip
    assert len(rows) == n
    (out / "maps.json").write_text(json.dumps(dict(held_out=held, catalogues=rows), indent=1))  # fmt: skip
    return held


def offset(maps, c: int, place) -> list[float]:
    """Published minus common scale (K, dex) for a star at ``place``."""
    x = maps.lo.new_tensor(L.to_scaled(np.array(place)).tolist())
    y = L.publish(x, maps.beta()[c], maps.lo[c], maps.hi[c])[0]
    return ((y - x) * x.new_tensor(L.UNIT)).tolist()


def give(out: Path, to: Path):
    """Copy the records and maps to a run that has not begun, all at once."""
    if to.exists():
        log(f"{to} exists, so its run has begun; nothing copied")
        return
    part = to.with_name(to.name + ".part")
    shutil.rmtree(part, ignore_errors=True)
    part.mkdir(parents=True)
    shutil.copy(out / "records.npz", part)
    shutil.copytree(out / "maps", part / "maps")
    os.rename(part, to)  # fails if the run has begun meanwhile
    log("records and maps are in", to)


@torch.no_grad()
def check_maps(a, d, out: Path, role) -> list[dict]:
    """The held-out stars of each label's references, predicted from their other
    catalogues, with the maps and without."""
    n = len(role)
    held = (d["star"] < n) & (role[np.minimum(d["star"], n - 1)] != TRAIN)
    return [r for mapped in (True, False)
            for r in predict_references(d, held, *first_maps(a, d, out, mapped), mapped, a.device)]  # fmt: skip


def predict_references(d, on, maps, people, mapped, device, seed=0) -> list[dict]:
    """Error of the values that the other catalogues give for the reference stars, for
    the records ``on``. Copies of the reference's value are left out."""
    rows = []
    for k, label in enumerate(L.LABELS):
        is_ref = d["reference"][d["cat"], k]
        ref = np.flatnonzero(on & is_ref & np.isfinite(d["y"][:, k]))
        stars, at = np.unique(d["star"][ref], return_index=True)
        want = d["y"][ref[at], k]
        same = np.full(int(d["n_stars"]), -1)
        same[stars] = d["vote"][ref[at]]
        others = on & ~is_ref & (d["vote"] != same[d["star"]])
        there = np.isin(stars, d["star"][others & np.isfinite(d["y"][:, k])])
        stars, want = stars[there], want[there]
        if len(stars) < 5:
            continue
        got = L.posterior(records_of(d, device, others), stars, maps, people)
        miss = (got[:, k].cpu().numpy() - want) * L.UNIT[k]
        x = L.posterior(records_of(d, device, on), stars, maps, people).cpu().numpy()
        t, g, m = (x[:, i] * L.UNIT[i] + L.CENTRE[i] for i in range(3))
        cells = {"all": g > -9, "giants": g < L.GIANT, "[Fe/H] < -1.5": m < -1.5,
                 "dwarfs < 5300 K": (g > 4) & (t < 5300),
                 "dwarfs 5300-6000 K": (g > 4) & (t >= 5300) & (t < 6000),
                 "dwarfs > 6000 K": (g > 4) & (t >= 6000)}  # fmt: skip
        for cell, use in cells.items():
            if use.sum() >= 10:
                rows.append(dict(label=label, maps=mapped, cell=cell, n=int(use.sum()),
                                 bias=float(np.median(miss[use])), error=float(typical_error(miss[use]))))  # fmt: skip
    return rows


# ---------------------------------------------------------------- inputs


def band_of(column: str) -> str:
    """The v11 band of a column of the prepared table."""
    fixed = dict(W1="catwise_w1", W2="catwise_w2", G="gaia_g", BP="gaia_bp",
                 RP="gaia_rp", J="tmass_j", H="tmass_h", KS="tmass_ks",
                 PARALLAX="parallax", EBV="sfd_ebv", pmra="pmra", pmdec="pmdec")  # fmt: skip
    if column in fixed:
        return fixed[column]
    head, tail = column.split("_")
    if head in ("bp", "rp"):
        return f"xp_{head}_{int(tail) - 1:02d}"
    return f"{dict(SMSS='skymapper', SDSS='sdss', PS1='ps1')[tail]}_{head.lower()}"


class Sky:
    """Inputs of the prepared stars, for the network and for the guesses."""

    def __init__(self, a, feature_cols):
        self.device = torch.device(a.device)
        self.columns = c = Columns(feature_cols)
        self.x = torch.from_numpy(np.load(a.prepared / "x.npy")).to(self.device)
        self.e = torch.from_numpy(np.load(a.prepared / "e.npy")).to(self.device)
        with np.load(a.prepared / "stars.npz") as z:
            self.stars = {k: z[k] for k in ("source_id", "role", "y", "e_y")}
        with np.load(a.prepared / "donors.npz") as z:
            chol = {b: z[b] for b in c.xp}
            self.donors = FaintDonors(z["x"], z["e"], chol, c, a.device)
        self.registry = load_registry()
        place = {b: i for i, b in enumerate(self.registry.names)}
        self.use = [i for i, n in enumerate(c.names) if n not in HIDDEN]
        self.band = [place[band_of(c.names[i])] for i in self.use]
        at = c.names.index
        self.sky, self.plx, self.dust = (at("RA"), at("DEC")), at("PARALLAX"), at("EBV")
        self.xp = torch.zeros(len(c.names), dtype=torch.bool, device=self.device)
        self.xp[c.all_xp] = True

    def scaler(self, rows, most=200_000):
        """Median and robust width per band."""
        rows = rows[:: max(1, len(rows) // most)]
        x = self.x[torch.as_tensor(rows, device=self.device)][:, self.use].cpu().numpy()
        q = np.nan_to_num(np.nanpercentile(x, (15.9, 50, 84.1), axis=0))
        center = np.zeros(len(self.registry), "f4")
        scale = np.ones(len(self.registry), "f4")
        width = (q[2] - q[0]) / 2
        center[self.band], scale[self.band] = q[1], np.where(width > 0, width, 1.0)
        return center, scale

    def draw(self, rows, faint=0.0, hide_xp=0.0, generator=None):
        """Table inputs and errors of ``rows``, some made fainter, some without XP."""
        x, e = self.x[rows], self.e[rows]

        def some(p):
            u = torch.rand(len(x), device=self.device, generator=generator)
            return (u < p)[:, None]

        if faint:
            y, ey = self.donors.degrade(x, e, generator)
            on = some(faint)
            x, e = torch.where(on, y, x), torch.where(on, ey, e)
        if hide_xp:
            x = torch.where(some(hide_xp) & self.xp, torch.nan, x)
        return x, e

    def bands(self, x, e):
        """The same in the network's layout."""
        shape = len(x), len(self.registry)
        value, error = (x.new_full(shape, torch.nan) for _ in range(2))
        value[:, self.band], error[:, self.band] = x[:, self.use], e[:, self.use]
        return value, error

    def context(self, x, e):
        """What the two guesses see: brightness, dust, place; and the parallax."""
        ra, dec = (torch.deg2rad(x[:, i]) for i in self.sky)
        dust = torch.log10(torch.nan_to_num(x[:, self.dust]).clamp_min(0) + 0.01)
        g = torch.nan_to_num(x[:, self.columns.G], nan=15.0) - 15
        place = [dec.sin(), dec.cos() * ra.cos(), dec.cos() * ra.sin()]
        plx = torch.nan_to_num(x[:, self.plx])
        err = torch.nan_to_num(e[:, self.plx])
        first = torch.stack([g / 3, dust, *place], 1)
        second = torch.stack([g / 3, dust, torch.asinh(5 * plx), torch.log10(err + 0.01)], 1)  # fmt: skip
        return first, second


# ---------------------------------------------------------------- the network


class Labeller(torch.nn.Module):
    """Encoder and joint head, and the two guesses.

    Beside the encoder, a plain network reads all inputs at once, each shrunk by its
    error, and its output is added to the encoder's. From random weights the encoder
    alone finds a signal that sits in a few of its tokens only after thousands of steps.
    """

    def __init__(self, registry, cfg):
        super().__init__()
        config = ModelConfig(**(cfg["model"] or {}))
        config.validate("model")
        self.encoder = MSAv11(registry, config)
        self.encoder.decoder = None  # nothing is reconstructed here
        self.direct = torch.nn.Sequential(
            torch.nn.Linear(2 * len(registry), 1024), torch.nn.GELU(),
            torch.nn.Linear(1024, 1024), torch.nn.GELU(),
            torch.nn.Linear(1024, config.latent_dim),
        )  # fmt: skip
        k = cfg["train"]["components"]
        self.head = L.MixtureHead(config.latent_dim, k)
        self.guess_first = L.MixtureHead(5, k, 128)
        self.guess_second = L.MixtureHead(10, k, 128)

    def forward(self, sky: Sky, x, e):
        """The mixtures of the prediction and of the two guesses."""
        value, error = sky.bands(x, e)
        fast = x.device.type == "cuda"
        with torch.autocast(x.device.type, torch.bfloat16, enabled=fast):
            z = self.encoder.encode(value, error)
            v, s = self.encoder.scale_inputs(value, error)
            there = torch.isfinite(v)
            v = torch.nan_to_num(v).clamp(-10, 10) / (1 + torch.nan_to_num(s).square())
            z = z + self.direct(torch.cat([v, there.to(v.dtype)], 1))
        with torch.autocast(x.device.type, enabled=False):
            star = self.head(z)
            mu, cov = (t.detach() for t in L.moments(star))
            sd = cov.diagonal(dim1=1, dim2=2).sqrt()
            first, second = sky.context(x, e)
            second = torch.cat([second, mu[:, :3], sd[:, :3]], 1)
            return star, self.guess_first(first), self.guess_second(second)


class Fixed:
    """Maps through which no gradient flows."""

    def __init__(self, maps):
        self.maps = maps

    def look_up(self, cat, dtype):
        with torch.no_grad():
            return self.maps.look_up(cat, dtype)


def arm_maps(a, cfg, d, out: Path, arm: str) -> L.SurveyMaps:
    maps, _ = first_maps(a, d, out, arm != "none")
    if arm == "learned":
        precision = torch.load(out / "maps" / "precision.pt", a.device)
        maps.tether(precision, d["n_records"] >= cfg["learn_from"])
    else:
        maps.requires_grad_(False)
    return maps


def train_arm(a, cfg, d, records, sky: Sky, out: Path, arm: str):
    path = out / "train" / f"{arm}.pt"
    if path.exists():
        return
    path.parent.mkdir(exist_ok=True)
    t = cfg["train"]
    torch.manual_seed(a.seed)
    gen = torch.Generator(sky.device).manual_seed(a.seed)
    count = records.count[: len(sky.x)].cpu().numpy()
    role = sky.stars["role"]
    train = np.flatnonzero((role == TRAIN) & (count > 0))
    choose = torch.as_tensor(np.flatnonzero((role == CHOOSE) & (count > 0)), device=sky.device)  # fmt: skip
    maps = arm_maps(a, cfg, d, out, arm)
    net = Labeller(sky.registry, cfg).to(sky.device)
    net.encoder.set_scaler(*sky.scaler(train))
    train = torch.as_tensor(train, device=sky.device)
    steps = max(1, round(t["epochs"] * len(train) / t["batch"]))
    groups = [dict(params=net.parameters(), lr=t["lr"], weight_decay=t["weight_decay"])]
    moving = maps.move.requires_grad and len(maps.move) > 0
    if moving:
        groups.append(dict(params=[maps.move], lr=t["map_lr"], weight_decay=0.0))
    opt = torch.optim.AdamW(groups, betas=(0.9, 0.98))
    warm = max(1, round(t["warm"] * steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min((s + 1) / warm, 0.5 * (1 + math.cos(math.pi * s / steps)))
    )
    every, history = max(1, steps // t["checks"]), []
    best = (-math.inf, 0, None)
    part, step0 = path.with_suffix(".part.pt"), 0
    if part.exists():
        s = torch.load(part, a.device, weights_only=False)
        for thing, k in ((net, "net"), (maps, "maps"), (opt, "opt"), (sched, "sched")):
            thing.load_state_dict(s[k])
        step0, best, history = s["step"], s["best"], s["history"]
        gen.manual_seed(a.seed + step0)
    log(f"{arm}: {len(train)} stars, {steps} steps from {step0}, maps that may move:"
        f" {int((d['n_records'] >= cfg['learn_from']).sum()) if moving else 0}")  # fmt: skip
    began, lost = time.time(), 0
    for step in range(step0 + 1, steps + 1):
        rows = train[torch.randint(len(train), (t["batch"],), device=sky.device, generator=gen)]  # fmt: skip
        star, first, second = net(sky, *sky.draw(rows, t["faint"], t["hide_xp"], gen))
        b = records.draw(rows, gen)
        lp, updated, _ = L.star_loglik(star, b, maps)
        joint = star[0] + lp.sum(-1)
        value = torch.logsumexp(joint, 1).mean()
        fixed = Fixed(maps)
        guess = sum(L.total_loglik(g, b, fixed).mean() for g in (first, second))
        loss = -value - guess
        if moving:
            loss = loss + maps.moved() / len(train)
        early = START * max(0.0, 1 - step / (2 * warm))
        if early:
            likely = (torch.softmax(joint, 1)[..., None] * updated).sum(1).detach()
            loss = loss + early * (L.moments(star)[0] - likely).square().sum(1).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        size = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        if torch.isfinite(size):
            opt.step()
        else:  # a covariance that rounding made indefinite
            lost += 1
            if lost > max(3, 0.01 * step):
                raise RuntimeError(f"{arm}: {lost} of {step} steps have no gradient")
        sched.step()
        if step % every == 0 or step == steps:
            held = np.mean([held_out(net, maps, records, sky, choose, light)
                            for light in LIGHTS])  # fmt: skip
            history.append(
                (step, float(value.detach()), held, float(maps.moved().detach()))
            )
            speed = (step - step0) * t["batch"] / (time.time() - began)
            log(f"  step {step}/{steps}: log likelihood per star {history[-1][1]:.3f},"
                f" held out {held:.3f}, maps moved {history[-1][3]:.0f}, {speed:.0f} stars/s")  # fmt: skip
            if held > best[0]:
                best = (held, step, _copy(net, maps))
            torch.save(dict(net=net.state_dict(), maps=maps.state_dict(), step=step,
                            opt=opt.state_dict(), sched=sched.state_dict(), best=best,
                            history=history), part)  # fmt: skip
    if best[2] is None:
        raise RuntimeError(f"{arm}: the likelihood is not finite")
    torch.save(dict(best[2], step=best[1], steps=steps, history=history,
                    model=dataclasses.asdict(net.encoder.cfg)), path)  # fmt: skip
    part.unlink()


def _copy(net, maps):
    return {n: {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}
            for n, m in (("net", net), ("maps", maps))}  # fmt: skip


def view(sky: Sky, rows, light: str, seed: int):
    """Inputs of ``rows`` in one of the ``LIGHTS``, the same at every call."""
    gen = torch.Generator(sky.device).manual_seed(seed)
    faint, hide = light == "made fainter", light == "without XP"
    return sky.draw(rows, float(faint), float(hide), gen)


@torch.no_grad()
def held_out(net, maps, records, sky, rows, light, batch=8192) -> float:
    """Mean log likelihood per star of all records of ``rows``."""
    net.eval()
    total = 0.0
    for i, part in enumerate(rows.split(batch)):
        star = net(sky, *view(sky, part, light, i))[0]
        b = records.draw(part, torch.Generator(sky.device).manual_seed(i))
        total += float(L.total_loglik(star, b, maps).double().sum())
    net.train()
    return total / len(rows)


def load_arm(a, cfg, d, sky, out, arm):
    state = torch.load(out / "train" / f"{arm}.pt", a.device, weights_only=False)
    net = Labeller(sky.registry, cfg).to(sky.device)
    net.load_state_dict(state["net"])
    maps = arm_maps(a, cfg, d, out, arm)
    maps.load_state_dict(state["maps"])
    return net.eval(), maps, state


@torch.no_grad()
def predict(a, cfg, d, sky: Sky, out: Path, arm: str, rows, batch=8192):
    """``preds/<arm>.npz``: the mixtures of the held-out stars in every light."""
    path = out / "preds" / f"{arm}.npz"
    if path.exists():
        return
    path.parent.mkdir(exist_ok=True)
    net, _, _ = load_arm(a, cfg, d, sky, out, arm)
    res = dict(rows=rows, source_id=sky.stars["source_id"][rows])
    at = torch.as_tensor(rows, device=sky.device)
    for light in LIGHTS:
        parts, g = [], []
        for i, part in enumerate(at.split(batch)):
            x, e = view(sky, part, light, i)
            g.append(x[:, sky.columns.G].cpu().numpy())
            parts.append([t.cpu().numpy() for m in net(sky, x, e) for t in m])
        res[f"{light}/g"] = np.concatenate(g)
        for j, name in enumerate(("star", "first", "second")):
            for q, what in enumerate(("logw", "mean", "cov")):
                res[f"{light}/{name}/{what}"] = np.concatenate([p[3 * j + q] for p in parts])  # fmt: skip
    tmp = path.with_name(f"{arm}.tmp.npz")
    np.savez(tmp, **res)
    os.replace(tmp, path)


# ---------------------------------------------------------------- scores


def flat(d, rows):
    """The records of the held-out stars one by one: their place in ``rows``, ..."""
    at = np.full(int(d["n_stars"]), -1)
    at[rows] = np.arange(len(rows))
    on = at[d["star"]] >= 0
    return dict(at=at[d["star"][on]], cat=d["cat"][on].astype(int), y=d["y"][on], e=d["e"][on])  # fmt: skip


def in_parts(f, n: int, size=50_000):
    """``f`` of successive slices of ``n`` rows, joined, to keep the memory small."""
    parts = [f(slice(i, i + size)) for i in range(0, max(n, 1), size)]
    if torch.is_tensor(parts[0]):
        return torch.cat(parts)
    return type(parts[0])(*map(torch.cat, zip(*(vars(p).values() for p in parts), strict=True)))  # fmt: skip


def settle_bits(p: L.Published, q: L.Published, k: int, y):
    """Shrinkage and width factor of the prediction, and width factor of the guess, that
    are most likely for the labels ``y``."""
    raw = torch.zeros(3, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([raw], max_iter=60, line_search_fn="strong_wolfe")
    to = q.centre(k)

    def closure():
        opt.zero_grad()
        shrink, width, wide = raw.exp()
        loss = -L.log_density(p.label(k, shrink, to, width), y).mean()
        loss = loss - L.log_density(q.label(k, width=wide), y).mean()
        loss.backward()
        return loss

    opt.step(closure)
    return raw.detach().exp()


def boot(x, group, n=300, seed=0):
    """95 % interval of the mean of ``x``, drawing whole stars (``group``)."""
    _, at = np.unique(group, return_inverse=True)
    total, count = np.bincount(at, x), np.bincount(at)
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, len(total), (n, len(total)))
    return np.percentile(total[pick].sum(1) / count[pick].sum(1), (2.5, 97.5)).tolist()


def score(a, cfg, d, out: Path, role, old):
    """``metrics.json`` from the predictions of every arm."""
    m = dict(maps=check_maps(a, d, out, role), overall=[], references=[], old=[],
             catalogues=[], bits=[], claimed=[], correction=[], moved=[], training=[])  # fmt: skip
    records = records_of(d, "cpu")
    for path in sorted((out / "preds").glob("*.npz"), key=lambda p: ARMS.index(p.stem)):
        if path.name.endswith(".tmp.npz"):
            continue
        arm = path.stem
        state = torch.load(out / "train" / f"{arm}.pt", "cpu", weights_only=False)
        local = argparse.Namespace(**{**vars(a), "device": "cpu"})
        maps = arm_maps(local, cfg, d, out, arm)
        maps.load_state_dict(state["maps"])
        m["training"].append(dict(arm=arm, best=state["step"], steps=state["steps"], history=state["history"]))  # fmt: skip
        if arm != "none":
            m["moved"] += moved_table(local, d, out, maps, arm)
        with np.load(path) as z:
            for light in LIGHTS:
                score_light(m, z, arm, light, d, maps, records, role, old)
    (out / "metrics.json").write_text(json.dumps(m, indent=1))
    return m


def moved_table(a, d, out, maps, arm):
    """The correction of each large catalogue at a few places, and how far training
    moved it from the shared stars' fit."""
    before, _ = first_maps(a, d, out, True)
    rows = []
    with torch.no_grad():
        for c in np.argsort(-d["n_records"]):
            if d["n_records"][c] < 1000:
                break
            for name, x in PLACES.items():
                rows.append(dict(arm=arm, catalogue=str(d["names"][c]), place=name,
                                 n=int(d["n_records"][c]), offset=offset(maps, c, x),
                                 first=offset(before, c, x)))  # fmt: skip
    return rows


@torch.no_grad()
def score_light(m, z, arm, light, d, maps, records, role, old):
    rows = z["rows"]

    def mixture(name):
        return tuple(torch.from_numpy(z[f"{light}/{name}/{w}"]).double()
                     for w in ("logw", "mean", "cov"))  # fmt: skip

    star = mixture("star")
    mu, cov = (t.numpy() for t in L.moments(star))
    giant = mu[:, 1] * L.UNIT[1] + L.CENTRE[1] < L.GIANT
    scored = role[rows] == SCORE
    head = dict(arm=arm, light=light)

    # all records of a star together
    n = np.flatnonzero(scored & (records.count.numpy()[rows] > 0))
    b = records.draw(rows[n], torch.Generator().manual_seed(0))

    def together(s):
        some = L.Batch(**{k: v[s] for k, v in vars(b).items()})
        return L.total_loglik(tuple(t[n[s]] for t in star), some, maps)

    total = in_parts(together, len(n)).numpy()
    m["overall"].append(dict(head, n=len(n), loglik=float(total.mean()), ci=boot(total, n)))  # fmt: skip

    # the labels that taught the earlier networks
    y_old = old["y"][rows]
    g = old["g"][rows]
    for k, label in enumerate(("teff", "logg", "fe_h")):
        miss = mu[:, k] * L.UNIT[k] + L.CENTRE[k] - y_old[:, k]
        cells = {"all": np.ones(len(g), bool), "G < 13.5": g < 13.5,
                 "G 13.5-15": (g >= 13.5) & (g < 15), "G 15-16": (g >= 15) & (g < 16),
                 "G > 16": g >= 16, "[Fe/H] < -2": y_old[:, 2] < -2}  # fmt: skip
        for cell, on in cells.items():
            on = on & scored & np.isfinite(miss)
            if on.sum() >= 30:
                m["old"].append(dict(head, label=label, cell=cell, n=int(on.sum()),
                                     error=float(typical_error(miss[on])), bias=float(np.median(miss[on]))))  # fmt: skip

    f = flat(d, rows)
    cat = torch.from_numpy(f["cat"])
    e = torch.from_numpy(f["e"]).double()
    is_score = scored[f["at"]]

    def published(mix):
        def some(s):
            one = tuple(t[f["at"][s]] for t in mix)
            return L.published(one, cat[s], e[s], maps)

        return in_parts(some, len(cat))

    p, *guesses = (published(mixture(s)) for s in ("star", "first", "second"))
    names = d["names"][f["cat"]]
    for k, label in enumerate(L.LABELS):
        q = guesses[int(k > 2)]
        y = torch.from_numpy(f["y"][:, k]).double()
        seen = np.isfinite(f["y"][:, k])
        # against the scale itself
        ref = seen & is_score & d["reference"][f["cat"], k]
        miss = (mu[f["at"], k] - f["y"][:, k]) * L.UNIT[k]
        fe_h = f["y"][:, k] * L.UNIT[k] + L.CENTRE[k] if label == "fe_h" else mu[f["at"], 2] + L.CENTRE[2]  # fmt: skip
        cells = {"all": ref, "[Fe/H] < -2": ref & (fe_h < -2),
                 "[Fe/H] -2 to -1": ref & (fe_h >= -2) & (fe_h < -1)}  # fmt: skip
        for cell, on in cells.items():
            if on.sum() >= 15:
                m["references"].append(dict(
                    head, label=label, cell=cell, n=int(on.sum()),
                    error=float(typical_error(miss[on])), bias=float(np.median(miss[on])),
                ))  # fmt: skip
        for kind, of in (("giants", giant), ("dwarfs", ~giant)):
            of = of[f["at"]] & seen
            teach, test = of & ~is_score, of & is_score
            if min(teach.sum(), test.sum()) < 200:
                continue

            def take(pub, on):
                return L.Published(**{k: v[on] for k, v in vars(pub).items()})

            with torch.enable_grad():
                shrink, width, wide = settle_bits(take(p, teach), take(q, teach), k, y[teach])  # fmt: skip
            pt, qt, yt = take(p, test), take(q, test), y[test]
            m["correction"].append(dict(head, label=label, kind=kind, shrink=float(shrink),
                                        width=float(width), guess_width=float(wide)))  # fmt: skip
            raw = pt.label(k), qt.label(k)
            fixed = pt.label(k, shrink, qt.centre(k), width), qt.label(k, width=wide)
            who = f["at"][test]
            for name, (u, v) in (("raw", raw), ("corrected", fixed)):
                real = ((L.log_density(u, yt) - L.log_density(v, yt)) / L.LOG2).numpy()
                claim = in_parts(
                    lambda s, u=u, v=v: L.bits(
                        *(tuple(t[s] for t in q) for q in (u, v))
                    ),
                    len(yt),
                ).numpy()
                m["bits"].append(dict(head, label=label, kind=kind, form=name, n=len(real),
                                      claimed=float(claim.mean()), real=float(real.mean()),
                                      ci=boot(real, who)))  # fmt: skip
                if name == "corrected":
                    for lo, hi in ((0, 0.1), (0.1, 0.3), (0.3, 1), (1, 2), (2, 99)):
                        on = (claim >= lo) & (claim < hi)
                        if on.sum() >= 100:
                            m["claimed"].append(dict(
                                head, label=label, kind=kind, lo=lo, hi=hi, n=int(on.sum()),
                                claimed=float(claim[on].mean()), real=float(real[on].mean()),
                                ci=boot(real[on], who[on]),
                            ))  # fmt: skip
            u = L.cdf(fixed[0], yt).numpy()
            centre = (fixed[0][0].exp() * fixed[0][1]).sum(1).numpy()
            miss_c = (centre - yt.numpy()) * L.UNIT[k]
            for c in np.unique(names[test]):
                on = names[test] == c
                if on.sum() >= 100:
                    m["catalogues"].append(dict(
                        head, label=label, kind=kind, catalogue=str(c), n=int(on.sum()),
                        error=float(typical_error(miss_c[on])), bias=float(np.median(miss_c[on])),
                        cover=float(np.mean((u[on] > 0.16) & (u[on] < 0.84))),
                    ))  # fmt: skip


def report(m, d, out: Path):
    """``report.md``: the tables that answer the questions."""
    digits = dict(teff=0, logg=3, fe_h=3, alpha=3, c_fe=3)

    def num(label, v):
        return f"{v:.{digits[label]}f}"

    def table(head, rows):
        text = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
        return text + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows] + [""]

    out_ = ["# v11 on the labels of all surveys", ""]
    out_ += [f"{len(d['names'])} catalogues, {len(d['star'])} records, {len(d['shared'])} shared stars.", ""]  # fmt: skip
    out_ += ["## The first maps", "", "Held-out stars of the reference catalogues, predicted from their other catalogues.", ""]  # fmt: skip
    out_ += table(["label", "stars of", "maps", "stars", "bias", "typical error"],
                  [(NAMES[r["label"]], r["cell"], "yes" if r["maps"] else "no", r["n"],
                    num(r["label"], r["bias"]), num(r["label"], r["error"])) for r in m["maps"]])  # fmt: skip
    out_ += ["## All published values of a star together", "", "Mean log likelihood per held-out star (higher is better).", ""]  # fmt: skip
    out_ += table(["arm", "light", "stars", "log likelihood", "95 %"],
                  [(r["arm"], r["light"], r["n"], f"{r['loglik']:.3f}",
                    f"{r['ci'][0]:.3f} to {r['ci'][1]:.3f}") for r in m["overall"]])  # fmt: skip
    for key, title in (("references", "Against the reference catalogues"),
                       ("old", "Against the labels of the earlier networks")):  # fmt: skip
        out_ += [f"## {title}", ""]
        rows = [r for r in m[key] if r["light"] != "made fainter"]
        out_ += table(["arm", "light", "label", "stars of", "stars", "bias", "typical error"],
                      [(r["arm"], r["light"], NAMES[r["label"]], r["cell"], r["n"],
                        num(r["label"], r["bias"]), num(r["label"], r["error"])) for r in rows])  # fmt: skip
    out_ += ["## Bits of information, corrected", ""]
    out_ += table(["arm", "light", "label", "stars", "labels", "claimed", "real", "95 %"],
                  [(r["arm"], r["light"], NAMES[r["label"]], r["kind"], r["n"], f"{r['claimed']:.2f}",
                    f"{r['real']:.2f}", f"{r['ci'][0]:.2f} to {r['ci'][1]:.2f}")
                   for r in m["bits"] if r["form"] == "corrected"])  # fmt: skip
    arm = min((r["arm"] for r in m["catalogues"]), key=ARMS.index, default=None)
    out_ += [f"## Catalogues through their maps (as observed, {arm})", ""]
    rows = [r for r in m["catalogues"] if r["light"] == "as observed" and r["arm"] == arm]  # fmt: skip
    rows.sort(key=lambda r: (L.LABELS.index(r["label"]), r["kind"], -r["n"]))
    out_ += table(["label", "stars", "catalogue", "labels", "bias", "typical error", "in 68 %"],
                  [(NAMES[r["label"]], r["kind"], r["catalogue"], r["n"], num(r["label"], r["bias"]),
                    num(r["label"], r["error"]), f"{r['cover']:.2f}") for r in rows])  # fmt: skip
    (out / "report.md").write_text("\n".join(out_))


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--labels", type=Path, required=True, help="configs/labels-v11.yaml")
    p.add_argument("--config", type=Path, required=True, help="has data.feature_cols")
    p.add_argument("--prepared", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--freeze", type=Path, default=FREEZE)
    p.add_argument("--releases", type=Path, default=sensus.RELEASES)
    p.add_argument("--arms", default=",".join(ARMS))
    p.add_argument("--stages", default="records,maps,train,score")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--give", type=Path, help="folder of a run that waits for the maps")
    a = p.parse_args()
    a.arms, a.stages = a.arms.split(","), a.stages.split(",")
    if bad := set(a.arms) - set(ARMS):
        raise SystemExit(f"unknown arms {sorted(bad)}")
    cfg = yaml.safe_load(a.labels.read_text())
    a.out.mkdir(parents=True, exist_ok=True)
    if "records" in a.stages:
        collect(a, cfg, a.out)
    if "maps" in a.stages:
        fit_maps(a, cfg, a.out)
    d = load_records(a.out)
    with np.load(a.prepared / "stars.npz") as z:
        role, y = z["role"], z["y"]
    if "maps" in a.stages:
        for r in describe_maps(a, d, a.out, role):
            log("held-out references:", r)
        if a.give:
            give(a.out, a.give)
    cols = yaml.safe_load(a.config.read_text())["data"]["feature_cols"]
    if "train" in a.stages:
        sky, records = Sky(a, cols), records_of(d, a.device)
        rows = np.flatnonzero((role != TRAIN) & (records.count[: len(role)].cpu().numpy() > 0))  # fmt: skip
        for arm in a.arms:
            train_arm(a, cfg, d, records, sky, a.out, arm)
            predict(a, cfg, d, sky, a.out, arm, rows)
    if "score" in a.stages:
        g = np.load(a.prepared / "x.npy", mmap_mode="r")[:, cols.index("G")]
        m = score(a, cfg, d, a.out, role, dict(y=y, g=np.array(g)))
        report(m, d, a.out)
        log("wrote", a.out / "report.md")


if __name__ == "__main__":
    main()
