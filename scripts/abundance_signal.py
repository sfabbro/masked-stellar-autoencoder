#!/usr/bin/env python
"""How much does the XP spectrum say about [Mg/Fe] and [C/Fe] of its own, in bits?

usage: abundance_signal.py --prepared DIR --release DIR --config CFG --freeze DIR
       --out DIR [--surveys ...] [--learners trees,network] [--trees N] [--steps N]

Abundances follow metallicity and gravity, so a model can predict them well without
seeing them. Here a model predicts the abundances of one survey from

* ``guess``: the survey's own Teff, log g and [Fe/H], with G, parallax and the dust map;
* ``photometry``: the same and all colours;
* ``spectrum``: the same and the XP coefficients.

Two learners do this on the same stars: boosted trees, one per abundance, and a residual
network that predicts the abundances together, sees each star at many brightnesses, and
shrinks every input by its error, so that noise cannot pass for signal.

Each prediction is a Laplace distribution: a value and a width. This gives the
information of a star's data:

* **claimed**: the Kullback-Leibler divergence of the prediction from the guess in bits,
  known for any star. It is 0 if the data change nothing, and grows when they narrow the
  value or move it. If the widths are right, its mean over many stars is the mean of
  log2(width of the guess / width of the prediction): 1 bit halves the uncertainty. The
  width alone would miss a rare star that its spectrum moves far from the guess;
* **real**: the mean gain in log2 likelihood of the label over the guess, on held-out
  stars. A width that is too small lowers it, so an overconfident model cannot win.

The claimed bits are the expected real bits, so stars binned by the first must show the
same of the second. Two more checks:

* **Fainter stars.** The same with every star made to look like a real star of a random
  fainter magnitude (``training/degrade.py``).
* **Another survey.** The gain could be a habit of one pipeline. The spectrum's part,
  ``spectrum - guess`` of the models of one survey, is compared on the held-out stars of
  another with what that survey measures beyond its own guess. A real signal gives a
  positive slope (1 if all of it carries over).

A group passes if the typical error 1.4826 median|prediction - label| falls by at least
10 % and the real bits are above 0, both with their bootstrap 95 % interval.

``--prepared`` is the ``data`` folder of a run of ``pretraining_control.py`` (inputs,
errors, donors). Its stars are split here by a hash of the id into folds, with the
members of a cluster or wide binary (``--freeze``) kept together: one fold scores, the
next stops the training and sets the widths, the others teach. ``--release`` is a sensus
release, whose registry says where a survey's own table and its abundance columns are.
Stars are joined by the Gaia DR3 id that the survey gives.

Writes ``preds/*.npz``, ``metrics.json`` and ``report.md``.
"""

from __future__ import annotations

import argparse
import json
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import torch
import yaml
from pretraining_control import CHOOSE, HIDDEN, SCORE, TRAIN, compare, typical_error

from masked_stellar_autoencoder.data.msa_split import FREEZE, MsaSplit, salt64, unit
from masked_stellar_autoencoder.training.degrade import Columns, FaintDonors

TARGETS = {"mg_fe": "[Mg/Fe]", "c_fe": "[C/Fe]"}
PARAMETERS = ("teff", "logg", "fe_h")
CONTEXT = ("G", "PARALLAX", "EBV")
ARMS = ("guess", "photometry", "spectrum")
LIGHTS = ("as observed", "made fainter")
# ``good``: the value that a column must have; ``bad_bits``: bits that it must not have.
# ``runs``: folds that are scored, each with models of its own.
SURVEYS = {
    "apogee_dr17": dict(
        id="GAIAEDR3_SOURCE_ID", snr="SNR", min_snr=50.0, teff="TEFF", logg="LOGG",
        fe_h="FE_H", good={"FE_H_FLAG": 0}, bad_bits={"ASPCAPFLAG": 1 << 23},
        targets=("mg_fe", "c_fe"), folds=10, runs=1,
    ),
    "galah_dr4": dict(
        id="gaiadr3_source_id", snr="snr_px_ccd3", min_snr=30.0, teff="teff",
        logg="logg", fe_h="fe_h", good={"flag_sp": 0}, bad_bits={},
        targets=("mg_fe", "c_fe"), folds=10, runs=1,
    ),
    "pigs_aat": dict(
        id="GaiaDR3", snr="SNRCaT", min_snr=0.0, teff="TeffF", logg="loggF",
        fe_h="[Fe/H]F", good={"goodF": "true"}, bad_bits={},
        targets=("c_fe",), folds=5, runs=5,
    ),
}  # fmt: skip
GIANT = 3.5  # log g
TEFF = (0, 4500, 5200, 6000, 1e5)
FE_H = (-9, -2.5, -2, -1, -0.5, 9)
G = (0, 14, 15, 16, 17, 18)
PASS = 0.10
BITS = (0, 0.02, 0.05, 0.1, 0.2, 0.4, 0.7, 1, 2, 99)  # claimed
WIDTHS = (0.005, 1.0)  # dex
MIN_STARS = 200
BOOT = 500
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:7.0f} s]", *a, flush=True)


def read_survey(release: Path, name: str, workers: int) -> dict:
    """Arrays per star (the row with the best signal to noise) of a survey's own table.

    Abundances with a flag, and rows the survey advises against, are left out.
    """
    s = SURVEYS[name]
    a = pd.read_parquet(release / "catalogue_abundances.parquet")
    a = a[(a["catalogue_id"] == name) & a["index"].isna()]
    a = a[a["variant"].fillna("").isin(["", "calibrated"])].fillna({"flag": ""})
    where = {t: a[a["quantity"] == TARGETS[t]].iloc[0] for t in s["targets"]}
    folder = Path(where[s["targets"][0]]["faithful_table"])
    folder = folder if folder.is_absolute() else release / folder
    files = sorted((folder / "dataset").rglob("Npix=*.parquet"))
    if not files:
        raise FileNotFoundError(f"{name}: no table at {folder}")
    numbers = [s["snr"], *(s[p] for p in PARAMETERS)]
    numbers += [w[k] for w in where.values() for k in ("column", "err", "flag") if w[k]]
    tests = {**s["good"], **s["bad_bits"]}
    use = list(dict.fromkeys([s["id"], *numbers, *tests]))

    def part(f):
        t = pq.read_table(f, columns=use, partitioning=None)
        # before numpy: one blank would turn the ids into floats, which round them
        t = t.filter(pc.is_valid(t[s["id"]]))
        out = {c: t[c].cast(pa.float64()).to_numpy() for c in dict.fromkeys(numbers)}
        ok = np.ones(len(t), bool)
        for c, v in s["good"].items():
            q = t[c]
            if isinstance(v, str):  # "true", "True" or a boolean
                q = pc.utf8_lower(pc.utf8_trim_whitespace(q.cast(pa.string())))
            ok &= pc.equal(q, v).fill_null(False).to_numpy()
        for c, v in s["bad_bits"].items():
            ok &= (t[c].cast(pa.int64()).fill_null(v).to_numpy() & v) == 0
        return out | {"ok": ok, "id": t[s["id"]].cast(pa.int64()).to_numpy()}

    with ThreadPoolExecutor(workers) as pool:
        parts = list(pool.map(part, files))
    d = {c: np.concatenate([p[c] for p in parts]) for c in parts[0]}
    ok = d["ok"] & (d["id"] > 0) & (d[s["snr"]] >= s["min_snr"])
    out = {"source_id": d["id"], "snr": d[s["snr"]]}
    for p, lo, hi in (("teff", 2500, 9000), ("logg", -1, 6), ("fe_h", -5, 1)):
        out[p] = d[s[p]]
        ok &= (out[p] > lo) & (out[p] < hi)
    for t, w in where.items():
        v, e = d[w["column"]], d[w["err"]]
        good = (np.abs(v) < 5) & (e > 0) & (e < 1)
        if w["flag"]:
            good &= d[w["flag"]] == 0
        out[t], out["e_" + t] = np.where(good, v, np.nan), np.where(good, e, np.nan)
    order = np.flatnonzero(ok)
    order = order[np.argsort(-out["snr"][order], kind="stable")]
    _, first = np.unique(out["source_id"][order], return_index=True)
    return {k: v[order[first]] for k, v in out.items()}  # sorted by source_id


def join(stars: dict, source_id) -> dict:
    """The survey's stars that are in the prepared table, with their row there."""
    order = np.argsort(source_id)
    at = np.searchsorted(source_id, stars["source_id"], sorter=order)
    row = order[np.minimum(at, len(order) - 1)]
    found = source_id[row] == stars["source_id"]
    return {k: v[found] for k, v in stars.items()} | {"row": row[found]}


def fold_of(source_id, split: MsaSplit, folds: int) -> np.ndarray:
    group = split.group_id(source_id)
    key = np.where(group >= 0, group, source_id)
    return (unit(key, salt64(b"abundance-signal")) * folds).astype(int)


def degraded(x, e, donors: FaintDonors, seed: int, batch=65_536):
    """A fainter copy of every star, and its errors."""
    gen = torch.Generator().manual_seed(seed)
    parts = [
        donors.degrade(torch.from_numpy(x[i : i + batch]),
                       torch.from_numpy(e[i : i + batch]), gen)
        for i in range(0, len(x), batch)
    ]  # fmt: skip
    return tuple(torch.cat(p).numpy() for p in zip(*parts, strict=True))


def features(label, x, cols, arm: str, e=None):
    """Labels, context, colours and coefficients of an arm, from arrays or tensors.

    With ``e``, the errors of ``x``, their errors instead (0 for the labels).
    """
    c = Columns(cols)
    skip = {*(cols.index(k) for k in (*HIDDEN, *CONTEXT) if k in cols)}
    use = [cols.index(k) for k in CONTEXT if k in cols]
    mags = [i for i in c.mags if i not in skip]
    lib = torch if isinstance(x, torch.Tensor) else np
    if e is None:
        out = [label, x[:, use], x[:, mags] - x[:, [c.G]], x[:, c.all_xp]]
    else:
        e = lib.nan_to_num(e)
        both = lib.sqrt(e[:, mags] ** 2 + e[:, [c.G]] ** 2)
        out = [lib.zeros_like(label), e[:, use], both, e[:, c.all_xp]]
    return lib.concatenate(out[: 2 + ARMS.index(arm)], 1)


# ---------------------------------------------------------------- learners
# learn_*(stars, role, sky, donors, cols, targets, args), with sky the inputs and errors
# of each light, returns predict(label, x, e, light) -> {arm: {target: (value, width)}}
# and a note for the log.


def learn_trees(s, role, sky, donors, cols, targets, a):
    from sklearn.ensemble import HistGradientBoostingRegressor as Trees

    common = dict(l2_regularization=1.0, early_stopping=True, random_state=0)
    fits = {}
    for light in LIGHTS:
        for arm in ARMS:
            X = features(s["label"], sky[light][0], cols, arm)
            for t in targets:
                y, ok = s[t], np.isfinite(s[t])
                train, stop = ok & (role == TRAIN), ok & (role == CHOOSE)
                # the trees cannot bin a column with hardly any value
                seen = np.isfinite(X[train]).sum(0), np.isfinite(X[stop]).sum(0)
                use = np.minimum(*seen) >= 20
                # the median, which is what a Laplace distribution asks for
                value = Trees(loss="absolute_error", max_iter=a.trees, learning_rate=0.08,
                              max_leaf_nodes=31, min_samples_leaf=50,
                              n_iter_no_change=20, **common)  # fmt: skip
                value.fit(
                    X[train][:, use], y[train], X_val=X[stop][:, use], y_val=y[stop]
                )
                # The gamma loss on |error| is the likelihood of a Laplace width.
                miss = np.abs(value.predict(X[stop][:, use]) - y[stop])
                width = Trees(loss="gamma", max_iter=min(a.trees, 200),
                              learning_rate=0.05, max_leaf_nodes=8, min_samples_leaf=100,
                              validation_fraction=0.2, n_iter_no_change=10, **common)  # fmt: skip
                width.fit(X[stop][:, use], np.maximum(miss, 1e-4))
                fits[light, arm, t] = value, width, use

    def predict(label, x, e, light):
        out = {}
        for arm in ARMS:
            X, out[arm] = features(label, x, cols, arm), {}
            for t in targets:
                value, width, use = fits[light, arm, t]
                out[arm][t] = (value.predict(X[:, use]),
                               np.clip(width.predict(X[:, use]), *WIDTHS))  # fmt: skip
        return out

    note = {f"{light}, {arm}, {t}": int(f[0].n_iter_)
            for (light, arm, t), f in fits.items()}  # fmt: skip
    return predict, note


class Network(torch.nn.Module):
    """A residual network from an arm's features to a value and a width per target."""

    def __init__(self, center, scale, n_out, width=256, blocks=3, drop=0.1):
        super().__init__()
        nn = torch.nn
        self.register_buffer("center", center)
        self.register_buffer("scale", scale)
        self.first = nn.Linear(2 * len(center), width)
        self.blocks = nn.ModuleList(
            nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width), nn.GELU(),
                          nn.Dropout(drop), nn.Linear(width, width))
            for _ in range(blocks)
        )  # fmt: skip
        self.last = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 2 * n_out))
        # log width -> a + b log width, set on the CHOOSE stars
        self.register_buffer("a", torch.zeros(n_out))
        self.register_buffer("b", torch.ones(n_out))

    def forward(self, x, e):
        z = (x - self.center) / self.scale
        z = (z / (1 + (e / self.scale) ** 2)).clamp(-10, 10)
        z = torch.cat([torch.nan_to_num(z), torch.isnan(z).float()], 1)
        z = self.first(z)
        for block in self.blocks:
            z = z + block(z)
        value, log_w = self.last(z).chunk(2, 1)
        lo, hi = np.log(WIDTHS)
        log_w = np.log(0.05) + log_w
        return 0.1 * value, (self.a + self.b * log_w).clamp(lo, hi)


def laplace_loss(value, log_w, y):
    ok = torch.isfinite(y)
    loss = log_w + (value - torch.nan_to_num(y)).abs() * torch.exp(-log_w)
    return (loss * ok).sum(0) / ok.sum(0).clamp_min(1)


def set_widths(net, value, log_w, y):
    """The line in log width that is most likely for the stars given."""
    a = torch.zeros(y.shape[1], requires_grad=True)
    b = torch.ones(y.shape[1], requires_grad=True)
    opt = torch.optim.LBFGS([a, b], max_iter=100, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = laplace_loss(value, a + b * log_w, y).sum()
        loss.backward()
        return loss

    opt.step(closure)
    net.a.copy_(a.detach())
    net.b.copy_(b.detach())


def learn_network(s, role, sky, donors, cols, targets, a):
    y = torch.from_numpy(np.column_stack([s[t] for t in targets])).float()
    label = torch.from_numpy(s["label"])
    sky = {k: tuple(torch.from_numpy(q) for q in v) for k, v in sky.items()}
    seen, err = sky[LIGHTS[0]]
    any_y = torch.isfinite(y).any(1).numpy()
    train = torch.from_numpy(np.flatnonzero(any_y & (role == TRAIN)))
    stop = torch.from_numpy(np.flatnonzero(any_y & (role == CHOOSE)))
    batch = min(2048, max(len(train) // 8, 1))
    steps = int(np.clip(120 * len(train) // batch, min(2000, a.steps), a.steps))
    nets, note = {}, {}

    def inputs(arm, label, x, e):
        return features(label, x, cols, arm), features(label, x, cols, arm, e)

    for arm in ARMS:
        torch.manual_seed(0)
        gen = torch.Generator().manual_seed(0)
        held = inputs(arm, label[stop].repeat(len(LIGHTS), 1),
                      *(torch.cat([sky[k][i][stop] for k in LIGHTS]) for i in (0, 1)))  # fmt: skip
        y_held = y[stop].repeat(len(LIGHTS), 1)
        some = train[torch.randperm(len(train), generator=gen)[:50_000]]
        X = features(label[some], seen[some], cols, arm).numpy()
        with warnings.catch_warnings():  # a column without any value
            warnings.simplefilter("ignore", RuntimeWarning)
            q = np.nan_to_num(np.nanpercentile(X, (16, 50, 84), axis=0))
        scale = np.where(q[2] > q[0], (q[2] - q[0]) / 2, 1.0)
        net = Network(torch.from_numpy(q[1]).float(), torch.from_numpy(scale).float(),
                      len(targets))  # fmt: skip
        opt = torch.optim.AdamW(net.parameters(), lr=1.0, weight_decay=0.02)
        rate = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, steps, pct_start=0.1)
        best, best_at, state = np.inf, 0, None
        for step in range(1, steps + 1):
            rows = train[torch.randint(len(train), (batch,), generator=gen)]
            xb, eb, half = seen[rows], err[rows], batch // 2
            faint = donors.degrade(xb[:half], eb[:half], gen)
            xb, eb = torch.cat([faint[0], xb[half:]]), torch.cat([faint[1], eb[half:]])
            loss = laplace_loss(*net(*inputs(arm, label[rows], xb, eb)), y[rows]).sum()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            rate.step()
            if step % max(steps // 25, 1) == 0 or step == steps:
                net.eval()
                with torch.no_grad():
                    now = float(laplace_loss(*net(*held), y_held).sum())
                net.train()
                if now < best:
                    best, best_at = now, step
                    state = {k: v.clone() for k, v in net.state_dict().items()}
        net.load_state_dict(state)
        net.eval()
        with torch.no_grad():
            out = net(*held)
        set_widths(net, *out, y_held)
        nets[arm], note[arm] = net, f"best at {best_at} of {steps}"

    def predict(label, x, e, light):
        label, x, e = (torch.from_numpy(q) for q in (label, x, e))
        out = {}
        for arm, net in nets.items():
            with torch.no_grad():
                parts = [net(*inputs(arm, *q)) for q in
                         zip(*(k.split(65_536) for k in (label, x, e)), strict=True)]  # fmt: skip
            value, width = (
                torch.cat(k).double().numpy() for k in zip(*parts, strict=True)
            )
            out[arm] = {t: (value[:, i], np.exp(width[:, i]))
                        for i, t in enumerate(targets)}  # fmt: skip
        return out

    return predict, note


LEARNERS = {"trees": learn_trees, "network": learn_network}


# ---------------------------------------------------------------- scores


def bits(miss, width, miss_0, width_0):
    """Gain in log2 Laplace likelihood over the guess (``_0``), per star."""
    nats = np.log(width_0 / width) + np.abs(miss_0) / width_0 - np.abs(miss) / width
    return nats / np.log(2)


def divergence(value, width, value_0, width_0):
    """Kullback-Leibler divergence, in bits, of one Laplace distribution from another
    (``_0``): the expected ``bits`` if the first is right."""
    move = np.abs(value - value_0)
    nats = np.log(width_0 / width) - 1
    nats += (width * np.exp(-move / width) + move) / width_0
    return nats / np.log(2)


def mean_interval(v, seed=0) -> dict:
    rng = np.random.default_rng(seed)
    boot = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(BOOT)]
    lo, hi = np.percentile(boot, (2.5, 97.5))
    return dict(mean=float(v.mean()), lo=float(lo), hi=float(hi))


def groups(stars: dict, g=None) -> dict:
    giant = stars["logg"] < GIANT
    out = {"all": np.ones(len(giant), bool)}
    for kind, k in (("giants", giant), ("dwarfs", ~giant)):
        out[kind] = k
        cuts = (
            [("G", g, G)]
            if g is not None
            else [("Teff", stars["teff"], TEFF), ("[Fe/H]", stars["fe_h"], FE_H)]
        )
        for name, v, edges in cuts:
            for i, (lo, hi) in enumerate(zip(edges[:-1], edges[1:], strict=True)):
                text = (f"< {hi:g}" if i == 0 else f"> {lo:g}"
                        if i == len(edges) - 2 and name != "G"
                        else f"{lo:g} to {hi:g}")  # fmt: skip
                out[f"{kind}, {name} {text}"] = k & (v >= lo) & (v < hi)
    return out


def score(stars, target, pred, width, use, g=None) -> dict:
    """Errors of the three arms and their gains over ``guess``, per group and per
    claimed bits."""
    y = stars[target]
    use = use & np.isfinite(y)
    miss = {a: pred[a] - y for a in ARMS}
    real = {a: bits(miss[a], width[a], miss["guess"], width["guess"]) for a in ARMS[1:]}
    claim = {
        a: divergence(pred[a], width[a], pred["guess"], width["guess"])
        for a in ARMS[1:]
    }
    out = dict(groups=[], claimed=[])
    for name, m in groups(stars, g).items():
        m = m & use
        row = dict(group=name, stars=int(m.sum()))
        out["groups"].append(row)
        if m.sum() < MIN_STARS:
            continue
        row["label_error"] = float(np.median(stars["e_" + target][m]))
        for a in ARMS:
            row[f"error_{a}"] = float(typical_error(miss[a][m]))
        for a in ARMS[1:]:
            row[f"gain_{a}"] = compare(miss[a][m][None], miss["guess"][m][None], BOOT)
            row[f"bits_{a}"] = mean_interval(real[a][m])
            row[f"claimed_{a}"] = float(claim[a][m].mean())
        k, b = row["gain_spectrum"], row["bits_spectrum"]
        row["passes"] = bool(k["gain"] >= PASS and k["lo"] > 0 and b["lo"] > 0)
    c = claim["spectrum"]
    for lo, hi in zip(BITS[:-1], BITS[1:], strict=True):
        m = use & (c >= lo) & (c < hi)
        if m.sum() >= MIN_STARS:
            out["claimed"].append(
                dict(stars=int(m.sum()), claimed=float(c[m].mean()),
                     real=mean_interval(real["spectrum"][m]))
            )  # fmt: skip
    return out


def carry_over(excess, measured, seed=0) -> dict:
    """How the spectrum's part according to one survey goes with another's residual."""
    from scipy.stats import rankdata

    if len(excess) < MIN_STARS:
        return dict(stars=len(excess))
    # far values (blends, failed fits) would set the slope
    lo, hi = np.percentile(measured, (1, 99))
    measured = np.clip(measured, lo, hi)
    rx, ry = rankdata(excess), rankdata(measured)

    def both(i):
        x = excess[i] - excess[i].mean()
        return (float(np.corrcoef(rx[i], ry[i])[0, 1]),
                float(x @ (measured[i] - measured[i].mean()) / (x @ x)))  # fmt: skip

    rng, n = np.random.default_rng(seed), len(excess)
    boot = np.array([both(rng.integers(0, n, n)) for _ in range(BOOT)])
    rank, slope = both(np.arange(n))
    (r0, s0), (r1, s1) = np.percentile(boot, (2.5, 97.5), axis=0)
    return dict(stars=n, rank=rank, rank_lo=float(r0), rank_hi=float(r1),
                slope=slope, slope_lo=float(s0), slope_hi=float(s1))  # fmt: skip


def markdown(r: dict) -> str:
    def percent(k):
        return (f"{100 * k['gain']:+.0f} % ({100 * k['lo']:+.0f} to"
                f" {100 * k['hi']:+.0f})")  # fmt: skip

    def interval(k):
        return f"{k['mean']:.2f} ({k['lo']:.2f} to {k['hi']:.2f})"

    out = ["# What the XP spectrum adds to [Mg/Fe] and [C/Fe]", ""]
    out += ["Typical error in dex. The guess uses Teff, log g, [Fe/H], G, parallax and"
            " dust. Gain: how much smaller the error is than the guess's. Bits: real"
            " information over the guess. 95 % intervals in brackets."]  # fmt: skip
    for key, s in r["scores"].items():
        learner, survey, target, light = key.split("|")
        out += ["", f"## {TARGETS[target]}, {survey}, stars {light}, {learner}", ""]
        out += ["| Group | Stars | Label error | Guess | + photometry | + spectrum |"
                " Gain, photometry | Gain, spectrum | Bits, spectrum | Passes |",
                "|---|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
        for g in s["groups"]:
            if "passes" not in g:
                out.append(f"| {g['group']} | {g['stars']} | too few | | | | | | | |")
                continue
            cells = [f"{g['label_error']:.3f}"]
            cells += [f"{g['error_' + a]:.3f}" for a in ARMS]
            cells += [percent(g[f"gain_{a}"]) for a in ARMS[1:]]
            cells += [interval(g["bits_spectrum"]), "yes" if g["passes"] else "no"]
            out.append(f"| {g['group']} | {g['stars']} | " + " | ".join(cells) + " |")
        out += ["", "| Claimed bits | Real bits | Stars |", "|---|---|---|"]
        out += [f"| {c['claimed']:.2f} | {interval(c['real'])} | {c['stars']} |"
                for c in s["claimed"]]  # fmt: skip
    out += ["", "## Does the other survey confirm it?", ""]
    out += ["| Quantity | Learner | Learned on | Checked on | Stars | Kind |"
            " Rank correlation | Slope (95 % interval) |",
            "|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for c in r["carry_over"]:
        end = ("too few | |" if "slope" not in c else
               f"{c['rank']:+.2f} | {c['slope']:.2f} ({c['slope_lo']:.2f} to"
               f" {c['slope_hi']:.2f}) |")  # fmt: skip
        out.append(f"| {TARGETS[c['target']]} | {c['learner']} | {c['learned']} |"
                   f" {c['checked']} |"
                   f" {c['stars']} | {c['kind']} | {end}")  # fmt: skip
    return "\n".join(out) + "\n"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    for name in ("prepared", "release", "config", "out"):
        p.add_argument(f"--{name}", type=Path, required=True)
    p.add_argument("--freeze", type=Path, default=FREEZE)
    p.add_argument("--surveys", default=",".join(SURVEYS))
    p.add_argument("--learners", default=",".join(LEARNERS))
    p.add_argument("--trees", type=int, default=3000)
    p.add_argument("--steps", type=int, default=20_000)
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args(argv)
    (a.out / "preds").mkdir(parents=True, exist_ok=True)
    cols = yaml.safe_load(a.config.read_text())["data"]["feature_cols"]
    columns = Columns(cols)
    names = a.surveys.split(",")
    tables = {k: read_survey(a.release, k, a.workers) for k in names}
    log("read", {k: len(t["source_id"]) for k, t in tables.items()})
    x_all = np.load(a.prepared / "x.npy", mmap_mode="r")
    e_all = np.load(a.prepared / "e.npy", mmap_mode="r")
    with np.load(a.prepared / "stars.npz") as z:
        source_id = z["source_id"]
    with np.load(a.prepared / "donors.npz") as z:
        k = z["x"][:, columns.G] < G[-1]
        donors = FaintDonors(
            z["x"][k], z["e"][k], {b: z[b][k] for b in columns.xp}, columns
        )
    split = MsaSplit.from_freeze(a.freeze)

    surveys, models = {}, {}
    result = dict(rule=PASS, stars={}, fits={}, scores={}, carry_over=[])

    def report():
        (a.out / "metrics.json").write_text(json.dumps(result, indent=1))
        (a.out / "report.md").write_text(markdown(result))

    def confirm(name):
        """The carry-over between a survey and those before it."""
        for (learner, learned), predict in models.items():
            n_folds, own = SURVEYS[learned]["folds"], SURVEYS[learned]["targets"]
            for checked, s in surveys.items():
                shared = [t for t in own if t in SURVEYS[checked]["targets"]]
                if name not in (checked, learned) or checked == learned or not shared:
                    continue
                # held out by both: the fold that the first run of ``learned`` scores
                use = fold_of(s["source_id"], split, n_folds) == 0
                use &= s["fold"] < SURVEYS[checked]["runs"]
                there = predict(s["label"], *s["sky"], LIGHTS[0])
                for t in shared:
                    f = a.out / f"preds/{learner}_{checked}_{t}_as_observed.npz"
                    own_guess = np.full(len(use), np.nan)
                    with np.load(f) as z:
                        own_guess[s["fold"] < SURVEYS[checked]["runs"]] = z["guess"]
                    excess = there["spectrum"][t][0] - there["guess"][t][0]
                    measured = s[t] - own_guess
                    k = use & np.isfinite(measured)
                    for kind, m in (("giants", s["logg"] < GIANT),
                                    ("dwarfs", s["logg"] >= GIANT)):  # fmt: skip
                        result["carry_over"].append(
                            dict(target=t, learner=learner, learned=learned,
                                 checked=checked, kind=kind)
                            | carry_over(excess[k & m], measured[k & m])
                        )  # fmt: skip

    for name in names:
        s = join(tables[name], source_id)
        order = np.argsort(s["row"])  # the arrays are read in file order
        s = {k: v[order] for k, v in s.items()}
        s["label"] = np.column_stack([s[p] for p in PARAMETERS]).astype(np.float32)
        e = np.array(e_all[s["row"]])
        sky = {LIGHTS[0]: (np.array(x_all[s["row"]]), e)}
        sky[LIGHTS[1]] = degraded(*sky[LIGHTS[0]], donors, seed=1)
        n_folds, targets = SURVEYS[name]["folds"], SURVEYS[name]["targets"]
        fold = fold_of(s["source_id"], split, n_folds)
        surveys[name] = s | {"sky": sky[LIGHTS[0]], "fold": fold}
        scored = fold < SURVEYS[name]["runs"]
        result["stars"][name] = {
            t: dict(all=int(np.isfinite(s[t]).sum()),
                    scored=int((np.isfinite(s[t]) & scored).sum())) for t in targets
        }  # fmt: skip
        log(name, len(fold), "stars", result["stars"][name])
        for learner in a.learners.split(","):
            pred = {(light, arm, t): np.full((2, len(fold)), np.nan)
                    for light in LIGHTS for arm in ARMS for t in targets}  # fmt: skip
            for run in range(SURVEYS[name]["runs"]):
                role = np.full(len(fold), TRAIN)
                role[fold == run], role[fold == (run + 1) % n_folds] = SCORE, CHOOSE
                predict, note = LEARNERS[learner](
                    s, role, sky, donors, cols, targets, a
                )
                log(name, learner, "run", run, note)
                result["fits"][f"{learner}|{name}|{run}"] = note
                mine = role == SCORE
                for light in LIGHTS:
                    some = (s["label"][mine], *(q[mine] for q in sky[light]))
                    for arm, q in predict(*some, light).items():
                        for t in targets:
                            pred[light, arm, t][:, mine] = q[t]
                if run == 0:
                    models[learner, name] = predict
            for t in targets:
                for light in LIGHTS:
                    value, width = (
                        {arm: pred[light, arm, t][i] for arm in ARMS} for i in (0, 1)
                    )
                    g = sky[light][0][:, columns.G]
                    result["scores"][f"{learner}|{name}|{t}|{light}"] = score(
                        s, t, value, width, scored, None if light == LIGHTS[0] else g
                    )
                    np.savez(
                        a.out / f"preds/{learner}_{name}_{t}_{light.replace(' ', '_')}.npz",
                        g=g[scored], y=s[t][scored], e_y=s["e_" + t][scored],
                        **{k: s[k][scored] for k in ("source_id", *PARAMETERS)},
                        **{k: v[scored] for k, v in value.items()},
                        **{f"width_{k}": v[scored] for k, v in width.items()},
                    )  # fmt: skip
            report()
        confirm(name)
        report()
    log("done")


if __name__ == "__main__":
    main()
