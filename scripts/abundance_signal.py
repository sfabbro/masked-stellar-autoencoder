#!/usr/bin/env python
"""How much does the XP spectrum say about [Mg/Fe] and [C/Fe] of its own, in bits?

usage: abundance_signal.py --prepared DIR --release DIR --config CFG --out DIR
       [--surveys apogee_dr17,galah_dr4] [--trees 600] [--workers 8]

Abundances follow metallicity and gravity, so a model can predict them well without
seeing them. Here boosted trees predict an abundance of a survey from

* ``guess``: the survey's own Teff, log g and [Fe/H], with G, parallax and the dust map;
* ``photometry``: the same and all magnitudes;
* ``spectrum``: the same and the XP coefficients.

Each prediction is a Laplace distribution: a value, and a width learned from the errors
on stars that the value was not fitted to. This gives the information of a star's data:

* **claimed**: log2(width of the guess / width of the prediction), known for any star.
  0 is a guess, 1 halves the uncertainty;
* **real**: the mean gain in log2 likelihood of the label over the guess, on held-out
  stars. A width that is too small lowers it, so an overconfident model cannot win.

Stars binned by the claimed bits must show the same real bits. Two more checks:

* **Fainter stars.** The same three with every star made to look like a real star of a
  random fainter magnitude (``training/degrade.py``).
* **Another survey.** The gain could be a habit of one pipeline. The spectrum's part,
  ``spectrum - guess`` of the models of one survey, is compared on the held-out stars of
  another with what that survey measures beyond its own guess. A real signal gives a
  positive slope (1 if all of it carries over).

A group passes if the typical error 1.4826 median|prediction - label| falls by at least
10 % and the real bits are above 0, both with their bootstrap 95 % interval.

``--prepared`` is the ``data`` folder of a run of ``pretraining_control.py`` (inputs,
errors, donors, roles: values are learned on FIT, stopping and widths on one half of DEV,
scores on the other). ``--release`` is a sensus release, whose registry says where a
survey's own table and its abundance columns are. Stars are joined by the Gaia DR3 id
that the survey gives.

Writes ``preds/*.npz``, ``metrics.json`` and ``report.md``.
"""

from __future__ import annotations

import argparse
import json
import time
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

from masked_stellar_autoencoder.training.degrade import Columns, FaintDonors

TARGETS = {"mg_fe": "[Mg/Fe]", "c_fe": "[C/Fe]"}
PARAMETERS = ("teff", "logg", "fe_h")
CONTEXT = ("G", "PARALLAX", "EBV")
ARMS = ("guess", "photometry", "spectrum")
STAR_BAD = 1 << 23  # APOGEE ASPCAPFLAG
SURVEYS = {
    "apogee_dr17": dict(
        id="GAIAEDR3_SOURCE_ID", snr="SNR", teff="TEFF", logg="LOGG", fe_h="FE_H",
        zero=("ASPCAPFLAG", "FE_H_FLAG"), min_snr=50.0,
    ),
    "galah_dr4": dict(
        id="gaiadr3_source_id", snr="snr_px_ccd3", teff="teff", logg="logg",
        fe_h="fe_h", zero=("flag_sp",), min_snr=30.0,
    ),
}  # fmt: skip
GIANT = 3.5  # log g
TEFF = (0, 4500, 5200, 6000, 1e5)
FE_H = (-9, -2, -1, -0.5, 9)
G = (0, 14, 15, 16, 17, 18)
PASS = 0.10
BITS = (-9, 0.05, 0.15, 0.3, 0.5, 0.75, 1, 1.5, 9)  # claimed
MIN_WIDTH = 0.005  # dex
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
    a = a[a["variant"].fillna("").isin(["", "calibrated"])]
    where = {t: a[a["quantity"] == q].iloc[0] for t, q in TARGETS.items()}
    folder = Path(where["mg_fe"]["faithful_table"])
    folder = folder if folder.is_absolute() else release / folder
    files = sorted((folder / "dataset").rglob("Npix=*.parquet"))
    if not files:
        raise FileNotFoundError(f"{name}: no table at {folder}")
    use = [s["id"], s["snr"], *(s[p] for p in PARAMETERS), *s["zero"]]
    use += [w[k] for w in where.values() for k in ("column", "err", "flag")]
    use = list(dict.fromkeys(use))

    def part(f):
        t = pq.read_table(f, columns=use, partitioning=None)
        # before numpy: one blank would turn the ids into floats, which round them
        t = t.filter(pc.is_valid(t[s["id"]]))
        return {c: t[c].cast(pa.int64() if c == s["id"] else pa.float64())
                .to_numpy() for c in use}  # fmt: skip

    with ThreadPoolExecutor(workers) as pool:
        parts = list(pool.map(part, files))
    d = {c: np.concatenate([p[c] for p in parts]) for c in use}
    ok = (d[s["id"]] > 0) & (d[s["snr"]] >= s["min_snr"])
    for c in s["zero"]:
        bad = d[c].astype(np.int64) & STAR_BAD if c == "ASPCAPFLAG" else d[c]
        ok &= bad == 0
    out = {"source_id": d[s["id"]], "snr": d[s["snr"]]}
    for p, lo, hi in (("teff", 2500, 9000), ("logg", -1, 6), ("fe_h", -5, 1)):
        out[p] = d[s[p]]
        ok &= (out[p] > lo) & (out[p] < hi)
    for t, w in where.items():
        v, e = d[w["column"]], d[w["err"]]
        good = (d[w["flag"]] == 0) & (np.abs(v) < 5) & (e > 0) & (e < 1)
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


def degraded(x, e, donors: FaintDonors, seed: int, batch=65_536):
    """A fainter copy of every star."""
    gen = torch.Generator().manual_seed(seed)
    return np.concatenate([
        donors.degrade(torch.from_numpy(x[i : i + batch]),
                       torch.from_numpy(e[i : i + batch]), gen)[0].numpy()
        for i in range(0, len(x), batch)
    ])  # fmt: skip


def features(stars: dict, x, cols, arm: str) -> np.ndarray:
    xp = Columns(cols).all_xp
    own = [cols.index(c) for c in CONTEXT if c in cols]
    skip = {*own, *xp, *(cols.index(c) for c in HIDDEN if c in cols)}
    use = own
    if arm != "guess":
        use = use + [i for i in range(len(cols)) if i not in skip]
    if arm == "spectrum":
        use = use + xp
    label = np.column_stack([stars[p] for p in PARAMETERS])
    return np.column_stack([label, x[:, use]]).astype(np.float32)


def fit(X, y, role, trees: int, seed=0):
    from sklearn.ensemble import HistGradientBoostingRegressor

    ok = np.isfinite(y)
    train, stop = ok & (role == TRAIN), ok & (role == CHOOSE)
    model = HistGradientBoostingRegressor(
        max_iter=trees, learning_rate=0.08, max_leaf_nodes=31, min_samples_leaf=50,
        l2_regularization=1.0, early_stopping=True, n_iter_no_change=20,
        random_state=seed,
    )  # fmt: skip
    return model.fit(X[train], y[train], X_val=X[stop], y_val=y[stop])


def fit_width(X, miss, role, trees: int, seed=0):
    """Mean |error| of a star's prediction, from the held-out CHOOSE stars.

    The gamma loss on |error| is the likelihood of a Laplace distribution's width.
    """
    from sklearn.ensemble import HistGradientBoostingRegressor

    use = np.isfinite(miss) & (role == CHOOSE)
    model = HistGradientBoostingRegressor(
        loss="gamma", max_iter=min(trees, 200), learning_rate=0.05, max_leaf_nodes=8,
        min_samples_leaf=100, l2_regularization=1.0, early_stopping=True,
        validation_fraction=0.2, n_iter_no_change=10, random_state=seed,
    )  # fmt: skip
    return model.fit(X[use], np.maximum(np.abs(miss[use]), 1e-4))


def bits(miss, width, miss_0, width_0):
    """Gain in log2 Laplace likelihood over the guess (``_0``), per star."""
    nats = np.log(width_0 / width) + np.abs(miss_0) / width_0 - np.abs(miss) / width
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
    claim = {a: np.log2(width["guess"] / width[a]) for a in ARMS[1:]}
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
        survey, target, light = key.split("|")
        out += ["", f"## {TARGETS[target]}, {survey}, stars {light}", ""]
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
    out += ["| Quantity | Learned on | Checked on | Stars | Kind | Rank correlation |"
            " Slope (95 % interval) |", "|---|---|---|---|---|---|---|"]  # fmt: skip
    for c in r["carry_over"]:
        end = ("too few | |" if "slope" not in c else
               f"{c['rank']:+.2f} | {c['slope']:.2f} ({c['slope_lo']:.2f} to"
               f" {c['slope_hi']:.2f}) |")  # fmt: skip
        out.append(f"| {TARGETS[c['target']]} | {c['learned']} | {c['checked']} |"
                   f" {c['stars']} | {c['kind']} | {end}")  # fmt: skip
    return "\n".join(out) + "\n"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    for name in ("prepared", "release", "config", "out"):
        p.add_argument(f"--{name}", type=Path, required=True)
    p.add_argument("--surveys", default=",".join(SURVEYS))
    p.add_argument("--trees", type=int, default=600)
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args(argv)
    (a.out / "preds").mkdir(parents=True, exist_ok=True)
    cols = yaml.safe_load(a.config.read_text())["data"]["feature_cols"]
    columns = Columns(cols)
    x_all = np.load(a.prepared / "x.npy", mmap_mode="r")
    e_all = np.load(a.prepared / "e.npy", mmap_mode="r")
    with np.load(a.prepared / "stars.npz") as z:
        source_id, role_all = z["source_id"], z["role"]
    with np.load(a.prepared / "donors.npz") as z:
        donors = FaintDonors(z["x"], z["e"], {b: z[b] for b in columns.xp}, columns)

    surveys, models = {}, {}
    result = dict(rule=PASS, stars={}, trees={}, scores={}, carry_over=[])
    names = a.surveys.split(",")
    tables = {k: read_survey(a.release, k, a.workers) for k in names}
    log("read", {k: len(t["source_id"]) for k, t in tables.items()})
    for name in names:
        s = join(tables[name], source_id)
        order = np.argsort(s["row"])  # the arrays are read in file order
        s = {k: v[order] for k, v in s.items()}
        s["role"] = role_all[s["row"]]
        s["x"] = np.array(x_all[s["row"]])
        surveys[name] = s
        result["stars"][name] = {
            t: [int((np.isfinite(s[t]) & (s["role"] == r)).sum())
                for r in (TRAIN, CHOOSE, SCORE)] for t in TARGETS
        }  # fmt: skip
        log(name, len(s["row"]), "stars; learn, stop, score:", result["stars"][name])
        faint = degraded(s["x"], np.array(e_all[s["row"]]), donors, seed=1)
        for light, x in (("as observed", s["x"]), ("made fainter", faint)):
            X = {arm: features(s, x, cols, arm) for arm in ARMS}
            for t in TARGETS:
                path = a.out / f"preds/{name}_{t}_{light.replace(' ', '_')}.npz"
                fits = {arm: fit(X[arm], s[t], s["role"], a.trees) for arm in ARMS}
                pred = {arm: fits[arm].predict(X[arm]) for arm in ARMS}
                width = {
                    arm: np.maximum(
                        fit_width(X[arm], pred[arm] - s[t], s["role"], a.trees)
                        .predict(X[arm]), MIN_WIDTH)
                    for arm in ARMS
                }  # fmt: skip
                key = f"{name}|{t}|{light}"
                result["trees"][key] = {k: int(m.n_iter_) for k, m in fits.items()}
                result["scores"][key] = score(
                    s, t, pred, width, s["role"] == SCORE,
                    x[:, columns.G] if light == "made fainter" else None,
                )  # fmt: skip
                np.savez(path, source_id=s["source_id"], role=s["role"], y=s[t],
                         e_y=s["e_" + t], g=x[:, columns.G], **pred,
                         **{f"width_{k}": v for k, v in width.items()},
                         **{q: s[q] for q in PARAMETERS})  # fmt: skip
                if light == "as observed":
                    models[name, t] = fits, pred
                log(key, result["trees"][key])

    for learned in surveys:
        seen = surveys[learned]["source_id"][surveys[learned]["role"] == TRAIN]
        for checked, s in surveys.items():
            if checked == learned:
                continue
            for t in TARGETS:
                fits = models[learned, t][0]
                p = {k: fits[k].predict(features(s, s["x"], cols, k))
                     for k in ("guess", "spectrum")}  # fmt: skip
                excess = p["spectrum"] - p["guess"]
                measured = s[t] - models[checked, t][1]["guess"]
                use = (s["role"] == SCORE) & np.isfinite(measured)
                use &= ~np.isin(s["source_id"], seen)
                for kind, k in (("giants", s["logg"] < GIANT),
                                ("dwarfs", s["logg"] >= GIANT)):  # fmt: skip
                    result["carry_over"].append(
                        dict(target=t, learned=learned, checked=checked, kind=kind)
                        | carry_over(excess[use & k], measured[use & k])
                    )
    (a.out / "metrics.json").write_text(json.dumps(result, indent=1))
    (a.out / "report.md").write_text(markdown(result))
    log("done")


if __name__ == "__main__":
    main()
