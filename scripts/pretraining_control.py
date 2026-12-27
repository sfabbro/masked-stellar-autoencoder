"""Does pretraining help? The same labels and inputs, with and without it.

usage: pretraining_control.py --config CFG --out DIR [--table FITS] [--labels NPZ]
       [--sidecar H5] [--freeze DIR] [--checkpoint CKPT] [--arms trees,random,...]
       [--seeds 0,1,2] [--label-fraction 1.0] [--device cuda]
       [--prepared DIR] [--stages prepare,train,report]

Arms, each trained on the labels as they are and again with noise added
(``training/degrade.py``: a bright labelled star made to look like a real faint one):

* ``trees``: gradient-boosted trees for [Fe/H], no pretraining possible;
* ``random``: the v10 encoder from random weights, trained on the labels only;
* ``pretrained``: the same encoder from the label-free pretraining checkpoint.

The two network arms share the head, the likelihood, the number of steps, the batches
and the seeds, and each picks its own encoder learning rate from the same grid.

* **Inputs.** The configured features without proper motion and position, and without
  J, H, KS (the table's 2MASS values belong to other stars). Parallax in mas, as in
  the pretraining. The scaler is the one, of the pretraining's own and a fit on the
  table, with which the checkpoint predicts the table's hidden XP coefficients better.
  A fifth of the training stars have all XP coefficients hidden, in every arm.
* **Stars.** ``msa-split-v1``: training on FIT. DEV, whose documented use is ranking
  ablations, is cut in two by a hash of the star (or of its group): one half chooses
  (stopping step, learning rate, which control is best), the other half is scored.
  CAL and TEST are not read.
* **Rule.** In each of ``RULE`` (G > 16, [Fe/H] < -2, XP hidden), pretraining is
  compared with the best arm that has none, on the typical [Fe/H] error
  1.4826 median|prediction - label|, bias included. Needed: 10 % smaller in at least
  one. ``met`` and ``not met`` need the bootstrap 95 % interval on one side of 10 %.

The checkpoint was pretrained on the inputs (not the labels) of nearly all XP stars,
the scored ones included. This is also how a catalogue would be made.

The report also gives the checkpoint's own loss on its validation stars, recomputed
with each scaler: with the right one it is the value logged during the pretraining.

Every output is skipped when it exists, so a stopped run continues: ``data/``,
``tune/*.json``, ``preds/*.npz``, ``metrics.json``, ``report.md``.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from scipy.stats import t as student_t
from sklearn.preprocessing import RobustScaler

from masked_stellar_autoencoder.data.covariance_sidecar import (
    CovarianceSidecar,
    xp_normalisation_factor,
)
from masked_stellar_autoencoder.data.msa_split import (
    FREEZE,
    PARTITIONS,
    MsaSplit,
    salt64,
    unit,
)
from masked_stellar_autoencoder.models.checkpoint_load import torch_load_trusted
from masked_stellar_autoencoder.models.model import TabResnetWrapper, make_model
from masked_stellar_autoencoder.qa.stats import MIN_N, STRATA, assign, summary
from masked_stellar_autoencoder.training.anchored_predict import encoder_input
from masked_stellar_autoencoder.training.checkpoint_keys import autoencoder_state_dict
from masked_stellar_autoencoder.training.degrade import (
    Columns,
    FaintDonors,
    cholesky,
    wise_errors,
)

RUNS = Path("/arc/projects/astroai/msa/runs")
TARGETS = ("teff", "logg", "fe_h")
FEH = TARGETS.index("fe_h")
HIDDEN = ("pmra", "pmdec", "RA", "DEC", "J", "H", "KS")
STARTS = ("trees", "random", "pretrained")
NU = 5.0
TRAIN, CHOOSE, SCORE = 0, 1, 2
RULE = {"G > 16": "seen", "[Fe/H] < -2": "seen", "XP hidden": "hidden"}
THRESHOLD = 0.10
MAG = 2.5 / math.log(10)


def log(*args):
    print(time.strftime("%H:%M:%S"), *args, flush=True)


def save(path: Path, **arrays):
    """Write an npz under a temporary name first, so an existing file is complete."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp.npz")
    np.savez(tmp, **arrays)
    os.replace(tmp, path)


# ---------------------------------------------------------------- data


def star_roles(split: MsaSplit, source_id) -> np.ndarray:
    """TRAIN for FIT, CHOOSE or SCORE for the halves of DEV, -1 otherwise."""
    part = split.partition(source_id)
    group = split.group_id(source_id)
    key = np.where(group >= 0, group, np.asarray(source_id, np.int64))
    half = np.where(unit(key, salt64(b"pretraining-control")) < 0.5, CHOOSE, SCORE)
    out = np.full(len(part), -1, np.int8)
    out[part == PARTITIONS.index("FIT")] = TRAIN
    dev = part == PARTITIONS.index("DEV")
    out[dev] = half[dev]
    return out


def read_table(path, columns, errors, rows, source_id, chunk=262_144):
    """Float32 (values, errors) of table ``rows``; a None error column is NaN."""
    from astropy.io import fits

    x = np.full((len(rows), len(columns)), np.nan, np.float32)
    e = np.full_like(x, np.nan)
    with fits.open(path, memmap=True) as hdul:
        data = hdul[1].data
        if len(data) != len(source_id):
            raise ValueError(f"{path}: {len(data)} rows, labels have {len(source_id)}")
        for lo in range(0, len(data), chunk):
            a, b = np.searchsorted(rows, (lo, lo + chunk))
            if a == b:
                continue
            block, at = data[lo : lo + chunk], rows[a:b] - lo
            if not np.array_equal(block["source_id"][at], source_id[rows[a:b]]):
                raise ValueError(f"{path}: source_id differs from the labels")
            for j, (c, err) in enumerate(zip(columns, errors, strict=True)):
                x[a:b, j] = block[c][at]
                if err:
                    e[a:b, j] = block[err][at]
    x[~np.isfinite(x)] = np.nan
    e[~np.isfinite(e) | (e <= 0)] = np.nan
    return x, e


def read_donors(sidecar, rows, x, e, columns: Columns, chunk=512):
    """Cholesky factors of the donors' XP covariances, and which donors have them.

    The donors' XP errors in ``e`` are replaced by those of the covariances; the two
    must agree, or the table and the sidecar are in different units.
    """
    keep = np.ones(len(rows), bool)
    chol = {}
    for band, idx in columns.xp.items():
        factors = np.zeros((len(rows), len(idx), len(idx)), np.float32)
        for lo in range(0, len(rows), chunk):
            sl = slice(lo, lo + chunk)
            cov = sidecar.xp_covariance(rows[sl], band, units="table")
            good = np.isfinite(cov).all((1, 2)) & np.isfinite(x[sl][:, idx]).all(1)
            good &= (np.einsum("nii->ni", cov) > 0).all(1)
            keep[sl] &= good
            factors[sl][good] = cholesky(cov[good])
            sd = np.sqrt(np.einsum("nii->ni", cov[good]))
            ratio = np.nanmedian(e[sl][good][:, idx] / sd) if good.any() else 1.0
            if not 0.67 < ratio < 1.5 and np.isfinite(ratio):
                raise ValueError(
                    f"{band}: table errors are {ratio:.2f} x the sidecar's"
                )
            block = e[sl]
            block[np.ix_(good, idx)] = sd
            e[sl] = block
        chol[band] = factors
    return {b: f[keep] for b, f in chol.items()}, keep


def pretraining_columns(shard, cols, rows=None, chunk=200_000):
    """Float32 ``cols`` of the first ``rows`` rows of a pretraining shard."""
    n = min(len(shard), rows or len(shard))
    parts = []
    for lo in range(0, n, chunk):
        block = shard[lo : min(lo + chunk, n)]
        parts.append(
            np.column_stack([TabResnetWrapper._clean_column(c, block[c]) for c in cols])
        )
    x = np.concatenate(parts)
    x[~np.isfinite(x)] = np.nan
    return x


def fit_scaler(x) -> RobustScaler:
    scaler = RobustScaler().fit(x)
    scaler.center_ = np.nan_to_num(scaler.center_)
    scaler.scale_ = np.where(scaler.scale_ > 0, scaler.scale_, 1.0)
    return scaler


@torch.no_grad()
def hidden_errors(model, scaler, x, hide, n_out, device) -> np.ndarray:
    """|output - input| in scaler units for the ``hide`` entries, NaN elsewhere.

    ``hide``, shaped like ``x``: the entries that the model does not see. The
    pretraining's loss covers these alone, so what the model returns for an entry it
    does see means nothing.
    """
    xs = scaler.transform(x).astype(np.float32)
    seen = torch.as_tensor(np.where(hide, np.nan, xs))
    out = torch.cat(
        [model(encoder_input(b.to(device)))[0].cpu() for b in seen.split(4096)]
    ).numpy()
    return np.where(hide[:, :n_out], np.abs(out - xs[:, :n_out]), np.nan)


def pretraining_loss(model, scaler, x, columns, n_out, device, xp=0.9, other=0.6):
    """The pretraining's loss on ``x``, hiding what it hid: all XP coefficients of a
    share ``xp`` of the stars, and any other entry with probability ``other``."""
    rng = np.random.default_rng(0)
    hide = rng.random(x.shape) < other
    hide[:, columns.all_xp] = rng.random((len(x), 1)) < xp
    return float(np.nanmean(hidden_errors(model, scaler, x, hide, n_out, device)))


def xp_prediction_error(model, scaler, x, columns, n_out, device) -> float:
    """Error of the XP coefficients predicted from the other inputs of the arms, over
    that of their median: mean |error| per coefficient, then the mean over
    coefficients. At 1 the model knows nothing about them."""
    hide = np.zeros(x.shape, bool)
    hide[:, columns.all_xp] = True
    hide[:, [columns.names.index(c) for c in HIDDEN if c in columns.names]] = True
    err = hidden_errors(model, scaler, x, hide, n_out, device)[:, columns.all_xp]
    xp = x[:, columns.all_xp]
    spread = np.nanmean(np.abs(xp - np.nanmedian(xp, 0)), 0)
    return float(np.mean(np.nanmean(err, 0) * scaler.scale_[columns.all_xp] / spread))


def prepare(a, cfg, out: Path):
    """Stage 1: ``data/`` (x.npy, e.npy, donors.npz and last stars.npz)."""
    data = out / "data"
    if a.prepared or (data / "stars.npz").exists():
        return
    data.mkdir(parents=True, exist_ok=True)
    cols, errs = cfg["data"]["feature_cols"], cfg["data"]["error_cols"]
    columns = Columns(cols)
    with np.load(a.labels) as z:
        lab = {k: z[k] for k in ("source_id", "fe_h_core", *TARGETS)}
        lab |= {f"e_{k}": z[f"e_{k}"] for k in TARGETS}
    source_id = lab["source_id"].astype(np.int64)
    role = star_roles(MsaSplit.from_freeze(a.freeze), source_id)
    y = np.column_stack([lab[t] for t in TARGETS]).astype(np.float32)
    rows = np.flatnonzero((role >= 0) & np.isfinite(y).any(1))
    if a.limit and len(rows) > a.limit:
        rows = np.sort(np.random.default_rng(0).choice(rows, a.limit, replace=False))
    log(f"prepare: {len(rows)} labelled stars", np.bincount(role[rows]))
    x, e = read_table(a.table, cols, errs, rows, source_id)
    # the table normalises its XP coefficients to G = 8.5, but not their errors
    f = xp_normalisation_factor(x[:, columns.G])
    for i in columns.all_xp:
        e[:, i] /= f
    with CovarianceSidecar(a.sidecar) as sc:
        names = {"G": "phot_g", "BP": "phot_bp", "RP": "phot_rp"}
        found = sc.read(
            ["source_id", *(f"{n}_mean_flux_over_error" for n in names.values())]
        )
        if not np.array_equal(found["source_id"], source_id):
            raise ValueError("the sidecar rows are not the table rows")
        for c, n in names.items():
            snr = found[f"{n}_mean_flux_over_error"][rows]
            e[:, cols.index(c)] = np.where(snr > 0, MAG / np.maximum(snr, 1e-6), np.nan)
        if "W2" in cols:
            w1, w2 = cols.index("W1"), cols.index("W2")
            e[:, w2] = wise_errors(x[:, w1], x[:, w2])
        fit = np.flatnonzero(role[rows] == TRAIN)
        colour = x[fit][:, columns.BP] - x[fit][:, columns.RP]
        bank = fit[FaintDonors.choose_rows(x[fit][:, columns.G], colour, a.donors)]
        dx, de = x[bank], e[bank]
        chol, keep = read_donors(sc, rows[bank], dx, de, columns)
    log(f"prepare: {keep.sum()} donors of {len(bank)} with XP covariances")
    if not keep.any():
        raise ValueError("no donor has an XP covariance")
    save(data / "donors.npz", x=dx[keep], e=de[keep], **chol)
    np.save(data / "x.npy", x)
    np.save(data / "e.npy", e)
    save(
        data / "stars.npz", table_row=rows, source_id=source_id[rows], role=role[rows],
        y=y[rows], e_y=np.column_stack([lab[f"e_{t}"] for t in TARGETS])[rows].astype("f4"),
        fe_h_core=lab["fe_h_core"][rows].astype("f4"),
    )  # fmt: skip


def choose_scaler(a, cfg, out: Path):
    """Stage 1, second part: ``data/scaler.npz``."""
    path = out / "data/scaler.npz"
    if path.exists():
        return
    import h5py

    arrays = a.prepared or out / "data"
    cols = cfg["data"]["feature_cols"]
    columns, n_out = Columns(cols), len(cfg["data"]["recon_cols"])
    x = np.load(arrays / "x.npy", mmap_mode="r")
    with np.load(arrays / "stars.npz") as z:
        fit = np.flatnonzero(z["role"] == TRAIN)
    valid = cfg["data"].get("valid_keys") or []
    with h5py.File(a.pretrain_data or cfg["data"]["datafile"], "r") as f:
        first = next(k for k in f if k not in valid)
        # the pretraining of July 2026 fitted its scaler on its first training shard
        scalers = {"pretraining": fit_scaler(pretraining_columns(f[first], cols))}
        own = [pretraining_columns(f[k], cols, 20_000) for k in valid]
    scalers["table"] = fit_scaler(x[fit])
    model = build_encoder(cfg, a.checkpoint, "pretrained").to(a.device).eval()
    seen = x[np.sort(np.random.default_rng(0).permutation(fit)[:20_000])]
    err = {k: xp_prediction_error(model, s, seen, columns, n_out, a.device)
           for k, s in scalers.items()}  # fmt: skip
    loss = {k: pretraining_loss(model, s, np.concatenate(own), columns, n_out, a.device)
            if own else math.nan for k, s in scalers.items()}  # fmt: skip
    use = min(err, key=err.get)
    log(f"scaler: hidden XP error over that of the median {err}; loss on the"
        f" pretraining's validation stars {loss}; used: {use}")  # fmt: skip
    save(
        path, center=scalers[use].center_, scale=scalers[use].scale_, used=use,
        names=list(err), xp_error=list(err.values()), loss=list(loss.values()),
    )  # fmt: skip


class Data:
    """The prepared arrays, the donor bank and the scaler, for every arm."""

    def __init__(self, a, cfg, out: Path):
        d = a.prepared or out / "data"
        self.cols = cfg["data"]["feature_cols"]
        self.columns = Columns(self.cols)
        self.device = torch.device(a.device)
        self.x = torch.from_numpy(np.load(d / "x.npy"))
        self.e = torch.from_numpy(np.load(d / "e.npy"))
        with np.load(d / "stars.npz") as z:
            self.stars = {k: z[k] for k in z.files}
        with np.load(out / "data/scaler.npz") as z:
            self.center = torch.as_tensor(z["center"], dtype=torch.float32)
            self.scale = torch.as_tensor(z["scale"], dtype=torch.float32)
            self.scaler_note = dict(
                used=str(z["used"]), names=z["names"].tolist(),
                xp_error=z["xp_error"].tolist(), loss=z["loss"].tolist(),
            )  # fmt: skip
        self.center, self.scale = (t.to(self.device) for t in (self.center, self.scale))
        with np.load(d / "donors.npz") as z:
            self.donors = FaintDonors(
                z["x"],
                z["e"],
                {b: z[b] for b in self.columns.xp},
                self.columns,
                a.device,
            )
        self.hidden = [self.cols.index(c) for c in HIDDEN if c in self.cols]
        self.train = np.flatnonzero(self.stars["role"] == TRAIN)
        if a.label_fraction < 1:
            n = max(1, round(a.label_fraction * len(self.train)))
            rng = np.random.default_rng(0)
            self.train = np.sort(rng.choice(self.train, n, replace=False))
        self.held = np.flatnonzero(self.stars["role"] != TRAIN)
        y = self.stars["y"][self.train]
        self.y_mean, self.y_sd = np.nanmean(y, 0), np.nanstd(y, 0)
        self.y = torch.from_numpy((self.stars["y"] - self.y_mean) / self.y_sd).float()
        self.e_y = torch.from_numpy(self.stars["e_y"] / self.y_sd).float()

    def inputs(self, rows, noise=0.0, hide_xp=0.0, generator=None):
        """Table-unit inputs of ``rows``; shares ``noise`` and ``hide_xp`` of them changed."""
        x = self.x[rows].to(self.device)

        def some(p):
            return (torch.rand(len(x), device=self.device, generator=generator) < p)[
                :, None
            ]

        if noise:
            y, _ = self.donors.degrade(x, self.e[rows].to(self.device), generator)
            x = torch.where(some(noise), y, x)
        if hide_xp:
            hide = torch.zeros(x.shape[1], dtype=torch.bool, device=self.device)
            hide[self.columns.all_xp] = True
            x = torch.where(some(hide_xp) & hide, torch.nan, x)
        return x


# ---------------------------------------------------------------- networks


def build_encoder(cfg, checkpoint, start):
    """The configured autoencoder, from random weights or from the checkpoint."""
    m = cfg["model"]
    model = make_model(
        len(cfg["data"]["feature_cols"]), m["layer_dims"], len(cfg["data"]["recon_cols"]),
        m["pt_activ_func"], m["rtdl_embed"], m["norm"], decoder_dims=m.get("decoder_dims"),
        encoder_type=m.get("encoder_type", "resnet"),
    )  # fmt: skip
    if start == "pretrained":
        state = torch_load_trusted(checkpoint, map_location="cpu")
        model.load_state_dict(autoencoder_state_dict(state))
    return model


class Regressor(torch.nn.Module):
    """Encoder and a small head: mean and log scale of each scaled target."""

    def __init__(self, encoder, dim):
        super().__init__()
        self.encoder = encoder
        self.head = torch.nn.Sequential(
            torch.nn.Linear(dim, 256), torch.nn.GELU(),
            torch.nn.Linear(256, 2 * len(TARGETS)),
        )  # fmt: skip

    def forward(self, x):
        mean, log_scale = self.head(self.encoder(x)).chunk(2, -1)
        return mean, log_scale.clamp(-7, 3)


def student_nll(mean, log_scale, y, e):
    """Student-t loss per star and target, label error in quadrature; NaN label -> 0."""
    ok = torch.isfinite(y)
    var = torch.exp(2 * log_scale) + torch.nan_to_num(e).square()
    r2 = (torch.where(ok, y, mean) - mean).square() / var
    return ok * (0.5 * torch.log(var) + 0.5 * (NU + 1) * torch.log1p(r2 / NU))


@torch.no_grad()
def predict(net, data: Data, rows, hide_xp, batch=8192):
    """Scaled (mean, log scale) of ``rows``."""
    net.eval()
    out = []
    for i in range(0, len(rows), batch):
        x = data.inputs(rows[i : i + batch], hide_xp=float(hide_xp))
        out.append(torch.stack(net(scaled(data, x)), -1).cpu())
    net.train()
    return torch.cat(out).unbind(-1)


def scaled(data: Data, x):
    return encoder_input((x - data.center) / data.scale, data.hidden)


def choice_loss(net, data: Data) -> float:
    """Mean [Fe/H] loss over the rule's groups and all stars of the choosing half."""
    rows = data.held[data.stars["role"][data.held] == CHOOSE]
    groups = star_groups(data, rows)
    seen, hidden = (
        student_nll(*predict(net, data, rows, h), data.y[rows], data.e_y[rows])[:, FEH]
        for h in (False, True)
    )
    ok = np.isfinite(data.stars["y"][rows, FEH])
    parts = [seen[ok].mean(), hidden[ok].mean()]
    parts += [seen[groups[g] & ok].mean() for g in ("G > 16", "[Fe/H] < -2")
              if (groups[g] & ok).any()]  # fmt: skip
    return float(torch.stack(parts).mean())


def train_network(a, cfg, data: Data, start, noise, lr, seed, steps):
    """Train one network; returns it at its best step on the choosing half, and a log."""
    torch.manual_seed(seed)
    gen = torch.Generator(data.device).manual_seed(seed)
    rng = np.random.default_rng(seed)
    encoder = build_encoder(cfg, a.checkpoint, start).encoder
    net = Regressor(encoder, cfg["model"]["layer_dims"][-1]).to(data.device)
    opt = torch.optim.AdamW(
        [dict(params=net.encoder.parameters(), lr=lr),
         dict(params=net.head.parameters(), lr=1e-3)], weight_decay=1e-4,
    )  # fmt: skip
    warm = max(1, steps // 20)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: min((s + 1) / warm, 0.5 * (1 + math.cos(math.pi * s / steps)) + 1e-3),
    )
    history, best = [], (math.inf, 0, None)
    every = max(1, min(a.eval_every, steps))
    t0 = time.time()
    for step in range(1, steps + 1):
        rows = data.train[rng.integers(0, len(data.train), a.batch)]
        x = data.inputs(rows, a.noise_share if noise else 0.0, a.hide_xp, gen)
        y, e = data.y[rows].to(data.device), data.e_y[rows].to(data.device)
        loss = student_nll(*net(scaled(data, x)), y, e).sum(1).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % every == 0 or step == steps:
            value = choice_loss(net, data)
            history.append((step, float(loss.detach()), value))
            log(f"  step {step}/{steps} loss {history[-1][1]:.3f} choice {value:.4f}"
                f" ({step * a.batch / (time.time() - t0):.0f} stars/s)")  # fmt: skip
            if value < best[0]:
                best = (value, step, {k: v.detach().cpu().clone()
                                      for k, v in net.state_dict().items()})  # fmt: skip
    if best[2] is None:
        raise RuntimeError(f"{start}, lr {lr}: the loss is not finite")
    net.load_state_dict(best[2])
    return net, dict(lr=lr, seed=seed, steps=steps, best_step=best[1],
                     choice=best[0], history=history)  # fmt: skip


def tune(a, cfg, data: Data, out: Path, start, noise) -> float:
    """The encoder learning rate with the lowest choice loss in short runs."""
    path = out / "tune" / f"{arm_name(start, noise)}.json"
    if not path.exists():
        runs = []
        for lr in a.lrs:
            log(f"tune {arm_name(start, noise)} lr {lr:g}")
            try:
                runs.append(
                    train_network(a, cfg, data, start, noise, lr, 1000, a.tune_steps)[1]
                )
            except RuntimeError as exc:
                if "not finite" not in str(exc):
                    raise
                log("  ", exc)
        if not runs:
            raise RuntimeError(f"{arm_name(start, noise)}: no learning rate trains")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(runs, indent=1))
    return min(json.loads(path.read_text()), key=lambda r: r["choice"])["lr"]


def run_network(a, cfg, data: Data, out: Path, start, noise, seed):
    lr = tune(a, cfg, data, out, start, noise)
    log(f"train {arm_name(start, noise)} seed {seed} lr {lr:g}")
    net, info = train_network(a, cfg, data, start, noise, lr, seed, a.steps)
    res = {}
    for name, hide in (("seen", False), ("hidden", True)):
        mean, log_scale = (t.numpy() for t in predict(net, data, data.held, hide))
        res[f"mean_{name}"] = mean * data.y_sd + data.y_mean
        res[f"scale_{name}"] = np.exp(log_scale) * data.y_sd
    return res, info


# ---------------------------------------------------------------- trees


def run_trees(a, cfg, data: Data, out: Path, start, noise, seed):
    """Boosted trees for [Fe/H] on the same inputs, stopped on the choosing half.

    With noise, every star enters twice: as it is and degraded.
    """
    from sklearn.ensemble import HistGradientBoostingRegressor

    use = [i for i in range(len(data.cols)) if i not in data.hidden]
    gen = torch.Generator(data.device).manual_seed(seed)

    def table(rows, **kw):
        parts = [data.inputs(rows[i : i + 65_536], generator=gen, **kw)[:, use].cpu()
                 for i in range(0, len(rows), 65_536)]  # fmt: skip
        return torch.cat(parts).numpy()

    y, e = data.stars["y"][:, FEH], np.nan_to_num(data.stars["e_y"][:, FEH])
    rows = data.train[np.isfinite(y[data.train])]
    X = [table(rows, hide_xp=a.hide_xp)]
    if noise:
        X.append(table(rows, noise=1.0, hide_xp=a.hide_xp))
    rows = np.tile(rows, len(X))
    stop = data.held[data.stars["role"][data.held] == CHOOSE]
    stop = stop[np.isfinite(y[stop])]
    X_stop = np.concatenate([table(stop), table(stop, hide_xp=1.0)])
    model = HistGradientBoostingRegressor(
        max_iter=a.trees, learning_rate=0.1, max_leaf_nodes=63, min_samples_leaf=50,
        l2_regularization=1.0, early_stopping=True, n_iter_no_change=20, random_state=seed,
    )  # fmt: skip
    model.fit(
        np.concatenate(X), y[rows], sample_weight=1 / (0.1**2 + e[rows] ** 2),
        X_val=X_stop, y_val=np.tile(y[stop], 2),
        sample_weight_val=np.tile(1 / (0.1**2 + e[stop] ** 2), 2),
    )  # fmt: skip
    res = {}
    for name, hide in (("seen", 0.0), ("hidden", 1.0)):
        mean = np.full((len(data.held), len(TARGETS)), np.nan)
        mean[:, FEH] = model.predict(table(data.held, hide_xp=hide))
        res[f"mean_{name}"], res[f"scale_{name}"] = mean, np.full_like(mean, np.nan)
    return res, dict(seed=seed, steps=a.trees, best_step=int(model.n_iter_))


# ---------------------------------------------------------------- scores


def arm_name(start, noise) -> str:
    return start + ("+noise" if noise else "")


def star_groups(data: Data, rows) -> dict:
    """Boolean masks of the scored groups (the rule's first)."""
    s = data.stars
    g = data.x[rows, data.columns.G].numpy()
    feh, core = s["y"][rows, FEH], s["fe_h_core"][rows]
    out = {
        "G > 16": g > 16,
        "[Fe/H] < -2": feh < -2,
        "G > 16 and [Fe/H] < -2": (g > 16) & (feh < -2),
        "high-resolution [Fe/H] < -2": core < -2,
        "all": np.ones(len(rows), bool),
    }
    bins = assign("G", g)
    out |= {f"G {b}": bins == b for b in STRATA["G"][1] if (bins == b).any()}
    return out


def typical_error(d) -> np.ndarray:
    """1.4826 median |d| along the last axis: the NMAD about zero, so bias counts."""
    return 1.4826 * np.median(np.abs(d), axis=-1)


def compare(d_a, d_b, n_boot=1000, seed=0) -> dict:
    """1 - error(a) / error(b), seeds averaged, with a bootstrap over the same stars.

    ``d_a``, ``d_b``: (seeds, stars) residuals.
    """
    n = d_a.shape[1]
    if n < MIN_N:
        return dict(n=n, gain=math.nan, lo=math.nan, hi=math.nan)

    def gain(idx):
        return 1 - np.mean([typical_error(d[idx]) for d in d_a]) / np.mean(
            [typical_error(d[idx]) for d in d_b]
        )

    rng = np.random.default_rng(seed)
    boot = [gain(rng.integers(0, n, n)) for _ in range(n_boot)]
    lo, hi = np.percentile(boot, (2.5, 97.5))
    per_seed = [float(1 - typical_error(d) / np.mean([typical_error(b) for b in d_b]))
                for d in d_a]  # fmt: skip
    return dict(n=n, gain=float(gain(np.arange(n))), lo=float(lo), hi=float(hi),
                per_seed=per_seed)  # fmt: skip


def verdict(results) -> str:
    """met / not met / undecided from the rule's comparisons."""
    if any(r["lo"] >= THRESHOLD for r in results):
        return "met"
    if results and all(r["hi"] < THRESHOLD for r in results):
        return "not met"
    return "undecided"


def report(a, data: Data, out: Path) -> dict:
    """Stage 3: ``metrics.json`` and ``report.md`` from every ``preds/*.npz``."""
    preds, info = {}, {}
    for path in sorted((out / "preds").glob("*.npz")):
        name, seed = path.stem.rsplit("_s", 1)
        with np.load(path) as z:
            preds.setdefault(name, {})[seed] = {k: z[k] for k in z.files if k != "info"}
            info.setdefault(name, {})[seed] = json.loads(str(z["info"]))
    y, e = data.stars["y"][data.held], np.nan_to_num(data.stars["e_y"][data.held])
    role = data.stars["role"][data.held]
    groups = star_groups(data, data.held)
    cells = [(g, "seen") for g in groups] + [("XP hidden", "hidden")]
    cells += [(f"{g}, XP hidden", "hidden") for g in ("G > 16", "[Fe/H] < -2")]

    def residuals(arm, cell, scenario, half, k=FEH):
        mask = groups.get(cell.removesuffix(", XP hidden"), groups["all"])
        m = mask & (role == half) & np.isfinite(y[:, k])
        return np.stack(
            [p[f"mean_{scenario}"][m, k] - y[m, k] for p in preds[arm].values()]
        ), m

    table = []
    for arm in preds:
        for cell, scenario in cells:
            for k, target in enumerate(TARGETS):
                d, m = residuals(arm, cell, scenario, SCORE, k)
                if not np.isfinite(d).any() or not d.size:
                    continue
                stats = [summary(row) for row in d]
                scale = np.stack(
                    [p[f"scale_{scenario}"][m, k] for p in preds[arm].values()]
                )
                half = student_t.ppf(0.84, NU) * np.sqrt(scale**2 + e[m, k] ** 2)
                row = dict(
                    arm=arm, cell=cell, target=target, n=stats[0]["n"],
                    error=float(np.mean(typical_error(d))),
                    bias=float(np.mean([s["bias"] for s in stats])),
                    nmad=float(np.mean([s["nmad"] for s in stats])),
                    label_error=float(np.median(e[m, k])),
                    coverage68=float(np.mean(np.abs(d) < half)) if np.isfinite(scale).any()
                    else math.nan,
                )  # fmt: skip
                table.append(row)

    def best(arms, cell, scenario):
        """The arm with the smallest error on the choosing half."""
        err = {}
        for arm in arms:
            d, _ = residuals(arm, cell, scenario, CHOOSE)
            err[arm] = typical_error(d).mean() if d.size else math.inf
        return min(err, key=err.get)

    pre = [k for k in preds if k.startswith("pretrained")]
    controls = [k for k in preds if k not in pre]
    rule, noise = [], []
    for cell, scenario in RULE.items():
        if pre and controls:
            p, c = best(pre, cell, scenario), best(controls, cell, scenario)
            r = compare(residuals(p, cell, scenario, SCORE)[0],
                        residuals(c, cell, scenario, SCORE)[0])  # fmt: skip
            rule.append(dict(cell=cell, pretrained=p, control=c, **r))
        for start in STARTS:
            if {start, start + "+noise"} <= set(preds):
                r = compare(residuals(start + "+noise", cell, scenario, SCORE)[0],
                            residuals(start, cell, scenario, SCORE)[0])  # fmt: skip
                noise.append(dict(cell=cell, start=start, **r))
    late = [f"{k} seed {s}" for k, v in info.items() for s, i in v.items()
            if i["best_step"] >= i["steps"]]  # fmt: skip
    complete = len(preds) == 2 * len(STARTS)
    result = dict(
        verdict=verdict(rule) if complete else "incomplete", threshold=THRESHOLD,
        rule=rule, noise=noise, best_at_last_step=late, scaler=data.scaler_note,
        n_train=len(data.train), label_fraction=a.label_fraction, table=table,
        runs={k: {s: {x: i[x] for x in i if x != "history"} for s, i in v.items()}
              for k, v in info.items()},
    )  # fmt: skip
    (out / "metrics.json").write_text(json.dumps(result, indent=1))
    (out / "report.md").write_text(markdown(result))
    log("report:", result["verdict"], out / "report.md")
    return result


def markdown(r) -> str:
    def pct(c):
        return (
            f"{100 * c['gain']:+.1f} % ({100 * c['lo']:+.1f} to {100 * c['hi']:+.1f})"
        )

    lines = [
        "# Pretraining control",
        "",
        f"Rule (pretraining at least {100 * r['threshold']:.0f} % better than the best arm"
        f" without it, in one group): **{r['verdict']}**.",
        "",
        f"{r['n_train']} training stars. Input scaler: {r['scaler']['used']}.",
        "",
        "Does the checkpoint read its inputs as it was trained to? First column: its error"
        " for hidden XP coefficients of the table over that of their median (1: it knows"
        " nothing). Second: its loss on the pretraining's validation stars, to compare with"
        " the value logged then.",
        "",
        "| Scaler | Hidden XP error | Pretraining loss |",
        "|---|---|---|",
        *(
            f"| {k} | {e:.3f} | {v:.3f} |"
            for k, e, v in zip(
                *(r["scaler"][c] for c in ("names", "xp_error", "loss")), strict=True
            )
        ),
        "",
        "Gain: how much smaller the typical [Fe/H] error, 1.4826 median|prediction - label|,"
        " is on the scoring half of DEV (bootstrap 95 % interval).",
        "",
        "| Group | Pretrained arm | Best control | Stars | Gain from pretraining |",
        "|---|---|---|---|---|",
    ]
    lines += [f"| {c['cell']} | {c['pretrained']} | {c['control']} | {c['n']} | {pct(c)} |"
              for c in r["rule"]]  # fmt: skip
    lines += [
        "",
        "| Group | Start | Stars | Gain from the added noise |",
        "|---|---|---|---|",
    ]
    lines += [
        f"| {c['cell']} | {c['start']} | {c['n']} | {pct(c)} |" for c in r["noise"]
    ]
    if r["best_at_last_step"]:
        lines += ["", "Best at the last step, so check with twice the `--steps` whether they were"
            " done learning: "
                  + ", ".join(r["best_at_last_step"]) + "."]  # fmt: skip
    for target in TARGETS:
        lines += ["", f"## {target}", "",
                  "| Group | Arm | Stars | Typical error | Bias | NMAD | Label error | 68 % coverage |",
                  "|---|---|---|---|---|---|---|---|"]  # fmt: skip
        d = 0 if target == "teff" else 3
        for c in sorted((c for c in r["table"] if c["target"] == target),
                        key=lambda c: c["cell"]):  # fmt: skip
            lines.append(
                f"| {c['cell']} | {c['arm']} | {c['n']} | {c['error']:.{d}f} |"
                f" {c['bias']:+.{d}f} | {c['nmad']:.{d}f} | {c['label_error']:.{d}f} |"
                f" {c['coverage68']:.2f} |"
            )
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- command line


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument(
        "--config", required=True, help="fine-tune config: features and model"
    )
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--table", default=RUNS / "multisurvey_table_20261117_v5/finetune.fits"
    )
    p.add_argument(
        "--labels", default=RUNS / "likelihood_head_s1_v10_20261121/labels.npz"
    )
    p.add_argument(
        "--sidecar", default=RUNS / "covariance_sidecar_20261120/sidecar_table.h5"
    )
    p.add_argument("--freeze", default=FREEZE)
    p.add_argument("--checkpoint", help="default: model.saved_weights of the config")
    p.add_argument("--pretrain-data", help="default: data.datafile of the config")
    p.add_argument(
        "--prepared", type=Path, help="data/ of an earlier run, to use its arrays"
    )
    p.add_argument("--stages", default="prepare,train,report")
    default_arms = ",".join(arm_name(s, n) for s in STARTS for n in (False, True))
    p.add_argument("--arms", default=default_arms)
    p.add_argument("--seeds", default="0,1,2", help="networks; the trees use the first")
    p.add_argument("--label-fraction", type=float, default=1.0)
    p.add_argument(
        "--limit", type=int, help="use this many labelled stars (smoke runs)"
    )
    p.add_argument("--donors", type=int, default=40_000)
    p.add_argument("--noise-share", type=float, default=0.5)
    p.add_argument("--hide-xp", type=float, default=0.2)
    p.add_argument("--lrs", default="3e-5,1e-4,3e-4,1e-3")
    p.add_argument("--steps", type=int, default=20_000)
    p.add_argument("--tune-steps", type=int, default=3_000)
    p.add_argument("--eval-every", type=int, default=1_000)
    p.add_argument("--batch", type=int, default=4_096)
    p.add_argument("--trees", type=int, default=5_000, help="most boosting rounds")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args(argv)
    a.lrs = [float(v) for v in a.lrs.split(",")]
    cfg = yaml.safe_load(Path(a.config).read_text())
    a.checkpoint = a.checkpoint or cfg["model"]["saved_weights"]
    arms = a.arms.split(",")
    unknown = set(arms) - set(default_arms.split(","))
    if unknown:
        p.error(f"unknown arms {sorted(unknown)}")
    torch.set_float32_matmul_precision("high")
    stages = a.stages.split(",")
    if "prepare" in stages:
        prepare(a, cfg, a.out)
        choose_scaler(a, cfg, a.out)
    data = Data(a, cfg, a.out)
    if "train" in stages:
        for arm in arms:
            start, noise = arm.removesuffix("+noise"), arm.endswith("+noise")
            seeds = a.seeds.split(",")
            for seed in seeds[:1] if start == "trees" else seeds:
                path = a.out / "preds" / f"{arm}_s{seed}.npz"
                if path.exists():
                    continue
                run = run_trees if start == "trees" else run_network
                res, info = run(a, cfg, data, a.out, start, noise, int(seed))
                res = {k: v.astype(np.float32) for k, v in res.items()}
                save(path, info=json.dumps(info), **res)
                log(
                    f"done {arm} seed {seed}, best at {info['best_step']}/{info['steps']}"
                )
    if "report" in stages:
        report(a, data, a.out)


if __name__ == "__main__":
    main()
