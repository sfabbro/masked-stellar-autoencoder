"""The pretraining control experiment, end to end on a small synthetic table (CPU)."""

import importlib.util
import json
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pytest
import torch
import yaml
from astropy.io import fits

from masked_stellar_autoencoder.models.model import make_model

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "pretraining_control", ROOT / "scripts/pretraining_control.py"
)
pc = importlib.util.module_from_spec(spec)
sys.modules["pretraining_control"] = pc
spec.loader.exec_module(pc)

XP = [f"{b}_{i}" for b in ("bp", "rp") for i in range(1, 56)]
COLS = ["W1", "W2", "G", "BP", "RP", *XP, "gmag", "J", "PARALLAX", "EBV", "pmra"]
ERRS = [None] * 5 + [c.replace("p_", "pe_") for c in XP]
ERRS += ["E_g", "E_J", "e_parallax", None, "e_pmra"]
N = 1500


def _stars(rng, n):
    """A table whose XP coefficients carry Teff and [Fe/H], noisier when fainter."""
    teff, logg = rng.uniform(4000, 6500, n), rng.uniform(1, 4.8, n)
    feh, G = rng.uniform(-3.0, 0.3, n), rng.uniform(11, 17.6, n)
    colour = 1.0 - (teff - 5200) / 2500
    sd = 0.02 * 10 ** (0.3 * (G - 14))
    signal = np.stack([(teff - 5200) / 800, (feh + 1.3) / 1.0, (logg - 3) / 1.0], 1)
    weights = np.random.default_rng(5).normal(size=(3, len(XP)))
    t = dict(W1=G - 1, W2=G - 1.05, G=G, BP=G + 0.4 * colour, RP=G - 0.6 * colour)
    xp = signal @ weights + sd[:, None] * rng.normal(size=(n, len(XP)))
    t |= {c: xp[:, i] for i, c in enumerate(XP)}
    t |= dict(gmag=G + 0.1, J=G - 1.2, PARALLAX=rng.uniform(0.2, 3, n),
              EBV=rng.uniform(0, 0.1, n), pmra=rng.normal(size=n))  # fmt: skip
    e = {c.replace("p_", "pe_"): sd for c in XP}
    e |= dict(E_g=0.01 * sd / 0.02, E_J=np.full(n, 0.02), e_parallax=np.full(n, 0.05),
              e_pmra=np.full(n, 0.05))  # fmt: skip
    return t, e, np.stack([teff, logg, feh], 1), sd


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("control")
    rng = np.random.default_rng(0)
    t, e, y, sd = _stars(rng, N)
    sid = np.arange(N, dtype="i8") * 1000 + 10**15
    # raw Gaia units: table value x 10^((8.5 - G) / 2.5). The sidecar holds everything
    # in them, and the table its XP errors, but not its XP coefficients.
    f = 10 ** ((8.5 - t["G"]) / 2.5)
    e |= {c.replace("p_", "pe_"): sd * f for c in XP}
    fits.BinTableHDU.from_columns(
        [fits.Column("source_id", "K", array=sid)]
        + [fits.Column(k, "D", array=v) for k, v in {**t, **e}.items()]
    ).writeto(tmp / "table.fits")
    labels = {k: y[:, i] for i, k in enumerate(pc.TARGETS)}
    labels["teff"][::7] = np.nan
    np.savez(tmp / "labels.npz", source_id=sid, fe_h_core=np.where(rng.random(N) < 0.3, y[:, 2], np.nan),
             e_teff=np.full(N, 50.0), e_logg=np.full(N, 0.05), e_fe_h=np.full(N, 0.05),
             **labels)  # fmt: skip
    with h5py.File(tmp / "sidecar.h5", "w") as h:
        h.attrs["format_version"] = "1"
        h["source_id"], h["phot_g_mean_mag"] = sid, t["G"]
        for b in ("g", "bp", "rp"):
            h[f"phot_{b}_mean_flux_over_error"] = 20 / sd
        for b, off in (("bp", 0), ("rp", 55)):
            xp = np.stack([t[c] for c in XP[off : off + 55]], 1)
            h[f"{b}_coefficients"] = xp * f[:, None]
            h[f"{b}_coefficient_errors"] = np.repeat((sd * f)[:, None], 55, 1)
            h[f"{b}_coefficient_correlations"] = np.zeros((N, 1485), "f4")
            h[f"{b}_standard_deviation"] = np.ones(N)
    part = np.repeat([0, 1, 2, 3], [900, 500, 50, 50])  # FIT, DEV, CAL, TEST
    (tmp / "freeze").mkdir()
    pd.DataFrame(
        dict(
            source_id=sid,
            partition=part,
            group_id=-1,
            input_class=0,
            reserved_reason="",
        )
    ).to_parquet(tmp / "freeze/overrides.parquet")
    pre, *_ = _stars(rng, 400)
    rec = np.zeros(200, [(c, "f4") for c in COLS])
    with h5py.File(tmp / "pretrain.h5", "w") as h:
        for k in range(2):
            for c in COLS:
                rec[c] = pre[c][200 * k : 200 * (k + 1)]
            h[f"shard{k}"] = rec
    config = dict(
        data=dict(feature_cols=COLS, error_cols=ERRS, recon_cols=COLS[:-1],
                  datafile=str(tmp / "pretrain.h5"), valid_keys=["shard1"]),
        model=dict(layer_dims=[64, 32], pt_activ_func="elu", rtdl_embed=4, norm="layer",
                   decoder_dims=[32], saved_weights=str(tmp / "ckpt.pth")),
    )  # fmt: skip
    (tmp / "config.yaml").write_text(yaml.safe_dump(config))
    torch.manual_seed(1)
    model = make_model(
        len(COLS), [64, 32], len(COLS) - 1, "elu", 4, "layer", decoder_dims=[32]
    )
    torch.save(dict(model_state_dict=model.state_dict(), epoch=1), tmp / "ckpt.pth")
    return tmp, y, part, sid, sd


def _args(tmp, out):
    return [
        "--config", str(tmp / "config.yaml"), "--out", str(out),
        "--table", str(tmp / "table.fits"), "--labels", str(tmp / "labels.npz"),
        "--sidecar", str(tmp / "sidecar.h5"), "--freeze", str(tmp / "freeze"),
        "--device", "cpu", "--donors", "300", "--seeds", "0,1", "--steps", "60",
        "--tune-steps", "10", "--eval-every", "30", "--batch", "128",
        "--lrs", "1e-3,3e-3", "--trees", "30",
    ]  # fmt: skip


def test_every_arm_runs_and_is_scored_on_the_same_held_out_stars(world, tmp_path):
    tmp, y, part, sid, sd = world
    pc.main(_args(tmp, tmp_path))
    with np.load(tmp_path / "data/stars.npz") as z:
        role, used = z["role"], np.isin(sid, z["source_id"])
    assert not used[part >= 2].any()  # CAL and TEST are not read
    e = np.load(tmp_path / "data/e.npy")[:, [COLS.index(c) for c in XP]]
    np.testing.assert_allclose(e, np.tile(sd[used, None], 110), rtol=1e-4)
    assert (role == pc.TRAIN).sum() == 900
    held = (role == pc.CHOOSE).sum(), (role == pc.SCORE).sum()
    assert sum(held) == 500 and min(held) > 180

    r = json.loads((tmp_path / "metrics.json").read_text())
    assert set(r["runs"]) == {
        "trees", "trees+noise", "random", "random+noise", "pretrained", "pretrained+noise",
    }  # fmt: skip
    assert len(r["runs"]["random"]) == 2 and len(r["runs"]["trees"]) == 1
    assert [c["cell"] for c in r["rule"]] == list(pc.RULE)
    assert r["verdict"] in ("met", "not met", "undecided")
    everyone = {c["arm"]: c for c in r["table"]
                if c["cell"] == "all" and c["target"] == "fe_h"}  # fmt: skip
    spread = 1.4826 * np.median(np.abs(y[:, 2] - np.median(y[:, 2])))
    assert all(c["error"] < 0.8 * spread for c in everyone.values())  # they learn
    assert len({c["n"] for c in everyone.values()}) == 1
    hidden = [
        c for c in r["table"] if c["cell"] == "XP hidden" and c["target"] == "fe_h"
    ]
    assert all(c["error"] > everyone[c["arm"]]["error"] for c in hidden)
    assert "Pretraining control" in (tmp_path / "report.md").read_text()

    # a second call only rewrites the report; a missing run is made again
    kept = tmp_path / "preds/pretrained_s0.npz"
    before = kept.stat().st_mtime_ns
    lost = tmp_path / "preds/random_s1.npz"
    with np.load(lost) as z:
        old = z["mean_seen"]
    lost.unlink()
    pc.main(_args(tmp, tmp_path))
    assert kept.stat().st_mtime_ns == before
    with np.load(lost) as z:
        np.testing.assert_allclose(z["mean_seen"], old, rtol=1e-3)


def test_scaler_check_scores_only_what_the_model_does_not_see():
    rng = np.random.default_rng(0)
    columns, n_out = pc.Columns(COLS), len(COLS) - 1
    x = (5 + 2 * rng.normal(size=(4000, len(COLS)))).astype("f4")
    x[:, columns.all_xp] += 3 * x[:, [columns.G]]
    x[::3, 0] = np.nan
    scaler = pc.fit_scaler(x)
    xp = columns.all_xp
    centre, scale = (torch.as_tensor(v) for v in (scaler.center_, scaler.scale_))

    def constant(v):
        assert (v[:, xp] == -9999).all(1).float().mean() > 0.85  # hidden together
        return (torch.zeros(len(v), n_out),)

    def from_g(v):  # knows how XP depends on G, and nothing about the noise
        out = torch.zeros(len(v), n_out)
        g = v[:, columns.G] * scale[columns.G] + centre[columns.G]
        out[:, xp] = ((5 + 3 * g[:, None] - centre[xp]) / scale[xp]).float()
        return (out,)

    error = pc.xp_prediction_error(constant, scaler, x, columns, n_out, "cpu")
    assert error == pytest.approx(1, abs=0.01)
    error = pc.xp_prediction_error(from_g, scaler, x, columns, n_out, "cpu")
    assert error == pytest.approx(1 / np.sqrt(10), abs=0.02)  # sd 2 of sqrt(2^2 + 6^2)
    # a normal variable's mean |deviation| is 0.798 sd, and its IQR 1.349 sd
    loss = pc.pretraining_loss(constant, scaler, x, columns, n_out, "cpu")
    assert loss == pytest.approx(0.798 / 1.349, abs=0.01)


def test_a_second_run_can_use_the_arrays_of_the_first(world, tmp_path):
    tmp, *_ = world
    first, second = tmp_path / "a", tmp_path / "b"
    pc.main([*_args(tmp, first), "--stages", "prepare"])
    args = [*_args(tmp, second), "--prepared", str(first / "data")]
    args[args.index("--table") + 1] = "not read"
    pc.main([*args, "--arms", "trees,random", "--seeds", "0"])
    assert [p.name for p in (second / "data").iterdir()] == ["scaler.npz"]
    r = json.loads((second / "metrics.json").read_text())
    assert set(r["runs"]) == {"trees", "random"} and r["verdict"] == "incomplete"
    assert set(r["scaler"]["names"]) == {"pretraining", "table"}
    assert np.isfinite([r["scaler"]["loss"], r["scaler"]["xp_error"]]).all()


def test_units_mismatch_between_table_and_sidecar_stops_the_run(world, tmp_path):
    tmp, *_ = world
    bad = tmp_path / "sidecar.h5"
    bad.write_bytes((tmp / "sidecar.h5").read_bytes())
    with h5py.File(bad, "a") as h:
        h["rp_coefficient_errors"][...] = 3 * h["rp_coefficient_errors"][...]
    args = _args(tmp, tmp_path / "out")
    args[args.index("--sidecar") + 1] = str(bad)
    with pytest.raises(ValueError, match="rp: table errors"):
        pc.main([*args, "--stages", "prepare"])


def test_gain_and_verdict():
    rng = np.random.default_rng(0)
    base = rng.normal(0, 0.2, (3, 4000))
    r = pc.compare(0.8 * base[:, :], base, n_boot=200)
    assert r["gain"] == pytest.approx(0.2, abs=1e-6)
    assert pc.verdict([r]) == "met"
    # a bias counts against the arm that has it
    assert pc.compare(base + 0.3, base, n_boot=50)["gain"] < -0.3
    same = pc.compare(rng.normal(0, 0.2, (3, 4000)), base, n_boot=200)
    assert same["hi"] < 0.1 and pc.verdict([same]) == "not met"
    few = pc.compare(base[:, :10], base[:, :10])
    assert pc.verdict([same, few]) == "undecided"


def test_loss_ignores_missing_labels_and_widens_with_label_error():
    mean = torch.zeros(3, 1, requires_grad=True)
    log_scale = torch.zeros(3, 1)
    y = torch.tensor([[float("nan")], [2.0], [2.0]])
    e = torch.tensor([[0.1], [0.0], [5.0]])
    loss = pc.student_nll(mean, log_scale, y, e)
    loss.sum().backward()
    assert loss[0] == 0 and mean.grad[0] == 0
    assert abs(mean.grad[1]) > abs(mean.grad[2]) > 0
