"""``scripts/abundance_signal.py`` on made-up surveys with a known signal: the spectrum
carries part of [Mg/Fe], while [C/Fe] only follows Teff, log g and [Fe/H]."""

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import yaml

SCRIPTS = Path(__file__).parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
spec = importlib.util.spec_from_file_location(
    "abundance_signal", SCRIPTS / "abundance_signal.py"
)
sig = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sig)
sig.BOOT = 60  # intervals here only need the right order of size

XP = [f"{b}_{i}" for b in ("bp", "rp") for i in range(1, 56)]
COLS = ["W1", "G", "BP", "RP", *XP, "PARALLAX", "EBV", "J"]
N = 24_000


def _stars(rng, n, faint=False):
    """Inputs, errors and truth. One XP coefficient holds the [Mg/Fe] that the other
    quantities do not give, with noise that grows with G."""
    y = dict(teff=rng.uniform(4000, 6500, n), logg=rng.uniform(1, 4.8, n),
             fe_h=rng.uniform(-2.2, 0.3, n))  # fmt: skip
    own = rng.normal(0, 0.10, n)
    y["mg_fe"] = 0.1 - 0.1 * y["fe_h"] + own
    y["c_fe"] = 0.05 * (y["logg"] - 3) + rng.normal(0, 0.06, n)
    g = rng.uniform(15.5, 17.6, n) if faint else rng.uniform(11, 14, n)
    colour = 1 - (y["teff"] - 5200) / 2500
    sd = np.where(g < 15, 0.02, 0.3)
    xp = rng.normal(0, 1, (n, 110)) * sd[:, None]
    xp[:, 3] += (y["teff"] - 5200) / 800
    xp[:, 7] += 5 * own
    x = np.column_stack([g - 1, g, g + 0.4 * colour, g - 0.6 * colour, xp,
                         rng.uniform(0.2, 3, n), rng.uniform(0, 0.1, n), g])  # fmt: skip
    e = np.full_like(x, 0.02)
    e[:, 4:114] = sd[:, None]
    return x.astype("f4"), e.astype("f4"), y


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("signal")
    rng = np.random.default_rng(0)
    data, release = tmp / "data", tmp / "release"
    data.mkdir()
    x, e, y = _stars(rng, N)
    sid = rng.permutation(N) + 4_000_000_000_000_000_001
    role = rng.choice([sig.TRAIN, sig.CHOOSE, sig.SCORE], N, p=[0.5, 0.25, 0.25])
    np.save(data / "x.npy", x)
    np.save(data / "e.npy", e)
    np.savez(data / "stars.npz", source_id=sid, role=role)
    dx, de, _ = _stars(rng, 2000, faint=True)
    chol = np.tile(0.3 * np.eye(55, dtype="f4"), (2000, 1, 1))
    np.savez(data / "donors.npz", x=dx, e=de, bp=chol, rp=chol)
    (tmp / "cfg.yaml").write_text(yaml.safe_dump(dict(data=dict(feature_cols=COLS))))

    registry = []
    for name, s in sig.SURVEYS.items():
        up = str.upper if name.startswith("apogee") else str.lower
        t = {s[p]: y[p] + rng.normal(0, 1e-3, N) for p in sig.PARAMETERS}
        t |= {s["id"]: pd.array(sid, dtype="Int64"), s["snr"]: rng.uniform(60, 200, N)}
        t |= {c: np.zeros(N, "i8") for c in s["zero"]}
        for q, label in sig.TARGETS.items():
            v, err, flag = up(q), up("e_" + q), up("flag_" + q)
            t |= {v: y[q] + rng.normal(0, 0.02, N), err: np.full(N, 0.02)}
            t[flag] = np.zeros(N, "i8")
            for variant in ("calibrated", "uncalibrated"):
                registry.append(
                    dict(catalogue_id=name, quantity=label, variant=variant, index=None,
                         column=v if variant == "calibrated" else "wrong", err=err,
                         flag=flag, faithful_table="catalogues/" + name)
                )  # fmt: skip
        t = pd.DataFrame(t)
        t.loc[:49, s["snr"]] = 5.0  # noisy
        t.loc[50:99, s["zero"][0]] = 1 << 23  # advised against
        t.loc[100:149, up("flag_mg_fe")] = 1
        t.loc[150:199, s["id"]] = pd.NA
        t.loc[200:249, up("mg_fe")] = 90.0  # not a value
        extra = t.iloc[300:310].assign(**{s["snr"]: 40.0, up("mg_fe"): 3.0})
        t = pd.concat([t, extra])  # a noisier second spectrum of ten stars
        for i in range(2):
            f = release / f"catalogues/{name}/dataset/Norder=0/Dir=0/Npix={i}.parquet"
            f.parent.mkdir(parents=True, exist_ok=True)
            pq.write_table(pa.Table.from_pandas(t.iloc[i::2], preserve_index=False), f)
    pd.DataFrame(registry).to_parquet(release / "catalogue_abundances.parquet")
    sig.main(["--prepared", str(data), "--release", str(release), "--config",
              str(tmp / "cfg.yaml"), "--out", str(tmp / "out"), "--trees", "80"])  # fmt: skip
    return tmp, sid, y, json.loads((tmp / "out/metrics.json").read_text())


def test_reads_good_stars_once_and_exact_ids(run):
    tmp, sid, y, _ = run
    for name in sig.SURVEYS:
        s = sig.read_survey(tmp / "release", name, 2)
        assert len(s["source_id"]) == N - 150  # noisy, advised against, no id
        assert np.isfinite(s["mg_fe"]).sum() == N - 250  # flagged, not a value
        at = {k: i for i, k in enumerate(sid)}
        i = np.array([at[k] for k in s["source_id"]])
        ok = np.isfinite(s["mg_fe"])
        assert np.abs(s["mg_fe"] - y["mg_fe"][i])[ok].max() < 0.2  # best spectrum kept


def test_finds_the_signal_and_only_that(run):
    *_, r = run
    for name in sig.SURVEYS:
        mg = r["scores"][f"{name}|mg_fe|as observed"]["groups"][0]
        c = r["scores"][f"{name}|c_fe|as observed"]["groups"][0]
        assert mg["group"] == c["group"] == "all"
        assert mg["passes"] and mg["gain_spectrum"]["gain"] > 0.6
        assert mg["bits_spectrum"]["mean"] > 1.2
        assert not c["passes"] and abs(c["gain_spectrum"]["gain"]) < 0.05
        assert c["bits_spectrum"]["mean"] < 0.03
        assert abs(mg["gain_photometry"]["gain"]) < 0.05


def test_claimed_bits_are_real_and_fall_for_faint_stars(run):
    *_, r = run
    for name in sig.SURVEYS:
        bright = r["scores"][f"{name}|mg_fe|as observed"]
        faint = r["scores"][f"{name}|mg_fe|made fainter"]
        assert faint["claimed"]
        for c in bright["claimed"] + faint["claimed"]:
            assert abs(c["claimed"] - c["real"]["mean"]) < 0.25
        assert (
            faint["groups"][0]["claimed_spectrum"]
            < bright["groups"][0]["claimed_spectrum"] - 0.3
        )


def test_the_other_survey_confirms_only_the_real_signal(run):
    tmp, *_, r = run
    assert len(r["carry_over"]) == 8
    for c in r["carry_over"]:
        if c["target"] == "mg_fe":
            assert 0.8 < c["slope"] < 1.2 and c["slope_lo"] > 0
        else:
            assert abs(c["rank"]) < 0.15
    text = (tmp / "out/report.md").read_text()
    assert "| Claimed bits | Real bits | Stars |" in text
