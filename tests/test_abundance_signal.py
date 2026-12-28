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
N = 12_000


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
    x[:2400, COLS.index("W1")] = np.nan  # no star of the third survey has it
    np.save(data / "x.npy", x)
    np.save(data / "e.npy", e)
    np.savez(data / "stars.npz", source_id=sid)
    dx, de, _ = _stars(rng, 2000, faint=True)
    chol = np.tile(0.3 * np.eye(55, dtype="f4"), (2000, 1, 1))
    np.savez(data / "donors.npz", x=dx, e=de, bp=chol, rp=chol)
    (tmp / "cfg.yaml").write_text(yaml.safe_dump(dict(data=dict(feature_cols=COLS))))
    # the first 400 stars are pairs
    pd.DataFrame(dict(source_id=sid[:400], partition=0, group_id=np.arange(400) // 2,
                      input_class=0, reserved_reason="")
                 ).to_parquet(tmp / "overrides.parquet")  # fmt: skip

    registry = []
    for name, s in sig.SURVEYS.items():
        n = 2400 if name == "pigs_aat" else N
        t = {s[p]: y[p][:n] + rng.normal(0, 1e-3, n) for p in sig.PARAMETERS}
        t |= {s["id"]: pd.array(sid[:n], dtype="Int64")}
        t |= {s["snr"]: rng.uniform(60, 200, n)}
        t |= {c: np.full(n, "True" if v == "true" else v) for c, v in s["good"].items()}
        t |= {c: np.zeros(n, "i8") for c in s["bad_bits"]}
        for q in s["targets"]:
            v, err, flag = "v_" + q, "e_" + q, "f_" + q
            t |= {v: y[q][:n] + rng.normal(0, 0.02, n), err: np.full(n, 0.02)}
            t[flag] = np.zeros(n, "i8")
            for variant in ("calibrated", "uncalibrated"):
                registry.append(
                    dict(catalogue_id=name, quantity=sig.TARGETS[q], variant=variant,
                         index=None, column=v if variant == "calibrated" else "wrong",
                         err=err, flag=None if name == "pigs_aat" else flag,
                         faithful_table="catalogues/" + name)
                )  # fmt: skip
        t = pd.DataFrame(t)
        q = "v_" + s["targets"][0]
        t.loc[:49, s["snr"]] = -5.0  # noisy
        t.loc[50:99, next(iter(s["good"]))] = "no" if name == "pigs_aat" else 1
        t.loc[100:149, "f_" + s["targets"][0]] = 1
        t.loc[150:199, s["id"]] = pd.NA
        t.loc[200:249, q] = 90.0  # not a value
        for c, v in s["bad_bits"].items():
            t.loc[250:299, c] = v | 1
            t.loc[300:349, c] = 1  # a harmless bit
        extra = t.iloc[400:410].assign(**{s["snr"]: 55.0, q: 3.0})
        t = pd.concat([t, extra])  # a noisier second spectrum of ten stars
        for i in range(2):
            f = release / f"catalogues/{name}/dataset/Norder=0/Dir=0/Npix={i}.parquet"
            f.parent.mkdir(parents=True, exist_ok=True)
            pq.write_table(pa.Table.from_pandas(t.iloc[i::2], preserve_index=False), f)
    pd.DataFrame(registry).to_parquet(release / "catalogue_abundances.parquet")
    sig.main(["--prepared", str(data), "--release", str(release), "--config",
              str(tmp / "cfg.yaml"), "--out", str(tmp / "out"), "--freeze", str(tmp),
              "--trees", "80", "--steps", "150"])  # fmt: skip
    return tmp, sid, y, json.loads((tmp / "out/metrics.json").read_text())


def test_reads_good_stars_once_and_exact_ids(run):
    tmp, sid, y, _ = run
    at = {k: i for i, k in enumerate(sid)}
    left_out = dict(apogee_dr17=(200, 300), galah_dr4=(150, 250), pigs_aat=(150, 200))
    for name, (rows, values) in left_out.items():
        s, q = (
            sig.read_survey(tmp / "release", name, 2),
            sig.SURVEYS[name]["targets"][0],
        )
        n = 2400 if name == "pigs_aat" else N
        assert len(s["source_id"]) == n - rows
        ok = np.isfinite(s[q])
        assert ok.sum() == n - values
        i = np.array([at[k] for k in s["source_id"]])
        assert np.abs(s[q] - y[q][i])[ok].max() < 0.2  # best spectrum kept


def test_every_star_is_scored_by_models_that_never_saw_it(run):
    tmp, sid, *_ = run
    split = sig.MsaSplit.from_freeze(tmp)
    fold = sig.fold_of(sid, split, 10)
    assert (fold[:400:2] == fold[1:400:2]).all()  # pairs stay together
    assert np.abs(np.bincount(fold) / N - 0.1).max() < 0.01
    with np.load(tmp / "out/preds/network_apogee_dr17_mg_fe_as_observed.npz") as z:
        assert set(z["source_id"]) <= set(sid[fold == 0])
        assert np.isfinite(z["spectrum"]).all()
    with np.load(tmp / "out/preds/trees_pigs_aat_c_fe_as_observed.npz") as z:
        assert len(z["spectrum"]) == 2400 - 150 and np.isfinite(z["spectrum"]).all()


@pytest.mark.parametrize("learner", sig.LEARNERS)
def test_finds_the_signal_and_only_that(run, learner):
    *_, r = run
    for name in ("apogee_dr17", "galah_dr4"):
        mg = r["scores"][f"{learner}|{name}|mg_fe|as observed"]["groups"][0]
        c = r["scores"][f"{learner}|{name}|c_fe|as observed"]["groups"][0]
        assert mg["group"] == c["group"] == "all"
        assert mg["passes"] and mg["gain_spectrum"]["gain"] > 0.6
        assert mg["bits_spectrum"]["mean"] > 1.2
        assert not c["passes"] and abs(c["gain_spectrum"]["gain"]) < 0.08
        assert c["bits_spectrum"]["mean"] < 0.03
        assert abs(mg["gain_photometry"]["gain"]) < 0.08


@pytest.mark.parametrize("learner", sig.LEARNERS)
def test_claimed_bits_are_real_and_fall_for_faint_stars(run, learner):
    *_, r = run
    for name in ("apogee_dr17", "galah_dr4"):
        bright, faint = (r["scores"][f"{learner}|{name}|mg_fe|{k}"] for k in sig.LIGHTS)
        assert faint["claimed"]
        for c in bright["claimed"] + faint["claimed"]:
            # the trees learn their widths from 1,200 stars alone
            rough = 0.45 if learner == "trees" else 0.3
            assert abs(c["claimed"] - c["real"]["mean"]) < rough
        claimed = [k["groups"][0]["claimed_spectrum"] for k in (faint, bright)]
        assert claimed[0] < claimed[1] - 0.3


def test_the_other_survey_confirms_only_the_real_signal(run):
    tmp, *_, r = run
    for c in r["carry_over"]:
        if "slope" not in c:
            assert c["stars"] < sig.MIN_STARS
        elif c["target"] == "mg_fe":
            assert 0.8 < c["slope"] < 1.2 and c["slope_lo"] > 0
        else:
            assert abs(c["rank"]) < 0.2
    # two surveys with both quantities; the third with carbon, both ways
    assert len(r["carry_over"]) == 2 * 2 * (2 * 2 + 4)
    text = (tmp / "out/report.md").read_text()
    assert "| Claimed bits | Real bits | Stars |" in text


def test_claimed_bits_are_the_expected_real_bits():
    """Drawn labels: also for a star that its data move far and leave uncertain."""
    rng = np.random.default_rng(0)
    for value, width in ((0.0, 0.05), (0.02, 0.1), (1.0, 0.2)):
        y = rng.laplace(value, width, 400_000)
        real = sig.bits(y - value, width, y, 0.1).mean()
        assert sig.divergence(value, width, 0.0, 0.1) == pytest.approx(real, abs=0.02)
    assert sig.divergence(0.3, 0.1, 0.3, 0.1) == pytest.approx(0)


def test_colours_carry_no_brightness(run):
    """Magnitudes enter as colours, so a star moved away keeps them."""
    x = np.random.default_rng(1).normal(size=(5, len(COLS))).astype("f4")
    y = x.copy()
    y[:, :4] += 2
    y[:, COLS.index("J")] = 9  # another star's value: never used
    a, b = (sig.features(np.zeros((5, 3), "f4"), k, COLS, "spectrum") for k in (x, y))
    changed = np.flatnonzero(np.abs(a - b).max(0) > 1e-5)
    assert changed.tolist() == [3]  # G itself
