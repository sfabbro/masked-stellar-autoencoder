"""training/label_corrections.py on made-up catalogues whose corrections are known."""

import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from masked_stellar_autoencoder.data import msa_split as M
from masked_stellar_autoencoder.training import label_corrections as L

SCALE = {"teff": ["irfm"], "logg": ["seismic"], "fe_h": ["high_res"]}


def beta(**terms):
    """A coefficient vector: ``c`` is the offset, the others are named as in TERMS."""
    out = np.zeros(L.P)
    for name, value in terms.items():
        out[L.TERMS.index({"c": "1"}.get(name, name))] = value
    return out


A = {
    "teff": beta(c=0.08, t=-0.05, m=0.03),
    "logg": beta(c=-0.05, t=0.06, g=0.04),
    "fe_h": beta(c=0.04, t=0.05, m=-0.08, g=0.03),
}
B = {"teff": beta(c=-0.03, t=0.04), "logg": beta(c=0.1), "fe_h": beta(c=-0.1, m=0.05)}


def sky(n, seed=0):
    """Dwarfs and giants along a main sequence and a giant branch."""
    rng = np.random.default_rng(seed)
    giant = rng.random(n) < 0.4
    logg = np.where(giant, rng.uniform(0.8, 3.4, n), rng.normal(4.3, 0.2, n))
    branch = 4000 + 350 * logg + rng.normal(0, 120, n)
    teff = np.where(giant, branch, rng.uniform(4300, 6900, n))
    poor = rng.random(n) < 0.15
    fe_h = np.where(poor, rng.uniform(-3, -1, n), rng.normal(-0.2, 0.3, n))
    return pd.DataFrame({"teff": teff, "logg": logg, "fe_h": fe_h}), rng


def observe(rng, stars, name, share, err, terms=None, labels=L.LABELS, inflate=1.0,
            group=None, keep=None):  # fmt: skip
    """Rows of a catalogue that sees ``share`` of the stars, with errors
    ``inflate`` times the quoted ones."""
    seen = rng.random(len(stars)) < share
    if keep is not None:
        seen &= keep(stars).to_numpy()
    star = np.flatnonzero(seen)
    x = stars[list(L.LABELS)].to_numpy()[star]
    phi = L.basis(L.scaled(x))
    parts = []
    for i, label in enumerate(L.LABELS):
        if label not in labels:
            continue
        shift = phi @ (terms or {}).get(label, np.zeros(L.P)) * L.UNIT[i]
        noise = rng.normal(0, inflate * err[i], len(star))
        parts.append(
            pd.DataFrame({
                "star": star, "catalogue_id": name, "label": label,
                "value": x[:, i] + shift + noise, "value_err": err[i], "snr": 50.0,
                "dependency_group": group or name, "independence_key": None,
            })
        )  # fmt: skip
    return pd.concat(parts)


def references(rng, stars, share=0.2, **more):
    return [
        observe(rng, stars, "irfm", share, (60, 0, 0), labels=("teff",), **more),
        observe(rng, stars, "seismic", share, (0, 0.03, 0), labels=("logg",), **more),
        observe(rng, stars, "high_res", share, (0, 0, 0.06), labels=("fe_h",), **more),
    ]


def surveys(rng, stars, **more):
    return [
        observe(rng, stars, "a", 0.6, (100, 0.15, 0.1), A, **more),
        observe(rng, stars, "b", 0.6, (80, 0.1, 0.08), B, inflate=2, **more),
    ]


def data(parts, **options):
    rows = L.one_per_star(pd.concat(parts))
    return L.build(L.one_per_observation(rows, SCALE), **options)


def unit(f, catalogue, label):
    u = f.units
    return int(np.flatnonzero((u.catalogue_id == catalogue) & (u.label == label))[0])


def wrong_by(f, catalogue, label, terms, stars):
    """Error of a fitted correction at the given stars, and its quoted error, in
    scaled units."""
    i = unit(f, catalogue, label)
    x = stars[list(L.LABELS)].to_numpy()
    size = L.UNIT[L.LABELS.index(label)]
    got, sd = f.correction(i, *x.T)
    row = f.units.iloc[i]
    lo = row[[f"{x}_lo" for x in L.LABELS]].to_numpy(float)
    hi = row[[f"{x}_hi" for x in L.LABELS]].to_numpy(float)
    true = L.basis(L.scaled(np.clip(x, lo, hi))) @ terms[label]
    return got / size - true, sd / size


@pytest.fixture(scope="module")
def world():
    stars, rng = sky(12_000)
    parts = references(rng, stars) + surveys(rng, stars)
    d = data(parts)
    return stars, parts, d, L.fit(d, SCALE)


def test_known_corrections_and_noise_come_back(world, tmp_path):
    stars, _, _, f = world
    for name, terms in (("a", A), ("b", B)):
        for label in L.LABELS:
            off, sd = wrong_by(f, name, label, terms, stars[:500])
            assert np.sqrt(np.mean(off**2)) < 0.02  # 20 K, 0.02 dex
            assert np.sqrt(np.mean((off / sd) ** 2)) < 2.5
            row = f.units.iloc[unit(f, name, label)]
            size = L.UNIT[L.LABELS.index(label)]
            quoted = {"a": (100, 0.15, 0.1), "b": (80, 0.1, 0.08)}[name]
            quoted = quoted[L.LABELS.index(label)]
            total = np.hypot(row.error_scale * quoted, row.error_floor)
            assert total / quoted == pytest.approx({"a": 1, "b": 2}[name], rel=0.08), (
                size
            )
    assert f.converged and len(f.history) < 40
    fixed = f.units.status == "scale"
    assert fixed.sum() == 3 and not f.beta[fixed].any()

    L.save(f, tmp_path)
    g = L.load(tmp_path)
    at = (unit(f, "a", "fe_h"), 4800.0, 2.5, -0.7)
    np.testing.assert_allclose(g.correction(*at), f.correction(*at), rtol=1e-12)


def test_star_errors_do_not_leak_into_slopes():
    """A catalogue without any correction, on a narrow giant branch: regressing it on
    the noisy reference gives a slope, the joint fit must not."""
    stars, rng = sky(12_000, seed=3)
    keep = lambda s: s.logg < 3.5  # noqa: E731
    parts = references(rng, stars, 0.6, keep=keep) + [
        observe(rng, stars, "a", 0.9, (100, 0.15, 0.1), keep=keep),
        observe(rng, stars, "b", 0.9, (100, 0.15, 0.1), keep=keep),
    ]
    f = L.fit(data(parts), SCALE)
    wide = pd.concat(parts).query("label == 'teff'")
    wide = wide.pivot(index="star", columns="catalogue_id", values="value").dropna()
    expected = 4000 + 350 * stars.logg[wide.index]
    slope = np.polyfit(wide.irfm - expected, wide.a - wide.irfm, 1)[0]
    assert slope < -0.15
    x = stars[(stars.logg < 3.5) & (stars.fe_h > -1)][:500]
    warm = x.assign(teff=x.teff + 100)
    got = [f.correction(unit(f, "a", "teff"), *v[list(L.LABELS)].to_numpy().T)[0] for v in (x, warm)]  # fmt: skip
    assert abs(np.median(got[1] - got[0]) / 100) < 0.05


def test_held_out_stars_have_the_predicted_scatter(world):
    _, _, _, f = world
    stars, rng = sky(8_000, seed=9)
    d = data(references(rng, stars) + surveys(rng, stars), units=f.units[["catalogue_id", "label"]])  # fmt: skip
    table = L.summary(L.residuals(d, f), f.units)
    whole = table[table.regime == "all"]
    assert len(whole) == len(f.units)
    np.testing.assert_allclose(whole.width, 1, atol=0.1)
    a = whole[(whole.catalogue_id == "a") & (whole.label == "fe_h")].iloc[0]
    assert abs(a.after) < 4 * a.error < 0.02 < abs(a.before)


def test_leaving_a_catalogue_out_predicts_its_correction(world):
    _, _, d, f = world
    out = L.leave_one_out(d, SCALE, "b", f)
    assert set(out.label) == set(L.LABELS)
    size = L.UNIT[[L.LABELS.index(x) for x in out.label]]
    assert (np.abs(out["shift"]) / size < 0.02).all()


def test_status_follows_the_shared_stars():
    stars, rng = sky(12_000, seed=1)
    dwarf = lambda s: s.logg > 3.8  # noqa: E731
    poor = lambda s: s.fe_h < -1.3  # noqa: E731
    parts = references(rng, stars) + surveys(rng, stars)
    f = L.fit(data(parts), SCALE)
    more = parts + [
        observe(rng, stars, "dwarfs", 0.5, (80, 0.1, 0.1), A, keep=dwarf),
        # metal-poor stars only, and never in common with the [Fe/H] scale
        observe(rng, stars, "poor", 0.5, (80, 0.1, 0.1), {"fe_h": beta(c=0.5)},
                keep=poor),
    ]  # fmt: skip
    has_scale = set(more[2].star)
    more[-1] = more[-1][~more[-1].star.isin(has_scale)]
    lonely, _ = sky(500, seed=2)
    lonely = observe(rng, lonely, "lonely", 1, (80, 0.1, 0.1), {"fe_h": beta(c=0.5)})
    twin = lonely.assign(catalogue_id="lonely_too", dependency_group="lonely_too")
    more += [t.assign(star=t.star + len(stars)) for t in (lonely, twin)]
    g = L.fit(data(more), SCALE)
    u = g.units.set_index(["catalogue_id", "label"])
    # nothing is claimed about the giants of a list of dwarfs
    i = unit(g, "dwarfs", "logg")
    assert g.sd()[i][L.TERMS.index("g")] > 0.5 * L.PRIOR_SD[2]
    assert g.units.logg_lo[i] > 3.5
    off, _ = wrong_by(g, "dwarfs", "logg", A, stars[dwarf(stars)][:500])
    assert np.sqrt(np.mean(off**2)) < 0.02
    assert u.status["poor", "fe_h"] == "held"
    assert (u.status[["lonely", "lonely_too"]] == "unlinked").all()
    # neither moves the others
    off, _ = wrong_by(g, "a", "fe_h", A, stars[:500])
    before, _ = wrong_by(f, "a", "fe_h", A, stars[:500])
    assert np.sqrt(np.mean(off**2)) < np.sqrt(np.mean(before**2)) + 0.005


def test_cluster_pairs_repair_a_trend_that_every_survey_shares():
    """Both surveys read cool dwarfs too metal-poor in the same way, and the
    [Fe/H] scale has no cool dwarfs. Only pairs of a cool and a warm star tell."""
    stars, rng = sky(16_000, seed=4)
    stars = stars[stars.logg > 3.6].reset_index(drop=True)
    stars = stars[: len(stars) // 2 * 2]
    group = np.repeat(np.arange(len(stars) // 2), 2)
    stars.loc[1::2, "fe_h"] = stars.fe_h[::2].to_numpy()
    bias = {"fe_h": beta(t=0.12, tt=-0.1)}
    warm = lambda s: s.teff > 5600  # noqa: E731
    parts = references(rng, stars, 0.4)
    parts[2] = observe(rng, stars, "high_res", 0.4, (0, 0, 0.06), labels=("fe_h",), keep=warm)  # fmt: skip
    parts += [
        observe(rng, stars, "a", 0.8, (100, 0.15, 0.1), bias),
        observe(rng, stars, "b", 0.8, (80, 0.1, 0.08), bias),
    ]
    cool = stars[(stars.teff > 4400) & (stars.teff < 4900)][:400]
    alone = L.fit(data(parts), SCALE)
    paired = L.fit(data(parts, group=lambda star: group[star]), SCALE)
    off, sd = zip(*(wrong_by(f, "a", "fe_h", bias, cool) for f in (alone, paired)))
    off, sd = np.median(np.abs(off), 1), np.median(sd, 1)
    assert sd[0] > 0.03 and sd[1] < 0.01  # without pairs the fit knows it is blind
    assert off[0] < 3 * sd[0] and off[1] < 3 * sd[1]


def test_same_spectra_and_copied_values_count_once():
    stars, rng = sky(300, seed=5)
    ref = references(rng, stars, 1.0)
    one = observe(rng, stars, "one", 1, (80, 0.1, 0.1), group="spectra")
    two = one.assign(catalogue_id="two", value=one.value + 0.05)
    copied = one.assign(catalogue_id="copy", dependency_group="copy")
    keyed = ref[2].assign(catalogue_id="reuse", dependency_group="reuse")
    ref[2]["independence_key"] = [f"spectrum:{i}" for i in ref[2].star]
    keyed["independence_key"] = ref[2]["independence_key"]
    rows = L.one_per_star(pd.concat([*ref, one, two, copied, keyed]))
    out = L.one_per_observation(rows, SCALE, compilations=["copy"])
    votes = out.groupby(["star", "label"]).size()
    assert (votes == 2).all()  # the reference and one analysis of ``spectra``
    counts = out.catalogue_id.value_counts()
    assert "copy" not in counts and "reuse" not in counts
    assert counts["high_res"] == len(stars)  # the scale is drawn before a re-use
    assert counts["one"] > 300 and counts["two"] > 300  # drawn at random


def test_m_h_stands_in_only_without_fe_h():
    row = {"star": 1, "value": -0.5, "value_err": 0.1, "snr": 10.0}
    rows = pd.DataFrame([
        {**row, "catalogue_id": "both", "label": "fe_h"},
        {**row, "catalogue_id": "both", "label": "m_h", "value": -0.4},
        {**row, "catalogue_id": "only_m_h", "label": "m_h", "value": -0.3},
        {**row, "catalogue_id": "both", "label": "fe_h", "value": -0.6, "value_err": 0.05},
    ])  # fmt: skip
    out = L.one_per_star(rows).set_index("catalogue_id")
    assert out.label.eq("fe_h").all()
    assert out.value["both"] == -0.6 and out.value["only_m_h"] == -0.3


def test_values_below_a_grid_floor_are_judged_by_the_other_catalogues():
    stars, rng = sky(3_000, seed=6)
    survey = observe(rng, stars, "a", 0.6, (100, 0.15, 0.1))
    d = data(
        [*references(rng, stars, 0.8), survey], valid={("a", "fe_h"): (-2.0, None)}
    )
    a = np.flatnonzero((d.units.catalogue_id == "a") & (d.units.label == "fe_h"))[0]
    own = d.unit == a
    true = stars.fe_h.to_numpy()[d.star[own]]
    assert true.min() < -1.9 and np.mean(true < -2.3) < 0.002
    low = d.y[own] + L.CENTRE[2] < -2.0  # its own low values do not decide
    assert low.any()


def test_thinning_keeps_the_rare_catalogue():
    stars, rng = sky(12_000, seed=7)
    rare = observe(rng, stars, "rare", 0.02, (80, 0.1, 0.1))
    rows = L.one_per_star(pd.concat([*references(rng, stars), *surveys(rng, stars), rare]))  # fmt: skip
    rows = L.one_per_observation(rows, SCALE)
    out = L.thin(rows, enough=1_000)

    def shared(t, name):
        t = t[t.groupby(["star", "label"]).star.transform("size") > 1]
        return t[t.catalogue_id == name].star.nunique()

    assert shared(out, "rare") == shared(rows, "rare") > 100
    assert 1_000 <= shared(out, "a") < 4_000 < shared(rows, "a")


# --------------------------------------------------------------------------- #
# scripts/fit_label_corrections.py on a small release
# --------------------------------------------------------------------------- #
FIRST = 4_000_000_000_000_000_000  # Gaia DR4 id of star 0; ids beyond 2^53
DR3 = 1_000_000_000_000


def write_release(root, parts):
    """The rows of ``observe`` as a sensus release; returns the lock's sha256."""
    files, contract = {}, []
    for part in parts:
        name = part.catalogue_id.iloc[0]
        wide = part.pivot(index="star", columns="label", values=["value", "value_err"])
        out = {
            "measurement_id": np.arange(len(wide)),
            "gaia_dr4_source_id": FIRST + wide.index.to_numpy(np.int64),
            "dependency_group": part.dependency_group.iloc[0],
            "snr": 50.0,
        }
        for label in part.label.unique():
            out[label] = wide["value", label].to_numpy()
            out[f"{label}_err"] = wide["value_err", label].to_numpy()
            out[f"{label}_q"] = 0
            contract.append((name, label, name != "irfm"))  # photometric: not trainable
        files[f"labels/{name}/dataset/Norder=0/Dir=0/Npix=0.parquet"] = pd.DataFrame(
            out
        )
    names = [p.catalogue_id.iloc[0] for p in parts]
    files["catalogues.parquet"] = pd.DataFrame(
        {"catalogue_id": names, "role": "survey", "has_labels": True}
    )
    files["catalogue_labels.parquet"] = pd.DataFrame(
        contract, columns=["catalogue_id", "l1_column", "msa_trainable"]
    )
    star = np.unique(np.concatenate([p.star.to_numpy() for p in parts]))
    files["dr3_relation.parquet"] = pd.DataFrame(
        {"source_id": FIRST + star, "dr3_source_id": DR3 + star, "probable_match": True}
    )
    lock = {"files": {}}
    for name, table in files.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        table.to_parquet(root / name, index=False)
        sha = hashlib.sha256((root / name).read_bytes()).hexdigest()
        lock["files"][name] = {"sha256": sha}
    (root / "lock.json").write_text(json.dumps(lock))
    return hashlib.sha256((root / "lock.json").read_bytes()).hexdigest()


def test_script_fits_a_release_on_fit_stars_only(tmp_path):
    path = Path(__file__).parents[1] / "scripts/fit_label_corrections.py"
    spec = importlib.util.spec_from_file_location("fit_label_corrections", path)
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)

    stars, rng = sky(16_000, seed=8)
    pairs = np.arange(400)  # stars 0-399 with 400-799: co-natal
    stars.loc[400:799, "fe_h"] = stars.fe_h[:400].to_numpy()
    parts = references(rng, stars, 0.3) + surveys(rng, stars)
    parts.append(parts[-1].assign(catalogue_id="b_again", dependency_group="b2"))
    parts.append(parts[-1].assign(catalogue_id="left", dependency_group="left"))
    role = M.hash_partition(DR3 + np.arange(len(stars)))
    role[400:800] = role[:400]
    for part in parts:  # what a leak from outside FIT and DEV would do
        part.loc[role[part.star] > M.DEV, "value"] += 3
    sha = write_release(tmp_path / "releases" / "20260101", parts)
    freeze = tmp_path / "split"
    freeze.mkdir()
    pd.DataFrame({
        "source_id": DR3 + np.arange(800), "partition": role[:800],
        "group_id": np.tile(pairs, 2), "input_class": 0, "reserved_reason": "",
    }).to_parquet(freeze / "overrides.parquet")  # fmt: skip
    config = dict(
        release=dict(tag="20260101", lock_sha256=sha), scale=SCALE, compilations=[],
        exclude=["left"], same_data=[["b", "b2"]], valid={"a": {"fe_h": [-2.5, None]}},
        cuts={"a": {"teff": [None, 6500]}}, enough=100_000, leave_out=["a", "left"],
    )  # fmt: skip
    (tmp_path / "config.yaml").write_text(yaml.safe_dump(config))
    out = tmp_path / "out"
    code = script.main([
        "--config", str(tmp_path / "config.yaml"), "--out", str(out),
        "--releases", str(tmp_path / "releases"), "--split-dir", str(freeze),
    ])  # fmt: skip

    assert code == 0
    f = L.load(out)
    assert set(f.units.catalogue_id) == {"a", "b", "b_again", "irfm", "seismic", "high_res"}  # fmt: skip
    kept = stars[(stars.teff < 6300) & (stars.fe_h > -2.3)][:500]
    for name, terms in (("a", A), ("b", B), ("b_again", B)):
        off, sd = wrong_by(f, name, "fe_h", terms, kept)
        assert np.sqrt(np.mean(off**2)) < 0.03, name
    # the two analyses of one spectrum are never compared with each other
    n = f.units.set_index(["catalogue_id", "label"]).n_shared
    assert n["b", "fe_h"] + n["b_again", "fe_h"] < 1.1 * (role[parts[4].star.unique()] == M.FIT).sum()  # fmt: skip
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["stars"]["fit"] <= (role == M.FIT).sum()
    assert manifest["stars"]["dev"] <= (role == M.DEV).sum()
    dev = pd.read_csv(out / "dev.csv").query("regime == 'all'")
    assert np.allclose(dev.width, 1, atol=0.25)
    assert set(pd.read_csv(out / "leave_one_out.csv").catalogue_id) == {"a"}
    assert "Reach of the scale" in (out / "report.md").read_text()
