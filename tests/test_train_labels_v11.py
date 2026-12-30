"""``scripts/train_labels_v11.py`` from a small made-up release to its report: two
surveys off the common scale, three small reference catalogues, and spectra that carry
Teff, log g, [Fe/H] and [alpha/Fe] but no [C/Fe]."""

import hashlib
import json
import sys
from pathlib import Path

import healpy as hp
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import yaml

SCRIPTS = Path(__file__).parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
import train_labels_v11 as T  # noqa: E402

from masked_stellar_autoencoder.data import msa_split as M  # noqa: E402

XP = [f"bp_{i}" for i in range(1, 56)]
COLS = ["catwise_w1", "G", "BP", "RP", "ps1_g", *XP, "PARALLAX", "EBV", "pmra", "RA", "DEC"]  # fmt: skip
SHARE = dict(survey_a=0.7, survey_b=0.6, irfm=0.05, seismic=0.05, highres=0.08)
OFFSET = dict(survey_a=(120, 0.15, -0.10, 0.05, 0), survey_b=(-80, -0.1, 0.08, 0, 0.1))
ERROR = np.array([50, 0.07, 0.05, 0.03, 0.04])


def made_up(rng, n, faint=False):
    """True labels, inputs and errors."""
    giant = rng.random(n) < 0.5
    y = np.where(
        giant[:, None],
        rng.normal([4700, 2.5, -0.4, 0.1, 0], [250, 0.5, 0.35, 0.09, 0.08], (n, 5)),
        rng.normal([5700, 4.4, -0.1, 0.05, 0], [450, 0.15, 0.3, 0.05, 0.05], (n, 5)),
    )
    g = rng.uniform(15.5, 17.6, n) if faint else rng.uniform(11, 15, n)
    sd = np.where(g < 15, 0.05, 0.5)[:, None]
    xp = rng.normal(0, 1, (n, 55)) * sd
    for k, (at, unit) in enumerate(((1, 400), (2, 0.4), (3, 0.2), (4, 0.03))):
        xp[:, at] += (y[:, k] - T.L.CENTRE[k]) / unit
    colour = 1 - (y[:, 0] - 5200) / 2500
    sky = rng.uniform(0, 360, n), np.degrees(np.arcsin(rng.uniform(-1, 1, n)))
    mags = np.column_stack([g - 1, g, g + 0.4 * colour, g - 0.6 * colour, g + 0.1])
    x = np.column_stack([mags, xp, rng.uniform(0.2, 3, n), rng.uniform(0, 0.1, n),
                         rng.normal(0, 5, n), *sky])  # fmt: skip
    e = np.full_like(x, 0.02)
    e[:, 5:60] = sd
    return y, x.astype("f4"), e.astype("f4"), np.array(sky)


def write_release(root, dr4, dr3, y, sky, rng):
    files, abundances = {}, []
    pixel = hp.ang2pix(1 << 29, *sky, nest=True, lonlat=True)
    order = np.argsort(pixel)
    for name, share in SHARE.items():
        on = order[rng.random(len(order)) < share]
        v = y[on] + OFFSET.get(name, 0) + rng.normal(0, ERROR, (len(on), 5))
        n = len(on)
        t = dict(gaia_dr4_source_id=pa.array(dr4[on]), snr=np.full(n, 50.0), ra=sky[0][on], dec=sky[1][on])  # fmt: skip
        has = dict(irfm={"teff": 0}, seismic={"logg": 1}, highres={"fe_h": 2},
                   survey_b=dict(teff=0, logg=1, m_h=2),
                   survey_a=dict(teff=0, logg=1, fe_h=2, alpha=3))[name]  # fmt: skip
        for x, k in has.items():
            t |= {x: v[:, k], f"{x}_err": 0.3 * np.tile(ERROR[k], n)}
            t[f"{x}_q"] = np.full(n, 4 if name == "irfm" else 0, "i1")
        if name == "survey_b":  # one bad row, and one of a star not in Gaia
            t["teff_q"][0], t["logg_q"][0], t["m_h_q"][0] = 3, 3, 3
            t["gaia_dr4_source_id"] = pa.array([None if i == 1 else s for i, s in enumerate(dr4[on])], pa.int64())  # fmt: skip
        files[f"labels/{name}/dataset/Norder=0/Dir=0/Npix=0.parquet"] = pa.table(t)
        own = {"_healpix_29": pixel[on]}
        if name == "survey_b":
            own |= {"c_fe": v[:, 4], "flag_c": np.arange(n) % 10 // 9}
            abundances.append((name, "c_fe", "C", "Fe", None, "flag_c"))
        elif name == "highres":
            for x in ("Mg", "Si", "Ca", "Ti"):
                own[f"{x}H"] = v[:, 3] + v[:, 2]
                abundances.append((name, f"{x}H", x, "H", None, None))
            own["CH"] = v[:, 4] + v[:, 2]
            abundances.append((name, "CH", "C", "H", None, None))
        path = root / "faithful" / name / "dataset/Norder=0/Dir=0"
        path.mkdir(parents=True)
        pq.write_table(pa.table(own), path / "Npix=0.parquet")
    files["catalogues.parquet"] = pa.table({
        "catalogue_id": list(SHARE), "role": ["survey"] * 5, "has_labels": [True] * 5,
        "dependency_group": [f"g{i}" for i in range(5)],
    })  # fmt: skip
    pairs = [(c, x) for c in ("survey_a", "survey_b") for x in ("teff", "logg")]
    pairs += [("survey_a", "fe_h"), ("survey_a", "alpha"), ("survey_b", "m_h")]
    pairs += [("seismic", "logg"), ("highres", "fe_h")]
    files["catalogue_labels.parquet"] = pa.table({
        "catalogue_id": [c for c, _ in pairs], "label": [x for _, x in pairs],
        "l1_column": [x for _, x in pairs], "msa_trainable": [True] * len(pairs),
    })  # fmt: skip
    files["catalogue_abundances.parquet"] = pa.table({
        "catalogue_id": [a[0] for a in abundances], "table_id": [a[0] for a in abundances],
        "column": [a[1] for a in abundances], "element": [a[2] for a in abundances],
        "relative_to": [a[3] for a in abundances], "err": pa.array([a[4] for a in abundances], pa.string()),
        "flag": pa.array([a[5] for a in abundances], pa.string()),
        "limit": pa.nulls(len(abundances), pa.string()), "index": pa.nulls(len(abundances), pa.int64()),
        "faithful_table": [f"faithful/{a[0]}" for a in abundances],
    })  # fmt: skip
    files["dr3_relation.parquet"] = pa.table({
        "source_id": dr4, "dr3_source_id": dr3, "probable_match": [True] * len(dr4),
    })  # fmt: skip
    lock = {"files": {}}
    for name, table in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(table, path)
        lock["files"][name] = {"sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    (root / "lock.json").write_text(json.dumps(lock))
    return hashlib.sha256((root / "lock.json").read_bytes()).hexdigest()


def set_up(tmp, n_fit, n_dev, **train):
    """A release and its configuration in ``tmp``; returns the arguments of the script,
    and the stars' ids, labels and inputs."""
    rng = np.random.default_rng(0)
    ids = np.unique(rng.integers(1 << 50, 1 << 61, 25 * n_dev))
    part = M.hash_partition(ids)
    some = [ids[part == M.PARTITIONS.index(p)][:n] for p, n in (("FIT", n_fit), ("DEV", n_dev), ("TEST", 200))]  # fmt: skip
    dr3 = rng.permutation(np.concatenate(some))
    n = len(dr3)
    y, x, e, sky = made_up(rng, n)
    dr4 = rng.permutation(n) + 5_853_498_713_190_525_696
    pd.DataFrame(dict(source_id=[1], partition=[0], group_id=[0], input_class=[0], reserved_reason=[""])
                 ).to_parquet(tmp / "overrides.parquet")  # fmt: skip
    (tmp / "20260101").mkdir()
    sha = write_release(tmp / "20260101", dr4, dr3, y, sky, rng)
    refs = dict(teff=["irfm"], logg=["seismic"], fe_h=["highres"], alpha=["highres"], c_fe=["highres"])  # fmt: skip
    (tmp / "labels.yaml").write_text(yaml.safe_dump(dict(
        release="20260101", lock_sha256=sha, references=refs,
        alpha_columns=dict(highres=["MgH", "SiH", "CaH", "TiH"]),
        carbon_columns=dict(survey_b=dict(column="c_fe", good=0), highres=dict(column="CH")),
        solar={}, exclude=[], same_data=[],
        range=dict(teff=[3000, 12000], logg=[-0.5, 5.5], fe_h=[-6, 1], alpha=[-0.8, 1.2], c_fe=[-1.5, 4]),
        floor=dict(survey_a=-1.1), fewest=30, enough=100000, learn_from=500,
        shared=dict(steps=60, batch=1000, components=2, rounds=2),
        model=dict(d_model=32, n_latents=8, n_layers=1, n_heads=4, cross_attn_layers=[0], latent_dim=32),
        train=dict(dict(epochs=8, batch=256, lr=2e-3, warm=0.2, map_lr=1e-2, weight_decay=0.01, components=2,
                        faint=0.3, hide_xp=0.2, checks=2, held=800, score=2000), **train),
    )))  # fmt: skip
    args = ["--labels", tmp / "labels.yaml", "--out", tmp / "out", "--freeze", tmp,
            "--releases", tmp, "--workers", 2, "--device", "cpu"]  # fmt: skip
    return [str(a) for a in args], dict(dr4=dr4, dr3=dr3, y=y, x=x, e=e)


def script(monkeypatch, *args):
    monkeypatch.setattr(sys, "argv", ["x", *args])
    T.main()


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    """The stages as three jobs do them, with made-up inputs after the first."""
    tmp = tmp_path_factory.mktemp("labels")
    args, sky = set_up(tmp, 6000, 2500)
    out = tmp / "out"
    with pytest.MonkeyPatch.context() as m:
        script(m, *args, "--stages", "records")
        with np.load(out / "stars.npz") as z:
            stars = {k: z[k] for k in z.files}
        order = np.argsort(sky["dr4"])
        at = order[np.searchsorted(sky["dr4"][order], stars["source_id"])]
        np.save(out / "x.npy", sky["x"][at])
        np.save(out / "e.npy", sky["e"][at])
        _, dx, de, _ = made_up(np.random.default_rng(1), 2000, faint=True)
        chol = np.tile(0.5 * np.eye(55, dtype="f4"), (2000, 1, 1))
        np.savez(out / "donors.npz", x=dx, e=de, bp=chol)
        (out / "columns.json").write_text(json.dumps(COLS))
        script(m, *args, "--stages", "maps")
        script(m, *args, "--stages", "train,score", "--arms", "learned,none")
    return out, dict(stars, dr3=sky["dr3"][at], y=sky["y"][at])


def test_the_stars_and_their_roles(run):
    out, truth = run
    assert (np.diff(truth["source_id"]) > 0).all()
    part = M.hash_partition(truth["dr3"])
    fit, dev = (part == M.PARTITIONS.index(p) for p in ("FIT", "DEV"))
    assert (fit | dev).all() and (fit == (truth["role"] == T.TRAIN)).all()
    half = M.unit(truth["dr3"], T.HALVES) < 0.5
    assert (truth["role"][dev] == np.where(half, T.CHOOSE, T.SCORE)[dev]).all()
    with np.load(out / "preds" / "learned.npz") as z:
        rows = z["rows"]
    d = T.load_records(out)
    assert len(rows) == 2000 and (truth["role"][rows] != T.TRAIN).all()
    ours = d["star"][d["reference"].any(1)[d["cat"]]]
    assert np.isin(ours[truth["role"][ours] != T.TRAIN], rows).all()


def test_maps_of_an_earlier_run(run, tmp_path):
    out, _ = run
    (tmp_path / "records.npz").write_bytes((out / "records.npz").read_bytes())
    T.take_maps(out, tmp_path)
    assert {p.name for p in (tmp_path / "maps").iterdir()} == {"mapped.pt", "none.pt", "precision.pt"}  # fmt: skip
    d = T.load_records(out)
    np.savez(tmp_path / "records.npz", **dict(d, names=d["names"][::-1]))
    with pytest.raises(ValueError, match="other catalogues"):
        T.take_maps(out, tmp_path)


def test_records_hold_every_catalogue_on_its_own_scale(run):
    out, truth = run
    d = T.load_records(out)
    names = list(d["names"])
    assert names == sorted(SHARE)
    miss = d["y"] * T.L.UNIT + T.L.CENTRE - truth["y"][d["star"]]
    for c, name in enumerate(names):
        got = np.nanmedian(miss[d["cat"] == c], axis=0)
        want = np.array(OFFSET.get(name, np.zeros(5)))
        seen = np.isfinite(got)
        assert (np.abs(got - want)[seen] < 0.3 * ERROR[seen]).all(), (name, got)
        assert seen.sum() == dict(irfm=1, seismic=1, highres=3, survey_a=4, survey_b=4)[name]  # fmt: skip
    a = d["cat"] == names.index("survey_a")
    low = np.isfinite(d["floor"])
    assert low.any() and a[low].all() and np.isnan(d["y"][low, 2]).all()
    b = d["cat"] == names.index("survey_b")
    assert 0.85 < np.isfinite(d["y"][b, 4]).mean() < 0.95  # the flagged tenth is gone
    assert d["n_stars"] == len(truth["y"]) and len(d["shared"]) > 1000
    assert (truth["role"][d["shared"]] == T.TRAIN).all()


def test_maps_help_and_bits_are_real(run):
    out, _ = run
    m = json.loads((out / "metrics.json").read_text())
    first = {(r["label"], r["maps"]): r for r in m["maps"]}
    for x, limit in (("teff", 25), ("logg", 0.04), ("fe_h", 0.03)):
        assert abs(first[x, True]["bias"]) < limit
    whole = {(r["arm"], r["light"]): r for r in m["overall"]}
    for light in T.LIGHTS:
        assert whole["learned", light]["loglik"] > whole["none", light]["loglik"] + 0.1
    bits = {(r["label"], r["kind"], r["light"]): r for r in m["bits"]
            if r["arm"] == "learned" and r["form"] == "corrected"}  # fmt: skip
    # so few steps teach it only part of what the spectra hold; the bits must say so
    seen = [bits[x, "giants", "as observed"] for x in ("teff", "logg", "fe_h", "alpha")]
    assert sum(r["real"] for r in seen) > 1
    assert all(abs(r["claimed"] - r["real"]) < 0.3 for r in seen)
    assert bits["alpha", "giants", "without XP"]["claimed"] < 0.15
    assert bits["c_fe", "giants", "as observed"]["claimed"] < 0.15
    assert "Bits of information" in (out / "report.md").read_text()
