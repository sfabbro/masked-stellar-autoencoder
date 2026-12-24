"""scripts/score_all_the_stars.py on a small synthetic catalogue."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from masked_stellar_autoencoder.data.msa_split import hash_partition
from masked_stellar_autoencoder.qa.predictions import Predictions, write_predictions

ROOT = Path(__file__).resolve().parents[1]
SURVEYS = np.array(
    ["anchor_apokasc3", "galah_dr4", "lamost_dr12_lrs", "lamost_vmp_li2018",
     "sdss_dr19_astra_aspcap", "bensby2014", "desi_dr1_sp"]
)  # fmt: skip
GALAH, LAMOST, VMP, ASPCAP, BENSBY, DUPLICATE = 1, 2, 3, 4, 5, 6


@pytest.fixture(scope="module")
def S():
    spec = importlib.util.spec_from_file_location(
        "score_all_the_stars", ROOT / "scripts" / "score_all_the_stars.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    """TEST stars with known errors: All The Stars 0.10 dex (+0.15 zero point to GALAH,
    +0.3 on metal-poor stars), the model 0.05 dex; every reference is exact."""
    from astropy.table import Table

    d = tmp_path_factory.mktemp("ats")
    rng = np.random.default_rng(3)
    raw = np.unique(rng.integers(1, 2**58, 60_000))
    sid = raw[hash_partition(raw) == 3][:6000]
    n = len(sid)
    feh = np.where(np.arange(n) < 600, rng.uniform(-3, -2.1, n), rng.uniform(-0.9, 0.4, n))  # fmt: skip
    teff, logg = rng.uniform(4200, 6500, n), rng.uniform(1.5, 4.6, n)
    G = rng.uniform(12, 18, n)
    survey = np.where(np.arange(n) < 600, VMP, GALAH)
    truth = np.column_stack([teff, logg, feh, np.zeros(n)])
    # last 1000 stars also have an ASPCAP record; first 100 metal-poor ones a LAMOST
    # record below its floor; 200 of the ASPCAP stars a seismic log g
    rows = [np.arange(n), np.arange(n - 1000, n), np.arange(100), np.arange(n - 200, n)]
    code = [survey, np.full(1000, ASPCAP), np.full(100, LAMOST), np.zeros(200, int)]
    value = [truth, truth[-1000:], truth[:100].copy(), truth[-200:].copy()]
    # 50 GALAH stars have a high-resolution value, preferred; a duplicate pipeline is not used
    rows += [np.arange(1000, 1050), np.arange(1100, 1150)]
    code += [np.full(50, BENSBY), np.full(50, DUPLICATE)]
    value += [truth[1000:1050], truth[1100:1150] + 1.0]
    value[3][:, [0, 2, 3]] = np.nan
    value[2][:, 2] = -2.4
    v = np.concatenate(value)
    np.savez(d / "records.npz", row=np.concatenate(rows), survey=np.concatenate(code),
             value=v, error=np.full(v.shape, 1e-4), survey_names=SURVEYS,
             parameters=np.array(["teff", "logg", "fe_h", "alpha"]))  # fmt: skip
    Table(dict(source_id=sid, G=G, EBV=rng.uniform(0, 0.25, n), RA=rng.uniform(0, 360, n),
               DEC=rng.uniform(-80, 80, n))).write(d / "finetune.fits")  # fmt: skip
    (d / "cfg.yaml").write_text(
        "multisurvey:\n  censor:\n    lamost_dr12_lrs:\n      fe_h: -2.2\n"
    )
    (d / "freeze").mkdir()
    pd.DataFrame(dict(source_id=sid[:0], partition=np.zeros(0, np.uint8), group_id=np.zeros(0, np.int32),
                      input_class=np.zeros(0, np.uint8), reserved_reason=np.zeros(0, str))
                 ).to_parquet(d / "freeze" / "overrides.parquet")  # fmt: skip

    # DR4 ids differ from DR3; star 700 is a merge of two DR3 sources, star 701 has no match
    dr4 = sid + 7
    nb = pd.DataFrame(dict(source_id=dr4, dr3_source_id=sid, angular_distance=1.0, probable_match=True))  # fmt: skip
    nb.loc[701, "probable_match"] = False
    nb = pd.concat([nb, nb.iloc[[700]].assign(dr3_source_id=5)], ignore_index=True)
    f = d / "nbhd" / "dataset" / "Norder=0" / "Dir=0" / "Npix=0.parquet"
    f.parent.mkdir(parents=True)
    nb.to_parquet(f, index=False)
    pd.DataFrame(dict(Norder=[0], Npix=[0])).to_csv(d / "nbhd" / "partition_info.csv", index=False)  # fmt: skip

    aspcap = np.arange(n) >= n - 1000
    x = feh + 0.15 * (survey == GALAH) + 0.3 * (survey == VMP) + rng.normal(0, 0.1, n)
    cat = {"source_id": dr4, "ebvm2_d0": 0.1,
           "c_star_clean": True, "teff_cool": teff, "teff_cool_std": teff * 1e-3}  # fmt: skip
    for name, val, sd in (("Teff", teff, 60.0), ("logg", logg, 0.1), ("MH", None, 0.1)):
        y = x if val is None else val + rng.normal(0, sd, n)
        cat |= {f"s2_{name}": y, f"s2_{name}_sigma": sd,
                f"s2_{name}_oof": aspcap,
                f"s2_{name}_tier": np.where(np.arange(n) % 2, 1, 2)}  # fmt: skip
    # as published: other stars around ours, sorted by id
    cat = pd.concat([pd.DataFrame(cat), pd.DataFrame(cat).assign(source_id=dr4 + 1)])
    (d / "original").mkdir()
    cat.sort_values("source_id").to_parquet(d / "original" / "cat.parquet", index=False, row_group_size=1000)  # fmt: skip

    q = (feh + rng.normal(0, 0.05, n))[:, None] + [-0.05, 0, 0.05]
    split = np.where(np.arange(n) % 10 == 0, 0, 2)
    write_predictions(d / "msa.npz", Predictions("msa", sid, np.array([0.16, 0.5, 0.84]),
                                                 {"fe_h": q}, {"table_split": split}))  # fmt: skip
    return d, n


def _args(d, out):
    return ["--catalogue", d / "original", "--table", d / "finetune.fits", "--records", d / "records.npz",
            "--config", d / "cfg.yaml", "--nbhd", d / "nbhd", "--split-dir", d / "freeze",
            "--predictions", f"msa={d / 'msa.npz'}", "--workers", 1, "--out", out]  # fmt: skip


def test_end_to_end(S, data, tmp_path):
    d, n = data
    S.main([str(x) for x in _args(d, tmp_path)])
    m = json.loads((tmp_path / "metrics.json").read_text())
    assert m["catalogue"]["rows"] == 2 * n
    assert m["stars"]["test_with_reference"] == n
    assert m["stars"]["with_dr4_id"] == n - 2  # the merge and the unmatched star
    assert m["stars"]["scored"] == n - 1000 - 2  # ASPCAP stars are never scored
    absent = m["catalogue"]["cut_absent"]
    assert "WISE photometry" in absent and "tier 1 of each label" not in absent
    assert m["stars"]["recommended"] == m["stars"]["scored"]
    # tiers are per label: half of the stars are tier 1
    n_all, n_rec = (m["scores"][k]["fe_h"]["cells"]["all"]["n"] for k in ("all", "recommended"))
    assert n_rec == pytest.approx(n_all / 2, rel=0.05)
    feh = m["scores"]["all"]["fe_h"]
    assert feh["offsets"]["galah_dr4"]["offset"] == pytest.approx(0.15, abs=0.01)
    # a metal-poor survey has no clean stars: its raw offset stays visible as bias
    assert feh["offsets"]["lamost_vmp_li2018"]["offset"] == 0
    assert "lamost_dr12_lrs" not in feh["offsets"]  # below its [Fe/H] floor
    assert "desi_dr1_sp" not in feh["offsets"]
    assert feh["cells"]["high-resolution reference"]["n"] == 50
    mp, rich = feh["cells"]["[Fe/H] < -2"], feh["cells"]["feh_ref >-0.5"]
    assert mp["n"] == 600 and mp["bias"] == pytest.approx(0.3, abs=0.02)
    assert mp["bad_fraction"] == pytest.approx(0.5, abs=0.07)
    assert rich["bias"] == pytest.approx(0, abs=0.01)
    assert rich["nmad"] == pytest.approx(0.1, abs=0.01)
    assert rich["coverage_68"] == pytest.approx(0.68, abs=0.03)
    p = m["paired"]["msa"]["fe_h"]["feh_ref >-0.5"]
    assert p["ratio"] == pytest.approx(0.5, abs=0.05)
    assert p["ratio_95"][0] < p["ratio"] < p["ratio_95"][1]
    # rows the model has seen (table split 0) are left out of its comparison only
    assert p["n"] == pytest.approx(0.9 * rich["n"], rel=0.05)
    assert m["seismic"]["cells"]["all"]["n"] == 200
    assert m["seismic"]["cells"]["all"]["nmad"] == pytest.approx(0.1, abs=0.02)
    report = (tmp_path / "report.md").read_text()
    assert "column not found: WISE photometry" in report

    again = tmp_path / "again"
    S.main(["--staged", str(tmp_path / "staged"), "--out", str(again)])
    m2 = json.loads((again / "metrics.json").read_text())
    assert m2["scores"] == m["scores"] and m2["paired"] == {}
    more = tmp_path / "more"  # the same rows read again from the catalogue
    S.main(["--catalogue", str(d / "original"), "--restage", str(tmp_path / "staged"), "--out", str(more)])  # fmt: skip
    assert json.loads((more / "metrics.json").read_text())["scores"] == m["scores"]
    with pytest.raises(SystemExit, match="does not exist"):  # before any long read
        S.main([str(x) for x in _args(d, tmp_path / "x")] + ["--competitor", "shboost=/none"])  # fmt: skip
    assert not (tmp_path / "x").exists()


def test_columns_must_resolve(S, data, capsys):
    d, _ = data
    S.main(["--inspect", "--catalogue", str(d / "original")])
    assert "s2_MH_sigma" in capsys.readouterr().out
    names = ["source_id", "metal"]
    with pytest.raises(SystemExit, match="columns not found for: teff.*(?s:.*)source_id, metal"):  # fmt: skip
        S.resolve_columns(names)
    with pytest.raises(SystemExit, match="no such column"):
        S.resolve_columns(names, {"fe_h": "mh"})


def test_out_of_fold_flag_marks_training_stars(S):
    cat = pd.DataFrame(dict(source_id=np.arange(4)))
    for p in S.PARAMS:
        cat[p], cat[f"e_{p}"] = np.arange(4.0), 0.1
        cat[f"oof_{p}"] = [True, False, False, p == "fe_h"]
    assert S.training_flags(cat).to_numpy().any(1).tolist() == [True, False, False, True]
    out = S.out_of_fold(cat)
    assert np.isfinite(out.logg).tolist() == [True, False, False, False]
    assert out.fe_h[3] == 3.0
    with pytest.raises(SystemExit, match="not a flag for: teff"):
        S.training_flags(cat.assign(oof_teff=cat.teff + 0.5))


def test_recommended_selection_and_training_marks(S):
    cat = pd.DataFrame(dict(source_id=np.arange(4), qso=[False, True, False, False],
                            in_training=[0, 0, 1, 0]))  # fmt: skip
    for p in S.PARAMS:
        cat[p], cat[f"oof_{p}"], cat[f"tier_{p}"] = 1.0, [True, False, False, False], [1, 1, 1, 3]
    assert S.training_stars(cat).tolist() == [True, False, True, False]
    rec, used, _ = S.recommended(cat)
    assert rec.source_id.tolist() == [0, 2, 3] and "not a QSO" in used
    assert np.isfinite(rec.teff).tolist() == [True, True, False]
