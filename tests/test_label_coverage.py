"""``scripts/label_coverage.py`` on a small made-up release with known counts."""

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

SCRIPT = Path(__file__).parents[1] / "scripts/label_coverage.py"
spec = importlib.util.spec_from_file_location("label_coverage", SCRIPT)
cov = importlib.util.module_from_spec(spec)
sys.modules["label_coverage"] = cov  # the worker processes look it up by name
spec.loader.exec_module(cov)

N = 1000


@pytest.fixture
def release(tmp_path):
    """Two catalogues share their first 1000 stars; ``b`` runs 100 K hot with errors of
    Teff and [Fe/H] that go together. ``ages`` rests on photometry; ``xp`` on XP."""
    rng = np.random.default_rng(0)
    root = tmp_path / "release"
    files = {}

    def write(cat, frame, part=0, folder="labels"):
        rel = f"{folder}/{cat}/dataset/Norder=0/Dir=0/Npix={part}.parquet"
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        # Like Sensus files: no pandas metadata, which would restore Int64 on reading.
        table = pa.Table.from_pandas(frame, preserve_index=False)
        pq.write_table(table.replace_schema_metadata(None), root / rel)
        files[rel] = {}

    teff, feh, shift = (
        rng.uniform(4000, 7000, N),
        rng.uniform(-3, 0, N),
        rng.normal(size=N),
    )
    ids = pd.array(np.arange(N) + 4_000_000_000_000_000_001, dtype="Int64")
    g = np.where(np.arange(N) < 400, 12.0, 17.0)
    q = np.zeros(N, "u1")
    a = dict(gaia_dr4_source_id=ids, gaia_g=g, teff=teff, teff_q=q, fe_h=feh, fe_h_q=q)
    write("a", pd.DataFrame(a).iloc[:600], 0)
    write("a", pd.DataFrame(a).iloc[600:], 1)
    b = a | dict(
        teff=teff + 100 + 50 * shift, fe_h=feh + 0.1 * shift, teff_q=np.full(N, 4, "u1")
    )
    b["fe_h_q"] = np.where(np.arange(N) < 100, 3, 0).astype("u1")  # 100 are BAD
    lost = (
        pd.DataFrame(b)
        .tail(5)
        .assign(gaia_dr4_source_id=pd.array([None] * 5, dtype="Int64"))
    )
    write("b", pd.concat([pd.DataFrame(b), lost]))
    write(
        "ages",
        pd.DataFrame(a | dict(age=teff / 1000, age_q=q))[
            ["gaia_dr4_source_id", "gaia_g", "age", "age_q"]
        ].head(50),
    )
    write("xp", pd.DataFrame(a))
    write(
        "a",
        pd.DataFrame(
            dict(
                mg=np.r_[np.zeros(900), np.full(100, -9999.0)], mg_flag=np.arange(N) % 2
            )
        ),
        folder="catalogues",
    )

    basis = dict(a="spec_hr", b="spec_lr", ages="spec_hr+phot", xp="xp")
    labels = [(c, x, basis[c], c in "ab") for c in "ab" for x in ("teff", "fe_h")]
    labels += [("ages", "age", basis["ages"], False), ("xp", "teff", "xp", False)]
    pd.DataFrame(
        labels, columns=["catalogue_id", "l1_column", "data_basis", "msa_trainable"]
    ).assign(category="1").to_parquet(root / "catalogue_labels.parquet")
    pd.DataFrame(
        dict(catalogue_id=list(basis), data_basis=list(basis.values()), has_labels=True)
    ).to_parquet(root / "catalogues.parquet")
    pd.DataFrame(
        [
            dict(
                catalogue_id="a",
                faithful_table="catalogues/a",
                element="Mg",
                quantity="[Mg/Fe]",
                variant="",
                column="mg",
                index=None,
                rows_column="",
                flag="mg_flag",
            )
        ]
    ).to_parquet(root / "catalogue_abundances.parquet")
    (root / "lock.json").write_text(json.dumps(dict(files=files)))
    return root


def test_counts_and_differences(release, tmp_path):
    out = tmp_path / "out"
    cov.main(["--release", str(release), "--out", str(out), "--workers", "2"])
    c = pd.read_csv(out / "coverage.csv").set_index(["label", "basis", "grade"])
    use = "good or ungraded"
    assert c.loc[("teff", "independent", use), "stars"] == N  # once per star
    assert c.loc[("teff", "independent", use), "G<13"] == 400
    assert c.loc[("teff", "independent", use), "16-17.65"] == 600
    assert c.loc[("age", "any", use), "stars"] == 50
    assert c.loc[("age", "independent", use), "stars"] == 0
    pairs = pd.read_csv(out / "pairs.csv").set_index(["a", "b", "basis", "grade"])
    assert pairs.loc[("teff", "age", "any", use), "stars"] == 50
    d = pd.read_csv(out / "agreement.csv").set_index("label")
    assert d.loc["teff", "stars"] == N and d.loc["fe_h", "stars"] == N - 100
    assert d.loc["teff", "median"] == pytest.approx(-100, abs=8)
    assert d.loc["teff", "nmad"] == pytest.approx(50, abs=6)
    assert pd.read_csv(out / "error_corr.csv")["spearman"][0] > 0.99
    e = pd.read_csv(out / "elements.csv").iloc[0]
    assert (e["values"], e["flag0"]) == (900, 450)
    assert "xp" not in set(pd.read_csv(out / "catalogues.csv")["catalogue_id"])


def test_residual_correlation(tmp_path):
    rng = np.random.default_rng(1)
    n = 2000
    role = np.r_[np.zeros(n), np.ones(n), np.full(n, 2)].astype(int)
    y = np.column_stack(
        [
            rng.uniform(4000, 6000, 3 * n),
            rng.uniform(1, 5, 3 * n),
            rng.uniform(-1, 0, 3 * n),
        ]
    )
    common = rng.normal(size=2 * n)
    p = y[n:] + np.column_stack([100 * common, rng.normal(size=2 * n), 0.1 * common])
    (tmp_path / "data").mkdir()
    (tmp_path / "preds").mkdir()
    np.savez(tmp_path / "data/stars.npz", y=y, role=role)
    np.savez(tmp_path / "preds/random_s0.npz", mean_seen=p, mean_hidden=p)
    r = cov.residual_corr(tmp_path).set_index(["xp", "cell"])
    assert r.loc[("seen", "all"), "stars"] == n
    assert r.loc[("seen", "all"), "teff_feh"] > 0.99
    assert abs(r.loc[("seen", "all"), "teff_logg"]) < 0.1
