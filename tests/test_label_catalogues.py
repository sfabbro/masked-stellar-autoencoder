import hashlib
import http.server
import threading
from functools import partial

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from masked_stellar_autoencoder.data import label_catalogues as L


def test_registry_is_complete():
    reg = L.load_registry()
    cats = reg["catalogues"]
    assert "gaia_dr4_ap_rvs" in cats and "gaia_dr4_ap_chem" in cats
    for name, e in cats.items():
        spec = e.get("ready")
        if spec:
            cols = L.native_columns(spec)
            assert cols[0] == spec["id"]["column"], name
            assert spec["id"]["release"] in ("dr2", "dr3", "dr4"), name


def test_dr4_ready_columns_exist_in_published_schema():
    """Every native column a DR4 mapping reads is in the DR4 data model."""
    import json
    from pathlib import Path

    schema = Path(__file__).parent / "data" / "gaia_dr4_ap_columns.json"
    cols = json.loads(schema.read_text())
    table_of = {
        "gaia_dr4_ap_rvs": "ap_rvs",
        "gaia_dr4_ap_chem": "ap_chem",
        "gaia_dr4_ap_xp": "ap_xp",
        "gaia_dr4_ap_hot": "ap_hot",
        "gaia_dr4_vari_rotation_modulation": "vari_rotation_modulation",
    }
    cats = L.load_registry()["catalogues"]
    for name, table in table_of.items():
        missing = set(L.native_columns(cats[name]["ready"])) - set(cols[table])
        assert not missing, (name, sorted(missing))


def test_refuses_community_hats_tree(tmp_path):
    with pytest.raises(ValueError):
        L.check_writable("/arc/projects/hats/gaia/x")
    assert L.check_writable(tmp_path) == tmp_path.resolve()


@pytest.fixture
def server(tmp_path):
    pub = tmp_path / "pub"
    (pub / "T" / "data" / "region=000").mkdir(parents=True)
    blobs = {
        "data/region=000/a.parquet": b"x" * 5000,
        "data/region=000/b.parquet": b"yz" * 3000,
    }
    md5 = []
    sizes = []
    for rel, data in blobs.items():
        (pub / "T" / rel).write_bytes(data)
        md5.append(f"{hashlib.md5(data).hexdigest()}  ./{rel}")
        sizes.append(f"./{rel}\t{len(data)}")
    (pub / "T" / "_MD5SUM.txt").write_text("\n".join(md5) + "\n")
    (pub / "T" / "_data_file_sizes.txt").write_text("\n".join(sizes) + "\n")
    handler = partial(http.server.SimpleHTTPRequestHandler, directory=str(pub))
    handler.log_message = lambda *a: None
    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}/", blobs
    httpd.shutdown()


def _entry(base):
    return {
        "title": "t",
        "reference": "r",
        "licence": "l",
        "source": {"kind": "gaia_cdn", "base_url": base, "prefix": "T"},
    }


def test_gaia_cdn_fetch_verifies_and_resumes(tmp_path, server):
    base, blobs = server
    entry = _entry(base)
    files = L.list_files(entry)
    assert {f.path for f in files} == set(blobs) | {
        "_MD5SUM.txt",
        "_data_file_sizes.txt",
    }
    assert all(f.md5 for f in files if f.path in blobs)

    root = tmp_path / "out"
    prov = L.fetch("t", entry, root, workers=2, log=lambda *a: None)
    assert prov["n_files"] == 4 and prov["n_fetched"] == 4
    for rel, data in blobs.items():
        assert (root / "t" / "original" / rel).read_bytes() == data

    # a second run finds the files and fetches only the listings again
    prov = L.fetch("t", entry, root, workers=2, log=lambda *a: None)
    assert prov["n_fetched"] == 2

    # a corrupt local copy (right size, wrong bytes) is replaced
    bad = root / "t" / "original" / "data/region=000/a.parquet"
    bad.write_bytes(b"q" * 5000)
    L.fetch("t", entry, root, workers=1, log=lambda *a: None)
    assert bad.read_bytes() == blobs["data/region=000/a.parquet"]


def test_md5_mismatch_fails(tmp_path, server):
    base, blobs = server
    rf = L.RemoteFile("a.parquet", base + "T/data/region=000/a.parquet", 5000, "0" * 32)
    with pytest.raises(OSError, match="md5"):
        L.fetch_file(rf, tmp_path, retries=1)
    assert not (tmp_path / "a.parquet").exists()


def test_prepare_maps_percentiles_and_sigmas(tmp_path):
    spec = {
        "format": "parquet",
        "glob": ["*.parquet"],
        "id": {"column": "source_id", "release": "dr4"},
        "label_patterns": [
            {
                "names": {"teff": "teff", "m_h": "mh"},
                "value": "{n}_x",
                "p16": "{n}_x_lower",
                "p84": "{n}_x_upper",
            }
        ],
        "labels": {"age": {"value": "age_myr", "sigma": "e_age_myr", "scale": 1e-3}},
        "keep": ["flags"],
    }
    n = 10
    t = pa.table(
        {
            "source_id": np.arange(n, dtype=np.int64),
            "teff_x": np.full(n, 5000.0),
            "teff_x_lower": np.full(n, 4900.0),
            "teff_x_upper": np.full(n, 5150.0),
            "mh_x": np.zeros(n),
            "mh_x_lower": np.full(n, -0.1),
            "mh_x_upper": np.full(n, 0.1),
            "age_myr": np.full(n, 4000.0),
            "e_age_myr": np.full(n, 500.0),
            "flags": [f"f{i}" for i in range(n)],
        }
    )
    orig = tmp_path / "c" / "original"
    orig.mkdir(parents=True)
    pq.write_table(t, orig / "x.parquet")
    info = L.prepare("c", {"ready": spec}, tmp_path, rows=4, log=lambda *a: None)
    assert info["rows"] == n and info["parts"] == 3
    out = pq.read_table(tmp_path / "c" / "ready").to_pandas()
    assert len(out) == n
    np.testing.assert_allclose(out["e_teff"], 125.0)
    np.testing.assert_allclose(out["e_m_h"], 0.1)
    np.testing.assert_allclose(out["age"], 4.0)
    np.testing.assert_allclose(out["e_age"], 0.5)
    assert set(out["gaia_release"].astype(str)) == {"dr4"}
    assert list(out["native_flags"]) == [f"f{i}" for i in range(n)]


def test_file_column_records_the_original_file(tmp_path):
    # StarHorse spectroscopic: one file per survey, each with its own id column
    spec = {
        "format": "parquet",
        "glob": ["*.parquet"],
        "id": {"column": "DR3_source_id", "release": "dr3"},
        "labels": {"teff": {"value": "teff50"}},
        "file_column": True,
    }
    orig = tmp_path / "c" / "original"
    orig.mkdir(parents=True)
    for name, n, extra in (("APOGEE", 3, "APOGEE_ID"), ("GALAH", 2, "sobject_id")):
        t = {"DR3_source_id": np.arange(n, dtype=np.int64), "teff50": np.ones(n)}
        t[extra] = [f"{name}{i}" for i in range(n)]
        pq.write_table(pa.table(t), orig / f"{name}.parquet")
    info = L.prepare("c", {"ready": spec}, tmp_path, rows=2, log=lambda *a: None)
    assert info["rows"] == 5
    out = pq.read_table(tmp_path / "c" / "ready").to_pandas()
    assert (
        list(out["native_file"].astype(str))
        == ["APOGEE.parquet"] * 3 + ["GALAH.parquet"] * 2
    )


def test_pow10_and_missing_sentinels():
    spec = {
        "id": {"column": "sid", "release": "dr3"},
        "missing": [-999.0],
        "labels": {
            "teff": {"value": "logt", "sigma": "e_logt", "transform": "pow10"},
            "age": {"value": "a50", "p16": "a16", "p84": "a84"},
        },
    }
    t = pa.table(
        {
            "sid": np.array([1, 2], np.int64),
            "logt": [np.log10(5000.0), np.log10(6000.0)],
            "e_logt": [0.01, 0.01],
            "a50": [5.0, -999.0],
            "a16": [4.0, -999.0],
            "a84": [7.0, -999.0],
        }
    )
    out = L.to_ready(t, spec).to_pandas()
    np.testing.assert_allclose(out["teff"], [5000.0, 6000.0])
    np.testing.assert_allclose(
        out["e_teff"], np.log(10) * np.array([5000.0, 6000.0]) * 0.01
    )
    assert out["age"][0] == 5.0 and np.isnan(out["age"][1])
    assert out["e_age"][0] == 1.5 and np.isnan(out["e_age"][1])


def test_every_entry_has_a_category_and_ml_transfer_is_not_for_training():
    cats = L.load_registry()["catalogues"]
    assert {e["category"] for e in cats.values()} <= set(L.CATEGORIES)
    assert "ml_transfer" not in L.TRAINING_CATEGORIES
    for name in ("andrae2023", "shboost2024", "all_the_stars2026", "gaia_net2025"):
        assert cats[name]["category"] == "ml_transfer", name
    assert cats["gaia_dr4_ap_rvs"]["category"] == "official"
    assert cats["starhorse_spec2023"]["category"] == "prior_model"
