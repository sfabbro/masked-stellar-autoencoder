"""DR4 values in the prepared inputs, from small made-up Gaia trees."""

import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
import yaml

pytest.importorskip("torchgaiaxp")
sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
import prepare_dr4_inputs as P  # noqa: E402
from test_v11_dr4 import WL, black_bodies, table  # noqa: E402
from torchgaiaxp.simulator import simulate_spectra  # noqa: E402

from masked_stellar_autoencoder.training.degrade import (  # noqa: E402
    Columns,
    FaintDonors,
)

NAMES = ["G", "BP", "RP", "W1", "EBV", "PARALLAX", "pmra", "pmdec", "RA", "DEC"]
NAMES += [f"{b}_{i}" for b in ("bp", "rp") for i in range(1, 56)]


def tree(root, order, tables):
    root.mkdir()
    pix = "".join(f"{order},{p}\n" for p in tables)
    (root / "partition_info.csv").write_text("Norder,Npix\n" + pix)
    for p, t in tables.items():
        d = root / "dataset" / f"Norder={order}" / f"Dir={p // 10000 * 10000}"
        d.mkdir(parents=True, exist_ok=True)
        pq.write_table(t, d / f"Npix={p}.parquet", row_group_size=2)


def test_the_gaia_columns_become_those_of_dr4(tmp_path):
    # six DR4 stars in pixels 1 and 2 of order 1; the last has no spectrum
    g = np.array([14.0, 16.0, 17.0, 18.0, 15.0, 16.0])
    sid = ((np.repeat([1, 2], 3) << 22 << P.ID_SHIFT) + np.arange(6)).astype(np.int64)
    xp = simulate_spectra(WL, black_bodies(g), dtype=torch.float64)
    spectra = table(xp, g).set_column(0, "source_id", pa.array(sid))
    gaia = {"source_id": sid, "phot_g_mean_mag": g.astype("f4")}
    for b in ("bp", "rp"):
        gaia[f"phot_{b}_mean_mag"] = (g + 0.1).astype("f4")
    for b in ("g", "bp", "rp"):
        gaia[f"phot_{b}_mean_flux_over_error"] = np.full(6, 100.0, "f4")
    for c in ("parallax", "pmra", "pmdec"):
        gaia[c], gaia[f"{c}_error"] = np.arange(6.0), np.full(6, 0.1, "f4")
    gaia = pa.table(gaia)
    spectra = spectra.select(
        [c for c in spectra.column_names if not c.startswith("phot")]
    )
    two = {1: slice(0, 3), 2: slice(3, 6)}
    tree(tmp_path / "xp", 1, {p: spectra.take(np.arange(6)[s]) for p, s in two.items()})
    fine = {p << 2: gaia.take(np.arange(6)[s]) for p, s in two.items()}
    tree(tmp_path / "gaia", 2, fine)  # other partitions than the spectra
    # DR3 stars 100-106 in mixed order; 106 has no DR4 counterpart, 103 is not in Gaia
    dr3 = np.array([105, 100, 106, 101, 104, 102, 103])
    dr4 = np.array([*sid[:3], sid[3] + 50, *sid[4:]])
    match = pa.table(
        {
            "source_id": dr4,
            "dr3_source_id": np.arange(100, 106),
            "angular_distance": np.zeros(6),
            "probable_match": np.ones(6, bool),
        }
    )
    tree(tmp_path / "match", 0, {0: match})
    data = tmp_path / "data"
    data.mkdir()
    x = np.full((7, len(NAMES)), 7.0, "f4")
    np.save(data / "x.npy", x)
    np.save(data / "e.npy", x / 100)
    np.savez(data / "stars.npz", source_id=dr3, role=np.zeros(7, "i1"))
    (tmp_path / "cfg.yaml").write_text(yaml.dump({"data": {"feature_cols": NAMES}}))
    argv = [f"--{k}={tmp_path / k}" for k in ("gaia", "xp", "out")]
    argv += [f"--prepared={data}", f"--config={tmp_path / 'cfg.yaml'}", "--workers=1"]
    P.main([*argv, f"--neighbourhood={tmp_path / 'match'}"])

    x, e = np.load(tmp_path / "out" / "x.npy"), np.load(tmp_path / "out" / "e.npy")
    at = {n: j for j, n in enumerate(NAMES)}
    stars = np.load(tmp_path / "out" / "stars.npz")
    known = np.array([5, 0, -1, 1, 4, 2, -1])  # the DR4 star of each row
    ok = known >= 0
    assert (stars["dr4_source_id"][ok] == sid[known[ok]]).all()
    assert (stars["dr4_source_id"][~ok] == 0).all()
    assert (stars["source_id"] == dr3).all() and (stars["role"] == 0).all()
    np.testing.assert_allclose(x[ok, at["G"]], g[known[ok]], rtol=1e-6)
    np.testing.assert_allclose(x[ok, at["PARALLAX"]], known[ok])
    np.testing.assert_allclose(e[ok, at["BP"]], 0.010857, rtol=1e-3)
    assert (x[~ok, at["G"]] == 7).all() and (x[:, at["W1"]] == 7).all()
    assert (x[:, [at["EBV"], at["RA"], at["DEC"]]] == 7).all()
    bp = [at[f"bp_{i}"] for i in range(1, 56)]
    seen = ok & (known < 5)
    assert np.isnan(x[~seen][:, bp]).all() and np.isnan(x[:, bp[51:]]).all()
    c = xp.corrected().coefficients[known[seen], 0].numpy()
    f = 10 ** ((8.5 - g[known[seen]]) / 2.5)
    np.testing.assert_allclose(x[seen][:, bp[:51]], c[:, :51] / f[:, None], rtol=1e-5)
    s = xp.errors[known[seen], 0].numpy()
    np.testing.assert_allclose(e[seen][:, bp[:51]], s[:, :51] / f[:, None], rtol=1e-5)

    donors = np.load(tmp_path / "out" / "donors.npz")
    np.testing.assert_array_equal(donors["x"], x[seen])
    for b, w in (("bp", 51), ("rp", 55)):
        cov = donors[b] @ donors[b].transpose(0, 2, 1)
        sd = np.sqrt(np.einsum("nii->ni", cov))
        own = e[seen][:, [at[f"{b}_{i}"] for i in range(1, 56)]]
        np.testing.assert_allclose(sd[:, :w], own[:, :w], rtol=1e-4)
        assert (sd[:, w:] == 0).all()
    faint = FaintDonors(donors["x"], donors["e"], donors, Columns(NAMES))
    y, _ = faint.degrade(torch.as_tensor(x[seen]), torch.as_tensor(e[seen]))
    assert np.isfinite(y[:, bp[:51]].numpy()).all() and np.isnan(y[:, bp[51:]]).all()
