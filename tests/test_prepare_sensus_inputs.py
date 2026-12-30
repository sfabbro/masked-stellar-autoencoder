"""The inputs of the labelled stars, from small made-up Gaia and Pensus trees."""

import json
import sys
from pathlib import Path

import healpy as hp
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
from astropy import units
from astropy.coordinates import SkyCoord
from astropy.io import fits

pytest.importorskip("torchgaiaxp")
sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
import prepare_sensus_inputs as P  # noqa: E402
from test_v11_dr4 import WL, black_bodies, table  # noqa: E402
from torchgaiaxp.simulator import simulate_spectra  # noqa: E402

from masked_stellar_autoencoder.training.degrade import (  # noqa: E402
    Columns,
    FaintDonors,
)

# seven DR4 stars in pixels 1 and 2 of order 1; the sixth has no spectrum and no
# colour, and the last is not in the Gaia tree
G = np.array([14.0, 16.0, 17.0, 18.0, 15.0, 16.0, 16.0])
SID = ((np.array([1, 1, 1, 2, 2, 2, 2]) << 22 << P.ID_SHIFT) + np.arange(7)).astype(np.int64)  # fmt: skip
RA, DEC = hp.pix2ang(2, np.array([1, 1, 1, 2, 2, 2, 2]), nest=True, lonlat=True)
TWO = {1: slice(0, 3), 2: slice(3, 6)}


def tree(root, order, tables):
    root.mkdir(parents=True)
    pix = "".join(f"{order},{p}\n" for p in tables)
    (root / "partition_info.csv").write_text("Norder,Npix\n" + pix)
    for p, t in tables.items():
        d = root / "dataset" / f"Norder={order}" / f"Dir={p // 10000 * 10000}"
        d.mkdir(parents=True, exist_ok=True)
        pq.write_table(t, d / f"Npix={p}.parquet", row_group_size=2)


def split(t):
    return {p: t.take(np.arange(6)[s]) for p, s in TWO.items()}


def gaia_trees(root):
    xp = simulate_spectra(WL, black_bodies(G[:6]), dtype=torch.float64)
    spectra = table(xp, G[:6]).set_column(0, "source_id", pa.array(SID[:6]))
    spectra = spectra.select(
        [c for c in spectra.column_names if not c.startswith("phot")]
    )
    tree(root / "xp", 1, split(spectra))
    gaia = dict(source_id=SID[:6], ra=RA[:6], dec=DEC[:6], phot_g_mean_mag=G[:6].astype("f4"))  # fmt: skip
    for b in ("bp", "rp"):
        gaia[f"phot_{b}_mean_mag"] = pa.array([*(G[:5] + 0.1), None], pa.float32())
    for b in ("g", "bp", "rp"):
        gaia[f"phot_{b}_mean_flux_over_error"] = np.full(6, 100.0, "f4")
    for c in ("parallax", "pmra", "pmdec"):
        gaia[c], gaia[f"{c}_error"] = np.arange(6.0), np.full(6, 0.1, "f4")
    fine = {p << 2: t for p, t in split(pa.table(gaia)).items()}
    tree(root / "gaia", 2, fine)  # other partitions than the spectra
    for pole, dust in (("ngp", 0.05), ("sgp", 0.1)):
        card = dict(CTYPE1="GLON-ZEA", CTYPE2="GLAT-ZEA", CRPIX1=32, CRPIX2=32, CD1_1=-3,
                    CD2_2=-3, CRVAL1=0, CRVAL2=90 if pole == "ngp" else -90, LONPOLE=180)  # fmt: skip
        hdu = fits.PrimaryHDU(np.full((64, 64), dust, "f4"), fits.Header(card))
        (root / "sfd").mkdir(exist_ok=True)
        hdu.writeto(root / "sfd" / f"SFD_dust_4096_{pole}.fits")
    return xp


def pensus_build(root):
    """All stars on one tile. PS1 has the second star, a doubtful match to the third, and
    an object that is no Gaia star; UKIDSS GCS has the first. CatWISE has the first and,
    blended with another object, the second."""
    tile = 0
    object_ = np.array([40, 30, 20, 10, 50, 60, 70])
    order = np.argsort(object_)
    gaia = dict(pensus_id=object_[order], native_id=SID[order].astype(str))
    tree(root / "surveys/gaia", 0, {tile: pa.table(gaia)})
    ps1 = dict(pensus_id=[20, 30, 99], match_kind=["near", "gate", "seed"],
               qualityFlag=[4, 4, 4], nDetections=[9, 9, 9])  # fmt: skip
    for k, b in enumerate("grizy"):
        ps1[f"{b}MeanPSFMag"] = [15.0, 16.0 + k, 17.0]
        ps1[f"{b}MeanPSFMagErr"] = [0.01, 0.02, 0.03]
    tree(root / "surveys/ps1", 0, {tile: pa.table(ps1)})
    gcs = dict(pensus_id=[40], match_kind=["same_row"], kapermag3=[12.0], kapermag3err=[0.03])  # fmt: skip
    tree(root / "surveys/ukidss_gcs", 0, {tile: pa.table(gcs)})
    wise = dict(pensus_id=[30, 40], assoc_kind=["blend", "single"], w1mpro=[11.0, 12.5],
                w1sigmpro=[0.02, 0.02], w2mpro=[11.0, None], w2sigmpro=[0.02, None])  # fmt: skip
    tree(root / "surveys/catwise", 0, {tile: pa.table(wise)})


@pytest.mark.parametrize("pensus", [False, True])
def test_the_inputs_of_the_labelled_stars(tmp_path, pensus):
    xp = gaia_trees(tmp_path)
    out = tmp_path / "out"
    out.mkdir()
    np.savez(out / "stars.npz", source_id=SID, role=np.zeros(7, "i1"))
    argv = [f"--{k}={tmp_path / k}" for k in ("out", "gaia", "xp", "sfd")]
    if pensus:
        pensus_build(tmp_path / "pensus")
        argv.append(f"--pensus={tmp_path / 'pensus'}")
    P.main([*argv, "--workers=1"])

    x, e = np.load(out / "x.npy"), np.load(out / "e.npy")
    names = json.loads((out / "columns.json").read_text())
    at = {n: j for j, n in enumerate(names)}
    assert x.shape == e.shape == (7, len(names)) and not (out / "parts").exists()
    np.testing.assert_allclose(x[:6, at["G"]], G[:6])
    np.testing.assert_allclose(x[:6, at["PARALLAX"]], np.arange(6))
    np.testing.assert_allclose(e[:5, at["BP"]], 0.010857, rtol=1e-3)
    np.testing.assert_allclose(x[:6, [at["RA"], at["DEC"]]], np.stack([RA, DEC], 1)[:6])
    north = SkyCoord(RA * units.deg, DEC * units.deg).galactic.b.deg > 0
    np.testing.assert_allclose(x[:6, at["EBV"]], np.where(north, 0.05, 0.1)[:6])
    assert np.isnan(x[6]).all() and np.isnan(x[5, at["BP"]])
    bp = [at[f"bp_{i}"] for i in range(1, 56)]
    assert np.isnan(x[:, bp[51:]]).all() and np.isfinite(x[:5, bp[:51]]).all()
    assert np.isnan(x[5, bp]).all()
    c = xp.corrected().coefficients[:5, 0].numpy()
    f = 10 ** ((8.5 - G[:5]) / 2.5)
    np.testing.assert_allclose(x[:5, bp[:51]], c[:, :51] / f[:, None], rtol=1e-5)
    s = xp.errors[:5, 0].numpy()
    np.testing.assert_allclose(e[:5, bp[:51]], s[:, :51] / f[:, None], rtol=1e-5)

    donors = np.load(out / "donors.npz")
    np.testing.assert_array_equal(donors["x"], x[:5])
    for b, w in (("bp", 51), ("rp", 55)):
        cov = donors[b] @ donors[b].transpose(0, 2, 1)
        sd = np.sqrt(np.einsum("nii->ni", cov))
        own = e[:5][:, [at[f"{b}_{i}"] for i in range(1, 56)]]
        np.testing.assert_allclose(sd[:, :w], own[:, :w], rtol=1e-4)
        assert (sd[:, w:] == 0).all()
    faint = FaintDonors(donors["x"], donors["e"], donors, Columns(names))
    y, _ = faint.degrade(torch.as_tensor(x[:5]), torch.as_tensor(e[:5]))
    assert np.isfinite(y[:, bp[:51]].numpy()).all() and np.isnan(y[:, bp[51:]]).all()

    assert ("ps1_g" in at) == pensus
    if pensus:
        surveys = x[:, len(P.GAIA) + len(P.PLACE) :]
        assert np.isfinite(surveys).sum() == 7  # five of PS1, a K and a W1
        ps1 = [at[f"ps1_{b}"] for b in "grizy"]
        np.testing.assert_allclose(x[1, ps1], 16.0 + np.arange(5))
        np.testing.assert_allclose(e[1, ps1], 0.02)
        assert x[0, at["ukidss_k"]] == 12 and e[0, at["ukidss_k"]] == np.float32(0.03)
        assert x[0, at["catwise_w1"]] == 12.5
