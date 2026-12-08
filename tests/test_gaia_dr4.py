"""data/gaia_dr4.py: DR3 keys, neighbour features, partition arithmetic."""

import numpy as np
import pandas as pd
import pytest

from masked_stellar_autoencoder.data import gaia_dr4 as G


def test_hpx_range_and_overlap():
    lo, hi = G.hpx_range(2, 5)
    assert (lo, hi) == (5 << 54, 6 << 54)
    parts = [(1, 1), (2, 5), (3, 20), (3, 23), (3, 24), (4, 81)]
    # order-2 pixel 5 lies in order-1 pixel 1 and contains order-3 pixels 20-23
    assert G.overlapping(parts, 2, 5) == [(1, 1), (2, 5), (3, 20), (3, 23), (4, 81)]


def test_neighbour_features_known_pair():
    ra0, dec0 = 150.0, 20.0
    d = 3.0 / 3600.0  # 3 arcsec east, 2.5 mag fainter; a third star far away
    ra = np.array([ra0, ra0 + d / np.cos(np.radians(dec0)), ra0 + 0.1])
    dec = np.array([dec0, dec0, dec0])
    g = np.array([15.0, 17.5, 12.0])
    f = G.neighbour_features(ra, dec, g, np.array([0, 1]))
    assert f["sep_nn"][0] == pytest.approx(3.0, abs=1e-3)
    assert f["dg_nn"][0] == pytest.approx(2.5)
    w = 10 ** (-0.4 * 2.5)
    assert f["f_3"][0] == pytest.approx(w * np.exp(-0.5), rel=1e-4)
    assert f["f_8"][1] == pytest.approx(10 ** (0.4 * 2.5) * np.exp(-9 / 128), rel=1e-4)
    assert f["n_nb8"].tolist() == [1, 1]  # the 12th-mag star is 6 arcmin away


def test_near_partition_edge():
    import healpy as hp

    order = 3
    ra_c, dec_c = hp.pix2ang(2**order, 100, nest=True, lonlat=True)
    near = G.near_partition_edge(np.array([ra_c]), np.array([dec_c]), order, 100)
    assert not near[0]  # pixel centre, 3.7 deg pixels
    corners = hp.boundaries(2**order, 100, step=1, nest=True)
    rc, dc = hp.vec2ang(corners[:, 0], lonlat=True)
    assert G.near_partition_edge(rc, dc, order, 100)[0]


def test_resolve_dr3_keys_split_merge():
    nb = pd.DataFrame({
        "source_id":       [1, 2, 3, 4, 4, 5],
        "dr3_source_id":   [10, 20, 20, 30, 31, 40],
        "angular_distance": [5.0, 30.0, 10.0, 8.0, 9.0, 2.0],
    })  # fmt: skip
    keys, info = G.resolve_dr3_keys(nb)
    k = keys.set_index("dr3_source_id")
    assert k.loc[10, "key_route"] == "unique" and k.loc[10, "source_id"] == 1
    # DR3 20 split into DR4 2 and 3: the closer child (3) keeps the key
    assert k.loc[20, "source_id"] == 3 and k.loc[20, "key_route"] == "split_best"
    # DR4 4 merges DR3 30 and 31: no key
    assert 30 not in k.index and 31 not in k.index
    assert info == {"merged_dr4_sources": 1, "split_dr3_sources": 1, "unique": 2}
