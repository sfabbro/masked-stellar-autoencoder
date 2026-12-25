#!/usr/bin/env python
"""Fit per-catalogue corrections of Teff, log g and [Fe/H] from a sensus release.

    python scripts/fit_label_corrections.py \\
        --config configs/label-corrections-20261225.yaml --out OUT

Uses the labels alone (no spectra, no network). The corrections are fitted on the
FIT stars of msa-split-v1 and checked on its DEV stars; CAL, TEST and reserved stars
are dropped as soon as they are identified. CPU only. Writes to ``--out``:

* ``corrections.parquet``, ``covariance.npz``: the fit, read by
  ``training.label_corrections.load``;
* ``dev.csv``: per catalogue, label and kind of star, the difference from the other
  catalogues on DEV stars before and after the correction;
* ``leave_one_out.csv``: how well the other catalogues predict each one's correction;
* ``report.md``, and last ``manifest.json``: inputs, counts and versions.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import yaml

from masked_stellar_autoencoder.data import msa_split, sensus
from masked_stellar_autoencoder.training import label_corrections as L

START = time.time()


def log(message):
    print(f"[{time.time() - START:7.0f} s] {message}", flush=True)


def pairs_to_read(release: sensus.Release, cfg: dict) -> pd.DataFrame:
    """The trainable (catalogue, label) pairs and those that fix the scale."""
    use = release.trainable((*L.LABELS, "m_h"))
    use = use[~use.catalogue_id.isin(cfg["exclude"])]
    cats = release.table("catalogues.parquet").set_index("catalogue_id")
    scale = [(c, x) for x, names in cfg["scale"].items() for c in names]
    cats = cats[cats.has_labels & (cats.role != "reserved")]
    if absent := sorted({c for c, _ in scale} - set(cats.index)):
        raise ValueError(f"scale catalogues absent from the release, or reserved: {absent}")  # fmt: skip
    scale = pd.DataFrame(scale, columns=["catalogue_id", "label"])
    return pd.concat([use, scale]).drop_duplicates().reset_index(drop=True)


def read(release: sensus.Release, use: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """One row per star, catalogue and label (``label_corrections.one_per_star``)."""
    alias = {g: names[0] for names in cfg["same_data"] for g in names}
    parts = []
    for catalogue, pairs in use.groupby("catalogue_id"):
        tables = list(release.measurements(pairs))
        if not tables:
            log(f"{catalogue}: no usable row")
            continue
        t = pa.concat_tables(tables).to_pandas()
        for label, (low, high) in cfg["cuts"].get(catalogue, {}).items():
            own = t[t.label == label]
            low, high = (np.nan if v is None else v for v in (low, high))
            bad = (own.value < low) | (own.value > high)
            t = t[~t.measurement_id.isin(own.measurement_id[bad])]
        group = t.dependency_group.replace("", None)
        key = t.independence_key.replace("", None)
        code = pd.Series(pd.util.hash_array(key.to_numpy(object)), t.index)
        rows = pd.DataFrame({
            "star": t.gaia_dr4_source_id.to_numpy(np.int64),
            "catalogue_id": catalogue, "label": t.label,
            "value": t.value, "value_err": t.value_err, "snr": t.snr,
            "dependency_group": group.replace(alias),
            "independence_key": code.where(key.notna()),
        })  # fmt: skip
        parts.append(L.one_per_star(rows))
    rows = pd.concat(parts, ignore_index=True)
    log(f"{len(rows)} labels of {rows.star.nunique()} stars, {len(parts)} catalogues")
    return rows


def roles_and_groups(release, split, stars: np.ndarray):
    """msa-split-v1 role of each DR4 star, and its co-natal group (-1: none). A star
    without a one-to-one DR3 match has no group."""
    role = release.partition(split, stars)
    dr4, dr3 = release.dr3_pairs()
    single = ~pd.Series(dr4).duplicated(keep=False) & ~pd.Series(dr3).duplicated(keep=False)  # fmt: skip
    dr4, dr3 = dr4[single], dr3[single]
    order = np.argsort(dr4)
    dr4, dr3 = dr4[order], dr3[order]
    group = np.full(len(stars), -1, np.int64)
    if len(dr4):
        at = np.searchsorted(dr4, stars).clip(max=len(dr4) - 1)
        hit = dr4[at] == stars
        group[hit] = split.group_id(dr3[at[hit]])
    return role, group


def table(frame: pd.DataFrame, columns: dict) -> list[str]:
    """Markdown lines; ``columns``: header -> format of a row."""
    out = ["| " + " | ".join(columns) + " |", "|" + " --- |" * len(columns)]
    for row in frame.itertuples():
        out.append("| " + " | ".join(f(row) for f in columns.values()) + " |")
    return out


def number(value, label) -> str:
    return f"{value:.0f}" if label == "teff" else f"{value:.3f}"


def report(m: dict, f: L.Fit, dev, left, reach) -> str:
    u = f.units
    lines = [
        "# Label corrections", "",
        f"Sensus release {m['release']}; {m['stars']['fit']} FIT stars, checked on "
        f"{m['stars']['dev']} DEV stars. Teff in K, log g and [Fe/H] in dex.", "",
        *([] if m["converged"] else ["**The fit did not converge; do not use it.**", ""]),
        "## Reach of the scale", "",
        "Stars of a scale catalogue that another catalogue shares. Where there are "
        "none, a correction rests on co-natal pairs or on the smoothness of the model.",
        "",
        *table(reach, {"Stars": lambda r: r.regime, "Teff": lambda r: str(r.teff),
                       "log g": lambda r: str(r.logg), "[Fe/H]": lambda r: str(r.fe_h)}),
        "", "## Corrections on DEV stars", "",
        "Median difference from the other catalogues, before and after the correction. "
        "Width: scatter over the expected error, 1 when the errors are right.", "",
    ]  # fmt: skip
    big = dev[dev.groupby(["catalogue_id", "label"]).n.transform("max") >= 1000]
    lines += table(big.sort_values(["label", "catalogue_id"]), {
        "Label": lambda r: r.label, "Catalogue": lambda r: r.catalogue_id,
        "Stars": lambda r: r.regime, "N": lambda r: str(r.n),
        "Before": lambda r: number(r.before, r.label),
        "After": lambda r: f"{number(r.after, r.label)} ± {number(r.error, r.label)}",
        "Correction known to": lambda r: number(r.known_to, r.label),
        "Width": lambda r: f"{r.width:.2f}",
        "Beyond 4 sigma": lambda r: f"{100 * r.beyond_4sigma:.1f}%",
    })  # fmt: skip
    if len(left):
        lines += ["", "## Leaving a catalogue out", "",
                  "Its correction measured from the other catalogues, minus the full "
                  "fit's.", ""]  # fmt: skip
        lines += table(left, {
            "Catalogue": lambda r: r.catalogue_id, "Label": lambda r: r.label,
            "N": lambda r: str(r.n),
            "Shift": lambda r: f"{number(r.shift, r.label)} ± {number(r.error, r.label)}",
        })  # fmt: skip
    lines += ["", "## No correction", ""]
    for status, why in (("unlinked", "no chain of shared stars to the scale"),
                        ("held", "metal-poor stars only, not compared with the [Fe/H] "
                                 "scale directly")):  # fmt: skip
        names = [f"{c} {x}" for c, x, s in zip(u.catalogue_id, u.label, u.status, strict=True) if s == status]  # fmt: skip
        lines.append(f"- {status} ({why}): {', '.join(names) or 'none'}")
    return "\n".join(lines) + "\n"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--releases", type=Path, default=sensus.RELEASES)
    p.add_argument("--split-dir", type=Path, default=msa_split.FREEZE)
    a = p.parse_args(argv)
    text = a.config.read_text()
    cfg = yaml.safe_load(text)
    scale = cfg["scale"]
    pin = cfg["release"]
    release = sensus.open_release(pin["tag"], pin["lock_sha256"], root=a.releases)
    split = msa_split.MsaSplit.from_freeze(a.split_dir)
    a.out.mkdir(parents=True, exist_ok=True)

    rows = read(release, pairs_to_read(release, cfg), cfg)
    stars = np.unique(rows.star)
    role, group = roles_and_groups(release, split, stars)

    def group_of(star):
        return group[np.searchsorted(stars, star)]

    many = rows.groupby("star").catalogue_id.nunique().to_numpy() > 1
    valid = {(c, x): tuple(v) for c, e in cfg["valid"].items() for x, v in e.items()}

    def records(code):
        keep = (role == code) & (many | (group >= 0))
        part = rows[keep[np.searchsorted(stars, rows.star)]]
        part = L.one_per_observation(part, scale, cfg["compilations"])
        log(f"{msa_split.PARTITIONS[code]}: {len(part)} independent labels")
        return part

    part = L.thin(records(msa_split.FIT), cfg["enough"], group_of)
    d = L.build(part, group=group_of, valid=valid)
    log(f"fit: {len(d.y)} labels in {d.n_system} stars or pairs, {len(d.units)} corrections")  # fmt: skip
    f = L.fit(d, scale, log=log)
    L.save(f, a.out)

    units = f.units[["catalogue_id", "label"]]
    held_out = L.build(records(msa_split.DEV), units=units, group=group_of, valid=valid)
    dev = L.summary(L.residuals(held_out, f), f.units)
    dev.to_csv(a.out / "dev.csv", index=False)
    left = []
    for catalogue in cfg["leave_out"]:
        if (f.units.status[f.units.catalogue_id == catalogue].isin(["scale", "fitted"])).any():  # fmt: skip
            log(f"without {catalogue}")
            left.append(L.leave_one_out(d, scale, catalogue, f))
    left = pd.concat(left) if left else pd.DataFrame()
    left.to_csv(a.out / "leave_one_out.csv", index=False)

    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True)  # fmt: skip
    manifest = {
        "release": pin["tag"],
        "lock_sha256": pin["lock_sha256"],
        "split": str(a.split_dir),
        "config": cfg,
        "config_sha256": hashlib.sha256(text.encode()).hexdigest(),
        "commit": commit.stdout.strip() or None,
        "stars": {"fit": len(np.unique(d.star)), "dev": len(np.unique(held_out.star))},
        "status": f.units.status.value_counts().to_dict(),
        "converged": bool(f.converged),
        "steps": f.history,
        "seconds": round(time.time() - START),
    }
    (a.out / "report.md").write_text(report(manifest, f, dev, left, L.reach(d, f.units)))  # fmt: skip
    (a.out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    log(f"done: {a.out}/report.md")
    return 0 if f.converged else 1


if __name__ == "__main__":
    sys.exit(main())
