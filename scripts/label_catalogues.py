#!/usr/bin/env python
"""Fetch published stellar-label catalogues unchanged, then build ready copies.

    python scripts/label_catalogues.py list
    python scripts/label_catalogues.py fetch gaia_dr4_ap_rvs gaia_dr4_ap_chem [--dry-run]
    python scripts/label_catalogues.py fetch --all --exclude gaia_dr4_ap_xp
    python scripts/label_catalogues.py fetch --all --max-gb 30
    python scripts/label_catalogues.py prepare gaia_dr4_ap_rvs

Registry: configs/label-catalogues.yaml; code and layout:
src/masked_stellar_autoencoder/data/label_catalogues.py. Output root defaults
to /arc/projects/astroai/msa/catalogues/labels (never /arc/projects/hats).
A catalogue that fails is reported and the others continue; the exit code is
non-zero if any failed.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path

from masked_stellar_autoencoder.data import label_catalogues as L


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("action", choices=("list", "fetch", "prepare"))
    p.add_argument(
        "names", nargs="*", help="registry keys (default with --all: every entry)"
    )
    p.add_argument("--all", action="store_true")
    p.add_argument("--exclude", nargs="*", default=[])
    p.add_argument("--registry", default=str(L.REGISTRY))
    p.add_argument("--root", default=str(L.ROOT))
    p.add_argument("--workers", type=int, default=8)
    p.add_argument(
        "--dry-run", action="store_true", help="fetch: list files and sizes only"
    )
    p.add_argument("--max-gb", type=float, default=None,
                   help="skip catalogues whose registry size_gb is larger")  # fmt: skip
    a = p.parse_args(argv)

    reg = L.load_registry(a.registry)
    cats = reg["catalogues"]
    names = list(cats) if a.all or (a.action == "list" and not a.names) else a.names
    unknown = [n for n in names if n not in cats]
    if unknown:
        p.error(f"not in the registry: {unknown}")
    names = [n for n in names if n not in set(a.exclude)]
    if a.max_gb is not None:
        big = [n for n in names if float(cats[n].get("size_gb") or 0) > a.max_gb]
        if big:
            print(f"skipped, larger than {a.max_gb} GB: {big}")
        names = [n for n in names if n not in big]

    if a.action == "list":
        for n in names:
            e = cats[n]
            print(f"{n:34s} {e['category']:11s} {e['source']['kind']:9s} {str(e.get('size_gb', '?')):>7s} GB  "
                  f"ready={'yes' if e.get('ready') else 'no ':3s}  {e['title']}")  # fmt: skip
        return 0

    failed, summary = [], {}
    for n in names:
        t0 = time.time()
        try:
            if a.action == "fetch":
                out = L.fetch(
                    n, cats[n], Path(a.root), workers=a.workers, dry_run=a.dry_run
                )
            elif cats[n].get("ready"):
                out = L.prepare(n, cats[n], Path(a.root))
            else:
                print(f"{n}: no ready mapping yet, skipped")
                continue
            out = {k: v for k, v in out.items() if k not in ("mapping", "source")}
            summary[n] = {**out, "seconds": round(time.time() - t0)}
            print(json.dumps(summary[n]), flush=True)
        except Exception:
            failed.append(n)
            traceback.print_exc()
            print(f"{n}: FAILED", flush=True)
    print(json.dumps({"action": a.action, "ok": sorted(summary), "failed": failed}))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
