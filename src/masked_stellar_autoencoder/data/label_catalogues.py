"""Published stellar-label catalogues: the originals, then a ready copy.

Registry: ``configs/label-catalogues.yaml`` (one entry per catalogue: reference,
licence, where the published files are, and how to map them to our columns).
Driver: ``scripts/label_catalogues.py`` (``list``, ``fetch``, ``prepare``).

Layout under ``ROOT`` (``/arc/projects/astroai/msa/catalogues/labels``)::

    <name>/original/<path as published>   unchanged files
    <name>/files.json                     url, size, md5 (published), sha256 per file
    <name>/provenance.json                reference, licence, source, fetch time, totals
    <name>/ready/part-NNNNN.parquet       our columns (``prepare``)

Fetching keeps files byte-identical to the archive: each is checked against
the size and MD5 the archive publishes (Gaia ``_MD5SUM.txt``, Zenodo
checksums) and its SHA-256 is recorded. A file already present with the
right size (and MD5 when known) is skipped, so a fetch resumes.

Ready columns: ``source_id`` (int64) and ``gaia_release`` (``dr2``/``dr3``/
``dr4``, the release the id belongs to); for each label ``<std>``, its value
and, as the catalogue gives them, ``<std>_p16`` / ``<std>_p84`` and
``e_<std>`` (1-sigma; half the 16-84 range when only percentiles are given);
then the catalogue's own flag columns as ``native_<name>``. With ``file_column: true``
each row also carries ``native_file``, the original file it came from. Label names:
``teff`` (K), ``logg``, ``fe_h``, ``m_h``, ``alpha_fe``, ``<x>_fe`` abundance
ratios, ``age`` (Gyr), ``mass`` (Msun), ``radius`` (Rsun), ``lum`` (Lsun),
``dist`` (pc), ``ebv``, ``a0``, ``ag`` (mag), ``rv``, ``vsini`` (km/s),
``prot`` (d). Units conversions live in the registry (``scale``).
"""

from __future__ import annotations

import concurrent.futures as cf
import fnmatch
import hashlib
import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

ROOT = Path("/arc/projects/astroai/msa/catalogues/labels")
REGISTRY = Path(__file__).resolve().parents[3] / "configs" / "label-catalogues.yaml"
# community HATS tree: read it, never write to it (AGENTS.md)
READ_ONLY = (Path("/arc/projects/hats"),)
USER_AGENT = "msa-label-catalogues/1.0"
# The user's catalogue types; ml_transfer entries are competitors and QA only,
# never training labels (they are trained on the other three).
CATEGORIES = ("official", "prior_model", "compilation", "ml_transfer")
TRAINING_CATEGORIES = ("official", "prior_model", "compilation")
CHUNK = 1 << 22


@dataclass
class RemoteFile:
    path: str  # relative path under original/
    url: str
    size: int | None = None
    md5: str | None = None


def load_registry(path=REGISTRY) -> dict:
    import yaml

    reg = yaml.safe_load(Path(path).read_text())
    cats = reg.get("catalogues") or {}
    for name, e in cats.items():
        for key in ("title", "reference", "licence", "source"):
            if key not in e:
                raise ValueError(f"{name}: missing {key}")
        if e.get("category") not in CATEGORIES:
            raise ValueError(f"{name}: category must be one of {CATEGORIES}")
        if e["source"].get("kind") not in SOURCE_KINDS:
            raise ValueError(f"{name}: unknown source kind {e['source'].get('kind')}")
    return reg


def check_writable(root: Path) -> Path:
    root = Path(root).resolve()
    for ro in READ_ONLY:
        if root == ro or ro in root.parents:
            raise ValueError(f"refusing to write under {ro}")
    return root


def _get(url: str, timeout: float = 120.0, headers: dict | None = None):
    req = urllib.request.Request(
        url, headers={"User-Agent": USER_AGENT, **(headers or {})}
    )
    return urllib.request.urlopen(req, timeout=timeout)


def _text(url: str, retries: int = 6) -> str:
    """GET a small text/JSON resource, retrying rate limits (Zenodo) and 5xx."""
    for attempt in range(retries):
        try:
            with _get(url) as r:
                return r.read().decode()
        except urllib.error.HTTPError as err:
            if err.code not in (429, 500, 502, 503, 504) or attempt == retries - 1:
                raise
            wait = err.headers.get("Retry-After") if err.headers else None
            time.sleep(
                float(wait) if wait and wait.isdigit() else min(60, 5 * 2**attempt)
            )
        except urllib.error.URLError:
            if attempt == retries - 1:
                raise
            time.sleep(min(60, 5 * 2**attempt))
    raise OSError(f"{url}: giving up")


# --- listing the published files --------------------------------------------


def _list_gaia_cdn(src: dict) -> list[RemoteFile]:
    """Gaia bulk download: ``_MD5SUM.txt`` and ``_data_file_sizes.txt`` list every file."""
    base = src.get("base_url", "https://cdn.gea.esac.esa.int/").rstrip("/") + "/"
    prefix = src["prefix"].strip("/") + "/"
    md5 = {}
    for line in _text(base + prefix + "_MD5SUM.txt").splitlines():
        if line.strip():
            digest, rel = line.split(None, 1)
            md5[rel.strip().removeprefix("./")] = digest
    sizes = {}  # optional: small directories publish only _MD5SUM.txt
    try:
        listing = _text(base + prefix + "_data_file_sizes.txt")
    except urllib.error.HTTPError:
        listing = ""
    for line in listing.splitlines():
        parts = line.rsplit(None, 1)
        if len(parts) == 2 and parts[1].isdigit():
            sizes[parts[0].strip().removeprefix("./")] = int(parts[1])
    files = [
        RemoteFile(rel, base + prefix + rel, sizes.get(rel), md5[rel])
        for rel in sorted(md5)
    ]
    for extra in ("_MD5SUM.txt",) + (("_data_file_sizes.txt",) if sizes else ()):
        files.append(RemoteFile(extra, base + prefix + extra))
    return files


def _list_zenodo(src: dict) -> list[RemoteFile]:
    meta = json.loads(_text(f"https://zenodo.org/api/records/{src['record']}"))
    out = []
    for f in meta.get("files", []):
        key = f.get("key") or f.get("filename")
        url = (f.get("links") or {}).get("self") or (
            f"https://zenodo.org/records/{src['record']}/files/{key}"
        )
        ck = f.get("checksum") or ""
        out.append(
            RemoteFile(
                key, url, f.get("size"), ck[4:] if ck.startswith("md5:") else None
            )
        )
    return out


def _list_cds(src: dict) -> list[RemoteFile]:
    """A CDS/VizieR catalogue directory (``ReadMe`` and data files)."""
    base = src.get("base_url", "https://cdsarc.cds.unistra.fr/ftp/").rstrip("/") + "/"
    url = base + src["catalogue"].strip("/") + "/"
    hrefs = re.findall(r'href="([^"?#]+)"', _text(url))
    names = sorted(
        {h for h in hrefs if "/" not in h.rstrip("/") and not h.endswith("/")}
    )
    return [RemoteFile(n, url + n) for n in names]


def _list_url_list(src: dict) -> list[RemoteFile]:
    """A published list of URLs, one per line (e.g. the AIP ``wget`` lists)."""
    out = []
    for line in _text(src["list"]).splitlines():
        url = line.strip()
        if url and not url.startswith("#"):
            rel = urllib.parse.urlsplit(url).path.lstrip("/")
            out.append(RemoteFile(rel.split("/", 1)[-1] if "/" in rel else rel, url))
    out.append(RemoteFile(src["list"].rsplit("/", 1)[-1], src["list"]))
    return out


def _list_urls(src: dict) -> list[RemoteFile]:
    out = []
    for f in src["files"]:
        f = {"url": f} if isinstance(f, str) else f
        rel = f.get("path") or f["url"].rstrip("/").rsplit("/", 1)[-1].split("?")[0]
        out.append(RemoteFile(rel, f["url"], f.get("size"), f.get("md5")))
    return out


SOURCE_KINDS = {
    "gaia_cdn": _list_gaia_cdn,
    "zenodo": _list_zenodo,
    "cds": _list_cds,
    "urls": _list_urls,
    "url_list": _list_url_list,
}


def list_files(entry: dict) -> list[RemoteFile]:
    src = entry["source"]
    files = SOURCE_KINDS[src["kind"]](src)
    inc, exc = src.get("include"), src.get("exclude")
    if inc:
        files = [f for f in files if any(fnmatch.fnmatch(f.path, p) for p in inc)]
    if exc:
        files = [f for f in files if not any(fnmatch.fnmatch(f.path, p) for p in exc)]
    for f in files:
        if f.path.startswith("/") or ".." in Path(f.path).parts:
            raise ValueError(f"unsafe published path {f.path!r}")
    return files


# --- downloading --------------------------------------------------------------


def _hashes(path: Path) -> tuple[str, str]:
    m, s = hashlib.md5(), hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(CHUNK), b""):
            m.update(block)
            s.update(block)
    return m.hexdigest(), s.hexdigest()


def fetch_file(
    rf: RemoteFile, original: Path, *, retries: int = 6, verify_existing: bool = False
) -> dict:
    """Download one file into ``original/`` (resumable); return its record."""
    dest = original / rf.path
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and (rf.size is None or dest.stat().st_size == rf.size):
        if rf.md5 is None and rf.size is None and not verify_existing:
            pass  # nothing published to compare with: re-fetch below
        else:
            md5, sha = _hashes(dest)
            if rf.md5 is None or md5 == rf.md5:
                return {
                    **asdict(rf),
                    "size": dest.stat().st_size,
                    "sha256": sha,
                    "status": "present",
                }
    part = dest.with_name(dest.name + ".part")
    for attempt in range(retries):
        try:
            have = part.stat().st_size if part.exists() else 0
            headers = {"Range": f"bytes={have}-"} if have else {}
            with _get(rf.url, timeout=300, headers=headers) as r:
                if have and r.status != 206:  # server ignored the range: start over
                    have = 0
                with open(part, "ab" if have else "wb") as fh:
                    for block in iter(lambda: r.read(CHUNK), b""):
                        fh.write(block)
            size = part.stat().st_size
            if rf.size is not None and size != rf.size:
                raise OSError(f"{rf.path}: {size} bytes, expected {rf.size}")
            md5, sha = _hashes(part)
            if rf.md5 is not None and md5 != rf.md5:
                part.unlink()
                raise OSError(f"{rf.path}: md5 {md5}, published {rf.md5}")
            os.replace(part, dest)
            return {
                **asdict(rf),
                "size": size,
                "md5": rf.md5 or md5,
                "sha256": sha,
                "status": "fetched",
            }
        except urllib.error.HTTPError as err:
            if err.code == 416 and part.exists():  # range past the end: file complete
                continue
            if err.code in (403, 404) or attempt == retries - 1:
                raise
        except (OSError, urllib.error.URLError):
            if attempt == retries - 1:
                raise
        time.sleep(min(60, 2**attempt))
    raise OSError(f"{rf.path}: giving up")


def fetch(
    name: str,
    entry: dict,
    root: Path = ROOT,
    *,
    workers: int = 8,
    dry_run: bool = False,
    log=print,
) -> dict:
    root = check_writable(root)
    files = list_files(entry)
    total = sum(f.size or 0 for f in files)
    log(f"{name}: {len(files)} files, {total / 1e9:.2f} GB published")
    if dry_run:
        return {"name": name, "n_files": len(files), "bytes_published": total}
    base = root / name
    original = base / "original"
    records, t0 = [], time.time()
    with cf.ThreadPoolExecutor(workers) as ex:
        futs = {ex.submit(fetch_file, f, original): f for f in files}
        for i, fut in enumerate(cf.as_completed(futs), 1):
            records.append(fut.result())
            if i % 100 == 0 or i == len(files):
                done = sum(r["size"] for r in records)
                log(
                    f"  {i}/{len(files)} files, {done / 1e9:.1f} GB, {time.time() - t0:.0f} s"
                )
    records.sort(key=lambda r: r["path"])
    (base / "files.json").write_text(json.dumps(records, indent=1))
    prov = {
        "name": name,
        "title": entry["title"],
        "reference": entry["reference"],
        "licence": entry["licence"],
        "source": entry["source"],
        "keyed_on": entry.get("keyed_on"),
        "category": entry.get("category"),
        "labels": entry.get("labels"),
        "fetched_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "n_files": len(records),
        "bytes": sum(r["size"] for r in records),
        "n_fetched": sum(r["status"] == "fetched" for r in records),
        "files": "files.json (url, size, md5, sha256 per file)",
    }
    (base / "provenance.json").write_text(json.dumps(prov, indent=1))
    return prov


# --- ready copies ---------------------------------------------------------------


def _label_columns(spec: dict) -> dict:
    """Expand ``labels`` and ``label_patterns`` into {std: {value, p16, p84, sigma, scale}}."""
    out = dict(spec.get("labels") or {})
    for pat in spec.get("label_patterns") or []:
        for std, native in pat["names"].items():
            out[std] = {k: (v.format(n=native) if isinstance(v, str) else v)
                        for k, v in pat.items() if k != "names"}  # fmt: skip
    for std, v in out.items():
        if isinstance(v, str):
            out[std] = {"value": v}
    return out


def native_columns(spec: dict) -> list[str]:
    cols = [spec["id"]["column"]]
    for m in _label_columns(spec).values():
        cols += [m[k] for k in ("value", "p16", "p84", "sigma") if m.get(k)]
    cols += list(spec.get("keep") or [])
    return list(dict.fromkeys(cols))


def to_ready(table, spec: dict):
    """Map one native table (pyarrow) to the ready columns (pyarrow)."""
    import pyarrow as pa

    # native columns may be "name[i]" (one column of an array dataset); the
    # reader has already split them into flat columns of that name.
    # ``missing``: sentinel values the catalogue uses for "no estimate" (StarHorse
    # writes -999 for ages it does not give); they become NaN.
    missing = np.asarray(spec.get("missing") or [], np.float64)

    def col(name):
        x = np.asarray(table.column(name).to_numpy(zero_copy_only=False), np.float64)
        if missing.size:
            x = np.where(np.isin(x, missing), np.nan, x)
        return x

    ids = table.column(spec["id"]["column"]).to_numpy(zero_copy_only=False)
    out = {
        "source_id": np.asarray(ids, np.int64),
        "gaia_release": pa.array(
            [spec["id"]["release"]] * len(ids)
        ).dictionary_encode(),
    }
    for std, m in _label_columns(spec).items():
        scale = float(m.get("scale", 1.0))
        log10 = m.get("transform") == "pow10"  # native value is log10 of ours
        tr = (lambda x: 10.0**x * scale) if log10 else (lambda x: x * scale)
        out[std] = tr(col(m["value"]))
        if m.get("p16") and m.get("p84"):
            lo, hi = tr(col(m["p16"])), tr(col(m["p84"]))
            out[f"{std}_p16"], out[f"{std}_p84"] = lo, hi
            out[f"e_{std}"] = 0.5 * (hi - lo)
        elif m.get("sigma"):
            sig = col(m["sigma"])
            out[f"e_{std}"] = (
                np.log(10.0) * out[std] * sig if log10 else sig * abs(scale)
            )
    for k in spec.get("keep") or []:
        out[f"native_{k}"] = table.column(k)
    return pa.table(out)


def _read_batches(path: Path, fmt: str, columns: list[str], rows: int):
    import pyarrow as pa

    if fmt == "parquet":
        import pyarrow.parquet as pq

        yield from (
            pa.Table.from_batches([b])
            for b in pq.ParquetFile(path).iter_batches(rows, columns=columns)
        )
    elif fmt == "fits":
        from astropy.io import fits

        with fits.open(path, memmap=True) as hdul:
            hdu = next(h for h in hdul if isinstance(h, fits.BinTableHDU))
            n = hdu.header["NAXIS2"]
            for s in range(0, n, rows):
                d = hdu.data[s : s + rows]
                yield pa.table(
                    {
                        c: np.asarray(d[c]).astype(
                            np.asarray(d[c]).dtype.newbyteorder("=")
                        )
                        for c in columns
                    }
                )
    elif fmt == "hdf5":  # one dataset per column, same row order (Zhang+2023)
        import h5py

        with h5py.File(path, "r") as h5:
            n = len(h5[_dataset(columns[0])[0]])
            for s in range(0, n, rows):
                out = {}
                for c in columns:
                    name, k = _dataset(c)
                    block = h5[name][s : s + rows]
                    out[c] = block[:, k] if k is not None else block
                yield pa.table(out)
    elif fmt == "csv":
        import pyarrow.csv as pcsv

        reader = pcsv.open_csv(
            path, convert_options=pcsv.ConvertOptions(include_columns=columns)
        )
        for b in reader:
            yield pa.Table.from_batches([b])
    else:
        raise ValueError(f"unknown ready format {fmt!r}")


def _dataset(column: str) -> tuple[str, int | None]:
    m = re.fullmatch(r"(.+)\[(\d+)\]", column)
    return (m.group(1), int(m.group(2))) if m else (column, None)


def prepare(
    name: str, entry: dict, root: Path = ROOT, *, rows: int = 2_000_000, log=print
) -> dict:
    import pyarrow as pa
    import pyarrow.parquet as pq

    root = check_writable(root)
    spec = entry.get("ready")
    if not spec:
        raise ValueError(f"{name}: no ready mapping in the registry")
    original, ready = root / name / "original", root / name / "ready"
    paths = sorted(
        p for g in spec.get("glob", ["**/*"]) for p in original.glob(g) if p.is_file()
    )
    if not paths:
        raise FileNotFoundError(
            f"{name}: nothing under {original} matches {spec.get('glob')}"
        )
    ready.mkdir(parents=True, exist_ok=True)
    for old in ready.glob("part-*.parquet"):
        old.unlink()
    cols, n_rows, k = native_columns(spec), 0, 0
    for p in paths:
        rel = str(p.relative_to(original))
        for t in _read_batches(p, spec["format"], cols, rows):
            out = to_ready(t, spec)
            if spec.get("file_column"):  # which original file each row came from
                out = out.append_column(
                    "native_file", pa.array([rel] * out.num_rows).dictionary_encode()
                )
            pq.write_table(out, ready / f"part-{k:05d}.parquet", compression="zstd")
            n_rows, k = n_rows + t.num_rows, k + 1
        log(f"  {p.relative_to(original)}: {n_rows} rows so far")
    info = {"name": name, "category": entry.get("category"), "rows": n_rows,
            "parts": k, "inputs": len(paths),
            "prepared_utc": datetime.now(UTC).isoformat(timespec="seconds"),
            "mapping": spec}  # fmt: skip
    (root / name / "ready.json").write_text(json.dumps(info, indent=1))
    return info
