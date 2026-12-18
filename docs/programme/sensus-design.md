# sensus: a design for published stellar-parameter catalogues

Status: design draft, 2026-12-18. Nothing here is implemented. Written in the
MSA repository at commit `a651e906` and meant to move into the sensus
repository once that exists. Statements checked against files on ARC or in the
code are given as facts. Anything not checked is marked **(unverified)**.

sensus is the third sibling of two existing projects:

| Project | Holds | State |
|---|---|---|
| zensus | redshifts, radial velocities, source classes | tagged releases at `/arc/projects/hats/zensus/<tag>/`; 20261129 is the latest |
| pensus | photometry and imaging cross-match | not built yet; `/arc/projects/hats/pensus/` holds only `docs/`, `views/` and `sidecars/` |
| **sensus** | stellar atmospheric and physical parameters from published catalogues | this document |

The name follows the z/p pattern, with s for stars. Alternative names are in §14.

---

## 0. The design in brief

1. Every published value is stored once, as published, in a sky-partitioned
   *measurement* table: one row per catalogue × spectrum (or star) × pipeline.
   Nothing is averaged at this level. Native flags are kept verbatim, beside
   a normalised quality ladder.
2. Identity is our own. Every row is matched by position, at its epoch, to
   **Gaia DR4**, which is already in place at `/arc/projects/hats/gaia/dr4`.
   DR3 ids are derived through `dr4_dr3_neighbourhood`. A publisher's Gaia id
   becomes a cross-check, not the key.
3. Each (catalogue, label) carries two tags. The first is a *category*: survey,
   prior-model, compilation or transfer, with compilations split into 3a and
   3b. The second is a *data basis*: which data the value came from. MSA
   filters on the data basis; the consensus filters on both.
4. Calibration is one statistical model per label. A latent true value per
   star; a per-catalogue map (offset → linear → full, tiered by overlap
   *within each regime*); per-catalogue noise (error scale, floor, outlier
   fraction). It is fitted on overlaps, with the gauge fixed by external
   references: seismology for log g, IRFM for Teff, the high-resolution core
   plus co-natal stars for [Fe/H].
5. The per-star consensus is the posterior of that same latent value. It is
   not a separate averaging rule. It carries contributor provenance, χ²,
   maximum pull and a conflict flag. Categories 3b and 4 never contribute.
   Category 2 contributes only quantities that spectra cannot give, and in
   v1 it gets no consensus at all.
6. Layers: originals → normalised tables → identity → measurement locker
   (HATS) → calibration (versioned parameters plus a calibrated sidecar) →
   stars → immutable release. Recalibrating or rematching never rewrites a
   measurement.
7. Releases copy zensus: strict gates, a UTC-date tag, read-only files and a
   sha256 manifest. Agents stage under `/arc/projects/astroai/sensus/`. Only
   a user-run job publishes to `/arc/projects/hats/sensus/<tag>/`.
8. MSA consumes the calibrated measurements of a pinned tag through a thin
   reader that depends on files, not on sensus code. MSA's split stays in
   MSA. sensus fits its calibration on msa-split FIT stars only, so MSA's
   held-out labels stay held out.
9. Radial velocities stay in zensus. sensus can write zensus-format inputs
   for the spectroscopic surveys zensus does not yet ingest (APOGEE, GALAH,
   RAVE, Gaia-ESO, S5, LAMOST MRS). The two projects share only the Gaia DR4
   source_id.
10. v1 needs no new large downloads. It covers the 43 master catalogues,
    Gaia DR4 GSP-Spec, seismic log g and the GBS, which is reserved. Rough
    effort is 5–7 weeks. The billion-row XP and prior-model catalogues come
    later, in a separate `comparators` table.

---

## 1. Purpose, scope and non-goals

**Purpose.** Turn the published stellar-parameter catalogues into one clean,
versioned, sky-partitioned product. A model such as MSA, or a person, can
then use many surveys at once without re-solving identity, units, flags,
scales and error calibration each time.

**In scope**

- Atmospheric parameters: Teff, log g, [Fe/H], [M/H], α in each of its
  definitions, microturbulence, broadening.
- Elemental abundances, in a long table (schema in v1, consensus later).
- Physical quantities from category-2 catalogues, stored as measurements:
  mass, radius, luminosity, age, distance and extinction.
- Seismic and interferometric reference values (log g, Teff, radius).
- The registry of every catalogue: source contract, category, data basis,
  lineage, licence and bibcode.
- Identity to Gaia DR4, with DR3 derived.
- Calibration onto common scales, a per-star consensus and releases.

**Non-goals**

- Radial velocities, redshifts and source classes: these belong to zensus.
  sensus keeps no RV column. It may write zensus-format inputs (§5.6).
- Photometry and imaging: these belong to pensus.
- Training or evaluating ML models: these belong to MSA.
- 3D dust maps (Edenhofer 2024, Bayestar19, the Gaia TGE maps): they are
  fields, not per-star measurements. They stay where MSA uses them.
- Variability and rotation periods (DR4 `vari_*`): not v1. Binary and
  variability tables are read only to build exclusion flags (§8.4).
- Mirroring each official survey release as its own HATS catalogue. See §4.3.

---

## 2. What exists today

These facts drive the design.

### 2.1 The MSA label master

`runs/master_spectroscopic_labels_20261113_v1/` holds 44,576,092 records for
19,255,342 stars, of which 19,205,652 have a DR3 id, from 43 catalogues.

- **Record schema:** `survey, release, pipeline, tier, dependency_group,
  catalogue, native_hdu, native_row, native_id, source_id, id_method,
  match_sep_arcsec, match_n_within, ra, dec, teff, e_teff, logg, e_logg,
  fe_h, e_fe_h, fe_h_kind, fe_h_corrected, alpha, e_alpha, alpha_kind, snr,
  fit_ok, flag_int, flag_text, star_id, …`.
- **Identity is almost entirely publisher-claimed.** The eight staged surveys
  hold 27.5M records:
  - 21.8M take the publisher's Gaia id;
  - 5.6M are Gaia's own GSP-Spec rows;
  - about 129k were matched by position;
  - about 50k are unmatched, ambiguous or blank.

  Per survey:

  | Survey | Publisher id | Positional | Unmatched / ambiguous / blank |
  |---|---|---|---|
  | LAMOST LRS | 8,226,110 (DR3) | 112,274 | 35,262 / 2,489 |
  | LAMOST MRS | 3,203,771 | 15,599 | 5,242 / 289 |
  | DESI (RVSpecFit, SP) | 6,372,607 (DR3), 100% | – | – |
  | APOGEE DR17 | 728,336 (EDR3) | – | 5,564 / blank 1 |
  | GALAH DR4 | 917,578 | – | – |
  | BOSSNet | 1,802,424 | 1,379 | – |
  | RAVE DR6 | 517,357 (EDR3) | – | blank 1,030 |
  | Gaia DR3 GSP-Spec | 5,591,594 (native) | – | – |

- **The census catalogues** come from VizieR, SAGA and JINAbase. They are
  matched by position through ESA TAP uploads with an *epoch-stable* rule:
  the best candidate must be the same source, within the radius, at every
  assumed epoch.
- **Readers apply rules of uneven strictness.** Examples:
  - the DR3 GSP-Spec reader takes the *uncalibrated*
    `teff/logg/mh/alphafe_gspspec` and sets `fit_ok` = finite Teff, with no
    flag cut;
  - the AstroNN and The Payne readers convert [Mg/H] to [Mg/Fe] but keep the
    [Mg/H] error as `e_alpha`;
  - DESI SP has grid edges at [Fe/H] ≤ −4.95, a pile-up at −3.5, and a WD
    grid at ≤ −9.9.

### 2.2 The MSA label-catalogue registry

`configs/label-catalogues.yaml` and `data/label_catalogues.py` hold 40 entries.

- **Kinds of entry:**
  - mostly XP or photometric ML transfers;
  - prior-model products (StarHorse, Bailer-Jones);
  - Gaia DR4 tables;
  - a few 2026 spectroscopic or seismic sets.
- **The official spectroscopic surveys are not in it.** APOGEE, GALAH,
  LAMOST, DESI and RAVE live only in `CATALOGUES`/`VIZIER_SOURCES` inside the
  master builder.
- **Ready copies** are keyed on publisher ids, with no position or epoch.

### 2.3 How MSA uses labels now

- The common scale is learned *inside* the MSA network. Anchored survey maps
  in `training/anchored_survey_map.py` take the form y_s = x + δ_s(x).
  `common_scale_labels.py` inverts the survey maps of a trained checkpoint.
- **That is circular:** the labels' scale depends on the model being trained.
  qa.md (N2) records that "the label mapping, not the latent, carried the
  metal-poor bias". v8 showed that offsets of metal-poor-only catalogues are
  not identifiable.
- **Externalising this calibration is the main scientific reason for
  sensus.**

### 2.4 zensus

Read from `/arc/projects/astroai/zensus/src/zensus-fullsky-260b7e80d93a/` and
release 20261129.

- **Pipeline:** harvest → normalise (standard schema plus an integrity gate)
  → calibrate (Dawid–Skene latent classes over independent *families*) →
  Evidence Locker (HATS, order 5) → reduce (friends-of-friends, one row per
  catalogue per object) → strict release with 33 gates → immutable
  publication.
- **Release 20261129:**
  - 2,074,726,005 rows;
  - 12,288 order-5 partitions;
  - a 5″ margin with 16,209,387 rows;
  - a 63.2 GiB master parquet;
  - strict PASS on code 260b7e80.
- **Gaps that matter for sensus:**
  - **No stable object id.** `cluster_id` is documented as a "partition-local
    ephemeral dense id (never stable global)". `hats.properties` declares
    `primary_key=refid`, and refid is not unique across refs.
  - **No Gaia id column, and no epoch or proper-motion handling.** Positions
    are taken as ICRS J2000. `coord_epoch` handles equinox only.
  - **No RV column.** Stellar velocities are carried as `zspec`.
  - **Few stellar spectroscopic sources:** only `gaia_stars` (VizieR I/355,
    DR3 RVS), `lamost_lrs` (DR12 v2.0) and the DESI/SDSS redshift
    compilations. There are no APOGEE, GALAH, RAVE, Gaia-ESO or S5 entries.
- **Machinery worth copying:**
  - family-based lineage (compilations never vote; identical values count
    once);
  - per-source contracts with bibcodes and declared families;
  - the fit-once, apply-unchanged calibration contract with a parameter hash;
  - the 33 release gates;
  - immutable tagging with `MOVED.md` provenance tables.

### 2.5 Gaia DR4 on ARC (read in place)

| Tree | Rows | Partitions | Epoch |
|---|---|---|---|
| `hats/gaia/dr4` | 2,000,033,276 | 2,406 (orders 2–7) | J2017.5 |
| `hats/gaia/dr4_dr3_neighbourhood` | 2,448,832,159 | 309 (orders 0–5) | J2017.5 |

- The tree also holds `dr4_all_source_rvs`, `dr4_nss_*`, `dr4_vari_*`,
  `dr4_xp_continuous`, `dr4_rvs_mean_spectrum` and `dr4_optical_pair`.
- **The astrophysical-parameter tables `ap_xp`, `ap_rvs` and `ap_chem` are
  not in the HATS tree.** The MSA fetcher downloads `ap_rvs` and `ap_chem`
  under `msa/catalogues/labels/`. `ap_xp` is 298 GB and waits on the space
  decision.
- HANDOFF §0.3 records the bridge for MSA's labelled stars:
  - 17,379,543 of 17,461,049 labelled DR3 stars have a DR4 counterpart;
  - 30 reach it through a split;
  - none through a merge.

---

## 3. Catalogue categories and the second axis

The user's three types are a good start: official survey releases;
products built with strong astrophysical priors from the same survey data;
and compilations. Two refinements are needed.

### 3.1 Categories

| Cat | Name | Definition | Examples | Consensus role |
|---|---|---|---|---|
| **1** | survey / primary analysis | Values a survey or paper derived from its own observations with its own pipeline. Includes data-driven pipelines run on the *same spectra* (AstroNN, BOSSNet, APOGEENet, LAMOST CNN, The Cannon on RVS). | APOGEE ASPCAP, GALAH DR4, LAMOST LASP, DESI RVSpecFit, Gaia GSP-Spec, Gaia-ESO, S5, high-res papers, APOKASC-3 seismic log g | votes, after calibration and lineage de-duplication |
| **2** | prior-model | Quantities inferred by combining survey data with strong astrophysical priors: isochrones, Galactic models, extinction priors. | StarHorse, Bailer-Jones distances, GSP-Phot, FLAME, isochrone and seismic-model ages, cluster ages | only for quantities spectra cannot give (distance, extinction, mass, radius, luminosity, age). No consensus in v1. |
| **3a** | compilation of original analyses | Curated collections of published primary analyses, with per-value bibcodes. | PASTEL, SAGA, JINAbase, GBS v3, Kirby 2010 high-res compilation | votes, but each underlying paper counts once (lineage on bibcode) |
| **3b** | survey recalibration | Products that put several surveys on one scale. | Survey of Surveys DR1/DR2/DR3 | **never votes**; serves as an external check of sensus's own calibration |
| **4** | transfer | Labels predicted from *other* data (XP spectra, photometry, astrometry) by models trained on categories 1–3. | Andrae 2023, Zhang–Green–Rix 2023, AspGap, SHBoost, Gaia-Net, All The Stars, Pristine CaHK metallicities | **never votes**: circular (trained on the voters) and MSA's direct competitors |

**Why split compilations.** A compilation of original papers adds
independent analyses. A recalibration of surveys only reshuffles values
already in the table. If it voted, those values would count twice.

**Why ML pipelines on the same spectra are category 1.** They see the same
photons as the physics pipeline they were trained on. They are kept in that
pipeline's *dependency group* (family), so they never count as independent
of their teacher.

### 3.2 The second axis: data basis

The category says *how* a value was made. MSA must know *from what data*.
Each (catalogue, label) carries a `data_basis` from this set:

| data_basis | Meaning |
|---|---|
| `spec_hr` | R ≳ 20,000 spectra |
| `spec_mr` | R ~ 5,000–20,000 spectra |
| `spec_lr` | R ~ 1,000–5,000 spectra |
| `rvs` | Gaia RVS spectra |
| `xp` | Gaia BP/RP spectra |
| `phot` | broad-band photometry |
| `phot_nb` | narrow-band photometry (CaHK) |
| `astrometry` | parallax and proper motion |
| `seismic` | asteroseismology |
| `interferometric` | interferometric angular diameters |
| `eb` | eclipsing binaries |
| `cluster` | cluster membership |
| `prior_iso` | isochrone prior |
| `prior_gal` | Galactic prior |

A list is allowed. GSP-Phot is `[xp, phot, astrometry, prior_iso]`.

- **MSA's exclusion rule becomes one set test.** A row is usable as a
  training label only if `data_basis ∩ MSA_INPUTS = ∅`, where
  `MSA_INPUTS = {xp, phot, astrometry}`.
- That test removes GSP-Phot, FLAME-XP and every XP transfer. It keeps
  GSP-Spec, which is RVS-based.
- The test is decided per (catalogue, label), not per catalogue. For
  example, GALAH's Teff is `spec_hr` while its ages are
  `[spec_hr, phot, astrometry, prior_iso]`.

### 3.3 Model-dependence marker

Each (catalogue, label) also carries `model_dep`. This is metadata for
users. The consensus does not branch on it.

| model_dep | Meaning | Example |
|---|---|---|
| `D0 direct` | near model-independent | interferometric Teff, eclipsing-binary mass and radius, parallax distance |
| `D1 scaling` | empirical scaling relation | seismic log g, IRFM Teff |
| `D2 atmosphere` | fit of model atmospheres or synthetic spectra | ASPCAP, GALAH, LASP, GSP-Spec |
| `D3 data-driven` | trained on another catalogue's D2 values; teacher recorded | AstroNN ← ASPCAP; BOSSNet ← APOGEE |
| `D4 prior-model` | depends on stellar evolution or Galactic models | isochrone ages, StarHorse, FLAME |

**Role** is a fourth, orthogonal tag:

| role | Meaning |
|---|---|
| `survey` | an ordinary voter |
| `reference` | high-resolution core |
| `gauge` | a scale anchor (seismic, IRFM) |
| `reserved` | validation only (GBS, MSA reserved objects) |
| `comparator` | category 4 |

---

## 4. Layers and storage

### 4.1 Layers

The proposed layering keeps two of the coordinator's layers as they were and
changes three:

- **Added:** an identity layer between the normalised tables and the
  measurement locker.
- **Merged:** calibration and consensus become one model with two outputs.
- **Changed:** calibrated values become a sidecar instead of rewritten
  columns.

| Layer | Content | Changes when | Location (staging) |
|---|---|---|---|
| **L0 originals** | files exactly as downloaded, plus `files.json` (MD5, SHA-256, URL, date) and `provenance.json` | never (a new DR is a new catalogue version) | `/arc/projects/astroai/sensus/originals/<catalogue>/<version>/` |
| **L1 normalised** | one parquet set per catalogue version in the standard schema (§5), *without* our Gaia ids; validator report `.validate.json` | reader code changes | `…/sensus/normalised/<catalogue>/<version>/` |
| **L2 identity** | `measurement_id → gaia_dr4_source_id` (+ DR3 relation) with match metadata | Gaia release or matcher version changes | `…/sensus/identity/<gaia_release>/<matcher_version>/<catalogue>/` |
| **L3 measurement locker** | HATS = L1 ⋈ L2, all catalogues, one row per published measurement; plus the `abundances` long table | L1 or L2 changes; content-hashed | `…/sensus/locker/<locker_hash>/{measurements,abundances}/` |
| **L4 calibration** | fitted parameters per label (`params.parquet`, `params_sha256`, fit manifest) and a calibrated sidecar keyed by `measurement_id` | a new calibration version; never edits L3 | `…/sensus/calibration/<cal_version>/` |
| **L5 stars** | per-star posterior (consensus) under the L4 model | with L4 | `…/sensus/stars/<cal_version>/` |
| **L6 release** | immutable tag binding the L3 hash, L4 version and L5, with gates, manifest and README | never after publication | `/arc/projects/hats/sensus/<YYYYMMDD>/` (user-run publish only) |

Code snapshots for each release, as in zensus, go to
`…/sensus/src/sensus-<sha>/`.

**Why identity is its own layer.**
- Rematching happens for reasons unrelated to readers: DR4 now, DR5 later,
  a better epoch rule, a fixed radius.
- Rematching must not force re-normalising 40 catalogues.
- Normalisation must not silently change identities.

**Why calibration and consensus are one model.**
- The calibration fit already estimates a latent true value for every
  overlap star.
- A separate averaging rule afterwards would use different weights and
  outlier handling from the ones the maps were fitted with.
- One model gives consistent errors. Its two outputs are versioned together.

### 4.2 Sizes (rough; unverified until built)

| Table | Rows | Estimate |
|---|---|---|
| measurements v1 | 44.6M (master) + 35.8M (DR4 GSP-Spec) + seismic, GBS ≈ 85M | 15–30 GB |
| abundances v1 | DR4 `ap_chem` up to 35.8M × 21 species (mostly null, so stored long and sparse), plus APOGEE and GALAH | 10–20 GB |
| stars v1 | ≈ 50M | 5–10 GB |
| comparators (later) | 10⁹ rows per XP catalogue | hundreds of GB; deferred |

**v1 needs no new large download.** It also frees nothing by itself; moving
the originals is a rename, not a copy (§12.9).

### 4.3 Should the official survey releases get their own HATS versions?

Not as native-column mirrors, in v1.

- The spectroscopic surveys are small: APOGEE 0.7M, GALAH 0.9M, LAMOST 12M,
  DESI 6M rows.
- What makes them usable at scale is identity, units and flags. The
  measurement locker supplies that, and it *is* a HATS catalogue.
- Each row keeps `native_file/native_hdu/native_row`, so any native column is
  one lookup away.
- **One exception is worth raising:** the Gaia DR4 AP tables (`ap_rvs`,
  `ap_chem`, `ap_xp`) are missing from `/arc/projects/hats/gaia/`. A HATS
  version there would serve everyone. That tree is the community's, so this
  is the user's call (§14, D10). sensus does not write there.

---

## 5. The measurement schema

One row per published measurement: a catalogue, its native record (a spectrum,
visit, coadd or star) and the pipeline. The same schema serves the
`measurements` table now and the `comparators` table later.

### 5.1 Identity and provenance

| Column | Type | Meaning |
|---|---|---|
| `measurement_id` | int64 | stable hash of (`catalogue_id`, native key); never reused |
| `catalogue_id` | str (dict) | registry key, e.g. `apogee_dr17_aspcap`, `galah_dr4`, `gaia_dr4_gspspec` |
| `survey`, `release`, `pipeline`, `pipeline_version` | str (dict) | as declared in the registry |
| `dependency_group` | str (dict) | family for lineage, e.g. `apogee_spectra`, `lamost_lrs_spectra` |
| `native_id` | str | the catalogue's own object or spectrum id, verbatim (strings; never floats) |
| `native_file`, `native_hdu`, `native_row` | str, int16, int64 | pointer back to L0 |
| `spectrum_id` | str | survey spectrum, visit or coadd key, if any |
| `independence_key` | str | rows that share it are re-analyses of the same photons (see §6) |
| `ra`, `dec` | float64, deg | position as published |
| `pos_epoch` | float32, Julian yr | epoch of that position; null if unknown |
| `pos_source` | str (dict) | `survey`, `gaia_dr2`, `gaia_edr3`, `gaia_dr3`, `2mass`, `input_catalogue`, `simbad`, `unknown` |
| `pub_gaia_id`, `pub_gaia_release` | int64, str | the publisher's claimed Gaia id and its release (DR2/EDR3/DR3/DR4) |
| `gaia_dr4_source_id` | int64 | **ours**, from L2 |
| `dr4_method` | str (dict) | `positional`, `positional_epoch_stable`, `publisher_verified`, `publisher_only`, `none` |
| `dr4_sep_arcsec`, `dr4_n_within`, `dr4_dmag` | float32, int16, float32 | separation at the row epoch; DR4 candidates within the radius; magnitude difference where a band allows it |
| `id_flags` | uint16 bits | `pub_disagrees`, `ambiguous`, `crowded`, `pm_warn`, `unknown_epoch_high_pm`, `merged_dr4`, `split_dr4`, `no_dr4` |
| `gaia_dr3_source_id`, `dr3_relation` | int64, str | derived through `dr4_dr3_neighbourhood`: `one_to_one`, `split`, `merge`, `none`; DR4 ids are kept raw (§10.4) |
| `star_key` | int64 | release-level star key (§5.6) |
| `zensus_ref`, `zensus_refid` | str | set when zensus holds a row for the same spectrum (§5.6) |
| `_healpix_29` | int64 | HATS spatial index |

### 5.2 Labels, units and definitions

Standard labels as wide columns:

| Label | Unit | Definition | Notes |
|---|---|---|---|
| `teff` | K | effective temperature | |
| `logg` | dex (cgs) | surface gravity | |
| `fe_h` | dex | [Fe/H] **from iron lines** (Fe I and/or Fe II) | never filled from [M/H] at normalisation |
| `m_h` | dex | overall metallicity of the model grid | DESI RVSpecFit, LASP and BOSSNet "feh" go here or in `fe_h` per the registry entry, after checking each pipeline's paper **(unverified per pipeline)** |
| `alpha` + `alpha_kind` | dex | `alpha_m` ([α/M], APOGEE), `alpha_fe` (combined [α/Fe]), `mg_fe`, `alpha_m_atm` (atmosphere grid parameter), `ca_fe`, … | never converted between kinds at normalisation |
| `vmic` | km/s | microturbulence | |
| `vbroad` + `vbroad_kind` | km/s | `vsini`, `vbroad` (total broadening), `vmac` | |
| `mass`, `radius` | M☉, R☉ | category 1 (EB, seismic) or 2 | |
| `logl` | dex (L☉) | luminosity | |
| `age` | Gyr | stored linearly; asymmetric errors via p16/p84 | |
| `dist` | pc | | |
| `ext` + `ext_kind` | mag | `a0`, `av`, `ebv`, `ag` | |

**Registry metadata per (catalogue, label):**

- `native_column` and `unit_conversion`;
- `solar_scale`: e.g. Asplund 2009 or Grevesse & Sauval 1998; values per
  survey **unverified**;
- `fe_h_kind`;
- `model_dep` and `data_basis`;
- `grid_edges`: lower and upper grid bounds.

Solar scales are metadata only. Converting them would pretend to a precision
the zero-points do not have. The per-catalogue offsets in §8 absorb them.

**Abundances** go in the long table `abundances`:

```
measurement_id, element, ion (I/II/null), ratio_kind ([X/H] | [X/Fe] | [X/M] | A(X)),
value, err, err_kind, p16, p84, is_limit (none|upper|lower), lte_kind (LTE|NLTE|corr),
n_lines, flag_native, q
```

`multisurvey_abundances.iron_from_global_and_relative` ports here as the only
sanctioned [M/H] + [Fe/M] → [Fe/H] arithmetic. It requires an explicit
reference offset.

### 5.3 Uncertainties

For each label `x`:

| Column | Meaning |
|---|---|
| `x_err` | 1σ as published, or half of (p84 − p16) when only percentiles exist |
| `x_p16`, `x_p84` | published percentiles; null if not given |
| `x_err_kind` | `formal`, `calibrated_by_publisher` (e.g. ASPCAP's empirical errors), `half_p16_p84`, `posterior_std`, `repeat_scatter`, `none` |
| `x_bound` | `none`, `upper`, `lower`: the value is a limit, such as a grid edge or an upper-limit abundance |

Published errors are never rescaled in L1. Rescaling is a calibrated
quantity (λ, τ in §8) and lives in L4.

### 5.4 Flags and quality

**Native flags are kept verbatim.**
- `flag_native_int` (uint64 bitmask, if one exists).
- `flag_native_text` (tokens joined with `|`).
- Per-catalogue native flag columns stay in L1 in full.

**Normalised quality** is set per label as `x_q` (uint8), plus a row-level `q`:

| Code | Meaning | Used in calibration fit | Used in consensus |
|---|---|---|---|
| 0 GOOD | passes the catalogue's documented recommended cuts | yes | yes |
| 1 WARN | usable with caution (low S/N band, mild flag) | no | yes, with the fitted noise |
| 2 CENSORED | value is a bound (grid edge, limit) | as an inequality (v2) | as an inequality (v2); excluded in v1 |
| 3 BAD | the pipeline or documentation says do not use | no | no |
| 4 UNKNOWN | the catalogue publishes no usable flag | no | yes, with outlier fraction ε |

A `q_reason` uint32 bitmask records why a row was not GOOD:

| Reason codes | |
|---|---|
| fit and grid | `low_snr`, `grid_edge`, `pipeline_fail` |
| object type | `binary_flag`, `emission`, `fast_rotator`, `hot_star_outside_valid`, `wd_grid` |
| value checks | `teff_out_of_validity`, `dominant_value` |
| match | `blend`, `id_conflict` |

Rules are ported from MSA code that already encodes them (§12):
- `spectroscopic_survey_quality.py`: Gaia-ESO SFLAGS tokens and bounds;
- `multisurvey_gaia_gspspec.py`: GSP-Spec flag positions;
- `desi_stellar_labels.py`: DESI validity box 4200 ≤ Teff < 6600 K and
  1.8 ≤ log g < 5.5 for the corrected [Fe/H];
- `flag_desi_sp_edges`;
- ASPCAP `STAR_BAD`;
- GALAH `flag_sp`/`flag_sp_fit`.

zensus's **dominant-value gate** is also ported: it fails normalisation if
one value holds more than 20% of a column. This catches sentinels such as
−9999 and −999, and piles at grid nodes.

### 5.5 Spectrum metadata

| Column | Meaning |
|---|---|
| `instrument`, `setup` | e.g. APOGEE-N/S, LAMOST LRS/MRS, GIRAFFE HR10/HR21, UVES 580 |
| `resolution` | R. Per row where it varies, as in Gaia-ESO; otherwise from the registry. |
| `wl_min_nm`, `wl_max_nm` | spectral coverage |
| `snr`, `snr_def` | value, plus a definition from the registry (per pixel at λ, per resolution element, median) |
| `obs_kind` | `single`, `coadd`, `star_level` |
| `mjd`, `mjd_first`, `mjd_last`, `n_visits` | timing |
| `fibre_arcsec` | from the registry: APOGEE 2″, LAMOST 3.3″, DESI 1.5″, GALAH (2dF) 2″ **(check each in the survey papers)** |
| `is_primary` | the survey's own primary or duplicate flag, kept |

### 5.6 Category, basis and keys

- **Classification columns.** `category` (`1`, `2`, `3a`, `3b`, `4`),
  `data_basis` (list) and `role` are stored per row, dictionary-encoded, so
  filters need no join. `model_dep` stays per (catalogue, label) in
  `catalogue_labels.parquet`.
- **The release-level `star_key`.** It is the DR4 source_id where there is
  one. Otherwise it is a negative int64 hash, with the top bit set, of the
  string `lbl:<catalogue>:<native_id>` of the lowest `measurement_id` in its
  positional group.
  - The string matches MSA's existing precedence key in data.md §3.3. MSA's
    split therefore assigns the same role to the same non-Gaia star.
  - Non-Gaia rows are grouped by friends-of-friends at 1″, the rule in
    `master_spectroscopic.group_by_position`.
- **The relation to zensus ids.** zensus has no stable object id, so no id
  can span both projects today. The only shared key that can exist is the
  Gaia DR4 source_id.
- **A proposed zensus change.** zensus could add `gaia_dr4_source_id`,
  filled when a reduced object contains a Gaia row. With that,
  `star_key = gaia_dr4_source_id` joins sensus stars to zensus objects for
  every Gaia star. Non-Gaia objects join by position.
- **Measurement-level links.** sensus rows for spectra that zensus holds
  carry `zensus_ref/zensus_refid`. The refid convention per source, e.g. the
  LAMOST obsid or DESI TARGETID, is **unverified**.
- **Writing zensus inputs.** For the surveys zensus lacks (APOGEE, GALAH,
  RAVE, Gaia-ESO, S5, LAMOST MRS), a sensus normaliser can write a second
  output in zensus's standard schema (`ra, dec, pos_err, zspec = v/c,
  zspec_err, wspec, prob_str = 1, ref, refid, ads`). zensus admits it through
  its own source contract. RVs stay zensus's, and sensus still holds no RV
  column. zensus's integrity gate rejects a median zspec above 30 (km/s left
  in), so the conversion to z is required.

---

## 6. Messiness, source by source

| Source of mess | Concrete handling | Layer |
|---|---|---|
| **Several pipelines per spectrum** (APOGEE: ASPCAP, AstroNN, The Payne, APOGEENet; DESI: RVSpecFit, SP; LAMOST: LASP, CNN, VMP, CaT) | All are stored. They share `dependency_group` and `independence_key`. In the consensus, one **adopted pipeline per group, label and regime** contributes: the one with the lowest fitted floor τ in that regime (§8). The others feed only the conflict diagnostics. | L1, L4/L5 |
| **Successive data releases** re-analysing the same spectra (APOGEE DR17 vs DR19 Astra) | Same group. The latest release is adopted unless the registry pins another. Older ones remain measurements and validation pairs. | registry, L5 |
| **Repeat visits** (LAMOST obsid rows, Gaia-ESO setups, RAVE) | Kept as rows. The within-catalogue combination uses a floor that does not average down: σ² = 1/Σσ_k⁻² + τ_c². Repeats identify the random-error scale λ_c; cross-catalogue overlaps identify τ_c and the offsets. Duplicate rows of the *same* coadd share `independence_key` and count once. | L4 |
| **Zero-points and scale differences** | Per-catalogue maps δ_c fitted on overlaps (§8). | L4 |
| **[M/H] vs [Fe/H]** | Stored in separate columns. Cross-filling happens only through a fitted per-catalogue map. The Salaris relation ([M/H] ≈ [Fe/H] + log(0.638·10^[α/Fe] + 0.362)) is used only as the starting point (prior mean) of that map. | L1, L4 |
| **α definitions** | Stored with `alpha_kind`. v1 calibrates each kind separately and forms no α consensus across kinds (§14, D11). | L1, L4 |
| **Solar scales** | Metadata only; the offsets absorb them. | registry |
| **Grid edges and sentinels** | Sentinels become null (`finalize` already maps −9999 to NaN; StarHorse uses −999). Values at grid edges become CENSORED with `x_bound` set. The dominant-value gate catches the rest. | L1 |
| **Heterogeneous flags** | Verbatim, plus the normalised ladder (§5.4). One documented rule function per catalogue, unit-tested on rows taken from the catalogue. | L1 |
| **Mis-estimated errors** | Never edited in L1. In L4, the noise is fitted as (λ_c·e)² + τ_c(θ)² plus an outlier fraction ε_c, as in MSA's `reddening_sed` noise template. Pull distributions validate it (§8.5). | L4 |
| **Ids: native, DR2, EDR3, DR3, DR4** | The publisher id is stored with its release. Our DR4 id comes from position at the row's epoch. A publisher id is mapped to DR4 (DR2 via DR3's `dr2_neighbourhood`, then `dr4_dr3_neighbourhood`) and compared, raising `pub_disagrees` on mismatch. Known bad cases: GBS ids rounded through float64 (107 of 192 wrong), Willett's constant Gaia id column, AMBRE's DR2 ids. | L2 |
| **Mixed categories** | Category, data basis and role per row. The consensus admits {1, 3a} only. MSA filters on data basis. Structural release gates enforce both (§10.1). | registry, L5, L6 |
| **Compilations duplicating papers** | Per-value bibcode in category 3a. Same star, same bibcode and the same value within tolerance (zensus's `SAME_MEASUREMENT` idea; here 1 K, 0.001 dex) count once. A paper ingested on its own takes precedence over its compiled copy. | L5 |
| **Positions without epochs** (literature, K2) | Epoch-stable match (§7). The row is flagged `unknown_epoch_high_pm` when the candidate moves more than the radius across the plausible epoch range. | L2 |
| **Blends** | Gaia DR4 neighbours within the fibre size (`gaia_dr4.neighbour_features`) mark `blend` and keep the row out of the calibration fit. | L2/L4 |

---

## 7. Identity in detail

1. **Positions and epochs.** Each normaliser declares where its positions
   come from and at what epoch. The master's choices are a starting point to
   recheck per data release:
   - LAMOST 1.5″ at 2015.5;
   - APOGEE and GALAH 1.5″ at 2000.0;
   - BOSSNet 1.0″ at 2015.5.
2. **Match.** Each measurement is left-joined to `hats/gaia/dr4` with
   xmatcher. DR4 candidates are propagated from J2017.5 to the row epoch
   (`--target-epoch`), within a radius set by the catalogue's astrometric
   quality. The `ray-anchor` engine already returns the counts and warnings
   needed (`n_within`, `crowded`, `pm_warn`). The join is partition-local on
   the DR4 HATS partitions.
3. **Unknown epoch.** Apply the master's epoch-stable rule: the best
   candidate must be the same source, within the radius, at every epoch in
   [1990, 2025].
4. **Publisher cross-check.** Map `pub_gaia_id` to DR4 and compare.
   - When they agree: `dr4_method = publisher_verified`.
   - When they disagree: keep the positional match and set `pub_disagrees`.
   - When position finds nothing but the publisher id maps: use
     `publisher_only`, with a flag.
   - Publish the disagreement rate per catalogue as a release gate (§10.1).
5. **DR3 keys.** Publish every `probable_match` relation from
   `dr4_dr3_neighbourhood`, with its type. Do not pick a winner. MSA already
   applies two different rules for two different purposes:
   `gaia_dr4.resolve_dr3_keys` keeps the closest split child for labels;
   `msa_split.dr4_partition` gives split children the parent's role.
   sensus should not hard-code either.
6. **Non-Gaia stars.** Group them as in §5.6.

**Scale.** About 85M rows against 2.0B DR4 sources is partition-local work
in HATS. It is a few CANFAR node-hours **(estimate, unverified)**.

---

## 8. Calibration

### 8.1 The model

For star *i*, catalogue *c*, label ℓ (Teff, log g or [Fe/H] in v1):

```
y_icℓ = x_iℓ + δ_cℓ(x_i, s_ic) + ε_icℓ
ε ~ (1 − ε_c) · N(0, (λ_c e_ic)² + τ_c(θ_i)²) + ε_c · N(0, σ_broad²)
θ = 5040 / Teff
```

- **x_i** is the latent true value per star. It is never a fixed estimate.
  The fit uses its posterior mean *and* variance (EM), which avoids
  regression dilution.
- **δ_c** is a low-order map in (θ, log g, [Fe/H], log S/N). Coupling across
  labels is explicit: the log g map has Teff and [Fe/H] terms.
- **Tiers** follow MSA's `anchored_survey_map.assign_tiers` thresholds:

  | Tier | Overlap stars | Map |
  |---|---|---|
  | offset | < 5,000 | constant |
  | linear | 5,000–50,000 | linear |
  | full | ≥ 50,000 | quadratic + S/N |

  Unlike MSA, the counts are taken **per regime**: dwarfs, giants, hot,
  metal-poor. A catalogue with 400k overlaps among solar-metallicity giants
  and 300 among metal-poor stars gets a full map in the first regime and an
  offset in the second. This is the v8 metal-poor lesson made structural.
- **Noise** is λ_c (scale on the published error), τ_c(θ) (floor) and ε_c
  (outlier fraction). This is the same family as `reddening_sed`'s template,
  (λ·e)² + σ²·exp(s(θ − 0.9)).
- **Fit.** Alternate:
  1. x posteriors, closed form per star given the maps;
  2. weighted least squares for the maps;
  3. maximum likelihood for the noise.

  Student-t or mixture outliers are handled by EM weights. There is no hard
  clipping except a 5σ guard, recorded as a parameter. Only stars with two or
  more independent groups constrain the maps.
- **Within-catalogue error correlations** (Teff–log g–[Fe/H]): diagonal in
  v1. The cross-fitted same-star residual covariances from
  `audit_native_label_covariance.py` are published as metadata. A full 3×3
  Σ_c comes in v2.

### 8.2 The gauge (reference ladder)

A joint offset model is identified only up to one global shift per label.
Anchors fix it.

| Label | Gauge (δ ≡ 0 or offset-only) | Also constraining | Not used to fit |
|---|---|---|---|
| log g | seismic: APOKASC-3 and APO-K2 giants; Willett 2026 (needs its id bug fixed by position); APOKASC dwarfs (Serenelli 2017) | co-natal sequences | Kepler LEGACY and GBS (reserved) |
| Teff | IRFM (colte) on low-reddening stars, E(B−V) < 0.02 **(threshold to set)** | interferometric stars outside GBS, if any are added | GBS (reserved) |
| [Fe/H] | the high-resolution core: MSA's `CORE_PRIORITY` (Bensby 2014, Aoki 2013, Li 2022, Yong 2021/2013, RPA, Roederer 2014, Kirby 2010 high-res, Gaia-ESO, JINAbase, SAGA, PASTEL), with offset-only maps among themselves, constrained by the co-natal terms below | **co-natal constraints:** members of open clusters (HR23) not reserved for ages, and EB21 wide binaries. Equal [Fe/H] within a group identifies each catalogue's Teff and log g trends without any absolute reference. | GC members (VB21), age-benchmark clusters, GBS (reserved in data.md §3.5) |
| α (per kind) | none absolute; v1 publishes per-kind offsets relative to one reference per kind | | |

- **Teff gauge alternative.** If IRFM coverage of the overlap hull is too
  thin, the fallback is APOGEE DR17's Teff. It is itself calibrated to IRFM,
  but it is a pipeline, so this would be a weaker choice (§14, D6).
- **Connectivity check.** Each catalogue in each regime must connect to the
  gauge through the overlap graph. If it does not, its map is not fitted:
  the row is published uncalibrated with `cal_support = disconnected`, and
  it is excluded from the consensus for that label.

### 8.3 Support and extrapolation

Each calibrated value carries `cal_support`:

| Value | Meaning | Error treatment |
|---|---|---|
| `in_hull` | enough overlaps in its (θ, log g, [Fe/H]) bin | as fitted |
| `extrapolated` | outside the hull | the offset-tier map is used, and the error is inflated by \|δ_full − δ_offset\| at the hull boundary |
| `disconnected` | no path to the gauge (§8.2) | not calibrated |

### 8.4 What stays out of the fit

These rows are calibrated and combined, but are not used to fit maps or noise:

- **Binaries.** Gaia DR4 NSS solutions (`dr4_nss_*`), RUWE above a threshold,
  `ipd_frac_multi_peak`, RV variability (DR4 `all_source_rvs` scatter or
  zensus spread), and SB2 or binary flags from the surveys.
- **Blends.** DR4 neighbours within the fibre (§6).
- **Variables.** DR4 `vari_summary` classes with large amplitude.
- **Fast rotators.** `vbroad` above a threshold.
- **Pull outliers.** Pulls above 5σ after convergence (recorded).
- **Anything not GOOD.**
- **Every MSA reserved object** (GBS, GC members, age-benchmark clusters,
  LEGACY, WD+MS).
- **Every star whose MSA split role is not FIT.**
  - data.md requires label-model fitting on FIT stars only. sensus copies the
    `msa-split-v1` hash specification and salt: a pure function with a spec
    hash recorded in the fit manifest. It does not import MSA.
  - This also gives sensus held-out stars for free.

### 8.5 Validation

| Test | Pass criterion (proposed; to set after the first fit) |
|---|---|
| Pulls on held-out (non-FIT) stars, per catalogue pair and regime | NMAD of pulls in [0.9, 1.1] |
| Coverage | 68% interval covers 63–73%; 95% covers 92–97% |
| Leave-one-catalogue-out | predicted offset of the left-out catalogue within 2σ of its fitted offset, for catalogues in the full tier |
| Co-natal dispersion | calibrated [Fe/H] spread in held-out clusters ≤ the fitted noise |
| GBS (reserved) | bias per label within the GBS uncertainties; reported, not fitted |
| Seismic held-out | log g bias < 0.02 dex on held-out APOKASC-3 giants |
| External: SoS DR1/DR2 (and DR3 if obtained) | offsets reported; a disagreement triggers investigation, not a fail |
| Previous release | per-catalogue map changes within stated tolerances, or justified in the release notes |

### 8.6 Versioning without rewriting

This copies zensus's calibration transfer contract.

- **Fit once.** The fit writes `calibration/<cal_version>/params.parquet`
  plus `params_sha256` and `fit_manifest.json`. The manifest records the
  locker hash, the split spec hash, the code sha and the gauge choices.
- **Apply unchanged.** The apply step writes
  `calibrated.parquet (measurement_id, x_cal, x_cal_err, cal_support, w_fit, in_fit)`.
- **Bind.** A release binds one locker hash to one `cal_version`. The
  `calibration_fingerprint_match` gate checks that the applied parameters
  are the archived ones.

---

## 9. Consensus per star

**Rule.** For each star and label, the consensus is the posterior of x_iℓ
under the fitted L4 model, built in four steps:

1. Take GOOD or WARN measurements with `cal_support ≠ disconnected`.
2. Within each catalogue, combine repeats with the floor (§6).
3. Within each dependency group, keep only the adopted pipeline and the
   latest release.
4. Across groups, combine with Student-t or mixture weights.

Single-group stars get a consensus too, flagged `single_family`.

**Output columns per label** (in `stars`):

| Column | Meaning |
|---|---|
| `x`, `x_err` | posterior mean and σ; σ includes the Birge factor √max(1, χ²/dof) |
| `x_chi2`, `x_dof` | consistency of contributors |
| `x_n_groups`, `x_n_meas` | independent families and measurements |
| `x_contrib` | list<int64> of `measurement_id` |
| `x_max_pull` | largest \|pull\| |
| `x_conflict` | true if p(χ²) < 0.001 or max \|pull\| > 4 |
| `x_support` | worst `cal_support` among contributors |
| `x_single_family` | one family only |

No value is dropped for conflict. Conflicts are flagged and inflated.

**Not combined:**
- category 4, ever;
- category 3b, ever;
- category 2 for Teff, log g or [Fe/H];
- category 2 quantities (mass, age, distance, extinction) in v1: stored as
  measurements only;
- GSP-Phot in any spectroscopic consensus;
- reserved objects: they get a consensus, flagged `reserved`, and MSA must
  not train on them;
- CENSORED rows in v1.

**v1 consensus labels:** Teff, log g, [Fe/H]. Per-kind α and [M/H] come in v2.

---

## 10. Releases

### 10.1 Gates (adapted from zensus's 33)

| Stage | Gate |
|---|---|
| config, code | `config_valid`, `code_provenance` (snapshot sha matches), `no_unsanctioned_escape_hatches` |
| sources | `source_contract`: every catalogue has category, data_basis, role, licence, bibcode, dependency_group, units, solar_scale (or explicit `unknown`), flag rule, position epoch rule. Plus `originals_checksums`, all L0 files matching `files.json`. |
| normalisation | `zero_normalization_failures`; `integrity`: dominant value, non-finite, float ids, units sanity (Teff in K not log; log g in dex; [Fe/H] median within ±1) |
| identity | `identity_rates`: DR4 match rate per catalogue ≥ threshold, `pub_disagrees` ≤ threshold, ambiguous ≤ threshold, all against the previous release |
| locker | `row_conservation` (L1 rows = locker rows, per catalogue), `locker_fingerprint_match`, `catalog_integrity_ok` (HATS metadata, partition counts) |
| calibration | `calibration_fingerprint_match`, `calibration_applied`, `gauge_connected` (no voting catalogue disconnected in a regime where it has rows), `holdout_validation` (§8.5 thresholds), `conatal_ok`, `gbs_reported` |
| consensus | **`structural_no_cat4_or_3b`**: no contributor of category 4 or 3b, no non-spectroscopic data basis in Teff, log g and [Fe/H] consensus. `reserved_flagged`. |
| regression | `previous_release_compare`: map and consensus shifts within tolerance or listed in the notes |
| publish | `published_immutable`, `artifacts_bound` (manifest lists every file with sha256) |

### 10.2 Tagging and location

- **Tag.** The tag is the UTC date of the release stamp, `YYYYMMDD`. A second
  release on the same day gets a suffix (`b`, `c`), as in zensus.
- **Contents of `/arc/projects/hats/sensus/<tag>/`:**
  - `sensus_<tag>_measurements/` (HATS, with a 5″ margin);
  - `sensus_<tag>_abundances/`;
  - `sensus_<tag>_stars/` (HATS + margin);
  - `catalogues.parquet` and `catalogue_labels.parquet` (the registry);
  - `calibration/` (params + manifest);
  - `release/manifest.json` + `sha256sums`;
  - `README.md`.
- **Immutability.**
  - Files are read-only after publication.
  - The release is staged under `/arc/projects/astroai/sensus/release/<stamp>/`
    and moved into place with an atomic rename.
  - Nothing is ever edited in place.
- **Who publishes.** MSA's AGENTS.md reserves `/arc/projects/hats` for
  reading, while zensus publishes there by design. sensus follows the zensus
  precedent with one restriction: only a user-run release job writes there.
  Agents stage only (§14, D8).

### 10.3 What MSA consumes

- **Calibrated measurements**: the `measurements` table joined to the
  calibration sidecar, filtered as follows:
  - category ∈ {1, 3a};
  - `x_q` = GOOD;
  - `data_basis ∩ {xp, phot, astrometry} = ∅`;
  - not reserved, for training.

  MSA can keep identity-only maps on top, or none.
- **`stars`**: for QA and as a convenience target.
- **`catalogues.parquet`**: for the data_basis filters.
- **Pinning.** MSA pins `tag` and the sha256 of `release/manifest.json` in a
  config. The reader refuses a mismatch.

### 10.4 The Gaia DR4 transition

- **sensus keys on DR4 from the first build.** DR4 HATS is in place at
  `/arc/projects/hats/gaia/dr4`; nothing needs downloading. DR3 ids are
  derived, not primary.
- **Inputs keyed on old Gaia releases** (DR2, EDR3, DR3 publisher ids) are
  matched by position to DR4 and cross-checked through
  `dr4_dr3_neighbourhood` (§7).
- **pensus** is not built yet. sensus does not wait for it. When pensus
  publishes DR4-keyed photometry, MSA joins the two on the DR4 source_id.
- **zensus** is DR3-era: its stellar source is VizieR I/355. Moving zensus
  to DR4 is zensus's decision. sensus offers its DR4 ↔ DR3 relation table
  and the proposal in §5.6.
- **MSA** keeps its DR3-keyed `msa-split-v1` with `dr4_partition`. sensus
  publishes `gaia_dr3_source_id` and `dr3_relation`, so MSA applies its own
  rule.

---

## 11. Inventory by category

Held means on ARC now: in the master, the label registry, or the age
inventory. "Basis to verify" marks entries whose data basis was not checked
here.

### 11.1 Category 1: survey and primary analyses

**Held:**

| Group | Catalogues |
|---|---|
| APOGEE spectra | ASPCAP DR17; DR19 Astra ASPCAP 0.6.0; AstroNN, The Payne, APOGEENet (data-driven, same family) |
| BOSS spectra | BOSSNet; SLAM; SEGUE SSPP; MaStar |
| GALAH | DR4 |
| LAMOST LRS | LASP (DR12 v2), VMP (Li 2018), CaT (Li 2025) |
| LAMOST MRS | LASP, CNN |
| DESI DR1 MWS | RVSpecFit, SP (FERRE) |
| Gaia RVS | GSP-Spec DR3; DR4 `ap_rvs`, `ap_chem` (registered, not yet in the master) |
| RAVE DR6 | MADERA, GAUGUIN |
| Gaia-ESO | DR5.1 |
| S5 | DR1 |
| PIGS | AAT |
| High-resolution core | Bensby 2014, Aoki 2013, Li 2022, Yong 2013 (program and homogeneous literature re-analysis), Yong 2021, Roederer 2014, RPA (Hansen 2018, Holmbeck 2020, Ezzeddine 2020, Sakari 2018), Placco 2019, Da Costa 2019 (two tables), Aguado 2019, AMBRE FEROS (DR2 ids), Kirby 2010 dSph |
| Seismic | APOKASC-3, APO-K2, Willett 2026 (Gaia id bug), Kepler LEGACY (reserved), Chaplin 2014 |
| 2026 sets | Rix 2026 OB (basis to verify), Shen–Speagle–Ho 2026 abundances (basis to verify) |

**Missing:**

| Status | Catalogues |
|---|---|
| Public now | AMBRE HARPS/UVES; SAGA Local Group; H3; Sreenivas 2026 TESS CVZ seismic (19k); interferometric radii and Teff outside GBS; DEBCat (eclipsing-binary masses and radii); Brewer 2016 (SPOCS) |
| Restricted | LAMOST DR13 |
| 2027 | DESI DR2; 4MOST DR0; SDSS DR21 |
| Contents unverified | SDSS DR20 VACs: BOSS-CLAM, OCCAM-BOSS |

### 11.2 Category 2: prior-model

**Held:**
- StarHorse 2023 spectroscopic (per-survey ages and distances; −999
  sentinel; distances in kpc × 1000).
- Gaia DR3 GSP-Phot and FLAME, read in place from `hats/gaia/dr3`.
- Ages: Xiang 2024 subgiants, APOKASC-3 ages, GALAH DR4 ages (no errors),
  Leung 2023, Martig 2016, HR23 cluster ages.

**Registered but deferred for space:**

| Catalogue | Size |
|---|---|
| StarHorse 2021 | 115 GB |
| Bailer-Jones 2021 | 54 GB |
| Gaia DR4 `ap_xp` (GSP-Phot DR4) | 298 GB |

**On ARC, not ingested:** lamost-kepler-ages, RAVE DR6 BDASP.

**Missing:**
- Ages and clusters: Cantat-Gaudin 2020, Dias 2021, VandenBerg 2013,
  Anders 2023, Stone-Martinez 2024, Sanders & Das 2018, Mackereth 2019,
  NEST 1.3M ages.
- Luminosity, radius and mass: de Laverny 2025 (4.6M, from GSP-Spec plus
  photometry; basis to verify).
- Gyro ages; MINESweeper (SDSS VAC, contents unverified).

### 11.3 Category 3a: compilations of original analyses

| | Catalogues |
|---|---|
| Held | PASTEL 2020, SAGA MW, JINAbase 2021, GBS v3 (reserved; ids fixed at `msa/catalogues/gaia_fgk_benchmarks_v3_dr3ids.parquet`), Kirby 2010 high-res compilation |
| Missing | Hypatia Catalog (abundances of nearby stars); GBS v3 abundances (Casamiquela, Vitali) |

### 11.4 Category 3b: survey recalibrations

| | Catalogues |
|---|---|
| Held | SoS DR1 (DR2 ids, RVs), SoS DR2 |
| Missing | SoS DR3: 10.13M stars, PASTEL-anchored, no α; not downloadable. It would be the best external check of sensus calibration, so ask the authors. |

### 11.5 Category 4: transfers (comparators)

**Held or registered:**

| Group | Catalogues |
|---|---|
| XP | Andrae 2023, Zhang–Green–Rix 2023 (+cov), Zhang & Green 2024 (38 GB, deferred), Ye 2025 FERRE-XP, Gaia-Net 2025, Fallows & Sanders 2024, AspGap 2024, Hattori 2025 (42 GB, deferred), Ardern-Arentsen 2025, Kane 2024, Al-Mannaei 2025, Srivastava 2026, Shi & Huang 2026 (position-keyed), Verberne 2024, XPOB3 2026, All The Stars 2026 (DR4) |
| XP + StarHorse-trained | SHBoost 2024 (AIP, port 9000, CANFAR only) |
| Narrow-band | Pristine DR2 |
| Also read by `qa/competitors.py` | GSP-Phot (C2) and StarHorse (C2) |

**Missing:** Waines 2026 (basis to verify); Das+ Cannon on RVS (category 1
data-driven if confirmed); Du LAMOST AI-ready (basis to verify).

### 11.6 Not sensus

| Item | Home |
|---|---|
| Edenhofer 2024, Bayestar19, Gaia TGE maps, ISM parameters | MSA (fields) |
| `vari_rotation_modulation`, `ap_emission` | later, as flags |
| NSS, `vari_summary`, `all_source_rvs`, `lmc_smc_members` | read in place for exclusion flags |
| `dr4_dr3_neighbourhood`, `gaia_dr4_source` | identity, read in place |
| Gaia DR3 gold samples | used as quality selections, not new measurements |

---

## 12. Code migration from MSA

### 12.1 Principles

1. **What moves:** code that fetches, reads, matches, audits or combines
   *published labels*.
2. **What stays:** code that trains, evaluates, or builds MSA feature
   sidecars (h5 views, feature caches, checkpoints).
3. **Port knowledge, not wiring.** Many label scripts also write MSA h5
   sidecars or attach MSA split roles through `stellar_catalog_jobs.identity_split`,
   `stellar_dataset_views.publish` or `evaluation_feature_lookup`. Their
   *readers and quality rules* move. Their MSA wiring does not.
4. **No MSA commit may break MSA.** Each import that crosses the boundary is
   listed below, with its fix.
5. **Obsolete means "not ported".** Archiving those files in MSA is a
   separate MSA clean-up and is not needed for the split (§12.7).

Verdicts:

| Verdict | Meaning |
|---|---|
| **MOVE** | carried with history into sensus, then adapted |
| **PORT** | carried with history for reference; its reader or rule is rewritten into a sensus normaliser; the MSA copy stays until MSA's clean-up |
| **COPY** | both repos keep a copy for now; the MSA copy goes when MSA reads sensus |
| **STAY** | MSA only |
| **OBSOLETE** | not ported |

The importers below come from `grep` over `src/`, `scripts/` and `tests/`
at `a651e906`.

### 12.2 Package modules (`src/masked_stellar_autoencoder/…`)

| File | Lines | Imported by (in MSA) | Verdict | Notes |
|---|---|---|---|---|
| `data/label_catalogues.py` | 491 | test only | **MOVE** | becomes `sensus.fetch`; keep `check_writable` (refuses `/arc/projects/hats`) |
| `data/gaia_dr4.py` | 151 | `build_reddening_labels_v7.py`, test | **COPY** | sensus needs `neighbour_features`, `resolve_dr3_keys`, partition helpers. Long term, the DR3 ↔ DR4 bridge belongs in xmatcher; then both import it from there. |
| `data/msa_split.py` | 228 | v11 `data.py`, `evaluate_model.py`, `stage_qa_covariates.py`, `build_reddening_labels_v7.py`, tests | **STAY** | sensus re-implements the ~30-line hash from the spec (`SPEC`, `SALT64`, splitmix64) and pins the spec hash. It is a contract, not shared code. |
| `training/master_labels.py` | 1818 | `master_spectroscopic.py`, `run_master_label_census.py`, `build_master_spectroscopic_labels.py`, **`scripts/add_gaia_only_stars.py`**, tests (`test_master_labels`, `test_master_spectroscopic`, `test_label_overlap`, `test_master_label_sidecars`, `test_build_chemistry_sidecars`) | **MOVE** | Splits into `sensus.normalise.vizier`, `normalise.astra`, `fetch.saga/jinabase`, `identity.epoch_stable`. `add_gaia_only_stars.py` uses only `GAIA_TAP` and `_run_upload_job`: copy that ~40-line TAP helper into MSA (`data/gaia_tap.py`) in the cut-over commit. |
| `training/master_spectroscopic.py` | 349 | test only | **MOVE** | record frame, `exact_ids` (refuses floats), FoF grouping, star ids |
| `training/label_overlap.py` | 306 | `run_master_label_overlap.py`, test | **MOVE** | prototype of the sensus calibration diagnostics (K-fold choice of map complexity) |
| `training/multisurvey_abundances.py` | 56 | test only | **MOVE** | explicit [M/H] + [Fe/M] → [Fe/H] arithmetic with a required offset |
| `training/multisurvey_gaia_gspspec.py` | 264 | `multisurvey_gaia_cache_census`, `run_multisurvey_gaia_overlay`, `validate_multisurvey_predictions`, test | **PORT** | GSP-Spec flag positions and p16/p84 handling go into `normalise.gaia_gspspec`; the MSA copy stays with the multisurvey path |
| `training/age_consensus.py` | 1408 | `age_consensus_c0.py`, test | **MOVE** | the C0 age consensus is a label model; it becomes `sensus.ages` after v1 |
| `training/anchor_labels.py` | 182 | **`qa/physical.py`** (lazy import), `build_stopgap_finetune_table.py`, `fix_gbs_dr3_ids.py`, test | **COPY** | sensus needs the seismic and GBS readers. MSA keeps its copy until `qa/physical.py` reads the sensus `reserved` rows. |
| `training/astrometric_vectors.py` | 22 | `stage_tess_k2_gaia_candidates.py`, test | **MOVE** | only user is a moving script |
| `training/common_scale_labels.py` | 329 | `scripts/common_scale_labels.py`, `s1_likelihood_head.py`, tests | **STAY** | needs MSA checkpoints; obsolete once sensus calibration replaces in-network maps |
| `training/stopgap_labels.py` | 141 | `build_stopgap_finetune_table.py`, test | **STAY** | legacy v5–v10 label table |
| `training/irfm_teff.py` | 87 | `qa/physical.py`, `build_stopgap_finetune_table.py`, `predict_fits_rows.py` | **STAY** | MSA QA. sensus reads IRFM Teff as a catalogue (the Teff gauge), not this module. |
| `training/master_label_sidecars.py` | 283 | `build_master_spectroscopic_labels.py`, test | **OBSOLETE** | writes MSA h5 sidecars; the sensus builder drops that step |
| `training/joint_native_labels.py` | 171 | `multisurvey_data`, `multisurvey_overlay`, `remediation_source`, scripts, test | **OBSOLETE** | part of the older multisurvey-joint model path, which still imports it; leave in MSA |
| `training/multisurvey_overlay.py` | 516 | about 20 multisurvey modules, scripts and tests | **OBSOLETE** | same; its quality notes are reviewed when porting the readers |
| `training/multisurvey_census.py`, `multisurvey_collation_census.py`, `multisurvey_gaia_cache_census.py`, `multisurvey_desi_selection.py` | 347 / 231 / 299 / 182 | multisurvey path, `lamost_dr12_source.py`, tests | **OBSOLETE** | `desi_selection` rules are cross-checked against `desi_stellar_labels.py` when porting DESI |
| `training/remediation_source.py`, `survey_expansion_sources.py` | 141 / 210 | remediation and expansion scripts, `qa_updated_benchmarks.py`, tests | **OBSOLETE** | |
| `training/evaluation_feature_lookup.py` | – | many MSA scripts | **STAY** | MSA feature cache |
| `qa/competitors.py` | 334 | `evaluate_model.py`, `stage_qa_covariates.py`, test | **split: PORT the loaders, STAY `compare()`** | The loaders (`read_andrae`, `read_shboost`, `read_starhorse`, `read_gspphot_*`, with k-pop paths) become sensus comparator normalisers. MSA keeps the file unchanged until sensus publishes `comparators`, then swaps the loaders for the sensus reader. |
| `qa/physical.py` | – | MSA QA | **STAY** | later reads sensus `reserved`/gauge rows instead of `anchor_labels` |

### 12.3 Scripts (`scripts/`)

| Group | Files | Verdict | Notes |
|---|---|---|---|
| Master builder | `build_master_spectroscopic_labels.py` (847), `stage_master_survey_files.py`, `run_master_label_census.py`, `launch_master_label_census.py` | **MOVE** | The builder becomes the per-survey normalisers (lamost, desi, apogee, galah, gspspec, bossnet, rave, desi_sp, lamost_mrs_cnn) plus the identity step. Its sidecar step (`master_label_sidecars`) is dropped. The DR3 GSP-Spec reader is changed to calibrated values with flag cuts (§2.1). |
| Overlap | `run_master_label_overlap.py`, `launch_master_label_overlap.py`, `stellar_survey_overlap.py`, `audit_native_label_covariance.py` | **MOVE** / **PORT** | The first two move. `stellar_survey_overlap` and `audit_native_label_covariance` read MSA runs and sidecars, so they are ported as calibration diagnostics. |
| Registry | `label_catalogues.py` (92) + `configs/label-catalogues.yaml` (707) | **MOVE** | merged with the builder's `CATALOGUES` and `VIZIER_SOURCES` into one registry of source contracts |
| Survey readers | `acquire_lamost_dr12.py`, `run_lamost_dr12_source.py`, `gaia_eso_source.py`, `rave_cnn_source.py`, `rave_gauguin_source.py`, `rave_madera_source.py`, `run_rave_cnn_source*.py`, `spectroscopic_survey_quality.py`, `gaia_fem_source_join.py`, `run_gaia_fem_source_join.py` | **MOVE** | Readers and quality rules. The shared helpers in `rave_cnn_source` (`_checked_digest`, `_stat`, `sha256_file`) become `sensus.io`. `gaia_fem_source_join` provides the GSP-Spec [Fe/H] (`fem`) vs [M/H] distinction. |
| Survey readers tied to MSA views | `lamost_dr12_source.py` (imports `evaluation_feature_lookup`, `multisurvey_census`), `desi_stellar_labels.py`, `pigs_stellar_labels.py`, `li2025_labels.py` (import `stellar_catalog_jobs.identity_split`, `stellar_dataset_views.publish`) | **PORT** | Keep the download, parse, unit and flag logic (e.g. DESI's `corrected_feh` validity box). Drop the split and publish wiring. |
| GBS and seismic ids | `fix_gbs_dr3_ids.py` | **MOVE** | sensus's positional identity supersedes it, but it documents the float-rounding fault |
| TESS/K2 identity | `stage_tess_k2_gaia_candidates.py` | **MOVE** | motion-aware matching via xmatcher; feeds seismic catalogues |
| Ages | `build_age_anchor_labels.py`, `age_label_audit.py`, `age_data_audit.py`, `age_metal_poor_check.py`, `age_consensus_c0.py` + `configs/age-catalogues-20261022.yaml` | **MOVE** | the age catalogue inventory and C0 consensus; after v1 |
| Ages tied to MSA views | `stellar_age_cohorts.py` (imports `pristine_quality_views`, `stellar_catalog_jobs`, `stellar_dataset_views`) | **PORT** | keep the StarHorse cohort selection |
| Model-side ages | `run_native_age.py`, `prepare_native_age_pilot.py`, `prepare_apokasc_target_wave.py` (import checkpoints) | **STAY** | |
| Common scale | `common_scale_labels.py` | **STAY** | model-dependent (§2.3) |
| Legacy label table | `build_stopgap_finetune_table.py`, `core_eval_rows.py`, `build_consistency_table.py` | **STAY** | |
| Feature recovery | `recover_remaining_survey_inputs.py`, `add_gaia_only_stars.py` | **STAY** | MSA feature side |
| Multisurvey path | 15 `multisurvey_*_launch_policy.py`; `run_multisurvey_*`; `plot_/report_multisurvey_*`; `validate_multisurvey_predictions.py`; `verify_joint_native_sidecar.py`; `admit_lamost_and_audit_inputs.py`; `replay_frozen_survey_qa.py` | **OBSOLETE** | the older joint-model experiment and its fail-closed launch contracts |
| Sidecar builders | `write_master_label_sidecars.py`, `build_loose_survey_sidecars.py`, `build_chemistry_sidecars.py`, `build_multisurvey_desi_sidecar.py`, `materialize_joint_native_labels.py`, `prepare_joint_native_labels.py` | **OBSOLETE** | |
| Expansion and remediation | `stage_survey_expansion.py`, `stage_rave_native.py`, `census_expanded_six_source.py`, `summarize_remediation_desi_census.py`, `prepare_remediation_source.py`, `audit_remediation_inputs.py`, `qa_updated_benchmarks.py` | **OBSOLETE** | |
| October decision wave | `run_decision_*`, `stellar_catalog_jobs.py`, `run_andrae_full_footprint_census.py`, `compare_expanded_xp_catalogues.py`, `run_catalogue_comparison_validation.py`, `audit_survey_fits_headers.py`, `audit_survey_inventory.py`, `audit_survey_mapping_geometry.py`, `run_full_label_union_qa.py`, `report_full_label_union_qa.py`, `lamost_dr12_network_probe_policy.py`, `run_lamost_dr12_network_probe.py` | **OBSOLETE** | `stellar_catalog_jobs` is still imported by many MSA experiment scripts, so it stays in MSA. Findings worth keeping (e.g. Gaia-ESO epoch sensitivity) go into the sensus registry notes. |

### 12.4 Configs

| File | Verdict |
|---|---|
| `configs/label-catalogues.yaml` | MOVE (into the merged registry) |
| `configs/age-catalogues-20261022.yaml` | MOVE. `tests/test_survey_label_registry.py` reads it, so it moves with that test. |
| New `configs/sensus.yaml` in MSA | holds `tag` and `manifest_sha256` once v1 exists |

### 12.5 Tests

| Verdict | Tests |
|---|---|
| **Move with their code** | `test_label_catalogues`, `test_master_labels`, `test_master_spectroscopic`, `test_label_overlap`, `test_multisurvey_abundances`, `test_gaia_eso_source`, `test_rave_cnn_source`, `test_rave_gauguin_source`, `test_rave_madera_source`, `test_rave_runner`, `test_rave_recovery_runner`, `test_spectroscopic_survey_quality`, `test_gaia_fem_source_join`, `test_gaia_fem_runner`, `test_lamost_dr12_acquisition`, `test_lamost_dr12_runner`, `test_gbs_ids`, `test_astrometric_vectors`, `test_age_consensus_c0`, `test_age_label_audit`, `test_age_data_audit`, `test_age_anchor_bounds`, `test_survey_label_registry` |
| **Port with their readers** (rewritten against the sensus API) | `test_lamost_dr12_source`, `test_desi_stellar_labels`, `test_pigs_stellar_labels`, `test_li2025_labels`, `test_gaia_gspspec_selection`, `test_stellar_age_cohorts`, `test_stellar_survey_overlap`, `test_native_label_covariance` |
| **Copy** | `test_gaia_dr4` (with `gaia_dr4.py`) |
| **Stay in MSA** | `test_msa_split`, `test_msa_split_v1`, `test_common_scale_labels`, `test_stopgap_labels`, `test_evaluate_model`, every model or training test (`test_anchored_multisurvey`, `test_multisurvey_finetune`, `test_age_heads`, …) |
| **Obsolete with their modules** | `test_master_label_sidecars` and `test_build_chemistry_sidecars` import `master_labels`. They must leave MSA in the cut-over commit, or that commit breaks MSA's test suite. Also `test_joint_native_labels`, `test_multisurvey_overlay`, `test_multisurvey_census*`, `test_multisurvey_collation_census`, `test_multisurvey_desi_*`, `test_remediation_*`, `test_survey_expansion_*`, `test_stellar_catalog_jobs`: these stay or go with MSA's clean-up. |

The launch-policy tests (`test_rave_launch_policy`, `test_gaia_fem_launch_policy`,
`test_rave_recovery_launch_policy`, `test_lamost_network_probe`) go with the
obsolete launch contracts.

### 12.6 The MSA cut-over commit

One commit in MSA, made after sensus has the moved files:

- Delete the **MOVE** files and their tests.
- Delete `test_master_label_sidecars.py`, `test_build_chemistry_sidecars.py`,
  `training/master_label_sidecars.py`, `scripts/write_master_label_sidecars.py`
  and `scripts/build_chemistry_sidecars.py`. They import `master_labels`.
- Add `data/gaia_tap.py`, the TAP upload helper for `add_gaia_only_stars.py`,
  and point that script at it. Alternatively, retire the script if v11's DR4
  path no longer needs it **(unverified)**.
- Leave **COPY**, **PORT** and **STAY** files untouched.
- Add `docs/programme/MIGRATED_TO_SENSUS.md`: a table of moved paths → sensus
  paths, plus the sensus commit sha.
- Commit message names the sensus commit.
- **Check:** `pixi run pytest tests/test_pipeline.py -q`, plus a full
  `pytest --co -q` (collection only) to prove that no test imports a removed
  module.

### 12.7 Obsolete code in MSA

- Archiving is not needed for the split. The obsolete files import each
  other, not the moved code, apart from the five handled in §12.6.
- Recommendation: a later MSA clean-up commit that tags the parent
  (`git tag labels-archive-20261218`) and deletes the older multisurvey-joint
  path as one unit (modules, scripts, tests). The tag preserves it.
- An `archive/` directory would keep showing up in grep and in test
  collection.

### 12.8 The thin reader MSA keeps

`src/masked_stellar_autoencoder/data/sensus.py`, about 150 lines, depending
only on `pyarrow` (with `lsdb` optional):

```python
open_release(tag, root="/arc/projects/hats/sensus", manifest_sha256=...) -> Release
    # reads release/manifest.json, checks its sha256 against the pinned value, refuses on mismatch
Release.catalogues() -> pa.Table                       # registry with category, data_basis, role
Release.measurements(labels=("teff", "logg", "fe_h"),
                     categories=("1", "3a"), quality=("GOOD",),
                     exclude_basis=("xp", "phot", "astrometry"),
                     calibrated=True, include_reserved=False,
                     partitions=None) -> pa.Table      # DR4 id, DR3 id + relation, star_key
Release.stars(labels=..., partitions=None) -> pa.Table
```

It is a data contract, not a code dependency. MSA never imports sensus.

### 12.9 How MSA depends on sensus during the transition

- **Until sensus v1 is released:** MSA keeps reading the existing master
  (`runs/master_spectroscopic_labels_20261113_v1/`) and the registry's ready
  copies on ARC, so no code dependency is needed. The originals stay where
  they are until sensus's first locker build succeeds.
- **Moving the originals.** A VOSpace rename moves
  `/arc/projects/astroai/msa/catalogues/labels/*` to
  `/arc/projects/astroai/sensus/originals/`. A `MOVED.md` is left in the old
  directory, with old path → new path and sha256. This is a rename, not a
  copy, so it costs no space. Old MSA run manifests stay resolvable by sha256.
  Files under k-pop paths are read in place and recorded with their sha256;
  they are copied only if their owner may delete them.
- **If MSA must run sensus code before v1**, for instance to rebuild a
  normalised table for an experiment: add sensus as a pixi git dependency
  pinned to a commit in a separate pixi feature, for example `labels`, so
  sensus's dependencies (pyvo, astroquery, lsdb, xmatcher) stay out of
  MSA's default environment.

  ```toml
  [tool.pixi.feature.labels.pypi-dependencies]
  sensus = { git = "https://github.com/astroai/sensus", rev = "<sha>" }
  ```

  This is a fallback only; recommend not doing it.

### 12.10 Where sensus lives, and its history

**Repository.** Recommended: **`astroai/sensus`** as the canonical repo, with
`sfabbro/sensus` created as a *real* GitHub fork. This is the zensus
arrangement: `astroai/zensus` plus `sfabbro/zensus`.

- **For:** sensus publishes a community product into `/arc/projects/hats`,
  as zensus does. A real fork lets `gh pr create --head sfabbro:main` work,
  which fails for torchsky because its fork is not a GitHub fork.
- **Alternative:** start at `sfabbro/sensus` alone, as pensus did, and
  transfer it later. GitHub transfers keep history, so this is cheap too.

**History.** Recommended: **`git filter-repo`** over a plain copy.

- **Why:** the commit messages of these files record why each data decision
  was made: the GBS float ids, the DESI validity box, the Gaia-ESO epoch
  sensitivity, the GSP-Spec flag positions. That is the provenance a
  catalogue product needs.
- **Steps:**
  1. Make a **fresh full clone** of `sfabbro/masked-stellar-autoencoder`.
     The working clone here is shallow (117 commits visible), and filter-repo
     must never run on a working clone.
  2. Build `paths.txt` from the MOVE, PORT and COPY lists, plus historical
     names. Find those with
     `git log --follow --name-status --format= -- <path>` for each file.
  3. `pixi exec -s git-filter-repo git filter-repo --paths-from-file paths.txt`
     (git-filter-repo is believed to be on conda-forge; verify), then
     `--path-rename` into the sensus layout, or a separate layout commit
     afterwards. The latter is simpler and easier to review.
  4. Add `MIGRATED_FROM.md` naming the MSA commit (`a651e906` or the actual
     cut-over parent).
  5. Push to `astroai/sensus` `main`.
- **Licence.** MSA has **no LICENSE file**, so pick one before sensus is
  public. The shallow history shows these files were written in the fork.
  Confirm on the full clone that none came from upstream.
- **If the user prefers simplicity:** do a plain copy, recording the source
  commit and each file's original path in `MIGRATED_FROM.md`. History stays
  readable in MSA at the tagged commit.

**Proposed layout:**

```
sensus/
  pyproject.toml                  # pixi; deps: numpy, pyarrow, polars, astropy, pyvo, astroquery, lsdb, hats-import, xmatcher, torch (calibration)
  configs/catalogues/<id>.yaml    # one source contract per catalogue
  src/sensus/
    registry.py  io.py
    fetch/        # label_catalogues.py, saga/jinabase/vizier fetchers
    normalise/    # apogee, astra, galah, lamost_lrs, lamost_mrs, desi, gaia_gspspec, rave, ges, s5, pigs, vizier, seismic, gbs, …
    quality.py    # normalised ladder + rules
    identity/     # xmatcher DR4 match, epoch-stable rule, dr4↔dr3, non-Gaia grouping
    locker.py     # HATS build
    calibrate/    # latent model, gauge, tiers, validation
    consensus.py
    release/      # gates, manifest, publish (user-run)
    ages/         # later: age_consensus
  tests/
```

Command verbs mirror zensus: `sensus fetch | normalise | match | lock |
calibrate | combine | release | doctor | status`.

---

## 13. Reuse and phased plan

### 13.1 Reuse map

| Need | Reuse | New code |
|---|---|---|
| Fetch with checksums | `label_catalogues.py` (MOVE) | the merged registry schema |
| Survey readers | master builder readers and source scripts (MOVE/PORT) | units, kind, bound and quality columns; calibrated GSP-Spec |
| VizieR, SAGA, JINAbase | `master_labels` fetchers | per-value bibcodes for 3a lineage |
| Identity | xmatcher (sky, epoch, ray-anchor), `choose_matches`, `gaia_dr4.py` | the DR4-first pipeline and publisher cross-check |
| Locker | hats-import / lsdb; zensus locker pattern | schema, row conservation |
| Calibration | `reddening_sed` noise template, `anchored_survey_map` tiers, `label_overlap` diagnostics, `age_consensus` structure | EM latent model, per-regime tiers, gauge graph, validation |
| Consensus | zensus lineage and families | posterior combination, conflict flags |
| Release | zensus gates, publisher, manifest, `MOVED.md` | sensus-specific gates |
| MSA side | – | `data/sensus.py` reader, `configs/sensus.yaml` |

### 13.2 Phases

| Phase | Content | Effort (agent + user review) |
|---|---|---|
| **P0 setup** | create repo; filter-repo migration; merged registry; ARC layout under `astroai/sensus` (no moves yet) | 1–2 days |
| **P1 normalise** | L0/L1 for the 43 master catalogues + DR4 GSP-Spec (`ap_rvs`) + seismic (APOKASC-3, APO-K2, Willett) + GBS; integrity gates; flag rules with tests | ~1 week |
| **P2 identity + locker** | DR4 match of every row; publisher cross-check report; DR3 relation; non-Gaia grouping; `measurements` and `abundances` HATS | ~1 week |
| **P3 calibration v1** | Teff, log g, [Fe/H]; gauges; per-regime tiers; exclusions; validation report | 1–2 weeks |
| **P4 consensus + release** | stars; gates; staging; MSA reader; first tag (published by the user) | ~1 week |
| **P5 MSA cut-over** | MSA commit (§12.6); MSA switches its v11 label input to the sensus tag | 1–2 days |

**Total for v1: about 5–7 weeks.**

**The minimal first release** covers:
- the catalogues in P1;
- three consensus labels;
- per-kind α and [M/H] as measurements;
- abundances for APOGEE, GALAH and Gaia `ap_chem` without consensus.

It needs no new download larger than what is already on ARC.

**Later:**

| Item | Timing |
|---|---|
| α and [M/H] consensus | v2 |
| Full error covariance Σ_c | v2 |
| CENSORED rows as inequalities | v2 |
| vsini | v2 |
| Category-2 quantities with consensus (distance, extinction, mass) | v3 |
| Age consensus (C0 port) | v3 |
| `comparators` table for category 4 and big category 2, once space is settled | after the space decision |
| SoS DR3, if obtainable | when obtained |
| DESI DR2, 4MOST DR0, SDSS DR21 | 2027 |

---

## 14. Open decisions

| # | Decision | Recommendation | Why |
|---|---|---|---|
| D1 | Name | **Keep "sensus"** (s for stars; matches zensus and pensus). Alternatives: **"kensus"** (Kiel-diagram census), "tensus", "stensus". Availability on PyPI and GitHub is unchecked. | it is short and fits the family |
| D2 | Repository home | **`astroai/sensus`**, plus a real fork `sfabbro/sensus` | community product published into `/arc/projects/hats`, like zensus |
| D3 | Carry history | **git filter-repo** on a fresh full clone, then a layout commit | the commit messages record the data decisions |
| D4 | Primary star key | **Gaia DR4 source_id**; DR3 derived with its relation; negative hash of `lbl:<catalogue>:<native_id>` for non-Gaia stars | DR4 is in place; matches MSA's split key strings |
| D5 | RVs of APOGEE, GALAH, RAVE, GES, S5, LAMOST MRS | sensus normalisers **write zensus-format inputs**; zensus admits and owns them; sensus holds no RV column | keeps the scope rule while filling zensus's gap |
| D6 | Teff gauge | **IRFM** on low-reddening stars; APOGEE DR17 Teff only as a fallback; GBS stays reserved | IRFM is semi-direct; GBS must stay independent |
| D7 | Calibration fit sample | **msa-split FIT stars only**, via a copied split spec | data.md rule; gives held-out validation |
| D8 | Release location and publisher | **`/arc/projects/hats/sensus/<tag>/`, written only by a user-run job**; agents stage under `astroai/sensus` | zensus precedent; AGENTS.md keeps agents out of `hats` |
| D9 | Category-4 comparators | **in sensus** (the fetcher moves), in a separate `comparators` table, **after v1** | one home for fetched catalogues; MSA reads one product |
| D10 | HATS versions of official surveys | **No native mirrors**; the measurement locker is the HATS product. **Ask the hats/gaia maintainers** whether DR4 `ap_rvs`, `ap_chem` and `ap_xp` should become HATS under `hats/gaia`. | small surveys gain nothing; the Gaia AP tables would serve everyone |
| D11 | α consensus in v1 | **No**: per-kind measurements and per-kind offsets only | kinds are not interchangeable without a fitted map; no α QA exists (qa.md) |
| D12 | What MSA trains on | **Calibrated measurements**, not the consensus | keeps per-survey noise; MSA's own maps become near-identity |
| D13 | Obsolete MSA code | **Tag, then delete** in a separate MSA clean-up, after the cut-over | the split does not need it; tags preserve history |
| D14 | Originals on ARC | **Rename** `msa/catalogues/labels` to `sensus/originals`, with `MOVED.md`, after P2 succeeds; leave k-pop files in place | no space cost; one owner |
| D15 | Licence | **Choose before publishing the repo** (MSA has none) | required for a public catalogue product |
| D16 | Age consensus | **Move now, port after v1** as `sensus.ages` | it is a label model; v1 focuses on atmospheric parameters |
| D17 | zensus Gaia key | **Propose `gaia_dr4_source_id` in zensus reduce output** (zensus's decision) | the only route to one id across both projects |

---

## 15. Unverified items to check during P1

- **Per-catalogue definitions:** solar scales; which pipelines report [Fe/H]
  versus [M/H]. LASP, RVSpecFit and BOSSNet need checking first.
- **Per-survey constants:** fibre sizes; S/N definitions.
- **Position epochs per release.** The master's choices (LAMOST 2015.5,
  APOGEE and GALAH 2000.0) should be re-derived from each data model.
- **zensus refid conventions** for LAMOST and DESI, so that
  `zensus_ref/refid` links are exact.
- ~~Which DR4 table holds FLAME~~ (checked 18 Dec: `ap_xp` holds `*_flame`
  from XP, `ap_rvs` holds `*_flame_spec`; full column lists of `ap_rvs`,
  `ap_chem`, `ap_xp` and `ap_hot` are in `tests/data/gaia_dr4_ap_columns.json`).
- **Contents of the SDSS DR20 VACs**: BOSS-CLAM, MINESweeper, OCCAM-BOSS.
- **Data bases of several 2026 catalogues:** Rix OB, Shen–Speagle–Ho,
  Waines, de Laverny, Du.
- **git-filter-repo** availability via `pixi exec`.
- **Whether `add_gaia_only_stars.py`** is still on the v11 path.
- **Run-time estimates** for the DR4 match and the calibration fit.

---

## Appendix A. Findings worth knowing

- **zensus has no stable object id.**
  - `cluster_id` is documented as ephemeral.
  - It has no Gaia id and no epoch or proper-motion handling.
  - `hats.properties` names `primary_key=refid`, which is not unique across
    references.
  - So "one id across zensus and sensus" is impossible today without a
    zensus change.
- **zensus has no RV column**, and its stellar spectroscopy is only Gaia DR3
  RVS, LAMOST LRS and the DESI/SDSS redshift compilations. "RVs live in
  zensus" is true for those surveys, not yet for APOGEE, GALAH, RAVE,
  Gaia-ESO or S5.
- **About 99% of the master's survey-record identities are publisher-claimed.**
  Only about 129k of 27.5M staged-survey records were matched by position.
  Known bad publisher ids exist (GBS, Willett, AMBRE DR2).
- **The master's DR3 GSP-Spec rows are uncalibrated** and carry no quality
  cut. The flags are kept as text only.
- **AstroNN and The Payne α:** the error stored is the [Mg/H] error, not the
  propagated [Mg/Fe] error.
- **The 40-entry label registry contains almost no official survey
  releases.** Those live only in the master builder's code.
- **MSA's common scale is learned inside the network.** It is circular, and
  qa.md attributes the metal-poor bias to the label maps.
- **The Gaia DR4 AP tables (`ap_xp`, `ap_rvs`, `ap_chem`) are not in
  `/arc/projects/hats/gaia/`**, although every other DR4 table is.
- **MSA has two deliberate, different DR3 ↔ DR4 rules** for split sources:
  `resolve_dr3_keys` and `dr4_partition`. sensus should publish the raw
  relation, not choose between them.
- **The zensus release step writes into `/arc/projects/hats` by design.**
  MSA's AGENTS.md forbids agents to write there. sensus needs the same
  user-run exception (D8).
- **Repository facts:** the MSA working clone is shallow, so history
  migration needs a fresh full clone. MSA has no LICENSE file.
