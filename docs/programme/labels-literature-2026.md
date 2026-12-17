# Stellar-label literature, 1 Jan – 17 Dec 2026: what is new for MSA

Scope: catalogues and data papers that appeared between 1 January 2026 and
17 December 2026 that could act as **training labels**, **independent
QA/benchmarks**, **competitors**, or **input features** for a model that
predicts stellar properties of every Gaia source from XP spectra, astrometry
and multi-survey photometry.

Already held by the project (not repeated unless something new appeared):
LAMOST DR12 LRS/MRS, DESI DR1, Gaia DR3 GSP-Spec, SDSS DR19/DR20 core pipelines
(ASPCAP, BOSSNet, SLAM, AstroNN, APOGEENet, The Payne), APOGEE DR17, GALAH DR4,
RAVE DR6, Gaia-ESO DR5.1, S5 DR1, PASTEL, SAGA, JINAbase, metal-poor papers,
APOKASC-3, APO-K2, Kepler dwarfs, Gaia FGK benchmarks v3 (Teff/logg),
Hunt & Reffert 2023, El-Badry+2021, StarHorse, SHBoost, Andrae+2023.

## How this was checked

- **Verified**: the arXiv abstract page, Zenodo record or official survey page
  was opened and read in this session. Numbers come from those pages.
- **Partly verified**: seen only in search snippets or secondary pages, or the
  data location was not stated on the page I read.
- **Unverified**: mentioned in a secondary source and not opened. Flagged
  inline.
- arXiv IDs in 2026 use five-digit sequence numbers (e.g. 2611.35137). They
  resolved correctly when opened.
- **Gaia keying.** Unless stated otherwise, every 2026 catalogue below is keyed
  to **Gaia DR3 `source_id`**, or to positions. Gaia DR4 has **new source IDs**.
  Use the DR4 archive table `dr3_neighbourhood` (DR4→DR3 candidates within 2″,
  with a `probable_match` flag; Gaia archive paper arXiv:2612.02808) to move
  DR3-keyed labels onto DR4. The DR4 content paper says to treat the two source
  lists as independent.

---

## 1. Summary table (ranked by overall usefulness to MSA)

| # | Item | Labels | N stars | Keying | Where | Verdict |
|---|------|--------|---------|--------|-------|---------|
| 1 | **Gaia DR4 Apsis** (Creevey+ 2026, arXiv:2612.04802; validation arXiv:2612.04247; FLAME arXiv:2607.00264) | Teff, logg, [M/H], [Fe/H], A0 & multi-band ext., distance, mass, age (GSP-Phot, XP); Teff/logg/[M/H]/[α/Fe] + **21 species** (GSP-Spec, RVS); FLAME L, R, M, age, evol. stage; hot-star, UCD, emission | ap_xp ≈1.0 B; ap_rvs/ap_chem 35.8 M rows (abundances ≈3.3 M); FLAME ≈500 M (XP) + ≈30 M (RVS) | DR4 source_id | Gaia archive (`ap_xp`, `ap_xp_supp`, `ap_rvs`, `ap_chem`, `ap_hot`, `ap_emission`, `ap_class`) | **Competitor and baseline** for every head. GSP-Spec abundances are a **training label** for bright stars. **Input feature** (A0, class probabilities) |
| 2 | **"All The Stars"** (A. Ji, V. Chandra, A. Casey, H.-W. Rix +14; Zenodo v0.6A, 10 Dec 2026) | Teff, logg, [M/H] (all); s2_: Teff, logg, [M/H], [α/M], [C/M], [N/M] (FGKM) | 299,857,172 (G<18) | **DR4 source_id** | Zenodo 10.5281/zenodo.25065851 (34.9 GB parquet, CC-BY) | **Main direct competitor**: XGBoost on DR4 XP, synthetic photometry, CatWISE, 2MASS and dust maps, trained on SDSS-V, SAGA/JINAbase, H3 and El-Badry wide binaries, i.e. largely our label set. Compare head-to-head. Paper "forthcoming" |
| 3 | **Survey of Surveys DR3** (Avdeeva, Pancino+ 2026, arXiv:2611.07936, subm. A&A) | Teff, logg, [Fe/H], internal and externally calibrated (PASTEL-anchored), with percentile bounds; no [α/Fe], no RV | 10.13 M (6.10 M high quality; 3.69 M [Fe/H]-optimised) | `gaia_dr3_source_id` | SSDC gaiaportal.ssdc.asi.it/SoS and CDS | **Training label** (homogenised across APOGEE, GALAH DR4, LAMOST LRS/MRS, Gaia RVS, RAVE, DESI DR1, GES, SEGUE). Highest-value new label set for Teff/logg/[Fe/H] |
| 4 | **Gaia DR4 RVs and NSS** (Brown+ arXiv:2612.06191; epoch RV arXiv:2612.04042; NSS arXiv:2612.04623, 2612.07386) | Mean RV and line broadening; epoch RVs; orbits; multiplicity | RV 250 M entries, **84.7 M flagged valid**; `rvs_two_body_orbit` 639 k; `nss_two_body_orbit` 5.9 M; `nss_multiplicity` 229 M; `nss_masses` 4.3 M | DR4 source_id | Gaia archive | **Training label** (RV head; binarity flag/head). RV validation papers are "expected 2027". APOGEE comparison shows an RV–metallicity trend of ≈0.15 km/s per dex |
| 5 | **SDSS DR20 new VACs** (released July 2026; DR20 paper arXiv:2607.26149) | BOSS-CLAM Teff/logg/[Fe/H]/[α/M] (Medan+); MINESweeper halo [Fe/H], [α/Fe], distances (Chandra+); K/M subtypes and Hα (Galligan & Lépine); gyro ages ~7.4 k (Lu & Bouma); OCCAM-BOSS | ~1.2–1.5 M BOSS stars in DR20 | Gaia DR3 (SDSS-V target catalogue) | sdss.org/dr20 VAC pages | **Training labels**. Check that these VACs, not only the core Astra pipelines, are in our DR20 ingest |
| 6 | **Rix+ 2026, ~65 k OB stars from SDSS-V** (arXiv:2611.35632, subm. AAS) | Teff, logg, A_V, R_V, vsini, spectrophotometric distance; isochrone M, age, L | 64,613 (Teff>10 kK) | Gaia DR3 | Zenodo 10.5281/zenodo.23913922 | **Training label** for the hot-star regime, which our label set lacks |
| 7 | **Shen, Speagle & Ho 2026**, homogeneous Transformer labels (arXiv:2604.25786, subm. ApJ) | Teff, logg, [Fe/H], **20 element abundances**, distances, ages on one scale from APOGEE DR17, GALAH DR3, DESI DR1 and Gaia RVS | "millions" (N not stated in abstract) | Gaia DR3 (expected) | Zenodo 10.5281/zenodo.19830515 | **Training label** (cross-survey-consistent abundances) and a **competitor** for the abundance heads |
| 8 | **Willett+ 2026**, asteroseismic ages for 17 k giants (arXiv:2602.06870, MNRAS 550) | Age, mass (PARAM), Rg, Zmax, reliability flags | >17,000 | Gaia DR3 | Zenodo 10.5281/zenodo.18417071 | **Training label** for age and mass (Kepler+K2+TESS on one scale). Complements APOKASC-3 and APO-K2 |
| 9 | **Sreenivas+ 2026**, TESS CVZ red giants (arXiv:2604.00498, MNRAS 548) | νmax, Δν, RGB/CHeB state, M, R | 19,151 (M, R for 10,298) | TIC → Gaia DR3 | Paper tables; catalogue location not stated | **Training label** (mass, radius, evolutionary state). Southern and northern CVZ, so new sky coverage |
| 10 | **TESS All-Sky Rotation Survey, TARS** (Boyle, Bouma & Mann 2026, arXiv:2603.05586, acc. ApJS) | Prot (≈93% rotation) | 1,046,317 (<500 pc, T<16) | TIC (Gaia DR3 via TIC) | Zenodo (catalogue) and MAST HLSP | **Training label** for a rotation/activity head; gyro-age input |
| 11 | **Gaia DR4 magnetic-activity census** (Distefano+ 2026, arXiv:2612.02744) | Photometric Prot, activity cycles, flares | 17.0 M Prot; 3.1 M cycles; 89 k flares | DR4 source_id | Gaia archive (`vari_rotation_modulation` 18.2 M rows) | **Training label / QA** for rotation and activity |
| 12 | **Gaia FGK Benchmark Stars v3 abundances**: Casamiquela+ 2026 (A&A 705, A167; α and Fe-peak, 13 species), Vitali+ 2026 (arXiv:2605.23786; A&A 713, A219; n-capture) | Reference abundances, spectral library | 192 GBSv3 (202 spectra) | names → Gaia DR3 | A&A/CDS | **Benchmark / QA**. We have the v3 Teff/logg. Add these abundances |
| 13 | **Boin+ 2026, NEST isochrone ages** (arXiv:2603.09540; A&A 708, A215) | Ages from 5 grids (BaSTI, MIST, PARSEC, Dartmouth, SYCLIST) | 1.3 M (LAMOST DR10, GALAH DR3/DR4, APOGEE DR17) | Gaia DR3 | Released with the NEST package and web interface (URL not on abstract page) | **Training label** (age, with a grid-systematics spread) or **competitor** |
| 14 | **Waines, Weeks & Van Eylen 2026**, 717,807 TESS FGK (arXiv:2603.29817; MNRAS) | Isochrone Teff, R, M, age (Gaia DR3 based) | 717,807 | Gaia DR3 / TIC | VizieR J/MNRAS/551/G1593 | **Competitor / QA** for dwarf/subgiant mass, radius and age. Derived from Gaia inputs, so not independent |
| 15 | **de Laverny+ 2026**, GSP-Spec extinctions, L, R, M (arXiv:2606.03541; A&A in press) | E(BP−RP), A_G, L, R, M (model-free) | 5.6 M input; 4.6 M with errors; 1.5 M high-quality | Gaia DR3 | Not stated on abstract page (expect CDS) | **Training label** for extinction and radius. A DR4 version (5–6× more stars) is announced |
| 16 | **Srivastava, Niedzielski & Smiljanic 2026**, XP [Fe/H] (arXiv:2607.18707; A&A 714, A59) | [Fe/H] from XP-derived features | Trained on 1.20 M LAMOST DR10 stars; applied to all XP | Gaia DR3 | Zenodo (DOI not on abstract page) | **Competitor** (MAE 0.052 dex on LAMOST, 0.066 GALAH DR4, 0.068 APOGEE) |
| 17 | **Pristine DR2** (Yuan+ 2026, arXiv:2610.20714; acc. A&A) | Photometric [Fe/H] (CaHK) | ≈15 M FGK; >200 k VMP, 6.5 k EMP candidates | Gaia DR3 | Zenodo 21092750 | **Input feature** (CaHK photometry) and **QA** for the metal-poor tail |
| 18 | **J-PLUS DR4 stellar parameters** (Hidalgo-Pinilla+ 2026, arXiv:2611.35137; subm. A&A) | Teff, logg, [Fe/H], [α/M] with covariances (trained on LAMOST MRS DR12) | 14.6 M (≈5 M recommended) | Gaia DR3 (expected) | Not stated (catalogue "released") | **Competitor** (photometric). J-PLUS 12-band photometry is a candidate **input feature** |
| 19 | **XPOB3** (Laroche, Speagle & Drout 2026, arXiv:2612.24882) | OB classification and parameters from XP and 3D dust | 1,035,489 OB stars (6.79 M fitted) | Gaia DR3 | Zenodo 10.5281/zenodo.25023736 | **Competitor / QA** for hot stars |
| 20 | **Gaia DR4 star clusters** (Gaia Collab., Castro-Ginard+ 2026, arXiv:2612.03738) | Memberships, mean RV, Bayesian isochrone ages, [M/H] gradient | RV for 4,119 OCs; 2,199 OCs in the metallicity gradient; 131 GCs | DR4 source_id | Gaia archive (performance-verification tables) | **Benchmark / QA** (cluster ages and metallicities); possibly cluster-membership labels |

---

## 2. Gaia DR4: what it changes for us

Released 2 December 2026, 66 months of data
([ESA DR4 page](https://www.cosmos.esa.int/en/web/gaia/data-release-4),
[DR4 content table](https://www.cosmos.esa.int/web/gaia/dr4),
Brown+ 2026, [arXiv:2612.06191](https://arxiv.org/abs/2612.06191), accepted A&A).
Verified row counts from the ESA content page:

| Product | Table | Rows | Use for MSA |
|---|---|---|---|
| Mean XP coefficients | `xp_continuous_mean_spectrum` | 1,824,229,813 (22 TB) | **Primary input** (supersedes DR3 XP) |
| Epoch XP | `xp_epoch_spectrum` | 121 B (119 TB) | Variability / binarity features (future) |
| GSP-Phot | `ap_xp` / `ap_xp_supp` | 999,939,280 / 998,978,501 | Competitor and baseline; A0 as a feature |
| GSP-Spec + abundances | `ap_rvs` / `ap_chem` | 35,825,564 each | **Label** for G≲15.3 (21 species; new: Na, Al, P, Cl, K, Sr, Sm, Hf) |
| Hot stars (ESP-HS) | `ap_hot` | 13,045,699 | Label/QA for 7.5–50 kK (now with [Fe/H], R0, RV) |
| Emission (ESP-ELS/CS) | `ap_emission` | 42,249,078 | Activity / Hα labels |
| Classification | `ap_class` | 1,791,382,242 | Feature or filter (6 DSC classifiers) |
| RV, broadening | `all_source_rvs` | 312,247,580 (250 M with RV; 84.7 M valid) | **RV label** |
| Epoch RV | `rvs_epoch_parameters_single` | 6.9 B | Binarity labels |
| Mean RVS spectra | `rvs_mean_spectrum` | 250,022,127 | Optional second modality |
| NSS | `nss_two_body_orbit` 5.9 M; `nss_acceleration_astro` 3.4 M; `nss_resolved_pair` 22.8 M; `nss_multiplicity` 229 M; `nss_masses` 4.3 M | — | **Binarity / multiplicity labels** |
| Rotation | `vari_rotation_modulation` | 18,237,848 | Rotation label |
| Synthetic photometry | `synthetic_photometry_gspc` | 566,546,415 | Feature (GSPC-DR4, arXiv:2612.05304) |
| ISM | `interstellar_medium_params` | 1,272,138 | DIB / 3D ISM; TGE map now at HEALPix level 11 |
| DR3↔DR4 | `dr3_neighbourhood` | — | **Required** to move DR3-keyed labels to DR4 |

Key points from the Apsis papers (arXiv:2612.04802 HTML read in part;
arXiv:2612.04247 abstract):

- GSP-Phot now gives [M/H] and [Fe/H], mass, age and extinction in more bands,
  for about 1 B stars (G<20).
- FLAME drops the DR3 solar-metallicity prior, so masses and ages cover all
  metallicities. It provides about 500 M results from XP and about 30 M from RVS
  ([arXiv:2607.00264](https://arxiv.org/abs/2607.00264), A&A 714, A344).
- Module-to-module offsets are about 100 K in Teff, under 0.1 dex in logg and
  about 0.1 dex in metallicity. Masses, radii and ages are "broadly consistent"
  with external constraints.
- The MSC module (unresolved binaries) is **not** in DR4.
- Most APs come from mean spectra, so APs for variable stars and non-single
  stars need care.
- Several key validation papers are listed as "expected 2027": RV validation,
  RV outlier ML, line-broadening validation, mean RVS spectra and the BP/RP
  preprocessing paper. The GSP-Spec DR4 paper is listed with no arXiv ID yet.
  Source: [DR4 papers page](https://www.cosmos.esa.int/web/gaia/dr4-papers).

Verdict: DR4 XP replaces DR3 XP as the input. GSP-Spec DR4 is the largest new
homogeneous abundance label set for bright stars, about 6× the DR3 sample.
GSP-Phot and FLAME DR4 are the baseline every MSA head must beat. NSS and epoch
RVs make a binarity head feasible.

---

## 3. Atmospheric parameters, metallicity and abundances

### 3a. New training-label sets (ranked)

1. **Survey of Surveys DR3** ([arXiv:2611.07936](https://arxiv.org/abs/2611.07936)).
   Verified (HTML read).
   - About 10.13 M stars with Teff, logg and [Fe/H] on an internal
     APOGEE/GALAH/LAMOST-LRS scale, plus an external PASTEL-anchored
     calibration (`teff_cal`, `logg_cal`, `feh_cal`, with `_lo`/`_hi` bounds).
   - Columns: `sos_id`, `gaia_dr3_source_id`, `high_quality`, `feh_quality`.
   - Inputs: APOGEE DR17, GALAH DR4, LAMOST LRS and MRS, Gaia RVS, RAVE DR6,
     DESI DR1, GES DR5, SEGUE.
   - Calibrating GALAH and LAMOST onto the APOGEE scale cuts their median Teff
     offset from 44.5 K to 6.2 K.
   - No [α/Fe] and no RV. RVs were covered by SoS-I (Tsantaki+ 2022, 11 M
     stars).
   - SoS-II (Turchi+ 2025, A&A, [arXiv:2507.05901](https://arxiv.org/abs/2507.05901),
     about 23 M stars from SDSS/SkyMapper photometry with ML) is 2025, so
     outside this window, but it is a competitor worth noting.
   - Verdict: **primary training label** for Teff, logg and [Fe/H]. It replaces
     our own ad-hoc cross-survey offsets, or at least checks them.

2. **SDSS DR20 BOSS VACs** ([DR20 VAC list](https://www.sdss.org/dr20/data_access/value-added-catalogs/),
   [DR20 paper arXiv:2607.26149](https://arxiv.org/abs/2607.26149)). Partly
   verified.
   - BOSS-CLAM (Medan+): Teff, logg, [Fe/H], [α/M].
   - MINESweeper for BOSS halo stars (Chandra+ 2026): [Fe/H], [α/Fe],
     distances. Validated against clusters and high-resolution surveys.
   - Galligan & Lépine: K/M dwarf subtypes, Hα, metallicity calibration.
   - OCCAM-BOSS.
   - The APOGEE side is unchanged from DR19. New APOGEE data are expected in
     DR21.
   - Verdict: **training labels**. Make sure CLAM and MINESweeper are ingested,
     not only BOSSNet and SLAM.

3. **Rix+ 2026, 65 k SDSS-V OB stars** ([arXiv:2611.35632](https://arxiv.org/abs/2611.35632)).
   Verified. Teff, logg, A_V, R_V, vsini, distance; isochrone M, age, L.
   Zenodo 23913922. Verdict: **training label** for hot stars.

4. **Shen, Speagle & Ho 2026** ([arXiv:2604.25786](https://arxiv.org/abs/2604.25786)).
   Verified abstract.
   - A Transformer trained jointly on APOGEE DR17, GALAH DR3, DESI DR1 and Gaia
     RVS DR3, so labels are on one scale: Teff, logg, [Fe/H], 20 abundances,
     distance and age.
   - Reported precision: 18 K / 0.04 / 0.015 dex on APOGEE spectra; 51 K /
     0.09 / 0.04 dex on DESI spectra.
   - Data on Zenodo 19830515.
   - Verdict: **training label** for abundances (cross-survey consistent), and
     a **competitor**.

5. **Das+ 2026, GALAH-trained Cannon on Gaia RVS** ([arXiv:2606.04567](https://arxiv.org/abs/2606.04567);
   MNRAS 550). Verified.
   - 357,415 giants.
   - Labels: Teff, logg, vsini, [Fe/H], [Ca/Fe], [Si/Fe], [Ni/Fe], [Ti/Fe],
     [Zr/Fe], [Ce/Fe], [Nd/Fe].
   - VizieR J/MNRAS/550/G1142.
   - Verdict: **training label** for n-capture elements (Zr, Ce, Nd) in giants.
     Use with care: it is a Cannon transfer trained on only 2,747 stars.

6. **LAMOST DR13 v1.0** ([NADC record](https://nadc.china-vo.org/res/r103329/);
   [CAS news, 26 Mar 2026](https://lssf.cas.cn/en/news/nu/202603/t20260326_5105185.html)).
   Verified.
   - 13.47 M LRS and 17.35 M MRS spectra; about 12.94 M stellar-parameter
     entries.
   - The NADC breakdown lists about 8.98 M AFGK, 0.99 M M-type and 3.96 M MRS
     rows. These do not reconcile with the 12.94 M figure.
   - **Released only to domestic astronomers and international collaborators.**
     No public date was found.
   - Verdict: **future training label**. Not usable now unless we have
     collaborator access.

7. **Du, Luo+ 2026, LAMOST DR11 "AI-ready" dataset** (ApJS 285; NADC DOI
   10.12149/101853). Partly verified (NADC and search snippets).
   - 91,542 AFGK stars and 111,417 spectra.
   - Labels: Teff, logg, [Fe/H] down to −3.8, [α/M], mass, M_G.
   - Verdict: **QA / label** subset.

8. **Stefanov+ 2026, HARPS/HIRES/CARMENES hosts** ([arXiv:2608.17734](https://arxiv.org/abs/2608.17734);
   PASP 138, 084201). Verified.
   - 5,533 single stars with Bayesian MIST/PARSEC Teff, M, R, logg; empirical
     relations for M dwarfs.
   - Verdict: **QA** for bright dwarfs. The parameters are model-based.

9. **LAMOST MRS multiplicity, Han+ 2026** (ApJS 284, 5; VizieR J/ApJS/284/5).
   The search snippet also lists a LAMOST DR11 SB1 catalogue (Ye+ 2026) in the
   same entry. The ReadMe returned 404, so this is unverified. See §6.

### 3b. Competitors (XP- or photometry-based label catalogues), ranked

1. **"All The Stars"**, Ji+ 2026 ([Zenodo 25065851](https://zenodo.org/records/25065851)).
   Verified.
   - Scope: 299.9 M DR4 sources with G<18.
   - Step 1: Teff, logg, [M/H] for all stars. Step 2: Teff, logg, [M/H],
     [α/M], [C/M], [N/M] for FGKM stars.
   - Inputs: DR4 XP (106 coefficients), 31 synthetic bands, CatWISE, 2MASS,
     parallax, SFD/3D/Bayestar/DECaPS dust.
   - Training labels: DR19 ASPCAP, DR20 MINESweeper, DR20 OB (Rix), DR20
     M subdwarfs, APOGEENet/BOSSNet for hot stars, HotPayne, SAGA/JINAbase,
     H3 MINESweeper and El-Badry+2021 wide binaries.
   - Paper forthcoming; DR21 update planned.
   - **This is the closest competitor to MSA and should be the headline
     comparison.** It also shows that H3 labels are in the standard label mix.
     We do not list H3 among our labels.

2. **Gaia DR4 GSP-Phot** (§2).

3. **Srivastava+ 2026 XP [Fe/H]** ([arXiv:2607.18707](https://arxiv.org/abs/2607.18707), A&A 714, A59).
   Verified. Trained on LAMOST DR10 labels. Treat as a lower bound below
   [Fe/H] ≈ −2.5.

4. **J-PLUS DR4 photometric parameters** ([arXiv:2611.35137](https://arxiv.org/abs/2611.35137)).
   Verified. 14.6 M stars with Teff, logg, [Fe/H] and [α/M], trained on LAMOST
   MRS DR12.

5. **Shi, Huang+ 2026**, XP filter-design metallicities ([arXiv:2604.21385](https://arxiv.org/abs/2604.21385), acc. AJ).
   Verified. About 14.5 M metal-poor stars and more than 10 k candidates with
   [Fe/H] < −4. The catalogue location is not on the abstract page.

6. **XPOB3** ([arXiv:2612.24882](https://arxiv.org/abs/2612.24882)). Verified.
   1.04 M OB stars. Zenodo 25023736.

7. **Zhang, Bu+ 2026**, generalist transformer for XP mass and age
   ([arXiv:2603.03732](https://arxiv.org/abs/2603.03732)). Verified abstract.
   Trained on APOGEE DistMass; no catalogue release mentioned. Method
   competitor only.

8. Partly verified, outside the window or method-only:
   - "The dawn is quiet II", Chen+ ([arXiv:2511.18901](https://arxiv.org/abs/2511.18901),
     v2 Mar 2026, OJAp) compares 10 XP metallicity catalogues in the VMP tail.
     Useful **QA** reading.
   - arXiv:2610.15007 uses AspGap XP [α/M] for disc structure.

### 3c. Benchmarks and QA

- **GBS v3 abundances.**
  - Casamiquela+ 2026, A&A 705, A167 (January 2026): 13 α and Fe-peak species
    for 192 GBSv3 stars, plus a 202-star spectral library. Partly verified; the
    A&A page returned 403 and the details come from IAC listings and search
    snippets.
  - Vitali+ 2026, n-capture elements ([arXiv:2605.23786](https://arxiv.org/abs/2605.23786),
    A&A 713, A219). Verified.
  - Verdict: **benchmark**. We have the v3 Teff and logg; add these abundances.
  - No v4 was found.
- **Metal-poor eclipsing binaries**, Rowan+ 2026 ([arXiv:2609.19248](https://arxiv.org/abs/2609.19248),
  subm. PASP). Verified. 15 EBs (30 stars) with [M/H] ≲ −0.5 and M, R to <1%,
  plus a 621-star empirical M–R sample. **Benchmark** for mass and radius at low
  metallicity.
- **DEBCat** had 387 systems on 10 Sep 2026 (cited in
  [arXiv:2611.28229](https://arxiv.org/abs/2611.28229); not opened).
  **Benchmark** for mass and radius.
- Interferometry: no 2026 CHARA/VLTI angular-diameter catalogue was found.
  NPOI 145 stars (J/AJ/169/293) is AJ volume 169, i.e. **2025**.
- Mittal & Roederer, 311 metal-poor stars, high-resolution, 14 species
  (J/AJ/169/172), is also AJ volume 169, so probably **2025**. Not verified.
  **Benchmark / label** for the VMP regime if we do not already have it.

---

## 4. Ages, masses, radii, evolutionary state

Ranked:

1. **Willett+ 2026**, 17 k Kepler/K2/TESS seismic ages ([arXiv:2602.06870](https://arxiv.org/abs/2602.06870); MNRAS 550).
   Verified. Age, mass, flags. Zenodo 18417071. **Training label.**
2. **Sreenivas+ 2026**, 19,151 TESS-CVZ giants ([arXiv:2604.00498](https://arxiv.org/abs/2604.00498); MNRAS 548).
   Verified. νmax, Δν, RGB/CHeB, M and R (10,298 stars). **Training label**
   for M, R and evolutionary state. Catalogue location not stated on the
   abstract page.
3. **Gaia DR4 FLAME** ([arXiv:2607.00264](https://arxiv.org/abs/2607.00264)). Verified.
   About 500 M (XP) and 30 M (RVS) sources with L, R, M, age and stage.
   **Competitor / baseline.**
4. **Boin+ 2026, NEST** ([arXiv:2603.09540](https://arxiv.org/abs/2603.09540); A&A 708, A215).
   Verified. Isochrone ages for 1.3 M stars from 5 grids. **Training label with
   model systematics** (the grid spread is a useful uncertainty).
5. **Lu & Pinsonneault 2026**, kinematic ages for 1.5 M LAMOST subgiants and
   giants ([arXiv:2607.22309](https://arxiv.org/abs/2607.22309), subm. AJ).
   Verified. Ensemble ages, about 2 Gyr typical uncertainty. **QA**
   (population-level, independent of isochrones). No catalogue location given.
6. **Waines+ 2026**, 717,807 TESS FGK stars ([arXiv:2603.29817](https://arxiv.org/abs/2603.29817)).
   Verified. VizieR J/MNRAS/551/G1593. **Competitor / QA.**
7. **de Laverny+ 2026**, GSP-Spec L, R, M ([arXiv:2606.03541](https://arxiv.org/abs/2606.03541)).
   Verified. Model-free R and M for 4.6 M stars, validated against
   interferometry and seismology. **Training label** for radius.
8. **Casali+ 2026**, [C/N]–age calibration on 9,122 Kepler giants
   ([arXiv:2609.21928](https://arxiv.org/abs/2609.21928), acc. MNRAS). Verified.
   No catalogue release stated. Gives a **chemical-clock recipe** to turn our
   APOGEE/SDSS-V [C/N] into age labels.
9. **MWM gyrochronology ages** (Lu & Bouma, DR20 VAC, about 7,400 GKM dwarfs).
   **Training label** for dwarf ages, which our label set lacks.
10. **"The Age Machine"**, Valle+ 2026 ([arXiv:2612.16297](https://arxiv.org/abs/2612.16297),
    acc. A&A). Verified. A tool for main-sequence/subgiant ages from Gaia DR3
    and GSP-Phot; no catalogue stated. Method competitor.
11. **TESS "Luminaries"** follow-up, Panetier+ 2026
    ([arXiv:2605.14713](https://arxiv.org/abs/2605.14713); not opened). 196
    bright main-sequence/subgiant oscillators. **Benchmark** for dwarf seismic
    ages.
12. **PLATO tPIC2.2 for LOPS2** (Montalto+ 2026, [arXiv:2604.03369](https://arxiv.org/abs/2604.03369);
    M dwarfs: Prisinzano+ A&A 706, A207). Partly verified. Teff, R, M from
    Gaia DR3 photometry and 3D ISM for about 200 k FGK/M dwarfs. **Competitor /
    QA**, not independent.

---

## 5. Distances, extinction, dust maps

- **de Laverny+ 2026** (above): E(BP−RP) and A_G for 4.6 M stars. **Training
  label** for extinction. A DR4 version is planned.
- **Gaia DR4 GSP-Phot** extinction in several bands for about 1 B stars; the
  TGE 2D map is now at HEALPix level 11. **Input feature / baseline.**
- **Zhang, Chen+ 2026**, face-on Galactic-plane dust density ([arXiv:2607.06016](https://arxiv.org/abs/2607.06016),
  acc. AJ). Verified. 10/50/100 pc resolution out to about 7 kpc,
  |Z| < 25 pc only. Maps are said to be public; the URL is not on the abstract
  page. **Input feature** (prior) for the plane.
- **Barbillon+ (SF2A 2026)**, 2D/3D GSP-Spec extinction maps within about
  2 kpc. Abstract only; not verified further.
- **Rix+ 2026 OB**: A_V and R_V for 65 k hot stars. **Label** for R_V
  variation.
- No 2026 Edenhofer/Green/Zucker/Vergely map update was found. Edenhofer+ 2024
  and Zhang & Green 2025 (extinction-curve map) remain the references. A
  Gaia DR3 + LAMOST DR11 extinction catalogue appears in a B2FIND listing;
  year and authors were not verified.

---

## 6. Radial velocities, binarity, multiplicity

1. **Gaia DR4 RVs** (§2): 84.7 M valid mean RVs; 1.3 B epoch RVs to
   G_RVS ≈ 14; line broadening. **Training label.**
2. **Gaia DR4 NSS**: 5.9 M astrometric/combined orbits, 639 k SB1/SB2 RVS
   orbits, 229 M multiplicity entries, 4.3 M NSS masses, 22.8 M resolved pairs.
   Papers: arXiv:2612.04623 (astrometric binaries), 2612.07386 (SB1 and
   multiples), 2612.06171 (brown-dwarf desert), 2612.05719 (resolved pairs).
   **Training label** for a binarity head and **QA** for mass.
3. **Zhao+ 2026** ([arXiv:2612.09075](https://arxiv.org/abs/2612.09075)).
   Verified. Combines about 35 M multi-epoch RVs from LAMOST, GALAH, DESI,
   RAVE, SDSS and APOGEE with DR4 NSS. Release of the combined RV table is not
   stated. **QA**; the RV compilation would be valuable if released.
4. **LAMOST MRS DR10 spectroscopic multiples** (Han+ 2026, ApJS 284, 5), and
   LAMOST DR11 SB1 (Ye+ 2026, same VizieR listing). Snippet only; the ReadMe
   URL returned 404. The MESS SB2 algorithm paper ([arXiv:2602.05610](https://arxiv.org/abs/2602.05610))
   announces a DR11 survey-wide SB1/SB2 catalogue in a companion paper.
   **Binarity labels.**
5. **Zhang, Niu, Yuan+ 2026**, XP binary fraction for about 200 k FGK dwarfs
   ([arXiv:2611.32656](https://arxiv.org/abs/2611.32656), acc. ApJ). Verified.
   Population-level only; no per-star flag released. Method reference for
   detecting unresolved binaries from XP.
6. **Sandave & Garani 2026**, companion masses for 1,035 DR3 AstroSpectroSB1
   systems ([arXiv:2609.24321](https://arxiv.org/abs/2609.24321)). Verified.
   GitHub. Small **QA** set.
7. **Wide binaries**: no 2026 DR3/DR4 successor to El-Badry+2021 was verified.
   One search snippet claimed a "1,815,389 pairs" DR3 catalogue, but it was
   attributed to arXiv:2609.24321, which turned out to be the AstroSpectroSB1
   paper, so the claim is **unverified**. A DR4 wide-binary catalogue is an
   obvious upcoming item.
8. **SoS RV**: no 2026 update to SoS-I was found.

---

## 7. Rotation and activity

1. **Gaia DR4 activity census** ([arXiv:2612.02744](https://arxiv.org/abs/2612.02744)).
   Verified. 17.0 M rotation periods, 3.1 M activity cycles, 89 k flaring
   stars, 52,840 RV periods. **Label** (largest by far).
2. **TARS** ([arXiv:2603.05586](https://arxiv.org/abs/2603.05586)). Verified.
   1.05 M periods within 500 pc. Zenodo and MAST. **Label / QA**; independent of
   Gaia photometry.
3. **DR4 ESP-ELS/CS**: Hα pseudo-EW for about 334 M sources and RVS
   chromospheric activity. **Label** for activity.
4. Gyrochronology calibrations: NGC 752 at 1.3 Gyr ([arXiv:2608.10077](https://arxiv.org/abs/2608.10077));
   Hyades/Praesepe slow M dwarfs with ZTF ([arXiv:2610.27112](https://arxiv.org/abs/2610.27112));
   ages for 4,639 planet hosts ([arXiv:2611.00856](https://arxiv.org/abs/2611.00856)).
   Not opened. **QA** for gyro-age labels.

---

## 8. Clusters and streams

- **Gaia DR4 clusters** ([arXiv:2612.03738](https://arxiv.org/abs/2612.03738)).
  Verified. Bayesian isochrone ages, mean RVs for 4,119 OCs, a metallicity
  gradient from 2,199 OCs, 131 GCs. Tables are in the Gaia archive under
  performance verification. **Benchmark.**
- **Plevne & Akbaba 2026**, 5,056 OCs ([arXiv:2605.23802](https://arxiv.org/abs/2605.23802),
  acc. MNRAS). Verified. Nested-sampling PARSEC age, [M/H], distance and
  E(B−V); about 3,807 reliable. Zenodo 23349618 holds the chains. **QA** for
  cluster ages; a cross-check on Hunt & Reffert.
- **Hunt+ 2026**, selection function of the HR23/HR24 census (A&A 706, A341).
  Useful if cluster members are used as labels. HR24 (masses, Jacobi radii,
  cleaned classes) is 2024; check that we have HR24, not only HR23. No DR4
  Hunt & Reffert update yet.
- A&A 2026 papers: ages with spectroscopic priors (Sep 2026, aa58766-25) and
  membership for 45 clusters beyond 3 kpc (Oct 2026, aa61340-26). Search
  snippets only.
- Note: one study finds HR23 ages severely underestimated for old clusters
  (≳500 Myr) with many blue stragglers. This is a known caveat for cluster
  age labels.
- **Streams**: DESI GD-1, 608 spectroscopic members ([arXiv:2604.20958](https://arxiv.org/abs/2604.20958));
  C-19 in DESI DR2 ([arXiv:2603.11171](https://arxiv.org/abs/2603.11171)).
  Snippet level. **QA** for metal-poor halo labels. No 2026 S5 member catalogue
  was found.

---

## 9. White dwarfs

- **Kilic+ 2026**, cool white dwarfs in DESI DR1 ([arXiv:2606.25377](https://arxiv.org/abs/2606.25377),
  ApJ in press). Verified. 25,642 cool WDs (44,963 with the earlier hot-WD
  paper); spectral types and model-atmosphere fits; online Table 1. **Training
  label** for a WD head (Teff, logg, mass, H/He).
- **Miller+ 2026**, cluster WDs from DESI, LAMOST and SDSS ([arXiv:2610.14166](https://arxiv.org/abs/2610.14166)).
  Verified. 44 cluster WDs, 132 in the IFMR sample. **Benchmark** for WD
  masses and ages. It reports a +0.067 M☉ DESI–SDSS mass offset in Praesepe.
- MNRAS 548 (2026, stag400): masses, Teff and logg for a sample built on about
  359 k Gaia WD candidates. **Not verified**; redirect not followed.
- No Gaia DR4 WD catalogue was found yet.

---

## 10. Very and extremely metal-poor stars

- **Pristine DR2** ([arXiv:2610.20714](https://arxiv.org/abs/2610.20714)).
  Verified. About 15 M FGK stars, more than 200 k VMP and 6.5 k EMP
  candidates. Zenodo 21092750.
- **Pristine XXVIII** (A&A Feb 2026). Outer-halo RGB catalogues of 180,314
  stars (10,096 VMP candidates) and about 2.4 M stars. Snippet only.
- **Thai, Casey, Ji, Chandra & Rix 2026** ([arXiv:2601.21292](https://arxiv.org/abs/2601.21292),
  subm. AJ). Verified. High-resolution follow-up of 75 XP VMP candidates
  (Andrae/Chandra/Rix catalogue plus 4 others); purity 75/90. **QA** for our
  VMP predictions; the follow-up abundances are **labels**.
- **Shi, Huang+ 2026**, 14.5 M metal-poor stars from XP (above). Competitor.
- **Liu, Li & Fang 2026**, 1,408 CEMP candidates from LAMOST DR11
  ([arXiv:2603.24040](https://arxiv.org/abs/2603.24040)). Verified; location not
  stated. Low-resolution **QA** for a [C/Fe] head.
- **DESI DR1 stellar catalogue** (Koposov+, OJAp, January 2026 version): several
  thousand EMP stars. Already held.
- **PANTERA I** ([arXiv:2607.27328](https://arxiv.org/abs/2607.27328)): high-resolution
  spectra of the most metal-rich nearby stars. It finds XP [Fe/H] too high for
  metal-rich candidates, so it is **QA for the super-solar end**. Snippet only.
- No 2026 update of SAGA or JINAbase was found.

---

## 11. Surveys checked, with no new public label data in 2026

| Survey | Status (as seen) |
|---|---|
| DESI DR2 MWS | Internal only. About 11.8 M stellar spectra. Public release cited for **spring 2027**. Several DR2 science papers exist (halo, GD-1, Milky Way mass). |
| 4MOST | SPV ran March–May 2026. **DR0 planned early 2027.** |
| WEAVE | No stellar-parameter release found. |
| LAMOST DR13 | Released March 2026 to domestic astronomers and international collaborators only. |
| SDSS DR21 | Will carry new APOGEE data. Not yet released. |
| GALAH | DR4 (2025) is current. No DR5 found. A 2026 VAC section exists in DR4, but no new 2026 release was found. |
| Gaia-ESO | No release after DR5.1 found. |
| H3 | No 2026 data release found. H3 is used as a label set by "All The Stars" (Conroy+2019 MINESweeper), so we should acquire H3. |
| StarHorse | No 2026 catalogue found. DR19 APOGEE StarHorse VAC (308,860 giants) is 2025. |
| APOGEE DistMass / astroNN | DR17 VACs (2024/25); no 2026 update. |

---

## 12. Main gaps

1. **No independent dwarf-age labels at scale.** Seismic ages are still
   dominated by giants (Willett, Sreenivas, APOKASC-3). Dwarf ages come only
   from isochrones (NEST, Waines, FLAME), gyrochronology (MWM VAC about 7.4 k,
   TARS periods) or clusters.
2. **DR4-keyed labels barely exist yet.** Apart from Gaia's own products and
   "All The Stars", every 2026 catalogue is DR3-keyed. We need the
   `dr3_neighbourhood` remapping step, with care for binaries and variables.
3. **Gaia DR4 validation is incomplete.** RV validation, line broadening, mean
   RVS spectra and BP/RP preprocessing papers are "expected 2027". The GSP-Spec
   DR4 paper is not on arXiv. Treat DR4 GSP-Spec abundances with DR3-style
   calibration caution until then.
4. **Hot stars and white dwarfs** are thin in our labels. New sources are
   Rix+ (65 k OB), XPOB3, DR4 ESP-HS and Kilic+ (DESI WDs). There is still no
   large homogeneous spectroscopic WD catalogue with Gaia DR4.
5. **No 2026 wide-binary or 3D-dust-map successor** to El-Badry+2021 or
   Edenhofer/Bayestar was verified.
6. **The big homogeneous ground-based releases are all in 2027**: DESI DR2,
   4MOST DR0, SDSS DR21 (APOGEE), and probably a public LAMOST DR13.
7. **Benchmarks**: the GBS v3 abundances are new (add them). No new
   interferometric diameters in 2026.
8. **No [α/Fe] in SoS DR3**, so α labels still need our own cross-survey
   homogenisation (Shen+ 2026 is the best external check).
