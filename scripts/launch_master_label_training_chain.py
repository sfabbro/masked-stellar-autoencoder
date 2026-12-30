"""Launch the master-label training chain on CANFAR, one step at a time.

Steps, each a headless job that clones this repository at the pushed commit:

1. ``features``: ``recover_remaining_survey_inputs.py``. Input features for
   master-label stars not yet in the parent source (``expanded_six_source_20261107_v5``).
2. ``source``: ``extend_full_raw_source.py``. Appends those stars with
   inherited/hash roles (benchmarks and globular members external) and adds one
   ``native_observations`` group per new master-label source.
3. ``fullinputs``: ``build_full_input_source.py``. All 140 encoder slots from
   the staged catalogues (NaN + visible) and head metadata context
   (``expanded_six_source_20261111_v7``).
4. ``train``: ``run_expanded_six_training.py`` with
   ``configs/master-label-six-nsf-fullfit-20261111.yaml`` (GPU). It waits for
   the source run to finish and applies the per-source map families.

Each step refuses to submit unless HEAD is pushed to the tracking branch and
the previous step's manifest on ARC is complete (checked by the job scripts
themselves). Credentials are prepared as in ``launch_master_label_census``.
"""

import argparse
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

ROOT = "/arc/projects/astroai/msa/runs/"
SOURCE_CONFIG = "configs/master-label-source-20261111.json"
FEATURE_CONFIG = "configs/multisurvey-feature-union-dr12-20261106.json"
TRAIN_CONFIG = "configs/master-label-six-nsf-fullfit-20261111.yaml"
PARENT = "expanded_six_source_20261107_v5"
# v1 (XP-only lookup) was cancelled; v2 keeps photometry-only (no-XP) stars.
FEATURES = "master_label_raw_features_20261111_v2"
# v2 recovered only XP stars (the pretraining files hold only XP stars); v3
# adds the remaining labelled candidates from Gaia DR3 as no-XP stars.
GAIA_FEATURES = "master_label_raw_features_20261111_v3"
SOURCE = "expanded_six_source_20261111_v6"
FULL = "expanded_six_source_20261111_v7"
POOL = "gaia_noxp_unlabelled_pool_20261111_v1"
LOOSE = "loose_survey_labels_20261111_v1"
CHEM = "chemistry_labels_20261111_v1"
# v1 wrote its admission decision before failing the library pin (no
# training); its output cannot be reused, so training restarts as v2.
# v2 (20261111) ran 16-star chunks; v2b is the same run with 256-star chunks.
TRAIN = "master_label_six_nsf_fullfit_20261112_v2b"

STEPS = {
    "features": dict(
        run_id=FEATURES,
        gpu=0,
        ram=32,
        command=(
            f"python -u scripts/recover_remaining_survey_inputs.py --config {SOURCE_CONFIG}"
            f" --feature-config {FEATURE_CONFIG} --parent-run {PARENT}"
            " --allow-unknown-photometry"
            f" --output {ROOT}{FEATURES}"
        ),
        files=[SOURCE_CONFIG, FEATURE_CONFIG],
    ),
    "gaiaonly": dict(
        run_id=GAIA_FEATURES,
        gpu=0,
        ram=32,
        command=(
            f"python -u scripts/add_gaia_only_stars.py --feature-run {FEATURES}"
            f" --output {ROOT}{GAIA_FEATURES}"
        ),
        files=[],
    ),
    "source": dict(
        run_id=SOURCE,
        gpu=0,
        ram=64,
        command=(
            f"python -u scripts/extend_full_raw_source.py --config {SOURCE_CONFIG}"
            f" --parent-run {PARENT} --feature-run {GAIA_FEATURES} --include-no-xp"
            f" --output {ROOT}{SOURCE}"
        ),
        files=[SOURCE_CONFIG],
    ),
    "fullinputs": dict(
        run_id=FULL,
        gpu=0,
        ram=96,
        command=(
            f"python -u scripts/build_full_input_source.py --parent-run {SOURCE}"
            f" --feature-run {GAIA_FEATURES}"
            f" --extra-gaia-dir {GAIA_FEATURES}/gaia-only --output {ROOT}{FULL}"
        ),
        files=[],
    ),
    "pool": dict(
        run_id=POOL,
        gpu=0,
        ram=32,
        command=(
            "python -u scripts/build_gaia_unlabelled_pool.py --rate 0.125"
            f" --exclude-source {FULL} --output {ROOT}{POOL}"
        ),
        files=[],
    ),
    "loose": dict(
        run_id=LOOSE,
        gpu=0,
        ram=64,
        command=(
            "python -u scripts/build_loose_survey_sidecars.py --snr-min 10"
            f" --parent-run {SOURCE} --output {ROOT}{LOOSE}"
        ),
        files=[],
    ),
    "chemistry": dict(
        run_id=CHEM,
        gpu=0,
        ram=64,
        command=f"python -u scripts/build_chemistry_sidecars.py --output {ROOT}{CHEM}",
        files=[],
    ),
    "train": dict(
        run_id=TRAIN,
        gpu=1,
        ram=32,
        command=(
            f"python -u scripts/run_expanded_six_training.py --config {TRAIN_CONFIG}"
            ' --output "$experiment_output" --reuse-waiting-output'
            " --retry-pre-admission-failure"
        ),
        files=[TRAIN_CONFIG],
    ),
}


# The no-XP v3 chain (gaia-only stars, full-Gaia pool, SSL phase) was put on
# hold for an XP-only run; its configs stay in configs/*-v3.* for later.


# Consolidated master spectroscopic label table (all records, traceable).
MASTER = "master_spectroscopic_labels_20261111_v1"
STEPS["master"] = dict(
    run_id=MASTER,
    gpu=0,
    ram=128,
    command=(
        "python -u scripts/build_master_spectroscopic_labels.py"
        f" --output {ROOT}{MASTER}"
    ),
    files=[],
)


# v2 adds the extra census sources (census v4) and the DESI SP / LAMOST MRS
# CNN pipelines; unchanged staged surveys are copied from v1's work/stage.
MASTER_V2 = "master_spectroscopic_labels_20261111_v2"
CENSUS_V4 = "master_label_census_20261111_v4"
STEPS["master-v2"] = dict(
    run_id=MASTER_V2,
    gpu=0,
    ram=160,
    command=(
        "python -u scripts/build_master_spectroscopic_labels.py"
        f" --census {ROOT}{CENSUS_V4}/observations.parquet"
        f" --reuse-stage {ROOT}{MASTER}/work/stage"
        f" --output {ROOT}{MASTER_V2}"
    ),
    files=[],
)


# v3: census v6 fixes the Bensby+2014 position epoch (VizieR J2000 positions)
# and resolves AMBRE target names through SIMBAD.
MASTER_V3 = "master_spectroscopic_labels_20261111_v3"
CENSUS_V5 = "master_label_census_20261111_v6"
STEPS["master-v3"] = dict(
    run_id=MASTER_V3,
    gpu=0,
    ram=160,
    command=(
        "python -u scripts/build_master_spectroscopic_labels.py"
        f" --census {ROOT}{CENSUS_V5}/observations.parquet"
        f" --reuse-stage {ROOT}{MASTER_V2}/work/stage"
        f" --output {ROOT}{MASTER_V3}"
    ),
    files=[],
)


# Rebuild after the msa_runs loss (2026-11-13): re-download the staged surveys,
# rerun the census (master_label_census_20261113_v1, own launcher) and rebuild
# the master table without training-source annotations (those runs are gone).
STAGE_R = "master_survey_stage_20261113_v1"
CENSUS_R = "master_label_census_20261113_v2"  # v1 lacked SAGA (http-only host)
MASTER_R = "master_spectroscopic_labels_20261113_v1"
STEPS["stage-surveys"] = dict(
    run_id=STAGE_R,
    gpu=0,
    ram=16,
    command=f"python -u scripts/stage_master_survey_files.py --output {ROOT}{STAGE_R}",
    files=[],
)
STEPS["master-r"] = dict(
    run_id=MASTER_R,
    gpu=0,
    ram=160,
    command=(
        "python -u scripts/build_master_spectroscopic_labels.py"
        f" --census {ROOT}{CENSUS_R}/observations.parquet"
        f" --stage {ROOT}{STAGE_R} --training-source ''"
        f" --output {ROOT}{MASTER_R}"
    ),
    files=[],
)


# Stopgap: fine-tune table from the rebuilt master (labels + raw MSA inputs),
# then finetune_msa from the July pretrain checkpoint.
# v2 drops the duplicate-pipeline labels (DESI SP grid-floor artefact in v1).
STOPGAP_TABLE = "stopgap_finetune_table_20261113_v2"
STOPGAP_FT = "stopgap_finetune_20261113_v2"
STOPGAP_CONFIG = "configs/finetune-stopgap-20261113-v2.yaml"
STEPS["stopgap-table"] = dict(
    run_id=STOPGAP_TABLE,
    gpu=0,
    ram=96,
    cpu=8,
    command=(
        "python -u scripts/build_stopgap_finetune_table.py"
        f" --master {ROOT}{MASTER_R} --config {STOPGAP_CONFIG}"
        f" --output {ROOT}{STOPGAP_TABLE} --workers 8"
    ),
    files=[STOPGAP_CONFIG],
)
STEPS["stopgap-finetune"] = dict(
    run_id=STOPGAP_FT,
    gpu=1,
    ram=96,
    command=(
        "python -u -m masked_stellar_autoencoder.training.finetune_msa"
        f" --config {STOPGAP_CONFIG}"
    ),
    files=[STOPGAP_CONFIG],
)

STOPGAP_EVAL = "stopgap_eval_20261113_v2"
# Best-validation epoch of the fine-tune (v1: 28); set after the run.
STOPGAP_EPOCH = 26
STEPS["stopgap-eval"] = dict(
    run_id=STOPGAP_EVAL,
    gpu=1,
    ram=96,
    command=(
        "python -u -m masked_stellar_autoencoder.training.eval_ensemble"
        f" --config {STOPGAP_CONFIG}"
        f" --checkpoints {ROOT}{STOPGAP_FT}/finetune_checkpoint_{STOPGAP_EPOCH}.pth"
        ' --out "$experiment_output" --save-predictions'
    ),
    files=[STOPGAP_CONFIG],
)


# Stopgap versus multi-survey on one table (same stars, inputs and split).
MS_TABLE = "multisurvey_table_20261113_v1"
MS_PAIR = {
    "ms-stopgap": (
        "stopgap_finetune_20261113_v3",
        "configs/finetune-stopgap-20261113-v3.yaml",
    ),
    "ms-multi": (
        "multisurvey_finetune_20261113_v1",
        "configs/finetune-multisurvey-20261113.yaml",
    ),
    "ms-multi-v2": (
        "multisurvey_finetune_20261115_v2",
        "configs/finetune-multisurvey-20261115-v2.yaml",
    ),
    "ms-multi-v3": (
        "multisurvey_finetune_20261115_v3",
        "configs/finetune-multisurvey-20261115-v3.yaml",
    ),
    "ms-multi-v4": (
        "multisurvey_finetune_20261115_v4",
        "configs/finetune-multisurvey-20261115-v4.yaml",
    ),
}
# Best-validation epoch of each fine-tune; set after the runs.
MS_EPOCH = {
    "ms-stopgap": 23,
    "ms-multi": 23,
    "ms-multi-v2": 23,
    "ms-multi-v3": 23,
    "ms-multi-v4": 23,
}
STEPS["probe-image"] = dict(
    run_id="probe_image_base_20261113_v1",
    gpu=0,
    ram=8,
    command=(
        'python -u -c "import sys,subprocess;print(sys.version);'
        "print(subprocess.run(['git','--version'],capture_output=True,text=True).stdout)\""
    ),
    files=[],
)
STEPS["ms-table"] = dict(
    run_id=MS_TABLE,
    gpu=0,
    ram=128,
    cpu=8,
    command=(
        "python -u scripts/build_stopgap_finetune_table.py"
        f" --master {ROOT}{MASTER_R} --config {STOPGAP_CONFIG}"
        " --references /arc/projects/k-pop/catalogues"
        f" --output {ROOT}{MS_TABLE} --workers 8"
    ),
    files=[STOPGAP_CONFIG],
)
# v5: semi-supervised on a larger table with IRFM Teff anchors; the v1 table's
# test stars are left out so every model is scored on them (ms-v5-eval).
MS_TABLE_V5 = "multisurvey_table_20261117_v5"
MS_V5 = (
    "multisurvey_finetune_20261117_v5",
    "configs/finetune-multisurvey-20261117-v5.yaml",
)
MS_V5_EPOCH = 11
STEPS["ms-table-v5"] = dict(
    run_id=MS_TABLE_V5,
    gpu=0,
    ram=192,
    cpu=8,
    command=(
        "python -u scripts/build_stopgap_finetune_table.py"
        f" --master {ROOT}{MASTER_R} --config {STOPGAP_CONFIG}"
        " --references /arc/projects/k-pop/catalogues --irfm-anchors"
        f" --exclude-test-of {ROOT}{MS_TABLE} --unlabelled-fraction 0.03"
        f" --max-stars 8000000 --output {ROOT}{MS_TABLE_V5} --workers 8"
    ),
    files=[STOPGAP_CONFIG],
)
STEPS["ms-multi-v5"] = dict(
    run_id=MS_V5[0],
    gpu=1,
    ram=192,
    cpu=8,
    command=(
        "python -u -m masked_stellar_autoencoder.training.finetune_msa"
        f" --config {MS_V5[1]}"
    ),
    files=[MS_V5[1]],
)
_V5_EVAL = [
    ("stopgap", MS_PAIR["ms-stopgap"], 23),
    ("multi_v4", MS_PAIR["ms-multi-v4"], 23),
    ("multi_v5", MS_V5, MS_V5_EPOCH),
]
# CPU: prediction on ~130k test stars needs no GPU, and the GPU node
# keel-prod-g0123 fails with an NVML driver/library mismatch.
STEPS["ms-v5-eval"] = dict(
    run_id="multisurvey_eval_20261117_v5",
    gpu=0,
    cpu=8,
    ram=64,
    # The entrypoint wraps only the first command in pixi run; wrap the rest.
    command=' && "${pixi_run[@]}" '.join(
        "python -u scripts/predict_fits_rows.py"
        f" --config {_cfg} --checkpoint {ROOT}{_run}/finetune_checkpoint_{_ep}.pth"
        f" --fits {ROOT}{MS_TABLE}/finetune.fits"
        f" --test-split {MS_PAIR['ms-multi-v4'][1]} --irfm"
        f' --out "$experiment_output/{_tag}_test.npz"'
        for _tag, (_run, _cfg), _ep in _V5_EVAL
    ),
    files=[MS_V5[1], MS_PAIR["ms-multi-v4"][1], MS_PAIR["ms-stopgap"][1]],
)
# v6: anchored formulation (see its config). Reddening labels first (CPU):
# intrinsic colours fitted on the v5 table's training split, applied to the
# v5 table (training) and the v1 table (evaluation on its test stars).
MS_V6 = (
    "multisurvey_finetune_20261118_v6",
    "configs/finetune-multisurvey-20261118-v6.yaml",
)
MS_V6_EPOCH = 10  # set from anchor_metrics.jsonl (lowest score) before eval
REDDENING_V6 = "reddening_labels_20261118_v6"
STEPS["ms-reddening-v6"] = dict(
    run_id=REDDENING_V6,
    gpu=0,
    cpu=8,
    ram=128,
    command=(
        "python -u scripts/build_reddening_labels.py"
        f" --fit-table {ROOT}{MS_TABLE_V5}/finetune.fits --split-config {MS_V6[1]}"
        f" --apply v5={ROOT}{MS_TABLE_V5}/finetune.fits v1={ROOT}{MS_TABLE}/finetune.fits"
        ' --out "$experiment_output"'
    ),
    files=[MS_V6[1]],
)
STEPS["ms-multi-v6"] = dict(
    run_id=MS_V6[0],
    gpu=1,
    ram=192,
    cpu=8,
    command=(
        "python -u -m masked_stellar_autoencoder.training.finetune_msa"
        f" --config {MS_V6[1]}"
    ),
    files=[MS_V6[1]],
)
STEPS["ms-v6-eval"] = dict(
    run_id="multisurvey_eval_20261118_v6",
    gpu=0,
    cpu=8,
    ram=64,
    command=(
        "python -u scripts/predict_fits_rows.py"
        f" --config {MS_V6[1]}"
        f" --checkpoint {ROOT}{MS_V6[0]}/finetune_checkpoint_{MS_V6_EPOCH}.pth"
        f" --fits {ROOT}{MS_TABLE}/finetune.fits"
        f" --test-split {MS_PAIR['ms-multi-v4'][1]} --irfm"
        f" --extra-labels {ROOT}{REDDENING_V6}/v1_reddening.npz"
        ' --out "$experiment_output/multi_v6_test.npz"'
    ),
    files=[MS_V6[1], MS_PAIR["ms-multi-v4"][1]],
)
# v7: v6 + clean label input, censored survey [Fe/H] floors, SLAM domain cut,
# no proper motions / RA / Dec in the encoder (scripts/make_v7_configs.py).
# Evaluation conditions the head on the measured Gaia parallax.
MS_V7 = (
    "multisurvey_finetune_20261118_v7",
    "configs/finetune-multisurvey-20261118-v7.yaml",
)
MS_V7_EPOCH = 9  # set from anchor_metrics.jsonl (lowest score) before eval
STEPS["ms-multi-v7"] = dict(
    run_id=MS_V7[0],
    gpu=1,
    ram=192,
    cpu=8,
    command=(
        "python -u -m masked_stellar_autoencoder.training.finetune_msa"
        f" --config {MS_V7[1]}"
    ),
    files=[MS_V7[1]],
)
STEPS["ms-v7-eval"] = dict(
    run_id="multisurvey_eval_20261118_v7",
    gpu=0,
    cpu=8,
    ram=64,
    command=(
        "python -u scripts/predict_fits_rows.py"
        f" --config {MS_V7[1]}"
        f" --checkpoint {ROOT}{MS_V7[0]}/finetune_checkpoint_{MS_V7_EPOCH}.pth"
        f" --fits {ROOT}{MS_TABLE}/finetune.fits"
        f" --test-split {MS_PAIR['ms-multi-v4'][1]} --irfm --condition-parallax 5"
        f" --extra-labels {ROOT}{REDDENING_V6}/v1_reddening.npz"
        ' --out "$experiment_output/multi_v7_test.npz"'
    ),
    files=[MS_V7[1], MS_PAIR["ms-multi-v4"][1]],
)
# Label-free [Fe/H] consistency diagnostic: wide-binary (El-Badry+2021, MSMS,
# R_chance < 0.1, both G < 17.65) and cluster members (Hunt & Reffert 2023,
# p > 0.5, incl. globulars); targets in ROOT/consistency_targets_20261118.npz.
CONSIST = "consistency_table_20261118"
for _tag, (_run, _cfg), _ep in (("v6", MS_V6, MS_V6_EPOCH), ("v7", MS_V7, MS_V7_EPOCH)):
    STEPS[f"ms-consist-{_tag}"] = dict(
        run_id=f"consistency_pred_20261118_{_tag}",
        gpu=0,
        cpu=8,
        ram=64,
        command=(
            "python -u scripts/build_consistency_table.py"
            f" --targets {ROOT}consistency_targets_20261118.npz --config {MS_V6[1]}"
            f" --output {ROOT}{CONSIST} --workers 8"
            f" --labelled-table {ROOT}{MS_TABLE_V5}/finetune.fits"
            ' && "${pixi_run[@]}" python -u scripts/predict_fits_rows.py'
            f" --config {_cfg} --checkpoint {ROOT}{_run}/finetune_checkpoint_{_ep}.pth"
            f" --fits {ROOT}{CONSIST}/stars.fits --condition-parallax 5"
            f' --out "$experiment_output/consistency_{_tag}.npz"'
        ),
        files=[MS_V6[1], _cfg],
    )
# Frozen re-scoring: every checkpoint predicts the same stars (all table rows
# with an [Fe/H] core record, any split), with parallax conditioning, so
# variants that exclude or deduplicate sources are compared on one set.
RESCORE = "rescore_20261119"
_ABL_BEST = {
    "a01_v6": 6, "a02_clean": 5, "a03_censor": 6, "a04_nopm": 6, "a05_nosky": 6,
    "a06_small_noncore": 6, "a07_small_all": 6, "b01_v7": 6, "b02_v7_small": 6,
    "b03_v7_ctx_ebv": 6, "b04_v7_ctx_plx": 6, "b05_v7_posenc": 6, "b06_v7_dust": 6,
    "b07_v7_noperturb": 5, "c01_v7_apogee_lean": 6, "c02_v7_litdedupe": 6,
    "c03_v7_lean_lit_noastronn": 6,
}  # fmt: skip
_LATENT = ("multi_v7", "c03_v7_lean_lit_noastronn", "a01_v6")


def _rescore(models):
    rows = f"{ROOT}{RESCORE}/rows.npy"
    cmds = [
        f"python -u scripts/core_eval_rows.py --config {MS_V7[1]}"
        f" --output {ROOT}{RESCORE}"
    ]
    for name, (cfg, ckpt) in models.items():
        latent = " --save-latent" if name in _LATENT else ""
        cmds.append(
            f"python -u scripts/predict_fits_rows.py --config {cfg}"
            f" --checkpoint {ckpt} --fits {ROOT}{MS_TABLE_V5}/finetune.fits"
            f" --rows {rows} --condition-parallax 5{latent}"
            f' --out "$experiment_output/{name}.npz" || echo RESCORE_FAILED {name}'
        )
    return ' && "${pixi_run[@]}" '.join(cmds)


_models = {
    "multi_v6": (MS_V6[1], f"{ROOT}{MS_V6[0]}/finetune_checkpoint_{MS_V6_EPOCH}.pth"),
    "multi_v7": (MS_V7[1], f"{ROOT}{MS_V7[0]}/finetune_checkpoint_{MS_V7_EPOCH}.pth"),
}
for _n, _ep in _ABL_BEST.items():
    _models[_n] = (
        f"configs/ablation-20261118-v7/{_n}.yaml",
        f"{ROOT}multisurvey_ablation_20261118_v7/{_n}/finetune_checkpoint_{_ep}.pth",
    )
STEPS["ms-rescore"] = dict(
    run_id="rescore_pred_20261119",
    gpu=0,
    cpu=8,
    ram=64,
    command=_rescore(_models),
    files=sorted({c for c, _ in _models.values()}),
)
# Second wave (c03 setup): metal-poor/scale experiments and mixture heads.
# Best epochs by anchor score (set from each variant's anchor_metrics.jsonl).
_ABL_BEST_2 = {
    "d00_c03_seed43": 6, "d01_c03_censorband": 6, "d03_c03_binary": 4,
}  # fmt: skip
_models_2 = {
    _n: (
        f"configs/ablation-20261118-v7/{_n}.yaml",
        f"{ROOT}multisurvey_ablation_20261118_v7/{_n}/finetune_checkpoint_{_ep}.pth",
    )
    for _n, _ep in _ABL_BEST_2.items()
}
STEPS["ms-rescore-2"] = dict(
    run_id="rescore_pred_20261119_2",
    gpu=0,
    cpu=8,
    ram=64,
    command=_rescore(_models_2).replace(
        " --condition-parallax 5",
        " --condition-parallax 5"
        " --feh-prior configs/feh_prior_multisurvey_table_20261117_v5.npz",
    ),
    files=sorted({c for c, _ in _models_2.values()}),
)


def _rescore_step(run_id, best):
    models = {
        n: (
            f"configs/ablation-20261118-v7/{n}.yaml",
            f"{ROOT}multisurvey_ablation_20261118_v7/{n}/finetune_checkpoint_{ep}.pth",
        )
        for n, ep in best.items()
    }
    return dict(
        run_id=run_id,
        gpu=0,
        cpu=8,
        ram=64,
        command=_rescore(models).replace(
            " --condition-parallax 5",
            " --condition-parallax 5"
            " --feh-prior configs/feh_prior_multisurvey_table_20261117_v5.npz",
        ),
        files=sorted({c for c, _ in models.values()}),
    )


STEPS["ms-rescore-3"] = _rescore_step("rescore_pred_20261119_3", {"d02_c03_balance": 6})
STEPS["ms-rescore-4"] = _rescore_step(
    "rescore_pred_20261119_4",
    {"e01_c03_mix3": 6, "e02_c03_mix3_gauss": 6, "e03_c03_mix3_gauss_diag": 5},
)
# Binary/cluster consistency predictions of selected ablation checkpoints.
_CONSIST_ABL = ("d00_c03_seed43", "d03_c03_binary")
STEPS["ms-consist-abl"] = dict(
    run_id="consistency_pred_20261119_abl",
    gpu=0,
    cpu=8,
    ram=64,
    command=' && "${pixi_run[@]}" '.join(
        f"python -u scripts/predict_fits_rows.py --config {_models_2[n][0]}"
        f" --checkpoint {_models_2[n][1]} --fits {ROOT}{CONSIST}/stars.fits"
        f' --condition-parallax 5 --out "$experiment_output/consistency_{n}.npz"'
        f" || echo CONSIST_FAILED {n}"
        for n in _CONSIST_ABL
    ),
    files=sorted({_models_2[n][0] for n in _CONSIST_ABL}),
)
# v8: v7 + c03 sources + cool binary pool (+ the head / sampling chosen from
# the ablations; scripts/make_v8_config.py). The pool is built first.
MS_V8 = (
    "multisurvey_finetune_20261119_v8",
    "configs/finetune-multisurvey-20261119-v8.yaml",
)
MS_V8_EPOCH = 12  # set from anchor_metrics.jsonl (lowest score) before eval
STEPS["ms-multi-v8"] = dict(
    run_id=MS_V8[0],
    gpu=1,
    ram=192,
    cpu=8,
    command=(
        "python -u scripts/build_binary_pool.py"
        f" --stars {ROOT}{CONSIST}/stars.fits"
        f" --teacher {ROOT}consistency_pred_20261118_v7/consistency_v7.npz"
        f" --targets {ROOT}consistency_targets_20261118.npz --config {MS_V6[1]}"
        f" --output {ROOT}binary_pool_20261119_cool/pool.npz --max-companion-teff 5000"
        ' && "${pixi_run[@]}" python -u -m masked_stellar_autoencoder.training.finetune_msa'
        f" --config {MS_V8[1]}"
    ),
    files=[MS_V8[1], MS_V6[1]],
)
_V8_CKPT = f"{ROOT}{MS_V8[0]}/finetune_checkpoint_{MS_V8_EPOCH}.pth"
_PRIOR = " --feh-prior configs/feh_prior_multisurvey_table_20261117_v5.npz"
STEPS["ms-v8-eval"] = dict(
    run_id="multisurvey_eval_20261119_v8",
    gpu=0,
    cpu=8,
    ram=64,
    command=' && "${pixi_run[@]}" '.join(
        [
            "python -u scripts/predict_fits_rows.py"
            f" --config {MS_V8[1]} --checkpoint {_V8_CKPT}"
            f" --fits {ROOT}{MS_TABLE}/finetune.fits"
            f" --test-split {MS_PAIR['ms-multi-v4'][1]} --irfm --condition-parallax 5"
            f" --extra-labels {ROOT}{REDDENING_V6}/v1_reddening.npz{_PRIOR}"
            ' --out "$experiment_output/multi_v8_test.npz"',
            "python -u scripts/predict_fits_rows.py"
            f" --config {MS_V8[1]} --checkpoint {_V8_CKPT}"
            f" --fits {ROOT}{MS_TABLE_V5}/finetune.fits"
            f" --rows {ROOT}{RESCORE}/rows.npy --condition-parallax 5{_PRIOR}"
            ' --out "$experiment_output/multi_v8_core.npz"',
            "python -u scripts/predict_fits_rows.py"
            f" --config {MS_V8[1]} --checkpoint {_V8_CKPT}"
            f" --fits {ROOT}{CONSIST}/stars.fits --condition-parallax 5{_PRIOR}"
            ' --out "$experiment_output/consistency_v8.npz"',
        ]
    ),
    files=[MS_V8[1], MS_PAIR["ms-multi-v4"][1]],
)
# Full-data v8 ablations (scripts/make_v8_config.py --variant): v8 without the
# cool binary pool, and v8 without balanced sampling. Each trains 12 epochs,
# then predicts the frozen [Fe/H] core and the consistency stars at epoch 12.
for _v in ("nopool", "nobalance"):
    _run = f"{MS_V8[0]}_{_v}"
    _cfg = f"configs/finetune-multisurvey-20261119-v8-{_v}.yaml"
    _ck = f"{ROOT}{_run}/finetune_checkpoint_12.pth"
    STEPS[f"ms-multi-v8-{_v}"] = dict(
        run_id=_run,
        gpu=1,
        ram=192,
        cpu=8,
        command=' && "${pixi_run[@]}" '.join(
            [
                f"python -u -m masked_stellar_autoencoder.training.finetune_msa --config {_cfg}",
                f"python -u scripts/predict_fits_rows.py --config {_cfg} --checkpoint {_ck}"
                f" --fits {ROOT}{MS_TABLE_V5}/finetune.fits"
                f" --rows {ROOT}{RESCORE}/rows.npy --condition-parallax 5{_PRIOR}"
                f' --out "$experiment_output/multi_v8_{_v}_core.npz"',
                f"python -u scripts/predict_fits_rows.py --config {_cfg} --checkpoint {_ck}"
                f" --fits {ROOT}{CONSIST}/stars.fits --condition-parallax 5{_PRIOR}"
                f' --out "$experiment_output/consistency_v8_{_v}.npz"',
            ]
        ),
        files=[_cfg],
    )
# Test-split evaluation of the current best model (v8 without the pool).
_NP = (f"{MS_V8[0]}_nopool", "configs/finetune-multisurvey-20261119-v8-nopool.yaml")
STEPS["ms-v8-nopool-eval"] = dict(
    run_id="multisurvey_eval_20261120_v8_nopool",
    gpu=0,
    cpu=8,
    ram=64,
    command=(
        f"python -u scripts/predict_fits_rows.py --config {_NP[1]}"
        f" --checkpoint {ROOT}{_NP[0]}/finetune_checkpoint_12.pth"
        f" --fits {ROOT}{MS_TABLE}/finetune.fits"
        f" --test-split {MS_PAIR['ms-multi-v4'][1]} --irfm --condition-parallax 5"
        f" --extra-labels {ROOT}{REDDENING_V6}/v1_reddening.npz{_PRIOR}"
        ' --out "$experiment_output/multi_v8_nopool_test.npz"'
    ),
    files=[_NP[1], MS_PAIR["ms-multi-v4"][1]],
)
# v9: v8 without the fixed pool + wide-binary self-consistency (pairs pool:
# companions < 5000 K tied to the model's own primary prediction). The pair
# pool is built first (primaries' inputs included); predictions at epoch 12.
MS_V9 = (
    "multisurvey_finetune_20261120_v9",
    "configs/finetune-multisurvey-20261120-v9.yaml",
)
_V9_CK = f"{ROOT}{MS_V9[0]}/finetune_checkpoint_12.pth"
STEPS["ms-multi-v9"] = dict(
    run_id=MS_V9[0],
    gpu=1,
    ram=192,
    cpu=8,
    command=' && "${pixi_run[@]}" '.join(
        [
            "python -u scripts/build_binary_pool.py"
            f" --stars {ROOT}{CONSIST}/stars.fits"
            f" --teacher {ROOT}consistency_pred_20261118_v7/consistency_v7.npz"
            f" --targets {ROOT}consistency_targets_20261118.npz --config {MS_V6[1]}"
            f" --output {ROOT}binary_pool_20261120_pairs/pool.npz"
            " --max-companion-teff 5000",
            f"python -u -m masked_stellar_autoencoder.training.finetune_msa --config {MS_V9[1]}",
            f"python -u scripts/predict_fits_rows.py --config {MS_V9[1]} --checkpoint {_V9_CK}"
            f" --fits {ROOT}{MS_TABLE}/finetune.fits"
            f" --test-split {MS_PAIR['ms-multi-v4'][1]} --irfm --condition-parallax 5"
            f" --extra-labels {ROOT}{REDDENING_V6}/v1_reddening.npz{_PRIOR}"
            ' --out "$experiment_output/multi_v9_test.npz"',
            f"python -u scripts/predict_fits_rows.py --config {MS_V9[1]} --checkpoint {_V9_CK}"
            f" --fits {ROOT}{MS_TABLE_V5}/finetune.fits"
            f" --rows {ROOT}{RESCORE}/rows.npy --condition-parallax 5{_PRIOR}"
            ' --out "$experiment_output/multi_v9_core.npz"',
            f"python -u scripts/predict_fits_rows.py --config {MS_V9[1]} --checkpoint {_V9_CK}"
            f" --fits {ROOT}{CONSIST}/stars.fits --condition-parallax 5{_PRIOR}"
            ' --out "$experiment_output/consistency_v9.npz"',
        ]
    ),
    files=[MS_V9[1], MS_V6[1], MS_PAIR["ms-multi-v4"][1]],
)
# Likelihood inputs (docs/design-20261120-likelihood-inference.md, sec. 4.1):
# per-star Gaia DR3 XP coefficient covariances (coefficients, errors, packed
# correlations) and astrometric covariances + L21 parallax zero point, from the
# HATS xp_continuous_mean_spectrum and gaia_source catalogues, for every v5
# table row (table order) and a 1M source_id-hash subset of its unlabelled
# stars; one pass over the partitions, then validation (packing, PD,
# table-vs-HATS normalisation). Outputs sidecar_table.h5,
# sidecar_unlabelled.h5, manifest.json, validation.json.
_V5_DIR = f"{ROOT}{MS_TABLE_V5}"
STEPS["covariance-sidecar"] = dict(
    run_id="covariance_sidecar_20261120",
    gpu=0,
    cpu=16,
    ram=64,
    command=' && "${pixi_run[@]}" '.join(
        [
            "python -u scripts/build_covariance_sidecar.py"
            f" --input table={_V5_DIR}/finetune.fits"
            f" --input unlabelled={_V5_DIR}/unlabelled.npz"
            " --sample unlabelled=1000000 --workers 16"
            ' --output "$experiment_output"',
            "python -u scripts/validate_covariance_sidecar.py"
            ' --sidecar table="$experiment_output/sidecar_table.h5"'
            ' --sidecar unlabelled="$experiment_output/sidecar_unlabelled.h5"'
            f" --table-fits {_V5_DIR}/finetune.fits"
            ' --out "$experiment_output/validation.json"',
        ]
    ),
    files=[],
)
# S1 (docs/design-20261120-likelihood-inference.md): likelihood (ratio) heads on
# the frozen latents of v8 without the pool (all v5 table rows), common-scale
# labels from the checkpoint's survey maps, MLE / profile / Neyman inference
# and the fixed validation table against the posterior head.
STEPS["ms-s1-likelihood-head"] = dict(
    run_id="likelihood_head_s1_20261120",
    gpu=1,
    ram=128,
    cpu=8,
    command=(
        f"python -u scripts/s1_likelihood_head.py --config {_NP[1]}"
        f" --checkpoint {ROOT}{_NP[0]}/finetune_checkpoint_12.pth"
        f" --fits {ROOT}{MS_TABLE_V5}/finetune.fits"
        f" --records {ROOT}{MS_TABLE_V5}/records.npz"
        f" --core-split {ROOT}{RESCORE}/rows_split.npz"
        " --device cuda --threads 8 --chunk-size 262144"
        ' --output "$experiment_output"'
    ),
    files=[_NP[1]],
)
# v10: v8 without the pool + [Fe/H] core references on the identity map
# (scripts/make_v10_config.py). Predictions at epoch 12: test split (IRFM,
# extra labels), frozen core rows, consistency stars.
MS_V10 = (
    "multisurvey_finetune_20261121_v10",
    "configs/finetune-multisurvey-20261121-v10.yaml",
)
_V10_CK = f"{ROOT}{MS_V10[0]}/finetune_checkpoint_12.pth"
STEPS["ms-multi-v10"] = dict(
    run_id=MS_V10[0],
    gpu=1,
    ram=192,
    cpu=8,
    command=' && "${pixi_run[@]}" '.join(
        [
            f"python -u -m masked_stellar_autoencoder.training.finetune_msa --config {MS_V10[1]}",
            f"python -u scripts/predict_fits_rows.py --config {MS_V10[1]} --checkpoint {_V10_CK}"
            f" --fits {ROOT}{MS_TABLE}/finetune.fits"
            f" --test-split {MS_PAIR['ms-multi-v4'][1]} --irfm --condition-parallax 5"
            f" --extra-labels {ROOT}{REDDENING_V6}/v1_reddening.npz{_PRIOR}"
            ' --out "$experiment_output/multi_v10_test.npz"',
            f"python -u scripts/predict_fits_rows.py --config {MS_V10[1]} --checkpoint {_V10_CK}"
            f" --fits {ROOT}{MS_TABLE_V5}/finetune.fits"
            f" --rows {ROOT}{RESCORE}/rows.npy --condition-parallax 5{_PRIOR}"
            ' --out "$experiment_output/multi_v10_core.npz"',
            f"python -u scripts/predict_fits_rows.py --config {MS_V10[1]} --checkpoint {_V10_CK}"
            f" --fits {ROOT}{CONSIST}/stars.fits --condition-parallax 5{_PRIOR}"
            ' --out "$experiment_output/consistency_v10.npz"',
        ]
    ),
    files=[MS_V10[1], MS_PAIR["ms-multi-v4"][1]],
)
# S1 on v10 (identity [Fe/H] core): likelihood heads on the frozen v10
# latents, labels mapped by v10's maps, MLE/profiles restricted to the label
# support, Neyman sets, same validation table and decision rule as S1.
STEPS["ms-s1-v10"] = dict(
    run_id="likelihood_head_s1_v10_20261121",
    gpu=1,
    ram=128,
    cpu=8,
    command=(
        f"python -u scripts/s1_likelihood_head.py --config {MS_V10[1]}"
        f" --checkpoint {_V10_CK}"
        f" --fits {ROOT}{MS_TABLE_V5}/finetune.fits"
        f" --records {ROOT}{MS_TABLE_V5}/records.npz"
        f" --core-split {ROOT}{RESCORE}/rows_split.npz"
        " --device cuda --threads 8 --chunk-size 262144"
        ' --output "$experiment_output"'
    ),
    files=[MS_V10[1]],
)
# S1 diagnostics: separate the S1 failure causes on the frozen latents
# (latents vs label mapping vs dimension; MLE restricted to label support).
STEPS["ms-s1-diagnostics"] = dict(
    run_id="likelihood_head_s1_diagnostics_20261121",
    gpu=1,
    ram=64,
    cpu=8,
    command=(
        "python -u scripts/s1_diagnostics.py"
        f" --s1-dir {ROOT}likelihood_head_s1_20261120"
        f" --fits {ROOT}{MS_TABLE_V5}/finetune.fits --device cuda --seeds 3"
        ' --output "$experiment_output"'
    ),
    files=[],
)
# Move the MSA data from k-pop to /arc/projects/astroai/msa (copy + verify
# first; delete only after the verify report shows no mismatch).
for _mode in ("copy", "delete"):
    STEPS[f"arc-migrate-{_mode}"] = dict(
        run_id=f"arc_migration_{_mode}_20261120",
        gpu=0,
        cpu=4,
        ram=16,
        command=f"bash scripts/migrate_arc_to_astroai.sh {_mode}",
        files=[],
    )
# v7 ablations: 25 % training subsample, 6 epochs, one change each; four GPU
# sessions run their variants in sequence (a failure does not stop the rest).
from make_v7_configs import ABL_RUN, ABL_TRAIN_ROWS, GROUPS  # noqa: E402

# d03: the wide-binary reference pool is built (once) before training.
_POOL = (
    "python -u scripts/build_binary_pool.py"
    f" --stars {ROOT}{CONSIST}/stars.fits"
    f" --teacher {ROOT}consistency_pred_20261118_v7/consistency_v7.npz"
    f" --targets {ROOT}consistency_targets_20261118.npz --config {MS_V6[1]}"
    f" --output {ROOT}binary_pool_20261119/pool.npz || echo POOL_FAILED"
)
for _g, _names in GROUPS.items():
    _cfgs = [f"configs/ablation-20261118-v7/{n}.yaml" for n in _names]
    _pre = [_POOL] if any(n.startswith("d03") for n in _names) else []
    STEPS[f"ms-ablate-v7-{_g}"] = dict(
        run_id=f"{ABL_RUN}_g{_g}",
        gpu=1,
        ram=192,
        cpu=8,
        command=' && "${pixi_run[@]}" '.join(
            ["mkdir -p " + " ".join(f"{ROOT}{ABL_RUN}/{n}" for n in _names)]
            + _pre
            + [
                "python -u -m masked_stellar_autoencoder.training.finetune_msa"
                f" --config {c} --max-train-rows {ABL_TRAIN_ROWS}"
                f" > {ROOT}{ABL_RUN}/{n}/stdout.log 2>&1"
                f" || echo ABLATION_FAILED {n}"
                for c, n in zip(_cfgs, _names, strict=True)
            ]
        ),
        files=_cfgs,
    )
for _name, (_run, _config) in MS_PAIR.items():
    STEPS[_name] = dict(
        run_id=_run,
        gpu=1,
        ram=96,
        command=(
            "python -u -m masked_stellar_autoencoder.training.finetune_msa"
            f" --config {_config}"
        ),
        files=[_config],
    )
    STEPS[_name + "-eval"] = dict(
        run_id=_run.replace("finetune", "eval"),
        gpu=1,
        ram=96,
        command=(
            "python -u -m masked_stellar_autoencoder.training.eval_ensemble"
            f" --config {_config}"
            f" --checkpoints {ROOT}{_run}/finetune_checkpoint_{MS_EPOCH[_name]}.pth"
            ' --out "$experiment_output" --save-predictions'
        ),
        files=[_config],
    )


# XP-only v3 run. New label groups from census v6 (master sidecar v2:
# highres_literature_extra, kirby2010_dsph, mastar_params; chemistry v2:
# ambre_feros_chem), feature recovery against v6 for every config source,
# source v8 without no-XP stars, full inputs v9, training with xp_only.
CENSUS_XP = "master_label_census_20261111_v6"
SIDECARS_XP = "master_label_sidecars_20261111_v2"
CHEM_XP = "chemistry_labels_20261111_v2"
SOURCE_CONFIG_XP = "configs/master-label-source-20261111-xp.json"
TRAIN_CONFIG_XP = "configs/master-label-six-nsf-fullfit-20261111-xp.yaml"
FEATURES_XP = "master_label_raw_features_20261111_v6"
SOURCE_XP = "expanded_six_source_20261111_v8"
FULL_XP = "expanded_six_source_20261111_v9"
# v3 (20261111) ran 16-star chunks at 2.5 s/update; v4 is the same run with
# 256-star chunks.
TRAIN_XP = "master_label_six_nsf_fullfit_20261112_v4"
STEPS.update(
    {
        "sidecars-xp": dict(
            run_id=SIDECARS_XP,
            gpu=0,
            ram=16,
            command=(
                "python -u scripts/write_master_label_sidecars.py"
                f" --observations {ROOT}{CENSUS_XP}/observations.parquet"
                " --sources highres_literature_extra kirby2010_dsph mastar_params"
                f" --output {ROOT}{SIDECARS_XP}"
                f" --arc-path {ROOT}{SIDECARS_XP}/master-label-sidecar.h5"
            ),
            files=[],
        ),
        "chem-xp": dict(
            run_id=CHEM_XP,
            gpu=0,
            ram=16,
            command=(
                "python -u scripts/build_chemistry_sidecars.py"
                f" --observations {ROOT}{CENSUS_XP}/observations.parquet"
                f" --only ambre_feros_chem --output {ROOT}{CHEM_XP}"
            ),
            files=[],
        ),
        "features-xp": dict(
            run_id=FEATURES_XP,
            gpu=0,
            ram=48,
            command=(
                "python -u scripts/recover_remaining_survey_inputs.py"
                f" --config {SOURCE_CONFIG_XP} --feature-config {FEATURE_CONFIG}"
                f" --parent-run {SOURCE} --output {ROOT}{FEATURES_XP}"
            ),
            files=[SOURCE_CONFIG_XP, FEATURE_CONFIG],
        ),
        "source-xp": dict(
            run_id=SOURCE_XP,
            gpu=0,
            ram=96,
            command=(
                "python -u scripts/extend_full_raw_source.py"
                f" --config {SOURCE_CONFIG_XP} --parent-run {SOURCE}"
                f" --feature-run {FEATURES_XP} --output {ROOT}{SOURCE_XP}"
            ),
            files=[SOURCE_CONFIG_XP],
        ),
        "fullinputs-xp": dict(
            run_id=FULL_XP,
            gpu=0,
            ram=128,
            command=(
                f"python -u scripts/build_full_input_source.py --parent-run {SOURCE_XP}"
                f" --feature-run {GAIA_FEATURES} --feature-run {FEATURES_XP}"
                f" --extra-gaia-dir {GAIA_FEATURES}/gaia-only"
                f" --output {ROOT}{FULL_XP}"
            ),
            files=[],
        ),
        "train-xp": dict(
            run_id=TRAIN_XP,
            gpu=1,
            ram=64,
            command=(
                "python -u scripts/run_expanded_six_training.py"
                f" --config {TRAIN_CONFIG_XP}"
                ' --output "$experiment_output" --reuse-waiting-output'
                " --retry-pre-admission-failure"
            ),
            files=[TRAIN_CONFIG_XP],
        ),
    }
)


# F2: data-driven XP forward model (docs/design-20261120-likelihood-inference.md, section 3):
# emulator of XP coefficients + absolute magnitudes from (Teff, log g, [Fe/H], E(B-V)),
# likelihood with the per-star Gaia XP covariances (sidecar) plus learned fractional
# scatter, parallax term with the Lindegren+2021 zero point; then MLE and profile
# intervals for held-out test rows and the frozen-core rows.
# Run 2 (20261122): E(B-V) anchored in training by the empirical reddening labels
# (training-only; they derive from the labels and BP-RP), per-star (E, distance)
# fitted by Gauss-Newton every batch, train-split core rows in training (held-out
# core rows stay out), v10 labels (identity [Fe/H] core), 2MASS dropped (mismatched in
# the tables), fixed per-star XP factor and float32 at inference. Run 1
# (xp_forward_model_20261120) used the S1 20261120 labels and excluded every core row.
XPFM_RUN = "xp_forward_model_20261122"
XPFM_SIDECAR = "covariance_sidecar_20261120/sidecar_table.h5"
XPFM_LABELS = f"{ROOT}likelihood_head_s1_v10_20261121/labels.npz"  # v10 labels
XPFM_REDDENING = f"{ROOT}{REDDENING_V6}/v5_reddening.npz"  # ebv_star, e_ebv_star
STEPS["ms-xp-forward-model"] = dict(
    run_id=XPFM_RUN,
    gpu=1,
    ram=128,
    cpu=8,
    command=(
        "python -u scripts/run_xp_forward_model.py"
        f" --table {ROOT}{MS_TABLE_V5}/finetune.fits --labels {XPFM_LABELS}"
        f" --reddening-labels {XPFM_REDDENING}"
        f" --covariance-sidecar {ROOT}{XPFM_SIDECAR}"
        f" --core-rows {ROOT}{RESCORE}/rows.npy"
        " --max-train-stars 1000000 --max-heldout-stars 50000 --epochs 20"
        " --nuisance-steps 3 --infer-dtype float32"
        ' --output "$experiment_output"'
    ),
    files=[],
)
# Diagnosis of run 2's inference (attempt 3, s81kdn7v): MLE chi^2/dof 2-5 against ~1
# at the labels, half the stars at the lower E bound, Teff uncorrelated with the
# labels; synthetic stars drawn from the same model are recovered. Exact NLL at the
# labels vs the MLE, start quality, oracle (label) starts and a wide search on 2000
# held-out stars.
STEPS["ms-xp-forward-diagnose"] = dict(
    run_id="xp_forward_diagnose_20261122",
    gpu=1,
    ram=64,
    cpu=8,
    command=(
        "python -u scripts/diagnose_xp_forward_inference.py"
        f" --table {ROOT}{MS_TABLE_V5}/finetune.fits --labels {XPFM_LABELS}"
        f" --checkpoint {ROOT}{XPFM_RUN}/model.pt"
        f" --covariance-sidecar {ROOT}{XPFM_SIDECAR}"
        f" --core-rows {ROOT}{RESCORE}/rows.npy --n 2000"
        ' --output "$experiment_output"'
    ),
    files=[],
)
# Inference only, from run 2's trained model, with the start ranked under the learned
# covariance at each candidate (diagnosis attempt 4: Teff r 0.81 vs -0.07 before) and
# E_MIN -0.15: held-out and frozen-core rows, the same report as run 2.
STEPS["ms-xp-forward-infer"] = dict(
    run_id="xp_forward_infer_20261122",
    gpu=1,
    ram=128,
    cpu=8,
    command=(
        "python -u scripts/run_xp_forward_model.py"
        f" --table {ROOT}{MS_TABLE_V5}/finetune.fits --labels {XPFM_LABELS}"
        f" --reddening-labels {XPFM_REDDENING}"
        f" --covariance-sidecar {ROOT}{XPFM_SIDECAR}"
        f" --core-rows {ROOT}{RESCORE}/rows.npy"
        f" --checkpoint {ROOT}{XPFM_RUN}/model.pt"
        " --max-train-stars 1000000 --max-heldout-stars 50000 --infer-dtype float32"
        ' --output "$experiment_output"'
    ),
    files=[],
)
# Likelihood scans around the labels of 300 held-out stars (1-D Teff and [Fe/H] scans
# under the exact and the known-only covariance; 2-D (Teff, E) grid): why the start
# ranking fails on real stars, and whether a spurious optimum at low E exists.
STEPS["ms-xp-forward-scan"] = dict(
    run_id="xp_forward_scan_20261122",
    gpu=1,
    ram=64,
    cpu=8,
    command=(
        "python -u scripts/scan_xp_forward_likelihood.py"
        f" --table {ROOT}{MS_TABLE_V5}/finetune.fits --labels {XPFM_LABELS}"
        f" --checkpoint {ROOT}{XPFM_RUN}/model.pt"
        f" --covariance-sidecar {ROOT}{XPFM_SIDECAR}"
        f" --reddening-labels {XPFM_REDDENING}"
        f" --core-rows {ROOT}{RESCORE}/rows.npy --n 300"
        ' --output "$experiment_output"'
    ),
    files=[],
)
# P1 (S1 precision): parallax as a parameter with its measurement likelihood
# (latents without the PARALLAX input; heads on theta' = (Teff, log g, [Fe/H],
# log10 parallax) trained on parallax/error >= 10; score + log N(parallax -
# L21 zero point | parallax, error^2), parallax profiled inside the 4-D label
# support) and a 5-head ensemble (mean log-ratio). Reuses the S1 v10 labels;
# the S1 v10 'all' arm joins every report table. Profile intervals on the
# core rows only (coverage uses the label statistics of every test row); 512
# MLE candidates (the 4-D support slice at a measured parallax is smaller than
# the 3-D box). Expected ~2.5 h (2-4 h) on a 12 GB GPU slice, peak ~7-9 GiB.
S1_V10 = "likelihood_head_s1_v10_20261121"
STEPS["ms-s1-v10-plx-ens"] = dict(
    run_id="likelihood_head_s1_v10_plx_ens_20261122",
    gpu=1,
    ram=128,
    cpu=8,
    command=(
        f"python -u scripts/s1_likelihood_head.py --config {MS_V10[1]}"
        f" --checkpoint {_V10_CK}"
        f" --fits {ROOT}{MS_TABLE_V5}/finetune.fits"
        f" --records {ROOT}{MS_TABLE_V5}/records.npz"
        f" --labels {ROOT}{S1_V10}/labels.npz --baseline {ROOT}{S1_V10}"
        f" --sidecar {ROOT}{XPFM_SIDECAR}"
        " --parallax-nuisance --ensemble 5 --profile-rows core --n-candidates 512"
        " --device cuda --threads 8 --chunk-size 32768"
        ' --output "$experiment_output"'
    ),
    files=[MS_V10[1]],
)
# Core three, step 1: the unbiased S1 'all' arm (all labelled stars, latent with the
# full input, no parallax cut; +0.05/+0.07 below -2.5 on the held-out core) as a
# 5-head ensemble (mean log-ratio) to cut its scatter; the parallax ensemble's
# 1 -> 5 heads cut scatter in every bin without adding bias. Member 0 alone is
# reported for the ensemble effect; the parallax-ensemble arm joins the tables.
STEPS["ms-s1-v10-ens"] = dict(
    run_id="likelihood_head_s1_v10_ens_20261122",
    gpu=1,
    ram=128,
    cpu=8,
    command=(
        f"python -u scripts/s1_likelihood_head.py --config {MS_V10[1]}"
        f" --checkpoint {_V10_CK}"
        f" --fits {ROOT}{MS_TABLE_V5}/finetune.fits"
        f" --records {ROOT}{MS_TABLE_V5}/records.npz"
        f" --labels {ROOT}{S1_V10}/labels.npz"
        f" --baseline {ROOT}likelihood_head_s1_v10_plx_ens_20261122 --baseline-arms plx"
        " --arms all --ensemble 5 --profile-rows core"
        " --device cuda --threads 8 --chunk-size 32768"
        ' --output "$experiment_output"'
    ),
    files=[MS_V10[1]],
)
# S2 (product B, docs/design-20261122-data-driven-inference.md section 6, plan step
# 4, B0): distributional heads on the frozen v10 latents of S1 v10 (latent.npy,
# predictions.npz, labels.npz): conditional spline flow, Student-t mixture and
# single Student-t, all with errors-in-variables training, plus the flow without
# EIV; 5-member ensembles; natural training distribution (2M split-0 stars, no
# balanced sampling); early stopping and split/Mondrian conformal calibration on
# disjoint halves of split 1; scored against the posterior head and the S1 v10
# (and S1 plx-ensemble) MLEs on the test split and the held-out frozen core.
# Expected ~1.5 h (1-3 h) on a 12 GB GPU slice, peak ~5 GiB GPU, ~10 GB RAM.
S2_RUN = "distributional_heads_s2_v10_20261122"
STEPS["ms-s2-distributional-heads"] = dict(
    run_id=S2_RUN,
    gpu=1,
    ram=128,
    cpu=8,
    command=(
        "python -u scripts/s2_distributional_heads.py"
        f" --inputs {ROOT}{S1_V10}"
        f" --records {ROOT}{MS_TABLE_V5}/records.npz"
        f" --core-rows {ROOT}{RESCORE}/rows.npy"
        f" --baseline {ROOT}{S1_V10}"
        f" --baseline {ROOT}likelihood_head_s1_v10_plx_ens_20261122 --baseline-arms all,plx"
        " --heads flow,tmix,gmix,t,flow_noeiv --ensemble 5 --max-train 2000000"
        " --device cuda --threads 8"
        ' --output "$experiment_output"'
    ),
    files=[],
)
# S3 (distance and E(B-V) as first-class outputs; design note 20261122 sections 1-3,
# 6): joint p(s = ln d/kpc, E(B-V) | z) heads on the frozen v10 latents of the S1
# parallax ensemble (PARALLAX hidden from the encoder), trained by the exact marginal
# likelihood of every star's Gaia parallax (L21 zero point from the sidecar, error
# inflation fitted per G bin; no parallax cut, no inversion, negative parallaxes kept)
# and of the empirical reddening labels (errors in variables). Families: 2-D Gaussian
# mixture and 2-D conditional spline flow, 5-member ensembles, natural distribution
# (3M split-0 stars). Validation on the test split: parallax PIT / coverage per G and
# predicted S/N, mean parallax pull per G and [Fe/H], precise-parallax distance moduli
# per G, [Fe/H] and frozen core, E vs labels and vs SFD at |b| > 60 deg, Hunt+24 open
# clusters. Second command: the beyond-XP stage (XP coefficients hidden, the table
# re-encoded) on the test rows, then the report again. Expected ~3 h (2-4.5 h) on a
# 12 GB GPU slice (flow training ~1-1.5 h, gmix ~20 min, encoding ~30 min), peak
# ~7 GiB GPU, ~20 GB RAM.
S3_RUN = "distance_extinction_s3_v10_20261122"
_OC = "/arc/projects/k-pop/catalogues/OpenClusters"
_S3 = (
    "python -u scripts/s3_distance_extinction.py"
    f" --inputs {ROOT}likelihood_head_s1_v10_plx_ens_20261122"
    f" --labels {ROOT}{S1_V10}/labels.npz --config {MS_V10[1]}"
    f" --fits {ROOT}{MS_TABLE_V5}/finetune.fits --sidecar {ROOT}{XPFM_SIDECAR}"
    f" --reddening {XPFM_REDDENING} --core-rows {ROOT}{RESCORE}/rows.npy"
    f" --members {_OC}/members.fits --clusters-table {_OC}/clusters.fits"
    " --families gmix,flow --ensemble 5 --max-train 3000000"
    " --device cuda --threads 8"
    ' --output "$experiment_output"'
)
STEPS["ms-s3-distance-extinction"] = dict(
    run_id=S3_RUN,
    gpu=1,
    ram=128,
    cpu=8,
    command=' && "${pixi_run[@]}" '.join(
        [
            f"{_S3} --stages data,clusters,train,predict,report",
            f"{_S3} --stages noxp,report --force --checkpoint {_V10_CK}",
        ]
    ),
    files=[MS_V10[1]],
)


# S3 v2 (2026-11-23): fitted E-label noise (kappa_E per G bin + outlier fraction),
# fitted parallax zero-point uncertainty, and heads trained on a 50/50 random mix of
# full and XP-hidden latents (0/1 flag input; the attempt-3 XP-hidden latents are
# reused), on all 4.70M train-split rows. Parallel sessions share one output dir:
# ``ms-s3v2-gmix`` builds the data stages, writes the sentinel ``data_ready`` and
# trains the 5 gmix members; ``ms-s3v2-flow-<k>`` each wait for the sentinel and
# train flow member k; ``ms-s3v2-final`` (launched once every head exists) runs
# predict, noxp and the report.
S3V2_OUT = ROOT + "distance_extinction_s3_v2_20261123"
_S3V2 = (
    _S3.replace(' --output "$experiment_output"', f" --output {S3V2_OUT}").replace(
        " --max-train 3000000", " --max-train 4700000"
    )
    + " --e-noise fit --fit-zp-sigma --xp-mix 0.5"
    + f" --noxp-inputs {ROOT}{S3_RUN}/noxp"
)
STEPS["ms-s3v2-gmix"] = dict(
    run_id="distance_extinction_s3_v2_gmix_20261123",
    gpu=1,
    ram=128,
    cpu=8,
    command=' && "${pixi_run[@]}" '.join(
        [
            f"{_S3V2} --stages data,clusters",
            f"touch {S3V2_OUT}/data_ready",
            f"{_S3V2} --stages train --families gmix",
        ]
    ),
    files=[MS_V10[1]],
)
for _k in range(5):
    STEPS[f"ms-s3v2-flow-{_k}"] = dict(
        run_id=f"distance_extinction_s3_v2_flow{_k}_20261123",
        gpu=1,
        ram=96,
        cpu=8,
        command=f"{_S3V2} --wait-for {S3V2_OUT}/data_ready --stages train"
        f" --families flow --train-members {_k} --epochs 12",
        files=[MS_V10[1]],
    )
# gmix members one per session (one session trains a member in ~2 h), and flow
# member 2 again (attempt 1 diverged in epoch 0) with another seed and half the step.
for _k in range(1, 5):
    STEPS[f"ms-s3v2-gmix-{_k}"] = dict(
        run_id=f"distance_extinction_s3_v2_gmix{_k}_20261123",
        gpu=1,
        ram=96,
        cpu=8,
        command=f"{_S3V2} --wait-for {S3V2_OUT}/data_ready --stages train"
        f" --families gmix --train-members {_k}",
        files=[MS_V10[1]],
    )
for _k in range(5):  # retrain flow member k (another seed, half the step)
    STEPS[f"ms-s3v2-flow-{_k}b"] = dict(
        run_id=f"distance_extinction_s3_v2_flow{_k}b_20261123",
        gpu=1,
        ram=96,
        cpu=8,
        command=f"{_S3V2} --stages train --families flow --train-members {_k}"
        " --epochs 12 --seed 100 --lr 5e-4 --force",
        files=[MS_V10[1]],
    )
# Second final pass once the retrained flow members exist (the first final pass
# may run with gmix only: predict/noxp skip a family with missing members).
STEPS["ms-s3v2-final-2"] = dict(
    run_id="distance_extinction_s3_v2_final2_20261123",
    gpu=1,
    ram=128,
    cpu=8,
    command=f"{_S3V2} --stages predict,noxp,report --force",
    files=[MS_V10[1]],
)
STEPS["ms-s3v2-final"] = dict(
    run_id="distance_extinction_s3_v2_final_20261123",
    gpu=1,
    ram=128,
    cpu=8,
    command=f"{_S3V2} --stages predict,noxp,report",
    files=[MS_V10[1]],
)


# S3 v2.1 (gmix only): the outlier E-label error is a fitted lambda x the quoted
# error (in v2 it was 4 x kappa_E x quoted, as narrow as the core with kappa_E ~ 0.3,
# so the predictive widened to cover the label tails: E coverage 0.90 at 68 %).
S3V21_OUT = ROOT + "distance_extinction_s3_v21_20261123"
_S3V21 = _S3V2.replace(f" --output {S3V2_OUT}", f" --output {S3V21_OUT}") + (
    " --families gmix"
)
for _k in range(5):
    _cmd = f"{_S3V21} --stages train --train-members {_k}"
    if _k == 0:
        _cmd = ' && "${pixi_run[@]}" '.join(
            [f"{_S3V21} --stages data,clusters", f"touch {S3V21_OUT}/data_ready", _cmd]
        )
    else:
        _cmd = _cmd.replace(
            " --stages train", f" --wait-for {S3V21_OUT}/data_ready --stages train"
        )
    STEPS[f"ms-s3v21-gmix-{_k}"] = dict(
        run_id=f"distance_extinction_s3_v21_gmix{_k}_20261123",
        gpu=1,
        ram=128 if _k == 0 else 96,
        cpu=8,
        command=_cmd,
        files=[MS_V10[1]],
    )
STEPS["ms-s3v21-final"] = dict(
    run_id="distance_extinction_s3_v21_final_20261123",
    gpu=1,
    ram=128,
    cpu=8,
    command=f"{_S3V21} --stages predict,noxp,report",
    files=[MS_V10[1]],
)


# P0: freeze msa-split-v1 (docs/programme/data.md section 3) for all 1,811,709,771
# Gaia DR3 sources. CPU only: streams source_id, has_xp_continuous and the G/BP/RP
# magnitudes of the 2,016 HATS partitions of /arc/projects/hats/gaia/dr3 with 8
# worker processes, plus the HR23/EB21 group and reserved catalogues.
# Attempt 1 (session fekqgpk6) reserved the GBS benchmarks by their float-rounded
# GaiaDR3 ids (107 of 192 not in DR3); attempt 2 rebuilds the freeze in place with
# the float64 rounding superset (it used --force; removed after the freeze so a
# relaunch cannot overwrite the frozen split).
SPLIT_V1 = "msa_split_v1"
STEPS["msa-split-v1"] = dict(
    run_id=SPLIT_V1,
    gpu=0,
    ram=48,
    cpu=8,
    command=(
        "python -u scripts/build_msa_split_v1.py --workers 8"
        ' --output "$experiment_output"'
    ),
    files=[],
)


# P1 pilot of the Gaia-anchored master (docs/gaia-master-data.md, "Pilot"):
# xmatcher ray-anchor on Gaia DR3 partitions 2/69 (coarse, 14 surveys incl. HSC)
# and 6/42837 (fine, bulge, VVVX) against every community tree read in place.
# CPU only. xmatcher is private, so its source is a tarball on ARC (sfabbro/xmatcher
# main at XMATCHER_PILOT_COMMIT, checked by sha256). The HATS pilot goes to
# /arc/projects/astroai/msa/xmatcher/pilot_gaia_master.hats, the report to
# runs/<run_id>/; nothing is written under /arc/projects/hats.
# v1 (session ozv1t6ad, xmatcher 9b2d810) stopped in its first task: AllWISE's
# motion fit, wired as proper motion, moved a source by 1630" (halo check);
# xmatcher ffa5e23 no longer propagates AllWISE. v2 reruns with it.
XMATCHER_PILOT_COMMIT = "ffa5e23ad61fb77875211f895a66427abf67dae3"
XMATCHER_PILOT_TARBALL = (
    "/arc/projects/astroai/msa/launcher/xmatcher_src/"
    f"xmatcher-{XMATCHER_PILOT_COMMIT}.tar.gz"
)
XMATCHER_PILOT_SHA256 = (
    "19d3156393ba9c2c5a508ea0c3a1e2bc1eedbf0d1e52da0e46323fd0272b7cc5"
)
STEPS["gaia-master-pilot"] = dict(
    run_id="gaia_master_pilot_20261124_v2",
    gpu=0,
    ram=128,
    cpu=16,
    command=(
        'bash scripts/run_gaia_master_pilot.sh --report "$experiment_output"'
        f" --xmatcher-tarball {XMATCHER_PILOT_TARBALL}"
        f" --xmatcher-sha256 {XMATCHER_PILOT_SHA256}"
        " --anchor-partitions 2/69,6/42837"
    ),
    files=[],
)
# v3: xmatcher 6d65857 (memory-aware Ray tasks, concurrent partition reads, no
# propagation of surveys that cannot move) on 2/69 again (before/after), 2/133
# (largest estimated task: 289M Euclid DR1 candidate rows) and 5/8283 (LMC: VMC
# and Euclid). Separate output tree next to the v2 pilot.
XMATCHER_V3_COMMIT = "6d6585767f5ee517bb47ebd9e3ba1c4d38feded2"
XMATCHER_V3_SHA256 = "562eebb69bad83269c037833026669ad71c1a54493f8da94d47b5158e98dc1e4"
STEPS["gaia-master-pilot-v3"] = dict(
    run_id="gaia_master_pilot_20261124_v3",
    gpu=0,
    ram=128,
    cpu=16,
    command=(
        'bash scripts/run_gaia_master_pilot.sh --report "$experiment_output"'
        " --xmatcher-tarball /arc/projects/astroai/msa/launcher/xmatcher_src/"
        f"xmatcher-{XMATCHER_V3_COMMIT}.tar.gz"
        f" --xmatcher-sha256 {XMATCHER_V3_SHA256}"
        " --anchor-partitions 2/69,2/133,5/8283"
        " --out /arc/projects/astroai/msa/xmatcher/pilot_gaia_master_v3.hats"
    ),
    files=[],
)
# P1 full run (proposed after the pilots; launch only when asked): every Gaia DR3
# partition, same surveys and checks, xmatcher 266e85c (v3 code + conservative
# task memory model + concurrent plan footers). Estimated 3-5 h on 16 cores /
# 128 GiB, ~0.45 TB output (docs/gaia-master-data.md, "Full run").
XMATCHER_FULL_COMMIT = "266e85ce115269e453b5a97b259f31550699af7b"
XMATCHER_FULL_SHA256 = (
    "99a626ad5bcf52e4c05fd66c74a0701d2a46c643744046318efdbce298d95572"
)
STEPS["gaia-master-full"] = dict(
    run_id="gaia_master_full_v1",
    gpu=0,
    ram=128,
    cpu=16,
    command=(
        'bash scripts/run_gaia_master_pilot.sh --report "$experiment_output"'
        " --xmatcher-tarball /arc/projects/astroai/msa/launcher/xmatcher_src/"
        f"xmatcher-{XMATCHER_FULL_COMMIT}.tar.gz"
        f" --xmatcher-sha256 {XMATCHER_FULL_SHA256}"
        " --anchor-partitions all"
        " --out /arc/projects/astroai/msa/xmatcher/gaia_master.hats"
        " --expected-rows 1811709771 --skip-estimate"
    ),
    files=[],
)
# Full-run task estimates alone (the pilots' estimate step failed on Euclid's
# Npix=N/ directory partitions): candidate rows and bytes per anchor partition.
STEPS["gaia-master-estimate"] = dict(
    run_id="gaia_master_estimate_20261124",
    gpu=0,
    ram=32,
    cpu=16,
    command=(
        'bash scripts/run_gaia_master_pilot.sh --report "$experiment_output"'
        f" --xmatcher-tarball {XMATCHER_PILOT_TARBALL}"
        f" --xmatcher-sha256 {XMATCHER_PILOT_SHA256} --estimate-only"
    ),
    files=[],
)


# QA of the v10 chain with the single evaluator (scripts/evaluate_model.py):
# stage the competitor rows (Andrae 2023, SHBoost, StarHorse 2023) of the TEST
# stars of the v10 prediction files; the evaluation itself reads the slim files.
# Attempt 1 (uajdsmxr) staged Andrae and StarHorse; its SHBoost reader failed,
# attempt 2 reads the SHBoost parts one file at a time; attempt 3 parses Andrae's
# in_training_sample text flag ('True '/'False', every row read as True before).
QA_V10 = "qa_v10_20261124"
_V10 = ROOT + "multisurvey_finetune_20261121_v10/"
STEPS["qa-v10-stage"] = dict(
    run_id=QA_V10 + "_stage",
    gpu=0,
    ram=48,
    cpu=4,
    command=(
        "python -u scripts/evaluate_model.py"
        f" --predictions posterior_test={_V10}multi_v10_test.npz"
        f" --predictions posterior_core={_V10}multi_v10_core.npz"
        f" --predictions s2_flow={ROOT}distributional_heads_s2_v10_20261122/s2_predictions_flow.npz"
        f" --predictions s3_gmix={ROOT}distance_extinction_s3_v21_20261123/s3_predictions_gmix.npz"
        f" --predictions s1_all_ens={ROOT}likelihood_head_s1_v10_ens_20261122/s1_predictions.npz"
        " --competitor andrae2023=/arc/projects/k-pop/catalogues/table-1.fits.gz"
        " --competitor shboost=/arc/projects/k-pop/catalogues/shboost"
        " --competitor starhorse2023=/arc/projects/k-pop/catalogues/starhorse_ages"
        ' --stage-competitors "$experiment_output/competitors"'
    ),
    files=[],
)


# P3 (docs/programme/README.md section 6): MSA-IN v1a photometry (data.md section 2.7)
# of all 1,811,709,771 Gaia DR3 sources in the gaia/dr3 HATS layout, the input tree of
# the v11 encoder (configs/pretrain-v11.yaml). CPU only: stages the source_id-keyed
# adql_matches (PS1 ids + photometry, SDSS, CatWISE) and SkyMapper DR4 as sorted column
# stores under the run directory (~150 GB transient, removed when complete), validates
# each table's pairing on a whole-sky sample (failing tables and partitions masked),
# then streams the 2,016 Gaia partitions with 16 workers; SFD from catalogues/sfd.
# 2MASS is masked (adql_matches/twomass.fits is mis-keyed). Attempt 1 (z2lilwcf, 37
# min) built the table with the mis-keyed 2MASS (r(G, Ks) = 0.005: checks failed) and
# SkyMapper joined on its float64-rounded Gaia ids; attempt 2 reuses the PS1, SDSS
# and CatWISE stores, re-stages SkyMapper with positions (id + 1" position match),
# masks 2MASS and validates every table's pairing before the build. Attempt 2
# (t35rl8o3) read SkyMapper's mean_epoch (an MJD) as a year, so the position match
# failed and SkyMapper failed the validation; stopped before the build. Attempt 3
# was never submitted (CANFAR outage). Attempt 4 propagates Gaia positions to the MJD
# epoch, looks SkyMapper rows up by exact and rounded id, and tests pairs on G < 19.
PHOT_V1A = ROOT + "msa_tables_v2/photometry_v1a"
STEPS["photometry-v1a"] = dict(
    run_id="photometry_v1a_20261124",
    gpu=0,
    ram=128,
    cpu=16,
    command=(
        "python -u scripts/build_photometry_v1a.py --workers 16 --sort-workers 2"
        f' --output {PHOT_V1A} --work "$experiment_output" --clean-staging'
    ),
    files=[],
)
# P4 GPU pilot of the v11 encoder on real data (encoder-v11.md section 9), one GPU
# slice, ~2 h: the production configuration on the FIT rows of the first 200 Gaia
# partitions, a 2,000-step schedule run as two segments (the second resumes from
# latest.pt at step 500), then 400 steps with 16 latents. Each segment has a wall
# limit; the run logs rows/s, data wait, GPU memory, every loss term and the DEV
# filter-integral zero points. Outputs in runs/pretrain_v11_pilot_20261124/{l32,l16}.
_PV11 = "python -u -m masked_stellar_autoencoder.training.pretrain_v11"
STEPS["v11-pilot"] = dict(
    run_id="pretrain_v11_pilot_20261124",
    gpu=1,
    ram=64,
    cpu=8,
    # the entrypoint runs under set -e: a segment that hits its wall limit must not
    # stop the next one
    command=' ; "${pixi_run[@]}" '.join(
        f'{seg} || echo "v11 pilot segment {i} exited $?"'
        for i, seg in enumerate(
            [
                f"timeout 40m {_PV11} --config configs/pretrain-v11-pilot.yaml --max-steps 500",
                f"timeout 55m {_PV11} --config configs/pretrain-v11-pilot.yaml",
                f"timeout 20m {_PV11} --config configs/pretrain-v11-pilot-l16.yaml --max-steps 400",
            ],
            1,
        )
    ),
    files=[],
)


# P4 re-pilot on the 40 GB GPU slices (Dec 2026): the 200-partition pilot of v11-pilot
# with micro-batches sized for 40 GB, gradient checkpointing on (the production setting,
# ~13k XP rows per micro-batch) then off (~4.1k), 1,000 steps each with a wall limit.
# Decides the checkpointing setting of configs/pretrain-v11.yaml and gives rows/s for
# the full-pass plan. Outputs in runs/pretrain_v11_pilot_40gb_20261203/{ckpt,nockpt}.
STEPS["v11-pilot-40gb"] = dict(
    run_id="pretrain_v11_pilot_40gb_20261203",
    gpu=1,
    ram=64,
    cpu=8,
    command=' ; "${pixi_run[@]}" '.join(
        f'{seg} || echo "v11 40 GB pilot segment {i} exited $?"'
        for i, seg in enumerate(
            [
                f"timeout 50m {_PV11} --config configs/pretrain-v11-pilot-40gb.yaml --max-steps 1000",
                f"timeout 50m {_PV11} --config configs/pretrain-v11-pilot-40gb-nockpt.yaml --max-steps 1000",
            ],
            1,
        )
    ),
    files=[],
)


# E(B-V) labels v7 (training/reddening_sed.py, scripts/build_reddening_labels_v7.py):
# every colour of photometry_v1a (Gaia, SDSS, SkyMapper, PS1, CatWISE; 2MASS masked)
# against intrinsic colours fitted per survey on low-dust msa-split-v1 FIT stars; a
# data-driven reddening vector (2SLS with the line-of-sight map as instrument, BP-RP
# scale of Casagrande et al. 2021); fitted photometric, intrinsic and label noise;
# per-star GLS E(B-V) with sigma and chi^2. Map: CSFD (Chiang 2023, SFD without the
# extragalactic CIB imprint; Zenodo 8207175, copied to catalogues/csfd). Replaces the
# BP-RP-only v6 labels. CPU only.
EBV_V7 = "reddening_labels_20261201_v7"
STEPS["ebv-labels-v7"] = dict(
    run_id=EBV_V7,
    gpu=0,
    # 16 cores / 128 GB stayed Pending for 2 h (attempt 2); the fit peaks well
    # under 64 GB (records streamed per survey, estimate in 100k-star chunks)
    ram=64,
    cpu=8,
    command=(
        "python -u scripts/build_reddening_labels_v7.py"
        f" --records {ROOT}{MASTER_R}/records --phot-root {PHOT_V1A}/dataset"
        f" --split-freeze {ROOT}msa_split_v1"
        " --conatal-tar /arc/projects/astroai/msa/analysis/consistency/diag_data_vizier_cfa.tar.gz"
        f" --compare {ROOT}reddening_labels_20261118_v6/v5_reddening.npz"
        " --map csfd --csfd-dir /arc/projects/astroai/msa/catalogues/csfd"
        ' --workers 8 --out "$experiment_output"'
    ),
    files=[],
)


# E(B-V) labels v7.1: v7 plus fitted magnitude terms per colour (saturation onset and
# non-linearity; v7 showed PS1 i/z/y +0.4 sigma at G 13.5-15, SDSS u/z saturated at
# G < 13.5), desi_dr1_sp dropped, wide-binary pulls by separation and dG (v7 pair
# pulls had NMAD 1.58 against 0.98 for BP-RP alone: blending suspected). Same data,
# resources and command as ebv-labels-v7; its own run directory.
EBV_V71 = "reddening_labels_20261203_v7p1"
STEPS["ebv-labels-v7p1"] = dict(STEPS["ebv-labels-v7"], run_id=EBV_V71)


# E(B-V) labels v7.2 on Gaia DR4 (released 2 Dec 2026; HATS trees /arc/projects/hats/
# gaia/dr4 and dr4_dr3_neighbourhood): DR3 keys through probable_match (data.md 3.8),
# DR4 G/BP/RP, neighbour contamination features within 16" from all DR4 sources, a
# fitted blending variance per colour (v7.1 wide-binary pulls: NMAD 8.4 below 2",
# 3.1 at 2-4", 1.1 beyond 16"), Teff-dependent label-noise floors and the rejected
# colour per star. Survey photometry stays photometry_v1a (DR3-keyed).
EBV_V72 = "reddening_labels_20261208_v7p2"
STEPS["ebv-labels-v7p2"] = dict(
    STEPS["ebv-labels-v7"],
    run_id=EBV_V72,
    command=STEPS["ebv-labels-v7"]["command"].replace(
        " --workers 8",
        " --gaia dr4 --dr4-root /arc/projects/hats/gaia/dr4"
        " --dr4-nbhd /arc/projects/hats/gaia/dr4_dr3_neighbourhood --workers 8",
    ),
)
assert "--gaia dr4" in STEPS["ebv-labels-v7p2"]["command"]


# Published label catalogues in their original form (configs/label-catalogues.yaml,
# scripts/label_catalogues.py): Gaia DR4 AP tables missing from the HATS tree, the XP
# label catalogues, survey compilations, distances, StarHorse and 3D dust, checked
# against the archives' sizes and MD5s, into catalogues/labels/<name>/original; then
# the ready copies (catalogues/labels/<name>/ready). Tier 1 (entries up to 36 GB, so
# All The Stars is in; about 235 GB) first; the large ones (DR4 ap_xp 298 GB, StarHorse
# 2021, Bailer-Jones, Hattori, Zhang & Green 2024) wait for the astroai free-space check.
# CPU and network only. Attempt 1 failed every download with "Tunnel connection failed:
# 403": the job's loopback tunnel (canfar_dns_proxy.py; worker DNS is broken) admitted
# only the package hosts. The archive hosts are now in launch_decision_wave.addresses().
_LC = "python -u scripts/label_catalogues.py"
STEPS["label-catalogues-tier1"] = dict(
    run_id="label_catalogues_20261217_tier1",
    gpu=0,
    ram=32,
    cpu=8,
    command=(
        f'mkdir -p "$experiment_output" && "${{pixi_run[@]}}" {_LC} fetch --all --max-gb 36'
        ' --workers 8 2>&1 | tee "$experiment_output/fetch.log";'
        f' "${{pixi_run[@]}}" {_LC} prepare --all --max-gb 36'
        ' 2>&1 | tee "$experiment_output/prepare.log"'
    ),
    files=[],
)


# The AIP catalogues (S3 on port 9000) failed in tier 1 attempt 2 with "Tunnel
# connection failed: 502": the tunnel admitted port 9000 but dialled 443 upstream (fixed
# in canfar_dns_proxy.py). Fetch and prepare only those, beside the running tier 1.
STEPS["label-catalogues-aip"] = dict(
    run_id="label_catalogues_20261218_aip",
    gpu=0,
    ram=32,
    cpu=8,
    command=(
        f'mkdir -p "$experiment_output" && "${{pixi_run[@]}}" {_LC} fetch shboost2024'
        ' starhorse_spec2023 --workers 8 2>&1 | tee "$experiment_output/fetch.log";'
        f' "${{pixi_run[@]}}" {_LC} prepare shboost2024 starhorse_spec2023'
        ' 2>&1 | tee "$experiment_output/prepare.log"'
    ),
    files=[],
)

# The five large published catalogues (~550 GB): one fetch per catalogue, in
# parallel (Zenodo and the Heidelberg dump are per-connection slow), then the ready
# copy for those with a registry mapping. Originals go to the registry root; the
# public HATS builds come after.
_LARGE = (
    "gaia_dr4_ap_xp",
    "starhorse2021",
    "bailer_jones2021",
    "hattori2025",
    "zhang_green2024_rv",
)
_PREP = ("gaia_dr4_ap_xp", "starhorse2021", "bailer_jones2021", "hattori2025")
STEPS["label-catalogues-large"] = dict(
    run_id="label_catalogues_20261218_large",
    gpu=0,
    ram=48,
    cpu=8,
    command=(
        'mkdir -p "$experiment_output" && for n in '
        + " ".join(_LARGE)
        + f'; do ( "${{pixi_run[@]}}" {_LC} fetch "$n" --workers 4'
        ' > "$experiment_output/fetch-$n.log" 2>&1; case " '
        + " ".join(_PREP)
        + f' " in *" $n "*) "${{pixi_run[@]}}" {_LC} prepare "$n"'
        ' > "$experiment_output/prepare-$n.log" 2>&1;; esac ) & done; wait;'
        ' tail -n 3 "$experiment_output"/*.log'
    ),
    files=[],
)

# Ready copy for StarHorse spectroscopic (originals fetched by label-catalogues-aip;
# its mapping was added after that job's commit).
STEPS["label-catalogues-starhorse-spec"] = dict(
    run_id="label_catalogues_20261218_starhorse_spec",
    gpu=0,
    ram=16,
    cpu=4,
    command=(
        f'mkdir -p "$experiment_output" && "${{pixi_run[@]}}" {_LC} prepare'
        ' starhorse_spec2023 2>&1 | tee "$experiment_output/prepare.log"'
    ),
    files=[],
)

# Tier-1 ready copies: the tier-1 job stopped after its fetch (three fetch failures
# made the step exit before prepare). Fetch bayestar19 again (Dataverse redirects to
# dvn-cloud-iqss), then build every ready copy up to 36 GB with today's code (which
# writes the category), except shboost2024 (already built by label-catalogues-aip).
STEPS["label-catalogues-tier1-prepare"] = dict(
    run_id="label_catalogues_20261218_tier1_prepare",
    gpu=0,
    ram=32,
    cpu=8,
    command=(
        f'mkdir -p "$experiment_output" && {{ "${{pixi_run[@]}}" {_LC} fetch bayestar19'
        ' 2>&1 | tee "$experiment_output/fetch.log" || true; };'
        f' "${{pixi_run[@]}}" {_LC} prepare --all --max-gb 36 --exclude shboost2024'
        ' 2>&1 | tee "$experiment_output/prepare.log"'
    ),
    files=[],
)

# Read-only audit of every HATS catalogue under /arc/projects/hats, the community tree
# Pensus maintains (docs/hats-survey-audit-20261124.md): directory listings, small
# metadata files, every partition footer, a stratified sample of partitions (with a
# Gaia DR3-anchored multiplicity check) and full coordinate scans of the small trees
# and the rebuild candidates. CPU only; nothing is written under /arc/projects/hats
# (the script refuses an output there); results go to runs/<run_id>/.
STEPS["hats-survey-audit"] = dict(
    run_id="hats_survey_audit_20261124",
    gpu=0,
    ram=96,
    cpu=16,
    command=(
        "python -u scripts/audit_hats_community.py --root /arc/projects/hats"
        ' --output "$experiment_output" --workers 16 --max-hours 8'
    ),
    files=[],
)
# Follow-up (session umd2ni2t found them in samples): tree-wide counts of the Legacy
# Surveys DR11 north/south twins, PS1 single detections, Pristine duplicate source_id,
# SDSS id vs THING_ID, S-PLUS field-overlap twins, GALEX zero points and Euclid wide
# detection flags; results next to the main audit's, in followup/.
STEPS["hats-survey-audit-followup"] = dict(
    run_id="hats_survey_audit_20261124_followup",
    gpu=0,
    ram=96,
    cpu=16,
    command=(
        "python -u scripts/audit_hats_community.py --root /arc/projects/hats"
        " --output /arc/projects/astroai/msa/runs/hats_survey_audit_20261124/followup"
        " --workers 16 --stages followup --max-hours 4"
    ),
    files=[],
)

# All The Stars (catalogues/labels/all_the_stars2026/original, one 35 GB parquet keyed on
# Gaia DR4) on the msa-split-v1 TEST stars against surveys it does not train on, and next
# to the v10 heads on the same stars (scripts/score_all_the_stars.py). CPU only. The run
# stops with the file's column list if a column name is not recognised; add --set-column.
STEPS["score-all-the-stars"] = dict(
    run_id="all_the_stars_score_20261224",
    gpu=0,
    ram=64,
    cpu=8,
    command=(
        "python -u scripts/score_all_the_stars.py --workers 6"
        f" --predictions s2_flow={ROOT}distributional_heads_s2_v10_20261122/s2_predictions_flow.npz"
        f" --predictions s1_all_ens={ROOT}likelihood_head_s1_v10_ens_20261122/s1_predictions.npz"
        f" --competitor andrae2023={ROOT}{QA_V10}_stage/competitors/andrae2023.parquet"
        f" --competitor shboost={ROOT}{QA_V10}_stage/competitors/shboost.parquet"
        ' --out "$experiment_output"'
    ),
    files=[],
)
# Its rows for the held-out stars of the pretraining control and of labels-v11.
STEPS["all-the-stars-rows"] = dict(
    run_id="all_the_stars_rows_20261229",
    gpu=0,
    ram=32,
    cpu=4,
    command=(
        "python -u scripts/score_all_the_stars.py --workers 4"
        f" --rows-of {ROOT}pretraining_control_20261224/data/stars.npz"
        ' --out "$experiment_output"'
    ),
    files=[],
)


# Does the label-free pretraining help (scripts/pretraining_control.py)? Trees, the v10
# encoder from random weights and the same encoder from the pretraining checkpoint, with
# and without faint-star noise added to the training stars, on FIT and DEV of
# msa-split-v1. One GPU slice; about 30 GB at the peak (the trees' two copies of the
# table in float64). A run that is stopped continues from its last finished
# arm when the script is called again with the same --out.
STEPS["pretraining-control"] = dict(
    run_id="pretraining_control_20261224",
    gpu=1,
    ram=64,
    cpu=8,
    command=(
        f"python -u scripts/pretraining_control.py --config {MS_V10[1]}"
        f" --table {ROOT}{MS_TABLE_V5}/finetune.fits"
        f" --labels {ROOT}{S1_V10}/labels.npz --sidecar {ROOT}{XPFM_SIDECAR}"
        f' --freeze {ROOT}msa_split_v1 --device cuda --out "$experiment_output"'
    ),
    files=[MS_V10[1]],
)
# The same experiment on the arrays of that run, with three things corrected: the input
# scaler is chosen by what the checkpoint predicts for hidden XP coefficients, the trees
# may grow until they stop improving, and the learning rates go down to 3e-5. The check
# reads the scalers and the checkpoint only (CPU, minutes): with the pretraining's own
# scaler the loss should be the 0.838 logged at epoch 26.
_CONTROL_2 = (
    f"python -u scripts/pretraining_control.py --config {MS_V10[1]}"
    f" --prepared {ROOT}pretraining_control_20261224/data --freeze {ROOT}msa_split_v1"
    ' --out "$experiment_output"'
)
STEPS["pretraining-control-check"] = dict(
    run_id="pretraining_control_check_20261226",
    gpu=0,
    ram=48,
    cpu=8,
    command=_CONTROL_2 + " --device cpu --stages prepare",
    files=[MS_V10[1]],
)
STEPS["pretraining-control-2"] = dict(
    run_id="pretraining_control_20261226",
    gpu=1,
    ram=64,
    cpu=8,
    command=_CONTROL_2 + " --device cuda",
    files=[MS_V10[1]],
)

# Which labels does the sensus release hold for how many stars, how well do its
# catalogues agree, and how do the errors of Teff, log g and [Fe/H] go together
# (scripts/label_coverage.py)? CPU only; reads, and writes small tables.
STEPS["label-coverage"] = dict(
    run_id="label_coverage_20261227",
    gpu=0,
    ram=96,
    cpu=16,
    command=(
        "python -u scripts/label_coverage.py --workers 14"
        " --release /arc/projects/hats/sensus/20261227"
        f" --predictions {ROOT}pretraining_control_20261224"
        ' --out "$experiment_output"'
    ),
    files=[],
)

# How many bits do the XP coefficients add on [Mg/Fe] and [C/Fe] beyond Teff, log g and
# [Fe/H], for boosted trees and for a network (scripts/abundance_signal.py)? CPU only;
# reads the prepared arrays of the pretraining control and the surveys' own tables, and
# writes small files. Earlier runs: 20261228b, trees alone (3aac582); 20261228c, without
# the metal-poor survey (310e82c).
STEPS["abundance-signal"] = dict(
    run_id="abundance_signal_20261228d",
    gpu=0,
    ram=16,  # 4 GB measured on full-size made-up arrays
    cpu=8,
    command=(
        "env OMP_NUM_THREADS=8 python -u scripts/abundance_signal.py --workers 8"
        f" --config {MS_V10[1]}"
        f" --prepared {ROOT}pretraining_control_20261224/data"
        " --release /arc/projects/hats/sensus/20261227"
        ' --out "$experiment_output"'
    ),
    files=[MS_V10[1]],
)

# The v11 network on the labels of all usable sensus catalogues at once, with a learned
# map from the common scale to each of them (scripts/train_labels_v11.py). Three arms:
# maps that training may move, the same maps fixed, and no maps. One GPU slice; reads
# the release and the prepared arrays of the pretraining control.
STEPS["labels-v11"] = dict(
    run_id="labels_v11_20261228",
    gpu=1,
    ram=48,  # 84 million rows of labels, and 5 GB of inputs
    cpu=8,
    command=(
        "python -u scripts/train_labels_v11.py --labels configs/labels-v11.yaml"
        f" --config {MS_V10[1]}"
        f" --prepared {ROOT}pretraining_control_20261224/data"
        f" --freeze {ROOT}msa_split_v1"
        ' --device cuda --workers 8 --out "$experiment_output"'
    ),
    files=[MS_V10[1]],
)
# Its records and first maps, made without a GPU while it waits for one.
STEPS["labels-v11-start"] = dict(
    run_id="labels_v11_start_20261228",
    gpu=0,
    ram=40,
    cpu=8,
    command=(
        "env OMP_NUM_THREADS=8 "
        + STEPS["labels-v11"]["command"].replace("--device cuda", "--device cpu")
        + f" --stages records,maps --give {ROOT}labels_v11_20261228"
    ),
    files=[MS_V10[1]],
)
# The maps again, with the references as the scale and copied values as one vote. If the
# step above has not begun, its folder can take the three files of ``maps`` from here.
STEPS["labels-v11-maps"] = {
    **STEPS["labels-v11-start"],
    "run_id": "labels_v11_maps_20261229",
    "command": STEPS["labels-v11-start"]["command"].split(" --give ")[0],
}
# The training on these maps, in the same folder.
STEPS["labels-v11-train"] = {
    **STEPS["labels-v11"],
    "run_id": STEPS["labels-v11-maps"]["run_id"],
    "cpu": 2,  # all arrays are on the GPU
}

# Gaia DR4 values for the same stars (reads 2 TB of spectra once, no GPU).
STEPS["dr4-inputs"] = dict(
    run_id="dr4_inputs_20261229",
    gpu=0,
    ram=40,
    cpu=8,
    command=(
        "env OMP_NUM_THREADS=1 python -u scripts/prepare_dr4_inputs.py --workers 8"
        f" --prepared {ROOT}pretraining_control_20261224/data --config {MS_V10[1]}"
        " --gaia /arc/projects/hats/gaia/dr4"
        " --xp /arc/projects/hats/gaia/dr4_xp_continuous"
        ' --out "$experiment_output"'
    ),
    files=[MS_V10[1]],
)
# The training of labels-v11-train on them, with its records and its maps, kept fixed.
_MAPS = ROOT + STEPS["labels-v11-maps"]["run_id"]
STEPS["labels-v11-dr4"] = {
    **STEPS["labels-v11-train"],
    "run_id": "labels_v11_dr4_20261229",
    "ram": 24,  # the scoring peaks at 7 GB, and the records are not read again
    "command": (
        'mkdir -p "$experiment_output"'
        f' && cp -r {_MAPS}/records.npz {_MAPS}/maps "$experiment_output/"'
        ' && "${pixi_run[@]}" '
        + STEPS["labels-v11"]["command"].replace(
            "pretraining_control_20261224/data", STEPS["dr4-inputs"]["run_id"]
        )
        + " --arms frozen"
    ),
}


def pushed_head() -> tuple[str, str]:
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    branch = subprocess.check_output(
        ["git", "rev-parse", "--abbrev-ref", "HEAD"], text=True
    ).strip()
    remote = subprocess.check_output(
        ["git", "ls-remote", "origin", "refs/heads/" + branch], text=True
    ).split()
    if not remote or remote[0] != head:
        raise SystemExit("Push HEAD to origin/" + branch + " before launching")
    if subprocess.check_output(["git", "status", "--porcelain"], text=True).strip():
        raise SystemExit("Working tree is not clean")
    return branch, head


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--step", choices=sorted(STEPS), required=True)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument(
        "--slices",
        type=int,
        default=1,
        help="run a GPU step data-parallel over this many GPU slices "
        "(one rank per slice, scripts/run_multi_slice.py)",
    )
    p.add_argument(
        "--attempt",
        type=int,
        help="retry attempt number (>=2) after reconciling a failed receipt",
    )
    p.add_argument("--backend", choices=["gloo", "nccl"], default="nccl")
    a = p.parse_args()
    step = dict(STEPS[a.step])
    if a.slices > 1:
        if step["gpu"] != 1:
            raise SystemExit("--slices applies to single-GPU training steps")
        step.update(
            gpu=a.slices,
            cpu=2 * a.slices,
            ram=max(step["ram"], 24 * a.slices),
            command=f"python -u scripts/run_multi_slice.py --slices {a.slices}"
            f" --threads-per-rank 2 --backend {a.backend} -- {step['command']}",
        )
    files = {name: (HERE.parent / name).read_text() for name in step["files"]}
    print(
        dict(
            step=a.step,
            run_id=step["run_id"],
            gpu=step["gpu"],
            cpu=step.get("cpu", 4),
            ram=step["ram"],
            command=step["command"],
        )
    )
    if a.dry_run:
        return
    branch, head = pushed_head()
    from launch_master_label_census import prepare_credentials

    print("credential:", prepare_credentials(), "commit:", head)
    from launch_decision_wave import submit

    submit(
        step["run_id"],
        files,
        step["command"],
        gpu=step["gpu"],
        cpu=step.get("cpu", 4),
        ram=step["ram"],
        branch=branch,
        commit=head,
        attempt=a.attempt,
    )


if __name__ == "__main__":
    main()
