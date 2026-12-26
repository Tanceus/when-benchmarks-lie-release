# When Benchmarks Lie

Code, data and results for the paper *When Benchmarks Lie: Subject Identity Leakage and Cross-Domain
Failure in Voice-Based Parkinson's Severity Classification* (Tanishq Nalawade). The paper is in `paper/` (main paper and supplementary).

The paper trains voice models on UCI Parkinson's Telemonitoring and tests them on two other corpora,
Sakar and Oxford/Kaggle. Its main results:

- **No domain adaptation gain survives.** CORAL, a class-conditional variant (CC-CORAL) and an adversarial
  network (DANN) are each compared with the same learner without adaptation. None of the six tests is
  significant after a Holm correction.
- **High random-split scores are consistent with speaker identity rather than disease severity.** XGBoost
  falls from 0.967 AUC on a random split to 0.414 when patients are kept apart.
- **The best Sakar AUC in the main results, 0.724, is plain logistic regression** at its library defaults.

## Reproduce

Python 3.13.0. The data is included.

```
python -m venv .venv
.venv/Scripts/activate          # Windows; on Linux or macOS: source .venv/bin/activate
pip install -r requirements.txt
python make_all.py
```

`make_all.py` rebuilds every result table (CSV and LaTeX), the data figures (`results/figures/`) and
`results/summary.md` from `config.yaml`. It overwrites the CSVs in `results/`, so `git diff` shows what changed.

**Expected runtime: about 14 to 20 hours** on a PC with 16 logical CPUs and no GPU. This is added up from
parts that were run separately; the whole run has not been timed in one go. The slowest parts are the DANN
grid, the permutation tests and the XGBoost grid. Finished steps are saved in `results/_checkpoints/`, so an
interrupted run resumes where it stopped, and a rerun with all checkpoints takes 5 to 40 minutes.

A rerun of this release from saved checkpoints gave the same CSVs byte for byte, with two exceptions that no
paper table uses: the run time in `p0_make_all_values.csv`, and one row of `p0_table_diff.csv` (`X.dann_lambda2.f1_mean`),
whose draft value came from a text log that is not included.

Useful options:

| Command | What it does |
|---|---|
| `python make_all.py --quick` | Checks the installation with tiny grids. Writes to `results/_smoke/`; the numbers mean nothing. Skips `robustness.py` and `external_transfer.py`. Took 88 minutes with one worker on a PC short of memory. |
| `python make_all.py --diff-only` | Rebuilds `summary.md` from the saved CSVs, without training |
| `PDV_WORKERS=1` (environment variable) | Fewer helper processes, for a PC with little memory |

### Versions

`requirements.txt` is the full `pip freeze` of the environment that produced the results. The packages that
matter: numpy 2.4.6, pandas 3.0.3, scikit-learn 1.8.0, scipy 1.17.1, xgboost 3.2.0, torch 2.12.0 (CPU),
matplotlib 3.10.9.

### Thread count changes the numbers

- **XGBoost** (`n_jobs`): with `subsample < 1`, rows are sampled per thread, so the result depends on the
  number of threads. The final fits leave `n_jobs` at its default, all logical CPUs, which was 16 here. The
  XGBoost of the internal table scores 0.9667 AUC with 16 threads, 0.9656 with 8, 0.9655 with 4 and 0.9644
  with 1. With more than 16 CPUs, set `OMP_NUM_THREADS=16`. With fewer, expect small differences in the XGBoost
  and stacking numbers.
- **DANN**: PyTorch runs with 8 threads (`dann.torch_threads` in `config.yaml`). Another value changes the results.

## Which CSV is behind which table

Paths are relative to `results/`. Numbers follow the order of the tables in the LaTeX source.

| Table | Label | CSV |
|---|---|---|
| I | `tab:datasets` | counted from the files in `data/` |
| II | `tab:models` | `p0_selected_hyperparams.csv`, `primary_dann_tuning.csv`, `config.yaml` |
| III | `tab:cccoral_hp` | `config.yaml` |
| IV | `tab:internal` | `tables/primary_table3_internal.csv`, last row `primary_with_updrs.csv` |
| V | `tab:groupkfold` | `tables/primary_table4_groupkfold.csv`, p-values `primary_groupkfold_permutation.csv` |
| VI | `tab:folds` | `primary_groupkfold_folds.csv` |
| VII | `tab:stackmeta` | `stacking_audit_meta.csv` |
| VIII | `tab:leakage` | `p2_sgkf_repeated.csv`, `p2_subject_split_repeated.csv`, `p2_permutation_test.csv` |
| IX | `tab:main` | default, median, IQR: `robust_grid_summary.csv`; tuned: `tables/primary_table5_cross_corpus.csv`, `primary_auc_models.csv`, `robust_same_learner.csv`; note: `robust_dann_settings.csv` |
| X | `tab:calibration` | `primary_calibration.csv` (ratio = Sakar Brier score / UCI Brier score) |
| XI | `tab:adapt` | `primary_adaptation.csv`, `robust_source_only_metrics.csv` |
| XII | `tab:same` | `robust_same_learner.csv` |
| XIII | `tab:lead` | `primary_lead_claim.csv` |
| XIV | `tab:fragility` | `robust_fragility.csv` |
| XV | `tab:external` | `external_transfer.csv` |
| XVI | `tab:stats` | `primary_auc_tests.csv` |
| XVII | `tab:rowlevel` | `tables/sensitivity_row_level_tuning.csv` |
| XVIII | `tab:centring` | `primary_cc_coral.csv` |
| XIX | `tab:stackfolds` | `stacking_audit_folds.csv` |

Numbers in the text: speaker identification `p2_identity_probe.csv`, nearest neighbour `p2_nn1_vs_xgb.csv`,
label changes per patient `p2_updrs_crossing.csv`, thresholds `primary_threshold.csv`, stacking over all base
settings `stacking_audit_grid.csv`. `summary.md` prints most of these files in one place.

## Contents

| Path | Content |
|---|---|
| `make_all.py` | Runs everything |
| `pdv_common.py` | Data loading, learners, CORAL, CC-CORAL, DANN, bootstrap |
| `grouped_protocol.py` | Primary protocol: tuning on held-out patients |
| `leakage_mechanism.py` | Speaker-identity probe, repeated patient-disjoint folds, permutation tests |
| `robustness.py` | Full grids, library defaults, Holm-corrected tests, fragility, stacking controls |
| `external_transfer.py` | Transfer between Sakar and Oxford |
| `scripts/` | Scripts of an earlier draft, kept for comparison. `make_all.py` does not call them. |
| `results/fixed/`, `results/orig_rerun_2026-12-20/`, `draft_values_2026-07-02.csv` | Numbers of that draft, used only for `p0_table_diff.csv` |
| `paper/` | Paper and supplementary: source, PDFs and figures |
| `paper_rewrite/` | Earlier, longer version (v28) |
| `scripts/check_numbers.py` | Compares every number in the tables and text of the paper with `results/` |
| `scripts/architecture_figures_corrected.py` | Draws the two architecture diagrams (Fig. 1 and Fig. S1) |

To check the numbers of the paper against the result files:

```
python scripts/check_numbers.py results paper/paper_v29_main.tex paper/paper_v29_supp.tex
```

## Licence

The code is under the MIT licence (`LICENSE`). The files in `data/` are third-party datasets under CC BY 4.0;
see `data/README.md` for credit. The paper text and figures are not covered by the MIT licence.
