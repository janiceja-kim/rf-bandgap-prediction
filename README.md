# MSE465: Band Gap Prediction with Composition and Structural Features

Dante Tang, Janice Kim

## Project question

Can density, volume per atom, and packing fraction improve band gap predictions beyond
composition descriptors, especially when entries share a chemical formula?

The course project list asks us to start with a Magpie + Random Forest baseline on
`matbench_mp_gap` (106,113 Materials Project DFT band gaps; course reference MAE ≈ 0.45 eV),
then test an extension. Our proposal chose the three structural features above. We will
establish the baseline **on our fixed splits first**, then compare the extension on the
same test entries within each split. The hypothesis is that the combined model will lower
overall MAE and better order same-formula entries by band gap; either result may fail.

This is an adaptation of [Ward et al. (2016)](https://www.nature.com/articles/npjcompumats201628),
not an exact reproduction of that paper. The paper and course brief specify different
datasets, models, and evaluation protocols:

| Reference | Data and split | Model | Reported band gap MAE |
|---|---|---|---|
| Ward et al., Table 1 | 228,676 lowest-energy OQMD compounds, one per composition; 10-fold cross-validation | Magpie attributes + Weka random-subspace ensemble of reduced-error pruning trees | 0.0645 eV for that ensemble |
| Course project brief | `matbench_mp_gap`, 106,113 Materials Project entries; split details not specified in the brief | Magpie + Random Forest | ≈0.45 eV reference |
| This project | `matbench_mp_gap`; fixed random and formula-grouped holdouts described below | 145 composition descriptors + scikit-learn Random Forest, then three structural features | Full Colab run: random 0.265 → 0.262 eV; grouped 0.313 → 0.314 eV (composition only → combined) |

The paper's 0.0645 eV and the course's ≈0.45 eV refer to different experiments and must
not be presented as directly comparable scores. We will report our measured baseline and
explain its protocol alongside both references. Ward et al. selected one lowest-energy
entry per composition and explicitly suggested structural representations as a future
extension; our same-formula analysis examines a limitation their selected training set
does not directly test.

## End-to-end workflow

```mermaid
flowchart TD
    A[Course benchmark: Magpie + Random Forest, MAE about 0.45 eV] --> B[Load matbench_mp_gap and cache composition and density features]
    B --> C[Create and audit fixed random and formula-grouped splits]
    C --> D[Train Magpie-only Random Forest baseline]
    D --> E[Record random-split baseline MAE, RMSE, and R²]
    E --> F[Compare baseline MAE with course reference; document differences]
    F --> G[Run Magpie, density-only, and Magpie + density on both splits]
    G --> H[Compare feature sets within each split]
    H --> I[Evaluate same-formula subsets, seen/unseen formulas, pair ranking, and spread]
    H --> J[Rank density features using training-set validation data]
    I --> K[Summarize results, plots, limitations, and revised attribution in report]
    J --> K
    H --> L[Tune each compared model with training-only GridSearchCV]
    L --> M[Evaluate chosen tuned models once on held-out test sets]
    M --> K
    H --> N[Optional: add local bonding descriptors and repeat the same-split comparison]
    N --> K
```

The course reference starts the workflow, but our measured baseline comes from the fixed
splits in this repository. Keep the test entries untouched while choosing features or
hyperparameters; use held-out predictions only for the final comparisons and analysis.

---

## How we addressed the interim feedback

**1. Can structures with the same formula appear in both training and testing?**
It depends on the split, so we run both and report both:

| Split | How it is made | What it tests |
|---|---|---|
| `random` | 80/20 by entries, stratified on zero vs nonzero PBE gap | A mixture of test entries whose formulas are seen and unseen in training. Entries with the same formula can sit on both sides; the scripts print the overlap. |
| `grouped` | 80/20 by **reduced-formula groups**; the row fraction may differ | Test entries with formulas absent from training. All entries with one reduced formula stay on the same side; the extension script asserts zero overlap. |

Compare feature sets **within each split**. The two splits have different test entries, so their
MAEs do not isolate the effect of formula overlap by themselves. The `is_metal` code field
means `gap pbe == 0`; it is a zero-gap label, not an independently verified metal label.

**2. How same-formula results are evaluated** (all on the test set, see `structural_extension.py`):

- *Same-formula entry* (called `is_polymorph` in the code): its reduced formula appears more than
  once in the full dataset. This flag does not verify that the entries are distinct crystal
  structures, so it is a proxy for polymorphs.
- *Subset MAE:* MAE on same-formula vs single-entry formulas. For the random split, same-formula
  entries are also split into "formula seen in training" vs "unseen".
- *Pairwise ranking accuracy:* for every pair of test entries with the same formula whose true gaps
  differ by more than 0.1 eV, did the model order them correctly? Ties count 0.5. A
  composition-only model ties for identical compositions, so it scores 0.5 when eligible pairs
  exist. Report the number of eligible pairs and formulas alongside accuracy. This tests
  whether structural features let the model order same-formula entries.
- *Spread:* for formulas with 2+ test entries, mean std of true gaps vs predicted gaps.
  Report the number of formulas too. Composition-only predicts zero spread for identical
  compositions.

**3. Attribution table.** Space groups and crystal systems are structural, not Magpie features.
The core plan uses only `DensityFeatures` for the structural extension. The implemented 145
composition descriptors comprise 132 `ElementProperty.from_preset("magpie")` descriptors plus
6 stoichiometry, 4 valence-orbital, and 3 ionic-property descriptors. Symmetry features are
optional and must be labelled as a separate structural experiment if used.

---

## Roles

| | Dante | Janice |
|---|---|---|
| Shared | Repo setup, featurization, baseline replication, report | same |
| Owns | Density features; composition-only, density-only, and combined models; feature importance | Split design and overlap checks; same-formula evaluation; five-fold grid search |
| Optional | Symmetry or local bonding features as separate structural experiments | Additional split diagnostics |

---

## Part A: One-time setup

### A1. Existing GitHub repo
This folder is already a Git repository with an `origin` remote. Work from this checkout or
clone its remote URL; do not run `git init` or add a second remote. Confirm the configured URL
with `git remote -v`. A teammate needs collaborator access before pushing. If Git asks for a
password, sign in through VS Code's prompt or run `gh auth login` (GitHub CLI).

### A2. Teammate clones it
VS Code → Command Palette (Cmd/Ctrl+Shift+P) → **Git: Clone** → paste the URL shown by
`git remote -v`.

### A3. Python environment (both of you)
In VS Code's terminal, from the repo folder:
```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip freeze > requirements-lock.txt # generate the lock file, then commit it
```
Then Command Palette → **Python: Select Interpreter** → `.venv`.
If `pymatgen` fails to install, use conda instead:
`conda create -n mse465 python=3.11 && conda activate mse465 && pip install -r requirements.txt`.

### A4. Daily git routine
```bash
git checkout main && git pull          # start of every session
git checkout -b <yourname>-<task>      # e.g. janice-polymorph
# ... work ...
git add . && git commit -m "what you did" && git push -u origin HEAD
```
Open a Pull Request on GitHub, the other person skims it, then merge into `main`.
Big files in `data/` are git-ignored on purpose. Share them through a shared Google Drive folder.

---

## Part B: Main two-file workflow

The two experiment files follow the labs' modeling sequence: load and inspect data,
build features, create a fixed split, fit a model, and evaluate held-out predictions.
The code runs from top to bottom with direct pandas, matminer, and scikit-learn calls.
[`notebooks/rf_bandgap_prediction.ipynb`](notebooks/rf_bandgap_prediction.ipynb)
contains the executed full-dataset Colab run that these scripts implement.
Run the files in this order from the repository root:

```bash
python replicate_benchmark.py
python structural_extension.py
```

By default both scripts use all 106,113 entries and write to `results/`.
The first script caches 145 composition descriptors, saves the random split, and
records the composition-only baseline. The second adds density, volume per atom,
and packing fraction, and compares all three feature sets on the same random and
formula-grouped splits. It saves overall and same-formula tables, subgroup tables,
and labelled plots. Feature caches go to `data/`; commit full-dataset split files
in `splits/` after reviewing them.

For a 2,000-row code check, run both scripts with the same environment setting:

```bash
RF_BANDGAP_SMALL_RUN=1 python replicate_benchmark.py
RF_BANDGAP_SMALL_RUN=1 python structural_extension.py
```

This writes to `results_small/` and `data_small/`. Those trial results are not
reportable, even if their MAE happens to be near the course reference.

## Part C: Feature interpretation and tuning

The structural script runs both analyses by default. Set `RUN_IMPORTANCE` or
`RUN_TUNING` to `False` near its top when checking the default models alone.

### Feature importance

Permutation importance fits a default combined model on at most 20,000 random-split
training rows and measures the increase in validation MAE when each feature is shuffled
on at most 1,000 other training rows. It saves `feature_importance.csv` and
`feature_importance.png`, ranking all 148 features and highlighting the three
structural descriptors. Correlated features can share importance, so interpret the
ranks alongside the held-out model comparison.

### Five-fold grid search

`GridSearchCV` tests the same eight forest settings for composition-only and combined
models on at most 20,000 random-split training rows. Each selected forest is then
refitted on all random-split training rows and evaluated on the held-out test rows.
The code saves `tuned_random.csv`, `tuned_random_predictions.csv`, and
`tuning_details.json`. This replaces the proposal's Bayesian optimization reach
goal; it is grid search, and it does not tune grouped-split models. Keep the
default-model comparison as the primary result.

### Symmetry or local bonding (optional structural experiments)

Symmetry and local bonding descriptors are not implemented in the two-file workflow.
If added, label symmetry as structural rather than Magpie. For local bonding features
such as coordination number and bond-length variation, first test runtime and missing
values on 2,000 rows, then compare Magpie + density with Magpie + density + local
bonding on the existing splits. Density, volume per atom, and packing fraction mostly
track cell volume at fixed composition, so local bonding may reveal structural
differences they miss. Keep optional results separate from the three-feature extension.

---

## Runtime
- Featurizing 106k entries can take a long time on a laptop, especially structural features.
  Run it once and share the cached files. The `N_JOBS` setting near the top of each
  script controls featurization parallelism.
- A 100-tree forest on ~85k rows needs substantial RAM. Use the small-run environment
  setting for quick checks, never for reported numbers.
- Grid search is the most expensive step: eight settings × five folds × two models.
  Use the executed Colab notebook as the reference if a local full run is impractical.

---

## What goes in the final report
1. Dataset and feature definitions: PBE gap target; total rows, unique reduced formulas,
   zero-gap rows, same-formula rows, missing-feature counts; 145 composition descriptors
   and the three structural descriptors.
2. Split protocol and audit: seed, train/test row counts, zero-gap fractions, and exact
   count of random-split test entries whose formula is in training; zero formula overlap
   for the grouped split (feedback 1).
3. Course baseline comparison: the observed Magpie-only random-split MAE beside the
   course's ≈0.45 eV reference, with the differences in setup stated. Separately identify
   Ward et al.'s 0.0645 eV 10-fold OQMD result and its different model and protocol.
4. Main table: feature set × split, MAE / RMSE / R² (`extension_overall.csv`). Discuss
   Magpie versus Magpie + density within each split; treat density-only as an ablation.
5. Same-formula table (`extension_same_formula.csv`): subset MAE, seen versus unseen on
   the random split, ranking accuracy and eligible pair count, true/predicted spread
   and formula count. Explain the proxy definition and compare models on the same
   test entries (feedback 2).
6. Training-validation permutation importance for the three density features;
   show grid-search results separately from the default-model comparison.
7. Revised attribution table matching the roles above, with no symmetry descriptors
   attributed to Magpie (feedback 3).

## Code map
| File | Purpose |
|---|---|
| `replicate_benchmark.py` | Primary course baseline: data, 145 features, random split, Random Forest, metrics |
| `structural_extension.py` | Primary extension: three density features, same-split comparisons, same-formula analysis, plot |
| `notebooks/rf_bandgap_prediction.ipynb` | Executed full-dataset Colab experiment and its plots |
