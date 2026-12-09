# Band Gap Prediction from Composition, Structure and Chemistry

## Overview

- **Goal:** improve band gap predictions on `matbench_mp_gap` (106,113 Materials Project entries, PBE gaps) over a baseline replicated from the approach of [Ward et al. (2016)](https://www.nature.com/articles/npjcompumats201628).
- **Baseline:** Random Forest trained on the 145 composition attributes of Ward et al.
- **1st iteration:** added 3 density features (density, volume per atom, packing fraction). This did not help.
- **2nd iteration:** added 99 chemistry features, a two-stage XGBoost model, feature selection and nested tuning. This lowered the MAE by 22%.

## Results

| Model | MAE, 5 grouped folds (eV) | MAE, random 80/20 split (eV) |
|---|---|---|
| Baseline (Random Forest, composition) | 0.3075 | 0.2663 |
| 1st iteration (+ density) | 0.3083 | 0.2630 |
| **2nd iteration (final model)** | **0.2400** | **0.2106** |

- The final model improved the MAE in all 5 grouped folds (reduction 0.0675 eV, 95% CI 0.0658–0.0692 eV).
- R² on the grouped folds went from 0.892 to 0.918.
- The chemistry features gave the largest single gain, while switching from Random Forest to XGBoost alone made little difference.
- Full tables are in `results/tables/` and figures are in `results/figures/`:

| File | In the report |
|---|---|
| `fig1_progress.png` | Figure 1 |
| `fig2a_mae_reduction_per_change.png` | Figure 2a |
| `fig2b_mae_reduction_tuning.png` | Figure 2b |
| `fig5_feature_importance.png` | Figure 3 |
| `fig3_mae_zero_vs_nonzero.png` | Figure 4 |
| `fig4_feature_count.png` | Figure 5 |
| `fig6_parity.png` | Figure 6 |
| `table2_grouped_folds.csv` | Table A1 |
| `table3_mae_reduction.csv` | Table A2 |
| `table4_baseline_vs_final.csv` | Table A3 |

## Approach

### Baseline
- Replicates the approach of Ward et al., not the exact model.
  - Ward et al.: REP-tree ensembles on 228,676 OQMD compounds.
  - This project: scikit-learn Random Forest (100 trees, 33% of features per split) on `matbench_mp_gap`.
- The re-run baseline (0.2663 eV) closely matches the original baseline run (0.265 eV) on the same random split.

### 1st iteration: density features
- Added density, volume per atom and packing fraction to the same Random Forest.
- The idea was to help the model tell apart materials with the same formula but different structures.
- However, the MAE did not improve, because:
  - these values are mostly set by the composition, which the model already had
  - the band gap depends on electronic structure, which bulk packing only describes indirectly
- Switching to XGBoost with the same features also made little difference (0.3083 → 0.3035 eV).

### 2nd iteration: chemistry features + two-stage XGBoost
| Change | What it does | MAE reduction (eV) |
|---|---|---|
| Chemistry features | 99 features from the formula: orbital energies, band centre, transition-metal fraction, oxidation states, electronegativity differences | 0.0217 |
| Two-stage model | XGBoost classifier predicts whether the gap is zero, then an XGBoost regressor predicts nonzero gaps | 0.0162 |
| Feature selection | Keeps the top 80 of 247 features by permutation importance | 0.0035 |
| Tuned XGBoost settings | Random search over 20 settings per fold | 0.0172 |
| Tuned zero-gap threshold | Chosen threshold 0.30–0.35 instead of 0.5 | 0.0051 |

- XGBoost was used because gradient-boosted trees are known to perform well on tabular data.
- The two-stage model was added because 43.5% of materials have a gap of exactly 0 eV.

### Overall flow

```mermaid
flowchart TD
    A["Baseline: Random Forest, 145 composition features (MAE 0.3075 eV)"] --> B["1st iteration: add 3 density features (MAE 0.3083 eV)"]
    B --> C["2nd iteration: add 99 chemistry features, switch to XGBoost"]
    C --> D["Two-stage model: zero-gap classifier, then regressor"]
    D --> E["Feature selection: keep top 80 features"]
    E --> F["Nested tuning: XGBoost settings and zero-gap threshold"]
    F --> G["Final model (MAE 0.2400 eV)"]
```

## Evaluation

- **5 grouped folds (main result):** 5-fold cross-validation grouped by chemical formula (`GroupKFold`).
  - Every test material has a formula that was not seen in training.
  - The code checks this for every fold.
- **Random 80/20 split:** stratified by zero gap, seed 42.
  - About a third of test materials share a formula with training data, so errors are lower.
- **Success rule:** set before running the experiments. A change only counts if:
  - it lowers the MAE by at least 0.01 eV
  - it improves at least 4 of the 5 folds
  - its 95% paired-bootstrap CI is above zero
- Feature selection and tuning only use validation data taken from each fold's training data, so the test data is not used until the final scoring.

## How to run

Run from the repository root, in this order:

```bash
python replicate_benchmark.py      # baseline: 145 composition features, random split
python structural_extension.py     # 1st iteration: density features
python grouped_folds.py            # makes the 5 grouped folds
python improved_bandgap_model.py   # 2nd iteration: final model, tables and figures
```

- Notebook versions are in `notebooks/`. `rf_bandgap_prediction.ipynb` covers the baseline and the 1st iteration, and `improved_bandgap_model.ipynb` covers the 2nd iteration.
- For a quick 2,000-row code check, add `RF_BANDGAP_SMALL_RUN=1` before each command.
  - This writes to `results_small/` and `data_small/`.
  - These results are only for testing the code, not for reporting.
- Featurizing all 106k entries takes a long time on a laptop, so feature caches are saved in `data/` and reused.

### Side experiments (not part of the final model)
| File | What it checks |
|---|---|
| `extension_diagnostics.py` | Whether the small density gain is just noise |
| `geometry_feature_extension.py` | Coordination, bond-length and symmetry features |
| `model_comparison.py` | Random Forest vs. XGBoost vs. Ridge on the same features |

## Code map

| File | Purpose |
|---|---|
| `replicate_benchmark.py` | Baseline: data, 145 composition features, random split, Random Forest |
| `structural_extension.py` | 1st iteration: density features on the random and grouped splits |
| `grouped_folds.py` | Creates the 5 formula-grouped folds in `splits/` |
| `evaluation_helpers.py` | Shared paired-bootstrap and same-formula metrics |
| `improved_bandgap_model.py` | 2nd iteration: chemistry features, two-stage XGBoost, selection, tuning, report tables |
| `notebooks/` | Notebook versions of the scripts (the geometry and model comparison notebooks are not executed) |

## Setup

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

- If `pymatgen` fails to install, use conda instead:
  `conda create -n bandgap python=3.11 && conda activate bandgap && pip install -r requirements.txt`
- Large files in `data/` are not in the repo. The scripts rebuild them from the dataset.

## Limitations and future work

- The features are still mostly based on composition, so the model cannot tell polymorphs apart well.
- The target is the PBE band gap, which underestimates experimental gaps.
- Future work: neural networks such as CGCNN, which learn directly from the crystal structure.
  - These could not be built here due to limited time and CPU-only resources.
