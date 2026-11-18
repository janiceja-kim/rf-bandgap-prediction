# MSE465: Band Gap Prediction with Composition and Structural Features

Dante Tang, Janice Kim

We reproduce the Magpie + Random Forest band gap model (Ward et al. 2016, course benchmark
test MAE ≈ 0.45 eV) on `matbench_mp_gap`, then test whether three simple structural features
(density, volume per atom, packing fraction) reduce the error, especially for polymorphs.

---

## How we addressed the interim feedback

**1. Can structures with the same formula appear in both training and testing?**
It depends on the split, so we run both and report both:

| Split | How it is made | What it tests |
|---|---|---|
| `random` | 80/20 random, stratified on metal vs non-metal | **New structures of known compositions.** Polymorphs of one formula can sit in both train and test. Comparable to the course benchmark. |
| `grouped` | 80/20 grouped by reduced formula | **Entirely new compositions.** All polymorphs of a formula stay on the same side. `python -m src.splits check` verifies zero overlap. |

**2. How polymorph results are evaluated** (all on the test set, see `src/polymorph.py`):

- *Polymorph entry:* its reduced formula appears more than once in the full dataset.
- *Subset MAE:* MAE on polymorph vs single-structure entries. For the random split, polymorphs are
  also split into "formula seen in training" vs "unseen".
- *Pairwise ranking accuracy:* for every pair of test entries with the same formula whose true gaps
  differ by more than 0.1 eV, did the model order them correctly? Ties count 0.5. A
  composition-only model always ties, so it scores exactly 0.5. This is the direct test of
  whether structural features let the model tell polymorphs apart.
- *Spread:* for formulas with 2+ test entries, mean std of true gaps vs predicted gaps.
  Composition-only predicts zero spread.

**3. Attribution table.** Space groups and crystal systems are structural, not Magpie features.
The core plan now uses only the DensityFeatures set from the methodology. Symmetry features are an
optional extra structural set (`--symmetry`), clearly labelled as structural.

---

## Roles

| | Dante | Janice |
|---|---|---|
| Shared | Repo setup, featurization, baseline replication, report | same |
| Owns | Structural features, composition / structure / combined models, feature importance and top-k selection | Train/test split design and checks, polymorph evaluation, Bayesian optimization (reach goal) |
| Optional | Symmetry features as a second structural set | |

---

## Part A: One-time setup

### A1. Create the GitHub repo (one person)
1. github.com → **New** → name `mse465-bandgap` → **Private** → leave "Add README" unticked → **Create**.
2. **Settings → Collaborators → Add people** → add your teammate. They accept the email invite.
3. Unzip this starter folder, open a terminal inside it, and push it:
   ```bash
   git init
   git add .
   git commit -m "Starter code"
   git branch -M main
   git remote add origin https://github.com/<username>/mse465-bandgap.git
   git push -u origin main
   ```
   If git asks for a password, sign in through VS Code's prompt, or run `gh auth login`
   (GitHub CLI). GitHub no longer accepts your account password on the command line.

### A2. Teammate clones it
VS Code → Command Palette (Cmd/Ctrl+Shift+P) → **Git: Clone** → paste the repo URL.

### A3. Python environment (both of you)
In VS Code's terminal, from the repo folder:
```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip freeze > requirements-lock.txt # record exact versions, commit this file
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

## Part B: Run the pipeline

All commands are run from the repo root. Every script has `--help`.

### Step 1. Test run on 2,000 rows (both, ~minutes)
Catches install problems before the long run.
```bash
python -m src.featurize --limit 2000 --data-dir data_small
python -m src.splits make --data-dir data_small
python -m src.run_experiments --data-dir data_small --results-dir results_small
python -m src.summarize --results-dir results_small
```
Delete `data_small/`, `results_small/` and `splits/*_n2000.json` afterwards.

### Step 2. Full featurization (one person, once, slow)
```bash
python -m src.featurize            # add --symmetry for the optional symmetry features
```
Prints dataset stats for the report (rows, unique formulas, % polymorphs, % metals) and how many
rows failed to featurize (those are filled with the training median, never dropped, so both
splits keep identical rows). Upload the `data/` folder to the shared Drive; the teammate
downloads it into their own `data/`.

### Step 3. Make and check the splits (Janice, once)
```bash
python -m src.splits make
python -m src.splits check
git add splits/ && git commit -m "Add shared splits" && git push
```
**Never re-run `make` after this.** Both of you load the same committed files.
Copy the `check` output into the report: it states how many random-split test entries share a
formula with training, and confirms the grouped split has none.

### Step 4. Baseline replication (shared)
```bash
python -m src.run_experiments --features magpie --splits random
```
Target: close to 0.45 eV. Small differences are expected (different split, scikit-learn RF instead
of Weka, no hierarchical partitioning). If you are off by more than ~0.1 eV, check that all 145
features loaded (`n_features` in the output) and how many rows failed featurization.

### Step 5. Main experiment grid (Dante)
```bash
python -m src.run_experiments          # magpie, density, magpie+density on both splits
```
Six runs, each written to `results/runs/*.json` and `results/preds/*.csv`.
Optional: `python -m src.run_experiments --features magpie+symmetry magpie+density+symmetry`

### Step 6. Feature importance and selection (Dante)
```bash
python -m src.importance --features magpie+density --split random
python -m src.importance --features magpie --split random --topk 10 20 50 145
```
Importance is computed on a validation slice of the training data, never the test set.
Report where density / vpa / packing fraction rank, and how few Magpie features keep the MAE.

### Step 7. Polymorph analysis (Janice)
Already computed inside every run. After Step 5:
```bash
python -m src.summarize
```
**Sanity check:** the `magpie` rows must show `rank_acc` = 0.5 and `pred_spread` ≈ 0.
If not, there is a bug. Then compare `MAE_polymorph`, `MAE_poly_seen` vs `MAE_poly_unseen`, and
`rank_acc` between models and splits.

### Step 8. Bayesian optimization (Janice, reach goal)
```bash
python -m src.tune --features magpie --split random --trials 30
python -m src.tune --features magpie+density --split random --trials 30
python -m src.run_experiments --features magpie --splits random \
    --params results/best_params_magpie_random.json --tag tuned
python -m src.run_experiments --features magpie+density --splits random \
    --params results/best_params_magpie+density_random.json --tag tuned
```
Tuning uses 5-fold CV on a 20k-row subsample of the training set only (grouped CV for the grouped
split). Tune every feature set you compare so the comparison stays fair. The output prints the
default CV MAE next to the best one, so you can see whether tuning helped.

### Step 9. Tables and figures
```bash
python -m src.summarize   # results/summary_main.csv, results/summary_polymorph.csv
python -m src.plots       # results/figures/*.png
```
Commit `results/` (it is small). Figures: parity plots, MAE by subset, top-20 importance.

---

## Runtime tips
- Featurizing 106k entries can take a long time on a laptop, especially structural features.
  Run it once and share the files. Use `--n-jobs` to control CPU use.
- A 100-tree forest on ~85k rows needs a few GB of RAM. For quick checks add `--sample 10000`
  to `run_experiments` (never for reported numbers).
- Tuning is the most expensive step. Lower `--trials` or `--sample` if needed.
- If a step is too slow locally, run just that step in Google Colab: clone the repo there,
  put the shared `data/` folder in Drive, and pass `--data-dir /content/drive/MyDrive/<folder>`.

---

## What goes in the final report
1. Dataset stats from Step 2.
2. The two splits and what each tests, with the overlap numbers from Step 3 (feedback 1).
3. Main table: feature set × split, MAE / RMSE / R² (`summary_main.csv`).
4. Polymorph table: subset MAE, seen vs unseen, ranking accuracy, spread (`summary_polymorph.csv`) (feedback 2).
5. Feature importance figure and top-k table.
6. Tuned vs default results, if Step 8 was done.
7. Revised attribution table matching the roles above (feedback 3).

## Code map
| File | Purpose |
|---|---|
| `src/config.py` | Seed, paths, shared arguments |
| `src/featurize.py` | Download data, polymorph flags, Magpie / density / symmetry features |
| `src/data.py` | Load cached features and split files |
| `src/splits.py` | Make and check the random and grouped splits |
| `src/models.py` | Imputer + Random Forest pipeline, metrics |
| `src/polymorph.py` | Subset MAE, pairwise ranking accuracy, spread |
| `src/run_experiments.py` | Train, evaluate, save results and predictions |
| `src/importance.py` | Permutation importance, top-k feature selection |
| `src/tune.py` | Optuna Bayesian optimization (reach goal) |
| `src/summarize.py` | Report tables |
| `src/plots.py` | Report figures |
