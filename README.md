# Transformer-based in-context learning outperforms traditional classifiers for peak classification in low-template DNA mixture electropherograms

## Key Results

| Dataset | Best Model | Balanced Accuracy (10 seeds) |
|---|---|---|
| Mix (two-person mixtures) | TabPFN-3.5 (Class Weights) | **0.883 ± 0.053** |
| Single-source | Extra Trees (SMOTE) / TabPFN-3.5 (Original) | **0.979 ± 0.023** / **0.979 ± 0.027** (effectively tied) |

TabPFN-3.5 achieves a 20.2% relative improvement over the best Tan et al. (2025) baseline (MLP: 0.735) on the Mix dataset without any hyperparameter tuning.

---

## Dataset

426 labelled peaks from capillary electrophoresis profiles of 11 verified two-person DNA mixtures (Tan et al., 2025):

| Class | n | % |
|---|---|---|
| Allele | 223 | 52.3% |
| Back Stutter | 89 | 20.9% |
| Pull-Up | 81 | 19.0% |
| Forward Stutter | 33 | 7.7% |

306 peak-level features per signal, including `PoI` (Point of Interest), the column identifying the specific peak location flagged in the electropherogram signal. Stratified 80:20 splits, 10 random seeds (42, 123, 456, 789, 1011, 1213, 1415, 1617, 1819, 2021).

---

## Models

Nine classifiers evaluated across six class-imbalance strategies:

**Tree ensemble / gradient boosting**
- Extra Trees (`scripts/ExTraTrees.py`)
- LightGBM (`scripts/lightGBM.py`)
- XGBoost (`scripts/XGBoost.py`)
- Random Forest (`scripts/randomForest.py`)

**Transformer**
- TabPFN-3.5 (`scripts/TabPFN.py`) — prior-data fitted network, in-context inference

**Traditional baselines (Tan et al. reproduction)**
- Support Vector Machine (`scripts/svm.py`)
- Multilayer Perceptron (`scripts/mlp.py`)
- Logistic Regression (`scripts/logre.py`)
- Gaussian Naive Bayes (`scripts/gnb.py`)

**Resampling strategies**: Original, Class Weights, SMOTE, Borderline-SMOTE, RandomOverSampler, RandomUnderSampler

---

## Explainability

- **SHAP** — TreeExplainer (ET, RF), native XGBoost, LinearExplainer (LR), KernelExplainer (SVM, MLP, GNB, TabPFN)
- **DiCE** — diverse counterfactual explanations for the other eight classifiers; excluded for TabPFN due to the prohibitive cost of its counterfactual search (see permutation/prototype analysis below instead)
- **Permutation importance** — TabPFN (top SHAP features)
- **Prototype analysis** — nearest training instances for TabPFN predictions

---

## Project Structure

```
ML_in_LTDNA/
├── scripts/
│   ├── ExTraTrees.py                      # Extra Trees
│   ├── TabPFN.py                          # TabPFN-3.5
│   ├── XGBoost.py                         # XGBoost
│   ├── lightGBM.py                        # LightGBM
│   ├── randomForest.py                    # Random Forest
│   ├── svm.py                             # SVM
│   ├── mlp.py                             # MLP
│   ├── logre.py                           # Logistic Regression
│   ├── gnb.py                             # Gaussian Naive Bayes
│   ├── helper_functions.py                # Shared utilities
│   ├── model_colors.py                    # Consistent colour scheme for figures
│   ├── MLtoPeak-STEP1.py                  # Data preprocessing
│   ├── run_multi_seed_training.py         # Run the 8 non-TabPFN models across 10 seeds
│   ├── run_tabpfn_train_explain_cycle.py  # Train → explain → delete .pkl, one TabPFN seed at a time (disk-safe; recommended)
│   ├── run_tabpfn_explainability.py       # TabPFN explainability for one dataset/seed (called by the cycle script above)
│   ├── run_tabpfn_all_seeds.py            # Legacy: trains all TabPFN seeds without the per-seed delete step; can fill disk on constrained hosts
│   ├── aggregate_multi_seed_results.py    # Aggregate seed results → JSON/CSV (all 9 models)
│   ├── generate_model_comparison_figures.py  # Figure 2 and Figure 3
│   ├── generate_multiseed_violin_plot.py  # Figure 1
│   ├── generate_pr_curves.py              # Figure 5
│   ├── redraw_publication_figures.py      # Figure 4 and Figure 6
│   ├── compute_tabpfn_shap.py             # SHAP for TabPFN (fits fresh; avoids pickling TabPFN)
│   ├── shap_comprehensive_analysis.py     # SHAP for the other 8 models
│   ├── dice_explainability.py             # DiCE counterfactuals (skips TabPFN — see Explainability above)
│   ├── tabpfn_prototypes_and_permutation.py  # Permutation importance + prototypes (TabPFN only)
│   ├── tabpfn_grouped_permutation_importance.py  # TabPFN grouped permutation importance (17 feature groups, 10 seeds x 2 repeats)
│   ├── conformal_multiseed.py             # Split conformal prediction, multi-seed (Table: conformal prediction)
│   ├── grouped_cv_leakage_check.py        # Leave-one-block-out robustness check (Table: robustness checks)
│   └── strategy_selection_bias_check.py   # Nested-selection robustness check (Table: robustness checks)
│
├── Mix_Results_PoI/                       # Mix dataset results, PoI feature included (current/primary)
│   ├── data/                              # Seed-42 predictions + error-analysis CSVs (all models)
│   ├── figures/                           # Publication figures (Figures 1–7)
│   ├── models/                            # Trained model pickles, seed 42 only
│   ├── reports/
│   │   ├── combined_results.json          # Seed-42 results, non-TabPFN models
│   │   ├── combined_results_v35.json      # Seed-42 results, TabPFN-3.5
│   │   └── combined_report_all_models*.html
│   ├── multi_seed_aggregated/
│   │   ├── aggregated_results.{json,csv}  # Mean ± SD across 10 seeds, all 9 models including TabPFN
│   │   ├── conformal_multiseed.csv        # Split conformal prediction, multi-seed
│   │   ├── grouped_cv_leakage_check.csv   # Leave-one-block-out results
│   │   ├── strategy_selection_bias_{summary,detail}.csv  # Nested-selection results
│   │   └── tabpfn_grouped_permutation_{summary,detail}.csv  # TabPFN grouped permutation importance
│   ├── seed_123/ … seed_2021/             # Per-seed results, non-TabPFN models (seeds 2–10)
│   ├── seed_123_v35/ … seed_2021_v35/     # Per-seed results, TabPFN-3.5 (seeds 2–10); models/ left empty — .pkl deleted right after explainability to save disk (see run_tabpfn_train_explain_cycle.py)
│   ├── shap_explainability/               # SHAP bar plots and CSVs
│   ├── permutation_importance/            # Permutation importance (all models)
│   ├── tabpfn_prototypes_and_permutation/ # TabPFN prototype + permutation importance
│   └── dice_explainability/               # DiCE aggregated feature changes (8 non-TabPFN models)
│
├── Single_Results_PoI/                    # Same structure — single-source dataset, PoI included
│
├── Input_Data-Mix-train.csv               # Mix dataset (426 signals, 306 features)
├── Input_Data-Single-train.csv            # Single-source dataset (200 signals)
└── requirements_pinned.txt               # Pinned Python dependencies
```

> BibTeX references for the manuscript (`cas-refs.bib`) live in the separate, gitignored `paper/` working copy, not in this repository tree.

---

## Requirements

```
python >= 3.11
numpy==1.26.4
pandas==2.2.2
matplotlib==3.8.1
scikit-learn==1.6.1
joblib==1.6.0
imbalanced-learn==0.12.4
tabpfn==9.2.0
dice-ml==0.12
seaborn==0.13.2
shap==0.49.1
```
This is the exact content of `requirements_pinned.txt`. `xgboost`, `lightgbm`, and `jsonschema` are also required but are not currently pinned there (installed unpinned); versions known to work are `xgboost==3.1.2`, `lightgbm==4.6.0`, `jsonschema==4.23.0`.

Install:
```bash
pip install -r requirements_pinned.txt
```

**TabPFN API key**: Required once, to authenticate the download of TabPFN's pretrained
model weights from Prior Labs. After that one-time download, TabPFN inference itself
runs entirely locally on your own hardware — no case data is sent to Prior Labs or any
external server. Create a `tabpfn.key` file in the repository root containing your Prior
Labs API token (nothing else):
```bash
echo "your_token_here" > tabpfn.key
```
Scripts that use TabPFN read this file automatically and set `TABPFN_TOKEN` for you.
`tabpfn.key` is listed in `.gitignore`

---

## Usage

### Run a single model (seed 42, Mix dataset)
```bash
python scripts/ExTraTrees.py mix
python scripts/TabPFN.py mix
python scripts/XGBoost.py mix
python scripts/lightGBM.py mix
python scripts/randomForest.py mix
python scripts/svm.py mix
python scripts/mlp.py mix
python scripts/logre.py mix
python scripts/gnb.py mix
```

Replace `mix` with `single` for the single-source dataset. Results are written to `<Dataset>_Results_PoI/`.

### Run multi-seed training (10 seeds, all models)
```bash
python scripts/run_multi_seed_training.py mix
python scripts/run_tabpfn_train_explain_cycle.py --datasets mix   # TabPFN: train -> explain -> delete .pkl, per seed
python scripts/aggregate_multi_seed_results.py
```
`run_tabpfn_train_explain_cycle.py` is the recommended way to run TabPFN across all seeds — it trains, immediately runs that seed's explainability, then deletes its `.pkl` files before moving on, so disk never holds more than one seed's models at once. The older `run_tabpfn_all_seeds.py` keeps every seed's models on disk simultaneously and can fill a small-disk host.

### Run explainability
```bash
python scripts/shap_comprehensive_analysis.py mix
python scripts/compute_tabpfn_shap.py
python scripts/dice_explainability.py mix
python scripts/tabpfn_prototypes_and_permutation.py
```

---

## Citation
Underlying dataset:

> Tan, M., et al. (2025). Explainable artificial intelligence in forensic DNA analysis: Alleles identification in challenging electropherograms using supervised machine learning methods. *Forensic Science International: Genetics*, 78, 103289. https://doi.org/10.1016/j.fsigen.2025.103289
