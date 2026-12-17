"""
Strategy-selection bias check (Mix dataset, PoI, 306 features).

Motivation: for each model, Table 2 reports whichever of up to 5 class-imbalance
strategies (Original, SMOTE, RandomOverSampler, RandomUnderSampler, Class Weights)
scored best balanced accuracy on the held-out test set, for that seed. The test set is
therefore used twice: once to pick the winning strategy, and again to report its score.
Picking the best of several attempts scored on the same data that is later reported
tends to inflate the reported number relative to an independent sample, even when no
strategy is truly superior.

This script re-evaluates the four best-performing Mix classifiers (TabPFN, ExtraTrees,
Random Forest, LightGBM; all headlined in Table 2) with the strategy chosen WITHOUT
touching the real test set: for the three tree-based models, via 5-fold stratified CV
done entirely inside each seed's training split; for TabPFN, via a single inner
train/validation split inside the training split (a cheaper stand-in for 5-fold CV,
since TabPFN's per-fit inference cost makes 5x the inner fits expensive). The winning
strategy is then retrained on the full training split and scored once, for the first
time, on the real test set.

Same 10 seeds, same original signal-level 80:20 stratified split, same model
hyperparameters as the main pipeline (scripts/randomForest.py, ExTraTrees.py,
lightGBM.py, TabPFN.py) -- only the strategy-selection step is changed from "look at
the test score for all 5 and keep the best" to "look only at training-internal
validation, then score the chosen one once".
"""
import os
import warnings
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import balanced_accuracy_score
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from imblearn.over_sampling import SMOTE, RandomOverSampler
from imblearn.under_sampling import RandomUnderSampler
from lightgbm import LGBMClassifier
import lightgbm as lgb

warnings.filterwarnings("ignore")

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_FILE = os.path.join(PROJECT_ROOT, 'Input_Data-Mix-train.csv')
OUT_DIR = os.path.join(PROJECT_ROOT, 'Mix_Results_PoI', 'multi_seed_aggregated')

SEEDS = [42, 123, 456, 789, 1011, 1213, 1415, 1617, 1819, 2021]
STRATEGY_NAMES = ['Original', 'SMOTE', 'RandomOverSampler', 'RandomUnderSampler', 'ClassWeights']
TABPFN_MODEL = 'tabpfn-v3.5-20260909.safetensors'

# Original (double-dipped: best-of-5-on-test) headline numbers from Table 2.
ORIGINAL = {
    'TabPFN': (0.883, 0.053, 'ClassWeights'),
    'ExtraTrees': (0.828, 0.065, 'SMOTE'),
    'RandomForest': (0.806, 0.041, 'SMOTE'),
    'LightGBM': (0.805, 0.058, 'SMOTE'),
}


def load_data():
    df = pd.read_csv(DATA_FILE)
    le = LabelEncoder()
    y = le.fit_transform(df['Classification'])
    X = df.drop(columns=['sample', 'Classification'])
    X = X.select_dtypes(include=[np.number])
    return X, y


def safe_resample(resampler, X_tr, y_tr):
    try:
        return resampler.fit_resample(X_tr, y_tr)
    except ValueError:
        return X_tr, y_tr


def resample_for_strategy(strategy, X_tr, y_tr, seed):
    """Returns (X_resampled, y_resampled, class_weight_param)."""
    if strategy == 'Original':
        return X_tr, y_tr, None
    if strategy == 'ClassWeights':
        return X_tr, y_tr, 'balanced'
    if strategy == 'SMOTE':
        try:
            r = SMOTE(random_state=seed, k_neighbors=5)
            return (*r.fit_resample(X_tr, y_tr), None)
        except ValueError:
            try:
                r = SMOTE(random_state=seed, k_neighbors=1)
                return (*r.fit_resample(X_tr, y_tr), None)
            except ValueError:
                return X_tr, y_tr, None
    if strategy == 'RandomOverSampler':
        return (*safe_resample(RandomOverSampler(random_state=seed), X_tr, y_tr), None)
    if strategy == 'RandomUnderSampler':
        return (*safe_resample(RandomUnderSampler(random_state=seed), X_tr, y_tr), None)
    raise ValueError(strategy)


# ---------------------------------------------------------------------------
# Random Forest / ExtraTrees: inner 5-fold CV over the outer training split
# ---------------------------------------------------------------------------

def fit_predict_rf(X_tr, y_tr, X_ev, class_weight, seed):
    model = RandomForestClassifier(n_estimators=100, max_depth=None, random_state=seed,
                                    n_jobs=-1, class_weight=class_weight)
    model.fit(X_tr, y_tr)
    return model.predict(X_ev)


def fit_predict_et(X_tr, y_tr, X_ev, class_weight, seed, n_estimators):
    model = ExtraTreesClassifier(n_estimators=n_estimators, max_depth=None,
                                  class_weight=class_weight, random_state=seed, n_jobs=-1)
    model.fit(X_tr, y_tr)
    return model.predict(X_ev)


def select_strategy_tree(X_train, y_train, seed, fit_predict_fn, n_inner_splits=5):
    """5-fold inner CV strategy selection for a tree-based model. Returns the winning
    strategy name and its mean inner-CV balanced accuracy."""
    skf = StratifiedKFold(n_splits=n_inner_splits, shuffle=True, random_state=seed)
    scores = {s: [] for s in STRATEGY_NAMES}
    for inner_train_idx, inner_val_idx in skf.split(X_train, y_train):
        X_itr, y_itr = X_train.iloc[inner_train_idx], y_train[inner_train_idx]
        X_ival, y_ival = X_train.iloc[inner_val_idx], y_train[inner_val_idx]
        for strategy in STRATEGY_NAMES:
            X_res, y_res, class_weight = resample_for_strategy(strategy, X_itr, y_itr, seed)
            y_pred = fit_predict_fn(X_res, y_res, X_ival, class_weight, seed)
            scores[strategy].append(balanced_accuracy_score(y_ival, y_pred))
    mean_scores = {s: np.mean(v) for s, v in scores.items()}
    best = max(mean_scores, key=mean_scores.get)
    return best, mean_scores[best]


def run_randomforest(X, y, train_idx, test_idx, seed):
    X_train, y_train = X.iloc[train_idx], y[train_idx]
    X_test, y_test = X.iloc[test_idx], y[test_idx]

    best_strategy, inner_ba = select_strategy_tree(
        X_train, y_train, seed,
        lambda X_tr, y_tr, X_ev, cw, sd: fit_predict_rf(X_tr, y_tr, X_ev, cw, sd))

    X_res, y_res, class_weight = resample_for_strategy(best_strategy, X_train, y_train, seed)
    y_pred = fit_predict_rf(X_res, y_res, X_test, class_weight, seed)
    return best_strategy, inner_ba, balanced_accuracy_score(y_test, y_pred)


def run_extratrees(X, y, train_idx, test_idx, seed):
    X_train, y_train = X.iloc[train_idx], y[train_idx]
    X_test, y_test = X.iloc[test_idx], y[test_idx]

    def et_fit_predict(X_tr, y_tr, X_ev, cw, sd):
        n_est = 50 if cw is None and len(X_tr) != len(X_train) else 100
        # n_estimators is reduced to 50 for resampled (over-sampling) strategies, matching
        # the original ExTraTrees.py convention ("reduced for memory"); RandomUnderSampler
        # and the non-resampled strategies keep the full 100.
        return fit_predict_et(X_tr, y_tr, X_ev, cw, sd, n_estimators=n_est)

    # Determine n_estimators per strategy exactly as ExTraTrees.py does, rather than by
    # inferring it from resampled row count (RandomUnderSampler also changes row count).
    def et_fit_predict_named(strategy):
        def _fn(X_tr, y_tr, X_ev, cw, sd):
            n_est = 50 if strategy in ('SMOTE', 'RandomOverSampler') else 100
            return fit_predict_et(X_tr, y_tr, X_ev, cw, sd, n_estimators=n_est)
        return _fn

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    scores = {s: [] for s in STRATEGY_NAMES}
    for inner_train_idx, inner_val_idx in skf.split(X_train, y_train):
        X_itr, y_itr = X_train.iloc[inner_train_idx], y_train[inner_train_idx]
        X_ival, y_ival = X_train.iloc[inner_val_idx], y_train[inner_val_idx]
        for strategy in STRATEGY_NAMES:
            X_res, y_res, class_weight = resample_for_strategy(strategy, X_itr, y_itr, seed)
            y_pred = et_fit_predict_named(strategy)(X_res, y_res, X_ival, class_weight, seed)
            scores[strategy].append(balanced_accuracy_score(y_ival, y_pred))
    mean_scores = {s: np.mean(v) for s, v in scores.items()}
    best_strategy = max(mean_scores, key=mean_scores.get)
    inner_ba = mean_scores[best_strategy]

    X_res, y_res, class_weight = resample_for_strategy(best_strategy, X_train, y_train, seed)
    y_pred = et_fit_predict_named(best_strategy)(X_res, y_res, X_test, class_weight, seed)
    return best_strategy, inner_ba, balanced_accuracy_score(y_test, y_pred)


# ---------------------------------------------------------------------------
# LightGBM: inner 5-fold CV, each fold carving its own 85/15 early-stopping split
# ---------------------------------------------------------------------------

def fit_predict_lgbm(X_tr, y_tr, X_ev, class_weight, seed):
    X_tr_split, X_val_split, y_tr_split, y_val_split = train_test_split(
        X_tr, y_tr, test_size=0.15, random_state=seed, stratify=y_tr)
    model = LGBMClassifier(n_estimators=1000, max_depth=6, learning_rate=0.1,
                            objective='multiclass', class_weight=class_weight,
                            random_state=seed, verbose=-1)
    model.fit(X_tr_split, y_tr_split, eval_set=[(X_val_split, y_val_split)],
              callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)])
    return model.predict(X_ev)


def run_lightgbm(X, y, train_idx, test_idx, seed):
    X_train, y_train = X.iloc[train_idx], y[train_idx]
    X_test, y_test = X.iloc[test_idx], y[test_idx]

    # Resampling happens on the pre-early-stopping-split training data, mirroring
    # lightGBM.py: the early-stopping validation set is carved out fresh inside
    # fit_predict_lgbm, before resampling, for both inner folds and the final fit.
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    scores = {s: [] for s in STRATEGY_NAMES}
    for inner_train_idx, inner_val_idx in skf.split(X_train, y_train):
        X_itr, y_itr = X_train.iloc[inner_train_idx], y_train[inner_train_idx]
        X_ival, y_ival = X_train.iloc[inner_val_idx], y_train[inner_val_idx]
        for strategy in STRATEGY_NAMES:
            X_res, y_res, class_weight = resample_for_strategy(strategy, X_itr, y_itr, seed)
            y_pred = fit_predict_lgbm(X_res, y_res, X_ival, class_weight, seed)
            scores[strategy].append(balanced_accuracy_score(y_ival, y_pred))
    mean_scores = {s: np.mean(v) for s, v in scores.items()}
    best_strategy = max(mean_scores, key=mean_scores.get)
    inner_ba = mean_scores[best_strategy]

    X_res, y_res, class_weight = resample_for_strategy(best_strategy, X_train, y_train, seed)
    y_pred = fit_predict_lgbm(X_res, y_res, X_test, class_weight, seed)
    return best_strategy, inner_ba, balanced_accuracy_score(y_test, y_pred)


# ---------------------------------------------------------------------------
# TabPFN: single inner train/val split (not 5-fold) for strategy selection,
# to keep the number of TabPFN fits tractable.
# ---------------------------------------------------------------------------

def fit_predict_tabpfn(X_tr, y_tr, X_ev, balance_probabilities, seed):
    from tabpfn import TabPFNClassifier
    clf = TabPFNClassifier(model_path=TABPFN_MODEL, balance_probabilities=balance_probabilities,
                            random_state=seed, memory_saving_mode=True)
    clf.fit(X_tr, y_tr)
    return clf.predict(X_ev)


def run_tabpfn(X, y, train_idx, test_idx, seed):
    os.environ['TABPFN_NO_BROWSER'] = '1'
    key_file = os.path.join(PROJECT_ROOT, 'tabpfn.key')
    if os.path.exists(key_file):
        with open(key_file) as f:
            os.environ.setdefault('TABPFN_TOKEN', f.read().strip())

    X_train, y_train = X.iloc[train_idx], y[train_idx]
    X_test, y_test = X.iloc[test_idx], y[test_idx]

    inner_train_idx, inner_val_idx = train_test_split(
        np.arange(len(X_train)), test_size=0.2, random_state=seed, stratify=y_train)
    X_itr, y_itr = X_train.iloc[inner_train_idx], y_train[inner_train_idx]
    X_ival, y_ival = X_train.iloc[inner_val_idx], y_train[inner_val_idx]

    scaler_inner = StandardScaler()
    X_itr_scaled = scaler_inner.fit_transform(X_itr)
    X_ival_scaled = scaler_inner.transform(X_ival)

    scores = {}
    for strategy in STRATEGY_NAMES:
        X_res, y_res, class_weight = resample_for_strategy(strategy, pd.DataFrame(X_itr_scaled), y_itr, seed)
        y_pred = fit_predict_tabpfn(X_res, y_res, X_ival_scaled, class_weight == 'balanced', seed)
        scores[strategy] = balanced_accuracy_score(y_ival, y_pred)
    best_strategy = max(scores, key=scores.get)
    inner_ba = scores[best_strategy]

    scaler_full = StandardScaler()
    X_train_scaled = scaler_full.fit_transform(X_train)
    X_test_scaled = scaler_full.transform(X_test)
    X_res, y_res, class_weight = resample_for_strategy(best_strategy, pd.DataFrame(X_train_scaled), y_train, seed)
    y_pred = fit_predict_tabpfn(X_res, y_res, X_test_scaled, class_weight == 'balanced', seed)
    return best_strategy, inner_ba, balanced_accuracy_score(y_test, y_pred)


def main():
    X, y = load_data()
    print(f"Loaded {len(X)} signals, {X.shape[1]} features")

    rows = []
    per_model_test_ba = {name: [] for name in ORIGINAL}
    chosen_strategies = {name: [] for name in ORIGINAL}

    for seed in SEEDS:
        print(f"\n=== seed {seed} ===")
        train_idx, test_idx = train_test_split(
            np.arange(len(X)), test_size=0.2, random_state=seed, stratify=y)

        strat, inner_ba, test_ba = run_tabpfn(X, y, train_idx, test_idx, seed)
        print(f"TabPFN       chosen={strat:20s} inner_BA={inner_ba:.4f}  test_BA={test_ba:.4f}")
        per_model_test_ba['TabPFN'].append(test_ba)
        chosen_strategies['TabPFN'].append(strat)
        rows.append({'seed': seed, 'model': 'TabPFN', 'chosen_strategy': strat,
                     'inner_cv_ba': inner_ba, 'test_ba': test_ba})

        strat, inner_ba, test_ba = run_extratrees(X, y, train_idx, test_idx, seed)
        print(f"ExtraTrees   chosen={strat:20s} inner_BA={inner_ba:.4f}  test_BA={test_ba:.4f}")
        per_model_test_ba['ExtraTrees'].append(test_ba)
        chosen_strategies['ExtraTrees'].append(strat)
        rows.append({'seed': seed, 'model': 'ExtraTrees', 'chosen_strategy': strat,
                     'inner_cv_ba': inner_ba, 'test_ba': test_ba})

        strat, inner_ba, test_ba = run_randomforest(X, y, train_idx, test_idx, seed)
        print(f"RandomForest chosen={strat:20s} inner_BA={inner_ba:.4f}  test_BA={test_ba:.4f}")
        per_model_test_ba['RandomForest'].append(test_ba)
        chosen_strategies['RandomForest'].append(strat)
        rows.append({'seed': seed, 'model': 'RandomForest', 'chosen_strategy': strat,
                     'inner_cv_ba': inner_ba, 'test_ba': test_ba})

        strat, inner_ba, test_ba = run_lightgbm(X, y, train_idx, test_idx, seed)
        print(f"LightGBM     chosen={strat:20s} inner_BA={inner_ba:.4f}  test_BA={test_ba:.4f}")
        per_model_test_ba['LightGBM'].append(test_ba)
        chosen_strategies['LightGBM'].append(strat)
        rows.append({'seed': seed, 'model': 'LightGBM', 'chosen_strategy': strat,
                     'inner_cv_ba': inner_ba, 'test_ba': test_ba})

    print(f"\n{'='*70}")
    print("Nested-selection (unbiased) vs. original (best-of-5-on-test) BA, 10-seed mean +/- SD")
    print(f"{'='*70}")
    summary_rows = []
    for name in ORIGINAL:
        nested_mean = np.mean(per_model_test_ba[name])
        nested_std = np.std(per_model_test_ba[name], ddof=1)
        orig_mean, orig_std, orig_strategy = ORIGINAL[name]
        delta = orig_mean - nested_mean
        from collections import Counter
        strat_counts = Counter(chosen_strategies[name])
        print(f"{name:14s} nested={nested_mean:.3f}+/-{nested_std:.3f}  "
              f"original={orig_mean:.3f}+/-{orig_std:.3f} ({orig_strategy})  "
              f"delta={delta:+.3f}  chosen_strategies={dict(strat_counts)}")
        summary_rows.append({
            'model': name,
            'nested_ba_mean': nested_mean, 'nested_ba_std': nested_std,
            'original_ba_mean': orig_mean, 'original_ba_std': orig_std,
            'original_strategy': orig_strategy,
            'delta': delta,
            'chosen_strategy_counts': dict(strat_counts),
            'per_seed_nested_ba': per_model_test_ba[name],
        })

    os.makedirs(OUT_DIR, exist_ok=True)
    detail_path = os.path.join(OUT_DIR, 'strategy_selection_bias_detail.csv')
    pd.DataFrame(rows).to_csv(detail_path, index=False)
    summary_path = os.path.join(OUT_DIR, 'strategy_selection_bias_summary.csv')
    pd.DataFrame(summary_rows).to_csv(summary_path, index=False)
    print(f"\nSaved: {detail_path}")
    print(f"Saved: {summary_path}")

    ranking_orig = sorted(ORIGINAL, key=lambda k: ORIGINAL[k][0], reverse=True)
    ranking_nested = sorted(per_model_test_ba, key=lambda k: np.mean(per_model_test_ba[k]), reverse=True)
    print(f"\nOriginal ranking: {ranking_orig}")
    print(f"Nested ranking:   {ranking_nested}")
    print(f"Ranking preserved: {ranking_orig == ranking_nested}")


if __name__ == '__main__':
    main()
