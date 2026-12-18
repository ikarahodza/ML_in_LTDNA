"""
Locus-group leakage robustness check (Mix dataset, PoI, 306 features).

Motivation: the current pipeline's 80:20 train/test split (train_test_split with
stratify=y, random_state=seed) is done at the signal level. Because UpStream/DownStream
windows for nearby peaks of the same EPG locus overlap, part of the raw signal for one
row can be literally duplicated in another row from the same locus (e.g. DownStream_49
of one signal == UpStream_100 of a neighbouring signal). A random signal-level split can
therefore put two rows that share this overlap on opposite sides of the split, leaking a
sliver of test-set signal into training.

`components.csv` groups the 426 signals into 108 "comp" groups (one locus of one EPG per
group); every group is confirmed to sit entirely within one value of `comp` and never
spans the split. This script re-evaluates the four headline models from Table 2
(TabPFN Class Weights, ExtraTrees SMOTE, Random Forest SMOTE, LightGBM SMOTE) using
StratifiedGroupKFold (group = comp) instead of plain stratified train_test_split, across
the same 10 seeds used everywhere else in the project, and reports whether balanced
accuracy drops and whether the model ranking is preserved.

A second, stricter check uses `components.csv`'s `blk` column, which partitions all 426
signals into 4 groups by capillary-run/injection boundary (sizes 64/68/167/127). For
each seed, every model is evaluated with leave-one-block-out (train on 3 blocks, test on
the held-out block, for all 4 blocks), and balanced accuracy is computed once over the
pooled out-of-fold predictions across the full dataset. This is coarser and more
conservative than the locus-grouped check above and is the closest available proxy to a
profile-level held-out split (no true profile identifier exists in this dataset).

This is NOT a full re-run of the paper's pipeline (all 9 models x 5 strategies x 10
seeds, SHAP/DiCE/calibration/conformal). It is a scoped robustness check: same 4
best-strategy configurations already headlined in the paper, same 10 seeds, same model
hyperparameters, only the split changed from "random, signal-level" to
"StratifiedGroupKFold, locus-level" and, separately, "leave-one-block-out".
"""
import os
import warnings
import numpy as np
import pandas as pd
from collections import Counter

from sklearn.model_selection import StratifiedGroupKFold, GroupShuffleSplit
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import balanced_accuracy_score
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from imblearn.over_sampling import SMOTE
from lightgbm import LGBMClassifier
import lightgbm as lgb

warnings.filterwarnings("ignore")

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_FILE = os.path.join(PROJECT_ROOT, 'Input_Data-Mix-train.csv')
COMPONENTS_FILE = os.path.join(PROJECT_ROOT, 'components.csv')
OUT_DIR = os.path.join(PROJECT_ROOT, 'Mix_Results_PoI', 'multi_seed_aggregated')

SEEDS = [42, 123, 456, 789, 1011, 1213, 1415, 1617, 1819, 2021]

TABPFN_MODEL = 'tabpfn-v3.5-20260909.safetensors'

# Original (leaky, signal-level split) headline numbers from Table 2, for comparison.
ORIGINAL = {
    'TabPFN (Class Weights)': (0.883, 0.053),
    'ExtraTrees (SMOTE)': (0.828, 0.065),
    'Random Forest (SMOTE)': (0.806, 0.041),
    'LightGBM (SMOTE)': (0.805, 0.058),
}


def load_data():
    df = pd.read_csv(DATA_FILE)
    comp = pd.read_csv(COMPONENTS_FILE)
    assert len(df) == len(comp), "row count mismatch between training data and components.csv"
    # Join by row position, not by `sample` string: 7 sample names are reused across
    # different blocks for genuinely distinct signals (verified: same name, different
    # PoI/feature values), so a name-based merge silently cartesian-duplicates those
    # rows. Both files are confirmed row-order aligned (sample and Classification match
    # position-by-position for all 426 rows), so position is the correct join key here.
    assert (df['sample'].values == comp['sample'].values).all()
    assert (df['Classification'].values == comp['Classification'].values).all()

    le = LabelEncoder()
    y = le.fit_transform(df['Classification'])
    groups = comp['comp'].values
    blocks = comp['blk'].values
    X = df.drop(columns=['sample', 'Classification'])
    X = X.select_dtypes(include=[np.number])
    return X, y, groups, blocks, le


def grouped_split(X, y, groups, seed, n_splits=5):
    """StratifiedGroupKFold, first fold as the ~20% held-out test set."""
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    train_idx, test_idx = next(sgkf.split(X, y, groups=groups))
    return train_idx, test_idx


def lobo_splits(blocks):
    """Leave-one-block-out: yield (block_id, train_idx, test_idx) for each of the 4 blocks."""
    for b in sorted(set(blocks)):
        test_idx = np.where(blocks == b)[0]
        train_idx = np.where(blocks != b)[0]
        yield b, train_idx, test_idx


def safe_smote(X_tr, y_tr, seed):
    try:
        return SMOTE(random_state=seed, k_neighbors=5).fit_resample(X_tr, y_tr)
    except ValueError:
        # minority class too small in this fold's training split; fall back
        try:
            return SMOTE(random_state=seed, k_neighbors=1).fit_resample(X_tr, y_tr)
        except ValueError:
            return X_tr, y_tr


def run_tabpfn(X, y, train_idx, test_idx, seed):
    from tabpfn import TabPFNClassifier
    os.environ['TABPFN_NO_BROWSER'] = '1'
    key_file = os.path.join(PROJECT_ROOT, 'tabpfn.key')
    if os.path.exists(key_file):
        with open(key_file) as f:
            os.environ.setdefault('TABPFN_TOKEN', f.read().strip())

    scaler = StandardScaler()
    X_tr = scaler.fit_transform(X.iloc[train_idx])
    X_te = scaler.transform(X.iloc[test_idx])
    y_tr, y_te = y[train_idx], y[test_idx]

    clf = TabPFNClassifier(model_path=TABPFN_MODEL, balance_probabilities=True,
                            random_state=seed, memory_saving_mode=True)
    clf.fit(X_tr, y_tr)
    y_pred = clf.predict(X_te)
    return y_te, y_pred


def run_extratrees_smote(X, y, train_idx, test_idx, seed):
    X_tr, y_tr = X.iloc[train_idx], y[train_idx]
    X_te, y_te = X.iloc[test_idx], y[test_idx]
    X_tr_res, y_tr_res = safe_smote(X_tr, y_tr, seed)
    model = ExtraTreesClassifier(n_estimators=50, max_depth=None, class_weight=None,
                                  random_state=seed, n_jobs=-1)
    model.fit(X_tr_res, y_tr_res)
    y_pred = model.predict(X_te)
    return y_te, y_pred


def run_randomforest_smote(X, y, train_idx, test_idx, seed):
    X_tr, y_tr = X.iloc[train_idx], y[train_idx]
    X_te, y_te = X.iloc[test_idx], y[test_idx]
    X_tr_res, y_tr_res = safe_smote(X_tr, y_tr, seed)
    model = RandomForestClassifier(n_estimators=100, max_depth=None, random_state=seed,
                                    n_jobs=-1, class_weight=None)
    model.fit(X_tr_res, y_tr_res)
    y_pred = model.predict(X_te)
    return y_te, y_pred


def run_lightgbm_smote(X, y, train_idx, test_idx, groups, seed):
    X_tr_outer, y_tr_outer = X.iloc[train_idx], y[train_idx]
    X_te, y_te = X.iloc[test_idx], y[test_idx]
    groups_tr_outer = groups[train_idx]

    # Internal early-stopping validation split, also group-respecting.
    gss = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=seed)
    inner_train_idx, inner_val_idx = next(gss.split(X_tr_outer, y_tr_outer, groups=groups_tr_outer))
    X_tr = X_tr_outer.iloc[inner_train_idx]
    y_tr = y_tr_outer[inner_train_idx]
    X_val = X_tr_outer.iloc[inner_val_idx]
    y_val = y_tr_outer[inner_val_idx]

    X_tr_res, y_tr_res = safe_smote(X_tr, y_tr, seed)

    model = LGBMClassifier(n_estimators=1000, max_depth=6, learning_rate=0.1,
                            objective='multiclass', class_weight=None,
                            random_state=seed, verbose=-1)
    model.fit(X_tr_res, y_tr_res, eval_set=[(X_val, y_val)],
              callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)])
    y_pred = model.predict(X_te)
    return y_te, y_pred


def run_lobo(model_fn, X, y, blocks, seed, groups=None):
    """Leave-one-block-out: pool out-of-fold predictions across all 4 blocks, then
    compute a single balanced accuracy over the full dataset (as in the mentor's
    sens.py LeaveOneGroupOut check, but reusing this script's actual headline
    pipelines, resampling, and seeds instead of unresampled ET/RF only)."""
    y_true_all = np.empty(len(y), dtype=y.dtype)
    y_pred_all = np.empty(len(y), dtype=y.dtype)
    for _, train_idx, test_idx in lobo_splits(blocks):
        if groups is not None:
            y_te, y_pred = model_fn(X, y, train_idx, test_idx, groups, seed)
        else:
            y_te, y_pred = model_fn(X, y, train_idx, test_idx, seed)
        y_true_all[test_idx] = y_te
        y_pred_all[test_idx] = y_pred
    return balanced_accuracy_score(y_true_all, y_pred_all)


MODEL_FNS = {
    'TabPFN (Class Weights)': (run_tabpfn, False),
    'ExtraTrees (SMOTE)': (run_extratrees_smote, False),
    'Random Forest (SMOTE)': (run_randomforest_smote, False),
    'LightGBM (SMOTE)': (run_lightgbm_smote, True),
}


def main():
    X, y, groups, blocks, le = load_data()
    print(f"Loaded {len(X)} signals, {X.shape[1]} features, {len(set(groups))} locus groups, "
          f"{len(set(blocks))} blocks (sizes: {sorted(Counter(blocks).values())})")

    results = {name: [] for name in ORIGINAL}
    lobo_results = {name: [] for name in ORIGINAL}

    for seed in SEEDS:
        print(f"\n=== seed {seed} ===")
        train_idx, test_idx = grouped_split(X, y, groups, seed)
        print(f"train={len(train_idx)} test={len(test_idx)} "
              f"(groups: train={len(set(groups[train_idx]))}, test={len(set(groups[test_idx]))}, "
              f"overlap={len(set(groups[train_idx]) & set(groups[test_idx]))})")

        for name, (fn, needs_groups) in MODEL_FNS.items():
            if needs_groups:
                y_te, y_pred = fn(X, y, train_idx, test_idx, groups, seed)
            else:
                y_te, y_pred = fn(X, y, train_idx, test_idx, seed)
            ba = balanced_accuracy_score(y_te, y_pred)
            print(f"{name:28s} (grouped)  BA={ba:.4f}")
            results[name].append(ba)

            ba_lobo = run_lobo(fn, X, y, blocks, seed, groups=groups if needs_groups else None)
            print(f"{name:28s} (lobo)     BA={ba_lobo:.4f}")
            lobo_results[name].append(ba_lobo)

    print(f"\n{'='*70}")
    print("Grouped (locus-safe) vs. leave-one-block-out vs. original (signal-level) split, "
          "10-seed mean +/- SD")
    print(f"{'='*70}")
    rows = []
    for name in ORIGINAL:
        scores = results[name]
        lobo_scores = lobo_results[name]
        grouped_mean, grouped_std = np.mean(scores), np.std(scores, ddof=1)
        lobo_mean, lobo_std = np.mean(lobo_scores), np.std(lobo_scores, ddof=1)
        orig_mean, orig_std = ORIGINAL[name]
        delta = orig_mean - grouped_mean
        delta_lobo = orig_mean - lobo_mean
        print(f"{name:28s}  grouped={grouped_mean:.3f}+/-{grouped_std:.3f}  "
              f"lobo={lobo_mean:.3f}+/-{lobo_std:.3f}  "
              f"original={orig_mean:.3f}+/-{orig_std:.3f}  "
              f"delta_grouped={delta:+.3f}  delta_lobo={delta_lobo:+.3f}")
        rows.append({
            'model': name,
            'grouped_ba_mean': grouped_mean, 'grouped_ba_std': grouped_std,
            'lobo_ba_mean': lobo_mean, 'lobo_ba_std': lobo_std,
            'original_ba_mean': orig_mean, 'original_ba_std': orig_std,
            'delta_grouped': delta, 'delta_lobo': delta_lobo,
            'per_seed_grouped_ba': scores,
            'per_seed_lobo_ba': lobo_scores,
        })

    out = pd.DataFrame(rows)
    os.makedirs(OUT_DIR, exist_ok=True)
    out_path = os.path.join(OUT_DIR, 'grouped_cv_leakage_check.csv')
    out.to_csv(out_path, index=False)
    print(f"\nSaved: {out_path}")

    ranking_orig = sorted(ORIGINAL, key=lambda k: ORIGINAL[k][0], reverse=True)
    ranking_grouped = sorted(results, key=lambda k: np.mean(results[k]), reverse=True)
    ranking_lobo = sorted(lobo_results, key=lambda k: np.mean(lobo_results[k]), reverse=True)
    print(f"\nOriginal ranking:  {ranking_orig}")
    print(f"Grouped ranking:   {ranking_grouped}")
    print(f"LOBO ranking:      {ranking_lobo}")
    print(f"Ranking preserved (grouped): {ranking_orig == ranking_grouped}")
    print(f"Ranking preserved (lobo):    {ranking_orig == ranking_lobo}")


if __name__ == '__main__':
    main()
