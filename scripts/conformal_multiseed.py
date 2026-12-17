"""
Multi-seed split conformal prediction (Mix dataset, PoI, 306 features).

Replaces the single-seed-42 resampling design in conformal_predictions.ipynb
(200 resamples of one fixed 86-sample holdout, i.e. not independent
experiments) with a genuine 10-independent-seed design: each of the 10 seeds
supplies its own train/test partition, so the cross-seed mean +/- SD is a
real repeated-experiment uncertainty estimate, consistent with how every
other multi-seed result in the paper is computed.

Within each seed, the seed's 86-sample test set is further split 50:50 into
calibration/test; to reduce single-split noise that inner split is resampled
N_INNER times and averaged to one point estimate per seed (this averaging is
NOT reported as uncertainty -- only the cross-seed spread is).

Models: TabPFN 3.5 (Class Weights), Extra Trees (SMOTE), Random Forest (SMOTE),
LightGBM (SMOTE), XGBoost (SMOTE) -- the five best-strategy models reported in
Table~2 of the paper (Random Forest added so the conformal analysis covers the
same top-performing models as the rest of the comparison).
"""
import os
import numpy as np
import pandas as pd

SEEDS = [42, 123, 456, 789, 1011, 1213, 1415, 1617, 1819, 2021]
ALPHA = 0.10
CAL_FRAC = 0.50
N_INNER = 50  # inner resamples per seed, averaged (not reported as uncertainty)

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(PROJECT_ROOT, 'Mix_Results_PoI')

MODELS = [
    ('tabpfn', 'TabPFN (Class Weights)', 'predictions_tabpfn_classweights_v35.csv', True),
    ('extratrees', 'Extra Trees (SMOTE)', 'predictions_extratrees_smote.csv', False),
    ('randomforest', 'Random Forest (SMOTE)', 'predictions_randomforest_smote.csv', False),
    ('lgbm', 'LightGBM (SMOTE)', 'predictions_lgbm_smote.csv', False),
    ('xgboost', 'XGBoost (SMOTE)', 'predictions_xgboost_smote.csv', False),
]

PROB_COLS_NAMED = ['Prob_Allele', 'Prob_Back_Stutter', 'Prob_Forward_Stutter', 'Prob_Pull_Up']
PROB_COLS_INDEXED = ['Prob_0', 'Prob_1', 'Prob_2', 'Prob_3']


def seed_data_dir(seed, is_tabpfn):
    if seed == 42:
        return os.path.join(RESULTS, 'data')
    suffix = '_v35' if is_tabpfn else ''
    return os.path.join(RESULTS, f'seed_{seed}{suffix}', 'data')


def lac_scores(probs, y_true):
    return 1.0 - probs[np.arange(len(y_true)), y_true]


def calibrate(cal_scores, alpha):
    n = len(cal_scores)
    level = np.ceil((n + 1) * (1 - alpha)) / n
    if level > 1.0:
        return np.inf
    return float(np.quantile(cal_scores, level, method='higher'))


def prediction_sets(probs, q_hat):
    threshold = 1.0 - q_hat
    return [list(np.where(row >= threshold)[0]) for row in probs]


def main():
    rows = []
    for key, label, fname, is_tabpfn in MODELS:
        per_seed_cov, per_seed_size, per_seed_singleton = [], [], []

        for seed in SEEDS:
            path = os.path.join(seed_data_dir(seed, is_tabpfn), fname)
            df = pd.read_csv(path)
            pcols = PROB_COLS_NAMED if PROB_COLS_NAMED[0] in df.columns else PROB_COLS_INDEXED
            y = df['True_Label'].values.astype(int)
            p = df[pcols].values.astype(float)
            n = len(y)

            inner_cov, inner_size, inner_singleton = [], [], []
            for inner_seed in range(N_INNER):
                rng = np.random.default_rng(seed * 1000 + inner_seed)
                idx = rng.permutation(n)
                n_cal = int(n * CAL_FRAC)
                cal_idx, test_idx = idx[:n_cal], idx[n_cal:]

                q_hat = calibrate(lac_scores(p[cal_idx], y[cal_idx]), ALPHA)
                sets = prediction_sets(p[test_idx], q_hat)
                y_test = y[test_idx]

                covered = np.mean([y_test[i] in s for i, s in enumerate(sets)])
                sizes = [len(s) for s in sets]
                singleton = np.mean([len(s) == 1 for s in sets])

                inner_cov.append(covered)
                inner_size.append(np.mean(sizes))
                inner_singleton.append(singleton)

            # one point estimate per seed (average over inner resamples)
            per_seed_cov.append(np.mean(inner_cov))
            per_seed_size.append(np.mean(inner_size))
            per_seed_singleton.append(np.mean(inner_singleton))

        rows.append({
            'model': label,
            'coverage_mean': np.mean(per_seed_cov),
            'coverage_std': np.std(per_seed_cov, ddof=1),
            'set_size_mean': np.mean(per_seed_size),
            'set_size_std': np.std(per_seed_size, ddof=1),
            'singleton_mean': np.mean(per_seed_singleton),
            'singleton_std': np.std(per_seed_singleton, ddof=1),
            'per_seed_coverage': per_seed_cov,
            'per_seed_set_size': per_seed_size,
            'per_seed_singleton': per_seed_singleton,
        })

    out = pd.DataFrame(rows)
    print(f"Split conformal prediction, alpha={ALPHA} (nominal coverage={1-ALPHA:.0%})")
    print(f"10 independent seeds, {N_INNER} inner calibration/test resamples averaged per seed\n")
    for r in rows:
        print(f"{r['model']:28s}  "
              f"coverage={r['coverage_mean']:.3f}+/-{r['coverage_std']:.3f}  "
              f"set_size={r['set_size_mean']:.2f}+/-{r['set_size_std']:.2f}  "
              f"singleton={r['singleton_mean']:.1%}+/-{r['singleton_std']:.1%}")

    out_path = os.path.join(RESULTS, 'multi_seed_aggregated', 'conformal_multiseed.csv')
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    out.drop(columns=['per_seed_coverage', 'per_seed_set_size', 'per_seed_singleton']).to_csv(out_path, index=False)
    print(f"\nSaved: {out_path}")


if __name__ == '__main__':
    main()
