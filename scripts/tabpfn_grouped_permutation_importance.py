"""
Grouped permutation importance for TabPFN (Original strategy), across all 10 seeds.

Replaces the previous single-seed, 306-individual-feature KernelExplainer SHAP
(3 background samples, 3 test samples, 50 perturbations) and single-repeat
per-feature permutation importance for TabPFN, both of which were too noisy
at that sample size to support feature-level conclusions.

Instead of attributing importance to each of the 306 individual features, this
groups them into 17 domain-meaningful blocks (peak shoulders, +/-1-repeat-unit
stutter bands, background context, each secondary channel's up/downstream
window, and the signal's own cross-channel scalar amplitudes) and measures the
balanced-accuracy drop when each block is permuted, across all 10 seeds with
repeats per seed. This cuts the number of model evaluations from 306 to 17
per repeat, making a statistically defensible multi-seed design tractable
given TabPFN's ~120s/predict-call cost.

TabPFN (Original, no resampling) is used throughout, matching the strategy
already used for TabPFN's SHAP, prototype analysis, and per-class table
elsewhere in the paper (Section "Per-class performance"): Original reflects
the model's native, unrescaled posteriors, the more natural choice for
interpretability, rather than the post-hoc balance_probabilities correction
used for the Table 2 headline number.

Output:
  Mix_Results_PoI/multi_seed_aggregated/tabpfn_grouped_permutation_detail.csv
  Mix_Results_PoI/multi_seed_aggregated/tabpfn_grouped_permutation_summary.csv
  Mix_Results_PoI/figures/tabpfn_grouped_permutation_importance.png
"""
import os
import time
import warnings

_key_file = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'tabpfn.key')
if os.path.exists(_key_file):
    with open(_key_file) as _f:
        os.environ.setdefault('TABPFN_TOKEN', _f.read().strip())
os.environ['TABPFN_NO_BROWSER'] = '1'

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import balanced_accuracy_score
from tabpfn import TabPFNClassifier

warnings.filterwarnings('ignore')

SEEDS = [42, 123, 456, 789, 1011, 1213, 1415, 1617, 1819, 2021]
N_REPEATS = 2
TABPFN_MODEL = 'tabpfn-v3.5-20260909.safetensors'
DATA_FILE = 'Input_Data-Mix-train.csv'

RESULTS_DIR = os.path.join('Mix_Results_PoI', 'multi_seed_aggregated')
FIG_DIR = os.path.join('Mix_Results_PoI', 'figures')
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)


def build_groups(columns):
    cols = set(columns)
    groups = {}

    up_shoulder = [f'UpStream_{i}' for i in range(95, 101)]
    up_back_stutter = [f'UpStream_{i}' for i in range(54, 63)]
    up_named = set(up_shoulder) | set(up_back_stutter)
    up_background = [c for c in columns if c.startswith('UpStream_') and c not in up_named]

    down_shoulder = [f'DownStream_{i}' for i in range(1, 7)]
    down_forward_stutter = [f'DownStream_{i}' for i in range(39, 48)]
    down_named = set(down_shoulder) | set(down_forward_stutter)
    down_background = [c for c in columns if c.startswith('DownStream_') and c not in down_named]

    groups['UpStream_peak_shoulder'] = up_shoulder
    groups['UpStream_back_stutter'] = up_back_stutter
    groups['UpStream_background'] = up_background
    groups['DownStream_peak_shoulder'] = down_shoulder
    groups['DownStream_forward_stutter'] = down_forward_stutter
    groups['DownStream_background'] = down_background

    for c in ['C1', 'C2', 'C3', 'C4', 'C5']:
        groups[f'{c}_UpStream'] = [f'{c}_UpStream_{i}' for i in range(1, 11)]
        groups[f'{c}_DownStream'] = [f'{c}_DownStream_{i}' for i in range(1, 11)]

    groups['SoI_scalar_amplitude'] = ['PoI', 'C1', 'C2', 'C3', 'C4', 'C5']

    # Sanity check: every group's columns must exist and the union must equal all columns exactly once
    seen = []
    for g, gcols in groups.items():
        for c in gcols:
            assert c in cols, f"{c} missing from data columns (group {g})"
        seen.extend(gcols)
    assert sorted(seen) == sorted(columns), (
        f"Group coverage mismatch: {len(seen)} grouped vs {len(columns)} total columns"
    )
    assert len(seen) == len(set(seen)), "A column was assigned to more than one group"

    return groups


def load_split(seed):
    df = pd.read_csv(DATA_FILE)
    X = df.drop(columns=['sample', 'Classification'])
    y = df['Classification']
    le = LabelEncoder()
    y_enc = le.fit_transform(y)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_enc, test_size=0.2, stratify=y_enc, random_state=seed
    )
    return X_train, X_test, y_train, y_test


def run_seed(seed, groups):
    X_train, X_test, y_train, y_test = load_split(seed)
    scaler = StandardScaler()
    X_train_s = pd.DataFrame(scaler.fit_transform(X_train), columns=X_train.columns, index=X_train.index)
    X_test_s = pd.DataFrame(scaler.transform(X_test), columns=X_test.columns, index=X_test.index)

    clf = TabPFNClassifier(model_path=TABPFN_MODEL, random_state=seed)
    clf.fit(X_train_s, y_train)

    t0 = time.time()
    baseline_preds = clf.predict(X_test_s)
    baseline_ba = balanced_accuracy_score(y_test, baseline_preds)
    print(f"  [seed {seed}] baseline BA={baseline_ba:.4f}  ({time.time()-t0:.0f}s)")

    rows = []
    for gname, gcols in groups.items():
        for rep in range(N_REPEATS):
            rng = np.random.RandomState(seed * 100 + rep)
            X_perm = X_test_s.copy()
            perm_idx = rng.permutation(len(X_perm))
            X_perm.loc[:, gcols] = X_perm[gcols].values[perm_idx]

            t0 = time.time()
            perm_preds = clf.predict(X_perm)
            elapsed = time.time() - t0
            perm_ba = balanced_accuracy_score(y_test, perm_preds)
            drop = baseline_ba - perm_ba
            rows.append({
                'seed': seed, 'group': gname, 'repeat': rep,
                'baseline_ba': baseline_ba, 'permuted_ba': perm_ba, 'ba_drop': drop,
            })
            print(f"    seed={seed} group={gname:28s} rep={rep} drop={drop:+.4f} ({elapsed:.0f}s)")

    return rows


def main():
    X_train0, _, _, _ = load_split(SEEDS[0])
    groups = build_groups(X_train0.columns.tolist())
    print(f"Built {len(groups)} feature groups covering {sum(len(v) for v in groups.values())} features:")
    for g, cols in groups.items():
        print(f"  {g:28s} ({len(cols)} features)")

    est_calls = len(SEEDS) * (1 + len(groups) * N_REPEATS)
    print(f"\nEstimated predict() calls: {est_calls}  (~{est_calls*125/3600:.1f}h at ~125s/call)\n")

    all_rows = []
    for seed in SEEDS:
        all_rows.extend(run_seed(seed, groups))

    detail = pd.DataFrame(all_rows)
    detail_path = os.path.join(RESULTS_DIR, 'tabpfn_grouped_permutation_detail.csv')
    detail.to_csv(detail_path, index=False)
    print(f"\nSaved: {detail_path}")

    summary = (detail.groupby('group')['ba_drop']
               .agg(['mean', 'std', 'count'])
               .rename(columns={'mean': 'mean_drop', 'std': 'std_drop'})
               .sort_values('mean_drop', ascending=False)
               .reset_index())
    summary_path = os.path.join(RESULTS_DIR, 'tabpfn_grouped_permutation_summary.csv')
    summary.to_csv(summary_path, index=False)
    print(f"Saved: {summary_path}\n")
    print(summary.to_string(index=False))

    fig, ax = plt.subplots(figsize=(11, 8))
    order = summary.sort_values('mean_drop')
    ax.barh(order['group'], order['mean_drop'], xerr=order['std_drop'],
            color='steelblue', edgecolor='k', alpha=0.85)
    ax.axvline(0, color='k', linewidth=0.8, linestyle='--')
    ax.set_xlabel('Mean balanced-accuracy drop when group is permuted\n(10 seeds x 2 repeats, mean +/- SD)', fontsize=14)
    ax.set_title('TabPFN (Original) grouped permutation importance', fontsize=15)
    ax.tick_params(axis='y', labelsize=14)
    ax.tick_params(axis='x', labelsize=12)
    plt.tight_layout()
    fig_path = os.path.join(FIG_DIR, 'tabpfn_grouped_permutation_importance.png')
    plt.savefig(fig_path, dpi=200, bbox_inches='tight')
    plt.close()
    print(f"\nSaved: {fig_path}")


if __name__ == '__main__':
    main()
