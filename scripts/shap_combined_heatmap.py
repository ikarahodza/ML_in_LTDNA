"""
Compact cross-model SHAP feature-importance heatmap (Mix dataset, PoI, 306 features).

Replaces the four separate top-20 bar-chart panels (one per model) with a single
figure: rows are the union of each model's top-8 features by mean |SHAP|, columns
are the four best-performing models, and cell color/annotation show each feature's
actual importance rank within that model (out of ~306 features). This makes
cross-model agreement/disagreement in feature importance directly readable in one
place, which the four-panel bar chart required manually cross-referencing feature
names to see.
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SHAP_DIR = os.path.join(PROJECT_ROOT, 'Mix_Results_PoI', 'shap_explainability')
OUT_PATH = os.path.join(PROJECT_ROOT, 'paper', 'figs', 'shap_heatmap_combined.png')

TOP_N_PER_MODEL = 8
RANK_CAP = 60  # ranks worse than this are shown as a single "low importance" shade

MODELS = [
    ('TabPFN (Original)', 'model_tabpfn_original_v35', 'shap_importance_model_tabpfn_original_v35.csv'),
    ('ExtraTrees (SMOTE)', 'extratrees_model_extratrees_smote', 'shap_importance_extratrees_model_extratrees_smote.csv'),
    ('LightGBM (SMOTE)', 'lgbm_model_lgbm_smote', 'shap_importance_lgbm_model_lgbm_smote.csv'),
    ('Random Forest (SMOTE)', 'model_randomforest_smote', 'shap_importance_model_randomforest_smote.csv'),
]


def main():
    series = {}
    for label, subdir, fname in MODELS:
        path = os.path.join(SHAP_DIR, subdir, fname)
        s = pd.read_csv(path).set_index('feature')['mean_abs_shap']
        series[label] = s

    ranks = {label: s.rank(ascending=False, method='min').astype(int) for label, s in series.items()}

    top_features = set()
    for label, s in series.items():
        top_features |= set(s.sort_values(ascending=False).head(TOP_N_PER_MODEL).index)

    model_labels = [m[0] for m in MODELS]
    rank_df = pd.DataFrame({label: ranks[label].reindex(top_features) for label in model_labels})

    # order rows by mean rank across models (most broadly important features first)
    rank_df = rank_df.loc[rank_df.mean(axis=1).sort_values().index]

    display_df = rank_df.clip(upper=RANK_CAP)

    fig, ax = plt.subplots(figsize=(5.0, 0.28 * len(rank_df) + 1.0))

    n_bins = 8
    cmap = plt.get_cmap('Blues_r', n_bins)
    bounds = np.linspace(1, RANK_CAP, n_bins + 1)
    norm = BoundaryNorm(bounds, n_bins)

    im = ax.imshow(display_df.values, aspect='auto', cmap=cmap, norm=norm)

    ax.set_xticks(range(len(model_labels)))
    ax.set_xticklabels(model_labels, rotation=20, ha='right', fontsize=8)
    ax.set_yticks(range(len(rank_df)))
    ax.set_yticklabels(rank_df.index, fontsize=7.5)

    for i in range(rank_df.shape[0]):
        for j in range(rank_df.shape[1]):
            true_rank = rank_df.values[i, j]
            label = f'>{RANK_CAP}' if true_rank > RANK_CAP else str(true_rank)
            shade = display_df.values[i, j]
            text_color = 'white' if shade <= (1 + RANK_CAP) / 2.2 else 'black'
            ax.text(j, i, label, ha='center', va='center', fontsize=7, color=text_color)

    ax.set_xticks(np.arange(-0.5, len(model_labels), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(rank_df), 1), minor=True)
    ax.grid(which='minor', color='white', linewidth=1.5)
    ax.tick_params(which='minor', bottom=False, left=False)
    for spine in ax.spines.values():
        spine.set_visible(False)

    cbar = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.03, ticks=[1, RANK_CAP])
    cbar.ax.set_yticklabels(['rank 1\n(most important)', f'rank {RANK_CAP}+'])
    cbar.ax.tick_params(labelsize=7)

    ax.set_title('Per-model SHAP importance rank (out of 306 features)', fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT_PATH, dpi=300, bbox_inches='tight')
    print(f'Saved: {OUT_PATH}')
    print(f'{len(rank_df)} features (union of top-{TOP_N_PER_MODEL} per model)')


if __name__ == '__main__':
    main()
