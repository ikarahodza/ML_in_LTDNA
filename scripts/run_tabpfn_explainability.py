"""
Run TabPFN explainability analyses for one dataset (and, optionally, one seed).

Steps for the default seed (42, or any run with no --seed given):
  1. tabpfn_prototypes_and_permutation.py — prototypes + permutation importance
  2. tabpfn_explainability.py             — PDP / ICE plots
  3. shap_comprehensive_analysis.py       — full SHAP for all models incl. TabPFN-3.5
  4. generate_shap_consensus_figure.py    — cross-model SHAP heatmap (needs step 3 first)

Steps 3-4 compare TabPFN against the classical models (RF, SVM, ...) and are a
one-time, single-seed comparison — they are NOT re-run per seed. For any other
--seed, step 3 is replaced by compute_tabpfn_shap.py (TabPFN-only SHAP for that
seed's models) and step 4 is skipped, since there's no per-seed classical-model
SHAP to build a cross-model consensus from.

Note: this previously also listed tabpfn_lime_explanations.py and
tabpfn_iml_analysis.py as steps 3-4, but neither script exists in this repo —
they were removed here rather than silently failing on every run.

Usage:
    python scripts/run_tabpfn_explainability.py
    python scripts/run_tabpfn_explainability.py mix              # explicit dataset
    python scripts/run_tabpfn_explainability.py single --seed 123
"""
import subprocess
import sys
import os

_args = [a for a in sys.argv[1:] if not a.startswith('-')]
DATASET = _args[0] if _args else 'mix'
SEED = 42
if '--seed' in sys.argv:
    SEED = int(sys.argv[sys.argv.index('--seed') + 1])
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(SCRIPT_DIR)

env = os.environ.copy()
env['PYTHONIOENCODING'] = 'utf-8'

seed_args = ['--seed', str(SEED)]

if SEED == 42:
    steps = [
        (
            "1/4  Prototypes & permutation importance",
            [sys.executable, os.path.join(SCRIPT_DIR, 'tabpfn_prototypes_and_permutation.py'), DATASET],
        ),
        (
            "2/4  PDP / ICE plots (TabPFN explainability)",
            [sys.executable, os.path.join(SCRIPT_DIR, 'tabpfn_explainability.py'), DATASET],
        ),
        (
            "3/4  SHAP for all models (incl. TabPFN-3.5)",
            [sys.executable, os.path.join(SCRIPT_DIR, 'shap_comprehensive_analysis.py'), DATASET],
        ),
        (
            "4/4  Cross-model SHAP consensus heatmap",
            [sys.executable, os.path.join(SCRIPT_DIR, 'generate_shap_consensus_figure.py')],
        ),
    ]
else:
    # SHAP runs first here (unlike the seed-42 ordering above) so that
    # tabpfn_prototypes_and_permutation.py's permutation-importance step can
    # find this seed's SHAP ranking on the first pass instead of skipping it.
    steps = [
        (
            f"1/3  TabPFN-only SHAP (seed {SEED})",
            [sys.executable, os.path.join(SCRIPT_DIR, 'compute_tabpfn_shap.py'), DATASET] + seed_args,
        ),
        (
            f"2/3  Prototypes & permutation importance (seed {SEED})",
            [sys.executable, os.path.join(SCRIPT_DIR, 'tabpfn_prototypes_and_permutation.py'), DATASET] + seed_args,
        ),
        (
            f"3/3  PDP / ICE plots (seed {SEED})",
            [sys.executable, os.path.join(SCRIPT_DIR, 'tabpfn_explainability.py'), DATASET] + seed_args,
        ),
    ]

print(f"\nTabPFN Explainability Runner — dataset: {DATASET.upper()}  seed: {SEED}")
print("=" * 60)

failed = []
for label, cmd in steps:
    print(f"\n{'='*60}")
    print(f"  {label}")
    print(f"{'='*60}")
    result = subprocess.run(cmd, cwd=ROOT, env=env)
    if result.returncode != 0:
        print(f"  WARNING: step failed (exit {result.returncode}) — continuing.")
        failed.append(label)

print(f"\n{'='*60}")
print("All steps complete.")
if failed:
    print(f"\nFailed steps ({len(failed)}):")
    for f in failed:
        print(f"  - {f}")
else:
    print("All steps succeeded.")
