"""
Train TabPFN, explain it, then delete its .pkl models — one seed at a time.

Why this exists: training all 10 seeds x 2 datasets up front and keeping every
resulting .pkl (5 strategies each) requires ~83GB, which doesn't fit on a
100GB disk alongside the OS, Python environment, and swapfile — this is what
caused the "OSError: [Errno 28] No space left on device" failures during
joblib.dump(). None of the TabPFN explainability scripts
(tabpfn_prototypes_and_permutation.py, tabpfn_explainability.py,
compute_tabpfn_shap.py) need more than one seed's models on disk at a time, so
this script trains a seed, explains it immediately, deletes its .pkl files,
and only then moves to the next seed — peak disk usage stays at ~5 models
instead of ~100.

Usage:
    python scripts/run_tabpfn_train_explain_cycle.py
    python scripts/run_tabpfn_train_explain_cycle.py --datasets mix
    python scripts/run_tabpfn_train_explain_cycle.py --seeds 42 123 456
    python scripts/run_tabpfn_train_explain_cycle.py --skip-explain   # train + delete only
    python scripts/run_tabpfn_train_explain_cycle.py --keep-models   # don't delete (debugging)
"""
import argparse
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parent
SEEDS = [42, 123, 456, 789, 1011, 1213, 1415, 1617, 1819, 2021]
DATASETS = ['mix', 'single']
MIN_FREE_GB = 5  # abort before starting a run if free disk drops below this

LOG_DIR = ROOT / 'logs' / 'train_explain_cycle'
LOG_DIR.mkdir(parents=True, exist_ok=True)


def free_gb(path):
    return shutil.disk_usage(path).free / (1024 ** 3)


def run_step(label, cmd, log_path):
    """Run a subprocess, writing its full (untruncated) output to log_path and
    printing it to the console too — no 200-char truncation like the old
    run_tabpfn_all_seeds.py wrapper, which is what hid the real ENOSPC error
    behind an unrelated sklearn FutureWarning for days."""
    print(f"\n{'-'*60}\n  {label}\n{'-'*60}")
    t0 = time.perf_counter()
    result = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    elapsed = time.perf_counter() - t0

    with open(log_path, 'w', encoding='utf-8') as f:
        f.write(f"CMD: {' '.join(cmd)}\n")
        f.write(f"EXIT CODE: {result.returncode}\n")
        f.write(f"DURATION: {elapsed:.1f}s\n\n")
        f.write("--- STDOUT ---\n")
        f.write(result.stdout)
        f.write("\n--- STDERR ---\n")
        f.write(result.stderr)

    if result.returncode == 0:
        print(f"  OK  ({elapsed:.1f}s) — log: {log_path}")
    else:
        print(f"  FAILED (exit {result.returncode}, {elapsed:.1f}s)")
        print("  --- stderr (full) ---")
        print(result.stderr)
        print(f"  Full output saved to: {log_path}")
    return result.returncode == 0


def models_dir_for(dataset, seed):
    folder = f"{dataset.capitalize()}_Results_PoI"
    if seed == 42:
        return ROOT / folder / 'models'
    return ROOT / folder / f'seed_{seed}_v35' / 'models'


def delete_seed_models(dataset, seed):
    mdir = models_dir_for(dataset, seed)
    pkls = list(mdir.glob('*tabpfn*.pkl')) if mdir.exists() else []
    for p in pkls:
        p.unlink()
    if pkls:
        print(f"  Deleted {len(pkls)} model file(s) from {mdir}")
    return len(pkls)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--datasets', nargs='+', default=DATASETS, choices=['mix', 'single'])
    parser.add_argument('--seeds', nargs='+', type=int, default=SEEDS)
    parser.add_argument('--skip-explain', action='store_true', help="Train and delete only; skip explainability")
    parser.add_argument('--keep-models', action='store_true', help="Don't delete .pkl files after explaining (debugging)")
    args = parser.parse_args()

    total_runs = len(args.datasets) * len(args.seeds)
    run_i = 0
    failures = []

    print(f"Train -> Explain -> Delete cycle")
    print(f"Datasets: {args.datasets}  Seeds: {args.seeds}")
    print(f"Total runs: {total_runs}")

    for dataset in args.datasets:
        for seed in args.seeds:
            run_i += 1
            print(f"\n{'='*60}")
            print(f"  [{run_i}/{total_runs}] dataset={dataset}  seed={seed}")
            print(f"{'='*60}")

            free = free_gb(ROOT)
            print(f"  Free disk: {free:.1f} GB")
            if free < MIN_FREE_GB:
                print(f"  ABORTING — free disk ({free:.1f} GB) is below the "
                      f"{MIN_FREE_GB} GB safety margin. Free up space and rerun; "
                      f"already-completed seeds are untouched.")
                sys.exit(1)

            stamp = datetime.now().strftime('%Y%m%d_%H%M%S')

            train_log = LOG_DIR / f'{stamp}_train_{dataset}_seed{seed}.log'
            train_ok = run_step(
                f"TRAIN  {dataset} seed={seed}",
                [sys.executable, str(SCRIPT_DIR / 'TabPFN.py'), dataset, '--seed', str(seed)],
                train_log,
            )
            if not train_ok:
                failures.append(f"train {dataset} seed={seed}")
                # Training may have partially succeeded (some strategies' .pkl
                # written before failing on a later one) — still try to explain
                # and clean up whatever got saved before moving on.

            if not args.skip_explain:
                explain_log = LOG_DIR / f'{stamp}_explain_{dataset}_seed{seed}.log'
                explain_ok = run_step(
                    f"EXPLAIN  {dataset} seed={seed}",
                    [sys.executable, str(SCRIPT_DIR / 'run_tabpfn_explainability.py'), dataset, '--seed', str(seed)],
                    explain_log,
                )
                if not explain_ok:
                    failures.append(f"explain {dataset} seed={seed}")

            if not args.keep_models:
                delete_seed_models(dataset, seed)

    print(f"\n{'='*60}")
    print(f"  DONE — {total_runs} (dataset, seed) runs")
    print(f"{'='*60}")
    if failures:
        print(f"\n{len(failures)} failure(s):")
        for f in failures:
            print(f"  - {f}")
        print(f"\nFull logs in: {LOG_DIR}")
        sys.exit(1)
    else:
        print("All runs succeeded.")


if __name__ == '__main__':
    main()
