import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend to avoid tkinter threading issues
import matplotlib.pyplot as plt
import seaborn as sns
import os
import argparse
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, balanced_accuracy_score, f1_score, log_loss, recall_score, mean_squared_error, mean_absolute_error, precision_recall_fscore_support
from sklearn.ensemble import ExtraTreesClassifier
from imblearn.over_sampling import SMOTE, RandomOverSampler
from imblearn.under_sampling import RandomUnderSampler
import joblib
import sys
import helper_functions as hf

# Get the project root directory (parent of scripts/)
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)

MODEL_NAME = 'extratrees'

# Parse command line arguments
parser = argparse.ArgumentParser(description='Train ExtraTrees model')
parser.add_argument('dataset', nargs='?', default='single', choices=['mix', 'single'],
                    help='Dataset type: mix or single (default: single)')
parser.add_argument('--seed', type=int, default=42,
                    help='Random seed for reproducibility (default: 42)')
args = parser.parse_args()

dataset_type = args.dataset.lower()
RANDOM_SEED = args.seed

# Set paths based on dataset type and seed
RESULTS_FOLDER = f"{dataset_type.capitalize()}_Results_PoI"
if RANDOM_SEED != 42:
    # Store in seed-specific subfolder
    SEED_FOLDER = f"seed_{RANDOM_SEED}"
    DATA_DIR = os.path.join(PROJECT_ROOT, RESULTS_FOLDER, SEED_FOLDER, 'data')
    FIG_DIR = os.path.join(PROJECT_ROOT, RESULTS_FOLDER, SEED_FOLDER, 'figures')
    MODEL_DIR = os.path.join(PROJECT_ROOT, RESULTS_FOLDER, SEED_FOLDER, 'models')
    REPORTS_DIR = os.path.join(PROJECT_ROOT, RESULTS_FOLDER, SEED_FOLDER, 'reports')
else:
    # Use default folders for seed 42
    DATA_DIR = os.path.join(PROJECT_ROOT, RESULTS_FOLDER, 'data')
    FIG_DIR = os.path.join(PROJECT_ROOT, RESULTS_FOLDER, 'figures')
    MODEL_DIR = os.path.join(PROJECT_ROOT, RESULTS_FOLDER, 'models')
    REPORTS_DIR = os.path.join(PROJECT_ROOT, RESULTS_FOLDER, 'reports')

DATA_FILE = os.path.join(PROJECT_ROOT, f'Input_Data-{dataset_type.capitalize()}-train.csv')

print(f"\n{'='*60}")
print(f"Running ExtraTrees with {dataset_type.upper()} dataset")
print(f"Random Seed: {RANDOM_SEED}")
print(f"Results folder: {RESULTS_FOLDER}")
print(f"Data file: {os.path.basename(DATA_FILE)}")
print(f"{'='*60}\n")

df_m = pd.read_csv(DATA_FILE)
original_data = df_m.copy()

X = df_m.drop(['sample', 'Classification'], axis=1)
y_raw = df_m['Classification']

le = LabelEncoder()
y = le.fit_transform(y_raw)

indices = np.arange(len(df_m))
X_train, X_test, y_train, y_test, train_idx, test_idx = train_test_split(
    X, y, indices,
    test_size=0.2,
    stratify=y,
    random_state=RANDOM_SEED
)

# Use shared helpers from `helper_functions.py` as `hf`

def train_eval_plot(X_tr, y_tr, title, strategy_name, n_estimators=100, class_weight=None):
    """
    Train and evaluate ExtraTrees model
    n_estimators is reduced for resampling strategies to avoid memory issues
    """
    model = ExtraTreesClassifier(
        n_estimators=n_estimators,
        max_depth=None,
        class_weight=class_weight,
        random_state=RANDOM_SEED,
        n_jobs=-1
    )
    print(f"Training ExtraTrees with {n_estimators} estimators...")
    model.fit(X_tr, y_tr)
    y_pred = model.predict(X_test)
    try:
        y_pred_proba = model.predict_proba(X_test)
    except Exception:
        y_pred_proba = None
    
    #  Metrics 
    acc = accuracy_score(y_test, y_pred)
    print(f"\n===== {title} =====")
    print(f"Accuracy: {acc:.4f}")
    print(classification_report(y_test, y_pred, target_names=le.classes_))
    
    #  Confusion Matrix 
    cm_path = os.path.join(FIG_DIR, f"confusion_matrix_{strategy_name}.png")
    cm_path = hf.plot_confusion_matrix(confusion_matrix(y_test, y_pred), le.classes_, save_path=cm_path)
    
    #  Feature Importance 
    fi_path = os.path.join(FIG_DIR, f"feature_importance_{strategy_name}.png")
    try:
        fi_path, fi_csv = hf.plot_feature_importance(model, X.columns.values, save_path=fi_path)
    except Exception:
        fi_path = hf.plot_feature_importance(model, X.columns.values, save_path=fi_path)
    
    #  Save Predictions 
    pred_path = os.path.join(DATA_DIR, f"predictions_{strategy_name}.csv")
    pred_path = hf.save_predictions(original_data, y_test, y_pred, y_pred_proba, test_idx, le.classes_, save_path=pred_path)
    
    #  Analyze Errors 
    error_path = os.path.join(DATA_DIR, f"error_analysis_{strategy_name}.csv")
    error_path = hf.analyze_errors(original_data, y_test, y_pred, y_pred_proba, test_idx, le.classes_, save_path=error_path)

    #  ROC and Precision-Recall curves (if probabilities available)
    if y_pred_proba is not None:
        roc_path = os.path.join(FIG_DIR, f'roc_curves_{strategy_name}.png')
        roc_path = hf.plot_roc_curves(y_test, y_pred_proba, le.classes_, save_path=roc_path)
        pr_path = os.path.join(FIG_DIR, f'pr_curves_{strategy_name}.png')
        pr_path = hf.plot_precision_recall_curves(y_test, y_pred_proba, le.classes_, save_path=pr_path)
    else:
        roc_path = None
        pr_path = None
    
    #  Save Model 
    model_path = os.path.join(MODEL_DIR, f"extratrees_model_{strategy_name}.pkl")
    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump(model, model_path)
    print(f"Model saved to: {model_path}")

    assets = {
        'confusion_matrix': cm_path,
        'feature_importance': fi_path,
        'predictions': pred_path,
        'error_analysis': error_path,
        'roc_curves': roc_path,
        'pr_curves': pr_path,
        'model': model_path
    }

    return model, assets

strategies = {
    "Original": (X_train, y_train, 100, None),  # Full model for original data
    "SMOTE": (SMOTE(random_state=RANDOM_SEED).fit_resample(X_train, y_train) + (50, None)),  # Reduced for memory
    "RandomOverSampler": (RandomOverSampler(random_state=RANDOM_SEED).fit_resample(X_train, y_train) + (50, None)),  # Reduced for memory
    "RandomUnderSampler": (RandomUnderSampler(random_state=RANDOM_SEED).fit_resample(X_train, y_train) + (100, None)),
    "ClassWeights": (X_train, y_train, 100, 'balanced'),
}

models = {}
assets = {}
for name, strategy_data in strategies.items():
    X_tr, y_tr, n_estimators, class_weight = strategy_data
    safe_name = f"{MODEL_NAME}_{name.replace(' ', '_').lower()}"
    print(f"\n==== Running strategy: {name} (n_estimators={n_estimators}) ====")
    model, asset = train_eval_plot(X_tr, y_tr, title=name, strategy_name=safe_name, n_estimators=n_estimators, class_weight=class_weight)
    models[name] = model
    assets[name] = asset

def generate_html_report(results, class_names, output_path=None, assets=None):
    hf.generate_model_html_report(MODEL_NAME, results, class_names, output_path=output_path, dataset=DATA_FILE, fig_dir=FIG_DIR, reports_dir=REPORTS_DIR, assets=assets)

results = {}
for name, model in models.items():
    y_pred = model.predict(X_test)
    y_pred_proba = None
    try:
        y_pred_proba = model.predict_proba(X_test)
    except Exception:
        y_pred_proba = None
    
    # Calculate per-class metrics
    precision, recall, f1, support = precision_recall_fscore_support(y_test, y_pred, average=None, zero_division=0)
    
    results[name] = {
        'accuracy': accuracy_score(y_test, y_pred),
        'balanced_accuracy': balanced_accuracy_score(y_test, y_pred),
        'f1_macro': f1_score(y_test, y_pred, average='macro'),
        'mse': mean_squared_error(y_test, y_pred),
        'mae': mean_absolute_error(y_test, y_pred),
        'log_loss': (log_loss(y_test, y_pred_proba) if y_pred_proba is not None else None),
        'per_class_precision': precision.tolist(),
        'per_class_recall': recall.tolist(),
        'per_class_f1': f1.tolist(),
        'per_class_support': support.tolist(),
        'y_pred': y_pred,
        'y_pred_proba': y_pred_proba,
        'confusion_matrix': confusion_matrix(y_test, y_pred)
    }
    
    # Add enhanced loss metrics
    if y_pred_proba is not None:
        try:
            results[name]['focal_loss'] = hf.focal_loss(y_test, y_pred_proba, gamma=2.0)
            results[name]['weighted_log_loss'] = hf.class_weighted_log_loss(y_test, y_pred_proba)
        except Exception:
            results[name]['focal_loss'] = results[name]['log_loss']
            results[name]['weighted_log_loss'] = results[name]['log_loss']
    
    # Add binary classification metrics if applicable
    binary_metrics = hf.compute_binary_classification_metrics(y_test, y_pred)
    results[name].update(binary_metrics)

class_names = le.classes_.tolist()
generate_html_report(results, class_names, assets=assets)
# Append to combined results JSON and regenerate combined HTML
try:
    json_path = os.path.join(REPORTS_DIR, 'combined_results.json')
    output_path = os.path.join(REPORTS_DIR, 'combined_report_all_models.html')
    hf.append_model_results_to_json(MODEL_NAME, results, class_names, json_path=json_path, assets=assets)
    hf.generate_combined_html(json_path=json_path, output_path=output_path)
except Exception as e:
    print(f"Warning: failed to append/generate combined report: {e}")
