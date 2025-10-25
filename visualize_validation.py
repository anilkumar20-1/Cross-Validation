"""
visualize_validation.py

Reads the CV results produced by validation.py and the saved final model (if present).
Produces and saves:
 - per-fold metrics barplot (accuracy/precision/recall/f1/auc)
 - metrics boxplot across folds
 - feature coefficient plot for logistic regression (top +/- 10) if model is logistic

Usage:
python visualize_validation.py --results validation_results.csv --summary validation_summary.csv --model validation_model.joblib --out-dir visualizations
"""
import os
import argparse
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

try:
    import joblib
    JOBLIB_AVAILABLE = True
except Exception:
    JOBLIB_AVAILABLE = False


def _parse_args():
    p = argparse.ArgumentParser(description='Visualization for validation results')
    p.add_argument('--results', type=str, default='validation_results.csv', help='Per-fold results CSV')
    p.add_argument('--summary', type=str, default='validation_summary.csv', help='Summary CSV')
    p.add_argument('--model', type=str, default='validation_model.joblib', help='Saved final model (optional)')
    p.add_argument('--out-dir', type=str, default='cross_validation', help='Directory to save images')
    return p.parse_args()


def plot_per_fold_metrics(df_results: pd.DataFrame, out_dir: str):
    os.makedirs(out_dir, exist_ok=True)
    metrics = ['accuracy', 'precision', 'recall', 'f1', 'roc_auc']
    # Bar plot per fold
    df_melt = df_results.melt(id_vars=['fold'], value_vars=metrics, var_name='metric', value_name='value')
    plt.figure(figsize=(10, 6))
    sns.barplot(data=df_melt, x='fold', y='value', hue='metric')
    plt.ylim(0, 1)
    plt.title('Per-fold metrics')
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()
    out_path = os.path.join(out_dir, 'per_fold_metrics.png')
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"Saved: {out_path}")

    # Boxplot across folds for each metric
    plt.figure(figsize=(8, 6))
    sns.boxplot(data=df_melt, x='metric', y='value')
    plt.ylim(0, 1)
    plt.title('Metrics distribution across folds')
    plt.tight_layout()
    out_path = os.path.join(out_dir, 'metrics_boxplot.png')
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"Saved: {out_path}")


def plot_feature_coefficients(model_path: str, out_dir: str, top_n: int = 10):
    if not JOBLIB_AVAILABLE:
        print('joblib not available, skipping feature coefficient plot')
        return
    if not os.path.exists(model_path):
        print('Model file not found, skipping feature coefficient plot')
        return
    pipe = joblib.load(model_path)
    # Expect pipeline with ColumnTransformer preprocessor and estimator named 'clf'
    try:
        clf = pipe.named_steps['clf']
        pre = pipe.named_steps['pre']
    except Exception:
        print('Unexpected pipeline structure; cannot extract coefficients reliably')
        return

    # Only proceed for linear models with coef_
    if not hasattr(clf, 'coef_'):
        print('Model has no coef_ attribute (not a linear model); skipping coefficients plot')
        return

    # Get feature names from preprocessor if possible
    try:
        # ColumnTransformer exposes get_feature_names_out in newer sklearn
        feature_names = pre.get_feature_names_out()
    except Exception:
        # Fallback: try to construct names from transformers
        try:
            feature_names = pre.get_feature_names()
        except Exception:
            feature_names = None

    coefs = clf.coef_.ravel()
    if feature_names is not None and len(feature_names) == len(coefs):
        feats = pd.Series(coefs, index=feature_names)
    else:
        # Use numeric indices if feature names not available
        feats = pd.Series(coefs, index=[f'feat_{i}' for i in range(len(coefs))])

    feats_sorted = feats.sort_values()
    top_neg = feats_sorted.head(top_n)
    top_pos = feats_sorted.tail(top_n)
    selected = pd.concat([top_neg, top_pos])

    plt.figure(figsize=(8, max(4, 0.3 * len(selected))))
    selected.plot(kind='barh', color=['#1f77b4' if v < 0 else '#d62728' for v in selected.values])
    plt.title('Top negative and positive coefficients (logistic)')
    plt.tight_layout()
    out_path = os.path.join(out_dir, 'feature_coefficients.png')
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"Saved: {out_path}")


if __name__ == '__main__':
    args = _parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    if not os.path.exists(args.results):
        print(f"Results CSV not found: {args.results}")
    else:
        df_results = pd.read_csv(args.results)
        plot_per_fold_metrics(df_results, args.out_dir)

    # Try plotting coefficients from saved model
    plot_feature_coefficients(args.model, args.out_dir)

    print('All visualizations generated (where possible).')
