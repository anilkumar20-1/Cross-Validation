"""
Validation script: K-Fold cross-validation for Bank_Churn.csv

Usage examples (PowerShell):
python validation.py --csv "cross_validation/Bank_Churn.csv" --k 5 --model logistic --save-results "validation_results.csv" --save-model "validation_model.joblib"

This script:
- Loads a CSV dataset
- Detects numeric and categorical columns
- Builds a preprocessing pipeline (StandardScaler for numeric, OneHot for categorical)
- Runs StratifiedKFold cross-validation with a selected classifier
- Computes accuracy, precision, recall, f1, and ROC AUC per fold and aggregated
- Saves the per-fold and summary results to CSV and optionally saves a final model trained on full data
"""

import argparse
import os
from typing import Optional, Tuple

import pandas as pd
import numpy as np

from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

try:
    import joblib
    JOBLIB_AVAILABLE = True
except Exception:
    JOBLIB_AVAILABLE = False


def load_data(csv_path: str) -> pd.DataFrame:
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"CSV not found: {csv_path}")
    df = pd.read_csv(csv_path)
    print(f"Loaded {csv_path} with shape {df.shape}")
    return df


def prepare_features(df: pd.DataFrame, target_col: str) -> Tuple[pd.DataFrame, pd.Series, list, list]:
    # Drop rows where target is missing
    df = df.copy()
    if target_col not in df.columns:
        # Try to auto-detect common target column names
        candidates = [c for c in ['Churn', 'Exited', 'churn', 'exited', 'target', 'y'] if c in df.columns]
        if candidates:
            target_col = candidates[0]
            print(f"Warning: target not found. Auto-using detected target column: '{target_col}'")
        else:
            raise ValueError(f"Target column '{target_col}' not found in dataset columns: {list(df.columns)}")
    df = df.dropna(subset=[target_col])

    y = df[target_col]
    X = df.drop(columns=[target_col])

    # Identify numeric and categorical columns
    numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = X.select_dtypes(exclude=[np.number]).columns.tolist()

    print(f"Detected {len(numeric_cols)} numeric cols and {len(categorical_cols)} categorical cols")
    return X, y, numeric_cols, categorical_cols


def build_pipeline(numeric_cols: list, categorical_cols: list, model_name: str = 'logistic', random_state: int = 42):
    transformers = []
    if numeric_cols:
        transformers.append(('num', StandardScaler(), numeric_cols))
    if categorical_cols:
        # scikit-learn changed OneHotEncoder parameter name in newer versions
        try:
            ohe = OneHotEncoder(handle_unknown='ignore', sparse=False)
        except TypeError:
            ohe = OneHotEncoder(handle_unknown='ignore', sparse_output=False)
        transformers.append(('cat', ohe, categorical_cols))

    preprocessor = ColumnTransformer(transformers=transformers, remainder='drop')

    if model_name == 'logistic':
        clf = LogisticRegression(max_iter=1000, random_state=random_state)
    elif model_name == 'rf' or model_name == 'randomforest':
        clf = RandomForestClassifier(n_estimators=100, random_state=random_state)
    else:
        raise ValueError('Unsupported model. Choose logistic or rf')

    pipe = Pipeline(steps=[('pre', preprocessor), ('clf', clf)])
    return pipe


def evaluate_cv(pipe, X: pd.DataFrame, y: pd.Series, k: int = 5, random_state: int = 42, pos_label=None):
    skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=random_state)
    results = []

    for fold, (train_idx, test_idx) in enumerate(skf.split(X, y), start=1):
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)

        # Try predict_proba for ROC AUC if available; otherwise skip
        y_score = None
        try:
            y_score = pipe.predict_proba(X_test)[:, 1]
        except Exception:
            try:
                # If decision_function exists
                y_score = pipe.decision_function(X_test)
            except Exception:
                y_score = None

        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        auc = roc_auc_score(y_test, y_score) if y_score is not None else np.nan

        results.append({
            'fold': fold,
            'accuracy': acc,
            'precision': prec,
            'recall': rec,
            'f1': f1,
            'roc_auc': auc,
        })
        print(f"Fold {fold}: acc={acc:.4f}, prec={prec:.4f}, rec={rec:.4f}, f1={f1:.4f}, auc={auc if not np.isnan(auc) else 'n/a'}")

    df_res = pd.DataFrame(results)
    summary = df_res.agg({'accuracy': ['mean', 'std'], 'precision': ['mean', 'std'], 'recall': ['mean', 'std'], 'f1': ['mean', 'std'], 'roc_auc': ['mean', 'std']})
    return df_res, summary


def train_final_and_save(pipe, X: pd.DataFrame, y: pd.Series, save_path: Optional[str] = None):
    pipe.fit(X, y)
    if save_path:
        if not JOBLIB_AVAILABLE:
            print('joblib not available; skipping model save.')
        else:
            os.makedirs(os.path.dirname(save_path) or '.', exist_ok=True)
            joblib.dump(pipe, save_path)
            print(f"Saved final model to {save_path}")


def _parse_args():
    p = argparse.ArgumentParser(description='K-Fold cross-validation for Bank_Churn.csv')
    p.add_argument('--csv', type=str, default='cross_validation/Bank_Churn.csv', help='Path to Bank_Churn.csv')
    p.add_argument('--target', type=str, default='Churn', help='Target column name')
    p.add_argument('--k', type=int, default=5, help='Number of folds')
    p.add_argument('--model', type=str, default='logistic', choices=['logistic', 'rf'], help='Model: logistic or rf')
    p.add_argument('--seed', type=int, default=42, help='Random seed')
    p.add_argument('--save-results', type=str, default='validation_results.csv', help='Path to save per-fold results CSV')
    p.add_argument('--save-summary', type=str, default='validation_summary.csv', help='Path to save summary results CSV')
    p.add_argument('--save-model', type=str, default=None, help='Path to save final trained model (joblib)')
    return p.parse_args()


if __name__ == '__main__':
    args = _parse_args()

    df = load_data(args.csv)

    # Basic cleaning: drop fully-empty columns
    df = df.dropna(axis=1, how='all')

    X, y, numeric_cols, categorical_cols = prepare_features(df, target_col=args.target)

    pipe = build_pipeline(numeric_cols, categorical_cols, model_name=args.model, random_state=args.seed)

    # Run CV
    per_fold, summary = evaluate_cv(pipe, X, y, k=args.k, random_state=args.seed)

    # Save results
    os.makedirs(os.path.dirname(args.save_results) or '.', exist_ok=True)
    per_fold.to_csv(args.save_results, index=False)
    print(f"Saved per-fold results to: {args.save_results}")

    os.makedirs(os.path.dirname(args.save_summary) or '.', exist_ok=True)
    summary.to_csv(args.save_summary)
    print(f"Saved summary to: {args.save_summary}")

    # Train final model on full data and save if requested
    if args.save_model:
        train_final_and_save(pipe, X, y, save_path=args.save_model)

    print('\nDone.')
