"""Exploratory analysis and patient-grouped baseline for the 5,001-patient subset.
This is a research prototype, not a clinical decision system.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import GroupShuffleSplit
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (classification_report, confusion_matrix, roc_auc_score,
                             average_precision_score, precision_score, recall_score,
                             f1_score, accuracy_score)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data' / 'Sepsis_5001_Preprocessed.csv'
OUT = ROOT / 'reports'; FIG = ROOT / 'figures'
OUT.mkdir(exist_ok=True); FIG.mkdir(exist_ok=True)


def main():
    df = pd.read_csv(DATA, dtype={'Patient_ID': str})
    target = 'SepsisLabel'
    feature_cols = [c for c in df.columns if c not in ('Patient_ID', target)]
    X, y, groups = df[feature_cols], df[target].astype(int), df['Patient_ID']

    # EDA summary
    summary = {
        'rows': int(len(df)), 'columns': int(df.shape[1]),
        'unique_patients': int(groups.nunique()),
        'positive_hourly_rows': int(y.sum()), 'negative_hourly_rows': int((y == 0).sum()),
        'positive_hourly_row_percent': round(float(y.mean() * 100), 3),
        'patients_with_any_positive_label': int(df.groupby('Patient_ID')[target].max().sum()),
        'patients_with_no_positive_label': int((df.groupby('Patient_ID')[target].max() == 0).sum()),
        'missing_percent_by_feature': (df[feature_cols].isna().mean().mul(100).round(2).to_dict()),
        'warning': 'This is a selected 5,001-patient subset; selection procedure is not documented in the supplied preprocessing report.'
    }
    (OUT / 'eda_summary.json').write_text(json.dumps(summary, indent=2))

    # Missingness plot
    miss = df[feature_cols].isna().mean().mul(100).sort_values(ascending=False)
    plt.figure(figsize=(10, 5)); miss.plot(kind='bar')
    plt.ylabel('Missing hourly observations (%)'); plt.title('Feature Missingness — 5,001-patient subset')
    plt.xticks(rotation=55, ha='right'); plt.tight_layout()
    plt.savefig(FIG / 'missingness.png', dpi=160); plt.close()

    # Hourly label distribution
    counts = y.value_counts().sort_index()
    plt.figure(figsize=(6, 4)); counts.plot(kind='bar')
    plt.xticks([0, 1], ['No sepsis label (0)', 'Sepsis label (1)'], rotation=0)
    plt.ylabel('Hourly rows'); plt.title('Hourly SepsisLabel Distribution'); plt.tight_layout()
    plt.savefig(FIG / 'label_distribution.png', dpi=160); plt.close()

    # Group split prevents a patient's rows appearing in both train and test.
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42)
    train_idx, test_idx = next(splitter.split(X, y, groups=groups))
    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
    numeric_pipe = Pipeline([('imputer', SimpleImputer(strategy='median', add_indicator=True)),
                              ('scale', StandardScaler())])
    prep = ColumnTransformer([('numeric', numeric_pipe, feature_cols)])
    model = Pipeline([('prep', prep), ('classifier', LogisticRegression(max_iter=1000, class_weight='balanced',
                                                                         solver='liblinear', random_state=42))])
    model.fit(X_train, y_train)
    pred = model.predict(X_test); prob = model.predict_proba(X_test)[:, 1]
    cm = confusion_matrix(y_test, pred, labels=[0, 1])
    metrics = {
        'split': 'GroupShuffleSplit by Patient_ID; 80% train / 20% test patients',
        'train_rows': int(len(train_idx)), 'test_rows': int(len(test_idx)),
        'train_patients': int(groups.iloc[train_idx].nunique()),
        'test_patients': int(groups.iloc[test_idx].nunique()),
        'accuracy': float(accuracy_score(y_test, pred)),
        'precision': float(precision_score(y_test, pred, zero_division=0)),
        'recall_sensitivity': float(recall_score(y_test, pred, zero_division=0)),
        'f1': float(f1_score(y_test, pred, zero_division=0)),
        'auroc': float(roc_auc_score(y_test, prob)),
        'auprc_average_precision': float(average_precision_score(y_test, prob)),
        'confusion_matrix_labels_0_1': cm.tolist(),
        'caveat': 'Row-level retrospective baseline, not a clinical alert evaluation. Hourly rows within each patient are correlated; fixed-horizon and patient-level alert metrics are future work.'
    }
    (OUT / 'baseline_metrics.json').write_text(json.dumps(metrics, indent=2))
    (OUT / 'baseline_classification_report.txt').write_text(classification_report(y_test, pred, zero_division=0))
    print(json.dumps({'eda': summary, 'baseline': metrics}, indent=2))

if __name__ == '__main__': main()
