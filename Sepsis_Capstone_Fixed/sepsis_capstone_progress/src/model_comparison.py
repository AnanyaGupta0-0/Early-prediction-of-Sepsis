"""Causal window features, clinical-score baselines, 3 models, calibration, utility, cross-hospital test, SHAP."""
from pathlib import Path
import json, numpy as np, pandas as pd, joblib, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt, xgboost as xgb
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import roc_auc_score as auc, average_precision_score as ap, brier_score_loss

ROOT = Path(__file__).resolve().parents[1]
REAL_PREV = 2932 / 40336   # septic-patient share in the full public training sets
VITALS = ['HR','O2Sat','Temp','SBP','MAP','DBP','Resp']
LABS = ['FiO2','pH','BUN','Creatinine','Glucose','Lactate','WBC','Platelets']

def features(d):
    """Past and current hours only. ICULOS is deliberately excluded."""
    pid = d.Patient_ID
    last = d.groupby(pid)[VITALS + LABS].ffill()
    roll = last[VITALS].groupby(pid).rolling(6, min_periods=1)
    parts = [last, d[['Age','Gender']], d[LABS].notna().astype(int).add_suffix('_measured')]
    for n in ('mean','min','max'):
        parts.append(getattr(roll, n)().reset_index(level=0, drop=True).sort_index().add_suffix('_6h_' + n))
    parts.append((last[VITALS] - last[VITALS].groupby(pid).shift(6)).add_suffix('_6h_change'))
    return pd.concat(parts, axis=1), last

def clinical_scores(v):
    """Partial scores: no PaCO2 or mental status in this file. Missing value scores 0."""
    sirs = ((v.Temp>38)|(v.Temp<36)).astype(int)+(v.HR>90)+(v.Resp>20)+((v.WBC>12)|(v.WBC<4))
    qsofa = (v.Resp>=22).astype(int)+(v.SBP<=100)
    band = lambda x, edges, pts: np.where(x.isna(), 0, np.array(pts)[np.searchsorted(edges, x.fillna(0))])
    news = (band(v.Resp,[8,11,20,24],[3,1,0,2,3]) + band(v.O2Sat,[91,93,95],[3,2,1,0])
            + band(v.SBP,[90,100,110,219],[3,2,1,0,3]) + band(v.HR,[40,50,90,110,130],[3,1,0,1,2,3])
            + band(v.Temp,[35,36,38,39],[3,1,0,1,2]) + 2*(v.FiO2>0.21).to_numpy())
    return {'SIRS (partial)': sirs.to_numpy(), 'qSOFA (no mentation)': qsofa.to_numpy(), 'NEWS (partial)': news}

def utility(d, pred, fp_weight=1.0):
    """PhysioNet 2019 normalised utility; t_sepsis taken as first positive label + 6 h."""
    got = best = none = 0.0
    for _, g in d.assign(p=pred).groupby('Patient_ID', sort=False):
        y, p, t = g.SepsisLabel.to_numpy(), g.p.to_numpy(), np.arange(len(g))
        if not y.any():
            got += -0.05 * fp_weight * p.sum(); continue
        x = t - (y.argmax() + 6)
        tp = np.where(x <= -6, np.maximum((x + 12) / 6, -0.05), (3 - x) / 9)
        fn = np.where(x <= -6, 0, -2 * (x + 6) / 9)
        live = x <= 3
        u = lambda q: np.where(q == 1, tp, fn)[live].sum()
        got += u(p); none += u(0 * p); best += u(((x >= -12) & live).astype(int))
    return (got - none) / (best - none)

def evaluate(d, score, thr):
    y, pred = d.SepsisLabel.to_numpy(), (score >= thr).astype(int)
    sick = d.groupby('Patient_ID').SepsisLabel.transform('max').to_numpy()
    n = d.assign(s=sick).drop_duplicates('Patient_ID').s
    w = np.where(sick == 1, 1.0, n.sum() / (len(n) - n.sum()) * (1 - REAL_PREV) / REAL_PREV)
    alerted = d.assign(p=pred).groupby('Patient_ID')[['p','SepsisLabel']].max()
    tp = (pred == 1) & (y == 1)
    return {'auroc': auc(y, score), 'auprc': ap(y, score), 'precision': tp.sum() / max(pred.sum(), 1),
            'recall': tp.sum() / y.sum(), 'utility_at_real_prevalence': utility(d, pred, w.max()),
            'patient_sensitivity': alerted[alerted.SepsisLabel == 1].p.mean(),
            'patient_false_alert_rate': alerted[alerted.SepsisLabel == 0].p.mean(),
            'auprc_at_real_prevalence': ap(y, score, sample_weight=w),
            'precision_at_real_prevalence': w[tp].sum() / max(w[pred == 1].sum(), 1e-9),
            'prevalence_at_real_prevalence': np.average(y, weights=w)}

def models(y):
    return {'Logistic Regression': make_pipeline(SimpleImputer(strategy='median', add_indicator=True), StandardScaler(),
                LogisticRegression(max_iter=2000, class_weight='balanced', C=0.1)),
            'Random Forest': make_pipeline(SimpleImputer(strategy='median'), RandomForestClassifier(
                n_estimators=100, max_depth=10, min_samples_leaf=50, class_weight='balanced_subsample', random_state=42)),
            'XGBoost': xgb.XGBClassifier(n_estimators=200, max_depth=3, learning_rate=0.03, subsample=0.8,
                colsample_bytree=0.8, min_child_weight=20, scale_pos_weight=(y == 0).sum() / (y == 1).sum(), random_state=42)}

def split(d, idx, size):
    a, b = next(GroupShuffleSplit(1, test_size=size, random_state=42).split(idx, groups=d.Patient_ID.iloc[idx]))
    return idx[a], idx[b]

def best_threshold(d, s):
    """Lowest threshold alarming on at most 10% of validation hours in non-septic patients."""
    q = s[(d.groupby('Patient_ID').SepsisLabel.transform('max') == 0).to_numpy()]
    return next(t for t in np.unique(s) if (q >= t).mean() <= 0.10)

def main():
    d = pd.read_csv(ROOT/'data/Sepsis_5001_Preprocessed.csv', dtype={'Patient_ID': str})
    X, last = features(d); y = d.SepsisLabel
    dev, test = split(d, np.arange(len(d)), 0.2); train, val = split(d, dev, 0.2)
    results, fitted = {}, {}
    scores = {k: (s.astype(float), None) for k, s in clinical_scores(last).items()}
    allm = models(y.iloc[train])
    for name, m in allm.items():
        m.fit(X.iloc[train], y.iloc[train]); fitted[name] = m
        scores[name] = (m.predict_proba(X)[:, 1], m)
    for name, (s, _) in scores.items():
        t = best_threshold(d.iloc[val], s[val])
        results[name] = evaluate(d.iloc[test], s[test], t) | {'threshold': float(t), 'val_auprc': ap(y.iloc[val], s[val])}
        print(name, {k: round(float(v), 3) for k, v in results[name].items()}, flush=True)
    chosen = max(fitted, key=lambda n: results[n]['val_auprc'])   # chosen on validation, not test

    s = scores['XGBoost'][0]
    iso = IsotonicRegression(out_of_bounds='clip').fit(s[val], y.iloc[val]); cal = iso.predict(s[test])
    calib = {'brier_raw': brier_score_loss(y.iloc[test], s[test]), 'brier_calibrated': brier_score_loss(y.iloc[test], cal)}
    bins = pd.qcut(cal, 10, duplicates='drop')
    c = pd.DataFrame({'p': cal, 'y': y.iloc[test].to_numpy()}).groupby(bins, observed=True).mean()
    plt.plot(c.p, c.y, 'o-'); plt.plot([0, c.p.max()], [0, c.p.max()], '--'); plt.xlabel('Predicted'); plt.ylabel('Observed')
    plt.title('XGBoost calibration (test, enriched subset)'); plt.savefig(ROOT/'figures/calibration.png', dpi=150); plt.close()

    cross = {}
    for src, dst, label in (('p0','p1','Train A, test B'), ('p1','p0','Train B, test A')):
        i = np.where(d.Patient_ID.str.startswith(src))[0]; j = np.where(d.Patient_ID.str.startswith(dst))[0]
        a, v = split(d, i, 0.2); m = models(y.iloc[a])['XGBoost'].fit(X.iloc[a], y.iloc[a])
        cross[label] = evaluate(d.iloc[j], m.predict_proba(X.iloc[j])[:, 1], best_threshold(d.iloc[v], m.predict_proba(X.iloc[v])[:, 1]))

    contrib = fitted['XGBoost'].get_booster().predict(xgb.DMatrix(X.iloc[test]), pred_contribs=True)[:, :-1]
    top = pd.Series(np.abs(contrib).mean(0), X.columns).nlargest(12)
    top[::-1].plot.barh(); plt.title('Mean |SHAP| (XGBoost)'); plt.tight_layout(); plt.savefig(ROOT/'figures/shap.png', dpi=150); plt.close()

    # ICULOS ablation: same XGBoost with ICULOS added back
    X2 = X.assign(ICULOS=d.ICULOS); m = models(y.iloc[train])['XGBoost'].fit(X2.iloc[train], y.iloc[train])
    ablation = {'auroc_without_ICULOS': results['XGBoost']['auroc'], 'auroc_with_ICULOS': auc(y.iloc[test], m.predict_proba(X2.iloc[test])[:, 1])}

    joblib.dump({'model': fitted['XGBoost'], 'calibrator': iso, 'features': list(X.columns),
                 'threshold': results['XGBoost']['threshold']}, ROOT/'artifacts/xgboost.joblib')
    out = {'results': results, 'chosen_on_validation': chosen, 'calibration': calib, 'cross_hospital': cross,
           'iculos_ablation': ablation, 'top_features': top.to_dict()}
    (ROOT/'reports/model_comparison.json').write_text(json.dumps(out, indent=2, default=float))
    pd.DataFrame(results).T.to_csv(ROOT/'reports/model_comparison.csv')
    print(json.dumps({k: out[k] for k in out if k != 'results'}, default=float))

if __name__ == '__main__': main()
