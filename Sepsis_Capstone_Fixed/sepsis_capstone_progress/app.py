"""Research dashboard. Not for clinical use."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd, joblib, streamlit as st, xgboost as xgb
ROOT = Path(__file__).resolve().parent; sys.path.insert(0, str(ROOT/'src'))
from model_comparison import features, split

st.title('Early Sepsis Detection: Research Prototype')
st.caption('Not for clinical use. Data is enriched with sepsis patients.')
res = json.loads((ROOT/'reports/model_comparison.json').read_text())
st.subheader('Held-out test results'); st.dataframe(pd.DataFrame(res['results']).T.round(3))

@st.cache_data
def load():
    d = pd.read_csv(ROOT/'data/Sepsis_5001_Preprocessed.csv', dtype={'Patient_ID': str})
    X, _ = features(d); _, test = split(d, np.arange(len(d)), 0.2)
    return d.iloc[test], X.iloc[test]
d, X = load(); b = joblib.load(ROOT/'artifacts/xgboost.joblib')
pid = st.selectbox('Test patient', d.Patient_ID.unique())
rows = X[d.Patient_ID == pid]; hours = d.ICULOS[d.Patient_ID == pid]
score = b['model'].predict_proba(rows)[:, 1]
st.subheader('Risk score by ICU hour')
st.line_chart(pd.DataFrame({'score': score, 'alert threshold': b['threshold']}, index=hours.to_numpy()))
i = st.slider('Row to explain', 1, len(rows), len(rows)) - 1 if len(rows) > 1 else 0
st.write(f"Score {score[i]:.2f} ({'ALERT' if score[i] >= b['threshold'] else 'no alert'}); "
         f"calibrated probability in this subset {b['calibrator'].predict(score[i:i+1])[0]:.2f}")
c = b['model'].get_booster().predict(xgb.DMatrix(rows.iloc[[i]]), pred_contribs=True)[0][:-1]
e = pd.DataFrame({'feature': rows.columns, 'value': rows.iloc[i].to_numpy(), 'SHAP': c})
st.subheader('Top reasons (SHAP)'); st.table(e.reindex(e.SHAP.abs().sort_values(ascending=False).index).head(6))
