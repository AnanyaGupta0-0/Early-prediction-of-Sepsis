# Early-prediction-of-Sepsis
# Sepsis early detection (research prototype)

```
pip install -r requirements.txt
python src/analysis.py
python src/model_comparison.py
streamlit run app.py
```

# Implementation Status and Results

|Method|AUROC|AUPRC|Hourly recall|Hourly precision|Patients detected|Non-septic patients alerted|
|---|---|---|---|---|---|---|
|SIRS (partial)|0.569|0.128|0.170|0.156|0.578|0.371|
|qSOFA (no mentation)|0.553|0.122|0.062|0.157|0.420|0.272|
|NEWS (partial)|0.591|0.142|0.199|0.165|0.668|0.389|
|Logistic Regression|0.658|0.183|0.359|0.189|0.824|0.454|
|Random Forest|0.649|0.174|0.341|0.190|0.748|0.373|
|XGBoost|0.669|0.187|0.391|0.195|0.806|0.410|

- Features use current and past hours only (last value, 6-hour statistics and change). ICULOS is removed; adding it back changes AUROC from 0.669 to 0.671.
- Patient-level train, validation and test split. Each threshold allows alarms on at most 10% of validation hours in non-septic patients. This rule replaced a utility-optimised threshold after that one alerted on almost every patient in testing.
- At the full dataset's 7.3% septic-patient share (estimated by reweighting), XGBoost precision is about 5.2% and normalised utility 0.18.
- Cross-hospital AUROC: train A, test B 0.649; train B, test A 0.603. Both hospitals come from the same challenge dataset.
- The subset has 2,932 septic patients out of 5,001, the same septic count as the full public set. The selection procedure is undocumented.
- Clinical scores are partial: no mental status or PaCO2, and oxygen use is inferred from FiO2.
- Not implemented: mortality prediction (no outcome label), LSTM/TCN under this protocol, fusion model, MIMIC-IV/eICU validation, LIME, database and login.
- Results are retrospective and not suitable for clinical use.
