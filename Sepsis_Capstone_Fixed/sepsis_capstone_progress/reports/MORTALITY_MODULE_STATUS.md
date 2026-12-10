# Mortality prediction module — status

**Status: Not implemented.**

The current 5,001-patient CSV contains `Patient_ID`, clinical measurements, `Age`, `Gender`, `ICULOS`, and `SepsisLabel`. It does not contain an in-hospital mortality or 30-day mortality outcome. Therefore, mortality labels cannot be inferred or fabricated from this file.

To implement this module responsibly, a separate dataset with a verified mortality field is required. The team must define the outcome (for example, in-hospital mortality or 30-day mortality), the prediction time point, eligible cohort, and patient-level train/test split before training and evaluation. The sepsis early-warning results must not be described as mortality prediction.
