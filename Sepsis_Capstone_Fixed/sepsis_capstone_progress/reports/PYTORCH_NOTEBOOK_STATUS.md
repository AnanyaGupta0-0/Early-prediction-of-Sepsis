# Teammate PyTorch notebook — integration status

The teammate's notebook is retained in `notebooks/pytorch_experiments_teammate.ipynb` as an experimental implementation. It is not included in the current three-model comparison because its preprocessing, split, scaling and evaluation procedure are not yet aligned with the main project pipeline.

Before reporting its metrics as comparable, the notebook needs to:

1. Fit preprocessing only on training patients and apply the fitted transformations to validation and test patients.
2. Use the validation set for model selection and threshold selection; do not repeatedly evaluate the test set during training.
3. Report AUROC and AUPRC in addition to threshold-dependent metrics.
4. Address the class imbalance and explain the chosen threshold.
5. Save the model together with the exact feature order and preprocessing objects for reproducible inference.

The notebook's reported 88.54% test accuracy at a 0.5 threshold is not evidence of strong performance: it predicts every test row as negative at that threshold. At its separately selected 0.10 threshold, the notebook reports precision 0.1523, recall 0.4951 and F1 0.2329. These results should not be compared directly with the three-model experiment because the split and preprocessing pipeline differ.
