# Heart Disease Classification App

BDA700 Health Analytics, Project Milestone 2  
Group 19: Aryan Chawla and Hassan Hamze

This app predicts whether a patient is likely to have heart disease using 13 clinical features from the UCI Heart Disease (Cleveland) dataset.

Live app: https://heart-disease-app-bda700ha.streamlit.app

## Dataset

UCI Heart Disease, Cleveland cohort (303 patients).  
The target `num` is binarized: 0 = no heart disease, 1–4 = heart disease present.  
The raw file is in `data/processed.cleveland.data`.

Janosi, A., Steinbrunn, W., Pfisterer, M., & Detrano, R. (1989). Heart Disease [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C52P4X

## Model

We used a scikit-learn Pipeline with:
- median imputation + scaling for numeric features
- most frequent imputation for binary features
- most frequent imputation + one-hot encoding for `cp`, `restecg`, `slope`, `ca`, and `thal`

Stratified 80/20 split (242 train, 61 test), `random_state=42`.  
Logistic regression and random forest were compared with 5-fold stratified cross-validation. Logistic regression had the higher CV ROC AUC (0.902 vs 0.895) and was selected.  
The full pipeline is saved as `classification_model.joblib`.

Test set results:

| Metric | Score |
|--------|-------|
| Accuracy | 0.902 |
| Precision | 0.867 |
| Recall | 0.929 |
| F1 | 0.897 |
| ROC AUC | 0.968 |

Confusion matrix: 29 true negatives, 4 false positives, 2 false negatives, 26 true positives.

The test set is small (61 patients), so the test scores are probably a bit optimistic. The cross-validation results (about 0.84 accuracy and 0.90 AUC) are a more realistic estimate.

## Run Locally

```bash
pip install -r requirements.txt
streamlit run classification_app.py
