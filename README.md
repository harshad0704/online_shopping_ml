# Online Shoppers Purchasing Intention Prediction (Milestone 1: ML Core)

End-to-end, leakage-free Machine Learning and Deep Learning system predicting whether an e-commerce browsing session results in a purchase (`Revenue = True`) or not (`Revenue = False`), built on the official **UCI Online Shoppers Purchasing Intention Dataset (ID: 468)**.

> **Scope note:** This milestone covers the **ML Core** only (EDA, preprocessing, ML & DL training, evaluation, saved artifacts, and `outputs/metrics.json`). FastAPI backend, frontend UI, and SHAP explanations are planned for Milestone 2.

---

## 1. Project Structure

```text
online_purchase_ml_pro/
├── dataset/
│   └── online_shoppers_intention.csv      # Official UCI dataset (ID: 468)
├── notebooks/
│   ├── 01_eda.ipynb                       # Exploratory Data Analysis (executed)
│   └── 02_model_analysis.ipynb            # Model comparison & inference check (executed)
├── src/
│   ├── __init__.py
│   ├── preprocessing.py                   # Leak-free ColumnTransformer & split utilities
│   ├── evaluate.py                        # Metrics calculation & plot generators
│   └── train.py                           # End-to-end training & artifact export script
├── models/
│   ├── best_ml_pipeline.joblib            # Fitted ColumnTransformer + best ML estimator
│   ├── best_ml_preprocessor.joblib        # Standalone fitted ColumnTransformer (SHAP-ready)
│   ├── best_ml_estimator.joblib           # Standalone fitted estimator (SHAP-ready)
│   ├── feature_metadata.json              # Raw schema, valid categories, 74 transformed names
│   ├── mlp_model.keras                    # Trained TensorFlow/Keras MLP (native format)
│   ├── mlp_preprocessor.joblib            # Fitted ColumnTransformer for the MLP
│   └── mlp_config.json                    # MLP architecture, weights, and training config
├── outputs/
│   ├── metrics.json                       # Single source of truth for Milestone 2
│   └── figures/
│       ├── model_comparison.png
│       ├── roc_curves.png
│       ├── confusion_matrices.png
│       ├── feature_importance_rf.png
│       ├── feature_importance_xgb.png
│       └── mlp_training_history.png
├── requirements.txt
├── README.md
└── .gitignore
```

---

## 2. Dataset Summary

- **Source:** [UCI Machine Learning Repository — Dataset ID 468](https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset)
- **Raw shape:** `12,330` rows × `18` columns (`17` input features + binary target `Revenue`)
- **Missing values:** `0`
- **Exact duplicates:** `125` rows (all `125` have `Revenue = False`, `PageValues = 0.0`, `ProductRelated_Duration = 0.0`, `BounceRates = 0.2`)
- **Rows used for modeling:** `12,205` unique rows (duplicates removed before splitting so identical rows cannot span train and test sets; all `1,908` purchase sessions retained)
- **Class distribution (raw):** `10,422` False (`84.53%`) vs `1,908` True (`15.47%`)
- **Class distribution (deduplicated):** `10,297` False (`84.37%`) vs `1,908` True (`15.63%`)

### Key Feature Engineering & Preprocessing Decisions (`src/preprocessing.py`)
1. **Stratified 80/20 split BEFORE any fitting:** `9,764` train rows (`15.63%` True) and `2,441` test rows (`15.65%` True), `random_state=42`. The test set remains strictly untouched during cross-validation, early stopping, and model selection.
2. **Integer-coded categoricals treated properly:** `OperatingSystems`, `Browser`, `Region`, and `TrafficType` are cast to clean string tokens and One-Hot Encoded alongside `Month`, `VisitorType`, and `Weekend`.
3. **Reusable `ColumnTransformer`:**
   - **Numeric (10):** `SimpleImputer(strategy="median")` → `StandardScaler()`
   - **Categorical (7):** `SimpleImputer(strategy="most_frequent")` → `OneHotEncoder(handle_unknown="ignore", sparse_output=False)`
   - Produces **74** dense, cleanly named features (`verbose_feature_names_out=False`) compatible with scikit-learn, XGBoost, Keras, and future SHAP explanations.
4. **No SMOTE leakage:** When SMOTE is evaluated, it runs inside an `imblearn.pipeline.Pipeline` strictly on each CV training fold. Saved inference artifacts (`best_ml_pipeline.joblib`) strip out the SMOTE step so inference only runs `preprocessor` → `classifier`.

---

## 3. Model Results (Untouched Test Set, `n = 2,441`)

| Model | Imbalance Strategy | 5-Fold CV F1 | CV ROC-AUC | Test Acc | Test Prec | Test Recall | Test F1 | Test ROC-AUC |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **XGBoost (SMOTE)** | SMOTE (train fold only) | 0.6739 | 0.9292 | **0.9000** | **0.6751** | 0.6963 | **0.6856** | **0.9359** |
| **Random Forest (SMOTE)** ★ | SMOTE (train fold only) | **0.6861** | 0.9242 | 0.8894 | 0.6256 | 0.7304 | 0.6739 | 0.9264 |
| Random Forest (Class Weighted) | `class_weight='balanced'` | 0.6714 | 0.9281 | 0.8759 | 0.5733 | 0.8089 | 0.6710 | 0.9281 |
| XGBoost (Class Weighted) | `scale_pos_weight=5.40` | 0.6664 | 0.9286 | 0.8746 | 0.5704 | 0.8063 | 0.6681 | 0.9336 |
| MLP Neural Network (Keras) | `class_weight={0: 0.59, 1: 3.20}` | — | Val 0.9136 | 0.8370 | 0.4883 | **0.8717** | 0.6259 | 0.9282 |
| Logistic Regression (Class Weighted) | `class_weight='balanced'` | 0.6066 | 0.8991 | 0.8460 | 0.5050 | 0.7958 | 0.6179 | 0.9097 |
| Logistic Regression (SMOTE) | SMOTE (train fold only) | 0.6052 | 0.8953 | 0.8439 | 0.5008 | 0.7906 | 0.6132 | 0.9075 |
| Logistic Regression (Baseline) | none | 0.4956 | 0.8885 | 0.8869 | 0.7524 | 0.4136 | 0.5338 | 0.8996 |

★ **Selected Best Traditional ML Model (`models/best_ml_pipeline.joblib`):** `Random Forest (SMOTE)`, chosen strictly by **5-fold Stratified CV F1-score (`0.6861`)** without peeking at the test set.

### Key Interview-Ready Takeaways
- **Why accuracy alone fails:** The unweighted Logistic Regression baseline hits `88.69%` accuracy yet misses `58.6%` of actual buyers (`recall = 0.4136`, `F1 = 0.5338`).
- **SMOTE isn't universally better:** Class weighting slightly outperformed SMOTE for Logistic Regression (`0.6066` vs `0.6052` CV F1), while SMOTE improved both Random Forest (`+0.0147` CV F1) and XGBoost (`+0.0075` CV F1).
- **CV vs. Test selection discipline:** Model selection strictly used 5-fold CV F1 (`Random Forest (SMOTE)`). On the untouched hold-out test set, `XGBoost (SMOTE)` scored slightly higher (`F1 = 0.6856`, `AUC = 0.9359`). We report both transparently rather than leaking test performance into selection.
- **MLP architecture & trade-off:** Compact 3-hidden-layer Keras MLP (`64 → 32 → 16` with BatchNorm, Dropout, ReLU, sigmoid output, Adam, binary cross-entropy, balanced class weights, early stopping at epoch `19/29`) achieved strong ranking (`AUC = 0.9282`) and the highest recall (`87.17%`), while producing more false positives at the default `0.50` threshold (`F1 = 0.6259`).
- **Top business signals:** `PageValues` (`r = +0.493`; `56.34%` conversion when `> 0` vs `3.85%` when `= 0`), `Month_Nov` (`25.35%` conversion), `ExitRates`/`BounceRates`, and `VisitorType` (`New_Visitor` converts at `24.91%` vs `Returning_Visitor` at `13.93%`).

---

## 4. How to Run

### Prerequisites
- Python **3.12** recommended (NumPy is pinned `<2.4` in `requirements.txt` for TensorFlow 2.22 compatibility).

### Setup
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Run the Full Training Pipeline
```powershell
python -m src.train
```
This regenerates:
- All artifacts in `models/`
- `outputs/metrics.json`
- All 6 charts in `outputs/figures/`

### Run / Re-execute Notebooks
```powershell
jupyter notebook notebooks/01_eda.ipynb
jupyter notebook notebooks/02_model_analysis.ipynb
```
Or execute non-interactively:
```powershell
python -m nbconvert --to notebook --execute --inplace notebooks/01_eda.ipynb notebooks/02_model_analysis.ipynb
```

### Run Verification Tests
```powershell
python -m unittest discover -s tests -v
```

### Strict Reproducibility Setup
For exact environment reproduction on Python 3.12, install from the pinned lockfile:
```powershell
pip install -r requirements-lock.txt
```
Before running `src.train`, set these environment variables for deterministic TensorFlow/hash behavior:
```powershell
$env:PYTHONHASHSEED="42"
$env:TF_ENABLE_ONEDNN_OPTS="0"
$env:TF_DETERMINISTIC_OPS="1"
python -m src.train
```

### Audit Refinement Findings (Existing Artifacts Preserved)
1. **SMOTE (post-OHE) vs. SMOTENC (pre-OHE) — 5-Fold Stratified CV (`X_train` only):**
   - `Random Forest (SMOTE post-OHE)`: CV F1 `0.6861 ± 0.0127`, AUC `0.9242` *(retained)*
   - `Random Forest (SMOTENC pre-OHE)`: CV F1 `0.6733 ± 0.0117`, AUC `0.9203`
   - `XGBoost (SMOTE post-OHE)`: CV F1 `0.6739 ± 0.0153`, AUC `0.9292` *(retained)*
   - `XGBoost (SMOTENC pre-OHE)`: CV F1 `0.6694 ± 0.0131`, AUC `0.9244`
   - Although `5.36%` of synthetic OHE entries under standard SMOTE fall in `(0, 1)`, post-OHE SMOTE outperformed SMOTENC on both F1 and ROC-AUC, so the selected model and artifacts were preserved unchanged.
2. **Train/Validation-Only Threshold Analysis (baseline `0.50` preserved):**
   - **Random Forest (SMOTE)** (`5-fold OOF` on `X_train` only): Optimal threshold is `0.50` (`OOF F1 = 0.6862`), matching the baseline (`Test F1 = 0.6739`, `Prec = 0.6256`, `Rec = 0.7304`).
   - **MLP Neural Network (Keras)** (`X_mlp_val` only): Class weighting shifts probabilities upward; baseline `0.50` gives `Val F1 = 0.6181` / `Test F1 = 0.6259` (`Prec = 0.4883`, `Rec = 0.8717`), while val-selected **`0.65`** gives `Val F1 = 0.6629` / **`Test F1 = 0.6743`** (`Prec = 0.5968`, `Rec = 0.7749`).

### Single-Session Inference Example (Milestone 2 Preview)
```python
import joblib
from src.preprocessing import predict_single_session

pipeline = joblib.load("models/best_ml_pipeline.joblib")
sample = {
    "Administrative": 4, "Administrative_Duration": 120.0,
    "Informational": 1, "Informational_Duration": 35.0,
    "ProductRelated": 38, "ProductRelated_Duration": 1520.0,
    "BounceRates": 0.002, "ExitRates": 0.015, "PageValues": 42.5,
    "SpecialDay": 0.0, "Month": "Nov", "OperatingSystems": 2,
    "Browser": 2, "Region": 1, "TrafficType": 2,
    "VisitorType": "New_Visitor", "Weekend": False,
}
print(predict_single_session(sample, pipeline))
```

---

## 5. Next Milestone (Planned — Not Yet Implemented)
- **Milestone 2:** FastAPI backend serving predictions & `metrics.json`, interactive HTML/CSS/JS frontend, and SHAP-based local prediction explanations using the saved `best_ml_preprocessor.joblib`, `best_ml_estimator.joblib`, and `feature_metadata.json`.
