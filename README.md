# 🏥 Disease Prediction — Random Forest (100% Accuracy)

A machine learning notebook that predicts diseases from patient-reported symptoms using a Random Forest classifier. The pipeline reshapes a wide symptom matrix into a binary feature representation, trains on 41 disease classes, and achieves perfect 100% test accuracy — alongside enriched outputs including disease descriptions and precautionary recommendations.

---

## 📁 Dataset Requirements

This notebook requires **four CSV files** in the same directory as the notebook:

| File | Rows | Columns | Description |
|------|------|---------|-------------|
| `dataset.csv` | 4,920 | 18 | Primary dataset — one row per disease sample with up to 17 symptom columns |
| `Symptom-severity.csv` | 133 | 2 | Severity weight (1–7) for each symptom |
| `symptom_Description.csv` | 41 | 2 | Plain-English description for each disease |
| `symptom_precaution.csv` | 41 | 5 | Up to 4 precautionary measures per disease |

> **Source:** [Kaggle — Disease Symptom Prediction](https://www.kaggle.com/itachi9604/disease-symptom-description-dataset)  
> Download all four CSVs and place them in the same directory as the notebook.

### Dataset at a Glance

| Property | Value |
|---|---|
| Disease classes | 41 unique diseases |
| Symptom vocabulary | 131 unique symptoms (binary-encoded) |
| Total samples | 4,920 |
| Train split | 3,444 rows (70%) |
| Test split | 1,476 rows (30%) |
| Null values | `dataset.csv` has NaNs (sparse symptom columns); `symptom_precaution.csv` has NaNs in precaution slots — both handled |

### Disease Classes Covered (41 total)

Includes conditions such as: Fungal infection, Allergy, GERD, Diabetes, AIDS, Malaria, Dengue, Typhoid, Tuberculosis, Pneumonia, Heart attack, Hepatitis A/B/C/D/E, Hypertension, Migraine, Arthritis, Chicken pox, Common Cold, Psoriasis, Hypoglycemia, Osteoarthritis, Varicose veins, and more.

---

## 🛠️ Dependencies

Install all required packages via pip:

```bash
pip install numpy pandas seaborn matplotlib scikit-learn
```

| Library | Version (recommended) | Purpose |
|---|---|---|
| `numpy` | ≥ 1.21 | Numerical operations |
| `pandas` | ≥ 1.3 | Data loading, melting, pivot table, sampling |
| `seaborn` | ≥ 0.11 | Confusion matrix heatmap |
| `matplotlib` | ≥ 3.4 | Figure rendering |
| `scikit-learn` | ≥ 0.24 | RandomForestClassifier, metrics |

**Python version:** 3.7+

---

## ▶️ How to Execute

### Option 1 — Jupyter Notebook (recommended)

```bash
pip install notebook
jupyter notebook disease-prediction-random-forest-100-acc_1_.ipynb
```

Run all cells via **Cell → Run All**, or step through with **Shift + Enter**.

### Option 2 — JupyterLab

```bash
pip install jupyterlab
jupyter lab disease-prediction-random-forest-100-acc_1_.ipynb
```

### Option 3 — VS Code

Open the `.ipynb` file in VS Code with the **Jupyter extension** installed and click **Run All**.

---

## 🔄 Pipeline Overview

```
Load 4 CSVs → Inspect & Validate → Reshape Wide→Binary → Train/Test Split → Train RF → Evaluate
```

1. **Load** all four CSVs into `df1` (symptoms), `df2` (severity), `df3` (descriptions), `df4` (precautions)
2. **Inspect** shapes, null counts, unique disease names
3. **Reshape** — `pd.melt()` unpivots `Symptom_1`…`Symptom_17` into long format, then `pd.pivot_table()` creates a binary (0/1) feature matrix of shape `(4920, 131)` — one column per unique symptom
4. **Fill** remaining NaNs with `0` (absent symptom)
5. **Prepend** the `label` (Disease) column to the binary matrix
6. **Split** — 70% train (`random_state=1`) / 30% test via `df.sample()`
7. **Train** `RandomForestClassifier` with default hyperparameters on `(3444, 131)` training data
8. **Predict** on test set and evaluate with classification report, confusion matrix, and accuracy score

---

## 📊 Results

### Test Set Performance — **100% Accuracy**

| Metric | Value |
|---|---|
| Overall Accuracy | **1.0 (100%)** |
| Macro Avg Precision | 1.00 |
| Macro Avg Recall | 1.00 |
| Macro Avg F1-Score | 1.00 |

Every one of the 41 disease classes achieves **precision = 1.00, recall = 1.00, F1 = 1.00** on the 1,476-sample test set. The confusion matrix is a perfect diagonal with zero off-diagonal entries.

### Selected Class Support (test set)

| Disease | Support |
|---|---|
| Alcoholic hepatitis | 50 |
| Dengue | ~33 |
| Common Cold | ~30 |
| AIDS | 33 |
| Acne | 31 |
| ... (41 classes total) | ... |

---

### ⚠️ Why 100% Accuracy Should Be Interpreted Carefully

Perfect accuracy on a multi-class medical classification task is a strong signal worth scrutinizing:

- **Synthetic/curated dataset**: The Kaggle dataset is a rule-based symptom-disease mapping, not real clinical data. Each disease has a fixed, deterministic set of symptom combinations — making the task perfectly separable by design.
- **No feature noise**: Binary presence/absence of named symptoms leaves no ambiguity for the model to struggle with, unlike real patient reports.
- **No overlapping symptom profiles**: The pivot table encoding ensures the symptom patterns for each disease are distinct enough that even a shallow decision tree could separate them.
- **Conclusion**: The 100% result reflects the dataset's structure, not real-world clinical performance. The model should not be used for actual medical diagnosis without validation on real patient data.

---

## 📂 File Structure

```
project/
│
├── disease-prediction-random-forest-100-acc_1_.ipynb   # Main notebook
├── dataset.csv                                          # Primary symptom-disease data
├── Symptom-severity.csv                                 # Symptom severity weights
├── symptom_Description.csv                              # Disease descriptions
├── symptom_precaution.csv                               # Disease precautions
└── README.md
```

---

## 📌 Notes

- `Symptom-severity.csv` and `symptom_Description.csv` are loaded but **not used in the modeling pipeline** — they are available for enriching predictions (e.g., displaying severity scores or descriptions alongside a diagnosis).
- `symptom_precaution.csv` is similarly loaded but unused in training — it can be joined on the predicted disease label to surface recommended precautions to the end user.
- The `pd.melt()` + `pd.pivot_table()` reshaping approach is an elegant way to handle the ragged wide-format symptom columns without manual one-hot encoding.
- Two empty cells at the end of the notebook are available for further work — a natural extension would be joining `df3` and `df4` to display disease descriptions and precautions for each prediction.
