# Predicting Thyroid Cancer Recurrence

**Ricky Wiggins, Justin Williams, Robert McLean**

A machine learning classification study that predicts whether **differentiated thyroid cancer recurs** after initial treatment, using clinicopathologic data on 383 patients from the UCI Machine Learning Repository. We built seven classifiers, tuned each with grid search, explained them with PCA factor loadings and SHAP, and compared all seven on one fair test.

**Headline results:**

- **Gradient boosting, a single decision tree and logistic regression** perform best. They are the top three by F1, by recall and by fewest missed recurrences.
- **Gradient boosting** has the best balance: 92.4% F1 with only 5 false alarms.
- **Logistic regression** catches the most recurrences: 91.6% recall, missing 9 of 108.
- **Response to therapy** drives every model's predictions.

---

## Results

### Final ranking

All seven models were scored with the same protocol: nested 5-fold cross-validation on all 383 patients, with each model's settings picked by F1 (see [Evaluation](#evaluation)). Ranked by F1; the top three are in bold.

| Rank | Model | Recall | Precision | F1 | Accuracy | ROC AUC | Missed (of 108) | False alarms (of 275) |
|---|---|---|---|---|---|---|---|---|
| **1** | **Gradient Boosting** | **89.8%** | **95.1%** | **92.4%** | **95.8%** | **0.984** | **11** | **5** |
| **2** | **Decision Tree** | **88.9%** | **96.1%** | **92.3%** | **95.8%** | **0.962** | **12** | **4** |
| **3** | **Logistic Regression** | **91.6%** | **90.0%** | **90.8%** | **94.8%** | **0.975** | **9** | **11** |
| 4 | SVM | 86.1% | 91.8% | 88.5% | 93.7% | 0.974 | 15 | 9 |
| 5 | AdaBoost | 87.0% | 87.8% | 87.2% | 92.9% | 0.975 | 14 | 13 |
| 6 | Random Forest | 87.9% | 86.8% | 87.0% | 92.7% | 0.979 | 13 | 15 |
| 7 | k-NN | 81.4% | 94.4% | 86.9% | 93.2% | 0.943 | 20 | 6 |

![F1 score by model, top three highlighted](docs/f1_ranking.png)

**Notes:**

- **The top three are statistically close.** Their F1 scores are within 1.6 points, while each model's F1 varies by 3 to 4 points from fold to fold. They are best read as a leading group rather than a strict order.
- **The decision tree is the surprise.** A tree only 3 to 5 levels deep essentially ties gradient boosting, because a few splits on response to therapy and risk category capture most of the signal.
- **These numbers can differ from the individual notebooks,** which use their own scoring rules (some tune by accuracy or recall). The table above applies one rule to every model so they can be compared directly.

### What drives the predictions

SHAP splits each prediction into per-feature contributions. Each feature's share of the total importance is shown, because raw SHAP values are on different scales in different models.

![Share of SHAP importance by feature for three models](docs/shap_importance.png)

- **Response to therapy dominates:** 36% to 52% of all importance in every model, three to five times the next feature.
- **Risk category, T stage and N stage** appear in every model's top five.
- Features that rank high in only one model (gender in gradient boosting, smoking in the SVM) are more likely noise than real effects.

### Other findings

- **Hyperparameter tuning:** logistic regression (`C = 1`) and gradient boosting (depth-2 trees) picked the same settings in most searches, a sign of stable models. The SVM and k-NN changed settings from search to search.
- **PCA:** 23 of 55 encoded columns keep 95% of the variance. The first component works as a disease-severity axis: low risk, an excellent response and no lymph node spread on one side; multi-focal tumors, a structural incomplete response and N1b spread on the other. As a preprocessing step, PCA helped the distance-based models (k-NN, SVM) and hurt logistic regression and gradient boosting.
- **Class imbalance:** class (or sample) weighting gave the best recall in every model tested. SMOTE came close with fewer false alarms. SMOTE-Tomek never beat plain SMOTE by more than half a point.

---

## The Problem

Differentiated thyroid cancer is usually treatable, but in some patients it comes back after initial treatment. Knowing who is at risk determines how closely a patient needs to be followed.

**Question:** Given a patient's clinical profile after treatment, can we predict whether their cancer will recur?

**Why it matters:** Reliable risk prediction could identify low-risk patients who can safely avoid intensive follow-up, and flag high-risk patients who need closer monitoring.

---

## Dataset

[UCI Differentiated Thyroid Cancer Recurrence](https://archive.ics.uci.edu/dataset/915/differentiated+thyroid+cancer+recurrence) (donated 2023)

| Property | Value |
|---|---|
| Patients | 383, each followed for at least 10 years |
| Features | 16 clinicopathologic features (mostly categorical; age is the only numeric field), 55 columns after one-hot encoding |
| Target | `Recurred` (Yes / No) |
| Class balance | 108 of 383 recurred (28%), so the target is **imbalanced** |
| Missing values | None |

**Feature groups**

- **Demographics:** Age, Gender
- **History:** Smoking, Hx Smoking, Hx Radiotherapy
- **Clinical:** Thyroid Function, Physical Examination, Adenopathy
- **Pathology:** Pathology, Focality, Risk
- **Staging:** T, N, M, Stage
- **Treatment:** Response (response to initial therapy, recorded after treatment)

**Files**

- `data/raw/Thyroid_Diff.csv`: the original UCI file
- `data/processed/Thyroid_Diff.csv`: a cleaned copy that fixes the `Hx Radiothreapy` column-name typo (renamed `Hx Radiotherapy`)

---

## Methodology

### Pipeline

Every step sits inside one scikit-learn / imbalanced-learn pipeline, so each is fit on training data only in every split and fold. No information leaks from the test patients.

1. **Encode and scale:** one-hot encode the 15 categorical features and standardize `Age`.
2. **Fix the imbalance:** SMOTE or class weighting, applied to training data only.
3. **PCA (optional):** compress the 55 encoded columns. The grid search decides whether it helps.
4. **Grid search:** tune each model's hyperparameters with `GridSearchCV`, picking the combination with the best F1.
5. **Evaluate:** nested 5-fold cross-validation plus three train/test splits.

### Models

| Model | Family | How it learns |
|---|---|---|
| Logistic Regression | Linear | One weight per feature, summed into a probability |
| Support Vector Machine | Margin-based | The widest boundary between the classes (linear or RBF kernel) |
| k-Nearest Neighbors | Distance-based | The outcomes of the most similar patients |
| Decision Tree | Single tree | A short series of yes/no questions |
| Random Forest | Tree ensemble | Many trees trained on random samples, voting |
| AdaBoost | Tree ensemble | Trees trained in sequence, reweighting the patients earlier trees got wrong |
| Gradient Boosting | Tree ensemble | Shallow trees in sequence, each correcting the previous trees' errors |

### Evaluation

With 28% recurrence, a model that always predicts "no recurrence" scores 72% accuracy while catching no one, so accuracy alone is misleading.

- **Recall (headline metric):** of the patients who recurred, how many did we catch? A missed recurrence is the costly error.
- **F1 (used to pick settings):** balances recall against precision, so tuning can't win by flagging everyone.
- **Nested 5-fold cross-validation:** in each of five rounds, a full grid search runs on four folds and the tuned model is scored on the fifth, which it never saw during tuning. Every patient is tested exactly once.
- **Three train/test splits (20%, 25%, 30% held out):** a sanity check showing how much a single split can flatter a model.
- **Explanations:** PCA factor loadings describe the structure of the data; SHAP values explain each model's predictions.

---

## Limitations

- **Response to therapy is measured after treatment** and is extremely close to the outcome: 0% of patients with an excellent response recurred, against 98% with a structural incomplete response. Without it, the top three models drop from about 92% to about 75% F1. These models suit follow-up planning after treatment, not prediction at diagnosis.
- **Small, single dataset:** 383 patients, including 19 exact duplicate rows (all non-recurrences). Removing them changes scores by about 1 point and does not change the ranking.
- **The top three are within noise of each other** (see the ranking notes above).

---

## Project Structure

```
thyroid-recurrence/
├── data/
│   ├── raw/                  # Original UCI dataset
│   └── processed/            # Cleaned dataset
├── docs/                     # Figures used in this README
├── models/                   # One notebook or script per classifier
├── results/                  # Reserved for exported results
├── src/                      # Reserved for shared code
├── pyproject.toml            # Project dependencies (uv)
├── uv.lock                   # Locked dependency versions
├── requirements.txt          # pip fallback
├── LICENSE
└── README.md
```

---

## Getting Started

The project uses [uv](https://docs.astral.sh/uv/) and needs Python 3.14 or newer (uv installs it automatically if needed).

Clone the repository:

```bash
git clone https://github.com/rwiggins1/thyroid-recurrence.git
```

```bash
cd thyroid-recurrence
```

Install the locked dependencies into `.venv`:

```bash
uv sync
```

Open the notebooks in Jupyter Lab (Jupyter itself isn't a project dependency, so `--with` adds it for this run):

```bash
uv run --with jupyter jupyter lab
```

Or, in an editor such as VS Code, select the `.venv` interpreter as the notebook kernel.

Run a script-based model:

```bash
uv run python models/knn_model.py
```

Without uv, `pip install -r requirements.txt` in a virtual environment also works.

---

## Future Work

1. **Diagnosis-only model:** drop response to therapy and improve prediction from information available at diagnosis.
2. **External validation:** test the top three models on patients from another hospital or dataset.
3. **Close the setup gaps:** add a no-PCA option to the random forest and AdaBoost grids, try SMOTENC for categorical resampling, and build a naive Bayes baseline.
4. **Patient subgroups via clustering:** find natural risk profiles and compare them with the known stage and risk labels.

---

## License

See [LICENSE](LICENSE).
