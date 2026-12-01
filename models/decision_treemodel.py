
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    GridSearchCV,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score,
    recall_score,
    precision_score,
    f1_score,
    confusion_matrix,
    classification_report,
)

# --------------------------------------------------
# 1. Load dataset
# --------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "raw" / "Thyroid_Diff.csv"

df = pd.read_csv(DATA_PATH)
df.columns = df.columns.str.strip()

print("\n--- Dataset Information ---")
print("Dataset shape:", df.shape)
print("\nRecurrence counts:")
print(df["Recurred"].value_counts())

# --------------------------------------------------
# 2. Separate features and target
# --------------------------------------------------
X = df.drop(columns=["Recurred"])
y = df["Recurred"].map({"No": 0, "Yes": 1})

if y.isna().any():
    raise ValueError("Unexpected values in Recurred column")

# --------------------------------------------------
# 3. Split into training and testing data
# --------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y,
)

print("\n--- Train/Test Split ---")
print("Training patients:", len(X_train))
print("Testing patients:", len(X_test))

# --------------------------------------------------
# 4. Preprocess categorical features
# --------------------------------------------------
categorical_features = X.select_dtypes(
    include=["object", "str", "category"]
).columns.tolist()

numeric_features = X.select_dtypes(
    include=["number"]
).columns.tolist()

preprocessor = ColumnTransformer(
    transformers=[
        (
            "categorical",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_features,
        ),
        ("numeric", "passthrough", numeric_features),
    ]
)

# --------------------------------------------------
# 5. Create Decision Tree pipeline
# --------------------------------------------------
pipeline = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        (
            "classifier",
            DecisionTreeClassifier(random_state=42),
        ),
    ]
)

# --------------------------------------------------
# 6. Tune Decision Tree with 5-fold CV
# --------------------------------------------------
param_grid = {
    "classifier__max_depth": [3, 5, 7, None],
    "classifier__min_samples_leaf": [1, 3, 5],
}

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42,
)

grid_search = GridSearchCV(
    estimator=pipeline,
    param_grid=param_grid,
    scoring="f1",
    cv=cv,
    n_jobs=-1,
    refit=True,
)

grid_search.fit(X_train, y_train)

print("\n--- Decision Tree Cross-Validation ---")
print("Best parameters:", grid_search.best_params_)
print(
    "Best average CV recall:",
    f"{grid_search.best_score_:.3f}",
)

# --------------------------------------------------
# 7. Evaluate on held-out test data
# --------------------------------------------------
best_model = grid_search.best_estimator_
y_pred = best_model.predict(X_test)

print("\n--- Decision Tree Test Results ---")
print(f"Accuracy:  {accuracy_score(y_test, y_pred):.3f}")
print(f"Recall:    {recall_score(y_test, y_pred):.3f}")
print(f"Precision: {precision_score(y_test, y_pred, zero_division=0):.3f}")
print(f"F1 Score:  {f1_score(y_test, y_pred):.3f}")

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report:")
print(
    classification_report(
        y_test,
        y_pred,
        target_names=["No Recurrence", "Recurrence"],
        zero_division=0,
    )
)

# --------------------------------------------------
# 8. Show important features
# --------------------------------------------------
fitted_preprocessor = best_model.named_steps["preprocessor"]
fitted_tree = best_model.named_steps["classifier"]

feature_names = fitted_preprocessor.get_feature_names_out()
importances = fitted_tree.feature_importances_

feature_importance = pd.DataFrame(
    {
        "Feature": feature_names,
        "Importance": importances,
    }
).sort_values("Importance", ascending=False)

print("\n--- Top 10 Important Features ---")
print(feature_importance.head(10).to_string(index=False))

print("\nDecision Tree analysis completed successfully!")
