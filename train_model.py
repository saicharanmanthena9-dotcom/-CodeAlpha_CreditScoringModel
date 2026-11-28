"""Train and evaluate credit-risk classification models on OpenML's German Credit dataset."""
from pathlib import Path
import json
import warnings

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.datasets import fetch_openml
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    precision_score, recall_score, f1_score, roc_auc_score, roc_curve
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "outputs"
MODEL_DIR = ROOT / "models"
RANDOM_STATE = 42
POSITIVE_CLASS = "good"  # The class treated as the positive outcome for evaluation.


def load_dataset():
    """Fetch the public German Credit dataset from OpenML."""
    print("Downloading German Credit dataset from OpenML...")
    dataset = fetch_openml(name="credit-g", version=1, as_frame=True)
    X = dataset.data.copy()
    y = dataset.target.astype(str).str.lower()
    # Normalize target labels defensively.
    y = y.replace({"1": "good", "2": "bad"})
    return X, y


def build_preprocessor(X):
    numeric_features = X.select_dtypes(include=["number"]).columns.tolist()
    categorical_features = X.select_dtypes(exclude=["number"]).columns.tolist()

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    return ColumnTransformer([
        ("numeric", numeric_pipeline, numeric_features),
        ("categorical", categorical_pipeline, categorical_features),
    ])


def main():
    warnings.filterwarnings("ignore", category=FutureWarning)
    OUTPUT_DIR.mkdir(exist_ok=True)
    MODEL_DIR.mkdir(exist_ok=True)

    X, y = load_dataset()
    print(f"Dataset shape: {X.shape}")
    print("Target distribution:")
    print(y.value_counts(normalize=True).round(3))

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
    )

    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=2000, class_weight="balanced", random_state=RANDOM_STATE
        ),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=5, class_weight="balanced", random_state=RANDOM_STATE
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=300, class_weight="balanced",
            random_state=RANDOM_STATE, n_jobs=-1
        ),
    }

    preprocessor = build_preprocessor(X)
    results = []
    fitted_pipelines = {}

    for name, estimator in models.items():
        pipeline = Pipeline([
            ("preprocessor", build_preprocessor(X)),
            ("classifier", estimator),
        ])
        pipeline.fit(X_train, y_train)
        predictions = pipeline.predict(X_test)
        probabilities = pipeline.predict_proba(X_test)
        classes = list(pipeline.named_steps["classifier"].classes_)
        positive_index = classes.index(POSITIVE_CLASS)
        positive_probabilities = probabilities[:, positive_index]

        metrics = {
            "model": name,
            "accuracy": accuracy_score(y_test, predictions),
            "precision_good": precision_score(
                y_test, predictions, pos_label=POSITIVE_CLASS, zero_division=0
            ),
            "recall_good": recall_score(
                y_test, predictions, pos_label=POSITIVE_CLASS, zero_division=0
            ),
            "f1_good": f1_score(
                y_test, predictions, pos_label=POSITIVE_CLASS, zero_division=0
            ),
            "roc_auc_good": roc_auc_score(
                (y_test == POSITIVE_CLASS).astype(int), positive_probabilities
            ),
        }
        results.append(metrics)
        fitted_pipelines[name] = pipeline

        safe_name = name.lower().replace(" ", "_")
        cm = confusion_matrix(y_test, predictions, labels=["bad", "good"])
        plt.figure(figsize=(5, 4))
        sns.heatmap(
            cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=["bad", "good"], yticklabels=["bad", "good"]
        )
        plt.title(f"{name} — Confusion Matrix")
        plt.xlabel("Predicted label")
        plt.ylabel("Actual label")
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / f"{safe_name}_confusion_matrix.png", dpi=150)
        plt.close()

        print(f"\n{name}")
        print(classification_report(y_test, predictions, zero_division=0))

    results_df = pd.DataFrame(results).sort_values("roc_auc_good", ascending=False)
    results_df.to_csv(OUTPUT_DIR / "model_comparison.csv", index=False)
    print("\nModel comparison:")
    print(results_df.to_string(index=False))

    best_name = results_df.iloc[0]["model"]
    best_pipeline = fitted_pipelines[best_name]
    joblib.dump(best_pipeline, MODEL_DIR / "best_credit_scoring_model.joblib")

    # ROC curves for all models, using "good" as the positive class.
    plt.figure(figsize=(7, 5))
    for name, pipeline in fitted_pipelines.items():
        classes = list(pipeline.named_steps["classifier"].classes_)
        probs = pipeline.predict_proba(X_test)[:, classes.index(POSITIVE_CLASS)]
        fpr, tpr, _ = roc_curve((y_test == POSITIVE_CLASS).astype(int), probs)
        auc = roc_auc_score((y_test == POSITIVE_CLASS).astype(int), probs)
        plt.plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})")
    plt.plot([0, 1], [0, 1], linestyle="--", label="Random baseline")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve — Credit Risk Models")
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "roc_curve_comparison.png", dpi=150)
    plt.close()

    summary = {
        "best_model_by_roc_auc": best_name,
        "positive_class": POSITIVE_CLASS,
        "test_size": 0.20,
        "random_state": RANDOM_STATE,
        "metrics": results,
        "important_note": (
            "Educational demonstration only. Not validated or approved for real lending decisions."
        ),
    }
    with open(OUTPUT_DIR / "results_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"\nBest model by ROC-AUC: {best_name}")
    print(f"Saved model: {MODEL_DIR / 'best_credit_scoring_model.joblib'}")
    print(f"Saved reports and plots in: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
