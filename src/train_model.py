# train_model.py
#
# Trains Logistic Regression, Decision Tree, Random Forest, and SVM on
# NSL-KDD, compares them, and saves whichever one wins on F1-score along
# with the encoders/scaler it needs at prediction time.
#
#   python -m src.train_model --data data/raw/KDDTrain+.txt
#
# flags: --target {binary,multiclass}, --test-size FLOAT, --quick (subsample
# for a fast run while you're testing that everything works)

import os
import sys
import argparse
import json
import time

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # do not require a display / GUI backend
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report,
)

# Allow running as both "python src/train_model.py" and "python -m src.train_model"
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.data_preprocessing import run_preprocessing_pipeline, save_object

MODELS_DIR = "models"
FIGURES_DIR = os.path.join("reports", "figures")
REPORTS_DIR = "reports"


def get_models(random_state=42):
    """Return a dictionary of model name -> untrained scikit-learn estimator."""
    return {
        "Logistic Regression": LogisticRegression(
            max_iter=1000, random_state=random_state
        ),
        "Decision Tree": DecisionTreeClassifier(random_state=random_state),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, random_state=random_state, n_jobs=-1
        ),
        # probability=True so we can show confidence in the dashboard, but
        # it does slow SVC down noticeably on bigger datasets
        "Support Vector Machine": SVC(
            kernel="rbf", probability=True, random_state=random_state
        ),
    }


def evaluate_model(model, X_test, y_test, average="weighted"):
    """Computes accuracy/precision/recall/F1 for a fitted model. Using
    average="weighted" so this works whether the target is binary or
    multiclass without changing the call site."""
    y_pred = model.predict(X_test)

    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, average=average, zero_division=0),
        "recall": recall_score(y_test, y_pred, average=average, zero_division=0),
        "f1_score": f1_score(y_test, y_pred, average=average, zero_division=0),
    }
    cm = confusion_matrix(y_test, y_pred)
    report = classification_report(y_test, y_pred, zero_division=0)

    return metrics, cm, report, y_pred


def plot_class_distribution(df, target_col, save_path):
    """Bar chart of the target class distribution (e.g. normal vs attack)."""
    plt.figure(figsize=(7, 5))
    order = df[target_col].value_counts().index
    sns.countplot(x=df[target_col], order=order, hue=df[target_col], legend=False, palette="viridis")
    plt.title(f"Traffic Distribution: {target_col}")
    plt.xlabel(target_col)
    plt.ylabel("Number of Records")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def plot_confusion_matrix(cm, labels, model_name, save_path):
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels)
    plt.title(f"Confusion Matrix - {model_name}")
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def plot_model_comparison(results_df, save_path):
    plt.figure(figsize=(9, 5))
    plot_df = results_df.melt(
        id_vars="model", value_vars=["accuracy", "precision", "recall", "f1_score"],
        var_name="metric", value_name="score",
    )
    sns.barplot(data=plot_df, x="model", y="score", hue="metric")
    plt.title("Model Performance Comparison")
    plt.ylim(0, 1.05)
    plt.xticks(rotation=15, ha="right")
    plt.legend(title="Metric", bbox_to_anchor=(1.02, 1), loc="upper left")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def plot_feature_importance(model, feature_names, save_path, top_n=15):
    """Only meaningful for tree-based models that expose feature_importances_."""
    if not hasattr(model, "feature_importances_"):
        return False

    importances = pd.Series(model.feature_importances_, index=feature_names)
    importances = importances.sort_values(ascending=False).head(top_n)

    plt.figure(figsize=(8, 6))
    sns.barplot(x=importances.values, y=importances.index, hue=importances.index, legend=False, palette="crest")
    plt.title("Top Feature Importances")
    plt.xlabel("Importance")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    return True


def main():
    parser = argparse.ArgumentParser(description="Train and compare intrusion detection models.")
    parser.add_argument("--data", type=str, default="data/raw/KDDTrain+.txt",
                         help="Path to the raw dataset file.")
    parser.add_argument("--target", type=str, choices=["binary", "multiclass"], default="binary",
                         help="binary = normal vs attack, multiclass = attack category.")
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--quick", action="store_true",
                         help="Use a random 20%% subsample for a fast smoke-test run.")
    # TODO: add --model-out so people can pick a custom save path instead of models/
    args = parser.parse_args()

    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(FIGURES_DIR, exist_ok=True)
    os.makedirs(REPORTS_DIR, exist_ok=True)

    target_col = "binary_label" if args.target == "binary" else "attack_category"

    # ------------------------------------------------------------------
    # 1. Preprocess data (shared with predict.py for consistency)
    # ------------------------------------------------------------------
    pipeline_output = run_preprocessing_pipeline(
        raw_data_path=args.data,
        target_col=target_col,
        test_size=args.test_size,
    )

    X_train, X_test = pipeline_output["X_train"], pipeline_output["X_test"]
    y_train, y_test = pipeline_output["y_train"], pipeline_output["y_test"]
    encoders, scaler = pipeline_output["encoders"], pipeline_output["scaler"]
    feature_names = pipeline_output["feature_names"]

    if args.quick:
        rng = np.random.RandomState(42)
        idx = rng.choice(len(X_train), size=max(500, int(len(X_train) * 0.2)), replace=False)
        X_train, y_train = X_train[idx], y_train.iloc[idx]
        print(f"[--quick] Subsampled training set to {len(X_train)} rows.")

    # For visualizing raw class distribution, reload the labeled (unscaled) data once
    from src.data_preprocessing import load_dataset, clean_data, add_target_labels
    raw_df = add_target_labels(clean_data(load_dataset(args.data)))
    plot_class_distribution(raw_df, "binary_label", os.path.join(FIGURES_DIR, "normal_vs_attack.png"))
    plot_class_distribution(raw_df, "attack_category", os.path.join(FIGURES_DIR, "attack_type_distribution.png"))

    # ------------------------------------------------------------------
    # 2. Train and evaluate each model
    # ------------------------------------------------------------------
    models = get_models()
    results = []
    fitted_models = {}
    predictions = {}

    class_labels = sorted(y_train.unique().tolist())

    for name, model in models.items():
        print(f"\nTraining {name} ...")
        start = time.time()
        model.fit(X_train, y_train)
        elapsed = time.time() - start
        print(f"  done in {elapsed:.1f}s")

        metrics, cm, report, y_pred = evaluate_model(model, X_test, y_test)
        print(f"  Accuracy={metrics['accuracy']:.4f}  Precision={metrics['precision']:.4f}  "
              f"Recall={metrics['recall']:.4f}  F1={metrics['f1_score']:.4f}")

        fitted_models[name] = model
        predictions[name] = (cm, report)
        results.append({"model": name, "train_time_seconds": round(elapsed, 2), **metrics})

        plot_confusion_matrix(
            cm, class_labels, name,
            os.path.join(FIGURES_DIR, f"confusion_matrix_{name.lower().replace(' ', '_')}.png"),
        )

    results_df = pd.DataFrame(results).sort_values("f1_score", ascending=False).reset_index(drop=True)
    print("\n=== Model Comparison (sorted by F1-score) ===")
    print(results_df.to_string(index=False))

    plot_model_comparison(results_df, os.path.join(FIGURES_DIR, "model_comparison.png"))

    # ------------------------------------------------------------------
    # 3. Select the best model based on actual F1-score results
    # ------------------------------------------------------------------
    best_model_name = results_df.iloc[0]["model"]
    best_model = fitted_models[best_model_name]
    print(f"\nBest model selected: {best_model_name} "
          f"(F1-score={results_df.iloc[0]['f1_score']:.4f})")

    feature_importance_saved = plot_feature_importance(
        best_model, feature_names, os.path.join(FIGURES_DIR, "feature_importance.png")
    )
    if not feature_importance_saved:
        # Still show importance from Random Forest if it wasn't the winner,
        # purely as an additional exploratory chart (clearly labeled).
        if "Random Forest" in fitted_models:
            plot_feature_importance(
                fitted_models["Random Forest"], feature_names,
                os.path.join(FIGURES_DIR, "feature_importance_random_forest.png"),
            )

    # ------------------------------------------------------------------
    # 4. Save best model + preprocessing objects + metrics
    # ------------------------------------------------------------------
    save_object(best_model, os.path.join(MODELS_DIR, "best_model.pkl"))
    save_object(encoders, os.path.join(MODELS_DIR, "label_encoders.pkl"))
    save_object(scaler, os.path.join(MODELS_DIR, "scaler.pkl"))
    save_object(feature_names, os.path.join(MODELS_DIR, "feature_names.pkl"))
    save_object(target_col, os.path.join(MODELS_DIR, "target_column.pkl"))

    metrics_output = {
        "target_type": args.target,
        "target_column": target_col,
        "best_model": best_model_name,
        "results": results_df.to_dict(orient="records"),
    }
    with open(os.path.join(REPORTS_DIR, "metrics.json"), "w") as f:
        json.dump(metrics_output, f, indent=2)

    with open(os.path.join(REPORTS_DIR, "classification_reports.txt"), "w") as f:
        for name, (cm, report) in predictions.items():
            f.write(f"=== {name} ===\n{report}\n\n")

    print(f"\nSaved best model ('{best_model_name}') and preprocessing objects to '{MODELS_DIR}/'.")
    print(f"Saved metrics to '{REPORTS_DIR}/metrics.json' and figures to '{FIGURES_DIR}/'.")


if __name__ == "__main__":
    main()
