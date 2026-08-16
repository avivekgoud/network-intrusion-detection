# evaluate_model.py
#
# Loads whatever train_model.py saved to models/ and scores it against a
# separate test file (normally NSL-KDD's KDDTest+.txt). Run this after
# train_model.py, not instead of it.
#
#   python -m src.evaluate_model --data data/raw/KDDTest+.txt

import os
import sys
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report,
)

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.data_preprocessing import (
    load_dataset, clean_data, add_target_labels,
    encode_categorical_features, split_features_target,
    scale_features, load_object,
)

MODELS_DIR = "models"
FIGURES_DIR = os.path.join("reports", "figures")


def load_trained_artifacts():
    """Load the model + preprocessing objects saved by train_model.py."""
    model = load_object(os.path.join(MODELS_DIR, "best_model.pkl"))
    encoders = load_object(os.path.join(MODELS_DIR, "label_encoders.pkl"))
    scaler = load_object(os.path.join(MODELS_DIR, "scaler.pkl"))
    feature_names = load_object(os.path.join(MODELS_DIR, "feature_names.pkl"))
    target_col = load_object(os.path.join(MODELS_DIR, "target_column.pkl"))
    return model, encoders, scaler, feature_names, target_col


def prepare_test_data(data_path, encoders, scaler, feature_names, target_col):
    """Same preprocessing steps as training, just with fit=False so we
    reuse the encoders/scaler instead of refitting them on test data."""
    df = load_dataset(data_path)
    df = clean_data(df)
    df = add_target_labels(df)
    df, _ = encode_categorical_features(df, encoders=encoders, fit=False)

    X, y = split_features_target(df, target_col=target_col)
    # Ensure column order matches training exactly.
    X = X[feature_names]

    X_scaled, _, _ = scale_features(X, scaler=scaler, fit=False)
    return X_scaled, y


def main():
    parser = argparse.ArgumentParser(description="Evaluate the saved best model on a test dataset.")
    parser.add_argument("--data", type=str, default="data/raw/KDDTest+.txt",
                         help="Path to the test dataset file.")
    args = parser.parse_args()

    os.makedirs(FIGURES_DIR, exist_ok=True)

    print("Loading trained model and preprocessing objects...")
    model, encoders, scaler, feature_names, target_col = load_trained_artifacts()

    print(f"Loading and preprocessing test data from '{args.data}'...")
    X_test, y_test = prepare_test_data(args.data, encoders, scaler, feature_names, target_col)

    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, average="weighted", zero_division=0)
    recall = recall_score(y_test, y_pred, average="weighted", zero_division=0)
    f1 = f1_score(y_test, y_pred, average="weighted", zero_division=0)
    cm = confusion_matrix(y_test, y_pred)
    report = classification_report(y_test, y_pred, zero_division=0)

    print("\n=== Evaluation Results ===")
    print(f"Accuracy : {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall   : {recall:.4f}")
    print(f"F1-score : {f1:.4f}")
    print("\nClassification Report:")
    print(report)

    labels = sorted(y_test.unique().tolist())
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels)
    plt.title("Confusion Matrix - Held-out Test Set")
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.tight_layout()
    out_path = os.path.join(FIGURES_DIR, "confusion_matrix_test_set.png")
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"\nConfusion matrix saved to '{out_path}'.")


if __name__ == "__main__":
    main()
