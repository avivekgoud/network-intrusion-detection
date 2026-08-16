# predict.py
#
# Loads the saved model + preprocessing objects and classifies new traffic
# records. app.py uses this directly; can also be run standalone:
#
#   python -m src.predict --csv data/raw/sample_records.csv
#
# Reuses the same encode/scale functions from data_preprocessing.py that
# training used, so a new record gets transformed the same way.

import os
import sys
import argparse

import pandas as pd

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.data_preprocessing import (
    encode_categorical_features, scale_features, load_object, COLUMN_NAMES,
)

MODELS_DIR = "models"


def load_prediction_artifacts(models_dir=MODELS_DIR):
    """Load everything needed to make a prediction on new data."""
    model = load_object(os.path.join(models_dir, "best_model.pkl"))
    encoders = load_object(os.path.join(models_dir, "label_encoders.pkl"))
    scaler = load_object(os.path.join(models_dir, "scaler.pkl"))
    feature_names = load_object(os.path.join(models_dir, "feature_names.pkl"))
    target_col = load_object(os.path.join(models_dir, "target_column.pkl"))
    return {
        "model": model,
        "encoders": encoders,
        "scaler": scaler,
        "feature_names": feature_names,
        "target_col": target_col,
    }


def preprocess_for_prediction(df, artifacts):
    """
    Apply the SAME preprocessing used during training to a DataFrame of
    raw (unscaled, un-encoded) network traffic records, then reorder /
    select columns to match the model's expected feature order.
    """
    df = df.copy()

    # Fill in any expected raw feature columns that are missing from the
    # input with a sensible default (0) so the pipeline never crashes on
    # a partially-filled form or CSV.
    expected_raw_cols = [c for c in COLUMN_NAMES if c not in ("label", "difficulty")]
    for col in expected_raw_cols:
        if col not in df.columns:
            df[col] = 0

    df, _ = encode_categorical_features(df, encoders=artifacts["encoders"], fit=False)

    # Keep only the columns the model was trained on, in the correct order.
    X = df[artifacts["feature_names"]]
    X_scaled, _, _ = scale_features(X, scaler=artifacts["scaler"], fit=False)
    return X_scaled


def predict_records(df, artifacts=None):
    """
    Predict the class ('normal'/'attack' or an attack category) for one
    or more raw network traffic records.

    Parameters
    ----------
    df : pandas.DataFrame
        One row per network connection, using the raw NSL-KDD feature
        names as columns (any missing columns default to 0).
    artifacts : dict or None
        Output of load_prediction_artifacts(). Loaded automatically if
        not supplied (useful for one-off calls; pass it in explicitly
        when predicting repeatedly, e.g. in the Streamlit app, to avoid
        reloading the model from disk every time).

    Returns
    -------
    predictions : list[str]
    probabilities : list[dict[str, float]] or None
        Class probability for each prediction, if the model supports it.
    """
    if artifacts is None:
        artifacts = load_prediction_artifacts()

    X_scaled = preprocess_for_prediction(df, artifacts)
    model = artifacts["model"]

    predictions = model.predict(X_scaled).tolist()

    probabilities = None
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X_scaled)
        probabilities = [
            dict(zip(model.classes_, row)) for row in proba
        ]

    return predictions, probabilities


def main():
    parser = argparse.ArgumentParser(description="Predict intrusion labels for records in a CSV file.")
    parser.add_argument("--csv", type=str, required=True,
                         help="Path to a CSV file of raw (unscaled) network traffic records.")
    args = parser.parse_args()

    if not os.path.exists(args.csv):
        raise FileNotFoundError(f"Input file not found: {args.csv}")

    df = pd.read_csv(args.csv)
    artifacts = load_prediction_artifacts()
    predictions, probabilities = predict_records(df, artifacts)

    for i, pred in enumerate(predictions):
        confidence = ""
        if probabilities is not None:
            confidence = f" (confidence: {max(probabilities[i].values()):.2%})"
        label = "INTRUSION" if pred != "normal" else "NORMAL"
        print(f"Record {i + 1}: Prediction = {label} [{pred}]{confidence}")


if __name__ == "__main__":
    main()
