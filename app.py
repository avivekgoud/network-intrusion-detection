"""
app.py

Streamlit dashboard for the Network Intrusion Detection System project.

Run with:
    streamlit run app.py

This app reads the model, preprocessing objects, metrics and figures that
were produced by src/train_model.py — it does not train anything itself.
If those files don't exist yet, the relevant sections show clear
instructions instead of crashing.
"""

import os
import json

import pandas as pd
import streamlit as st
from PIL import Image

from src.data_preprocessing import (
    load_dataset, clean_data, add_target_labels, CATEGORICAL_COLUMNS,
)
from src.predict import load_prediction_artifacts, predict_records

MODELS_DIR = "models"
FIGURES_DIR = os.path.join("reports", "figures")
METRICS_PATH = os.path.join("reports", "metrics.json")

st.set_page_config(
    page_title="Network Intrusion Detection System",
    layout="wide",
)


# --------------------------------------------------------------------------
# Cached loaders
# --------------------------------------------------------------------------

@st.cache_resource
def get_artifacts():
    """Load trained model + preprocessing objects (cached across reruns)."""
    try:
        return load_prediction_artifacts(MODELS_DIR)
    except FileNotFoundError:
        return None


@st.cache_data
def get_metrics():
    if not os.path.exists(METRICS_PATH):
        return None
    with open(METRICS_PATH, "r") as f:
        return json.load(f)


def show_figure(filename, caption=None):
    path = os.path.join(FIGURES_DIR, filename)
    if os.path.exists(path):
        st.image(Image.open(path), caption=caption, use_container_width=True)
        return True
    return False


# --------------------------------------------------------------------------
# Sidebar navigation
# --------------------------------------------------------------------------

st.title("Network Intrusion Detection System")
st.caption("Machine Learning-based classification of network traffic as NORMAL or an INTRUSION.")

section = st.sidebar.radio(
    "Navigate",
    [
        "Project Overview",
        "Dataset Statistics",
        "Model Performance",
        "Confusion Matrix",
        "Feature Importance",
        "Prediction",
    ],
)

artifacts = get_artifacts()
metrics = get_metrics()

if artifacts is None:
    st.sidebar.warning(
        "No trained model found.\n\n"
        "Run the training pipeline first:\n\n"
        "`python -m src.train_model --data data/raw/KDDTrain+.txt`"
    )

# --------------------------------------------------------------------------
# 1. Project Overview
# --------------------------------------------------------------------------

if section == "Project Overview":
    st.header("Project Overview")
    st.markdown(
        """
        This dashboard is part of an educational, defensive cybersecurity
        project: a **Network Intrusion Detection System (NIDS)** built with
        classical machine learning models trained on the **NSL-KDD**
        network traffic dataset.

        **What it does**
        - Classifies network connection records as **NORMAL** or an **INTRUSION**
          (and optionally by attack category: DoS, Probe, R2L, U2R).
        - Compares four ML models — Logistic Regression, Decision Tree,
          Random Forest, and Support Vector Machine — and automatically
          selects the best one based on F1-score.
        - Lets you try predictions on your own traffic records, either
          typed in manually or uploaded as a CSV file.

        **How to reproduce results**
        1. Download the NSL-KDD dataset (see `README.md`).
        2. `python -m src.train_model --data data/raw/KDDTrain+.txt`
        3. `python -m src.evaluate_model --data data/raw/KDDTest+.txt`
        4. `streamlit run app.py`
        """
    )
    if metrics:
        st.success(f"Currently loaded model: **{metrics['best_model']}** "
                    f"(selected automatically based on F1-score).")

# --------------------------------------------------------------------------
# 2. Dataset Statistics
# --------------------------------------------------------------------------

elif section == "Dataset Statistics":
    st.header("Dataset Statistics")

    default_path = "data/raw/KDDTrain+.txt"
    data_path = st.text_input("Path to a dataset file to summarize:", value=default_path)

    if os.path.exists(data_path):
        try:
            df = add_target_labels(clean_data(load_dataset(data_path)))
            col1, col2, col3 = st.columns(3)
            col1.metric("Total Records", f"{len(df):,}")
            col2.metric("Normal Traffic", f"{(df['binary_label'] == 'normal').sum():,}")
            col3.metric("Attack Traffic", f"{(df['binary_label'] == 'attack').sum():,}")

            st.subheader("Attack Category Breakdown")
            st.dataframe(df["attack_category"].value_counts().rename("count"))

            st.subheader("Sample Records")
            st.dataframe(df.head(10))
        except Exception as e:
            st.error(f"Could not read/summarize dataset: {e}")
    else:
        st.info(
            f"No dataset found at `{data_path}`. Download NSL-KDD and place it in "
            "`data/raw/` (see README.md), or point this field at your own file."
        )

    st.subheader("Precomputed Distribution Charts")
    c1, c2 = st.columns(2)
    with c1:
        if not show_figure("normal_vs_attack.png", "Normal vs Attack Traffic"):
            st.caption("Run training to generate this chart.")
    with c2:
        if not show_figure("attack_type_distribution.png", "Attack Type Distribution"):
            st.caption("Run training to generate this chart.")

# --------------------------------------------------------------------------
# 3. Model Performance
# --------------------------------------------------------------------------

elif section == "Model Performance":
    st.header("Model Performance")

    if metrics is None:
        st.warning("No metrics found yet. Run `python -m src.train_model` first.")
    else:
        results_df = pd.DataFrame(metrics["results"])
        st.markdown(f"**Classification type:** `{metrics['target_type']}` "
                    f"(target column: `{metrics['target_column']}`)")
        st.dataframe(
            results_df.style.format({
                "accuracy": "{:.4f}", "precision": "{:.4f}",
                "recall": "{:.4f}", "f1_score": "{:.4f}",
            }),
            use_container_width=True,
        )
        st.success(f"Best model (highest F1-score): **{metrics['best_model']}**")
        show_figure("model_comparison.png", "Model Performance Comparison")

# --------------------------------------------------------------------------
# 4. Confusion Matrix
# --------------------------------------------------------------------------

elif section == "Confusion Matrix":
    st.header("Confusion Matrix")

    if metrics is None:
        st.warning("No trained models found yet. Run `python -m src.train_model` first.")
    else:
        model_files = {
            name: f"confusion_matrix_{name.lower().replace(' ', '_')}.png"
            for name in [r["model"] for r in metrics["results"]]
        }
        chosen = st.selectbox("Select a model", list(model_files.keys()))
        if not show_figure(model_files[chosen], f"Confusion Matrix - {chosen}"):
            st.info("Figure not found. Re-run training to regenerate it.")

        st.markdown("---")
        st.caption(
            "Held-out test set confusion matrix (from src/evaluate_model.py), if available:"
        )
        show_figure("confusion_matrix_test_set.png", "Confusion Matrix - Held-out Test Set")

# --------------------------------------------------------------------------
# 5. Feature Importance
# --------------------------------------------------------------------------

elif section == "Feature Importance":
    st.header("Feature Importance")
    st.caption("Only available for tree-based models (Decision Tree / Random Forest).")

    shown = show_figure("feature_importance.png", "Top Feature Importances - Best Model")
    if not shown:
        shown = show_figure(
            "feature_importance_random_forest.png",
            "Top Feature Importances - Random Forest (reference model)",
        )
    if not shown:
        st.info(
            "No feature importance chart found. This appears automatically after "
            "training if the best model (or Random Forest) is tree-based."
        )

# --------------------------------------------------------------------------
# 6. Prediction
# --------------------------------------------------------------------------

elif section == "Prediction":
    st.header("Predict: Normal or Intrusion?")

    if artifacts is None:
        st.error("No trained model available. Run `python -m src.train_model` first.")
    else:
        tab1, tab2 = st.tabs(["Manual Entry", "Upload CSV"])

        # ---- Manual entry: a simplified, beginner-friendly subset of the
        # most influential NSL-KDD features. Any feature not shown here
        # defaults to 0, which predict.py handles automatically.
        with tab1:
            st.caption(
                "Enter values for the key connection features below. "
                "Fields not shown use a default value of 0."
            )
            col1, col2 = st.columns(2)

            with col1:
                protocol_type = st.selectbox("Protocol type", ["tcp", "udp", "icmp"])
                service = st.text_input("Service (e.g. http, ftp, smtp, private)", value="http")
                flag = st.selectbox("Connection flag", ["SF", "S0", "REJ", "RSTR", "RSTO", "SH"])
                duration = st.number_input("Duration (seconds)", min_value=0, value=0)
                src_bytes = st.number_input("Source bytes", min_value=0, value=0)
                dst_bytes = st.number_input("Destination bytes", min_value=0, value=0)

            with col2:
                count = st.number_input("Connections to same host (count)", min_value=0, value=1)
                srv_count = st.number_input("Connections to same service (srv_count)", min_value=0, value=1)
                logged_in = st.selectbox("Logged in successfully?", [1, 0])
                serror_rate = st.slider("SYN error rate (serror_rate)", 0.0, 1.0, 0.0)
                same_srv_rate = st.slider("Same service rate (same_srv_rate)", 0.0, 1.0, 1.0)
                dst_host_count = st.number_input("dst_host_count", min_value=0, value=1)

            if st.button("Predict", type="primary"):
                record = pd.DataFrame([{
                    "protocol_type": protocol_type,
                    "service": service,
                    "flag": flag,
                    "duration": duration,
                    "src_bytes": src_bytes,
                    "dst_bytes": dst_bytes,
                    "count": count,
                    "srv_count": srv_count,
                    "logged_in": logged_in,
                    "serror_rate": serror_rate,
                    "same_srv_rate": same_srv_rate,
                    "dst_host_count": dst_host_count,
                }])

                try:
                    preds, probs = predict_records(record, artifacts)
                    pred = preds[0]
                    is_attack = pred != "normal"
                    label = "INTRUSION" if is_attack else "NORMAL"

                    if is_attack:
                        st.error(f"**Prediction: {label}**  (predicted class: `{pred}`)")
                    else:
                        st.success(f"**Prediction: {label}**")

                    if probs is not None:
                        st.write("Prediction confidence:")
                        st.bar_chart(pd.Series(probs[0]))
                except Exception as e:
                    st.error(f"Prediction failed: {e}")

        # ---- CSV upload for batch predictions
        with tab2:
            st.caption(
                "Upload a CSV with raw NSL-KDD-style columns (protocol_type, service, "
                "flag, duration, src_bytes, ... ). Missing columns default to 0."
            )
            uploaded_file = st.file_uploader("Upload CSV file", type=["csv"])

            if uploaded_file is not None:
                try:
                    input_df = pd.read_csv(uploaded_file)
                    preds, probs = predict_records(input_df, artifacts)

                    result_df = input_df.copy()
                    result_df["prediction"] = preds
                    result_df["result"] = [
                        "INTRUSION" if p != "normal" else "NORMAL" for p in preds
                    ]
                    if probs is not None:
                        result_df["confidence"] = [max(p.values()) for p in probs]

                    st.dataframe(result_df)
                    st.download_button(
                        "Download predictions as CSV",
                        result_df.to_csv(index=False).encode("utf-8"),
                        file_name="predictions.csv",
                        mime="text/csv",
                    )
                except Exception as e:
                    st.error(f"Could not process file: {e}")

st.sidebar.markdown("---")
st.sidebar.caption("Educational project for defensive network security analysis.")
