# data_preprocessing.py
#
# All the cleaning/encoding/scaling logic lives here so train_model.py and
# predict.py can both import it. That way a record gets preprocessed the
# exact same way whether it's part of training data or something a user
# typed into the dashboard.
#
# Built around NSL-KDD (KDDTrain+.txt / KDDTest+.txt), which has no header
# row - hence COLUMN_NAMES below. If you swap in a different dataset, update
# COLUMN_NAMES, CATEGORICAL_COLUMNS and ATTACK_CATEGORY_MAP to match it.

import os
import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split

# --------------------------------------------------------------------------
# Dataset schema (NSL-KDD)
# --------------------------------------------------------------------------

# The 41 standard NSL-KDD features + "label" (attack name / normal) +
# "difficulty" (a difficulty score column present in NSL-KDD, not a feature).
COLUMN_NAMES = [
    "duration", "protocol_type", "service", "flag", "src_bytes", "dst_bytes",
    "land", "wrong_fragment", "urgent", "hot", "num_failed_logins",
    "logged_in", "num_compromised", "root_shell", "su_attempted",
    "num_root", "num_file_creations", "num_shells", "num_access_files",
    "num_outbound_cmds", "is_host_login", "is_guest_login", "count",
    "srv_count", "serror_rate", "srv_serror_rate", "rerror_rate",
    "srv_rerror_rate", "same_srv_rate", "diff_srv_rate", "srv_diff_host_rate",
    "dst_host_count", "dst_host_srv_count", "dst_host_same_srv_rate",
    "dst_host_diff_srv_rate", "dst_host_same_src_port_rate",
    "dst_host_srv_diff_host_rate", "dst_host_serror_rate",
    "dst_host_srv_serror_rate", "dst_host_rerror_rate",
    "dst_host_srv_rerror_rate", "label", "difficulty",
]

# Columns that contain text categories rather than numbers.
CATEGORICAL_COLUMNS = ["protocol_type", "service", "flag"]

# Columns that are not model features (identifiers / metadata / target).
NON_FEATURE_COLUMNS = ["label", "difficulty", "attack_category", "binary_label"]

# Mapping from the ~39 specific NSL-KDD attack names to their 4 broad
# attack categories. Anything not found in this dictionary is treated as
# "unknown_attack" so the pipeline never crashes on an unseen label.
ATTACK_CATEGORY_MAP = {
    "normal": "normal",
    # DoS (Denial of Service)
    "back": "dos", "land": "dos", "neptune": "dos", "pod": "dos",
    "smurf": "dos", "teardrop": "dos", "mailbomb": "dos",
    "apache2": "dos", "processtable": "dos", "udpstorm": "dos",
    "worm": "dos",
    # Probe (Surveillance / scanning)
    "ipsweep": "probe", "nmap": "probe", "portsweep": "probe",
    "satan": "probe", "mscan": "probe", "saint": "probe",
    # R2L (Remote to Local)
    "ftp_write": "r2l", "guess_passwd": "r2l", "imap": "r2l",
    "multihop": "r2l", "phf": "r2l", "spy": "r2l",
    "warezclient": "r2l", "warezmaster": "r2l", "xlock": "r2l",
    "xsnoop": "r2l", "snmpgetattack": "r2l", "snmpguess": "r2l",
    "httptunnel": "r2l", "named": "r2l", "sendmail": "r2l",
    "xterm": "r2l",
    # U2R (User to Root)
    "buffer_overflow": "u2r", "loadmodule": "u2r", "perl": "u2r",
    "rootkit": "u2r", "ps": "u2r", "sqlattack": "u2r",
}


def load_dataset(file_path, has_header=False):
    """Load a raw NSL-KDD style file into a DataFrame. Set has_header=True
    only if your file already has a header row - the official NSL-KDD files
    don't, so we assign COLUMN_NAMES ourselves by default."""
    if not os.path.exists(file_path):
        raise FileNotFoundError(
            f"Dataset not found at '{file_path}'.\n"
            "Download the NSL-KDD dataset and place it in data/raw/.\n"
            "See README.md -> 'Dataset' section for download instructions."
        )

    if has_header:
        df = pd.read_csv(file_path)
    else:
        df = pd.read_csv(file_path, names=COLUMN_NAMES)

    return df


def inspect_missing_values(df):
    """Return a Series with the count of missing values per column."""
    return df.isnull().sum()


def clean_data(df):
    """Drop the difficulty column, drop duplicates, fill missing numeric
    values with the median and missing categorical values with the mode."""
    df = df.copy()

    if "difficulty" in df.columns:
        df = df.drop(columns=["difficulty"])

    before = len(df)
    df = df.drop_duplicates()
    removed = before - len(df)
    if removed > 0:
        print(f"Removed {removed} duplicate rows.")

    numeric_cols = df.select_dtypes(include=[np.number]).columns
    for col in numeric_cols:
        if df[col].isnull().any():
            df[col] = df[col].fillna(df[col].median())

    non_numeric_cols = df.select_dtypes(exclude=[np.number]).columns
    for col in non_numeric_cols:
        if df[col].isnull().any():
            mode_value = df[col].mode(dropna=True)
            fill_value = mode_value.iloc[0] if not mode_value.empty else "unknown"
            df[col] = df[col].fillna(fill_value)

    return df


def add_target_labels(df):
    """Adds binary_label (normal/attack) and attack_category (normal, dos,
    probe, r2l, u2r, or unknown_attack) columns based on the raw label
    column. Keeping both lets train_model.py do binary or multiclass."""
    df = df.copy()
    if "label" not in df.columns:
        raise KeyError("Expected a 'label' column in the dataset.")

    # NSL-KDD labels sometimes have a trailing '.' (e.g. "neptune.")
    clean_labels = df["label"].astype(str).str.strip().str.rstrip(".")

    df["binary_label"] = np.where(clean_labels == "normal", "normal", "attack")
    df["attack_category"] = clean_labels.map(ATTACK_CATEGORY_MAP).fillna("unknown_attack")

    return df


def encode_categorical_features(df, categorical_cols=None, encoders=None, fit=True):
    """Label-encode the categorical columns (protocol_type, service, flag
    by default). Pass fit=False with a dict of existing encoders to reuse
    them at prediction time - values never seen during training get mapped
    to an "unseen" bucket instead of blowing up. Returns (df, encoders)."""
    if categorical_cols is None:
        categorical_cols = CATEGORICAL_COLUMNS

    df = df.copy()
    encoders = {} if encoders is None else dict(encoders)

    for col in categorical_cols:
        if col not in df.columns:
            continue

        if fit:
            encoder = LabelEncoder()
            # Add an explicit "unseen" placeholder class so predict-time
            # values that were never seen during training can be encoded
            # safely instead of raising an error.
            known_values = df[col].astype(str).unique().tolist()
            encoder.fit(known_values + ["unseen"])
            encoders[col] = encoder
        else:
            if col not in encoders:
                raise ValueError(
                    f"No fitted encoder found for column '{col}'. "
                    "Pass fit=True to train encoders first."
                )
            encoder = encoders[col]

        known_classes = set(encoder.classes_)
        safe_values = df[col].astype(str).apply(
            lambda v: v if v in known_classes else "unseen"
        )
        df[col] = encoder.transform(safe_values)

    return df, encoders


def split_features_target(df, target_col="binary_label"):
    """Splits into X (features) and y (target), dropping label/metadata
    columns from X automatically."""
    columns_to_drop = [c for c in NON_FEATURE_COLUMNS if c in df.columns]
    X = df.drop(columns=columns_to_drop)
    y = df[target_col]
    return X, y


def scale_features(X_train, X_test=None, scaler=None, fit=True):
    """Standardizes features to zero mean / unit variance. Returns
    (X_train_scaled, X_test_scaled_or_None, scaler)."""
    if fit:
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
    else:
        if scaler is None:
            raise ValueError("A fitted scaler must be provided when fit=False.")
        X_train_scaled = scaler.transform(X_train)

    X_test_scaled = scaler.transform(X_test) if X_test is not None else None

    return X_train_scaled, X_test_scaled, scaler


def save_object(obj, path):
    """Save any Python object (model, encoder, scaler) to disk with joblib."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    joblib.dump(obj, path)


def load_object(path):
    """Load a Python object saved with save_object()."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"Could not find saved object at '{path}'.")
    return joblib.load(path)


def run_preprocessing_pipeline(
    raw_data_path,
    target_col="binary_label",
    test_size=0.2,
    random_state=42,
    save_processed=True,
    processed_dir="data/processed",
):
    """Runs the full pipeline train_model.py needs: load, clean, label,
    encode, split, scale. Returns everything downstream code needs,
    including the feature order (predict.py relies on this matching)."""
    print(f"Loading raw data from '{raw_data_path}'...")
    df = load_dataset(raw_data_path)

    print("Checking for missing values...")
    missing = inspect_missing_values(df)
    total_missing = int(missing.sum())
    print(f"Total missing values found: {total_missing}")

    df = clean_data(df)
    df = add_target_labels(df)

    df, encoders = encode_categorical_features(df, fit=True)

    X, y = split_features_target(df, target_col=target_col)
    feature_names = X.columns.tolist()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    X_train_scaled, X_test_scaled, scaler = scale_features(
        X_train, X_test, fit=True
    )

    if save_processed:
        os.makedirs(processed_dir, exist_ok=True)
        pd.DataFrame(X_train_scaled, columns=feature_names).assign(
            **{target_col: y_train.values}
        ).to_csv(os.path.join(processed_dir, "train_processed.csv"), index=False)
        pd.DataFrame(X_test_scaled, columns=feature_names).assign(
            **{target_col: y_test.values}
        ).to_csv(os.path.join(processed_dir, "test_processed.csv"), index=False)
        print(f"Processed train/test CSV files saved to '{processed_dir}/'.")

    return {
        "X_train": X_train_scaled,
        "X_test": X_test_scaled,
        "y_train": y_train,
        "y_test": y_test,
        "encoders": encoders,
        "scaler": scaler,
        "feature_names": feature_names,
    }
