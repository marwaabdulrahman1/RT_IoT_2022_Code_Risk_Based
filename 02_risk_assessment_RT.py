
# ============================================================
# METHODOLOGY
# ---------------------
# 1. Reproduce the Step-5 RT-IoT2022 cleaning and MI Top-10.
# 2. Preserve the original stratified 80/20 holdout test set.
# 3. Split the 94,337-record training partition into:
#       - 75,469 sub-training records
#       - 18,868 threshold-validation records
# 4. Fit a Random Forest + isotonic calibration on the
#    75,469 sub-training records using 5-fold CV with
#    CalibratedClassifierCV(ensemble=False). This uses
#    out-of-fold predictions for calibration and then trains
#    the final RF on the sub-training data.
# 5. Use the separate 18,868 validation records only for
#    calibration-quality reporting and policy/threshold
#    selection.
# 6. Threshold candidates are derived from the actual
#    calibrated validation risk-score distribution rather
#    than an integer 0..100 grid.
# 7. The 23,585-record holdout test set is used only for the
#    final independent evaluation.
#
# RF configuration preserved from the RT Step-5 implementation:
#       n_estimators = 100
#       class_weight = "balanced"
#       random_state = 42
#       n_jobs = -1
#
# IMPORTANT:
# Actual attack type/family columns in the final output are
# evaluation/audit information only. They must NOT be used as
# ground-truth runtime inputs by Step 7.
# ============================================================

import json
import os
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import mutual_info_classif
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder

warnings.filterwarnings("ignore")


# ============================================================
# 0. CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

DATASET_PATH = BASE_DIR / "RT_IOT2022.csv"
OUTPUT_DIR = BASE_DIR / "Step6_RT_Risk_Assessment_Results"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42

N_ESTIMATORS = 100
CLASS_WEIGHT = "balanced"
N_JOBS = -1

CALIBRATION_FOLDS = 5

# Maximum tolerable attack miss rate during threshold selection.
MAX_ATTACK_MISS_RATE = 0.0025  # 0.25%

# Operational cost weights used by the explicit threshold policy.
MEDIUM_COST = 1.0
HIGH_COST = 1.5

# LOW-region second-stage review boundary.
SECOND_STAGE_FRACTION = 0.50

# Uncertainty analysis.
BOOTSTRAP_REPETITIONS = 500

# Benign-dominant operational scenarios.
BENIGN_DOMINANT_SCENARIOS = {
    "90_10": 0.90,
    "95_5": 0.95,
    "99_1": 0.99,
}

# RT-IoT2022 normal traffic classes established in RT-Step 5.
NORMAL_CLASSES = {
    "Thing_Speak",
    "MQTT_Publish",
    "Wipro_bulb",
}

NORMAL_ID = 0
ATTACK_ID = 1

# Final Step-5 MI Top-10, represented using the original
# RT-IoT2022 feature names. The encoder may expose numerical
# passthrough features as "remainder__<name>".
EXPECTED_MI_TOP10 = [
    "fwd_pkts_payload.avg",
    "fwd_pkts_payload.max",
    "fwd_subflow_bytes",
    "flow_pkts_payload.tot",
    "flow_pkts_payload.std",
    "fwd_pkts_payload.tot",
    "bwd_subflow_bytes",
    "flow_iat.min",
    "flow_pkts_payload.max",
    "flow_pkts_payload.avg",
]


# ============================================================
# 1. UTILITY FUNCTIONS
# ============================================================

def section(title):
    print("\n" + "=" * 100)
    print(title)
    print("=" * 100)


def save_csv(df, filename):
    path = OUTPUT_DIR / filename
    df.to_csv(path, index=False)
    return path


def save_json(obj, filename):
    path = OUTPUT_DIR / filename
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=str)
    return path


def make_one_hot_encoder():
    # Compatibility with newer and older scikit-learn versions.
    try:
        return OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=False,
        )
    except TypeError:
        return OneHotEncoder(
            handle_unknown="ignore",
            sparse=False,
        )


def make_calibrated_rf():
    rf = RandomForestClassifier(
        n_estimators=N_ESTIMATORS,
        class_weight=CLASS_WEIGHT,
        random_state=RANDOM_STATE,
        n_jobs=N_JOBS,
    )

    # sklearn >= 1.2
    try:
        calibrated = CalibratedClassifierCV(
            estimator=rf,
            method="isotonic",
            cv=CALIBRATION_FOLDS,
            ensemble=False,
            n_jobs=N_JOBS,
        )
    except TypeError:
        # Compatibility with older sklearn releases.
        calibrated = CalibratedClassifierCV(
            base_estimator=rf,
            method="isotonic",
            cv=CALIBRATION_FOLDS,
            ensemble=False,
            n_jobs=N_JOBS,
        )

    return calibrated


def normalize_feature_name(name):
    name = str(name)
    if "__" in name:
        name = name.split("__", 1)[1]
    return name


def get_attack_probability(model, X):
    probabilities = model.predict_proba(X)
    classes = list(model.classes_)

    if ATTACK_ID not in classes:
        raise ValueError(
            f"Attack label {ATTACK_ID} was not found in model classes: {classes}"
        )

    return probabilities[:, classes.index(ATTACK_ID)]


def expected_calibration_error(y_true, probabilities, n_bins=20):
    y_true = np.asarray(y_true, dtype=float)
    probabilities = np.clip(
        np.asarray(probabilities, dtype=float),
        0.0,
        1.0,
    )

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0

    for i in range(n_bins):
        if i == n_bins - 1:
            mask = (
                (probabilities >= edges[i])
                & (probabilities <= edges[i + 1])
            )
        else:
            mask = (
                (probabilities >= edges[i])
                & (probabilities < edges[i + 1])
            )

        if not np.any(mask):
            continue

        confidence = probabilities[mask].mean()
        observed_frequency = y_true[mask].mean()

        ece += (
            np.sum(mask) / len(y_true)
        ) * abs(
            observed_frequency - confidence
        )

    return float(ece)


def risk_score_from_probability(probability):
    return np.clip(
        np.asarray(probability, dtype=float) * 100.0,
        0.0,
        100.0,
    )


def assign_risk_level(scores, low_threshold, high_threshold):
    scores = np.asarray(scores, dtype=float)

    return np.select(
        [
            scores < low_threshold,
            scores < high_threshold,
        ],
        [
            "LOW",
            "MEDIUM",
        ],
        default="HIGH",
    )


def calculate_risk_metrics(y_true, risk_levels):
    y_true = np.asarray(y_true)
    risk_levels = np.asarray(risk_levels)

    normal_mask = y_true == NORMAL_ID
    attack_mask = y_true == ATTACK_ID

    total_normal = int(normal_mask.sum())
    total_attack = int(attack_mask.sum())

    attack_low = int(
        np.sum(attack_mask & (risk_levels == "LOW"))
    )
    attack_medium = int(
        np.sum(attack_mask & (risk_levels == "MEDIUM"))
    )
    attack_high = int(
        np.sum(attack_mask & (risk_levels == "HIGH"))
    )

    normal_low = int(
        np.sum(normal_mask & (risk_levels == "LOW"))
    )
    normal_medium = int(
        np.sum(normal_mask & (risk_levels == "MEDIUM"))
    )
    normal_high = int(
        np.sum(normal_mask & (risk_levels == "HIGH"))
    )

    return {
        "Total": int(len(y_true)),
        "Normal": total_normal,
        "Attack": total_attack,
        "Attack_LOW": attack_low,
        "Attack_MEDIUM": attack_medium,
        "Attack_HIGH": attack_high,
        "Normal_LOW": normal_low,
        "Normal_MEDIUM": normal_medium,
        "Normal_HIGH": normal_high,
        "Attack_Miss_Rate": (
            attack_low / total_attack
            if total_attack > 0
            else np.nan
        ),
        "Normal_HIGH_FPR": (
            normal_high / total_normal
            if total_normal > 0
            else np.nan
        ),
        "Normal_MEDIUM_Rate": (
            normal_medium / total_normal
            if total_normal > 0
            else np.nan
        ),
        "Normal_LOW_Rate": (
            normal_low / total_normal
            if total_normal > 0
            else np.nan
        ),
        "HIGH_Precision": (
            attack_high / (attack_high + normal_high)
            if (attack_high + normal_high) > 0
            else np.nan
        ),
        "HIGH_Recall": (
            attack_high / total_attack
            if total_attack > 0
            else np.nan
        ),
    }


def choose_thresholds(
    y_validation,
    validation_risk_score,
    medium_cost=MEDIUM_COST,
    high_cost=HIGH_COST,
    max_attack_miss=MAX_ATTACK_MISS_RATE,
):
    """
    Search actual calibrated validation-score boundaries.

    This deliberately does NOT use:
        range(1, 101)

    Candidate boundaries are midpoints between consecutive
    observed calibrated validation risk scores, plus 0 and 100.
    The selected policy must:
      1. satisfy attack miss <= max_attack_miss;
      2. contain at least one HIGH observation;
      3. minimize the explicit operational cost.
    """
    scores = np.asarray(validation_risk_score, dtype=float)
    y_validation = np.asarray(y_validation)

    unique_scores = np.unique(
        np.round(scores, 8)
    )

    if len(unique_scores) == 0:
        raise RuntimeError(
            "No validation risk scores are available."
        )

    candidates = [0.0]

    for left, right in zip(
        unique_scores[:-1],
        unique_scores[1:],
    ):
        candidates.append(
            (float(left) + float(right)) / 2.0
        )

    candidates.extend(
        [
            float(unique_scores[-1]),
            100.0,
        ]
    )

    candidates = np.unique(
        np.clip(
            np.asarray(candidates, dtype=float),
            0.0,
            100.0,
        )
    )

    results = []

    for low_threshold in candidates:
        for high_threshold in candidates:

            if high_threshold <= low_threshold:
                continue

            levels = assign_risk_level(
                scores,
                low_threshold,
                high_threshold,
            )

            metrics = calculate_risk_metrics(
                y_validation,
                levels,
            )

            attack_miss = metrics["Attack_Miss_Rate"]

            if (
                not np.isfinite(attack_miss)
                or attack_miss > max_attack_miss
            ):
                continue

            high_count = int(
                np.sum(levels == "HIGH")
            )

            if high_count == 0:
                continue

            benign_medium_rate = metrics[
                "Normal_MEDIUM_Rate"
            ]
            benign_high_rate = metrics[
                "Normal_HIGH_FPR"
            ]

            operational_cost = (
                medium_cost * benign_medium_rate
                + high_cost * benign_high_rate
            )

            results.append(
                {
                    "Selected_LOW": float(low_threshold),
                    "Selected_HIGH": float(high_threshold),
                    "Attack_Miss_Rate": float(attack_miss),
                    "Benign_LOW_Rate": float(
                        metrics["Normal_LOW_Rate"]
                    ),
                    "Benign_MEDIUM_Rate": float(
                        benign_medium_rate
                    ),
                    "Benign_HIGH_FPR": float(
                        benign_high_rate
                    ),
                    "HIGH_Count": high_count,
                    "Operational_Cost": float(
                        operational_cost
                    ),
                }
            )

    if not results:
        raise RuntimeError(
            "No threshold pair satisfies the attack-miss constraint."
        )

    return (
        pd.DataFrame(results)
        .sort_values(
            by=[
                "Operational_Cost",
                "Attack_Miss_Rate",
                "Selected_HIGH",
                "Selected_LOW",
            ]
        )
        .reset_index(drop=True)
    )


def bootstrap_metric(
    y_true,
    risk_levels,
    repetitions=500,
    seed=42,
):
    rng = np.random.default_rng(seed)

    y_true = np.asarray(y_true)
    risk_levels = np.asarray(risk_levels)

    attack_indices = np.where(
        y_true == ATTACK_ID
    )[0]
    normal_indices = np.where(
        y_true == NORMAL_ID
    )[0]

    attack_miss_values = []
    normal_high_values = []
    precision_values = []
    recall_values = []

    for _ in range(repetitions):
        attack_sample = rng.choice(
            attack_indices,
            size=len(attack_indices),
            replace=True,
        )

        normal_sample = rng.choice(
            normal_indices,
            size=len(normal_indices),
            replace=True,
        )

        indices = np.concatenate(
            [
                attack_sample,
                normal_sample,
            ]
        )

        metrics = calculate_risk_metrics(
            y_true[indices],
            risk_levels[indices],
        )

        attack_miss_values.append(
            metrics["Attack_Miss_Rate"]
        )
        normal_high_values.append(
            metrics["Normal_HIGH_FPR"]
        )
        precision_values.append(
            metrics["HIGH_Precision"]
        )
        recall_values.append(
            metrics["HIGH_Recall"]
        )

    def ci(values):
        return (
            float(np.percentile(values, 2.5)),
            float(np.percentile(values, 97.5)),
        )

    return {
        "Attack_Miss_Rate": ci(attack_miss_values),
        "Normal_HIGH_FPR": ci(normal_high_values),
        "HIGH_Precision": ci(precision_values),
        "HIGH_Recall": ci(recall_values),
    }


def attack_family(attack_type):
    """
    Evaluation-only grouping of the original RT-IoT2022
    Attack_type labels. This does not affect binary risk
    scoring or threshold selection.
    """
    name = str(attack_type)

    if name in NORMAL_CLASSES:
        return "BENIGN"

    upper = name.upper()

    if "ARP" in upper:
        return "SPOOFING_MITM"

    if "NMAP" in upper:
        return "RECONNAISSANCE"

    if (
        "DOS" in upper
        or "DDOS" in upper
        or "SLOWLORIS" in upper
    ):
        return "DOS_DDOS"

    if (
        "BRUTE" in upper
        or "SSH" in upper
        or "METASPLOIT" in upper
    ):
        return "BRUTE_FORCE"

    return "UNKNOWN"


# ============================================================
# STEP 6.1 — VERIFY DATASET
# ============================================================

section(
    "STEP 6.1: VERIFYING RT-IoT2022 DATASET"
)

if not DATASET_PATH.exists():
    raise FileNotFoundError(
        f"RT-IoT2022 dataset not found:\n{DATASET_PATH}"
    )

print("Dataset found:", DATASET_PATH)


# ============================================================
# STEP 6.2 — LOAD ORIGINAL DATA
# ============================================================

section(
    "STEP 6.2: LOADING ORIGINAL RT-IoT2022 DATA"
)

df = pd.read_csv(DATASET_PATH)

print("Original shape:", df.shape)

if "Attack_type" not in df.columns:
    raise KeyError(
        "Expected target column 'Attack_type' was not found."
    )


# ============================================================
# STEP 6.3 — REPRODUCE STEP-5 CLEANING
# ============================================================

section(
    "STEP 6.3: REPRODUCING RT STEP 5 DATA CLEANING"
)

if "Unnamed: 0" in df.columns:
    before = len(df)
    df = df.drop(columns=["Unnamed: 0"])
    print("Removed Unnamed: 0:", before - len(df))
else:
    print("Removed Unnamed: 0: 0")

before = len(df)

df = (
    df
    .drop_duplicates(keep="first")
    .reset_index(drop=True)
)

print(
    "Duplicates removed:",
    before - len(df)
)

if "bwd_URG_flag_count" in df.columns:
    df = df.drop(
        columns=["bwd_URG_flag_count"]
    )
    print(
        "Removed constant feature:",
        "bwd_URG_flag_count"
    )
else:
    print(
        "WARNING: bwd_URG_flag_count was not found."
    )

if "service" in df.columns:
    df["service"] = (
        df["service"]
        .replace("-", "unknown")
        .fillna("unknown")
    )

missing_count = int(
    df.isna().sum().sum()
)

numeric_columns_check = df.select_dtypes(
    include=[np.number]
).columns

infinite_count = int(
    np.isinf(
        df[numeric_columns_check]
    ).sum().sum()
)

print(
    "Missing values:",
    missing_count
)

print(
    "Infinite values:",
    infinite_count
)

if missing_count > 0:
    raise ValueError(
        "Missing values remain after Step-5 cleaning."
    )

if infinite_count > 0:
    raise ValueError(
        "Infinite numeric values remain after Step-5 cleaning."
    )


# ============================================================
# STEP 6.4 — CREATE BINARY RISK LABEL
# ============================================================

section(
    "STEP 6.4: CREATING BINARY RISK LABEL"
)

df["Risk_Label"] = np.where(
    df["Attack_type"].isin(NORMAL_CLASSES),
    NORMAL_ID,
    ATTACK_ID,
).astype(int)

df["Risk_Label_Name"] = np.where(
    df["Risk_Label"] == NORMAL_ID,
    "Normal",
    "Attack",
)

print(
    df["Risk_Label_Name"].value_counts()
)


# ============================================================
# STEP 6.5 — PREPARE ML INPUT
# ============================================================

section(
    "STEP 6.5: PREPARING ML INPUT"
)

drop_columns = [
    "Attack_type",
    "Risk_Label",
    "Risk_Label_Name",
]

X_raw = df.drop(
    columns=drop_columns
)

y = df["Risk_Label"].astype(int)

print("X shape:", X_raw.shape)
print("y shape:", y.shape)


# ============================================================
# STEP 6.6 — STRATIFIED 80/20 HOLDOUT TEST
# ============================================================

section(
    "STEP 6.6: STRATIFIED TRAIN / TEST SPLIT"
)

X_train_raw, X_test_raw, y_train, y_test = train_test_split(
    X_raw,
    y,
    test_size=0.20,
    stratify=y,
    random_state=RANDOM_STATE,
)

print("Training:", X_train_raw.shape)
print("Testing:", X_test_raw.shape)


# ============================================================
# STEP 6.7 — TRAINING-ONLY ONE-HOT ENCODING
# ============================================================

section(
    "STEP 6.7: ONE-HOT ENCODING"
)

categorical_columns = [
    column
    for column in ["proto", "service"]
    if column in X_train_raw.columns
]

numeric_columns = [
    column
    for column in X_train_raw.columns
    if column not in categorical_columns
]

encoder = ColumnTransformer(
    transformers=[
        (
            "categorical",
            make_one_hot_encoder(),
            categorical_columns,
        ),
        (
            "numeric",
            "passthrough",
            numeric_columns,
        ),
    ],
    remainder="drop",
)

X_train_encoded = encoder.fit_transform(
    X_train_raw
)

X_test_encoded = encoder.transform(
    X_test_raw
)

feature_names = list(
    encoder.get_feature_names_out()
)

X_train_encoded = pd.DataFrame(
    X_train_encoded,
    columns=feature_names,
    index=X_train_raw.index,
)

X_test_encoded = pd.DataFrame(
    X_test_encoded,
    columns=feature_names,
    index=X_test_raw.index,
)

print(
    "Encoded training:",
    X_train_encoded.shape
)

print(
    "Encoded testing:",
    X_test_encoded.shape
)


# ============================================================
# STEP 6.8 — CREATE TRAINING MI RANKING
# ============================================================

section(
    "STEP 6.8: VERIFYING MI RANKING"
)

mi_scores = mutual_info_classif(
    X_train_encoded,
    y_train,
    random_state=RANDOM_STATE,
)

mi_table = (
    pd.DataFrame(
        {
            "Feature": feature_names,
            "MI": mi_scores,
        }
    )
    .sort_values(
        "MI",
        ascending=False,
    )
    .reset_index(drop=True)
)

mi_table["Normalized_Feature"] = (
    mi_table["Feature"]
    .map(normalize_feature_name)
)

save_csv(
    mi_table,
    "RT_MI_Ranking_Reproduced.csv"
)


# ============================================================
# STEP 6.9 — REPRODUCE FINAL MI TOP-10
# ============================================================

section(
    "STEP 6.9: REPRODUCING FINAL MI TOP-10 SELECTION"
)

reproduced_top10 = []

for expected_feature in EXPECTED_MI_TOP10:

    matches = mi_table.loc[
        mi_table["Normalized_Feature"]
        == expected_feature
    ]

    if matches.empty:
        raise KeyError(
            "Expected Step-5 MI feature was not found "
            f"after encoding: {expected_feature}"
        )

    reproduced_top10.append(
        matches.iloc[0]["Feature"]
    )

print("\nFinal MI Top-10:")

for i, feature in enumerate(
    reproduced_top10,
    start=1,
):
    score = float(
        mi_table.loc[
            mi_table["Feature"] == feature,
            "MI",
        ].iloc[0]
    )

    print(
        f"{i:02d}. {feature} -> MI = {score:.6f}"
    )

actual_top10_normalized = (
    mi_table
    .head(10)
    ["Normalized_Feature"]
    .tolist()
)

if set(actual_top10_normalized) != set(
    EXPECTED_MI_TOP10
):
    print(
        "\nEXPECTED Step-5 MI Top-10:"
    )
    print(
        EXPECTED_MI_TOP10
    )

    print(
        "\nCURRENT Step-6 MI Top-10:"
    )
    print(
        actual_top10_normalized
    )

    raise RuntimeError(
        "MI Top-10 verification failed. "
        "This indicates that RT-Step 5 and Step 6 are not "
        "using the same preprocessing/training representation."
    )

print(
    "\nMI Top-10 verification: PASSED"
)


# ============================================================
# STEP 6.10 — PREPARE MI TOP-10 DATA
# ============================================================

section(
    "STEP 6.10: PREPARING MI TOP-10 DATA"
)

selected_encoded_features = reproduced_top10

X_train_top10 = X_train_encoded[
    selected_encoded_features
].copy()

X_test_top10 = X_test_encoded[
    selected_encoded_features
].copy()

print(
    "Full training Top-10:",
    X_train_top10.shape
)

print(
    "Test Top-10:",
    X_test_top10.shape
)


# ============================================================
# STEP 6.11 — INTERNAL THRESHOLD-VALIDATION SPLIT
# ============================================================

section(
    "STEP 6.11: CREATING MODEL/CALIBRATION AND THRESHOLD-VALIDATION SETS"
)

X_subtrain, X_validation, y_subtrain, y_validation = (
    train_test_split(
        X_train_top10,
        y_train,
        test_size=0.20,
        stratify=y_train,
        random_state=RANDOM_STATE,
    )
)

print(
    "Sub-training:",
    X_subtrain.shape
)

print(
    "Threshold validation:",
    X_validation.shape
)

print(
    "\nThe 23,585-record holdout test set remains untouched."
)


# ============================================================
# STEP 6.12 — MODEL-CONSISTENT CALIBRATION
# ============================================================

section(
    "STEP 6.12: MODEL-CONSISTENT OUT-OF-FOLD ISOTONIC CALIBRATION"
)

print(
    "Random Forest:"
)

print(
    "Trees:",
    N_ESTIMATORS
)

print(
    "Class weight:",
    CLASS_WEIGHT
)

print(
    "Calibration folds:",
    CALIBRATION_FOLDS
)

print(
    "Calibration method: isotonic"
)

print(
    "Calibration mode: ensemble=False"
)

print(
    "\nFitting calibrated Random Forest..."
)

fit_start = time.perf_counter()

calibrated_rf = make_calibrated_rf()

calibrated_rf.fit(
    X_subtrain,
    y_subtrain,
)

fit_time = (
    time.perf_counter()
    - fit_start
)

print(
    "Calibrated RF fitting completed."
)

print(
    "Training time:",
    round(fit_time, 4),
    "seconds"
)

# Save the complete calibrated model for downstream
# deployment/gateway use.
model_path = (
    OUTPUT_DIR
    /
    "RT_Final_Calibrated_RF.pkl"
)

joblib.dump(
    calibrated_rf,
    model_path
)

print(
    "Saved calibrated model:",
    model_path
)


# ============================================================
# STEP 6.13 — RAW RF FOR CALIBRATION COMPARISON
# ============================================================

section(
    "STEP 6.13: TRAINING RAW RF FOR CALIBRATION COMPARISON"
)

raw_rf = RandomForestClassifier(
    n_estimators=N_ESTIMATORS,
    class_weight=CLASS_WEIGHT,
    random_state=RANDOM_STATE,
    n_jobs=N_JOBS,
)

raw_rf.fit(
    X_subtrain,
    y_subtrain
)

validation_probability_raw = (
    get_attack_probability(
        raw_rf,
        X_validation
    )
)

validation_probability_calibrated = (
    get_attack_probability(
        calibrated_rf,
        X_validation
    )
)

print(
    "Raw and calibrated validation probabilities generated."
)


# ============================================================
# STEP 6.14 — CALIBRATION QUALITY
# ============================================================

section(
    "STEP 6.14: CALIBRATION QUALITY"
)

raw_brier = brier_score_loss(
    y_validation,
    validation_probability_raw,
)

calibrated_brier = brier_score_loss(
    y_validation,
    validation_probability_calibrated,
)

raw_ece = expected_calibration_error(
    y_validation,
    validation_probability_raw,
)

calibrated_ece = expected_calibration_error(
    y_validation,
    validation_probability_calibrated,
)

print(
    "Raw Brier:",
    raw_brier
)

print(
    "Calibrated Brier:",
    calibrated_brier
)

print(
    "Raw ECE:",
    raw_ece
)

print(
    "Calibrated ECE:",
    calibrated_ece
)

save_csv(
    pd.DataFrame(
        [
            {
                "Raw_Brier": raw_brier,
                "Calibrated_Brier": calibrated_brier,
                "Raw_ECE": raw_ece,
                "Calibrated_ECE": calibrated_ece,
            }
        ]
    ),
    "RT_Calibration_Summary.csv",
)


# ============================================================
# STEP 6.15 — LOW-PROBABILITY CALIBRATION
# ============================================================

section(
    "STEP 6.15: LOW-PROBABILITY CALIBRATION ANALYSIS"
)

LOW_PROBABILITY_BOUNDARY = 0.35

low_probability_mask = (
    validation_probability_calibrated
    <= LOW_PROBABILITY_BOUNDARY
)

low_count = int(
    low_probability_mask.sum()
)

if low_count > 0:

    low_ece = expected_calibration_error(
        y_validation.values[
            low_probability_mask
        ],
        validation_probability_calibrated[
            low_probability_mask
        ],
    )

    low_mae = float(
        np.mean(
            np.abs(
                y_validation.values[
                    low_probability_mask
                ]
                -
                validation_probability_calibrated[
                    low_probability_mask
                ]
            )
        )
    )

else:
    low_ece = np.nan
    low_mae = np.nan

print(
    "Low-probability observations:",
    low_count
)

print(
    "Low-region ECE:",
    low_ece
)

print(
    "Low-region MAE:",
    low_mae
)


# ============================================================
# STEP 6.16 — CLASS-CONDITIONAL CALIBRATION
# ============================================================

section(
    "STEP 6.16: CLASS-CONDITIONAL CALIBRATION"
)

class_calibration_rows = []

for class_id, class_name in [
    (NORMAL_ID, "Normal"),
    (ATTACK_ID, "Attack"),
]:

    mask = (
        y_validation.values
        == class_id
    )

    if not np.any(mask):
        continue

    mae = float(
        np.mean(
            np.abs(
                y_validation.values[mask]
                -
                validation_probability_calibrated[mask]
            )
        )
    )

    brier_component = float(
        np.mean(
            (
                y_validation.values[mask]
                -
                validation_probability_calibrated[mask]
            )
            ** 2
        )
    )

    class_calibration_rows.append(
        {
            "Class_ID": class_id,
            "Class": class_name,
            "Count": int(mask.sum()),
            "MAE": mae,
            "Brier_Component": brier_component,
        }
    )

class_calibration_df = pd.DataFrame(
    class_calibration_rows
)

print(
    class_calibration_df.to_string(
        index=False
    )
)

save_csv(
    class_calibration_df,
    "RT_Class_Conditional_Calibration.csv"
)


# ============================================================
# STEP 6.17 — VALIDATION RISK SCORE
# ============================================================

section(
    "STEP 6.17: CALCULATING VALIDATION RISK SCORE"
)

validation_risk_score = risk_score_from_probability(
    validation_probability_calibrated
)

print(
    "Risk score minimum:",
    float(validation_risk_score.min())
)

print(
    "Risk score maximum:",
    float(validation_risk_score.max())
)

print(
    "Risk score mean:",
    float(validation_risk_score.mean())
)


# ============================================================
# STEP 6.18 — COST-SENSITIVE THRESHOLD SELECTION
# ============================================================

section(
    "STEP 6.18: VALIDATION-BASED THRESHOLD SELECTION"
)

threshold_results = choose_thresholds(
    y_validation=y_validation,
    validation_risk_score=validation_risk_score,
    medium_cost=MEDIUM_COST,
    high_cost=HIGH_COST,
    max_attack_miss=MAX_ATTACK_MISS_RATE,
)

save_csv(
    threshold_results,
    "RT_Threshold_Search_All_Valid_Policies.csv"
)

selected = threshold_results.iloc[0]

FROZEN_LOW_THRESHOLD = float(
    selected["Selected_LOW"]
)

FROZEN_HIGH_THRESHOLD = float(
    selected["Selected_HIGH"]
)

print(
    "\nSELECTED VALIDATION THRESHOLDS"
)

print(
    "LOW:",
    FROZEN_LOW_THRESHOLD
)

print(
    "HIGH:",
    FROZEN_HIGH_THRESHOLD
)

print(
    "Attack miss rate:",
    selected["Attack_Miss_Rate"] * 100,
    "%"
)

print(
    "Benign LOW:",
    selected["Benign_LOW_Rate"] * 100,
    "%"
)

print(
    "Benign MEDIUM:",
    selected["Benign_MEDIUM_Rate"] * 100,
    "%"
)

print(
    "Benign HIGH:",
    selected["Benign_HIGH_FPR"] * 100,
    "%"
)

print(
    "Operational cost:",
    selected["Operational_Cost"]
)


# ============================================================
# STEP 6.19 — COST-RATIO SENSITIVITY
# ============================================================

section(
    "STEP 6.19: COST-RATIO SENSITIVITY ANALYSIS"
)

sensitivity_rows = []

for medium_cost in [1.0]:

    for high_cost in [1.5, 2.0, 3.0]:

        result = choose_thresholds(
            y_validation=y_validation,
            validation_risk_score=validation_risk_score,
            medium_cost=medium_cost,
            high_cost=high_cost,
            max_attack_miss=MAX_ATTACK_MISS_RATE,
        )

        best = result.iloc[0]

        sensitivity_rows.append(
            {
                "Medium_Cost": medium_cost,
                "High_Cost": high_cost,
                "Selected_LOW": best[
                    "Selected_LOW"
                ],
                "Selected_HIGH": best[
                    "Selected_HIGH"
                ],
                "Attack_Miss_Rate": best[
                    "Attack_Miss_Rate"
                ],
                "Benign_MEDIUM_Rate": best[
                    "Benign_MEDIUM_Rate"
                ],
                "Benign_HIGH_FPR": best[
                    "Benign_HIGH_FPR"
                ],
                "Operational_Cost": best[
                    "Operational_Cost"
                ],
            }
        )

sensitivity_df = pd.DataFrame(
    sensitivity_rows
)

print(
    sensitivity_df.to_string(
        index=False
    )
)

save_csv(
    sensitivity_df,
    "RT_Threshold_Cost_Sensitivity.csv"
)


# ============================================================
# STEP 6.20 — FREEZE POLICY
# ============================================================

section(
    "STEP 6.20: FREEZING VALIDATION THRESHOLDS"
)

SECOND_STAGE_REVIEW_THRESHOLD = (
    FROZEN_LOW_THRESHOLD
    *
    SECOND_STAGE_FRACTION
)

frozen_policy = {
    "Dataset": "RT-IoT2022",
    "Risk_Formula": "Calibrated P(Attack) × 100",
    "LOW_Threshold": FROZEN_LOW_THRESHOLD,
    "HIGH_Threshold": FROZEN_HIGH_THRESHOLD,
    "Second_Stage_LOW_Review_Boundary": SECOND_STAGE_REVIEW_THRESHOLD,
    "Maximum_Attack_Miss_Rate": MAX_ATTACK_MISS_RATE,
    "Medium_Cost": MEDIUM_COST,
    "High_Cost": HIGH_COST,
    "Calibration": "Isotonic",
    "Calibration_CV": CALIBRATION_FOLDS,
    "Calibration_Ensemble": False,
    "Random_Forest_Trees": N_ESTIMATORS,
    "Class_Weight": CLASS_WEIGHT,
    "Random_State": RANDOM_STATE,
}

save_json(
    frozen_policy,
    "RT_Frozen_Risk_Policy.json"
)

print(
    "Frozen LOW:",
    FROZEN_LOW_THRESHOLD
)

print(
    "Frozen MEDIUM:",
    FROZEN_LOW_THRESHOLD,
    "<= score <",
    FROZEN_HIGH_THRESHOLD
)

print(
    "Frozen HIGH: score >=",
    FROZEN_HIGH_THRESHOLD
)

print(
    "Second-stage LOW review boundary:",
    SECOND_STAGE_REVIEW_THRESHOLD
)


# ============================================================
# STEP 6.21 — INDEPENDENT TEST PROBABILITIES
# ============================================================

section(
    "STEP 6.21: GENERATING INDEPENDENT TEST PROBABILITIES"
)

test_probability_calibrated = (
    get_attack_probability(
        calibrated_rf,
        X_test_top10
    )
)

test_risk_score = risk_score_from_probability(
    test_probability_calibrated
)

test_risk_level = assign_risk_level(
    test_risk_score,
    FROZEN_LOW_THRESHOLD,
    FROZEN_HIGH_THRESHOLD,
)

print(
    "Independent test probabilities generated."
)


# ============================================================
# STEP 6.22 — TRUE LABEL × RISK LEVEL
# ============================================================

section(
    "STEP 6.22: TRUE LABEL × RISK LEVEL ANALYSIS"
)

y_test_array = y_test.to_numpy()

test_metrics = calculate_risk_metrics(
    y_test_array,
    test_risk_level,
)

print(
    "Independent-test risk metrics:"
)

for key, value in test_metrics.items():
    print(
        f"{key}: {value}"
    )

true_label_risk_df = pd.DataFrame(
    [
        {
            "True_Label": "Attack",
            "LOW": test_metrics["Attack_LOW"],
            "MEDIUM": test_metrics["Attack_MEDIUM"],
            "HIGH": test_metrics["Attack_HIGH"],
        },
        {
            "True_Label": "Normal",
            "LOW": test_metrics["Normal_LOW"],
            "MEDIUM": test_metrics["Normal_MEDIUM"],
            "HIGH": test_metrics["Normal_HIGH"],
        },
    ]
)

print(
    true_label_risk_df.to_string(
        index=False
    )
)

save_csv(
    true_label_risk_df,
    "RT_TrueLabel_RiskLevel_Table.csv"
)


# ============================================================
# STEP 6.23 — HIGH-RISK DETECTOR EVALUATION
# ============================================================

section(
    "STEP 6.23: HIGH-RISK DETECTOR EVALUATION"
)

high_predicted = (
    test_risk_level == "HIGH"
).astype(int)

high_accuracy = accuracy_score(
    y_test_array,
    high_predicted
)

high_precision = precision_score(
    y_test_array,
    high_predicted,
    zero_division=0
)

high_recall = recall_score(
    y_test_array,
    high_predicted,
    zero_division=0
)

high_f1 = f1_score(
    y_test_array,
    high_predicted,
    zero_division=0
)

high_cm = confusion_matrix(
    y_test_array,
    high_predicted
)

print(
    "HIGH-risk accuracy:",
    high_accuracy
)

print(
    "HIGH-risk precision:",
    high_precision
)

print(
    "HIGH-risk recall:",
    high_recall
)

print(
    "HIGH-risk F1:",
    high_f1
)

print(
    "\nHIGH-risk confusion matrix:"
)

print(high_cm)


# ============================================================
# STEP 6.24 — SAVE TEST RISK OUTPUT
# ============================================================

section(
    "STEP 6.24: SAVING INDEPENDENT TEST RISK OUTPUT"
)

test_output = X_test_raw.copy()

test_output["Actual_Risk_Label"] = (
    y_test_array
)

test_output["Actual_Risk_Label_Name"] = np.where(
    y_test_array == NORMAL_ID,
    "Normal",
    "Attack",
)

test_output["Calibrated_P_Attack"] = (
    test_probability_calibrated
)

test_output["Risk_Score"] = (
    test_risk_score
)

test_output["Risk_Level"] = (
    test_risk_level
)

test_output["Actual_Attack_Type"] = (
    df.loc[
        X_test_raw.index,
        "Attack_type",
    ].values
)

test_output["Actual_Attack_Family"] = (
    test_output["Actual_Attack_Type"]
    .map(attack_family)
)

test_output_path = save_csv(
    test_output,
    "RT_Independent_Test_Risk_Output.csv"
)

print(
    "Saved:",
    test_output_path
)


# ============================================================
# STEP 6.25 — NATIVE TEST RISK DISTRIBUTION
# ============================================================

section(
    "STEP 6.25: NATIVE TEST RISK DISTRIBUTION"
)

native_distribution = (
    pd.Series(
        test_risk_level,
        name="Risk_Level"
    )
    .value_counts()
    .reindex(
        ["LOW", "MEDIUM", "HIGH"],
        fill_value=0
    )
    .reset_index()
)

native_distribution.columns = [
    "Risk_Level",
    "Count",
]

native_distribution["Percentage"] = (
    native_distribution["Count"]
    / len(test_risk_level)
    * 100.0
)

print(
    native_distribution.to_string(
        index=False
    )
)

save_csv(
    native_distribution,
    "RT_Native_Test_Risk_Distribution.csv"
)


# ============================================================
# STEP 6.26 — BENIGN-DOMINANT ANALYSIS
# ============================================================

section(
    "STEP 6.26: ANALYTICAL BENIGN-DOMINANT ANALYSIS"
)

attack_indices = np.where(
    y_test_array == ATTACK_ID
)[0]

normal_indices = np.where(
    y_test_array == NORMAL_ID
)[0]

rng = np.random.default_rng(
    RANDOM_STATE
)

benign_dominant_rows = []

for scenario, benign_prevalence in (
    BENIGN_DOMINANT_SCENARIOS.items()
):

    attack_prevalence = (
        1.0 - benign_prevalence
    )

    attack_count = len(
        attack_indices
    )

    total_required = int(
        round(
            attack_count
            / attack_prevalence
        )
    )

    normal_count = (
        total_required - attack_count
    )

    if normal_count <= 0:
        continue

    sampled_normal = rng.choice(
        normal_indices,
        size=normal_count,
        replace=(
            normal_count
            > len(normal_indices)
        )
    )

    sampled_attack = rng.choice(
        attack_indices,
        size=attack_count,
        replace=False
    )

    sampled_indices = np.concatenate(
        [
            sampled_normal,
            sampled_attack,
        ]
    )

    sampled_scores = test_risk_score[
        sampled_indices
    ]

    sampled_y = y_test_array[
        sampled_indices
    ]

    sampled_levels = assign_risk_level(
        sampled_scores,
        FROZEN_LOW_THRESHOLD,
        FROZEN_HIGH_THRESHOLD,
    )

    metrics = calculate_risk_metrics(
        sampled_y,
        sampled_levels
    )

    benign_dominant_rows.append(
        {
            "Scenario": scenario,
            "Normal_Prevalence": benign_prevalence,
            "Attack_Prevalence": attack_prevalence,
            "Expected_LOW": np.mean(
                sampled_levels == "LOW"
            ),
            "Expected_MEDIUM": np.mean(
                sampled_levels == "MEDIUM"
            ),
            "Expected_HIGH": np.mean(
                sampled_levels == "HIGH"
            ),
            "HIGH_Precision": metrics[
                "HIGH_Precision"
            ],
            "HIGH_Recall": metrics[
                "HIGH_Recall"
            ],
            "Normal_HIGH_FPR": metrics[
                "Normal_HIGH_FPR"
            ],
            "Attack_Miss_Rate": metrics[
                "Attack_Miss_Rate"
            ],
        }
    )

benign_dominant_df = pd.DataFrame(
    benign_dominant_rows
)

print(
    benign_dominant_df.to_string(
        index=False
    )
)

save_csv(
    benign_dominant_df,
    "RT_Benign_Dominant_Analysis.csv"
)


# ============================================================
# STEP 6.27 — EMPIRICAL BENIGN-DOMINANT RESAMPLING
# ============================================================

section(
    "STEP 6.27: EMPIRICAL BENIGN-DOMINANT RESAMPLING"
)

EMPIRICAL_REPETITIONS = 500
empirical_rows = []

for scenario, benign_prevalence in (
    BENIGN_DOMINANT_SCENARIOS.items()
):

    attack_prevalence = (
        1.0 - benign_prevalence
    )

    attack_count = len(
        attack_indices
    )

    sample_size = int(
        round(
            attack_count
            / attack_prevalence
        )
    )

    normal_count = (
        sample_size - attack_count
    )

    mean_low = []
    mean_medium = []
    mean_high = []
    miss_rates = []
    fprs = []
    precisions = []
    recalls = []

    for _ in range(
        EMPIRICAL_REPETITIONS
    ):

        sampled_normal = rng.choice(
            normal_indices,
            size=normal_count,
            replace=(
                normal_count
                > len(normal_indices)
            )
        )

        sampled_attack = rng.choice(
            attack_indices,
            size=attack_count,
            replace=False
        )

        sampled_indices = np.concatenate(
            [
                sampled_normal,
                sampled_attack,
            ]
        )

        sampled_scores = (
            test_risk_score[
                sampled_indices
            ]
        )

        sampled_y = (
            y_test_array[
                sampled_indices
            ]
        )

        sampled_levels = assign_risk_level(
            sampled_scores,
            FROZEN_LOW_THRESHOLD,
            FROZEN_HIGH_THRESHOLD,
        )

        metrics = calculate_risk_metrics(
            sampled_y,
            sampled_levels
        )

        mean_low.append(
            np.mean(
                sampled_levels == "LOW"
            )
        )
        mean_medium.append(
            np.mean(
                sampled_levels == "MEDIUM"
            )
        )
        mean_high.append(
            np.mean(
                sampled_levels == "HIGH"
            )
        )
        miss_rates.append(
            metrics["Attack_Miss_Rate"]
        )
        fprs.append(
            metrics["Normal_HIGH_FPR"]
        )
        precisions.append(
            metrics["HIGH_Precision"]
        )
        recalls.append(
            metrics["HIGH_Recall"]
        )

    empirical_rows.append(
        {
            "Scenario": scenario,
            "Sample_Size": sample_size,
            "Mean_LOW": np.mean(mean_low),
            "Mean_MEDIUM": np.mean(mean_medium),
            "Mean_HIGH": np.mean(mean_high),
            "Attack_Miss_Rate": np.mean(miss_rates),
            "Normal_HIGH_FPR": np.mean(fprs),
            "HIGH_Precision": np.mean(precisions),
            "HIGH_Recall": np.mean(recalls),
        }
    )

empirical_df = pd.DataFrame(
    empirical_rows
)

print(
    empirical_df.to_string(
        index=False
    )
)

save_csv(
    empirical_df,
    "RT_Empirical_Benign_Dominant_Resampling.csv"
)

# ============================================================
# STEP 6.28 — BAYESIAN PRIOR-SHIFT ANALYSIS
# ============================================================

section(
    "STEP 6.28: BAYESIAN PRIOR-SHIFT CORRECTION"
)

source_attack_prior = float(
    y_test_array.mean()
)

prior_shift_rows = []

# Store adjusted probabilities and risk levels for
# the three scenarios so that the record-level behaviour
# can be inspected directly.
prior_shift_record_outputs = {}


for scenario, target_attack_prior in [
    ("90_10", 0.10),
    ("95_5", 0.05),
    ("99_1", 0.01),
]:

    # --------------------------------------------------------
    # 1. Bayesian prior-shift correction
    # --------------------------------------------------------

    p = np.clip(
        test_probability_calibrated,
        1e-9,
        1.0 - 1e-9
    )

    adjusted_odds = (
        p / (1.0 - p)
    ) * (
        (
            target_attack_prior
            / (1.0 - target_attack_prior)
        )
        /
        (
            source_attack_prior
            / (1.0 - source_attack_prior)
        )
    )

    adjusted_probability = (
        adjusted_odds
        /
        (1.0 + adjusted_odds)
    )

    adjusted_score = (
        adjusted_probability * 100.0
    )

    # --------------------------------------------------------
    # 2. Reclassify EVERY record using adjusted probability
    # --------------------------------------------------------

    adjusted_levels = assign_risk_level(
        adjusted_score,
        FROZEN_LOW_THRESHOLD,
        FROZEN_HIGH_THRESHOLD,
    )

    # --------------------------------------------------------
    # 3. Explicitly verify record-level reclassification
    # --------------------------------------------------------

    # Reconstruct the risk levels independently from the
    # adjusted scores. This provides an independent check
    # that assign_risk_level() is using the adjusted values.
    expected_levels = np.select(
        [
            adjusted_score < FROZEN_LOW_THRESHOLD,
            adjusted_score < FROZEN_HIGH_THRESHOLD,
        ],
        [
            "LOW",
            "MEDIUM",
        ],
        default="HIGH",
    )

    if not np.array_equal(
        adjusted_levels,
        expected_levels
    ):
        raise AssertionError(
            f"{scenario}: adjusted risk levels do not "
            "match the independently calculated "
            "LOW/MEDIUM/HIGH boundaries."
        )

    # Confirm that every independent-test record received
    # exactly one adjusted risk level.
    if len(adjusted_levels) != len(
        adjusted_probability
    ):
        raise AssertionError(
            f"{scenario}: not every record received "
            "an adjusted risk level."
        )

    # Confirm that the Bayesian correction actually changed
    # the probability values for at least some records.
    probability_changed = np.sum(
        ~np.isclose(
            adjusted_probability,
            p,
            rtol=1e-10,
            atol=1e-12,
        )
    )

    if probability_changed == 0:
        raise AssertionError(
            f"{scenario}: Bayesian prior-shift correction "
            "did not change any probability values."
        )

    # --------------------------------------------------------
    # 4. Explicitly verify LOW / MEDIUM / HIGH boundaries
    # --------------------------------------------------------

    high_boundary_mask = (
        adjusted_score
        >= FROZEN_HIGH_THRESHOLD
    )

    medium_boundary_mask = (
        (adjusted_score >= FROZEN_LOW_THRESHOLD)
        &
        (adjusted_score < FROZEN_HIGH_THRESHOLD)
    )

    low_boundary_mask = (
        adjusted_score
        < FROZEN_LOW_THRESHOLD
    )

    # Verify that the explicit boundary logic produces
    # exactly the same classifications as assign_risk_level().
    explicit_levels = np.select(
        [
            low_boundary_mask,
            medium_boundary_mask,
        ],
        [
            "LOW",
            "MEDIUM",
        ],
        default="HIGH",
    )

    if not np.array_equal(
        adjusted_levels,
        explicit_levels
    ):
        raise AssertionError(
            f"{scenario}: HIGH/MEDIUM/LOW boundary "
            "comparison is inconsistent with "
            "assign_risk_level()."
        )

    # --------------------------------------------------------
    # 5. Store record-level adjusted probabilities
    # --------------------------------------------------------

    prior_shift_record_outputs[
        scenario
    ] = pd.DataFrame(
        {
            "Record_Index": np.arange(
                len(adjusted_probability)
            ),

            "Native_P_Attack":
                test_probability_calibrated,

            "Adjusted_P_Attack":
                adjusted_probability,

            "Adjusted_Risk_Score":
                adjusted_score,

            "Adjusted_Risk_Level":
                adjusted_levels,
        }
    )

    # --------------------------------------------------------
    # 6. Risk-level counts
    # --------------------------------------------------------

    low_count = int(
        np.sum(adjusted_levels == "LOW")
    )

    medium_count = int(
        np.sum(adjusted_levels == "MEDIUM")
    )

    high_count = int(
        np.sum(adjusted_levels == "HIGH")
    )

    # --------------------------------------------------------
    # 7. Record-level probability distribution evidence
    # --------------------------------------------------------

    low_boundary_count = int(
        np.sum(
            adjusted_score
            < FROZEN_LOW_THRESHOLD
        )
    )

    medium_boundary_count = int(
        np.sum(
            (
                adjusted_score
                >= FROZEN_LOW_THRESHOLD
            )
            &
            (
                adjusted_score
                < FROZEN_HIGH_THRESHOLD
            )
        )
    )

    high_boundary_count = int(
        np.sum(
            adjusted_score
            >= FROZEN_HIGH_THRESHOLD
        )
    )

    # --------------------------------------------------------
    # 8. Identify records close to each frozen boundary
    # --------------------------------------------------------

    low_boundary_distance = np.abs(
        adjusted_score
        - FROZEN_LOW_THRESHOLD
    )

    high_boundary_distance = np.abs(
        adjusted_score
        - FROZEN_HIGH_THRESHOLD
    )

    closest_low_indices = np.argsort(
        low_boundary_distance
    )[:10]

    closest_high_indices = np.argsort(
        high_boundary_distance
    )[:10]

    # --------------------------------------------------------
    # 9. Print scenario results
    # --------------------------------------------------------

    print()
    print("=" * 70)
    print(
        f"PRIOR-SHIFT DISTRIBUTION: {scenario}"
    )
    print("=" * 70)

    print(
        f"Target attack prior: "
        f"{target_attack_prior:.2%}"
    )

    print(
        f"Adjusted mean P(Attack): "
        f"{np.mean(adjusted_probability):.12f}"
    )

    print(
        f"Adjusted median P(Attack): "
        f"{np.median(adjusted_probability):.12f}"
    )

    print(
        f"Records with changed probability: "
        f"{probability_changed:,}"
    )

    print()

    print(
        f"LOW (< {FROZEN_LOW_THRESHOLD:.8f}): "
        f"{low_count:,} records "
        f"({low_count / len(adjusted_levels) * 100:.6f}%)"
    )

    print(
        f"MEDIUM "
        f"({FROZEN_LOW_THRESHOLD:.8f} <= score "
        f"< {FROZEN_HIGH_THRESHOLD:.8f}): "
        f"{medium_count:,} records "
        f"({medium_count / len(adjusted_levels) * 100:.6f}%)"
    )

    print(
        f"HIGH "
        f"(>= {FROZEN_HIGH_THRESHOLD:.8f}): "
        f"{high_count:,} records "
        f"({high_count / len(adjusted_levels) * 100:.6f}%)"
    )

    print()

    print(
        "10 records closest to LOW boundary:"
    )

    for index in closest_low_indices:

        print(
            f"  Record {index}: "
            f"Adjusted P={adjusted_probability[index]:.12f}, "
            f"Score={adjusted_score[index]:.8f}, "
            f"Risk={adjusted_levels[index]}"
        )

    print()

    print(
        "10 records closest to HIGH/MEDIUM boundary:"
    )

    for index in closest_high_indices:

        print(
            f"  Record {index}: "
            f"Adjusted P={adjusted_probability[index]:.12f}, "
            f"Score={adjusted_score[index]:.8f}, "
            f"Risk={adjusted_levels[index]}"
        )

    # --------------------------------------------------------
    # 10. Save complete record-level distribution
    # --------------------------------------------------------

    prior_shift_record_outputs[
        scenario
    ].to_csv(
        f"RT_Bayesian_Prior_Shift_{scenario}_Record_Level.csv",
        index=False
    )

    # --------------------------------------------------------
    # 11. Summary row
    # --------------------------------------------------------

    prior_shift_rows.append(
        {
            "Scenario": scenario,

            "Source_Attack_Prior":
                source_attack_prior,

            "Target_Attack_Prior":
                target_attack_prior,

            "Native_Mean_P_Attack":
                np.mean(
                    test_probability_calibrated
                ),

            "Adjusted_Mean_P_Attack":
                np.mean(
                    adjusted_probability
                ),

            "Native_Median_P_Attack":
                np.median(
                    test_probability_calibrated
                ),

            "Adjusted_Median_P_Attack":
                np.median(
                    adjusted_probability
                ),

            "Adjusted_Min_P_Attack":
                np.min(
                    adjusted_probability
                ),

            "Adjusted_Max_P_Attack":
                np.max(
                    adjusted_probability
                ),

            "Changed_Probability_Records":
                int(probability_changed),

            "LOW_Count":
                low_count,

            "MEDIUM_Count":
                medium_count,

            "HIGH_Count":
                high_count,

            "LOW_Percentage":
                low_count
                / len(adjusted_levels)
                * 100.0,

            "MEDIUM_Percentage":
                medium_count
                / len(adjusted_levels)
                * 100.0,

            "HIGH_Percentage":
                high_count
                / len(adjusted_levels)
                * 100.0,

            "Records_Below_LOW_Boundary":
                low_boundary_count,

            "Records_Within_MEDIUM_Band":
                medium_boundary_count,

            "Records_At_or_Above_HIGH_Boundary":
                high_boundary_count,
        }
    )


# ------------------------------------------------------------
# 12. Final summary table
# ------------------------------------------------------------

prior_shift_df = pd.DataFrame(
    prior_shift_rows
)


# ------------------------------------------------------------
# 13. Verify that every scenario covers all records
# ------------------------------------------------------------

for _, row in prior_shift_df.iterrows():

    total_records = (
        row["LOW_Count"]
        + row["MEDIUM_Count"]
        + row["HIGH_Count"]
    )

    if total_records != len(
        test_probability_calibrated
    ):
        raise AssertionError(
            f"{row['Scenario']}: LOW + MEDIUM + HIGH "
            "does not equal the total number of "
            "independent-test records."
        )


# ------------------------------------------------------------
# 14. Verify percentages
# ------------------------------------------------------------

for _, row in prior_shift_df.iterrows():

    percentage_sum = (
        row["LOW_Percentage"]
        + row["MEDIUM_Percentage"]
        + row["HIGH_Percentage"]
    )

    if not np.isclose(
        percentage_sum,
        100.0,
        atol=1e-8
    ):
        raise AssertionError(
            f"{row['Scenario']}: risk-level percentages "
            f"sum to {percentage_sum:.12f}%."
        )


# ------------------------------------------------------------
# 15. Verify that prior-shift reclassification changes the
#     risk distribution where required
# ------------------------------------------------------------

scenario_90_10 = prior_shift_df[
    prior_shift_df["Scenario"] == "90_10"
].iloc[0]

scenario_95_5 = prior_shift_df[
    prior_shift_df["Scenario"] == "95_5"
].iloc[0]

scenario_99_1 = prior_shift_df[
    prior_shift_df["Scenario"] == "99_1"
].iloc[0]


# The 95/5 scenario must reduce the HIGH-risk population
# relative to the 90/10 scenario.
if (
    scenario_95_5["HIGH_Count"]
    >= scenario_90_10["HIGH_Count"]
):
    raise AssertionError(
        "95/5 prior-shift scenario did not reduce "
        "the HIGH-risk population relative to 90/10."
    )


# The 99/1 scenario may have the same final risk-level
# distribution as 95/5 if the adjusted probabilities remain
# within the same frozen risk band. Therefore, equality
# between 95/5 and 99/1 is allowed.
#
# However, the adjusted probability distribution itself
# must continue to change.
if not (
    scenario_99_1["Adjusted_Mean_P_Attack"]
    <
    scenario_95_5["Adjusted_Mean_P_Attack"]
):
    raise AssertionError(
        "99/1 prior-shift scenario did not reduce "
        "the adjusted mean P(Attack) relative to 95/5."
    )


print(
    "PASS: Prior-shift reclassification produced the "
    "expected HIGH-risk reduction, while allowing "
    "95/5 and 99/1 to share the same risk band when "
    "their adjusted probabilities remain within that band."
)

# ------------------------------------------------------------
# 16. Print final summary
# ------------------------------------------------------------

print()
print("=" * 80)
print(
    "BAYESIAN PRIOR-SHIFT SUMMARY"
)
print("=" * 80)

print(
    prior_shift_df.to_string(
        index=False
    )
)


# ------------------------------------------------------------
# 17. Save final summary
# ------------------------------------------------------------

save_csv(
    prior_shift_df,
    "RT_Bayesian_Prior_Shift_Analysis.csv"
)


# ------------------------------------------------------------
# 18. Final verification messages
# ------------------------------------------------------------

print()

print(
    "PASS: Bayesian prior-shift correction was applied "
    "record-by-record."
)

print(
    "PASS: Adjusted probabilities were reclassified "
    "using the frozen RT-IoT2022 thresholds."
)

print(
    "PASS: Independent LOW/MEDIUM/HIGH boundary "
    "logic matched assign_risk_level()."
)

print(
    "PASS: Adjusted probabilities changed for "
    "the prior-shift scenarios."
)

print(
    "PASS: LOW/MEDIUM/HIGH counts cover every "
    "independent-test record."
)

print(
    "PASS: LOW/MEDIUM/HIGH percentages sum to 100% "
    "for every scenario."
)

print(
    "PASS: Prior-shift scenarios show the expected "
    "change in the HIGH-risk population."
)

print(
    "PASS: Complete record-level adjusted-probability "
    "files were generated for 90/10, 95/5, and 99/1."
)

print(
    "PASS: Boundary-focused probability evidence was "
    "generated for all three scenarios."
)

# ============================================================
# STEP 6.29 — SECOND-STAGE LOW-RISK REVIEW
# ============================================================

section(
    "STEP 6.29: SECOND-STAGE LOW-RISK REVIEW"
)

low_attack_scores = test_risk_score[
    (y_test_array == ATTACK_ID)
    & (test_risk_level == "LOW")
]

low_normal_scores = test_risk_score[
    (y_test_array == NORMAL_ID)
    & (test_risk_level == "LOW")
]

review_attack_count = int(
    np.sum(
        low_attack_scores
        >= SECOND_STAGE_REVIEW_THRESHOLD
    )
)

review_normal_count = int(
    np.sum(
        low_normal_scores
        >= SECOND_STAGE_REVIEW_THRESHOLD
    )
)

low_attack_total = len(
    low_attack_scores
)

low_normal_total = len(
    low_normal_scores
)

low_attack_capture = (
    review_attack_count / low_attack_total
    if low_attack_total > 0
    else np.nan
)

low_normal_review_rate = (
    review_normal_count / low_normal_total
    if low_normal_total > 0
    else np.nan
)

print(
    "Frozen LOW threshold:",
    FROZEN_LOW_THRESHOLD
)

print(
    "Second-stage boundary:",
    SECOND_STAGE_REVIEW_THRESHOLD
)

print(
    "LOW attack total:",
    low_attack_total
)

print(
    "LOW attack reviewed:",
    review_attack_count
)

print(
    "LOW attack capture:",
    low_attack_capture
)

print(
    "LOW normal total:",
    low_normal_total
)

print(
    "LOW normal reviewed:",
    review_normal_count
)

print(
    "LOW normal review rate:",
    low_normal_review_rate
)

save_csv(
    pd.DataFrame(
        [
            {
                "LOW_Threshold": FROZEN_LOW_THRESHOLD,
                "Review_Boundary": SECOND_STAGE_REVIEW_THRESHOLD,
                "LOW_Attack_Total": low_attack_total,
                "LOW_Attack_Reviewed": review_attack_count,
                "LOW_Attack_Capture_Rate": low_attack_capture,
                "LOW_Normal_Total": low_normal_total,
                "LOW_Normal_Reviewed": review_normal_count,
                "LOW_Normal_Review_Rate": low_normal_review_rate,
            }
        ]
    ),
    "RT_Second_Stage_LOW_Review.csv"
)


# ============================================================
# STEP 6.30 — BOOTSTRAP CONFIDENCE INTERVALS
# ============================================================

section(
    "STEP 6.30: FINAL BOOTSTRAP CONFIDENCE INTERVALS"
)

bootstrap_results = bootstrap_metric(
    y_true=y_test_array,
    risk_levels=test_risk_level,
    repetitions=BOOTSTRAP_REPETITIONS,
    seed=RANDOM_STATE,
)

point_estimates = {
    "Attack_Miss_Rate":
        test_metrics["Attack_Miss_Rate"],
    "Normal_HIGH_FPR":
        test_metrics["Normal_HIGH_FPR"],
    "HIGH_Precision":
        test_metrics["HIGH_Precision"],
    "HIGH_Recall":
        test_metrics["HIGH_Recall"],
}

bootstrap_rows = []

for metric_name, interval in (
    bootstrap_results.items()
):

    bootstrap_rows.append(
        {
            "Metric": metric_name,
            "Point_Estimate":
                point_estimates[metric_name],
            "CI_2_5": interval[0],
            "CI_97_5": interval[1],
        }
    )

bootstrap_df = pd.DataFrame(
    bootstrap_rows
)

print(
    bootstrap_df.to_string(
        index=False
    )
)

save_csv(
    bootstrap_df,
    "RT_Final_Bootstrap_Confidence_Intervals.csv"
)


# ============================================================
# STEP 6.31 — ATTACK-TYPE / ATTACK-FAMILY ANALYSIS
# ============================================================

section(
    "STEP 6.31: ATTACK-FAMILY / ATTACK-CLASS RISK ANALYSIS"
)

attack_eval = test_output.loc[
    test_output["Actual_Risk_Label"] == ATTACK_ID,
    [
        "Actual_Attack_Type",
        "Actual_Attack_Family",
        "Risk_Level",
    ],
].copy()

attack_rows = []

for attack_type, group in (
    attack_eval.groupby("Actual_Attack_Type")
):

    total = len(group)

    low_count = int(
        np.sum(group["Risk_Level"] == "LOW")
    )
    medium_count = int(
        np.sum(group["Risk_Level"] == "MEDIUM")
    )
    high_count = int(
        np.sum(group["Risk_Level"] == "HIGH")
    )

    attack_rows.append(
        {
            "Attack_Type": attack_type,
            "Attack_Family": group[
                "Actual_Attack_Family"
            ].iloc[0],
            "Total": total,
            "LOW_Count": low_count,
            "MEDIUM_Count": medium_count,
            "HIGH_Count": high_count,
            "LOW_Rate": low_count / total,
            "MEDIUM_Rate": medium_count / total,
            "HIGH_Rate": high_count / total,
        }
    )

attack_family_df = (
    pd.DataFrame(attack_rows)
    .sort_values(
        "Total",
        ascending=False
    )
    .reset_index(drop=True)
)

print(
    attack_family_df.to_string(
        index=False
    )
)

save_csv(
    attack_family_df,
    "RT_Attack_Family_Risk_Analysis.csv"
)


# ============================================================
# STEP 6.32 — FINAL RISK DISTRIBUTION
# ============================================================

section(
    "STEP 6.32: FINAL RISK DISTRIBUTION"
)

final_distribution = (
    pd.Series(
        test_risk_level,
        name="Risk_Level"
    )
    .value_counts()
    .reindex(
        ["LOW", "MEDIUM", "HIGH"],
        fill_value=0
    )
    .reset_index()
)

final_distribution.columns = [
    "Risk_Level",
    "Count",
]

final_distribution["Percentage"] = (
    final_distribution["Count"]
    / len(test_risk_level)
    * 100.0
)

print(
    final_distribution.to_string(
        index=False
    )
)

save_csv(
    final_distribution,
    "RT_Final_Risk_Distribution.csv"
)


# ============================================================
# STEP 6.33 — FINAL SUMMARY
# ============================================================

section(
    "STEP 6.33: SAVING FINAL STEP 6 SUMMARY"
)

final_summary = {
    "Dataset": "RT-IoT2022",
    "Original_Records": int(len(pd.read_csv(DATASET_PATH))),
    "Cleaned_Records": int(len(df)),
    "Training_Records": int(len(X_train_top10)),
    "Subtraining_Records": int(len(X_subtrain)),
    "Threshold_Validation_Records": int(len(X_validation)),
    "Independent_Test_Records": int(len(X_test_top10)),
    "Feature_Selection": "Mutual Information Top-10",
    "Final_Model": "Random Forest + Isotonic Calibration",
    "Random_Forest_Trees": N_ESTIMATORS,
    "Class_Weight": CLASS_WEIGHT,
    "Calibration_Method": "Isotonic",
    "Calibration_CV": CALIBRATION_FOLDS,
    "Calibration_Ensemble": False,
    "Risk_Formula": "Calibrated P(Attack) × 100",
    "Frozen_LOW": FROZEN_LOW_THRESHOLD,
    "Frozen_HIGH": FROZEN_HIGH_THRESHOLD,
    "Second_Stage_Boundary": SECOND_STAGE_REVIEW_THRESHOLD,
    "Validation_Attack_Miss_Rate": float(
        selected["Attack_Miss_Rate"]
    ),
    "Test_Attack_Miss_Rate": float(
        test_metrics["Attack_Miss_Rate"]
    ),
    "Test_Normal_HIGH_FPR": float(
        test_metrics["Normal_HIGH_FPR"]
    ),
    "Test_HIGH_Precision": float(
        test_metrics["HIGH_Precision"]
    ),
    "Test_HIGH_Recall": float(
        test_metrics["HIGH_Recall"]
    ),
    "Test_HIGH_F1": float(
        high_f1
    ),
}

save_json(
    final_summary,
    "RT_Step6_Final_Summary.json"
)

for key, value in final_summary.items():
    print(
        f"{key}: {value}"
    )


# ============================================================
# STEP 6.34 — STEP 7 HANDOFF
# ============================================================

section(
    "STEP 6.34: CREATING STEP 7 HANDOFF"
)

step7_handoff = test_output[
    [
        "Actual_Risk_Label_Name",
        "Calibrated_P_Attack",
        "Risk_Score",
        "Risk_Level",
        "Actual_Attack_Type",
        "Actual_Attack_Family",
    ]
].copy()

step7_handoff[
    "Step6_LOW_Threshold"
] = FROZEN_LOW_THRESHOLD

step7_handoff[
    "Step6_HIGH_Threshold"
] = FROZEN_HIGH_THRESHOLD

step7_handoff[
    "Step6_SECOND_STAGE_Boundary"
] = SECOND_STAGE_REVIEW_THRESHOLD

# Ground truth is retained for evaluation only.
step7_handoff[
    "GroundTruth_Use"
] = "evaluation_only"

step7_path = save_csv(
    step7_handoff,
    "RT_Step7_Handoff.csv"
)

print(
    "Main Step 7 input:",
    step7_path
)


# ============================================================
# FINAL COMPLETION
# ============================================================

section(
    "RT-IoT2022 STEP 6 RISK ASSESSMENT COMPLETED"
)

print(
    "\nDataset: RT-IoT2022"
)

print(
    "Feature selection: MI Top-10"
)

print(
    "Model: Random Forest (100 trees, balanced)"
)

print(
    "Calibration: 5-fold OOF isotonic calibration"
)

print(
    "Risk formula: Calibrated P(Attack) × 100"
)

print(
    "\nFrozen thresholds:"
)

print(
    "LOW <",
    FROZEN_LOW_THRESHOLD
)

print(
    "MEDIUM:",
    FROZEN_LOW_THRESHOLD,
    "<= score <",
    FROZEN_HIGH_THRESHOLD
)

print(
    "HIGH >=",
    FROZEN_HIGH_THRESHOLD
)

print(
    "\nValidation attack-miss rate:",
    selected["Attack_Miss_Rate"] * 100,
    "%"
)

print(
    "Independent-test attack-miss rate:",
    test_metrics["Attack_Miss_Rate"] * 100,
    "%"
)

print(
    "Independent-test benign HIGH FPR:",
    test_metrics["Normal_HIGH_FPR"] * 100,
    "%"
)

print(
    "Independent-test HIGH precision:",
    test_metrics["HIGH_Precision"] * 100,
    "%"
)

print(
    "Independent-test HIGH recall:",
    test_metrics["HIGH_Recall"] * 100,
    "%"
)

print(
    "\nOutput directory:",
    OUTPUT_DIR
)

print(
    "Main Step 7 input:",
    step7_path
)

print(
    "\nIMPORTANT: The independent test set was not used "
    "for calibration or threshold selection."
)
