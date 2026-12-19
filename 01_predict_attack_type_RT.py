
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

BASE_DIR = Path(__file__).resolve().parent

DATASET_PATH = BASE_DIR / "RT_IOT2022.csv"

HANDOFF_PATH = BASE_DIR / "Step6_RT_Risk_Assessment_Results" / "RT_Step7_Handoff.csv"
OUT_DIR = BASE_DIR / "Step7_RT_Rebuild_Package" / "outputs" / "attack_type_model"
OUT_DIR.mkdir(parents=True, exist_ok=True)
RANDOM_STATE = 42
TEST_SIZE = 0.20
EXPECTED_TEST_ROWS = 23585

# Frozen RT-Step 6 MI Top-10 feature list; this separate classifier uses the
# same selected representation and does not recompute or retune Step 6.
FEATURES = [
    "fwd_pkts_payload.avg", "fwd_pkts_payload.max", "fwd_subflow_bytes",
    "flow_pkts_payload.tot", "flow_pkts_payload.std", "fwd_pkts_payload.tot",
    "bwd_subflow_bytes", "flow_iat.min", "flow_pkts_payload.max",
    "flow_pkts_payload.avg",
]
NORMAL_CLASSES = {"Thing_Speak", "MQTT_Publish", "Wipro_bulb"}

def attack_family(value: str) -> str:
    name = str(value)
    if name in NORMAL_CLASSES:
        return "BENIGN"
    upper = name.upper()
    if "ARP" in upper:
        return "SPOOFING_MITM"
    if "NMAP" in upper:
        return "RECONNAISSANCE"
    if "DOS" in upper or "DDOS" in upper or "SLOWLORIS" in upper:
        return "DOS_DDOS"
    if "BRUTE" in upper or "SSH" in upper or "METASPLOIT" in upper:
        return "BRUTE_FORCE"
    return "UNKNOWN"


def main():
    if not DATASET_PATH.exists() or not HANDOFF_PATH.exists():
        raise FileNotFoundError(f"Required files: {DATASET_PATH} and {HANDOFF_PATH}")
    raw = pd.read_csv(DATASET_PATH)
    if "Unnamed: 0" in raw.columns:
        raw = raw.drop(columns=["Unnamed: 0"])
    raw = raw.drop_duplicates(keep="first").reset_index(drop=True)
    if "bwd_URG_flag_count" in raw.columns:
        raw = raw.drop(columns=["bwd_URG_flag_count"])
    if "service" in raw.columns:
        raw["service"] = raw["service"].replace("-", "unknown").fillna("unknown")
    if raw.isna().any().any():
        raise ValueError("Missing values remain after reproducing Step 6 cleaning.")
    numeric = raw.select_dtypes(include=[np.number]).columns
    if np.isinf(raw[numeric].to_numpy()).any():
        raise ValueError("Infinite numeric values remain after Step 6 cleaning.")
    missing_features = sorted(set(FEATURES) - set(raw.columns))
    if missing_features:
        raise KeyError(f"Frozen MI features missing from dataset: {missing_features}")
    if "Attack_type" not in raw.columns:
        raise KeyError("Attack_type column missing.")

    # Match Step 6's binary stratified holdout exactly; preserve test-row order.
    y_type = raw["Attack_type"].astype(str)
    y_binary = (~y_type.isin(NORMAL_CLASSES)).astype(int)
    train_idx, test_idx = train_test_split(
        raw.index.to_numpy(), test_size=TEST_SIZE, stratify=y_binary,
        random_state=RANDOM_STATE,
    )
    handoff = pd.read_csv(HANDOFF_PATH)
    if len(test_idx) != EXPECTED_TEST_ROWS or len(handoff) != EXPECTED_TEST_ROWS:
        raise AssertionError(f"Expected {EXPECTED_TEST_ROWS} test rows; got split={len(test_idx)}, handoff={len(handoff)}")
    actual_test_types = y_type.iloc[test_idx].reset_index(drop=True)
    if not actual_test_types.equals(handoff["Actual_Attack_Type"].astype(str).reset_index(drop=True)):
        raise AssertionError(
            "Row-alignment check failed: independently recreated test labels do not match the Step 6 handoff order. "
            "Stop; do not merge predictions by row position."
        )

    X = raw[FEATURES].astype(np.float32)
    model = RandomForestClassifier(
        n_estimators=250, class_weight="balanced_subsample",
        random_state=RANDOM_STATE, n_jobs=-1, min_samples_leaf=1,
    )
    model.fit(X.iloc[train_idx], y_type.iloc[train_idx])
    probabilities = model.predict_proba(X.iloc[test_idx])
    predicted = model.classes_[np.argmax(probabilities, axis=1)]
    confidence = probabilities.max(axis=1)

    out = pd.DataFrame({
        "Test_Row_Index": test_idx,
        "Predicted_Attack_Type": predicted,
        "Predicted_Attack_Family": [attack_family(v) for v in predicted],
        "Attack_Type_Prediction_Confidence": confidence,
        # Evaluation-only; the decision script must never use this field at runtime.
        "Actual_Attack_Type_Evaluation_Only": actual_test_types.to_numpy(),
    })
    out.to_csv(OUT_DIR / "RT_Predicted_Attack_Type_Handoff.csv", index=False)
    joblib.dump({"model": model, "features": FEATURES, "random_state": RANDOM_STATE}, OUT_DIR / "RT_Multiclass_Attack_Type_Model.joblib")

    labels = list(model.classes_)
    family_true = [attack_family(v) for v in actual_test_types]
    family_pred = [attack_family(v) for v in predicted]
    evaluation = {
        "dataset": "RT-IoT2022",
        "model_role": "separate attack-type context model; not the Step 6 binary risk model",
        "training_records": int(len(train_idx)),
        "independent_test_records": int(len(test_idx)),
        "features": FEATURES,
        "model": "RandomForestClassifier(n_estimators=250, class_weight=balanced_subsample, random_state=42)",
        "attack_type_accuracy": float(accuracy_score(actual_test_types, predicted)),
        "attack_type_classification_report": classification_report(actual_test_types, predicted, output_dict=True, zero_division=0),
        "attack_type_confusion_matrix_labels": labels,
        "attack_type_confusion_matrix": confusion_matrix(actual_test_types, predicted, labels=labels).tolist(),
        "family_accuracy": float(accuracy_score(family_true, family_pred)),
        "family_classification_report": classification_report(family_true, family_pred, output_dict=True, zero_division=0),
        "family_confusion_matrix_labels": sorted(set(family_true) | set(family_pred)),
        "runtime_predictions_use_ground_truth": False,
        "row_alignment_verified_against_step6_handoff": True,
        "step6_binary_model_calibration_thresholds_modified": False,
        "caveat": "This is a separate context classifier evaluated on the independent test set. Report per-class metrics and support, not accuracy alone; do not tune policy against these test results.",
    }
    with open(OUT_DIR / "RT_Attack_Type_Model_Evaluation.json", "w", encoding="utf-8") as f:
        json.dump(evaluation, f, indent=2)
    per_class = pd.Series(actual_test_types).value_counts().rename_axis("Actual_Attack_Type").reset_index(name="Test_Support")
    per_class.to_csv(OUT_DIR / "RT_Attack_Type_Test_Class_Support.csv", index=False)
    print("ATTACK-TYPE CONTEXT MODEL COMPLETE")
    print(f"Training rows: {len(train_idx):,}; independent test rows: {len(test_idx):,}")
    print(f"Attack-type accuracy: {evaluation['attack_type_accuracy']:.4f}")
    print(f"Family accuracy: {evaluation['family_accuracy']:.4f}")
    print("Step 6 binary model, calibration, and thresholds were not modified.")
    print(f"Predictions: {OUT_DIR / 'RT_Predicted_Attack_Type_Handoff.csv'}")

if __name__ == "__main__":
    main()
