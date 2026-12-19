
from pathlib import Path
from datetime import datetime, timezone
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


BASE_DIR = Path(__file__).resolve().parent
HANDOFF = BASE_DIR / "Step6_RT_Risk_Assessment_Results" / "RT_Step7_Handoff.csv"
PREDICTIONS = (
    BASE_DIR / "Step7_RT_Rebuild_Package" / "outputs" /
    "attack_type_model" / "RT_Predicted_Attack_Type_Handoff.csv"
)
OUT = BASE_DIR / "Step7_RT_Rebuild_Package" / "outputs" / "decision_results"

EXPECTED_ROWS = 23585
LOW_THRESHOLD = 87.45697074
HIGH_THRESHOLD = 99.36622276
SECOND_STAGE_BOUNDARY = 43.72848537

ACTIONS = [
    "NORMAL_ACCESS",
    "ENHANCED_MONITORING",
    "SECOND_STAGE_REVIEW",
    "RESTRICT_ACCESS",
    "ISOLATE_DEVICE",
    "BLOCK_TRAFFIC",
]
ACTION_RANK = {action: rank for rank, action in enumerate(ACTIONS)}

BASELINE_ACTION = {
    "LOW-STABLE": "NORMAL_ACCESS",
    "LOW-REVIEW": "SECOND_STAGE_REVIEW",
    "MEDIUM": "ENHANCED_MONITORING",
    "HIGH": "ISOLATE_DEVICE",
}

# Proposed policy; do not describe as supervisor-approved until confirmed.
FAMILY_POLICY = {
    "BENIGN": {"Severity": "NONE", "Action": "NORMAL_ACCESS"},
    "RECONNAISSANCE": {"Severity": "MODERATE", "Action": "ENHANCED_MONITORING"},
    "SPOOFING_MITM": {"Severity": "HIGH", "Action": "RESTRICT_ACCESS"},
    "BRUTE_FORCE": {"Severity": "HIGH", "Action": "RESTRICT_ACCESS"},
    "DOS_DDOS": {"Severity": "CRITICAL", "Action": "BLOCK_TRAFFIC"},
    "UNKNOWN": {"Severity": "UNKNOWN", "Action": "ENHANCED_MONITORING"},
}


def require_columns(df, required, label):
    missing = sorted(set(required) - set(df.columns))
    if missing:
        raise ValueError(f"{label} is missing required columns: {missing}")


def save_csv(df, filename, index=False):
    df.to_csv(OUT / filename, index=index)


def action_for_family(family):
    """Map a predicted family to the proposed family-context action."""
    return FAMILY_POLICY.get(str(family), FAMILY_POLICY["UNKNOWN"])


def resolve_decision(row):
    """Resolve final action from risk baseline plus predicted family context."""
    status = row["Operational_Low_Status"]
    risk = row["Risk_Level_Step7"]

    # LOW records use the low-status split; MEDIUM and HIGH records use
    # their risk-level baseline because NOT_APPLICABLE is expected for them.
    if risk == "LOW":
        if status not in ("LOW-STABLE", "LOW-REVIEW"):
            raise ValueError(f"Unexpected LOW risk/status combination: {risk}/{status}")
        baseline = BASELINE_ACTION[status]
    elif risk in ("MEDIUM", "HIGH"):
        if status != "NOT_APPLICABLE":
            raise ValueError(f"Unexpected {risk} risk/status combination: {risk}/{status}")
        baseline = BASELINE_ACTION[risk]
    else:
        raise ValueError(f"Unexpected risk state: {risk}/{status}")

    family = row["Predicted_Attack_Family"]
    family_policy = action_for_family(family)
    family_action = family_policy["Action"]

    # LOW-REVIEW is a required review workflow, not a cap on the final
    # security action. Preserve the review requirement separately, while
    # allowing the stronger of the risk baseline and family-context action
    # to determine Final_Decision.
    requires_second_stage_review = status == "LOW-REVIEW"
    final_action = max(
        [baseline, family_action],
        key=lambda action: ACTION_RANK[action],
    )

    # Explicit containment safeguard for HIGH risk with unknown family.
    if risk == "HIGH" and str(family) == "UNKNOWN":
        final_action = max(
            [final_action, "ISOLATE_DEVICE"],
            key=lambda action: ACTION_RANK[action],
        )

    reason = (
        f"BASELINE={status}:{baseline};"
        f"PREDICTED_FAMILY={family};"
        f"FAMILY_SEVERITY={family_policy['Severity']};"
        f"SECOND_STAGE_REVIEW_REQUIRED={requires_second_stage_review}"
    )
    return pd.Series(
        [
            baseline,
            family_action,
            family_policy["Severity"],
            final_action,
            reason,
            requires_second_stage_review,
        ]
    )


def main():
    OUT.mkdir(parents=True, exist_ok=True)

    if not HANDOFF.exists():
        raise FileNotFoundError(f"Step 6 handoff not found: {HANDOFF}")
    if not PREDICTIONS.exists():
        raise FileNotFoundError(
            "Attack-type prediction handoff not found. Run the prediction "
            f"script first. Expected: {PREDICTIONS}"
        )

    handoff = pd.read_csv(HANDOFF)
    predictions = pd.read_csv(PREDICTIONS)

    if len(handoff) != EXPECTED_ROWS or len(predictions) != EXPECTED_ROWS:
        raise ValueError(
            f"Expected {EXPECTED_ROWS} rows; "
            f"handoff={len(handoff)}, predictions={len(predictions)}"
        )

    require_columns(
        handoff,
        [
            "Risk_Score", "Calibrated_P_Attack", "Risk_Level",
            "Step6_LOW_Threshold", "Step6_HIGH_Threshold",
            "Step6_SECOND_STAGE_Boundary", "GroundTruth_Use",
            "Actual_Attack_Type", "Actual_Attack_Family",
            "Actual_Risk_Label_Name",
        ],
        "Step 6 handoff",
    )
    require_columns(
        predictions,
        [
            "Predicted_Attack_Type", "Predicted_Attack_Family",
            "Attack_Type_Prediction_Confidence",
            "Actual_Attack_Type_Evaluation_Only",
        ],
        "Prediction handoff",
    )

    # Alignment check: actual labels are compared only to detect row alignment.
    actual_handoff = handoff["Actual_Attack_Type"].astype(str).reset_index(drop=True)
    actual_prediction = (
        predictions["Actual_Attack_Type_Evaluation_Only"]
        .astype(str).reset_index(drop=True)
    )
    if not actual_prediction.equals(actual_handoff):
        raise ValueError(
            "Prediction rows do not align with Step 6 handoff by actual "
            "attack type. No decisions were generated."
        )

    # Preserve and verify frozen Step 6 thresholds.
    for col, expected in [
        ("Step6_LOW_Threshold", LOW_THRESHOLD),
        ("Step6_HIGH_Threshold", HIGH_THRESHOLD),
        ("Step6_SECOND_STAGE_Boundary", SECOND_STAGE_BOUNDARY),
    ]:
        values = pd.to_numeric(handoff[col], errors="raise")
        if not np.allclose(values, expected, atol=1e-10, rtol=0):
            raise ValueError(f"Frozen threshold mismatch in {col}")

    if not handoff["GroundTruth_Use"].astype(str).eq("evaluation_only").all():
        raise ValueError("GroundTruth_Use must be evaluation_only for every row")

    df = handoff.copy()
    df["Risk_Score"] = pd.to_numeric(df["Risk_Score"], errors="raise")
    df["Calibrated_P_Attack"] = pd.to_numeric(
        df["Calibrated_P_Attack"], errors="raise"
    )
    if not np.isfinite(df["Risk_Score"]).all():
        raise ValueError("Risk_Score contains non-finite values")
    if not np.isfinite(df["Calibrated_P_Attack"]).all():
        raise ValueError("Calibrated_P_Attack contains non-finite values")
    if not np.allclose(
        df["Risk_Score"], df["Calibrated_P_Attack"] * 100,
        atol=1e-8, rtol=0,
    ):
        raise ValueError("Risk_Score is inconsistent with calibrated probability")

    computed_risk = np.select(
        [df["Risk_Score"] < LOW_THRESHOLD, df["Risk_Score"] < HIGH_THRESHOLD],
        ["LOW", "MEDIUM"],
        default="HIGH",
    )
    if not pd.Series(computed_risk, index=df.index).equals(
        df["Risk_Level"].astype(str)
    ):
        raise ValueError("Computed risk levels differ from frozen Step 6 Risk_Level")

    df["Risk_Level_Step7"] = computed_risk
    df["Operational_Low_Status"] = np.select(
        [
            (df["Risk_Level_Step7"] == "LOW")
            & (df["Risk_Score"] < SECOND_STAGE_BOUNDARY),
            (df["Risk_Level_Step7"] == "LOW")
            & (df["Risk_Score"] >= SECOND_STAGE_BOUNDARY),
        ],
        ["LOW-STABLE", "LOW-REVIEW"],
        default="NOT_APPLICABLE",
    )

    df["Predicted_Attack_Type"] = predictions[
        "Predicted_Attack_Type"
    ].astype(str).to_numpy()
    df["Predicted_Attack_Family"] = predictions[
        "Predicted_Attack_Family"
    ].fillna("UNKNOWN").astype(str).replace("", "UNKNOWN").to_numpy()
    df["Attack_Type_Prediction_Confidence"] = pd.to_numeric(
        predictions["Attack_Type_Prediction_Confidence"], errors="raise"
    ).to_numpy()
    confidence = df["Attack_Type_Prediction_Confidence"]
    if not np.isfinite(confidence).all() or not confidence.between(0, 1).all():
        raise ValueError("Prediction confidence must be finite and between 0 and 1")

    df[
        [
            "Risk_Baseline_Action",
            "Family_Context_Action",
            "Predicted_Family_Policy_Severity",
            "Final_Decision",
            "Decision_Reason",
            "Second_Stage_Review_Required",
        ]
    ] = df.apply(resolve_decision, axis=1)

    df["Final_Decision_Rank"] = df["Final_Decision"].map(ACTION_RANK)
    df["Risk_Baseline_Rank"] = df["Risk_Baseline_Action"].map(ACTION_RANK)
    df["GroundTruth_Used_For_Runtime_Decision"] = False

    # Invariant checks.
    if not df["Final_Decision"].isin(ACTIONS).all():
        raise AssertionError("Unexpected final action")
    if len(df) != EXPECTED_ROWS or df["Final_Decision"].isna().any():
        raise AssertionError("Invalid final decision count or missing decisions")
    low_review_mask = df["Operational_Low_Status"] == "LOW-REVIEW"
    if not df.loc[
        low_review_mask, "Second_Stage_Review_Required"
    ].eq(True).all():
        raise AssertionError("LOW-REVIEW review requirement was not preserved")
    if (
        df["Final_Decision_Rank"] < df["Risk_Baseline_Rank"]
    ).any():
        raise AssertionError("Final decision weakened a risk baseline")
    if not df.loc[
        (df["Risk_Level_Step7"] == "HIGH")
        & (df["Predicted_Attack_Family"] == "UNKNOWN"),
        "Final_Decision",
    ].map(ACTION_RANK).ge(ACTION_RANK["ISOLATE_DEVICE"]).all():
        raise AssertionError("HIGH + UNKNOWN safeguard failed")
    if df["GroundTruth_Used_For_Runtime_Decision"].any():
        raise AssertionError("Ground truth appears to have been used at runtime")

    # Evaluation-only reference. This is NOT an operational ground-truth action.
    # Unknown actual families receive monitoring as a documented fallback.
    actual_family = df["Actual_Attack_Family"].fillna("UNKNOWN").astype(str)
    df["Evaluation_Reference_Action"] = actual_family.map(
        {family: policy["Action"] for family, policy in FAMILY_POLICY.items()}
    ).fillna("ENHANCED_MONITORING")
    df["Evaluation_Reference_Disagreement"] = (
        df["Final_Decision"] != df["Evaluation_Reference_Action"]
    )
    df["Evaluation_Reference_Disagreement_Reason"] = np.where(
        df["Evaluation_Reference_Disagreement"],
        "Final risk-based action differs from actual-family-only reference",
        "Final action agrees with actual-family-only reference",
    )

    # Policy compliance is evaluated separately from reference disagreement.
    df["Policy_Baseline_Not_Weakened"] = (
        df["Final_Decision_Rank"] >= df["Risk_Baseline_Rank"]
    )
    # LOW-REVIEW is preserved as a required workflow flag, independently of
    # the final security action selected by risk/family precedence.
    df["Policy_LOW_REVIEW_Preserved"] = (
        (~low_review_mask) | df["Second_Stage_Review_Required"].eq(True)
    )
    df["Policy_HIGH_UNKNOWN_Contained"] = True
    high_unknown_mask = (
        (df["Risk_Level_Step7"] == "HIGH")
        & (df["Predicted_Attack_Family"] == "UNKNOWN")
    )
    df.loc[high_unknown_mask, "Policy_HIGH_UNKNOWN_Contained"] = (
        df.loc[high_unknown_mask, "Final_Decision_Rank"]
        >= ACTION_RANK["ISOLATE_DEVICE"]
    )
    policy_checks = [
        "Policy_Baseline_Not_Weakened",
        "Policy_LOW_REVIEW_Preserved",
        "Policy_HIGH_UNKNOWN_Contained",
    ]
    if not df[policy_checks].all().all():
        raise AssertionError("At least one policy invariant failed")

    # Summaries.
    risk_action = pd.crosstab(
        df["Risk_Level_Step7"], df["Final_Decision"]
    ).reindex(index=["LOW", "MEDIUM", "HIGH"], columns=ACTIONS, fill_value=0)
    risk_action["TOTAL"] = risk_action.sum(axis=1)
    save_csv(risk_action, "RT_Step7_Risk_by_Final_Action.csv", index=True)

    family_action = pd.crosstab(
        df["Predicted_Attack_Family"], df["Final_Decision"]
    ).reindex(columns=ACTIONS, fill_value=0)
    family_action["TOTAL"] = family_action.sum(axis=1)
    save_csv(family_action, "RT_Step7_Predicted_Family_by_Final_Action.csv", index=True)

    family_risk = pd.crosstab(
        df["Predicted_Attack_Family"], df["Risk_Level_Step7"]
    ).reindex(columns=["LOW", "MEDIUM", "HIGH"], fill_value=0)
    family_risk["TOTAL"] = family_risk.sum(axis=1)
    save_csv(family_risk, "RT_Step7_Predicted_Family_by_Risk.csv", index=True)

    actual_family_action = pd.crosstab(
        df["Actual_Attack_Family"], df["Final_Decision"]
    ).reindex(columns=ACTIONS, fill_value=0)
    actual_family_action["TOTAL"] = actual_family_action.sum(axis=1)
    save_csv(actual_family_action, "RT_Step7_Actual_Family_Evaluation_Audit.csv", index=True)

    policy_table = pd.DataFrame([
        {
            "Predicted_Attack_Family": family,
            "Policy_Severity": policy["Severity"],
            "Family_Recommended_Action": policy["Action"],
            "Action_Rank": ACTION_RANK[policy["Action"]],
        }
        for family, policy in FAMILY_POLICY.items()
    ])
    save_csv(policy_table, "RT_Step7_Family_Policy_Severity.csv")

    action_dist = (
        df["Final_Decision"].value_counts()
        .reindex(ACTIONS, fill_value=0)
        .rename_axis("Final_Decision")
        .reset_index(name="Count")
    )
    action_dist["Percentage"] = action_dist["Count"] / len(df) * 100
    save_csv(action_dist, "RT_Step7_Final_Action_Distribution.csv")

    low_dist = (
        df["Operational_Low_Status"].value_counts()
        .reindex(["LOW-STABLE", "LOW-REVIEW", "NOT_APPLICABLE"], fill_value=0)
        .rename_axis("Operational_Low_Status")
        .reset_index(name="Count")
    )
    low_dist["Percentage"] = low_dist["Count"] / len(df) * 100
    save_csv(low_dist, "RT_Step7_LOW_Status_Distribution.csv")

    # Reference disagreement report; not labelled as policy errors.
    disagreement_report = (
        df.groupby(
            [
                "Actual_Attack_Family",
                "Evaluation_Reference_Action",
                "Final_Decision",
                "Evaluation_Reference_Disagreement",
            ],
            dropna=False,
        ).size().reset_index(name="Count")
    )
    save_csv(disagreement_report, "RT_Step7_Evaluation_Reference_Disagreements.csv")

    # Attack-type confusion pairs are evaluation-only.
    prediction_pairs = pd.DataFrame({
        "Actual_Attack_Type_Evaluation_Only": df["Actual_Attack_Type"].astype(str),
        "Predicted_Attack_Type": df["Predicted_Attack_Type"].astype(str),
    })
    prediction_pairs = (
        prediction_pairs.groupby(
            ["Actual_Attack_Type_Evaluation_Only", "Predicted_Attack_Type"]
        ).size().reset_index(name="Count")
    )
    save_csv(prediction_pairs, "RT_Step7_Attack_Type_Confusions_Long.csv")

    # Class support audit, evaluation-only.
    support = (
        df["Actual_Attack_Type"].value_counts()
        .rename_axis("Actual_Attack_Type_Evaluation_Only")
        .reset_index(name="Test_Support")
    )
    support["Low_Support_Fewer_Than_30"] = support["Test_Support"] < 30
    save_csv(support, "RT_Step7_Low_Support_Class_Audit.csv")

    # Operational risk metrics: actual risk labels are used only for evaluation.
    true_attack = df["Actual_Risk_Label_Name"].eq("Attack")
    true_benign = df["Actual_Risk_Label_Name"].eq("Normal")
    low_mask = df["Risk_Level_Step7"].eq("LOW")
    low_review = df["Operational_Low_Status"].eq("LOW-REVIEW")
    medium = df["Risk_Level_Step7"].eq("MEDIUM")

    low_attack_count = int((low_mask & true_attack).sum())
    low_review_attack_count = int((low_review & true_attack).sum())
    low_review_benign_count = int((low_review & true_benign).sum())
    total_benign = int(true_benign.sum())

    mismatch_count = int(df["Evaluation_Reference_Disagreement"].sum())
    summary = {
        "dataset": "RT-IoT2022",
        "step": 7,
        "independent_test_records": int(len(df)),
        "risk_distribution": {
            risk: int(df["Risk_Level_Step7"].eq(risk).sum())
            for risk in ["LOW", "MEDIUM", "HIGH"]
        },
        "low_status_distribution": {
            status: int(df["Operational_Low_Status"].eq(status).sum())
            for status in ["LOW-STABLE", "LOW-REVIEW", "NOT_APPLICABLE"]
        },
        "low_attack_count": low_attack_count,
        "low_review_attack_count": low_review_attack_count,
        "low_review_attack_capture_percent": (
            100 * low_review_attack_count / low_attack_count
            if low_attack_count else None
        ),
        "low_review_benign_count": low_review_benign_count,
        "benign_low_review_rate_percent": (
            100 * low_review_benign_count / total_benign
            if total_benign else None
        ),
        "medium_count": int(medium.sum()),
        "medium_benign_count": int((medium & true_benign).sum()),
        "medium_attack_count": int((medium & true_attack).sum()),
        "medium_share_all_records_percent": 100 * int(medium.sum()) / len(df),
        "evaluation_reference_disagreements": mismatch_count,
        "evaluation_reference_disagreement_percent": 100 * mismatch_count / len(df),
        "evaluation_reference_definition": (
            "Action derived from actual attack family only; disagreement is not "
            "automatically a security-policy violation."
        ),
        "policy_invariant_failures": 0,
        "policy_invariant_checks": {
            "family_context_never_weakens_baseline": bool(
                df["Policy_Baseline_Not_Weakened"].all()
            ),
            "low_review_review_requirement_preserved": bool(df["Policy_LOW_REVIEW_Preserved"].all()),
            "high_unknown_at_least_isolate": bool(
                df["Policy_HIGH_UNKNOWN_Contained"].all()
            ),
            "ground_truth_used_for_runtime_decision": False,
        },
        "step6_binary_model_retrained": False,
        "step6_calibration_refitted": False,
        "thresholds_retuned": False,
        "network_enforcement_executed": False,
        "policy_status": "PROPOSED_PENDING_SUPERVISOR_CONFIRMATION",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
    }
    with open(OUT / "RT_Step7_Final_Summary.json", "w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2)

    metadata = {
        "dataset": "RT-IoT2022",
        "step": 7,
        "independent_test_records": int(len(df)),
        "frozen_low_threshold": LOW_THRESHOLD,
        "frozen_high_threshold": HIGH_THRESHOLD,
        "frozen_second_stage_boundary": SECOND_STAGE_BOUNDARY,
        "step6_binary_model_retrained": False,
        "step6_calibration_refitted": False,
        "thresholds_retuned": False,
        "runtime_inputs": [
            "Risk_Score", "Risk_Level_Step7",
            "Predicted_Attack_Type", "Predicted_Attack_Family",
        ],
        "actual_labels_use": "evaluation only",
        "family_context_can_weaken_baseline": False,
        "low_review_handling": "Review requirement is preserved separately; final action follows risk/family precedence",
        "high_unknown_safeguard": "HIGH remains at least ISOLATE_DEVICE",
        "network_enforcement_executed": False,
        "action_order": ACTION_RANK,
        "family_policy": FAMILY_POLICY,
        "policy_status": "PROPOSED_PENDING_SUPERVISOR_CONFIRMATION",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
    }
    with open(OUT / "RT_Step7_Policy_Metadata.json", "w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=2)

    # Save decision output with explicit evaluation-only field naming.
    save_csv(df, "RT_Step7_Decision_Output.csv")

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(action_dist["Final_Decision"], action_dist["Count"])
    ax.set_title("RT-IoT2022 Step 7 Final Decision Distribution")
    ax.set_xlabel("Final decision")
    ax.set_ylabel("Record count")
    ax.tick_params(axis="x", rotation=25)
    fig.tight_layout()
    fig.savefig(OUT / "RT_Step7_Final_Decision_Distribution.png", dpi=200)
    plt.close(fig)

    # -----------------------------------------------------------------------
    # Terminal report: display the main results directly after execution.
    # CSV/JSON outputs are retained as an audit trail, but opening them is not
    # required to inspect the key Step 7 results.
    # -----------------------------------------------------------------------
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", None)
    pd.set_option("display.max_rows", 100)
    pd.set_option("display.max_colwidth", 36)

    print("\\n" + "=" * 100)
    print("RT-IoT2022 STEP 7 — COMPLETE TERMINAL REPORT")
    print("=" * 100)
    print(f"Dataset records processed : {len(df):,}")
    print(f"Expected records           : {EXPECTED_ROWS:,}")
    print(f"Final decisions assigned   : {df['Final_Decision'].notna().sum():,}")
    print(f"Decision totals reconcile   : {int(action_dist['Count'].sum()) == EXPECTED_ROWS}")
    print(f"Ground truth used at runtime: {bool(df['GroundTruth_Used_For_Runtime_Decision'].any())}")
    print("Step 6 model retrained      : False")
    print("Calibration refitted        : False")
    print("Thresholds retuned          : False")
    print("Network enforcement run     : False")

    print("\\n" + "-" * 100)
    print("1) RISK DISTRIBUTION")
    print("-" * 100)
    risk_dist = (
        df["Risk_Level_Step7"].value_counts()
        .reindex(["LOW", "MEDIUM", "HIGH"], fill_value=0)
        .rename_axis("Risk_Level").reset_index(name="Count")
    )
    risk_dist["Percentage"] = (risk_dist["Count"] / len(df) * 100).round(2)
    print(risk_dist.to_string(index=False))

    print("\\n" + "-" * 100)
    print("2) FINAL ACTION DISTRIBUTION")
    print("-" * 100)
    print(action_dist.to_string(index=False))
    print(f"TOTAL FINAL ACTIONS: {int(action_dist['Count'].sum()):,} (expected {EXPECTED_ROWS:,})")

    print("\\n" + "-" * 100)
    print("3) TABLE A — RISK LEVEL × FINAL ACTION")
    print("-" * 100)
    print(risk_action.to_string())
    print(f"TABLE A GRAND TOTAL: {int(risk_action['TOTAL'].sum()):,}")

    print("\\n" + "-" * 100)
    print("4) TABLE B — PREDICTED ATTACK FAMILY × FINAL ACTION")
    print("-" * 100)
    print(family_action.to_string())
    print(f"TABLE B GRAND TOTAL: {int(family_action['TOTAL'].sum()):,}")

    print("\\n" + "-" * 100)
    print("5) FAMILY POLICY SEVERITY TABLE")
    print("-" * 100)
    print(policy_table[[
        "Predicted_Attack_Family", "Policy_Severity", "Family_Recommended_Action"
    ]].to_string(index=False))
    print("NOTE: This is the proposed policy mapping; it is not supervisor-approved unless confirmed.")

    print("\\n" + "-" * 100)
    print("6) PREDICTED ATTACK FAMILY × RISK LEVEL")
    print("-" * 100)
    print(family_risk.to_string())
    print(f"TABLE GRAND TOTAL: {int(family_risk['TOTAL'].sum()):,}")

    print("\\n" + "-" * 100)
    print("7) LOW-REVIEW AND MEDIUM EVALUATION STATISTICS")
    print("-" * 100)
    print(f"LOW-risk records                         : {int(low_mask.sum()):,}")
    print(f"LOW-risk records labelled attack (eval.) : {low_attack_count:,}")
    print(f"LOW-REVIEW attack records captured       : {low_review_attack_count:,}")
    print(f"LOW-REVIEW attack capture rate           : {summary['low_review_attack_capture_percent']:.2f}%")
    print(f"LOW-REVIEW benign records (eval.)         : {low_review_benign_count:,}")
    print(f"Benign LOW-REVIEW rate                    : {summary['benign_low_review_rate_percent']:.2f}%")
    print(f"MEDIUM records                            : {int(medium.sum()):,}")
    print(f"MEDIUM benign records (eval.)             : {summary['medium_benign_count']:,}")
    print(f"MEDIUM attack records (eval.)             : {summary['medium_attack_count']:,}")
    print(f"MEDIUM share of all records               : {summary['medium_share_all_records_percent']:.2f}%")

    print("\\n" + "-" * 100)
    print("8) POLICY VALIDATION")
    print("-" * 100)
    print(f"Policy invariant failures                : {summary['policy_invariant_failures']}")
    print(f"Family context never weakens baseline    : {summary['policy_invariant_checks']['family_context_never_weakens_baseline']}")
    print(f"LOW-REVIEW review requirement preserved  : {summary['policy_invariant_checks']['low_review_review_requirement_preserved']}")
    print(f"HIGH + UNKNOWN remains at least isolate  : {summary['policy_invariant_checks']['high_unknown_at_least_isolate']}")
    print(f"Reference disagreements (evaluation only): {mismatch_count:,} ({summary['evaluation_reference_disagreement_percent']:.2f}%)")
    print("Reminder: reference disagreement is not automatically a policy violation.")

    print("\\n" + "-" * 100)
    print("9) OUTPUTS AND RECONCILIATION CHECK")
    print("-" * 100)
    print(f"Audit files saved in: {OUT}")
    print("The key tables above are printed in this terminal; CSV/JSON copies are retained for traceability.")
    if len(df) != EXPECTED_ROWS or int(action_dist["Count"].sum()) != EXPECTED_ROWS:
        print("RECONCILIATION STATUS: FAILED — inspect counts before submitting.")
    else:
        print("RECONCILIATION STATUS: PASS — final action totals equal the expected record count.")
    print("LOW-REVIEW is retained as a review requirement, separate from final action.")
    print("Family policy remains proposed pending supervisor confirmation.")
    print("=" * 100)


if __name__ == "__main__":
    main()
