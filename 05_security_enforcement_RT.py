from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

SCRIPT_TITLE = "STEP 10 — RT-IoT2022 SECURITY ENFORCEMENT POLICY MAPPING & AUDIT"
SCRIPT_VERSION = "RT-Step10-v2.1"
EXPECTED_RECORDS = 23_585
# Reference distribution for the corrected Step 7 output (23,585 records).
# These counts are a reconciliation baseline, not evidence of supervisor approval.
STEP7_REFERENCE_COUNTS = {
    "NORMAL_ACCESS": 2373,
    "ENHANCED_MONITORING": 356,
    "SECOND_STAGE_REVIEW": 5,
    "RESTRICT_ACCESS": 239,
    "ISOLATE_DEVICE": 2582,
    "BLOCK_TRAFFIC": 18030,
}
POLICY_MAP = {
    "NORMAL_ACCESS": {"policy": "NORMAL_ACCESS_POLICY", "state": "NORMAL", "description": "Preserve standard authorized activity"},
    "ENHANCED_MONITORING": {"policy": "ENHANCED_MONITORING", "state": "MONITORED", "description": "Preserve required connectivity with enhanced monitoring"},
    "SECOND_STAGE_REVIEW": {"policy": "SECOND_STAGE_REVIEW", "state": "REVIEW_REQUIRED", "description": "Route activity for controlled second-stage review"},
    "RESTRICT_ACCESS": {"policy": "RESTRICT_ACCESS", "state": "ACCESS_RESTRICTED", "description": "Restrict access to the explicitly permitted scope"},
    "ISOLATE_DEVICE": {"policy": "QUARANTINE_ISOLATION", "state": "QUARANTINED", "description": "Map to a quarantine/isolation policy"},
    "BLOCK_TRAFFIC": {"policy": "BLOCK_TRAFFIC", "state": "TRAFFIC_BLOCKED", "description": "Map to a traffic-blocking policy"},
}
# Used only to compare relative action strength in an audit; never changes the decision.
ACTION_RANK = {"NORMAL_ACCESS": 0, "ENHANCED_MONITORING": 1, "SECOND_STAGE_REVIEW": 2,
               "RESTRICT_ACCESS": 3, "ISOLATE_DEVICE": 4, "BLOCK_TRAFFIC": 5}
DECISION_NORMALIZED = {re.sub(r"[^a-z0-9]", "", k.lower()): k for k in POLICY_MAP}
GROUND_TRUTH_EXACT = {
    "actualrisklabelname", "actualattacktype", "actualattackfamily", "groundtruthuse",
    "groundtruthusedforruntimedecision", "groundtruthusedforruntime", "groundtruthusedforpolicy",
    "groundtruthusedforruntimedecision", "evaluationreferenceaction", "evaluationreferencedisagreement",
    "evaluationreferencedisagreementreason", "true label", "target label",
}
GROUND_TRUTH_TOKENS = ("groundtruth", "actualattack", "actualrisklabel", "evaluationreference",
                       "groundtruthuse", "truelabel", "targetlabel", "labelname")
SAFETY_FLAG_COLUMNS = {
    "Policy_Baseline_Not_Weakened": "Baseline policy not weakened",
    "Policy_LOW_REVIEW_Preserved": "LOW-risk review protection preserved",
    "Policy_HIGH_UNKNOWN_Contained": "HIGH/unknown-family containment preserved",
}
TRUE_VALUES = {"true", "1", "yes", "y", "pass", "passed", "preserved", "not_weakened", "contained"}
FALSE_VALUES = {"false", "0", "no", "n", "fail", "failed", "not_preserved", "weakened", "not_contained"}


def norm(value: Any) -> str:
    return re.sub(r"[^a-z0-9]", "", str(value).strip().lower())


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="RT-IoT2022 Step 10 policy mapping and audit.")
    p.add_argument("--input", required=True, help="Final reconciled Step 7 decision CSV.")
    p.add_argument("--output-dir", default="Step10_RT_Security_Enforcement_Results")
    p.add_argument("--preview", type=int, default=12, help="Record-level preview rows printed (default 12).")
    p.add_argument("--show-all", action="store_true", help="Print all record-level rows (may be very large).")
    p.add_argument("--no-export", action="store_true", help="Do not write output files.")
    p.add_argument("--allow-count-mismatch", action="store_true", help="Downgrade row/action count mismatches to WARN.")
    p.add_argument("--strict-family-action", action="store_true", help="Treat final actions weaker than Family_Context_Action as FAIL, not WARN.")
    return p.parse_args()


def heading(title: str) -> None:
    print("\n" + "=" * 110 + f"\n{title}\n" + "=" * 110)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def add_check(checks: list[dict[str, str]], name: str, status: str, detail: str) -> None:
    checks.append({"Check": name, "Status": status, "Detail": detail})


def print_table(title: str, df: pd.DataFrame, max_rows: int = 80) -> None:
    heading(title)
    if df.empty:
        print("(no rows to display)")
        return
    with pd.option_context("display.max_columns", None, "display.width", 260,
                           "display.max_colwidth", 90, "display.max_rows", max_rows):
        print(df.to_string(index=False))


def find_column(columns: list[str], desired: str) -> str | None:
    target = norm(desired)
    for c in columns:
        if norm(c) == target:
            return c
    return None


def detect_ground_truth_columns(columns: list[str]) -> list[str]:
    found = []
    for c in columns:
        n = norm(c)
        if n in {norm(x) for x in GROUND_TRUTH_EXACT} or any(token in n for token in GROUND_TRUTH_TOKENS):
            found.append(c)
    return found


def parse_indicator(value: Any) -> str:
    if pd.isna(value):
        return "MISSING"
    s = str(value).strip().lower()
    compact = norm(s)
    if compact in {norm(x) for x in TRUE_VALUES}:
        return "TRUE"
    if compact in {norm(x) for x in FALSE_VALUES}:
        return "FALSE"
    # Free-text indicator values should be interpreted cautiously.
    if "evaluation only" in s or "not used" in s or "not used at runtime" in s or "evaluation_only" in s:
        return "FALSE"
    if "used at runtime" in s or "used for runtime" in s or "used for decision" in s:
        return "TRUE"
    return "UNRECOGNIZED"


def map_policy(value: Any) -> dict[str, str | None]:
    """Only Final_Decision is accepted; no label/family/ground-truth inputs."""
    decision = "" if pd.isna(value) else str(value).strip()
    canonical = DECISION_NORMALIZED.get(norm(decision))
    if canonical is None:
        return {"Enforcement_Policy": None, "Enforcement_State": None,
                "Policy_Description": None, "Mapping_Status": "UNMAPPED"}
    info = POLICY_MAP[canonical]
    return {"Enforcement_Policy": info["policy"], "Enforcement_State": info["state"],
            "Policy_Description": info["description"], "Mapping_Status": "MAPPED"}


def build_family_audits(frame: pd.DataFrame, decision_col: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, list[str]]:
    cols = list(frame.columns)
    family_col = find_column(cols, "Predicted_Attack_Family")  # Runtime family audit must use predicted, not actual/ground-truth family.
    severity_col = find_column(cols, "Predicted_Family_Policy_Severity")
    expected_col = find_column(cols, "Family_Context_Action")
    if family_col is None:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), []

    work = pd.DataFrame(index=frame.index)
    work["Attack_Family_Audit_Source"] = family_col
    work["Attack_Family"] = frame[family_col].astype("string").fillna("<MISSING>").str.strip().replace("", "<MISSING>")
    work["Final_Decision"] = frame[decision_col].astype("string").fillna("<MISSING>").str.strip()
    if severity_col:
        work["Policy_Severity"] = frame[severity_col].astype("string").fillna("<MISSING>").str.strip().replace("", "<MISSING>")
    else:
        work["Policy_Severity"] = "<NOT_AVAILABLE>"
    if expected_col:
        work["Family_Context_Action"] = frame[expected_col].astype("string").fillna("<MISSING>").str.strip().replace("", "<MISSING>")
    else:
        work["Family_Context_Action"] = "<NOT_AVAILABLE>"

    def compare(row: pd.Series) -> str:
        expected = DECISION_NORMALIZED.get(norm(row["Family_Context_Action"]))
        final = DECISION_NORMALIZED.get(norm(row["Final_Decision"]))
        if expected is None or final is None:
            return "NOT_COMPARABLE"
        if expected == final:
            return "MATCH"
        if ACTION_RANK[final] > ACTION_RANK[expected]:
            return "FINAL_MORE_RESTRICTIVE_THAN_FAMILY_CONTEXT"
        return "REVIEW_FINAL_LESS_RESTRICTIVE_THAN_FAMILY_CONTEXT"

    work["Family_Action_Audit"] = work.apply(compare, axis=1)
    by_family_action = (work.groupby(["Attack_Family", "Final_Decision"], dropna=False)
                        .size().reset_index(name="Record_Count")
                        .sort_values(["Attack_Family", "Final_Decision"]))
    by_family_severity_expected = (work.groupby(["Attack_Family", "Policy_Severity", "Family_Context_Action", "Final_Decision", "Family_Action_Audit"], dropna=False)
                                   .size().reset_index(name="Record_Count")
                                   .sort_values(["Attack_Family", "Policy_Severity", "Family_Context_Action", "Final_Decision"]))
    audit_summary = (work.groupby("Family_Action_Audit", dropna=False).size().reset_index(name="Record_Count")
                     .sort_values("Record_Count", ascending=False))
    family_fields = [family_col] + ([severity_col] if severity_col else []) + ([expected_col] if expected_col else [])
    return by_family_action, by_family_severity_expected, audit_summary, family_fields


def main() -> int:
    args = parse_args()
    input_path = Path(args.input).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    checks: list[dict[str, str]] = []
    heading(SCRIPT_TITLE)
    print(f"Script version     : {SCRIPT_VERSION}")
    print(f"Started local time : {datetime.now().astimezone().isoformat(timespec='seconds')}")
    print(f"Input CSV          : {input_path}")
    print(f"Output directory   : {output_dir}")
    print(f"Expected records   : {EXPECTED_RECORDS:,}")
    print("Execution scope    : frozen-decision policy mapping, safety audit, and output generation")
    print("Live enforcement   : NOT PERFORMED by this script")
    print("Policy mapping uses: Final_Decision ONLY; family/label fields are audit-only")

    if not input_path.is_file():
        print(f"[FATAL] Input CSV not found: {input_path}")
        return 2
    try:
        frame = pd.read_csv(input_path, low_memory=False)
    except Exception as exc:
        print(f"[FATAL] Could not read CSV: {type(exc).__name__}: {exc}")
        return 2

    rows = len(frame)
    cols = [str(c) for c in frame.columns]
    input_hash = sha256_file(input_path)
    decision_col = find_column(cols, "Final_Decision")
    heading("[1] INPUT FILE AND STRUCTURE")
    print(f"File name          : {input_path.name}\nFile SHA-256       : {input_hash}\nRows               : {rows:,}\nColumns            : {len(cols):,}")
    print("Column names:")
    for c in cols:
        print(f"  - {c}")
    add_check(checks, "Input file readable", "PASS", input_path.name)
    if decision_col is None:
        add_check(checks, "Final_Decision column identified", "FAIL", "Required decision column not found.")
        print_table("[FINAL] CHECKS", pd.DataFrame(checks))
        print("[FATAL] No Final_Decision column found. No mapping outputs created.")
        return 2
    add_check(checks, "Final_Decision column identified", "PASS", f"Selected column: {decision_col}")

    row_ok = rows == EXPECTED_RECORDS
    add_check(checks, "Expected RT-IoT2022 record count", "PASS" if row_ok else ("WARN" if args.allow_count_mismatch else "FAIL"),
              f"Expected {EXPECTED_RECORDS:,}; observed {rows:,}.")

    # Ground-truth / label detection is based on normalized names, not word-boundary regexes.
    gt_cols = detect_ground_truth_columns(cols)
    heading("[2] GROUND-TRUTH / EVALUATION COLUMN AUDIT")
    print(f"Detected columns    : {len(gt_cols)}")
    for c in gt_cols:
        print(f"  - {c}")
    print("Use for policy map  : NONE — mapping receives Final_Decision only.")
    gt_audit_rows = []
    for c in gt_cols:
        vals = frame[c].astype("string").fillna("<MISSING>").str.strip()
        value_counts = vals.value_counts(dropna=False)
        gt_audit_rows.append({"Column": c, "Observed_Values": "; ".join(f"{v}={int(n)}" for v, n in value_counts.items()),
                              "Unique_Values": int(vals.nunique(dropna=False)), "Rows": len(vals),
                              "Role": "AUDIT_ONLY_NOT_USED_FOR_POLICY_MAPPING"})
    gt_audit = pd.DataFrame(gt_audit_rows, columns=["Column", "Observed_Values", "Unique_Values", "Rows", "Role"])
    if not gt_cols:
        print("[WARN] No matching ground-truth names detected; review the printed source headers.")
        add_check(checks, "Ground-truth/evaluation columns detected", "WARN", "None detected by normalized-name rules; inspect source headers.")
    else:
        add_check(checks, "Ground-truth/evaluation columns detected", "PASS", f"Detected {len(gt_cols)} column(s): {gt_cols}")
    add_check(checks, "Ground-truth excluded from Step 10 mapping", "PASS", "map_policy accepts only the single Final_Decision value.")

    # Inspect any explicit runtime-use indicator without treating it as proof of upstream behaviour.
    indicator_cols = [c for c in gt_cols if norm(c) in {norm("GroundTruth_Use"), norm("GroundTruth_Used_For_Runtime_Decision"), norm("GroundTruth_Used_For_Runtime"), norm("GroundTruth_Used_For_Policy")}]
    indicator_rows = []
    for c in indicator_cols:
        states = frame[c].map(parse_indicator)
        counts = states.value_counts(dropna=False)
        indicator_rows.append({"Column": c, "Observed_States": "; ".join(f"{k}={int(v)}" for k, v in counts.items()),
                               "Status": "REVIEW" if any(k in {"TRUE", "UNRECOGNIZED", "MISSING"} for k in counts.index) else "INFO",
                               "Interpretation": "Indicator values need upstream Step 7 code/provenance confirmation; Step 10 did not use this field."})
    indicator_audit = pd.DataFrame(indicator_rows, columns=["Column", "Observed_States", "Status", "Interpretation"])
    print_table("[2A] EXPLICIT RUNTIME-USE INDICATOR AUDIT", indicator_audit)
    if indicator_rows and any(x["Status"] == "REVIEW" for x in indicator_rows):
        add_check(checks, "Ground-truth runtime-use indicator values", "WARN", "At least one indicator is true, missing, or unrecognized; review Step 7 provenance.")
    elif indicator_rows:
        add_check(checks, "Ground-truth runtime-use indicator values", "INFO", "Values look evaluation-only; verify upstream code separately.")
    else:
        add_check(checks, "Ground-truth runtime-use indicator values", "INFO", "No explicit runtime-use indicator was detected.")

    decisions = frame[decision_col].astype("string").str.strip()
    missing = decisions.isna() | decisions.eq("")
    canonical = decisions.map(lambda x: DECISION_NORMALIZED.get(norm(x)) if not pd.isna(x) else None)
    recognized = canonical.notna()
    unknown = sorted(str(x) for x in decisions[~recognized].dropna().unique())
    unmapped = int((~recognized).sum())
    mapped_records = [map_policy(v) for v in decisions]
    mapped = pd.DataFrame(mapped_records, index=frame.index)
    result = frame.copy()
    for c in mapped.columns:
        result[c] = mapped[c]
    result["Step10_Policy_Version"] = SCRIPT_VERSION
    result["Step10_Verification_Status"] = "MAPPED_NOT_NETWORK_VERIFIED"
    result["Step10_Verification_Source"] = "Python CSV policy-mapping audit; Packet Tracer evidence is separate"

    heading("[3] DECISION-QUALITY AUDIT")
    print(f"Decision column    : {decision_col}\nMissing decisions  : {int(missing.sum()):,}\nUnmapped rows      : {unmapped:,}\nRecognized rows    : {int(recognized.sum()):,}\nUnknown values     : {unknown or 'None'}")
    add_check(checks, "All records have recognized decisions", "PASS" if unmapped == 0 else "FAIL",
              f"Unmapped/missing rows: {unmapped:,}; unknown values: {unknown or 'None'}.")

    observed_counts = {action: int((canonical == action).sum()) for action in POLICY_MAP}
    count_rows = []
    for action, info in POLICY_MAP.items():
        observed = observed_counts[action]
        count_rows.append({"Final_Decision": action, "Enforcement_Policy": info["policy"], "Enforcement_State": info["state"],
                           "Observed_Count": observed, "Approved_Step7_Count": STEP7_REFERENCE_COUNTS[action],
                           "Count_Matches": observed == STEP7_REFERENCE_COUNTS[action],
                           "Percent_of_Input": round(100 * observed / rows, 4) if rows else 0.0})
    action_summary = pd.DataFrame(count_rows)
    counts_match = observed_counts == STEP7_REFERENCE_COUNTS
    action_total_ok = sum(observed_counts.values()) == rows
    add_check(checks, "Action counts sum to input record count", "PASS" if action_total_ok else "FAIL",
              f"Sum of six recognized action counts={sum(observed_counts.values()):,}; input rows={rows:,}.")
    add_check(checks, "Corrected Step 7 reference action distribution", "PASS" if counts_match else ("WARN" if args.allow_count_mismatch else "FAIL"),
              f"Counts match approved reference: {counts_match}; observed={observed_counts}.")
    add_check(checks, "One output row per input row", "PASS" if len(result) == rows else "FAIL", f"Input={rows:,}; output={len(result):,}.")
    mapped_count = int(result["Enforcement_Policy"].notna().sum())
    add_check(checks, "Every recognized decision has one policy/state", "PASS" if mapped_count == int(recognized.sum()) else "FAIL",
              f"Mapped policies={mapped_count:,}; recognized decisions={int(recognized.sum()):,}.")
    print_table("[4] ACTION COUNTS AND POLICY MAPPING", action_summary)
    print(f"\nTotal input records : {rows:,}\nTotal mapped rows   : {mapped_count:,}\nTotal unmapped rows : {unmapped:,}\nCounts match Step 7 : {'YES' if counts_match else 'NO'}")

    # Check Step 7's own safety flags where supplied. This audits values; it does not regenerate them.
    heading("[5] STEP 7 SAFETY-FLAG AUDIT")
    flag_rows = []
    for desired, description in SAFETY_FLAG_COLUMNS.items():
        actual_col = find_column(cols, desired)
        if actual_col is None:
            flag_rows.append({"Safety_Check": description, "Source_Column": desired, "True_Count": None, "False_Count": None,
                              "Missing_or_Unrecognized": rows, "Status": "NOT_AVAILABLE", "Detail": "Flag absent from input; cannot independently verify from this field."})
            add_check(checks, description, "WARN", f"Column {desired} not present; this check cannot be verified from the supplied CSV.")
            continue
        states = frame[actual_col].map(parse_indicator)
        t = int((states == "TRUE").sum()); f = int((states == "FALSE").sum())
        unresolved = int(states.isin(["MISSING", "UNRECOGNIZED"]).sum())
        status = "PASS" if t == rows and f == 0 and unresolved == 0 else "FAIL" if f > 0 else "WARN"
        flag_rows.append({"Safety_Check": description, "Source_Column": actual_col, "True_Count": t, "False_Count": f,
                          "Missing_or_Unrecognized": unresolved, "Status": status,
                          "Detail": "Audited existing Step 7 flag; no decision was modified."})
        add_check(checks, description, status, f"Column={actual_col}; true={t:,}; false={f:,}; unresolved={unresolved:,}.")
    safety_flags = pd.DataFrame(flag_rows)
    print_table("[5A] SAFETY-FLAG RESULTS", safety_flags)

    # Family/context summaries: evidence tables only, no family-based policy rewrite.
    family_action, family_severity_expected, family_audit_summary, family_fields = build_family_audits(frame, decision_col)
    heading("[6] FAMILY-CONTEXT ESCALATION AUDIT")
    if not family_fields:
        print("Family/severity/context fields unavailable; no family-context conclusion can be drawn.")
        add_check(checks, "Family-context escalation audit", "WARN", "No attack-family field was found in the input.")
    else:
        print(f"Family audit source fields: {family_fields}")
        print_table("[6A] ATTACK FAMILY × FINAL ACTION", family_action)
        print_table("[6B] FAMILY × SEVERITY × FAMILY-CONTEXT ACTION × FINAL ACTION", family_severity_expected)
        print_table("[6C] FAMILY-CONTEXT ACTION COMPARISON SUMMARY", family_audit_summary)
        review_n = int(family_severity_expected.loc[family_severity_expected["Family_Action_Audit"] == "REVIEW_FINAL_LESS_RESTRICTIVE_THAN_FAMILY_CONTEXT", "Record_Count"].sum()) if not family_severity_expected.empty else 0
        not_comparable_n = int(family_severity_expected.loc[family_severity_expected["Family_Action_Audit"] == "NOT_COMPARABLE", "Record_Count"].sum()) if not family_severity_expected.empty else 0
        if review_n:
            status = "FAIL" if args.strict_family_action else "WARN"
            add_check(checks, "Final action not weaker than family-context action", status,
                      f"{review_n:,} record(s) have a final action ranked below Family_Context_Action; review semantics and Step 7 rationale.")
        else:
            add_check(checks, "Final action not weaker than family-context action", "PASS",
                      "No final action was weaker than the available family-context action under the documented audit ranking.")
        if not_comparable_n:
            add_check(checks, "Family-context action comparability", "WARN",
                      f"{not_comparable_n:,} record(s) have missing/unrecognized expected or final actions; inspect exported family audit.")
        else:
            add_check(checks, "Family-context action comparability", "PASS", "All family-context actions were comparable.")

    # Audit preservation of Step 7 risk/decision fields: compare values before/after in-memory mapping.
    preserved_fields = [c for c in cols if norm(c) in {norm("Risk_Score"), norm("Risk_Level"), norm("Risk_Level_Step7"),
                        norm("Final_Decision"), norm("Decision_Reason"), norm("Predicted_Attack_Type"), norm("Predicted_Attack_Family")}]
    preservation_rows = []
    for c in preserved_fields:
        equal = frame[c].equals(result[c])
        preservation_rows.append({"Field": c, "Unchanged": bool(equal), "Status": "PASS" if equal else "FAIL"})
    preservation_df = pd.DataFrame(preservation_rows, columns=["Field", "Unchanged", "Status"])
    preserve_ok = all(x["Unchanged"] for x in preservation_rows)
    add_check(checks, "Frozen Step 7 fields preserved", "PASS" if preserve_ok else "FAIL",
              f"Checked {len(preserved_fields)} existing field(s); Step 10 did not intentionally modify source fields.")
    print_table("[7] FROZEN STEP 7 FIELD-PRESERVATION AUDIT", preservation_df)

    heading("[8] NETWORK ENFORCEMENT AND DESIGN LIMITATIONS")
    limitations = [
        ("Live enforcement", "NOT EXECUTED by this Python script; no router, ACL, broker, MQTT, or Packet Tracer configuration is changed."),
        ("Packet Tracer evidence", "Use separate Step 9 artifacts; counters are representative path-level evidence, not per-record proof."),
        ("VLAN 30 coexistence", "RESTRICT_ACCESS and SECOND_STAGE_REVIEW were tested sequentially on the shared VLAN 30 interface; simultaneous coexistence is not demonstrated."),
        ("Quarantine", "A QUARANTINE_ISOLATION mapping does not prove that each corresponding device was individually isolated."),
        ("Enhanced monitoring", "Do not claim persistent logging, SIEM integration, or continuous telemetry unless separately demonstrated."),
        ("Recovery/state transitions", "Mark recovery as NOT TESTED unless a transition and restored/blocked path evidence were captured."),
        ("Ground-truth separation", "This script's mapper uses Final_Decision only; upstream Step 7 leakage prevention requires separate source-code/provenance review."),
    ]
    for label, detail in limitations:
        print(f"[NOTE] {label}: {detail}")

    checks_df = pd.DataFrame(checks)
    print_table("[9] AUTOMATED DATA / POLICY-SAFETY CHECKS", checks_df, max_rows=200)
    failures = int((checks_df["Status"] == "FAIL").sum())
    warnings = int((checks_df["Status"] == "WARN").sum())
    heading("[10] FINAL STATUS")
    print(f"Failed checks       : {failures:,}\nWarnings            : {warnings:,}")
    if failures == 0 and warnings == 0:
        print("Automated checks    : PASS")
    elif failures == 0:
        print("Automated checks    : PASS WITH WARNINGS")
    else:
        print("Automated checks    : FAIL")
    print("Interpretation      : result covers CSV, mapping, safety-flag, and available family-context audits only.")
    print("                    : it does NOT prove live network enforcement or upstream leakage absence.")

    metadata = {
        "step": 10, "dataset": "RT-IoT2022", "script_version": SCRIPT_VERSION,
        "purpose": "security enforcement policy mapping and audit",
        "execution_scope": "frozen decision mapping and audit only; no live network enforcement",
        "input_file": str(input_path), "input_sha256": input_hash,
        "decision_column": decision_col, "mapping_input_columns": [decision_col],
        "input_rows": rows, "output_rows": len(result), "expected_rows": EXPECTED_RECORDS,
        "step7_reference_counts": STEP7_REFERENCE_COUNTS, "observed_action_counts": observed_counts,
        "action_counts_match": counts_match, "step7_reference_counts_note": "Reconciliation baseline for corrected Step 7 output; not a claim of supervisor approval.", "ground_truth_evaluation_columns_detected": gt_cols,
        "ground_truth_indicator_audit": indicator_rows, "step7_safety_flag_audit": flag_rows,
        "family_audit_source_fields": family_fields, "family_action_audit_rows": int(len(family_action)),
        "family_severity_expected_action_audit_rows": int(len(family_severity_expected)),
        "checks": checks, "failed_checks": failures, "warnings": warnings,
        "limitations": {k: v for k, v in limitations}, "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }

    if not args.no_export:
        try:
            output_dir.mkdir(parents=True, exist_ok=True)
            outputs = {
                "record_level": output_dir / "RT_Step10_Enforcement_Record_Level.csv",
                "action_summary": output_dir / "RT_Step10_Action_Summary.csv",
                "automated_checks": output_dir / "RT_Step10_Automated_Checks.csv",
                "ground_truth_audit": output_dir / "RT_Step10_GroundTruth_Audit.csv",
                "runtime_indicator_audit": output_dir / "RT_Step10_Runtime_Indicator_Audit.csv",
                "safety_flags": output_dir / "RT_Step10_Safety_Flag_Audit.csv",
                "family_x_final_action": output_dir / "RT_Step10_Family_by_Final_Action.csv",
                "family_severity_expected_final": output_dir / "RT_Step10_Family_Severity_Expected_vs_Final.csv",
                "family_action_audit_summary": output_dir / "RT_Step10_Family_Action_Audit_Summary.csv",
                "field_preservation": output_dir / "RT_Step10_Field_Preservation_Audit.csv",
                "policy_metadata": output_dir / "RT_Step10_Policy_Metadata.json",
                "unmapped_rows": output_dir / "RT_Step10_Unmapped_Rows.csv",
            }
            result.to_csv(outputs["record_level"], index=False)
            action_summary.to_csv(outputs["action_summary"], index=False)
            checks_df.to_csv(outputs["automated_checks"], index=False)
            gt_audit.to_csv(outputs["ground_truth_audit"], index=False)
            indicator_audit.to_csv(outputs["runtime_indicator_audit"], index=False)
            safety_flags.to_csv(outputs["safety_flags"], index=False)
            family_action.to_csv(outputs["family_x_final_action"], index=False)
            family_severity_expected.to_csv(outputs["family_severity_expected_final"], index=False)
            family_audit_summary.to_csv(outputs["family_action_audit_summary"], index=False)
            preservation_df.to_csv(outputs["field_preservation"], index=False)
            result.loc[~recognized].to_csv(outputs["unmapped_rows"], index=False)
            outputs["policy_metadata"].write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
            heading("[11] OUTPUT FILES WRITTEN")
            for key, path in outputs.items():
                print(f"{key:34s}: {path}")
        except Exception as exc:
            print(f"[ERROR] Failed to write output files: {type(exc).__name__}: {exc}")
            return 2
    else:
        heading("[11] OUTPUT FILES")
        print("Exports skipped (--no-export).")

    print(f"\nInput SHA-256       : {input_hash}\nFinished local time : {datetime.now().astimezone().isoformat(timespec='seconds')}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
