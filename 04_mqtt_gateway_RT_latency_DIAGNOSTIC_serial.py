from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import signal
import statistics
import sys
import time
import uuid
from collections import OrderedDict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

SCRIPT_NAME = "04_mqtt_gateway_RT_latency_DIAGNOSTIC_serial.py"
SCHEMA_VERSION = "1.0"
POLICY_VERSION_DEFAULT = "STEP7_FROZEN_RT_IOT2022"
ALLOWED_RISK_LEVELS = {"LOW", "MEDIUM", "HIGH"}
ALLOWED_ACTIONS = {
    "NORMAL_ACCESS",
    "ENHANCED_MONITORING",
    "SECOND_STAGE_REVIEW",
    "RESTRICT_ACCESS",
    "ISOLATE_DEVICE",
    "BLOCK_TRAFFIC",
}
REQUIRED_STEP7_COLUMNS = {"Risk_Score", "Risk_Level", "Final_Decision"}
# This script intentionally does not require or use Actual_Attack_Type,
# Actual_Attack_Family, Predicted_Attack_Type, or Predicted_Attack_Family
# to choose an operational action.
GROUND_TRUTH_COLUMNS = {
    "Actual_Risk_Label_Name",
    "Actual_Attack_Type",
    "Actual_Attack_Family",
    "GroundTruth_Use",
    "Evaluation_Reference_Action",
}

ACTION_TO_GATEWAY_COMMAND = {
    "NORMAL_ACCESS": "NORMAL_CONNECTIVITY",
    "ENHANCED_MONITORING": "ENHANCED_MONITORING_AND_LOGGING",
    "SECOND_STAGE_REVIEW": "CONTROLLED_SECONDARY_REVIEW",
    "RESTRICT_ACCESS": "RESTRICTED_CONNECTIVITY",
    "ISOLATE_DEVICE": "ISOLATED_OR_RESTRICTED_SEGMENT",
    "BLOCK_TRAFFIC": "BLOCK_RELEVANT_TRAFFIC_PATH",
}


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def safe_token(value: Any, fallback: str = "unknown-device") -> str:
    """Return a topic-safe token without pretending it is a physical device ID."""
    text = str(value).strip() if value is not None else ""
    text = re.sub(r"[^A-Za-z0-9_.-]+", "-", text).strip("-.")
    return text[:100] or fallback


def json_dump(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(obj, handle, indent=2, ensure_ascii=False)


def write_csv(path: Path, rows: List[Dict[str, Any]], fieldnames: Optional[List[str]] = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        fieldnames = list(rows[0].keys()) if rows else []
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        if fieldnames:
            writer.writeheader()
            writer.writerows(rows)


def find_default_input(explicit: Optional[str]) -> Path:
    if explicit:
        path = Path(explicit).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Step 7 input file does not exist: {path}")
        return path

    cwd = Path.cwd()
    candidate_names = [
        "RT_Step7_Decision_Output.csv",
        "RT_Step7_Decision_Output(3).csv",
        "RT_Step7_Decision_Output(2).csv",
        "RT_Step7_Decision_Output(1).csv",
        "STEP_7_REPORT_RT.csv",
    ]
    search_roots = [cwd, cwd / "outputs", cwd / "output", cwd / "results",
                    cwd / "Step7_RT_Rebuild_Package", cwd / "Step7_RT_Rebuild_Package" / "outputs"]
    for root in search_roots:
        if not root.exists():
            continue
        for name in candidate_names:
            candidate = root / name
            if candidate.is_file():
                return candidate.resolve()
        # Search one directory level down only to avoid unexpectedly scanning
        # large dataset trees.
        try:
            for child in root.iterdir():
                if child.is_dir():
                    for name in candidate_names:
                        candidate = child / name
                        if candidate.is_file():
                            return candidate.resolve()
        except OSError:
            pass
    raise FileNotFoundError(
        "Could not automatically locate the RT Step 7 decision CSV. "
        "Pass --input with the exact path to RT_Step7_Decision_Output.csv."
    )


def load_step7_decisions(input_path: Path) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    import pandas as pd

    df = pd.read_csv(input_path, low_memory=False)
    missing = REQUIRED_STEP7_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"Step 7 input is missing required columns: {sorted(missing)}")
    if df.empty:
        raise ValueError("Step 7 input is empty.")

    # Preserve the source values; do not recompute Risk_Level or Final_Decision.
    if df["Final_Decision"].isna().any():
        raise ValueError("Step 7 input contains records without Final_Decision.")
    actions = df["Final_Decision"].astype(str).str.strip()
    unsupported = sorted(set(actions) - ALLOWED_ACTIONS)
    if unsupported:
        raise ValueError(f"Unsupported Final_Decision value(s): {unsupported}")
    if df["Risk_Level"].isna().any():
        raise ValueError("Step 7 input contains records without Risk_Level.")
    risk_levels = df["Risk_Level"].astype(str).str.strip()
    invalid_levels = sorted(set(risk_levels) - ALLOWED_RISK_LEVELS)
    if invalid_levels:
        raise ValueError(f"Invalid Risk_Level value(s): {invalid_levels}")
    scores = pd.to_numeric(df["Risk_Score"], errors="coerce")
    if scores.isna().any():
        raise ValueError("Step 7 input contains missing/non-numeric Risk_Score values.")
    if not scores.between(0.0, 100.0, inclusive="both").all():
        raise ValueError("Risk_Score values must be within [0, 100].")

    # Record ID is retained if Step 7 provides one; otherwise a deterministic
    # source-row identifier is created solely for traceability.
    record_id_column = next(
        (c for c in ["record_id", "Record_ID", "record_id_step7", "Record_ID_Step7"]
         if c in df.columns),
        None,
    )
    device_column = next(
        (c for c in ["device_id", "Device_ID", "device", "Device"]
         if c in df.columns),
        None,
    )

    records: List[Dict[str, Any]] = []
    for i, row in df.iterrows():
        source_record_id = row[record_id_column] if record_id_column else f"step7-row-{i + 1:06d}"
        if source_record_id is None or str(source_record_id).strip() in {"", "nan", "None"}:
            source_record_id = f"step7-row-{i + 1:06d}"

        if device_column:
            raw_device = row[device_column]
            device_fallback_used = False
        else:
            # RT-IoT2022 Step 7 export may not carry a physical device ID.
            # This is a logical stream identifier, NOT an inferred physical ID.
            raw_device = "rt-iot2022-record-stream"
            device_fallback_used = True
        device_id = safe_token(raw_device, "rt-iot2022-record-stream")

        decision_reason = ""
        if "Decision_Reason" in df.columns and row.get("Decision_Reason") is not None:
            val = str(row.get("Decision_Reason"))
            decision_reason = "" if val.lower() == "nan" else val
        policy_version = POLICY_VERSION_DEFAULT
        if "Policy_Version" in df.columns and str(row.get("Policy_Version", "")).strip() not in {"", "nan"}:
            policy_version = str(row["Policy_Version"]).strip()

        records.append({
            "record_id": str(source_record_id),
            "device_id": device_id,
            "device_id_is_logical_fallback": bool(device_fallback_used),
            "risk_score": float(scores.iloc[i]),
            "risk_level": str(risk_levels.iloc[i]),
            "final_decision": str(actions.iloc[i]),
            "decision_reason": decision_reason,
            "policy_version": policy_version,
            "source_row_number": int(i + 1),
        })

    metadata = {
        "input_file": str(input_path),
        "input_records": len(records),
        "input_columns": list(df.columns),
        "risk_score_preserved": True,
        "risk_level_preserved": True,
        "final_decision_preserved": True,
        "runtime_ground_truth_used": False,
        "runtime_attack_family_used": False,
        "physical_device_id_column_found": bool(device_column),
        "logical_device_id_fallback_records": sum(r["device_id_is_logical_fallback"] for r in records),
        "ground_truth_or_family_columns_present_but_not_used_for_runtime": sorted(
            c for c in df.columns if c in GROUND_TRUTH_COLUMNS or c in {
                "Predicted_Attack_Type", "Predicted_Attack_Family"
            }
        ),
    }
    return records, metadata


def build_mqtt_message(record: Dict[str, Any], sequence_number: int) -> Dict[str, Any]:
    """Package the frozen Step 7 decision. Does not derive a new action."""
    return {
        "message_id": str(uuid.uuid4()),
        "schema_version": SCHEMA_VERSION,
        "timestamp_utc": utc_now_iso(),
        "device_id": record["device_id"],
        "record_id": record["record_id"],
        "sequence_number": int(sequence_number),
        "risk_level": record["risk_level"],
        "risk_score": float(record["risk_score"]),
        "final_decision": record["final_decision"],
        "decision_reason": record["decision_reason"],
        "policy_version": record["policy_version"],
    }


def validate_mqtt_message(message: Dict[str, Any]) -> Tuple[bool, str]:
    required = {
        "message_id", "schema_version", "timestamp_utc", "device_id",
        "record_id", "sequence_number", "risk_level", "risk_score",
        "final_decision", "decision_reason", "policy_version",
    }
    missing = sorted(required - set(message))
    if missing:
        return False, f"MISSING_FIELDS:{','.join(missing)}"
    if message["schema_version"] != SCHEMA_VERSION:
        return False, "UNSUPPORTED_SCHEMA_VERSION"
    if message["risk_level"] not in ALLOWED_RISK_LEVELS:
        return False, "INVALID_RISK_LEVEL"
    try:
        score = float(message["risk_score"])
    except (TypeError, ValueError):
        return False, "NON_NUMERIC_RISK_SCORE"
    if not 0.0 <= score <= 100.0:
        return False, "RISK_SCORE_OUT_OF_RANGE"
    if message["final_decision"] not in ALLOWED_ACTIONS:
        return False, "UNSUPPORTED_FINAL_DECISION"
    if not str(message["message_id"]).strip() or not str(message["record_id"]).strip():
        return False, "INVALID_IDENTIFIER"
    try:
        seq = int(message["sequence_number"])
        if seq < 1:
            return False, "INVALID_SEQUENCE_NUMBER"
    except (TypeError, ValueError):
        return False, "INVALID_SEQUENCE_NUMBER"
    try:
        timestamp = datetime.fromisoformat(str(message["timestamp_utc"]).replace("Z", "+00:00"))
        if timestamp.tzinfo is None:
            return False, "TIMESTAMP_MISSING_TIMEZONE"
    except ValueError:
        return False, "INVALID_TIMESTAMP"
    return True, "VALID"


class GatewayState:
    """In-memory duplicate, freshness and per-device sequence protection."""
    def __init__(self, freshness_seconds: int, duplicate_retention_seconds: int, max_ids: int = 10000):
        self.freshness_seconds = freshness_seconds
        self.duplicate_retention_seconds = duplicate_retention_seconds
        self.max_ids = max_ids
        self.seen: OrderedDict[str, float] = OrderedDict()
        self.last_sequence: Dict[str, int] = {}

    def _prune(self, now_epoch: float) -> None:
        while self.seen:
            first_id, first_time = next(iter(self.seen.items()))
            if now_epoch - first_time <= self.duplicate_retention_seconds and len(self.seen) <= self.max_ids:
                break
            self.seen.pop(first_id, None)

    def accept(self, message: Dict[str, Any], now: Optional[datetime] = None) -> Tuple[bool, str]:
        valid, reason = validate_mqtt_message(message)
        if not valid:
            return False, reason
        now = now or datetime.now(timezone.utc)
        now_epoch = now.timestamp()
        self._prune(now_epoch)

        message_id = str(message["message_id"])
        if message_id in self.seen:
            return False, "DUPLICATE_MESSAGE"
        try:
            msg_time = datetime.fromisoformat(str(message["timestamp_utc"]).replace("Z", "+00:00"))
        except ValueError:
            return False, "INVALID_TIMESTAMP"
        age = abs((now - msg_time.astimezone(timezone.utc)).total_seconds())
        if age > self.freshness_seconds:
            return False, "MESSAGE_EXPIRED_OR_FUTURE_DATED"

        device = str(message["device_id"])
        seq = int(message["sequence_number"])
        last = self.last_sequence.get(device, 0)
        if seq <= last:
            return False, "STALE_OR_OUT_OF_ORDER_SEQUENCE"

        self.seen[message_id] = now_epoch
        self.last_sequence[device] = seq
        self._prune(now_epoch)
        return True, "ACCEPTED"


def make_ack(message: Dict[str, Any], gateway_id: str, status: str, reason: str) -> Dict[str, Any]:
    return {
        "ack_id": str(uuid.uuid4()),
        "message_id": message.get("message_id", ""),
        "gateway_id": gateway_id,
        "device_id": message.get("device_id", ""),
        "received_action": message.get("final_decision", ""),
        "validation_status": status,
        "validation_reason": reason,
        "timestamp_utc": utc_now_iso(),
        "gateway_command": ACTION_TO_GATEWAY_COMMAND.get(
            str(message.get("final_decision", "")), "NO_COMMAND"
        ) if status == "ACCEPTED" else "NO_COMMAND",
        "network_enforcement_performed": False,
    }


def create_client(client_id: str, args: argparse.Namespace):
    try:
        import paho.mqtt.client as mqtt
    except ImportError as exc:
        raise RuntimeError(
            "paho-mqtt is not installed. Run: python -m pip install paho-mqtt"
        ) from exc

    # Support paho-mqtt 1.x and 2.x.
    try:
        client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=client_id, clean_session=True)
    except (AttributeError, TypeError):
        client = mqtt.Client(client_id=client_id, clean_session=True)

    username = os.getenv("MQTT_USERNAME", "")
    password = os.getenv("MQTT_PASSWORD", "")
    if username:
        client.username_pw_set(username, password or None)

    tls_enabled = os.getenv("MQTT_TLS", "0").strip().lower() in {"1", "true", "yes"}
    if tls_enabled:
        # Uses system trust store. Custom CA/client certificates can be configured
        # in the deployment environment if required.
        client.tls_set()
    return client, tls_enabled


def run_dry_gateway(
    messages: List[Dict[str, Any]],
    output_dir: Path,
    freshness_seconds: int,
    duplicate_retention_seconds: int,
    gateway_id: str,
) -> Dict[str, Any]:
    state = GatewayState(freshness_seconds, duplicate_retention_seconds)
    received_rows: List[Dict[str, Any]] = []
    ack_rows: List[Dict[str, Any]] = []
    audit_rows: List[Dict[str, Any]] = []
    accepted_messages: List[Dict[str, Any]] = []

    for message in messages:
        raw = json.dumps(message, separators=(",", ":"), ensure_ascii=False)
        decoded = json.loads(raw)
        accepted, reason = state.accept(decoded)
        status = "ACCEPTED" if accepted else "REJECTED"
        ack = make_ack(decoded, gateway_id, status, reason)
        received_rows.append({
            "message_id": decoded["message_id"],
            "record_id": decoded["record_id"],
            "device_id": decoded["device_id"],
            "sequence_number": decoded["sequence_number"],
            "final_decision": decoded["final_decision"],
            "gateway_status": status,
            "gateway_reason": reason,
        })
        ack_rows.append(ack)
        audit_rows.append({
            "timestamp_utc": utc_now_iso(),
            "message_id": decoded["message_id"],
            "record_id": decoded["record_id"],
            "device_id": decoded["device_id"],
            "decision_topic": f"secure_iot/decision/{decoded['device_id']}",
            "ack_topic": f"secure_iot/ack/{decoded['device_id']}",
            "final_decision": decoded["final_decision"],
            "validation_status": status,
            "validation_reason": reason,
            "sequence_number": decoded["sequence_number"],
            "acknowledgement_state": "GENERATED_DRY_RUN",
            "gateway_command": ack["gateway_command"],
            "network_enforcement_performed": False,
        })
        if accepted:
            accepted_messages.append(decoded)

    write_csv(output_dir / "RT_Step8_Prepared_Messages.csv", messages)
    write_csv(output_dir / "RT_Step8_Gateway_Received.csv", received_rows)
    write_csv(output_dir / "RT_Step8_Acknowledgements.csv", ack_rows)
    write_csv(output_dir / "RT_Step8_Audit_Log.csv", audit_rows)

    # Self-test: verify duplicate, expired, and out-of-order protections using
    # synthetic messages kept separate from the dataset record processing.
    tests = []
    test_state = GatewayState(freshness_seconds, duplicate_retention_seconds)
    if messages:
        first = dict(messages[0])
        ok1, why1 = test_state.accept(first)
        ok2, why2 = test_state.accept(first)
        tests.append({"test": "duplicate_message_rejected", "passed": bool(ok1 and not ok2 and why2 == "DUPLICATE_MESSAGE"), "detail": f"first={why1}; repeat={why2}"})

        stale = dict(messages[0])
        stale["message_id"] = str(uuid.uuid4())
        stale["timestamp_utc"] = "2000-01-01T00:00:00.000Z"
        # A fresh state isolates freshness behavior from duplicate/sequence state.
        fresh_state = GatewayState(freshness_seconds, duplicate_retention_seconds)
        ok3, why3 = fresh_state.accept(stale)
        tests.append({"test": "expired_message_rejected", "passed": bool(not ok3 and why3 == "MESSAGE_EXPIRED_OR_FUTURE_DATED"), "detail": why3})

        seq_state = GatewayState(freshness_seconds, duplicate_retention_seconds)
        m1 = dict(messages[0])
        m1["message_id"] = str(uuid.uuid4())
        m1["sequence_number"] = 2
        ok4, why4 = seq_state.accept(m1)
        m2 = dict(messages[0])
        m2["message_id"] = str(uuid.uuid4())
        m2["sequence_number"] = 1
        ok5, why5 = seq_state.accept(m2)
        tests.append({"test": "out_of_order_sequence_rejected", "passed": bool(ok4 and not ok5 and why5 == "STALE_OR_OUT_OF_ORDER_SEQUENCE"), "detail": f"first={why4}; older={why5}"})

    write_csv(output_dir / "RT_Step8_Validation_Tests.csv", tests)
    decision_distribution: Dict[str, int] = {}
    for msg in messages:
        action = msg["final_decision"]
        decision_distribution[action] = decision_distribution.get(action, 0) + 1

    summary = {
        "step": "Step 8 - RT-IoT2022 MQTT + Gateway",
        "script": SCRIPT_NAME,
        "mode": "DRY_RUN_NO_MQTT_BROKER",
        "run_timestamp_utc": utc_now_iso(),
        "input_decisions_loaded": len(messages),
        "messages_prepared": len(messages),
        "published": 0,
        "received_by_real_mqtt_gateway": 0,
        "gateway_processed_in_local_simulation": len(received_rows),
        "accepted_in_local_simulation": sum(r["gateway_status"] == "ACCEPTED" for r in received_rows),
        "rejected_in_local_simulation": sum(r["gateway_status"] == "REJECTED" for r in received_rows),
        "acknowledgements_generated_locally": len(ack_rows),
        "network_enforcement_executed": False,
        "runtime_ground_truth_used": False,
        "runtime_attack_family_used": False,
        "risk_and_decision_recomputed": False,
        "mqtt_tls_enabled": False,
        "tls_note": "No MQTT transport occurred in dry-run mode.",
        "action_distribution": decision_distribution,
        "validation_tests": tests,
        "all_validation_tests_passed": all(t["passed"] for t in tests) if tests else False,
        "limitations": [
            "Dry-run mode validates message construction and gateway logic locally; it does not prove real broker connectivity or MQTT delivery.",
            "The gateway command is an interface mapping only. No network enforcement is performed in Step 8.",
        ],
    }
    json_dump(output_dir / "RT_Step8_Summary.json", summary)
    return summary


def run_mqtt(
    messages: List[Dict[str, Any]],
    output_dir: Path,
    args: argparse.Namespace,
) -> Dict[str, Any]:
    """Run a real MQTT test with strictly separated publisher and gateway roles.

    Publisher subscribes only to application ACKs and publishes only decisions.
    Gateway subscribes only to decisions and publishes only application ACKs.
    This prevents either client from processing its own message type and keeps
    QoS 1 PUBACK timing separate from gateway application acknowledgements.
    """
    import threading
    import paho.mqtt.client as mqtt

    gateway_id = safe_token(args.gateway_id, "rt-iot-gateway")
    # Isolate every execution from old or concurrent MQTT traffic. Both clients
    # subscribe/publish only inside this unique per-run namespace.
    run_id = uuid.uuid4().hex
    decision_topic_base = f"{args.decision_topic.rstrip('/')}/{run_id}"
    ack_topic_base = f"{args.ack_topic.rstrip('/')}/{run_id}"
    gateway_client, tls_enabled = create_client("rt-step8-gw-" + uuid.uuid4().hex[:8], args)
    publisher_client, publisher_tls_enabled = create_client("rt-step8-pub-" + uuid.uuid4().hex[:8], args)
    if publisher_tls_enabled != tls_enabled:
        raise RuntimeError("Gateway and publisher MQTT transport configuration differs.")

    published_rows: List[Dict[str, Any]] = []
    received_rows: List[Dict[str, Any]] = []
    ack_rows_by_id: Dict[str, Dict[str, Any]] = {}
    audit_rows: List[Dict[str, Any]] = []
    state = GatewayState(args.freshness_seconds, args.duplicate_retention_seconds)
    expected_messages = {str(m["message_id"]): m for m in messages}
    acked_ids = set()
    received_ids = set()
    gateway_processed_ids = set()
    foreign_decision_ids = set()
    errors: List[str] = []
    connection_errors: List[str] = []
    ack_publish_failures = 0
    lock = threading.RLock()
    counts = {
        "published": 0, "received": 0, "accepted": 0, "rejected": 0,
        "duplicates": 0, "expired": 0, "out_of_order": 0,
        "acknowledged": 0, "publish_failures": 0, "retry_exhausted": 0,
        "fail_safe_block_traffic_events": 0,
    }

    def gateway_on_connect(client_obj, userdata, flags, reason_code, properties=None):
        rc = getattr(reason_code, "value", reason_code)
        if rc == 0:
            client_obj.subscribe(f"{decision_topic_base}/+", qos=1)
        else:
            with lock:
                connection_errors.append(f"gateway broker connection rejected: {reason_code}")

    def publisher_on_connect(client_obj, userdata, flags, reason_code, properties=None):
        rc = getattr(reason_code, "value", reason_code)
        if rc == 0:
            client_obj.subscribe(f"{ack_topic_base}/+", qos=1)
        else:
            with lock:
                connection_errors.append(f"publisher broker connection rejected: {reason_code}")

    def gateway_on_message(client_obj, userdata, msg):
        nonlocal ack_publish_failures
        # Gateway handles decision messages only. It is intentionally not
        # subscribed to the ACK topic, so it cannot consume its own ACKs.
        if not msg.topic.startswith(decision_topic_base + "/"):
            return
        try:
            payload = json.loads(msg.payload.decode("utf-8"))
        except Exception as exc:
            with lock:
                errors.append(f"malformed JSON on {msg.topic}: {exc}")
                audit_rows.append({
                    "timestamp_utc": utc_now_iso(), "message_id": "", "record_id": "",
                    "device_id": "", "decision_topic": msg.topic, "ack_topic": "",
                    "final_decision": "", "validation_status": "REJECTED",
                    "validation_reason": f"MALFORMED_JSON:{exc}", "sequence_number": "",
                    "acknowledgement_state": "NOT_ACKNOWLEDGED",
                    "gateway_command": "NO_COMMAND", "network_enforcement_performed": False,
                })
            return

        message_id = str(payload.get("message_id", ""))
        # Never let traffic outside the current input set affect sequence state
        # or generate application ACKs. Log it as contamination instead.
        if message_id not in expected_messages:
            with lock:
                foreign_decision_ids.add(message_id or "<missing-message-id>")
                errors.append(f"foreign decision message ignored message_id={message_id!r}")
                audit_rows.append({
                    "timestamp_utc": utc_now_iso(), "message_id": message_id,
                    "record_id": payload.get("record_id", ""), "device_id": payload.get("device_id", ""),
                    "decision_topic": msg.topic, "ack_topic": "",
                    "final_decision": payload.get("final_decision", ""),
                    "validation_status": "IGNORED_FOREIGN_MESSAGE",
                    "validation_reason": "MESSAGE_ID_NOT_IN_CURRENT_INPUT",
                    "sequence_number": payload.get("sequence_number", ""),
                    "acknowledgement_state": "NOT_ACKNOWLEDGED",
                    "gateway_command": "NO_COMMAND", "network_enforcement_performed": False,
                })
            return
        with lock:
            counts["received"] += 1
            received_ids.add(message_id)
            accepted, reason = state.accept(payload)
            status = "ACCEPTED" if accepted else "REJECTED"
            if accepted:
                counts["accepted"] += 1
            else:
                counts["rejected"] += 1
                if reason == "DUPLICATE_MESSAGE":
                    counts["duplicates"] += 1
                elif reason == "MESSAGE_EXPIRED_OR_FUTURE_DATED":
                    counts["expired"] += 1
                elif reason == "STALE_OR_OUT_OF_ORDER_SEQUENCE":
                    counts["out_of_order"] += 1
            # One gateway-processing record per unique message ID. Redelivery
            # can happen with QoS 1, so duplicates are audited without inflating
            # the unique received-message total.
            if message_id not in gateway_processed_ids:
                gateway_processed_ids.add(message_id)
                received_rows.append({
                    "message_id": message_id,
                    "record_id": payload.get("record_id", ""),
                    "device_id": payload.get("device_id", ""),
                    "sequence_number": payload.get("sequence_number", ""),
                    "final_decision": payload.get("final_decision", ""),
                    "gateway_status": status,
                    "gateway_reason": reason,
                    "topic": msg.topic,
                })

        ack = make_ack(payload, gateway_id, status, reason)
        ack_topic = f"{ack_topic_base}/{safe_token(payload.get('device_id'))}"
        try:
            ack_info = client_obj.publish(ack_topic, json.dumps(ack, separators=(",", ":")), qos=1, retain=False)
            ack_ok = ack_info.rc == mqtt.MQTT_ERR_SUCCESS
        except Exception as exc:
            ack_ok = False
            ack_publish_error = str(exc)
        else:
            ack_publish_error = "" if ack_ok else f"publish returned rc={ack_info.rc}"
        with lock:
            if not ack_ok:
                ack_publish_failures += 1
            ack_row = dict(ack)
            ack_row["ack_topic"] = ack_topic
            ack_row["ack_publish_queued"] = bool(ack_ok)
            ack_row["ack_received_by_publisher"] = False
            ack_row["ack_publish_error"] = ack_publish_error
            ack_rows_by_id[message_id] = ack_row
            audit_rows.append({
                "timestamp_utc": utc_now_iso(), "message_id": message_id,
                "record_id": payload.get("record_id", ""), "device_id": payload.get("device_id", ""),
                "decision_topic": msg.topic, "ack_topic": ack_topic,
                "final_decision": payload.get("final_decision", ""),
                "validation_status": status, "validation_reason": reason,
                "sequence_number": payload.get("sequence_number", ""),
                "acknowledgement_state": "ACK_QUEUED_WAITING_FOR_PUBLISHER" if ack_ok else "ACK_PUBLISH_FAILED",
                "gateway_command": ack.get("gateway_command", "NO_COMMAND"),
                "network_enforcement_performed": False,
            })

    def publisher_on_message(client_obj, userdata, msg):
        # Publisher handles application ACK messages only. The gateway client
        # is not subscribed to this topic.
        if not msg.topic.startswith(ack_topic_base + "/"):
            return
        try:
            payload = json.loads(msg.payload.decode("utf-8"))
        except Exception as exc:
            with lock:
                errors.append(f"malformed ACK JSON on {msg.topic}: {exc}")
            return
        message_id = str(payload.get("message_id", ""))
        with lock:
            # Count only ACKs for expected messages, once per unique ID.
            if message_id in expected_messages and message_id not in acked_ids:
                acked_ids.add(message_id)
                counts["acknowledged"] += 1
                if message_id in ack_rows_by_id:
                    ack_rows_by_id[message_id]["ack_received_by_publisher"] = True
                    ack_rows_by_id[message_id]["publisher_ack_received_timestamp_utc"] = utc_now_iso()
            elif message_id not in expected_messages:
                errors.append(f"unexpected application ACK message_id={message_id}")

    gateway_client.on_connect = gateway_on_connect
    gateway_client.on_message = gateway_on_message
    publisher_client.on_connect = publisher_on_connect
    publisher_client.on_message = publisher_on_message

    published_infos = []
    publish_started_perf: Dict[str, float] = {}
    callback_events_by_mid: Dict[int, List[Tuple[float, str]]] = {}

    def publisher_on_publish(client_obj, userdata, mid, *callback_args):
        # This client publishes only decision messages, so each callback is a
        # decision-message QoS 1 confirmation, never a gateway ACK publication.
        event = (time.perf_counter(), utc_now_iso())
        with lock:
            callback_events_by_mid.setdefault(int(mid), []).append(event)

    publisher_client.on_publish = publisher_on_publish
    connection_error = None
    try:
        gateway_client.connect(args.host, args.port, args.keepalive)
        gateway_client.loop_start()
        publisher_client.connect(args.host, args.port, args.keepalive)
        publisher_client.loop_start()
        connect_deadline = time.time() + args.connect_timeout_seconds
        while time.time() < connect_deadline:
            if (getattr(gateway_client, "is_connected", lambda: False)()
                    and getattr(publisher_client, "is_connected", lambda: False)()):
                break
            time.sleep(0.05)
        else:
            raise TimeoutError(f"MQTT gateway/publisher connection timed out at {args.host}:{args.port}")

        # Allow both role-specific subscriptions to be registered before sending.
        time.sleep(0.5)
        for message in messages:
            message_id = str(message["message_id"])
            topic = f"{decision_topic_base}/{safe_token(message['device_id'])}"
            started_perf = time.perf_counter()
            started_utc = utc_now_iso()
            publish_started_perf[message_id] = started_perf
            success = False
            last_error = ""
            for attempt in range(1, args.max_retries + 2):
                try:
                    info = publisher_client.publish(
                        topic, json.dumps(message, separators=(",", ":")), qos=1, retain=False
                    )
                    if info.rc != mqtt.MQTT_ERR_SUCCESS:
                        raise RuntimeError(f"publish returned rc={info.rc}")
                    published_infos.append((info, message, topic, attempt))
                    published_rows.append({
                        "message_id": message_id, "record_id": message["record_id"],
                        "device_id": message["device_id"], "topic": topic,
                        "final_decision": message["final_decision"], "qos": 1,
                        "attempt": attempt, "publish_status": "QUEUED_QOS1",
                        "timestamp_utc": started_utc,
                        "qos1_puback_observed_timestamp_utc": "",
                        "qos1_publish_confirmation_latency_seconds": "",
                    })
                    success = True
                    break
                except Exception as exc:
                    last_error = str(exc)
                    time.sleep(min(0.1 * attempt, 0.5))
            if not success:
                with lock:
                    counts["publish_failures"] += 1
                    counts["retry_exhausted"] += 1
                    counts["fail_safe_block_traffic_events"] += 1
                    audit_rows.append({
                        "timestamp_utc": utc_now_iso(), "message_id": message_id,
                        "record_id": message["record_id"], "device_id": message["device_id"],
                        "decision_topic": topic, "ack_topic": "",
                        "final_decision": message["final_decision"],
                        "validation_status": "PUBLISH_FAILED",
                        "validation_reason": f"RETRIES_EXHAUSTED:{last_error}",
                        "sequence_number": message["sequence_number"],
                        "acknowledgement_state": "NOT_ACKNOWLEDGED",
                        "gateway_command": "FAIL_SAFE_BLOCK_TRAFFIC",
                        "network_enforcement_performed": False,
                    })
            # Diagnostic-only change: wait for this message's QoS 1 PUBACK before
            # publishing the next message. This limits a growing in-flight backlog
            # and makes the measured interval easier to interpret. It does NOT
            # measure gateway application-ACK latency or network enforcement.
            if success:
                current_info = next(
                    info for info, msg, _topic, _attempt in reversed(published_infos)
                    if str(msg["message_id"]) == message_id
                )
                current_info.wait_for_publish(timeout=args.publish_timeout_seconds)
                if not current_info.is_published():
                    raise TimeoutError(
                        f"Timed out waiting for QoS 1 publish confirmation for {message_id}; "
                        "diagnostic stopped to avoid continuing with an uncontrolled backlog."
                    )

            if args.pause_between_messages > 0:
                time.sleep(args.pause_between_messages)

        publish_deadline = time.time() + max(15.0, args.publish_timeout_seconds)
        while time.time() < publish_deadline:
            if all(info.is_published() for info, _, _, _ in published_infos):
                break
            time.sleep(0.005)

        # Correlate callback events with per-MID publish order. This publisher
        # has no ACK-topic publishes, so MID queues contain only decision PUBACKs.
        published_row_by_id = {str(row["message_id"]): row for row in published_rows}
        event_offsets: Dict[int, int] = {}
        for info, message, topic, attempt in published_infos:
            mid = int(info.mid)
            with lock:
                events = callback_events_by_mid.get(mid, [])
                offset = event_offsets.get(mid, 0)
                event_offsets[mid] = offset + 1
                event = events[offset] if offset < len(events) else None
            row = published_row_by_id.get(str(message["message_id"]))
            if event and row is not None:
                confirmed_perf, confirmed_utc = event
                row["qos1_puback_observed_timestamp_utc"] = confirmed_utc
                row["qos1_publish_confirmation_latency_seconds"] = round(
                    max(0.0, confirmed_perf - publish_started_perf[str(message["message_id"])]), 9
                )

        confirmed_ids = set()
        for info, message, topic, attempt in published_infos:
            row = published_row_by_id.get(str(message["message_id"]))
            if info.is_published():
                counts["published"] += 1
                confirmed_ids.add(str(message["message_id"]))
                if row is not None:
                    row["publish_status"] = "PUBLISHED_QOS1_CONFIRMED"
            else:
                counts["publish_failures"] += 1
                counts["retry_exhausted"] += 1
                counts["fail_safe_block_traffic_events"] += 1
                if row is not None:
                    row["publish_status"] = "PUBLISH_CONFIRMATION_TIMEOUT"
                with lock:
                    audit_rows.append({
                        "timestamp_utc": utc_now_iso(), "message_id": message["message_id"],
                        "record_id": message["record_id"], "device_id": message["device_id"],
                        "decision_topic": topic, "ack_topic": "",
                        "final_decision": message["final_decision"],
                        "validation_status": "PUBLISH_CONFIRMATION_TIMEOUT",
                        "validation_reason": "QOS1_PUBACK_NOT_CONFIRMED_WITHIN_SHARED_DEADLINE",
                        "sequence_number": message["sequence_number"],
                        "acknowledgement_state": "NOT_ACKNOWLEDGED",
                        "gateway_command": "FAIL_SAFE_BLOCK_TRAFFIC",
                        "network_enforcement_performed": False,
                    })

        # Wait once for all application ACKs. Only the publisher's ACK subscription
        # contributes to acknowledged count; each message ID is counted once.
        ack_deadline = time.time() + max(15.0, args.ack_timeout_seconds * 5)
        while time.time() < ack_deadline:
            with lock:
                if confirmed_ids.issubset(acked_ids):
                    break
            time.sleep(0.05)

        with lock:
            for message_id in confirmed_ids - acked_ids:
                message = expected_messages[message_id]
                audit_rows.append({
                    "timestamp_utc": utc_now_iso(), "message_id": message_id,
                    "record_id": message["record_id"], "device_id": message["device_id"],
                    "decision_topic": f"{decision_topic_base}/{safe_token(message['device_id'])}",
                    "ack_topic": f"{ack_topic_base}/{safe_token(message['device_id'])}",
                    "final_decision": message["final_decision"],
                    "validation_status": "PUBLISHED_ACK_TIMEOUT",
                    "validation_reason": "APPLICATION_ACK_NOT_RECEIVED_BY_PUBLISHER_BEFORE_DEADLINE",
                    "sequence_number": message["sequence_number"],
                    "acknowledgement_state": "TIMEOUT",
                    "gateway_command": ACTION_TO_GATEWAY_COMMAND[message["final_decision"]],
                    "network_enforcement_performed": False,
                })
            for message_id, ack_row in ack_rows_by_id.items():
                if not ack_row.get("ack_received_by_publisher"):
                    ack_row["ack_received_by_publisher"] = False

    except Exception as exc:
        connection_error = str(exc)
        with lock:
            errors.append(connection_error)
    finally:
        for mqtt_client in (publisher_client, gateway_client):
            try:
                mqtt_client.loop_stop()
                mqtt_client.disconnect()
            except Exception:
                pass

    ack_rows = list(ack_rows_by_id.values())
    write_csv(output_dir / "RT_Step8_Published_Messages.csv", published_rows)
    write_csv(output_dir / "RT_Step8_Gateway_Received.csv", received_rows)
    write_csv(output_dir / "RT_Step8_Acknowledgements.csv", ack_rows)
    write_csv(output_dir / "RT_Step8_Audit_Log.csv", audit_rows)

    action_distribution: Dict[str, int] = {}
    for msg in messages:
        action = msg["final_decision"]
        action_distribution[action] = action_distribution.get(action, 0) + 1
    latency_values = sorted(
        float(row["qos1_publish_confirmation_latency_seconds"])
        for row in published_rows
        if row.get("qos1_publish_confirmation_latency_seconds") not in (None, "")
    )

    def percentile_linear(values: List[float], percentile: float) -> Optional[float]:
        if not values:
            return None
        if len(values) == 1:
            return float(values[0])
        position = (len(values) - 1) * percentile
        lower = int(position)
        upper = min(lower + 1, len(values) - 1)
        fraction = position - lower
        return float(values[lower] + (values[upper] - values[lower]) * fraction)

    with lock:
        published_count = counts["published"]
        received_unique_count = len(received_ids)
        acknowledged_count = len(acked_ids)
        ack_unique_count = len(ack_rows_by_id)
        all_acknowledged = acknowledged_count == len(messages)
        all_received = received_unique_count == len(messages)
        all_accepted = counts["accepted"] == len(messages)
        errors_snapshot = list(errors + connection_errors)
        counts_snapshot = dict(counts)

    latency_summary = {
        "metric": "client-observed MQTT QoS 1 publish-confirmation latency",
        "definition": "time from immediately before publisher_client.publish() to its Paho on_publish callback observation of the QoS 1 publish confirmation. Publisher client publishes decisions only; gateway client publishes application ACKs separately.",
        "sample_count": len(latency_values),
        "mean_seconds": statistics.mean(latency_values) if latency_values else None,
        "median_seconds": statistics.median(latency_values) if latency_values else None,
        "p95_seconds": percentile_linear(latency_values, 0.95),
        "gateway_application_ack_latency_measured": False,
        "latency_samples_equal_published_count": len(latency_values) == published_count,
        "latency_samples_missing_from_confirmed_publications": max(0, published_count - len(latency_values)),
    }
    summary = {
        "step": "Step 8 - RT-IoT2022 MQTT + Gateway",
        "script": SCRIPT_NAME,
        "mode": "REAL_MQTT",
        "qos1_publish_confirmation_latency": latency_summary,
        "run_timestamp_utc": utc_now_iso(),
        "broker": {"host": args.host, "port": args.port, "tls_enabled": tls_enabled,
                   "authenticated_username_configured": bool(os.getenv("MQTT_USERNAME"))},
        "input_decisions_loaded": len(messages), "messages_prepared": len(messages),
        **counts_snapshot,
        "gateway_messages_received_ids": received_unique_count,
        "gateway_messages_processed_unique_ids": len(gateway_processed_ids),
        "application_ack_unique_ids_received_by_publisher": acknowledged_count,
        "gateway_ack_records_generated": ack_unique_count,
        "gateway_id": gateway_id,
        "run_id": run_id,
        "foreign_decision_message_ids_ignored": len(foreign_decision_ids),
        "decision_topic_base": decision_topic_base, "ack_topic_base": ack_topic_base,
        "ack_publish_failures": ack_publish_failures,
        "connection_error": connection_error,
        "connection_errors": connection_errors,
        "network_enforcement_executed": False,
        "runtime_ground_truth_used": False,
        "runtime_attack_family_used": False,
        "risk_and_decision_recomputed": False,
        "action_distribution_in_input": action_distribution,
        "errors": errors_snapshot,
        "all_messages_published": published_count == len(messages),
        "all_messages_received_by_gateway": all_received,
        "all_messages_accepted_by_gateway": all_accepted,
        "all_messages_acknowledged": all_acknowledged,
        "unique_message_id_accounting": {
            "expected": len(messages), "published_qos1_confirmed": published_count,
            "gateway_received": received_unique_count, "gateway_ack_generated": ack_unique_count,
            "application_ack_received_by_publisher": acknowledged_count,
        },
        "limitations": [
            "MQTT delivery and gateway acknowledgement do not prove network enforcement.",
            "Gateway command mappings are logs only; no network enforcement is performed in Step 8.",
            "Duplicate IDs and sequence state are in-memory for this experiment; production deployments need persistent state.",
            "TLS and broker authentication must be configured explicitly for deployment; local default configuration is not a production security setup.",
        ],
    }
    json_dump(output_dir / "RT_Step8_Summary.json", summary)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(
        description="RT-IoT2022 Step 8 diagnostic: serialized QoS 1 publishing to investigate client-observed confirmation latency."
    )
    parser.add_argument("--input", default="Step7_RT_Rebuild_Package/outputs/decision_results/RT_Step7_Decision_Output.csv", help="Path to the RT Step 7 decision CSV (default: project Step7 output path).")
    parser.add_argument("--output-dir", default="RT_Step8_MQTT_Gateway_Latency_DIAGNOSTIC_serial", help="Separate diagnostic output directory; previous outputs are preserved.")
    parser.add_argument("--dry-run", action="store_true", help="Validate the end-to-end message/gateway logic locally without a real MQTT broker.")
    parser.add_argument("--host", default=os.getenv("MQTT_HOST", "127.0.0.1"), help="MQTT broker hostname (default: 127.0.0.1).")
    parser.add_argument("--port", type=int, default=int(os.getenv("MQTT_PORT", "1883")), help="MQTT broker port (default: 1883).")
    parser.add_argument("--keepalive", type=int, default=30)
    parser.add_argument("--gateway-id", default=os.getenv("MQTT_GATEWAY_ID", "rt-iot-gateway-01"))
    parser.add_argument("--decision-topic", default="secure_iot/decision")
    parser.add_argument("--ack-topic", default="secure_iot/ack")
    parser.add_argument("--freshness-seconds", type=int, default=120)
    parser.add_argument("--duplicate-retention-seconds", type=int, default=600)
    parser.add_argument("--max-retries", type=int, default=2, help="Retries after the first publish attempt.")
    parser.add_argument("--connect-timeout-seconds", type=int, default=10)
    parser.add_argument("--publish-timeout-seconds", type=int, default=180)
    parser.add_argument("--ack-timeout-seconds", type=float, default=2.0)
    parser.add_argument("--pause-between-messages", type=float, default=0.0)
    args = parser.parse_args()

    try:
        input_path = find_default_input(args.input)
        output_dir = Path(args.output_dir).expanduser().resolve()
        output_dir.mkdir(parents=True, exist_ok=True)

        records, input_metadata = load_step7_decisions(input_path)
        policy = {
            "script": SCRIPT_NAME,
            "step": "Step 8 - RT-IoT2022 MQTT + Gateway",
            "created_at_utc": utc_now_iso(),
            "input_metadata": input_metadata,
            "mqtt_config": {
                "host": args.host, "port": args.port,
                "decision_topic_base": args.decision_topic,
                "ack_topic_base": args.ack_topic,
                "per_run_unique_topic_namespace": True,
                "qos": 1, "retain": False,
                "tls_enabled": os.getenv("MQTT_TLS", "0").strip().lower() in {"1", "true", "yes"},
                "username_configured": bool(os.getenv("MQTT_USERNAME")),
                "password_hardcoded": False,
            },
            "message_schema_version": SCHEMA_VERSION,
            "allowed_risk_levels": sorted(ALLOWED_RISK_LEVELS),
            "allowed_actions": sorted(ALLOWED_ACTIONS),
            "action_to_gateway_command": ACTION_TO_GATEWAY_COMMAND,
            "runtime_ground_truth_used": False,
            "runtime_attack_family_used": False,
            "risk_or_decision_recomputed": False,
            "network_enforcement_executed": False,
            "fail_closed_fallback": "BLOCK_TRAFFIC event after bounded publish retries fail; source Final_Decision remains unchanged.",
        }
        json_dump(output_dir / "RT_Step8_Policy_and_Config.json", policy)

        messages: List[Dict[str, Any]] = []
        per_device_sequence: Dict[str, int] = {}
        prepared_rows: List[Dict[str, Any]] = []
        for record in records:
            device = record["device_id"]
            per_device_sequence[device] = per_device_sequence.get(device, 0) + 1
            message = build_mqtt_message(record, per_device_sequence[device])
            valid, reason = validate_mqtt_message(message)
            if not valid:
                raise ValueError(f"Message validation failed for record {record['record_id']}: {reason}")
            messages.append(message)
            prepared_rows.append({
                "message_id": message["message_id"],
                "record_id": message["record_id"],
                "device_id": message["device_id"],
                "sequence_number": message["sequence_number"],
                "risk_level": message["risk_level"],
                "risk_score": message["risk_score"],
                "final_decision": message["final_decision"],
                "decision_reason": message["decision_reason"],
                "policy_version": message["policy_version"],
                "message_validation": reason,
                "topic": f"{args.decision_topic.rstrip('/')}/{safe_token(message['device_id'])}",
            })

        write_csv(output_dir / "RT_Step8_Prepared_Message_Index.csv", prepared_rows)
        json_dump(output_dir / "RT_Step8_Input_Validation.json", {
            "input_file": str(input_path),
            "records_loaded": len(records),
            "records_prepared": len(messages),
            "all_actions_valid": True,
            "all_risk_levels_valid": True,
            "all_risk_scores_numeric_and_in_range": True,
            "step7_risk_and_decision_values_recomputed": False,
            "ground_truth_used_for_runtime": False,
            "attack_family_used_for_runtime": False,
            "device_id_note": (
                "A logical stream ID was used because the input did not contain a physical device ID."
                if input_metadata["logical_device_id_fallback_records"] else
                "Device identifier was read from the Step 7 input."
            ),
        })

        if args.dry_run:
            summary = run_dry_gateway(
                messages, output_dir, args.freshness_seconds,
                args.duplicate_retention_seconds, safe_token(args.gateway_id)
            )
        else:
            summary = run_mqtt(messages, output_dir, args)

        # Expanded terminal report: concise totals plus distributions, cross-tabulation,
        # transport/security status, validation checks, and a small message sample.
        from collections import Counter

        print("\\n" + "=" * 88)
        print("RT-IoT2022 STEP 8 — DETAILED TERMINAL REPORT")
        print("=" * 88)
        print("1) RUN CONFIGURATION")
        print("-" * 88)
        print(f"Input file                         : {input_path}")
        print(f"Output directory                   : {output_dir}")
        print(f"Mode                               : {summary.get('mode')}")
        print(f"Records loaded                     : {len(records):,}")
        print(f"Messages prepared                  : {len(messages):,}")
        print(f"MQTT broker                        : {args.host}:{args.port}")
        print(f"QoS / retain                       : 1 / False")
        print(f"Runtime ground truth used          : {summary.get('runtime_ground_truth_used')}")
        print(f"Runtime attack family used         : {summary.get('runtime_attack_family_used')}")
        print(f"Risk/decision recomputed           : {summary.get('risk_and_decision_recomputed', summary.get('risk_or_decision_recomputed', False))}")
        print(f"Network enforcement executed       : {summary.get('network_enforcement_executed')}")
        print(f"TLS enabled                        : {summary.get('broker', {}).get('tls_enabled', False) if not args.dry_run else False}")
        print(f"Broker username configured         : {summary.get('broker', {}).get('authenticated_username_configured', False) if not args.dry_run else False}")

        print("\\n2) INPUT RISK DISTRIBUTION")
        print("-" * 88)
        risk_counts = Counter(str(r.get("risk_level", "UNKNOWN")) for r in records)
        for risk in ("LOW", "MEDIUM", "HIGH"):
            count = risk_counts.get(risk, 0)
            pct = (count / len(records) * 100) if records else 0.0
            print(f"{risk:<14} {count:>10,} records  ({pct:>7.3f}%)")
        print(f"{'TOTAL':<14} {len(records):>10,} records  ({100.0 if records else 0.0:>7.3f}%)")

        print("\\n3) FINAL DECISION DISTRIBUTION (FROZEN FROM STEP 7)")
        print("-" * 88)
        action_counts = Counter(str(r.get("final_decision", "UNKNOWN")) for r in records)
        for action in sorted(ALLOWED_ACTIONS):
            count = action_counts.get(action, 0)
            pct = (count / len(records) * 100) if records else 0.0
            print(f"{action:<25} {count:>10,} records  ({pct:>7.3f}%)")
        print(f"{'TOTAL':<25} {sum(action_counts.values()):>10,} records")

        print("\\n4) RISK LEVEL × FINAL DECISION")
        print("-" * 88)
        action_order = ["NORMAL_ACCESS", "ENHANCED_MONITORING", "SECOND_STAGE_REVIEW",
                        "RESTRICT_ACCESS", "ISOLATE_DEVICE", "BLOCK_TRAFFIC"]
        header = f"{'Risk level':<12}" + "".join(f"{a[:15]:>17}" for a in action_order) + f"{'TOTAL':>10}"
        print(header)
        for risk in ("LOW", "MEDIUM", "HIGH"):
            cells = [sum(1 for r in records if str(r.get("risk_level")) == risk and str(r.get("final_decision")) == action)
                     for action in action_order]
            print(f"{risk:<12}" + "".join(f"{v:>17,}" for v in cells) + f"{sum(cells):>10,}")
        print(f"{'TOTAL':<12}" + "".join(f"{action_counts.get(a, 0):>17,}" for a in action_order) + f"{len(records):>10,}")

        print("\\n5) MQTT / GATEWAY DELIVERY RESULTS")
        print("-" * 88)
        if args.dry_run:
            print(f"Published to real broker             : 0 (dry-run mode)")
            print(f"Locally simulated gateway processed  : {summary.get('gateway_processed_in_local_simulation', 0):,}")
            print(f"Local gateway accepted               : {summary.get('accepted_in_local_simulation', 0):,}")
            print(f"Local gateway rejected               : {summary.get('rejected_in_local_simulation', 0):,}")
            tests = summary.get("validation_tests", [])
            passed = sum(bool(t.get("passed")) for t in tests)
            print(f"Gateway validation tests              : {passed}/{len(tests)} passed")
            for test in tests:
                print(f"  [{'PASS' if test.get('passed') else 'FAIL'}] {test.get('test')}: {test.get('detail', '')}")
            print("NOTE: Dry-run mode does not publish to a real MQTT broker.")
        else:
            delivery_items = [
                ("Published (QoS 1 confirmed)", summary.get("published", 0)),
                ("Gateway received (deliveries)", summary.get("received", 0)),
                ("Gateway received (unique IDs)", summary.get("gateway_messages_received_ids", 0)),
                ("Gateway accepted", summary.get("accepted", 0)),
                ("Gateway rejected", summary.get("rejected", 0)),
                ("Application ACKs (unique IDs)", summary.get("application_ack_unique_ids_received_by_publisher", summary.get("acknowledged", 0))),
                ("Publish failures", summary.get("publish_failures", 0)),
                ("Retry-exhausted events", summary.get("retry_exhausted", 0)),
                ("Fail-safe BLOCK_TRAFFIC fallback events", summary.get("fail_safe_block_traffic_events", 0)),
                ("Duplicate-message rejections", summary.get("duplicates", 0)),
                ("Expired-message rejections", summary.get("expired", 0)),
                ("Out-of-order rejections", summary.get("out_of_order", 0)),
                ("ACK publish failures", summary.get("ack_publish_failures", 0)),
            ]
            for label, value in delivery_items:
                print(f"{label:<38}: {value:,}")
            print(f"{'All messages published':<38}: {summary.get('all_messages_published', False)}")
            print(f"{'All messages acknowledged':<38}: {summary.get('all_messages_acknowledged', False)}")
            print(f"{'Connection error':<38}: {summary.get('connection_error') or 'None'}")
            latency = summary.get("qos1_publish_confirmation_latency", {})
            print("QoS 1 PUBLISH-CONFIRMATION LATENCY (CLIENT-OBSERVED)")
            print(f"  Samples / mean / median / p95       : {latency.get('sample_count', 0):,} / {latency.get('mean_seconds')} / {latency.get('median_seconds')} / {latency.get('p95_seconds')} seconds")
            print("  Note: this is not gateway application-ACK latency.")
            if summary.get("errors"):
                print("Errors:")
                for err in summary["errors"][:20]:
                    print(f"  - {err}")
                if len(summary["errors"]) > 20:
                    print(f"  ... {len(summary['errors']) - 20} additional errors are recorded in the JSON summary.")

        print("\\n6) GATEWAY COMMAND MAPPING (NO ENFORCEMENT IN STEP 8)")
        print("-" * 88)
        for action in action_order:
            print(f"{action:<25} -> {ACTION_TO_GATEWAY_COMMAND[action]}")
        print("Important: gateway commands are mappings/log entries only; this step does not enforce network rules.")

        print("\\n7) SAMPLE PREPARED MESSAGES (FIRST 5 ONLY)")
        print("-" * 88)
        for item in messages[:5]:
            print(
                f"seq={item.get('sequence_number')} | record={item.get('record_id')} | "
                f"risk={item.get('risk_level')} ({item.get('risk_score')}) | "
                f"decision={item.get('final_decision')} | device={item.get('device_id')}"
            )
        if len(messages) > 5:
            print(f"... {len(messages) - 5:,} additional messages are represented in the saved output files.")

        print("\\n8) OUTPUT FILES")
        print("-" * 88)
        print("RT_Step8_Summary.json")
        print("RT_Step8_Policy_and_Config.json")
        print("RT_Step8_Input_Validation.json")
        print("RT_Step8_Prepared_Message_Index.csv")
        if args.dry_run:
            print("RT_Step8_Prepared_Messages.csv")
        else:
            print("RT_Step8_Published_Messages.csv")
        print("RT_Step8_Gateway_Received.csv")
        print("RT_Step8_Acknowledgements.csv")
        print("RT_Step8_Audit_Log.csv")
        if args.dry_run:
            print("RT_Step8_Validation_Tests.csv")

        print("\\n9) FINAL STATUS")
        print("-" * 88)
        if args.dry_run:
            print(f"Local validation status              : {'PASS' if summary.get('all_validation_tests_passed') else 'CHECK'}")
            print("Real MQTT delivery status             : NOT TESTED (dry-run)")
        else:
            all_ok = (
                summary.get("all_messages_published", False)
                and summary.get("all_messages_acknowledged", False)
                and summary.get("rejected", 0) == 0
                and summary.get("publish_failures", 0) == 0
                and summary.get("retry_exhausted", 0) == 0
            )
            print(f"End-to-end MQTT test status           : {'PASS' if all_ok else 'CHECK RESULTS'}")
        print(f"Ground-truth labels used at runtime   : {summary.get('runtime_ground_truth_used', False)}")
        print(f"Step 7 decisions modified/recomputed  : {summary.get('risk_and_decision_recomputed', summary.get('risk_or_decision_recomputed', False))}")
        print(f"Network enforcement performed         : {summary.get('network_enforcement_executed', False)}")
        print("=" * 88)
        return 0 if (args.dry_run or summary.get("all_messages_published", False)) else 2

    except Exception as exc:
        print(f"STEP 8 FAILED: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
