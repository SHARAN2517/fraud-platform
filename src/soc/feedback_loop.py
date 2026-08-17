"""Closed-loop label feedback ingestion and model retraining governance."""

from __future__ import annotations

import hashlib
import json
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.soc.config import FeedbackGovernanceConfig, SOCConfig
from src.soc.schemas import CaseResponse, CaseStatus, RetrainingRecommendation


class FeedbackLoopEngine:
    """Manages append-only analyst label storage, agreement tracking, and retraining triggers."""

    def __init__(self, config: SOCConfig | None = None) -> None:
        self.config = config or SOCConfig()
        self.fb_config = self.config.feedback
        self.feedback_dir = Path(self.fb_config.feedback_dir)
        self.feedback_dir.mkdir(parents=True, exist_ok=True)
        self.labels_file = self.feedback_dir / "labels.jsonl"
        self.manifest_file = self.feedback_dir / "feedback_manifest.json"
        self.lock = threading.Lock()

        self.in_memory_records: List[Dict[str, Any]] = []
        self._load_existing_labels()

    def _load_existing_labels(self) -> None:
        """Load historical label records if file exists."""
        if self.labels_file.exists():
            with open(self.labels_file, "r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        try:
                            self.in_memory_records.append(json.loads(line))
                        except Exception:
                            pass

    def ingest_case_resolution(self, case: CaseResponse) -> Dict[str, Any]:
        """Record resolved case disposition into append-only feedback storage."""
        if not case.analyst_disposition:
            raise ValueError(f"Case {case.case_id} has no analyst disposition recorded")

        disp = case.analyst_disposition
        snap = case.evidence_snapshot

        # Model predicted fraud if risk >= 600 or decision in (MANUAL_REVIEW, DECLINE)
        model_flagged_fraud = snap.risk_score >= 600.0 or snap.decision_action in ("MANUAL_REVIEW", "DECLINE")
        analyst_confirmed_fraud = (case.status == CaseStatus.RESOLVED_CONFIRMED_FRAUD)
        is_override = (model_flagged_fraud != analyst_confirmed_fraud)

        record = {
            "case_id": case.case_id,
            "transaction_id": case.transaction_id,
            "account_id": case.account_id,
            "resolved_at": disp.get("resolved_at", datetime.now(timezone.utc).isoformat()),
            "analyst_id": disp.get("resolved_by", "UNKNOWN"),
            "analyst_role": disp.get("role", "ANALYST"),
            "disposition": case.status.value,
            "confidence": disp.get("confidence", 1.0),
            "rationale": disp.get("rationale", ""),
            "investigated_scenario": disp.get("investigated_fraud_scenario", "none"),
            "model_risk_score": snap.risk_score,
            "model_decision": snap.decision_action,
            "model_flagged_fraud": model_flagged_fraud,
            "analyst_confirmed_fraud": analyst_confirmed_fraud,
            "is_analyst_override": is_override,
            "provenance_hash": snap.provenance_hash,
            "evidence_dossier_hash": snap.dossier_hash,
        }

        # Canonical hash for record
        rec_str = json.dumps(record, sort_keys=True)
        record["record_hash"] = hashlib.sha256(rec_str.encode("utf-8")).hexdigest()

        with self.lock:
            self.in_memory_records.append(record)
            with open(self.labels_file, "a", encoding="utf-8") as f:
                f.write(json.dumps(record) + "\n")
            self._update_manifest()

        return record

    def _update_manifest(self) -> None:
        """Update feedback manifest summary."""
        n = len(self.in_memory_records)
        fraud_count = sum(1 for r in self.in_memory_records if r["analyst_confirmed_fraud"])
        fp_count = sum(1 for r in self.in_memory_records if r["disposition"] in ("RESOLVED_FALSE_POSITIVE", "RESOLVED_BENIGN_SHARED_ENTITY"))

        manifest = {
            "feedback_schema_version": "v1.0",
            "total_labels": n,
            "confirmed_fraud_labels": fraud_count,
            "false_positive_labels": fp_count,
            "last_updated": datetime.now(timezone.utc).isoformat(),
        }
        with open(self.manifest_file, "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2)

    def evaluate_retraining_recommendation(self) -> Optional[RetrainingRecommendation]:
        """Evaluate drift metrics and produce retraining recommendation if thresholds breached."""
        with self.lock:
            records = list(self.in_memory_records)

        n = len(records)
        if n == 0:
            return None

        overrides = sum(1 for r in records if r["is_analyst_override"])
        fp_count = sum(1 for r in records if r["disposition"] in ("RESOLVED_FALSE_POSITIVE", "RESOLVED_BENIGN_SHARED_ENTITY"))

        override_rate = overrides / n
        fp_rate = fp_count / n

        # Check triggers
        trigger_reason = None
        action = "MONITOR"

        if fp_rate >= self.fb_config.false_positive_drift_threshold:
            trigger_reason = f"False positive rate ({fp_rate:.1%}) exceeded threshold ({self.fb_config.false_positive_drift_threshold:.1%})"
            action = "RECOMMEND_OFFLINE_RETRAINING"
        elif override_rate >= self.fb_config.analyst_override_alert_threshold:
            trigger_reason = f"Analyst override rate ({override_rate:.1%}) exceeded alert threshold ({self.fb_config.analyst_override_alert_threshold:.1%})"
            action = "RECOMMEND_RULE_UPDATE"
        elif n >= self.fb_config.min_labels_for_retraining_recommendation:
            trigger_reason = f"Accumulated {n} validated human labels ready for offline retraining batch"
            action = "RECOMMEND_OFFLINE_RETRAINING"

        if not trigger_reason:
            return None

        rec_id = f"REC-{hashlib.sha256(f'{n}|{fp_rate}|{datetime.now(timezone.utc).isoformat()}'.encode('utf-8')).hexdigest()[:8]}"
        return RetrainingRecommendation(
            recommendation_id=rec_id,
            generated_at=datetime.now(timezone.utc).isoformat(),
            trigger_reason=trigger_reason,
            total_feedback_labels=n,
            false_positive_rate=round(fp_rate, 4),
            analyst_override_rate=round(override_rate, 4),
            recommended_action=action,
            requires_approval_by="SOC_MANAGER",
        )

    def get_metrics(self) -> Dict[str, float]:
        """Compute agreement and override metrics."""
        with self.lock:
            records = list(self.in_memory_records)

        n = len(records)
        if n == 0:
            return {
                "model_analyst_agreement_rate": 1.0,
                "analyst_override_rate": 0.0,
                "false_positive_rate": 0.0,
            }

        agreements = sum(1 for r in records if r["model_flagged_fraud"] == r["analyst_confirmed_fraud"])
        overrides = sum(1 for r in records if r["is_analyst_override"])
        fp = sum(1 for r in records if r["disposition"] in ("RESOLVED_FALSE_POSITIVE", "RESOLVED_BENIGN_SHARED_ENTITY"))

        return {
            "model_analyst_agreement_rate": round(agreements / n, 4),
            "analyst_override_rate": round(overrides / n, 4),
            "false_positive_rate": round(fp / n, 4),
        }
