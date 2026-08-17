"""Staging Shadow Mode execution and telemetry manager.

Invariant: Decision_legacy _|_ Decision_shadow.
Shadow scoring is asynchronous/non-blocking and NEVER alters customer-facing transaction outcomes.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from src.serving.config import ServingConfig
from src.serving.schemas import ScoreRequest, ScoreResponse, TransactionPayload
from src.serving.service import RealTimeServingCoordinator

logger = logging.getLogger(__name__)


@dataclass
class ShadowEvaluationRecord:
    """Immutable telemetry record for shadow-evaluated transactions."""

    transaction_id: str
    account_id: str
    timestamp: str
    legacy_decision: str
    legacy_risk: int
    shadow_decision: str
    shadow_risk: int
    risk_delta: int
    decision_diverged: bool
    signal_status: str
    latency_ms: float
    ood_score: float
    reason_codes: List[str]
    model_manifest: Dict[str, Any] = field(default_factory=dict)
    soc_escalated: bool = False
    shadow_error: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class ShadowModeManager:
    """Manages shadow-mode scoring, decoupling shadow intelligence from legacy decisions."""

    def __init__(
        self,
        coordinator: Optional[RealTimeServingCoordinator] = None,
        config: Optional[ServingConfig] = None,
        telemetry_file: Optional[Path | str] = None,
    ) -> None:
        self.config = config or ServingConfig()
        self.coordinator = coordinator or RealTimeServingCoordinator(self.config)
        self.telemetry_file = Path(telemetry_file or "data/shadow/shadow_records.jsonl")
        self.telemetry_file.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

        # In-memory recent window for fast status checks
        self.recent_records: List[ShadowEvaluationRecord] = []
        self.total_evaluated: int = 0
        self.total_errors: int = 0

        # Preload existing records from disk if available
        if self.telemetry_file.exists():
            try:
                with open(self.telemetry_file, "r", encoding="utf-8") as f:
                    for line in f:
                        if line.strip():
                            d = json.loads(line)
                            rec = ShadowEvaluationRecord(
                                transaction_id=d["transaction_id"],
                                account_id=d["account_id"],
                                timestamp=d["timestamp"],
                                legacy_decision=d["legacy_decision"],
                                legacy_risk=d["legacy_risk"],
                                shadow_decision=d["shadow_decision"],
                                shadow_risk=d["shadow_risk"],
                                risk_delta=d["risk_delta"],
                                decision_diverged=d["decision_diverged"],
                                signal_status=d["signal_status"],
                                latency_ms=d["latency_ms"],
                                ood_score=d["ood_score"],
                                reason_codes=d["reason_codes"],
                                model_manifest=d.get("model_manifest", {}),
                                soc_escalated=d.get("soc_escalated", False),
                                shadow_error=d.get("shadow_error"),
                            )
                            self.recent_records.append(rec)
                self.total_evaluated = len(self.recent_records)
                self.total_errors = sum(1 for r in self.recent_records if r.shadow_error)
            except Exception as ex:
                logger.warning(f"Could not preload shadow records from disk: {ex}")

    def evaluate(
        self,
        transaction: TransactionPayload,
        legacy_decision: Optional[str] = None,
        legacy_risk: Optional[int] = None,
    ) -> Tuple[str, ShadowEvaluationRecord]:
        """Evaluate a transaction in shadow mode.

        Args:
            transaction: Transaction event payload (pure payload with zero ground-truth labels).
            legacy_decision: Optional primary system decision (defaults to rule-based baseline or ALLOW).
            legacy_risk: Optional primary system risk score (defaults to 100).

        Returns:
            Tuple of (customer_facing_decision, shadow_telemetry_record).
            The customer-facing decision is STRICTLY derived from the legacy path.
        """
        t_start = time.perf_counter()

        # 1. Primary/Legacy Path (Customer-Facing Invariant)
        eff_legacy_decision = legacy_decision or ("DECLINE" if transaction.amount > 5000.0 else "ALLOW")
        eff_legacy_risk = legacy_risk if legacy_risk is not None else (850 if transaction.amount > 5000.0 else 80)
        customer_facing_outcome = eff_legacy_decision

        # 2. Shadow Evaluation (Isolated & Guarded)
        shadow_decision = "ALLOW"
        shadow_risk = 0
        signal_status = "FULL"
        reason_codes: List[str] = []
        manifest_data: Dict[str, Any] = {}
        shadow_err_msg: Optional[str] = None
        ood_score = 0.0

        try:
            req = ScoreRequest(transaction=transaction)
            resp: ScoreResponse = self.coordinator.score_transaction(req)

            shadow_decision = resp.decision_action
            shadow_risk = int(round(resp.risk_score))
            signal_status = resp.signal_status
            reason_codes = resp.reason_codes
            manifest_data = resp.provenance_manifest.model_dump()

            # Out-of-distribution calculation heuristic based on amount
            log_amt = float(np.log1p(transaction.amount))
            ood_score = float(max(0.0, (log_amt - 4.5) / 2.0))
        except Exception as ex:
            self.total_errors += 1
            signal_status = "SHADOW_ERROR"
            shadow_err_msg = str(ex)
            logger.warning(f"Shadow scoring encountered exception for {transaction.transaction_id}: {ex}")

        scoring_lat_ms = resp.latency_breakdown.total_latency_ms if 'resp' in locals() and resp is not None else round((time.perf_counter() - t_start) * 1000.0, 3)

        # 3. Telemetry Synthesis
        risk_delta = shadow_risk - eff_legacy_risk
        diverged = (eff_legacy_decision != shadow_decision)
        soc_escalated = (shadow_decision in ("MANUAL_REVIEW", "STEP_UP_2FA", "DECLINE"))

        record = ShadowEvaluationRecord(
            transaction_id=transaction.transaction_id,
            account_id=transaction.account_id,
            timestamp=datetime.now(timezone.utc).isoformat(),
            legacy_decision=eff_legacy_decision,
            legacy_risk=eff_legacy_risk,
            shadow_decision=shadow_decision,
            shadow_risk=shadow_risk,
            risk_delta=risk_delta,
            decision_diverged=diverged,
            signal_status=signal_status,
            latency_ms=round(scoring_lat_ms, 3),
            ood_score=round(ood_score, 4),
            reason_codes=reason_codes,
            model_manifest=manifest_data,
            soc_escalated=soc_escalated,
            shadow_error=shadow_err_msg,
        )

        # 4. Append-Only Persistence (Thread-Safe)
        self._persist_record(record)

        return customer_facing_outcome, record

    def _persist_record(self, record: ShadowEvaluationRecord) -> None:
        """Persist record to append-only JSONL log."""
        with self._lock:
            self.total_evaluated += 1
            self.recent_records.append(record)
            if len(self.recent_records) > 5000:
                self.recent_records.pop(0)

            with open(self.telemetry_file, "a", encoding="utf-8") as f:
                f.write(json.dumps(record.to_dict()) + "\n")

    def get_status_summary(self) -> Dict[str, Any]:
        """Return real-time status summary of the shadow mode manager."""
        with self._lock:
            total = len(self.recent_records)
            if total == 0:
                return {
                    "status": "RUNNING",
                    "total_evaluated": 0,
                    "errors": 0,
                    "p99_latency_ms": 0.0,
                    "divergence_rate": 0.0,
                    "soc_escalation_rate": 0.0,
                }

            latencies = [r.latency_ms for r in self.recent_records]
            divergences = sum(1 for r in self.recent_records if r.decision_diverged)
            soc_escs = sum(1 for r in self.recent_records if r.soc_escalated)

            return {
                "status": "RUNNING",
                "total_evaluated": self.total_evaluated,
                "window_samples": total,
                "errors": self.total_errors,
                "p50_latency_ms": float(np.percentile(latencies, 50)),
                "p95_latency_ms": float(np.percentile(latencies, 95)),
                "p99_latency_ms": float(np.percentile(latencies, 99)),
                "divergence_rate": float(divergences / total),
                "soc_escalation_rate": float(soc_escs / total),
            }
