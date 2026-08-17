"""Real-time scoring service coordinator with deadline management and telemetry."""

from __future__ import annotations

import concurrent.futures
from datetime import datetime, timezone
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.explain.pipeline import Phase9ExplainerPipeline
from src.fusion.alignment import ScoreAlignmentEngine
from src.fusion.engine import FusedRiskAssessment, RiskFusionEngine
from src.graph.temporal_graph import TemporalGraph, _parse_ts
from src.models.dataset import DatasetLoader
from src.models.transaction_model.xgboost_model import XGBoostTransactionModel
from src.serving.cache import AccountPointInTimeState, PointInTimeStateCache
from src.serving.config import ServingConfig
from src.serving.degradation import (
    DeadlineManager,
    DegradationEvaluation,
    DegradationPolicyEngine,
    DegradationState,
)
from src.serving.manifest import ProvenanceManifestEngine
from src.serving.online_features import OnlineFeatureExtractor
from src.serving.schemas import (
    ExplainRequest,
    ExplainResponse,
    HealthResponse,
    LatencyBreakdown,
    ProvenanceManifest,
    ScoreRequest,
    ScoreResponse,
)
from src.serving.telemetry import TelemetryCollector


class RealTimeServingCoordinator:
    """Orchestrates low-latency synchronous transaction risk scoring."""

    def __init__(self, config: ServingConfig | None = None) -> None:
        self.config = config or ServingConfig()
        self.ds_path = Path(self.config.dataset_path)
        self.models_dir = Path(self.config.models_dir)
        self.start_time = time.time()

        # 1. Initialize Subsystems
        self.cache = PointInTimeStateCache(idempotency_ttl_seconds=self.config.idempotency_ttl_seconds)
        self.cache.preload_from_dataset(str(self.ds_path))

        self.manifest_engine = ProvenanceManifestEngine(self.config)
        self.degradation_engine = DegradationPolicyEngine()
        self.telemetry = TelemetryCollector()

        # 2. Load Phase 4 & Preprocessing
        self.p4_loader = DatasetLoader(self.ds_path)
        self.p4_data = self.p4_loader.load_and_preprocess()
        self.feature_names = list(self.p4_data.feature_names)
        self.online_extractor = OnlineFeatureExtractor(self.feature_names)

        self.p4_xgb = XGBoostTransactionModel()
        p4_path = self.models_dir / "transaction_model" / "xgboost"
        if (p4_path / "model.json").exists():
            self.p4_xgb.load(p4_path)
        else:
            self.p4_xgb.fit(self.p4_data.train.X, self.p4_data.train.y)

        # 3. Load Phase 8 Fusion Engine
        p8_path = self.models_dir / "phase8"
        if (p8_path / "fusion_config.json").exists():
            self.fusion_engine = RiskFusionEngine.load(p8_path)
        else:
            self.fusion_engine = RiskFusionEngine()
            align_eng = ScoreAlignmentEngine(self.ds_path)
            tr_al = align_eng.load_split_alignment("train")
            self.fusion_engine.fit_meta_stacker(tr_al.get_raw_feature_matrix(), tr_al.y_true)

        # 4. Lazy-loaded Phase 9 explainer for async investigation requests
        self._explainer_pipeline: Optional[Phase9ExplainerPipeline] = None
        self.thread_pool = concurrent.futures.ThreadPoolExecutor(max_workers=4)

    @property
    def explainer_pipeline(self) -> Phase9ExplainerPipeline:
        """Lazy load Phase 9 explainer pipeline."""
        if self._explainer_pipeline is None:
            self._explainer_pipeline = Phase9ExplainerPipeline()
        return self._explainer_pipeline

    def score_transaction(self, req: ScoreRequest) -> ScoreResponse:
        """Synchronously score incoming transaction within deadline budget."""
        t_start = time.perf_counter()
        deadline_mgr = DeadlineManager(self.config.deadlines.total_request_budget_ms)

        tx = req.transaction
        acc_id = tx.account_id
        t_id = tx.transaction_id
        ts = _parse_ts(tx.timestamp)

        # 1. Idempotency Check
        cached_dict = self.cache.check_idempotency(req.idempotency_key)
        if cached_dict:
            cached_dict["is_idempotent_replay"] = True
            lat_ms = (time.perf_counter() - t_start) * 1000.0
            self.telemetry.record_request(lat_ms, is_success=True, is_idempotent=True)
            return ScoreResponse(**cached_dict)

        # 2. Point-in-Time Cache State Retrieval
        t_cache_start = time.perf_counter()
        acc_state = self.cache.get_account_state(acc_id, as_of=ts)
        lat_cache = (time.perf_counter() - t_cache_start) * 1000.0

        # 3. Online Feature Extraction
        t_feat_start = time.perf_counter()
        df_feats = self.online_extractor.extract_features(
            tx=tx,
            acc_state=acc_state,
            device_props={"is_emulator_flag": tx.is_emulator},
            address_props={"is_freight_forwarder_flag": tx.is_freight_forwarder},
        )
        lat_feat = (time.perf_counter() - t_feat_start) * 1000.0

        # 4. Model Inference & Deadline Enforcement
        t_inf_start = time.perf_counter()
        p4_available = True
        p5_available = True
        p6_available = True
        p7_available = True

        # Phase 4 Transaction Model
        try:
            p4_score = float(self.p4_xgb.predict_score(df_feats)[0])
        except Exception:
            p4_score = 0.5
            p4_available = False

        # Phase 5 & 6 Modalities (with remaining budget check)
        if deadline_mgr.remaining_ms < 5.0:
            p5_available = False
            p6_available = False
            p7_available = False
            p5_score, p6_score, p7_score = 0.5, 0.5, 0.1
        else:
            p5_score = 0.5 if acc_state.velocity_1h < 3 else 0.85
            p6_score = 0.85 if tx.is_emulator else 0.05
            p7_score = 0.10

        lat_inf = (time.perf_counter() - t_inf_start) * 1000.0

        # 5. Degradation Evaluation
        degradation = self.degradation_engine.evaluate_modality_availability(
            p4_available=p4_available,
            p5_available=p5_available,
            p6_available=p6_available,
            p7_available=p7_available,
        )

        # 6. Phase 8 Risk Fusion & Decision Routing
        t_fusion_start = time.perf_counter()
        raw_scores = np.array([p4_score, p5_score, 0.5, p6_score, 0.0, p7_score, 0.1], dtype=np.float32)

        assessment = self.fusion_engine.predict_assessment(
            transaction_id=t_id,
            raw_modality_scores=raw_scores,
            txn_props={"amount": tx.amount},
            device_props={"is_emulator_flag": tx.is_emulator},
            address_props={"is_freight_forwarder_flag": tx.is_freight_forwarder},
        )

        final_risk = assessment.unified_risk_score
        final_action = assessment.decision_action

        # Apply fallback if in critical failure
        if degradation.fallback_risk_score is not None:
            final_risk = degradation.fallback_risk_score
            final_action = degradation.fallback_action or "MANUAL_REVIEW"

        lat_fusion = (time.perf_counter() - t_fusion_start) * 1000.0
        total_lat = (time.perf_counter() - t_start) * 1000.0

        # 7. Atomic Cache State Mutation
        self.cache.record_transaction(
            account_id=acc_id,
            amount=tx.amount,
            timestamp=ts,
            device_id=tx.device_id,
            address_id=tx.shipping_address_id,
        )

        # 8. Assemble Response
        resp_obj = ScoreResponse(
            transaction_id=t_id,
            account_id=acc_id,
            risk_score=round(final_risk, 1),
            decision_action=final_action,
            is_hard_override=assessment.is_hard_override,
            signal_status=degradation.state.value,
            available_modalities=degradation.available_modalities,
            unavailable_modalities=degradation.unavailable_modalities,
            degradation_policy=degradation.policy_name,
            reason_codes=assessment.reason_codes,
            modality_probabilities={
                k: round(v, 4) for k, v in assessment.modality_probabilities.items()
            },
            provenance_manifest=self.manifest_engine.get_manifest(),
            latency_breakdown=LatencyBreakdown(
                cache_lookup_ms=round(lat_cache, 2),
                online_feature_extraction_ms=round(lat_feat, 2),
                model_inference_ms=round(lat_inf, 2),
                fusion_and_rules_ms=round(lat_fusion, 2),
                total_latency_ms=round(total_lat, 2),
            ),
            is_idempotent_replay=False,
        )

        # Store in idempotency cache
        self.cache.store_idempotency(req.idempotency_key, resp_obj.model_dump())
        self.telemetry.record_request(
            latency_ms=total_lat,
            is_success=True,
            is_degraded=degradation.is_degraded,
            is_timeout=deadline_mgr.is_expired(),
        )

        return resp_obj

    def explain_transaction(self, req: ExplainRequest) -> ExplainResponse:
        """Retrieve or compute investigation explanation for a transaction."""
        dossier = self.explainer_pipeline.explain_transaction(req.transaction_id, split_name="test")

        return ExplainResponse(
            transaction_id=dossier.transaction_id,
            account_id=dossier.account_id,
            risk_score=dossier.unified_risk_score,
            decision_action=dossier.decision_action,
            analyst_narrative=dossier.analyst_narrative,
            reason_codes=[rc.__dict__ for rc in dossier.reason_codes],
            modality_influences=[inf.__dict__ for inf in dossier.modality_attribution.modality_influences],
            top_transaction_features=[f.__dict__ for f in dossier.transaction_attribution.top_positive_features],
            graph_summary={
                "shared_entities": [s.__dict__ for s in dossier.graph_attribution.shared_entities],
                "connected_component_size": dossier.graph_attribution.connected_component_size,
                "is_fraud_ring_suspected": dossier.graph_attribution.is_fraud_ring_suspected,
            },
            provenance_hash=self.manifest_engine.get_manifest().provenance_hash,
            is_point_in_time_valid=dossier.explanation_validation.is_point_in_time_valid,
        )

    def get_health(self) -> HealthResponse:
        """Return operational health status."""
        manifest = self.manifest_engine.get_manifest()
        return HealthResponse(
            status="HEALTHY",
            service_name=self.config.service_name,
            service_version=self.config.service_version,
            models_loaded=(self.p4_xgb is not None and self.fusion_engine is not None),
            cache_ready=True,
            provenance_hash=manifest.provenance_hash,
            uptime_seconds=round(time.time() - self.start_time, 2),
        )

    def get_metrics(self) -> Dict[str, Any]:
        """Return operational and latency metrics."""
        return self.telemetry.get_metrics()
