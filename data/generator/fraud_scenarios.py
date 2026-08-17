"""Fraud scenario engine — 10 pattern implementations with temporal injection.

Each fraud scenario follows the temporal injection pattern:
    baseline → trigger → behavioral change → fraud activity → ground truth

Scenarios modify an existing customer's timeline by injecting additional
sessions, events, and transactions that represent the fraud pattern.
They also create new entities and relationships as needed.

The engine does NOT simply set fraud=True. Each scenario produces:
- ScenarioResult with affected entities, new events, relationships, and labels
- Realistic behavioral modifications visible to later detection models

Usage::

    engine = FraudEngine(dataset, rng, ids)
    engine.inject_fraud()
    # dataset now contains fraud transactions, ground truth, new entities
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Optional

import numpy as np

from data.generator.config import (
    BehaviorEventType,
    CustomerSegment,
    FraudPattern,
    FraudSeverity,
    GeneratorConfig,
)
from data.generator.entities import (
    AccountAddressLink,
    AccountDeviceLink,
    AccountPaymentTokenLink,
    AccountRecord,
    AddressRecord,
    BehaviorEvent,
    CustomerProfile,
    DeviceRecord,
    EntityRelationship,
    FraudLabel,
    GeneratedDataset,
    GroundTruth,
    IdCounter,
    NetworkProfile,
    PaymentTokenRecord,
    SessionRecord,
    TransactionRecord,
)


# ---------------------------------------------------------------------------
# Scenario result container
# ---------------------------------------------------------------------------

@dataclass
class ScenarioResult:
    """Output of a single fraud scenario execution."""
    pattern: FraudPattern
    scenario_id: str
    severity: FraudSeverity
    affected_account_ids: list[str] = field(default_factory=list)
    new_customers: list[CustomerProfile] = field(default_factory=list)
    new_accounts: list[AccountRecord] = field(default_factory=list)
    new_devices: list[DeviceRecord] = field(default_factory=list)
    new_tokens: list[PaymentTokenRecord] = field(default_factory=list)
    new_addresses: list[AddressRecord] = field(default_factory=list)
    new_device_links: list[AccountDeviceLink] = field(default_factory=list)
    new_token_links: list[AccountPaymentTokenLink] = field(default_factory=list)
    new_address_links: list[AccountAddressLink] = field(default_factory=list)
    sessions: list[SessionRecord] = field(default_factory=list)
    events: list[BehaviorEvent] = field(default_factory=list)
    transactions: list[TransactionRecord] = field(default_factory=list)
    relationships: list[EntityRelationship] = field(default_factory=list)
    labels: list[FraudLabel] = field(default_factory=list)
    ground_truth: list[GroundTruth] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Fraud Engine
# ---------------------------------------------------------------------------

class FraudEngine:
    """Selects fraud candidates and injects scenarios into the dataset."""

    def __init__(
        self,
        dataset: GeneratedDataset,
        rng: np.random.Generator,
        ids: IdCounter,
    ) -> None:
        self.ds = dataset
        self.rng = rng
        self.ids = ids
        self.config = dataset.config
        self._sim_start = datetime.fromisoformat(
            self.config.start_date
        ).replace(tzinfo=timezone.utc)
        self._sim_end = self._sim_start + timedelta(
            days=self.config.simulation_days
        )

        self._scenario_handlers = {
            FraudPattern.STOLEN_CARD: self._scenario_stolen_card,
            FraudPattern.ACCOUNT_TAKEOVER: self._scenario_account_takeover,
            FraudPattern.SYNTHETIC_IDENTITY: self._scenario_synthetic_identity,
            FraudPattern.FRAUD_RING: self._scenario_fraud_ring,
            FraudPattern.VELOCITY_BURST: self._scenario_velocity_burst,
            FraudPattern.PROMO_ABUSE: self._scenario_promo_abuse,
            FraudPattern.FRIENDLY_FRAUD: self._scenario_friendly_fraud,
            FraudPattern.DEVICE_SPOOFING: self._scenario_device_spoofing,
            FraudPattern.GEO_MISMATCH: self._scenario_geo_mismatch,
            FraudPattern.RESELLER_MULE: self._scenario_reseller_mule,
        }

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def inject_fraud(self) -> list[ScenarioResult]:
        """Select fraud candidates, inject all scenarios, merge into dataset."""
        target_fraud_txns = int(
            self.config.n_transactions * self.config.fraud_rate
        )

        # Allocate fraud transactions across patterns by weight
        pattern_alloc = self._allocate_patterns(target_fraud_txns)

        all_results: list[ScenarioResult] = []
        used_accounts: set[str] = set()

        for pattern, n_txns in pattern_alloc.items():
            if n_txns < 1:
                continue
            handler = self._scenario_handlers[pattern]

            # Determine how many scenario instances for this pattern
            txns_per_instance = max(1, self._typical_txns_per_scenario(pattern))
            n_instances = max(1, n_txns // txns_per_instance)

            for _ in range(n_instances):
                # Pick a candidate account
                candidate = self._pick_candidate(pattern, used_accounts)
                if candidate is None:
                    continue

                trigger_time = self._pick_trigger_time()
                scenario_id = self.ids.next_id("SCEN")

                result = handler(
                    candidate=candidate,
                    trigger_time=trigger_time,
                    scenario_id=scenario_id,
                    n_target_txns=txns_per_instance,
                )
                if result:
                    self._merge_result(result)
                    all_results.append(result)
                    used_accounts.update(result.affected_account_ids)

        # Re-sort after injection
        self.ds.transactions.sort(key=lambda t: t.timestamp)
        self.ds.events.sort(key=lambda e: e.timestamp)
        self.ds.sessions.sort(key=lambda s: s.started_at)

        return all_results

    # ------------------------------------------------------------------
    # Allocation and candidate selection
    # ------------------------------------------------------------------

    def _allocate_patterns(
        self, total_fraud_txns: int
    ) -> dict[FraudPattern, int]:
        """Distribute fraud transactions across patterns by weight."""
        alloc: dict[FraudPattern, int] = {}
        weights = self.config.pattern_weights
        total_weight = sum(weights.values())
        for pattern, weight in weights.items():
            alloc[pattern] = max(1, int(total_fraud_txns * weight / total_weight))
        return alloc

    def _typical_txns_per_scenario(self, pattern: FraudPattern) -> int:
        """Approximate fraud transactions per scenario instance."""
        return {
            FraudPattern.STOLEN_CARD: 3,
            FraudPattern.ACCOUNT_TAKEOVER: 4,
            FraudPattern.SYNTHETIC_IDENTITY: 5,
            FraudPattern.FRAUD_RING: 6,
            FraudPattern.VELOCITY_BURST: 8,
            FraudPattern.PROMO_ABUSE: 3,
            FraudPattern.FRIENDLY_FRAUD: 1,
            FraudPattern.DEVICE_SPOOFING: 4,
            FraudPattern.GEO_MISMATCH: 2,
            FraudPattern.RESELLER_MULE: 5,
        }.get(pattern, 3)

    def _pick_candidate(
        self,
        pattern: FraudPattern,
        exclude: set[str],
    ) -> Optional[AccountRecord]:
        """Pick an account suitable for the given fraud pattern."""
        eligible = [
            a for a in self.ds.accounts
            if a.account_id not in exclude and a.status == "active"
        ]
        if not eligible:
            return None
        idx = int(self.rng.integers(0, len(eligible)))
        return eligible[idx]

    def _pick_trigger_time(self) -> datetime:
        """Pick a trigger time in the second half of the simulation window."""
        # Fraud starts after some baseline period (at least 20% into sim)
        earliest = self._sim_start + timedelta(
            days=self.config.simulation_days * 0.2
        )
        latest = self._sim_end - timedelta(days=3)
        if latest <= earliest:
            latest = earliest + timedelta(days=1)
        offset = self.rng.uniform(0, (latest - earliest).total_seconds())
        return earliest + timedelta(seconds=offset)

    # ------------------------------------------------------------------
    # Merge results into dataset
    # ------------------------------------------------------------------

    def _merge_result(self, result: ScenarioResult) -> None:
        """Merge a scenario result into the main dataset."""
        self.ds.customers.extend(result.new_customers)
        self.ds.accounts.extend(result.new_accounts)
        self.ds.devices.extend(result.new_devices)
        self.ds.payment_tokens.extend(result.new_tokens)
        self.ds.addresses.extend(result.new_addresses)
        self.ds.account_devices.extend(result.new_device_links)
        self.ds.account_payment_tokens.extend(result.new_token_links)
        self.ds.account_addresses.extend(result.new_address_links)
        self.ds.sessions.extend(result.sessions)
        self.ds.events.extend(result.events)
        self.ds.transactions.extend(result.transactions)
        self.ds.relationships.extend(result.relationships)
        self.ds.labels.extend(result.labels)
        self.ds.ground_truth.extend(result.ground_truth)
        self.ds.build_indices()

    # ------------------------------------------------------------------
    # Helpers shared across scenarios
    # ------------------------------------------------------------------

    def _new_customer(self, ts: datetime, country: str = "US") -> CustomerProfile:
        """Create a new synthetic customer profile for scenario-generated accounts."""
        return CustomerProfile(
            customer_id=self.ids.next_id("CUST"),
            segment=CustomerSegment.CASUAL,
            country=country,
            created_at=ts - timedelta(days=int(self.rng.integers(1, 60))),
        )

    def _make_event(
        self, etype: BehaviorEventType, ts: datetime,
        session_id: str, account_id: str, device_id: str,
        metadata: dict | None = None,
    ) -> BehaviorEvent:
        return BehaviorEvent(
            event_id=self.ids.next_id("EVENT"),
            event_type=etype.value,
            timestamp=ts, session_id=session_id,
            account_id=account_id, device_id=device_id,
            metadata=metadata or {},
        )

    def _make_fraud_txn(
        self, account: AccountRecord, device_id: str,
        network: NetworkProfile, ts: datetime,
        session_id: str, token_id: str,
        amount: float, address_id: Optional[str] = None,
        billing_country: str = "US", shipping_country: str = "US",
        status: str = "approved",
    ) -> TransactionRecord:
        """Create a fraudulent transaction record."""
        merchant = self.ds.merchants[
            int(self.rng.integers(0, len(self.ds.merchants)))
        ] if self.ds.merchants else None
        seller_list = self.ds._sellers_by_merchant.get(
            merchant.merchant_id, []
        ) if merchant else []
        seller = seller_list[
            int(self.rng.integers(0, len(seller_list)))
        ] if seller_list else None

        return TransactionRecord(
            transaction_id=self.ids.next_id("TXN"),
            account_id=account.account_id,
            device_id=device_id,
            payment_token_id=token_id,
            shipping_address_id=address_id,
            merchant_id=merchant.merchant_id if merchant else "MER-000001",
            seller_id=seller.seller_id if seller else None,
            amount=round(amount, 2),
            currency="USD",
            billing_country=billing_country,
            shipping_country=shipping_country,
            ip_risk_score=network.base_ip_risk_score,
            network_type=network.network_type,
            timestamp=ts, status=status, session_id=session_id,
        )

    def _label_transactions(
        self, txns: list[TransactionRecord],
        pattern: FraudPattern, severity: FraudSeverity,
        scenario_id: str,
    ) -> tuple[list[FraudLabel], list[GroundTruth]]:
        """Generate labels and ground truth for fraud transactions."""
        labels = []
        gts = []
        for txn in txns:
            labels.append(FraudLabel(
                transaction_id=txn.transaction_id,
                fraud_label=True,
                label_source="synthetic_seed",
            ))
            gts.append(GroundTruth(
                transaction_id=txn.transaction_id,
                fraud_pattern=pattern.value,
                fraud_severity=severity.value,
                scenario_id=scenario_id,
            ))
        return labels, gts

    def _new_device(self, ts: datetime, is_emulator: bool = False) -> DeviceRecord:
        """Create a new synthetic device."""
        import hashlib
        fp = hashlib.sha256(
            f"fraud-dev-{self.rng.integers(0, 10**8)}".encode()
        ).hexdigest()[:16]
        os_choices = ["Windows", "macOS", "iOS", "Android", "Linux"]
        os_name = os_choices[int(self.rng.integers(0, len(os_choices)))]
        return DeviceRecord(
            device_id=self.ids.next_id("DEV"),
            device_fingerprint_hash=fp,
            os=os_name, is_emulator_flag=is_emulator,
            first_seen_at=ts,
        )

    def _new_token(self, ts: datetime) -> PaymentTokenRecord:
        """Create a new synthetic payment token."""
        types = ["credit_card", "debit_card", "digital_wallet", "gift_card"]
        return PaymentTokenRecord(
            token_id=self.ids.next_id("PAY"),
            token_type=types[int(self.rng.integers(0, len(types)))],
            created_at=ts,
        )

    def _high_risk_network(self) -> NetworkProfile:
        """Pick or create a high-risk network profile."""
        dc_nets = [n for n in self.ds.networks if n.network_type == "datacenter"]
        if dc_nets:
            return dc_nets[int(self.rng.integers(0, len(dc_nets)))]
        vpn_nets = [n for n in self.ds.networks if n.network_type == "vpn"]
        if vpn_nets:
            return vpn_nets[int(self.rng.integers(0, len(vpn_nets)))]
        return self.ds.networks[int(self.rng.integers(0, len(self.ds.networks)))]

    def _get_customer(self, account: AccountRecord) -> Optional[CustomerProfile]:
        return self.ds._customer_by_id.get(account.customer_id)

    # ==================================================================
    # SCENARIO IMPLEMENTATIONS
    # ==================================================================

    # --- 1. STOLEN_CARD ---

    def _scenario_stolen_card(
        self, candidate: AccountRecord, trigger_time: datetime,
        scenario_id: str, n_target_txns: int,
    ) -> ScenarioResult:
        """Card-not-present fraud with stolen credentials.

        Baseline → new device appears → new payment token used →
        unusual amounts/categories → rapid transactions.
        """
        result = ScenarioResult(
            pattern=FraudPattern.STOLEN_CARD,
            scenario_id=scenario_id,
            severity=FraudSeverity.HIGH,
            affected_account_ids=[candidate.account_id],
        )
        customer = self._get_customer(candidate)
        if not customer:
            return result

        # Trigger: new device from high-risk network
        fraud_device = self._new_device(trigger_time)
        fraud_token = self._new_token(trigger_time)
        fraud_network = self._high_risk_network()

        result.new_devices.append(fraud_device)
        result.new_tokens.append(fraud_token)
        result.new_device_links.append(AccountDeviceLink(
            account_id=candidate.account_id,
            device_id=fraud_device.device_id,
            first_used_at=trigger_time,
            last_used_at=trigger_time + timedelta(hours=2),
        ))
        result.new_token_links.append(AccountPaymentTokenLink(
            account_id=candidate.account_id,
            token_id=fraud_token.token_id,
            first_used_at=trigger_time,
        ))

        # Fraud session: rapid transactions with unusual amounts
        session_id = self.ids.next_id("SESSION")
        cursor = trigger_time
        events: list[BehaviorEvent] = []

        events.append(self._make_event(
            BehaviorEventType.LOGIN, cursor, session_id,
            candidate.account_id, fraud_device.device_id,
        ))
        cursor += timedelta(seconds=self.rng.uniform(5, 15))

        txns: list[TransactionRecord] = []
        for _ in range(n_target_txns):
            # Amount higher than customer's baseline
            amount = float(customer.avg_transaction_amount * self.rng.uniform(2, 8))
            events.append(self._make_event(
                BehaviorEventType.PAYMENT_ATTEMPT, cursor, session_id,
                candidate.account_id, fraud_device.device_id,
            ))
            cursor += timedelta(seconds=self.rng.uniform(3, 10))

            txn = self._make_fraud_txn(
                candidate, fraud_device.device_id, fraud_network,
                cursor, session_id, fraud_token.token_id,
                amount=amount,
                billing_country=customer.country,
                shipping_country=customer.country,
            )
            txns.append(txn)
            events.append(self._make_event(
                BehaviorEventType.TRANSACTION, cursor, session_id,
                candidate.account_id, fraud_device.device_id,
                metadata={"transaction_id": txn.transaction_id},
            ))
            cursor += timedelta(seconds=self.rng.uniform(30, 180))

        session = SessionRecord(
            session_id=session_id, account_id=candidate.account_id,
            device_id=fraud_device.device_id, network_id=fraud_network.network_id,
            ip_risk_score=fraud_network.base_ip_risk_score,
            login_velocity=0, started_at=trigger_time, ended_at=cursor,
            events=events,
        )

        labels, gts = self._label_transactions(txns, FraudPattern.STOLEN_CARD, FraudSeverity.HIGH, scenario_id)
        result.sessions.append(session)
        result.events.extend(events)
        result.transactions.extend(txns)
        result.labels.extend(labels)
        result.ground_truth.extend(gts)
        return result

    # --- 2. ACCOUNT_TAKEOVER ---

    def _scenario_account_takeover(
        self, candidate: AccountRecord, trigger_time: datetime,
        scenario_id: str, n_target_txns: int,
    ) -> ScenarioResult:
        """Account takeover via credential stuffing.

        Baseline → login velocity spike → new device → account modification →
        behavioral deviation → suspicious transactions.
        """
        result = ScenarioResult(
            pattern=FraudPattern.ACCOUNT_TAKEOVER,
            scenario_id=scenario_id,
            severity=FraudSeverity.CRITICAL,
            affected_account_ids=[candidate.account_id],
        )
        customer = self._get_customer(candidate)
        if not customer:
            return result

        fraud_device = self._new_device(trigger_time)
        fraud_network = self._high_risk_network()
        result.new_devices.append(fraud_device)
        result.new_device_links.append(AccountDeviceLink(
            account_id=candidate.account_id,
            device_id=fraud_device.device_id,
            first_used_at=trigger_time,
            last_used_at=trigger_time + timedelta(hours=4),
        ))

        cursor = trigger_time
        all_events: list[BehaviorEvent] = []
        all_txns: list[TransactionRecord] = []

        # Phase 1: Login velocity spike (failed attempts)
        recon_session = self.ids.next_id("SESSION")
        for _ in range(int(self.rng.integers(3, 8))):
            all_events.append(self._make_event(
                BehaviorEventType.LOGIN, cursor, recon_session,
                candidate.account_id, fraud_device.device_id,
                metadata={"status": "failed"},
            ))
            cursor += timedelta(seconds=self.rng.uniform(2, 10))

        # Successful login
        all_events.append(self._make_event(
            BehaviorEventType.LOGIN, cursor, recon_session,
            candidate.account_id, fraud_device.device_id,
            metadata={"status": "success"},
        ))
        cursor += timedelta(seconds=self.rng.uniform(10, 30))

        # Phase 2: Account modification
        all_events.append(self._make_event(
            BehaviorEventType.PASSWORD_CHANGE, cursor, recon_session,
            candidate.account_id, fraud_device.device_id,
        ))
        cursor += timedelta(seconds=self.rng.uniform(20, 60))

        all_events.append(self._make_event(
            BehaviorEventType.PAYMENT_METHOD_CHANGE, cursor, recon_session,
            candidate.account_id, fraud_device.device_id,
        ))
        cursor += timedelta(minutes=self.rng.uniform(5, 30))

        recon_sess_rec = SessionRecord(
            session_id=recon_session, account_id=candidate.account_id,
            device_id=fraud_device.device_id, network_id=fraud_network.network_id,
            ip_risk_score=fraud_network.base_ip_risk_score,
            login_velocity=int(self.rng.integers(5, 12)),
            started_at=trigger_time, ended_at=cursor,
            events=[e for e in all_events if e.session_id == recon_session],
        )
        result.sessions.append(recon_sess_rec)

        # Phase 3: Fraudulent transactions (different session)
        fraud_session = self.ids.next_id("SESSION")
        cursor += timedelta(minutes=self.rng.uniform(10, 120))
        fraud_start = cursor

        all_events.append(self._make_event(
            BehaviorEventType.LOGIN, cursor, fraud_session,
            candidate.account_id, fraud_device.device_id,
        ))
        cursor += timedelta(seconds=self.rng.uniform(5, 20))

        token_ids = self.ds._tokens_by_account.get(candidate.account_id, [])
        token_id = token_ids[0] if token_ids else self._new_token(cursor).token_id

        for _ in range(n_target_txns):
            amount = float(customer.avg_transaction_amount * self.rng.uniform(3, 10))
            all_events.append(self._make_event(
                BehaviorEventType.CHECKOUT_STARTED, cursor, fraud_session,
                candidate.account_id, fraud_device.device_id,
            ))
            cursor += timedelta(seconds=self.rng.uniform(5, 15))

            txn = self._make_fraud_txn(
                candidate, fraud_device.device_id, fraud_network,
                cursor, fraud_session, token_id,
                amount=amount,
                billing_country=customer.country,
                shipping_country=customer.country,
            )
            all_txns.append(txn)
            all_events.append(self._make_event(
                BehaviorEventType.TRANSACTION, cursor, fraud_session,
                candidate.account_id, fraud_device.device_id,
                metadata={"transaction_id": txn.transaction_id},
            ))
            cursor += timedelta(minutes=self.rng.uniform(1, 10))

        fraud_sess_rec = SessionRecord(
            session_id=fraud_session, account_id=candidate.account_id,
            device_id=fraud_device.device_id, network_id=fraud_network.network_id,
            ip_risk_score=fraud_network.base_ip_risk_score,
            login_velocity=int(self.rng.integers(8, 15)),
            started_at=fraud_start, ended_at=cursor,
            events=[e for e in all_events if e.session_id == fraud_session],
        )
        result.sessions.append(fraud_sess_rec)

        labels, gts = self._label_transactions(all_txns, FraudPattern.ACCOUNT_TAKEOVER, FraudSeverity.CRITICAL, scenario_id)
        result.events.extend(all_events)
        result.transactions.extend(all_txns)
        result.labels.extend(labels)
        result.ground_truth.extend(gts)
        return result

    # --- 3. SYNTHETIC_IDENTITY ---

    def _scenario_synthetic_identity(
        self, candidate: AccountRecord, trigger_time: datetime,
        scenario_id: str, n_target_txns: int,
    ) -> ScenarioResult:
        """Fabricated identity with no real history.

        New account → immediate high-value transactions →
        freight forwarder address → then disappears.
        """
        result = ScenarioResult(
            pattern=FraudPattern.SYNTHETIC_IDENTITY,
            scenario_id=scenario_id,
            severity=FraudSeverity.HIGH,
            affected_account_ids=[candidate.account_id],
        )

        # Create brand-new entities (the "synthetic" identity)
        new_device = self._new_device(trigger_time)
        new_token = self._new_token(trigger_time)
        fraud_network = self._high_risk_network()

        import hashlib
        new_address = AddressRecord(
            address_id=self.ids.next_id("ADDR"),
            country="US",
            region_hash=hashlib.sha256(f"synth-{self.rng.integers(0, 10**6)}".encode()).hexdigest()[:12],
            is_freight_forwarder_flag=bool(self.rng.random() < 0.6),
        )

        result.new_devices.append(new_device)
        result.new_tokens.append(new_token)
        result.new_addresses.append(new_address)
        result.new_device_links.append(AccountDeviceLink(
            account_id=candidate.account_id, device_id=new_device.device_id,
            first_used_at=trigger_time, last_used_at=trigger_time + timedelta(days=2),
        ))
        result.new_token_links.append(AccountPaymentTokenLink(
            account_id=candidate.account_id, token_id=new_token.token_id,
            first_used_at=trigger_time,
        ))
        result.new_address_links.append(AccountAddressLink(
            account_id=candidate.account_id, address_id=new_address.address_id,
            address_type="shipping",
        ))

        session_id = self.ids.next_id("SESSION")
        cursor = trigger_time
        events: list[BehaviorEvent] = []
        txns: list[TransactionRecord] = []

        events.append(self._make_event(
            BehaviorEventType.LOGIN, cursor, session_id,
            candidate.account_id, new_device.device_id,
        ))
        cursor += timedelta(seconds=self.rng.uniform(3, 10))

        for _ in range(n_target_txns):
            amount = float(self.rng.uniform(200, 2000))
            events.append(self._make_event(
                BehaviorEventType.CHECKOUT_STARTED, cursor, session_id,
                candidate.account_id, new_device.device_id,
            ))
            cursor += timedelta(seconds=self.rng.uniform(5, 15))

            txn = self._make_fraud_txn(
                candidate, new_device.device_id, fraud_network,
                cursor, session_id, new_token.token_id,
                amount=amount, address_id=new_address.address_id,
                billing_country="US", shipping_country="US",
            )
            txns.append(txn)
            events.append(self._make_event(
                BehaviorEventType.TRANSACTION, cursor, session_id,
                candidate.account_id, new_device.device_id,
                metadata={"transaction_id": txn.transaction_id},
            ))
            cursor += timedelta(minutes=self.rng.uniform(2, 15))

        session = SessionRecord(
            session_id=session_id, account_id=candidate.account_id,
            device_id=new_device.device_id, network_id=fraud_network.network_id,
            ip_risk_score=fraud_network.base_ip_risk_score,
            login_velocity=0, started_at=trigger_time, ended_at=cursor,
            events=events,
        )

        labels, gts = self._label_transactions(txns, FraudPattern.SYNTHETIC_IDENTITY, FraudSeverity.HIGH, scenario_id)
        result.sessions.append(session)
        result.events.extend(events)
        result.transactions.extend(txns)
        result.labels.extend(labels)
        result.ground_truth.extend(gts)
        return result

    # --- 4. FRAUD_RING ---

    def _scenario_fraud_ring(
        self, candidate: AccountRecord, trigger_time: datetime,
        scenario_id: str, n_target_txns: int,
    ) -> ScenarioResult:
        """Coordinated ring sharing devices/addresses/tokens.

        Multiple accounts linked through shared Device X and Address Y.
        Each account makes individually normal-looking transactions,
        but the graph connections are suspicious.
        """
        result = ScenarioResult(
            pattern=FraudPattern.FRAUD_RING,
            scenario_id=scenario_id,
            severity=FraudSeverity.CRITICAL,
            affected_account_ids=[candidate.account_id],
        )

        # Create 2-3 additional ring members
        shared_device = self._new_device(trigger_time)
        shared_address = AddressRecord(
            address_id=self.ids.next_id("ADDR"),
            country="US",
            region_hash="ring-" + str(self.rng.integers(1000, 9999)),
            is_freight_forwarder_flag=False,
        )
        result.new_devices.append(shared_device)
        result.new_addresses.append(shared_address)

        ring_accounts = [candidate]
        n_ring_members = int(self.rng.integers(2, 4))
        for i in range(n_ring_members):
            new_cust = self._new_customer(trigger_time)
            result.new_customers.append(new_cust)
            new_acc = AccountRecord(
                account_id=self.ids.next_id("ACC"),
                customer_id=new_cust.customer_id,
                created_at=trigger_time - timedelta(days=int(self.rng.integers(1, 30))),
                status="active", mfa_enabled=False,
            )
            result.new_accounts.append(new_acc)
            ring_accounts.append(new_acc)
            result.affected_account_ids.append(new_acc.account_id)

        # Link all ring members to shared device + address
        for acc in ring_accounts:
            result.new_device_links.append(AccountDeviceLink(
                account_id=acc.account_id, device_id=shared_device.device_id,
                first_used_at=trigger_time, last_used_at=trigger_time + timedelta(days=7),
            ))
            result.new_address_links.append(AccountAddressLink(
                account_id=acc.account_id, address_id=shared_address.address_id,
                address_type="shipping",
            ))
            # Graph relationships
            result.relationships.append(EntityRelationship(
                source_id=acc.account_id, source_type="Account",
                relationship_type="USED_DEVICE", target_id=shared_device.device_id,
                target_type="Device", first_seen=trigger_time,
                last_seen=trigger_time + timedelta(days=7), event_count=3,
            ))
            result.relationships.append(EntityRelationship(
                source_id=acc.account_id, source_type="Account",
                relationship_type="SHIPPED_TO", target_id=shared_address.address_id,
                target_type="Address", first_seen=trigger_time,
                last_seen=trigger_time + timedelta(days=7), event_count=2,
            ))

        # Each ring member makes transactions
        fraud_network = self._high_risk_network()
        txns_per_member = max(1, n_target_txns // len(ring_accounts))
        all_txns: list[TransactionRecord] = []
        all_events: list[BehaviorEvent] = []

        for acc in ring_accounts:
            token = self._new_token(trigger_time)
            result.new_tokens.append(token)
            result.new_token_links.append(AccountPaymentTokenLink(
                account_id=acc.account_id, token_id=token.token_id,
                first_used_at=trigger_time,
            ))

            session_id = self.ids.next_id("SESSION")
            cursor = trigger_time + timedelta(hours=self.rng.uniform(0, 48))
            sess_start = cursor

            all_events.append(self._make_event(
                BehaviorEventType.LOGIN, cursor, session_id,
                acc.account_id, shared_device.device_id,
            ))
            cursor += timedelta(seconds=self.rng.uniform(10, 60))

            for _ in range(txns_per_member):
                amount = float(self.rng.uniform(50, 500))
                txn = self._make_fraud_txn(
                    acc, shared_device.device_id, fraud_network,
                    cursor, session_id, token.token_id,
                    amount=amount, address_id=shared_address.address_id,
                )
                all_txns.append(txn)
                all_events.append(self._make_event(
                    BehaviorEventType.TRANSACTION, cursor, session_id,
                    acc.account_id, shared_device.device_id,
                    metadata={"transaction_id": txn.transaction_id},
                ))
                cursor += timedelta(minutes=self.rng.uniform(5, 60))

            result.sessions.append(SessionRecord(
                session_id=session_id, account_id=acc.account_id,
                device_id=shared_device.device_id, network_id=fraud_network.network_id,
                ip_risk_score=fraud_network.base_ip_risk_score,
                login_velocity=0, started_at=sess_start, ended_at=cursor,
                events=[e for e in all_events if e.session_id == session_id],
            ))

        labels, gts = self._label_transactions(all_txns, FraudPattern.FRAUD_RING, FraudSeverity.CRITICAL, scenario_id)
        result.events.extend(all_events)
        result.transactions.extend(all_txns)
        result.labels.extend(labels)
        result.ground_truth.extend(gts)
        return result

    # --- 5. VELOCITY_BURST ---

    def _scenario_velocity_burst(
        self, candidate: AccountRecord, trigger_time: datetime,
        scenario_id: str, n_target_txns: int,
    ) -> ScenarioResult:
        """Rapid burst of transactions before card is blocked.

        Normal frequency → sudden burst of many transactions within
        minutes → escalating amounts → multiple merchants.
        """
        result = ScenarioResult(
            pattern=FraudPattern.VELOCITY_BURST,
            scenario_id=scenario_id,
            severity=FraudSeverity.HIGH,
            affected_account_ids=[candidate.account_id],
        )
        customer = self._get_customer(candidate)
        device_ids = self.ds._devices_by_account.get(candidate.account_id, [])
        token_ids = self.ds._tokens_by_account.get(candidate.account_id, [])
        if not customer or not device_ids or not token_ids:
            return result

        device_id = device_ids[0]
        token_id = token_ids[0]
        network = self._high_risk_network()

        session_id = self.ids.next_id("SESSION")
        cursor = trigger_time
        events: list[BehaviorEvent] = []
        txns: list[TransactionRecord] = []

        events.append(self._make_event(
            BehaviorEventType.LOGIN, cursor, session_id,
            candidate.account_id, device_id,
        ))
        cursor += timedelta(seconds=self.rng.uniform(3, 10))

        burst_count = max(n_target_txns, int(self.rng.integers(5, 15)))
        for i in range(burst_count):
            # Escalating amounts
            base = customer.avg_transaction_amount * (1.5 + i * 0.5)
            amount = float(base * self.rng.uniform(0.8, 1.5))

            txn = self._make_fraud_txn(
                candidate, device_id, network, cursor, session_id,
                token_id, amount=amount,
                billing_country=customer.country,
                shipping_country=customer.country,
            )
            txns.append(txn)
            events.append(self._make_event(
                BehaviorEventType.TRANSACTION, cursor, session_id,
                candidate.account_id, device_id,
                metadata={"transaction_id": txn.transaction_id},
            ))
            # Very short intervals (burst)
            cursor += timedelta(seconds=self.rng.uniform(10, 90))

        session = SessionRecord(
            session_id=session_id, account_id=candidate.account_id,
            device_id=device_id, network_id=network.network_id,
            ip_risk_score=network.base_ip_risk_score,
            login_velocity=0, started_at=trigger_time, ended_at=cursor,
            events=events,
        )

        labels, gts = self._label_transactions(txns, FraudPattern.VELOCITY_BURST, FraudSeverity.HIGH, scenario_id)
        result.sessions.append(session)
        result.events.extend(events)
        result.transactions.extend(txns)
        result.labels.extend(labels)
        result.ground_truth.extend(gts)
        return result

    # --- 6. PROMO_ABUSE ---

    def _scenario_promo_abuse(
        self, candidate: AccountRecord, trigger_time: datetime,
        scenario_id: str, n_target_txns: int,
    ) -> ScenarioResult:
        """Multiple new accounts from same device/address exploiting promos.

        Shared device → multiple new accounts → small qualifying purchases.
        """
        result = ScenarioResult(
            pattern=FraudPattern.PROMO_ABUSE,
            scenario_id=scenario_id,
            severity=FraudSeverity.MEDIUM,
            affected_account_ids=[candidate.account_id],
        )

        shared_device = self._new_device(trigger_time)
        result.new_devices.append(shared_device)
        network = self.ds.networks[int(self.rng.integers(0, len(self.ds.networks)))]

        abuse_accounts = [candidate]
        n_fake = int(self.rng.integers(2, 5))
        for _ in range(n_fake):
            new_cust = self._new_customer(trigger_time)
            result.new_customers.append(new_cust)
            acc = AccountRecord(
                account_id=self.ids.next_id("ACC"),
                customer_id=new_cust.customer_id,
                created_at=trigger_time, status="active", mfa_enabled=False,
            )
            result.new_accounts.append(acc)
            abuse_accounts.append(acc)
            result.affected_account_ids.append(acc.account_id)

        all_txns: list[TransactionRecord] = []
        all_events: list[BehaviorEvent] = []

        for acc in abuse_accounts:
            result.new_device_links.append(AccountDeviceLink(
                account_id=acc.account_id, device_id=shared_device.device_id,
                first_used_at=trigger_time, last_used_at=trigger_time + timedelta(hours=1),
            ))
            token = self._new_token(trigger_time)
            result.new_tokens.append(token)
            result.new_token_links.append(AccountPaymentTokenLink(
                account_id=acc.account_id, token_id=token.token_id,
                first_used_at=trigger_time,
            ))

            session_id = self.ids.next_id("SESSION")
            cursor = trigger_time + timedelta(minutes=self.rng.uniform(0, 30))
            sess_start = cursor

            all_events.append(self._make_event(
                BehaviorEventType.LOGIN, cursor, session_id,
                acc.account_id, shared_device.device_id,
            ))
            cursor += timedelta(seconds=self.rng.uniform(10, 30))

            # Small qualifying purchase
            amount = float(self.rng.uniform(5, 25))
            txn = self._make_fraud_txn(
                acc, shared_device.device_id, network, cursor,
                session_id, token.token_id, amount=amount,
            )
            all_txns.append(txn)
            all_events.append(self._make_event(
                BehaviorEventType.TRANSACTION, cursor, session_id,
                acc.account_id, shared_device.device_id,
                metadata={"transaction_id": txn.transaction_id},
            ))
            cursor += timedelta(seconds=30)

            result.sessions.append(SessionRecord(
                session_id=session_id, account_id=acc.account_id,
                device_id=shared_device.device_id, network_id=network.network_id,
                ip_risk_score=network.base_ip_risk_score,
                login_velocity=0, started_at=sess_start, ended_at=cursor,
                events=[e for e in all_events if e.session_id == session_id],
            ))

        labels, gts = self._label_transactions(all_txns, FraudPattern.PROMO_ABUSE, FraudSeverity.MEDIUM, scenario_id)
        result.events.extend(all_events)
        result.transactions.extend(all_txns)
        result.labels.extend(labels)
        result.ground_truth.extend(gts)
        return result

    # --- 7. FRIENDLY_FRAUD ---

    def _scenario_friendly_fraud(
        self, candidate: AccountRecord, trigger_time: datetime,
        scenario_id: str, n_target_txns: int,
    ) -> ScenarioResult:
        """Legitimate purchase followed by false chargeback claim.

        Normal behavior → normal transaction → chargeback label.
        The transaction itself looks completely normal.
        """
        result = ScenarioResult(
            pattern=FraudPattern.FRIENDLY_FRAUD,
            scenario_id=scenario_id,
            severity=FraudSeverity.LOW,
            affected_account_ids=[candidate.account_id],
        )
        customer = self._get_customer(candidate)
        device_ids = self.ds._devices_by_account.get(candidate.account_id, [])
        token_ids = self.ds._tokens_by_account.get(candidate.account_id, [])
        if not customer or not device_ids or not token_ids:
            return result

        device_id = device_ids[0]
        token_id = token_ids[0]
        # Use a normal (non-suspicious) network
        normal_nets = [n for n in self.ds.networks if n.network_type == "residential"]
        network = normal_nets[int(self.rng.integers(0, len(normal_nets)))] if normal_nets else self.ds.networks[0]

        session_id = self.ids.next_id("SESSION")
        cursor = trigger_time
        events: list[BehaviorEvent] = []

        # Normal-looking session
        events.append(self._make_event(BehaviorEventType.LOGIN, cursor, session_id, candidate.account_id, device_id))
        cursor += timedelta(seconds=self.rng.uniform(10, 30))
        events.append(self._make_event(BehaviorEventType.SEARCH, cursor, session_id, candidate.account_id, device_id))
        cursor += timedelta(seconds=self.rng.uniform(30, 120))
        events.append(self._make_event(BehaviorEventType.PRODUCT_VIEW, cursor, session_id, candidate.account_id, device_id))
        cursor += timedelta(seconds=self.rng.uniform(30, 90))
        events.append(self._make_event(BehaviorEventType.ADD_TO_CART, cursor, session_id, candidate.account_id, device_id))
        cursor += timedelta(seconds=self.rng.uniform(10, 30))
        events.append(self._make_event(BehaviorEventType.CHECKOUT_STARTED, cursor, session_id, candidate.account_id, device_id))
        cursor += timedelta(seconds=self.rng.uniform(15, 45))

        # Normal-amount transaction
        amount = float(customer.avg_transaction_amount * self.rng.uniform(0.5, 2.0))
        txn = self._make_fraud_txn(
            candidate, device_id, network, cursor, session_id,
            token_id, amount=amount,
            billing_country=customer.country,
            shipping_country=customer.country,
            status="approved",
        )
        events.append(self._make_event(
            BehaviorEventType.TRANSACTION, cursor, session_id,
            candidate.account_id, device_id,
            metadata={"transaction_id": txn.transaction_id},
        ))

        session = SessionRecord(
            session_id=session_id, account_id=candidate.account_id,
            device_id=device_id, network_id=network.network_id,
            ip_risk_score=network.base_ip_risk_score,
            login_velocity=0, started_at=trigger_time, ended_at=cursor,
            events=events,
        )

        labels, gts = self._label_transactions([txn], FraudPattern.FRIENDLY_FRAUD, FraudSeverity.LOW, scenario_id)
        result.sessions.append(session)
        result.events.extend(events)
        result.transactions.append(txn)
        result.labels.extend(labels)
        result.ground_truth.extend(gts)
        return result

    # --- 8. DEVICE_SPOOFING ---

    def _scenario_device_spoofing(
        self, candidate: AccountRecord, trigger_time: datetime,
        scenario_id: str, n_target_txns: int,
    ) -> ScenarioResult:
        """Device emulator or fingerprint randomization.

        Multiple unique devices appear in rapid succession,
        some with is_emulator=True, from datacenter networks.
        """
        result = ScenarioResult(
            pattern=FraudPattern.DEVICE_SPOOFING,
            scenario_id=scenario_id,
            severity=FraudSeverity.HIGH,
            affected_account_ids=[candidate.account_id],
        )
        customer = self._get_customer(candidate)
        token_ids = self.ds._tokens_by_account.get(candidate.account_id, [])
        if not customer or not token_ids:
            return result

        token_id = token_ids[0]
        fraud_network = self._high_risk_network()
        all_events: list[BehaviorEvent] = []
        all_txns: list[TransactionRecord] = []

        for i in range(n_target_txns):
            # New spoofed device each time
            spoofed_device = self._new_device(
                trigger_time + timedelta(minutes=i * 5),
                is_emulator=bool(self.rng.random() < 0.5),
            )
            result.new_devices.append(spoofed_device)
            result.new_device_links.append(AccountDeviceLink(
                account_id=candidate.account_id,
                device_id=spoofed_device.device_id,
                first_used_at=trigger_time + timedelta(minutes=i * 5),
                last_used_at=trigger_time + timedelta(minutes=i * 5 + 3),
            ))

            session_id = self.ids.next_id("SESSION")
            cursor = trigger_time + timedelta(minutes=i * 5)
            sess_start = cursor

            all_events.append(self._make_event(
                BehaviorEventType.LOGIN, cursor, session_id,
                candidate.account_id, spoofed_device.device_id,
            ))
            cursor += timedelta(seconds=self.rng.uniform(5, 15))

            amount = float(customer.avg_transaction_amount * self.rng.uniform(1, 5))
            txn = self._make_fraud_txn(
                candidate, spoofed_device.device_id, fraud_network,
                cursor, session_id, token_id, amount=amount,
                billing_country=customer.country,
                shipping_country=customer.country,
            )
            all_txns.append(txn)
            all_events.append(self._make_event(
                BehaviorEventType.TRANSACTION, cursor, session_id,
                candidate.account_id, spoofed_device.device_id,
                metadata={"transaction_id": txn.transaction_id},
            ))
            cursor += timedelta(seconds=30)

            result.sessions.append(SessionRecord(
                session_id=session_id, account_id=candidate.account_id,
                device_id=spoofed_device.device_id, network_id=fraud_network.network_id,
                ip_risk_score=fraud_network.base_ip_risk_score,
                login_velocity=i, started_at=sess_start, ended_at=cursor,
                events=[e for e in all_events if e.session_id == session_id],
            ))

        labels, gts = self._label_transactions(all_txns, FraudPattern.DEVICE_SPOOFING, FraudSeverity.HIGH, scenario_id)
        result.events.extend(all_events)
        result.transactions.extend(all_txns)
        result.labels.extend(labels)
        result.ground_truth.extend(gts)
        return result

    # --- 9. GEO_MISMATCH ---

    def _scenario_geo_mismatch(
        self, candidate: AccountRecord, trigger_time: datetime,
        scenario_id: str, n_target_txns: int,
    ) -> ScenarioResult:
        """Billing/shipping country mismatch with high-risk corridor.

        Transaction from one country, shipping to a different country,
        using a freight forwarder address.
        """
        result = ScenarioResult(
            pattern=FraudPattern.GEO_MISMATCH,
            scenario_id=scenario_id,
            severity=FraudSeverity.MEDIUM,
            affected_account_ids=[candidate.account_id],
        )
        customer = self._get_customer(candidate)
        device_ids = self.ds._devices_by_account.get(candidate.account_id, [])
        token_ids = self.ds._tokens_by_account.get(candidate.account_id, [])
        if not customer or not device_ids or not token_ids:
            return result

        import hashlib
        # Create freight-forwarder address in different country
        mismatch_country = "NG" if customer.country != "NG" else "GH"
        ff_address = AddressRecord(
            address_id=self.ids.next_id("ADDR"),
            country=mismatch_country,
            region_hash=hashlib.sha256(f"geo-{self.rng.integers(0, 10**6)}".encode()).hexdigest()[:12],
            is_freight_forwarder_flag=True,
        )
        result.new_addresses.append(ff_address)
        result.new_address_links.append(AccountAddressLink(
            account_id=candidate.account_id,
            address_id=ff_address.address_id,
            address_type="shipping",
        ))

        device_id = device_ids[0]
        token_id = token_ids[0]
        network = self.ds.networks[int(self.rng.integers(0, len(self.ds.networks)))]

        session_id = self.ids.next_id("SESSION")
        cursor = trigger_time
        events: list[BehaviorEvent] = []
        txns: list[TransactionRecord] = []

        events.append(self._make_event(
            BehaviorEventType.LOGIN, cursor, session_id,
            candidate.account_id, device_id,
        ))
        cursor += timedelta(seconds=self.rng.uniform(10, 30))

        for _ in range(max(1, n_target_txns)):
            amount = float(self.rng.uniform(100, 1500))
            txn = self._make_fraud_txn(
                candidate, device_id, network, cursor, session_id,
                token_id, amount=amount,
                address_id=ff_address.address_id,
                billing_country=customer.country,
                shipping_country=mismatch_country,
            )
            txns.append(txn)
            events.append(self._make_event(
                BehaviorEventType.TRANSACTION, cursor, session_id,
                candidate.account_id, device_id,
                metadata={"transaction_id": txn.transaction_id},
            ))
            cursor += timedelta(minutes=self.rng.uniform(5, 30))

        session = SessionRecord(
            session_id=session_id, account_id=candidate.account_id,
            device_id=device_id, network_id=network.network_id,
            ip_risk_score=network.base_ip_risk_score,
            login_velocity=0, started_at=trigger_time, ended_at=cursor,
            events=events,
        )

        labels, gts = self._label_transactions(txns, FraudPattern.GEO_MISMATCH, FraudSeverity.MEDIUM, scenario_id)
        result.sessions.append(session)
        result.events.extend(events)
        result.transactions.extend(txns)
        result.labels.extend(labels)
        result.ground_truth.extend(gts)
        return result

    # --- 10. RESELLER_MULE ---

    def _scenario_reseller_mule(
        self, candidate: AccountRecord, trigger_time: datetime,
        scenario_id: str, n_target_txns: int,
    ) -> ScenarioResult:
        """Reseller/mule network laundering through marketplace sellers.

        Multiple seller accounts at the same merchant, sharing devices/addresses,
        with unusual transaction patterns.
        """
        result = ScenarioResult(
            pattern=FraudPattern.RESELLER_MULE,
            scenario_id=scenario_id,
            severity=FraudSeverity.HIGH,
            affected_account_ids=[candidate.account_id],
        )
        customer = self._get_customer(candidate)
        if not customer:
            return result

        shared_device = self._new_device(trigger_time)
        result.new_devices.append(shared_device)
        fraud_network = self._high_risk_network()

        # Create mule accounts that share infrastructure
        mule_accounts = [candidate]
        n_mules = int(self.rng.integers(2, 4))
        for _ in range(n_mules):
            new_cust = self._new_customer(trigger_time)
            result.new_customers.append(new_cust)
            acc = AccountRecord(
                account_id=self.ids.next_id("ACC"),
                customer_id=new_cust.customer_id,
                created_at=trigger_time - timedelta(days=int(self.rng.integers(1, 14))),
                status="active", mfa_enabled=False,
            )
            result.new_accounts.append(acc)
            mule_accounts.append(acc)
            result.affected_account_ids.append(acc.account_id)
            result.new_device_links.append(AccountDeviceLink(
                account_id=acc.account_id, device_id=shared_device.device_id,
                first_used_at=trigger_time,
                last_used_at=trigger_time + timedelta(days=5),
            ))

        result.new_device_links.append(AccountDeviceLink(
            account_id=candidate.account_id, device_id=shared_device.device_id,
            first_used_at=trigger_time,
            last_used_at=trigger_time + timedelta(days=5),
        ))

        # Graph relationships between mules
        for i, acc in enumerate(mule_accounts):
            for j, other in enumerate(mule_accounts):
                if i < j:
                    result.relationships.append(EntityRelationship(
                        source_id=acc.account_id, source_type="Account",
                        relationship_type="SHARED_DEVICE",
                        target_id=other.account_id, target_type="Account",
                        first_seen=trigger_time,
                        last_seen=trigger_time + timedelta(days=5),
                        event_count=int(self.rng.integers(2, 8)),
                    ))

        # Each mule makes transactions
        all_txns: list[TransactionRecord] = []
        all_events: list[BehaviorEvent] = []
        txns_per_mule = max(1, n_target_txns // len(mule_accounts))

        for acc in mule_accounts:
            token = self._new_token(trigger_time)
            result.new_tokens.append(token)
            result.new_token_links.append(AccountPaymentTokenLink(
                account_id=acc.account_id, token_id=token.token_id,
                first_used_at=trigger_time,
            ))

            session_id = self.ids.next_id("SESSION")
            cursor = trigger_time + timedelta(hours=self.rng.uniform(0, 24))
            sess_start = cursor

            all_events.append(self._make_event(
                BehaviorEventType.LOGIN, cursor, session_id,
                acc.account_id, shared_device.device_id,
            ))
            cursor += timedelta(seconds=self.rng.uniform(10, 30))

            for _ in range(txns_per_mule):
                amount = float(self.rng.uniform(100, 800))
                txn = self._make_fraud_txn(
                    acc, shared_device.device_id, fraud_network,
                    cursor, session_id, token.token_id, amount=amount,
                )
                all_txns.append(txn)
                all_events.append(self._make_event(
                    BehaviorEventType.TRANSACTION, cursor, session_id,
                    acc.account_id, shared_device.device_id,
                    metadata={"transaction_id": txn.transaction_id},
                ))
                cursor += timedelta(minutes=self.rng.uniform(10, 60))

            result.sessions.append(SessionRecord(
                session_id=session_id, account_id=acc.account_id,
                device_id=shared_device.device_id,
                network_id=fraud_network.network_id,
                ip_risk_score=fraud_network.base_ip_risk_score,
                login_velocity=0, started_at=sess_start, ended_at=cursor,
                events=[e for e in all_events if e.session_id == session_id],
            ))

        labels, gts = self._label_transactions(all_txns, FraudPattern.RESELLER_MULE, FraudSeverity.HIGH, scenario_id)
        result.events.extend(all_events)
        result.transactions.extend(all_txns)
        result.labels.extend(labels)
        result.ground_truth.extend(gts)
        return result
