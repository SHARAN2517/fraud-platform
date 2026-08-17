"""Behavioral timeline engine — generates realistic session/event sequences.

This is the core simulation module. It produces chronologically ordered
sessions, behavioral events, and transactions that emerge naturally
from customer behavioral profiles.

Key design principles:
- Transactions emerge from sessions (LOGIN → browse → CHECKOUT → TRANSACTION)
- Activity intensity is scaled to approximate the configured n_transactions target
- Behavioral baselines are tracked per-customer and never use future information
- All timestamps are strictly chronological within sessions
- Normal customers exhibit natural variation in timing, amounts, and patterns

Usage::

    engine = BehaviorEngine(dataset, rng, ids)
    engine.generate_timelines()
    # dataset.sessions, dataset.events, dataset.transactions are now populated
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Optional

import numpy as np

from data.generator.config import BehaviorEventType, GeneratorConfig, SEGMENT_PROFILES
from data.generator.entities import (
    AccountRecord,
    BehaviorEvent,
    CustomerProfile,
    GeneratedDataset,
    IdCounter,
    MerchantRecord,
    NetworkProfile,
    ProductRecord,
    SessionRecord,
    TransactionRecord,
)


class BehaviorEngine:
    """Generates realistic behavioral timelines for all customers.

    The engine iterates day-by-day through the simulation window. For each
    customer/account, it probabilistically generates sessions based on the
    customer's behavioral profile. Each session contains a realistic sequence
    of events, some of which result in transactions.

    The ``n_transactions`` target from config is treated as approximate:
    an activity multiplier scales all customers' frequencies so the total
    transaction count lands near the target.
    """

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
        self._sim_end = self._sim_start + timedelta(days=self.config.simulation_days)

        # Precompute activity multiplier so total transactions ≈ target
        self._activity_multiplier = self._compute_activity_multiplier()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def generate_timelines(self) -> None:
        """Generate all normal (non-fraud) behavioral timelines.

        Populates ``dataset.sessions``, ``dataset.events``, and
        ``dataset.transactions``.
        """
        for customer in self.ds.customers:
            account = self.ds.get_customer_account(customer.customer_id)
            if account is None or account.status != "active":
                continue

            self._generate_customer_timeline(customer, account)

        # Sort everything chronologically
        self.ds.sessions.sort(key=lambda s: s.started_at)
        self.ds.events.sort(key=lambda e: e.timestamp)
        self.ds.transactions.sort(key=lambda t: t.timestamp)

    # ------------------------------------------------------------------
    # Activity scaling
    # ------------------------------------------------------------------

    def _compute_activity_multiplier(self) -> float:
        """Estimate natural transaction volume and compute a scaling factor.

        Calibrates total transaction volume to land near n_transactions.
        """
        sim_days = self.config.simulation_days
        target = self.config.n_transactions * (1.0 - self.config.fraud_rate)

        natural_total = sum(c.transaction_frequency * sim_days for c in self.ds.customers)
        if natural_total < 1:
            return 1.0

        multiplier = target / natural_total
        return float(np.clip(multiplier, 0.05, 20.0))

    # ------------------------------------------------------------------
    # Per-customer timeline generation
    # ------------------------------------------------------------------

    def _generate_customer_timeline(
        self,
        customer: CustomerProfile,
        account: AccountRecord,
    ) -> None:
        """Generate all sessions for one customer across the simulation window."""
        # Effective session frequency (scaled)
        daily_session_prob = customer.session_frequency * self._activity_multiplier

        # Get available devices, tokens, addresses for this account
        device_ids = self.ds._devices_by_account.get(account.account_id, [])
        token_ids = self.ds._tokens_by_account.get(account.account_id, [])
        address_ids = self.ds._addresses_by_account.get(account.account_id, [])

        if not device_ids or not token_ids:
            return  # Can't generate sessions without devices/tokens

        # Track login velocity (sessions in last 24h)
        recent_session_times: list[datetime] = []

        current_day = self._sim_start
        while current_day < self._sim_end:
            # Poisson-distributed sessions per day
            n_sessions = int(self.rng.poisson(lam=max(0.01, daily_session_prob)))

            for _ in range(n_sessions):
                # Pick session start time within customer's active hours
                session_start = self._pick_session_time(customer, current_day)
                if session_start >= self._sim_end:
                    break

                # Compute login velocity
                cutoff = session_start - timedelta(hours=24)
                recent_session_times = [
                    t for t in recent_session_times if t > cutoff
                ]
                login_velocity = len(recent_session_times)

                # Pick device and network
                device_id = self._pick_device(device_ids, customer)
                network = self._pick_network(customer)

                session = self._generate_session(
                    customer=customer,
                    account=account,
                    device_id=device_id,
                    network=network,
                    session_start=session_start,
                    login_velocity=login_velocity,
                    token_ids=token_ids,
                    address_ids=address_ids,
                )

                self.ds.sessions.append(session)
                self.ds.events.extend(session.events)
                recent_session_times.append(session_start)

            current_day += timedelta(days=1)

    # ------------------------------------------------------------------
    # Session generation
    # ------------------------------------------------------------------

    def _generate_session(
        self,
        customer: CustomerProfile,
        account: AccountRecord,
        device_id: str,
        network: NetworkProfile,
        session_start: datetime,
        login_velocity: int,
        token_ids: list[str],
        address_ids: list[str],
    ) -> SessionRecord:
        """Generate a single session with realistic event sequence.

        Session flow:
        LOGIN → [SEARCH → PRODUCT_VIEW]* → [ADD_TO_CART → CHECKOUT → TRANSACTION]? → LOGOUT
        """
        session_id = self.ids.next_id("SESSION")
        events: list[BehaviorEvent] = []
        cursor = session_start

        # --- LOGIN ---
        events.append(self._make_event(
            BehaviorEventType.LOGIN, cursor, session_id,
            account.account_id, device_id,
        ))
        cursor += timedelta(seconds=self.rng.uniform(1, 5))

        # --- Browsing phase ---
        n_browse_actions = int(self.rng.poisson(lam=3))
        for _ in range(n_browse_actions):
            # SEARCH or PRODUCT_VIEW
            if self.rng.random() < 0.4:
                events.append(self._make_event(
                    BehaviorEventType.SEARCH, cursor, session_id,
                    account.account_id, device_id,
                    metadata={"query_category": self._pick_category(customer)},
                ))
                cursor += timedelta(seconds=self.rng.uniform(10, 60))

            events.append(self._make_event(
                BehaviorEventType.PRODUCT_VIEW, cursor, session_id,
                account.account_id, device_id,
                metadata={"category": self._pick_category(customer)},
            ))
            cursor += timedelta(seconds=self.rng.uniform(15, 120))

        # --- Purchase decision ---
        # Probability that this session results in a purchase based on customer's txn/session ratio
        ratio = customer.transaction_frequency / max(0.01, customer.session_frequency)
        purchase_prob = min(0.85, max(0.1, ratio) * (1 + 0.05 * n_browse_actions))

        if self.rng.random() < purchase_prob and n_browse_actions > 0:
            # ADD_TO_CART
            events.append(self._make_event(
                BehaviorEventType.ADD_TO_CART, cursor, session_id,
                account.account_id, device_id,
            ))
            cursor += timedelta(seconds=self.rng.uniform(5, 30))

            # Occasional cart abandonment
            if self.rng.random() < 0.15:
                events.append(self._make_event(
                    BehaviorEventType.REMOVE_FROM_CART, cursor, session_id,
                    account.account_id, device_id,
                ))
                cursor += timedelta(seconds=self.rng.uniform(5, 20))
            else:
                # CHECKOUT_STARTED
                events.append(self._make_event(
                    BehaviorEventType.CHECKOUT_STARTED, cursor, session_id,
                    account.account_id, device_id,
                ))
                cursor += timedelta(seconds=self.rng.uniform(10, 60))

                # PAYMENT_ATTEMPT
                events.append(self._make_event(
                    BehaviorEventType.PAYMENT_ATTEMPT, cursor, session_id,
                    account.account_id, device_id,
                ))
                cursor += timedelta(seconds=self.rng.uniform(2, 10))

                # TRANSACTION
                txn = self._generate_transaction(
                    customer=customer,
                    account=account,
                    device_id=device_id,
                    network=network,
                    timestamp=cursor,
                    session_id=session_id,
                    token_ids=token_ids,
                    address_ids=address_ids,
                )
                self.ds.transactions.append(txn)

                events.append(self._make_event(
                    BehaviorEventType.TRANSACTION, cursor, session_id,
                    account.account_id, device_id,
                    metadata={"transaction_id": txn.transaction_id},
                ))
                cursor += timedelta(seconds=self.rng.uniform(2, 10))

        # --- LOGOUT ---
        # Some sessions don't have explicit logout (session timeout)
        if self.rng.random() < 0.75:
            events.append(self._make_event(
                BehaviorEventType.LOGOUT, cursor, session_id,
                account.account_id, device_id,
            ))
            cursor += timedelta(seconds=self.rng.uniform(1, 3))

        session = SessionRecord(
            session_id=session_id,
            account_id=account.account_id,
            device_id=device_id,
            network_id=network.network_id,
            ip_risk_score=network.base_ip_risk_score,
            login_velocity=login_velocity,
            started_at=session_start,
            ended_at=cursor,
            events=events,
        )
        return session

    # ------------------------------------------------------------------
    # Transaction generation
    # ------------------------------------------------------------------

    def _generate_transaction(
        self,
        customer: CustomerProfile,
        account: AccountRecord,
        device_id: str,
        network: NetworkProfile,
        timestamp: datetime,
        session_id: str,
        token_ids: list[str],
        address_ids: list[str],
    ) -> TransactionRecord:
        """Generate a single transaction consistent with customer's baseline."""
        # Amount: log-normal centered on customer's average
        log_mean = np.log(max(1.0, customer.avg_transaction_amount))
        log_std = max(0.1, customer.amount_std / customer.avg_transaction_amount)
        amount = float(np.clip(
            self.rng.lognormal(mean=log_mean, sigma=log_std),
            1.0,
            50000.0,
        ))

        # Pick merchant from preferred categories
        category = self._pick_category(customer)
        merchant = self._pick_merchant_by_category(category)
        seller = self._pick_seller_for_merchant(merchant)

        # Pick payment token and address
        token_id = self._pick_from_list(token_ids)
        address_id = self._pick_from_list(address_ids) if address_ids else None

        # Determine billing/shipping countries
        billing_country = customer.country
        shipping_country = customer.country
        # Traveling customers sometimes ship to different countries
        if customer.segment.value == "traveling" and self.rng.random() < 0.3:
            other_countries = [c for c in ["US", "GB", "DE", "FR", "JP"]
                               if c != customer.country]
            if other_countries:
                shipping_country = other_countries[
                    int(self.rng.integers(0, len(other_countries)))
                ]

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
            timestamp=timestamp,
            status="approved",
            session_id=session_id,
        )

    # ------------------------------------------------------------------
    # Helper methods
    # ------------------------------------------------------------------

    def _make_event(
        self,
        event_type: BehaviorEventType,
        timestamp: datetime,
        session_id: str,
        account_id: str,
        device_id: str,
        metadata: dict | None = None,
    ) -> BehaviorEvent:
        """Create a single behavioral event."""
        return BehaviorEvent(
            event_id=self.ids.next_id("EVENT"),
            event_type=event_type.value,
            timestamp=timestamp,
            session_id=session_id,
            account_id=account_id,
            device_id=device_id,
            metadata=metadata or {},
        )

    def _pick_session_time(
        self, customer: CustomerProfile, day: datetime
    ) -> datetime:
        """Pick a session start time within the customer's active hours."""
        start_h, end_h = customer.active_hours
        if end_h <= start_h:
            end_h = start_h + 1
        hour = self.rng.uniform(start_h, min(end_h, 23.99))
        minute = self.rng.uniform(0, 59.99)
        return day.replace(
            hour=int(hour) % 24,
            minute=int(minute),
            second=int(self.rng.integers(0, 60)),
            microsecond=0,
        )

    def _pick_device(
        self, device_ids: list[str], customer: CustomerProfile
    ) -> str:
        """Pick a device for this session, favoring primary device."""
        if len(device_ids) == 1:
            return device_ids[0]
        # Weight toward first device (primary)
        weights = np.array([2.0] + [1.0] * (len(device_ids) - 1))
        weights = weights / weights.sum()
        idx = int(self.rng.choice(len(device_ids), p=weights))
        return device_ids[idx]

    def _pick_network(self, customer: CustomerProfile) -> NetworkProfile:
        """Pick a network profile appropriate for this customer."""
        networks = self.ds.networks
        if not networks:
            # Fallback — shouldn't happen in normal flow
            return NetworkProfile(
                network_id="NET-FALLBACK", network_type="residential",
                country=customer.country, asn_category="ASN-0000",
                base_ip_risk_score=0.05,
            )

        # Prefer networks matching customer's country
        same_country = [n for n in networks if n.country == customer.country]
        pool = same_country if same_country and self.rng.random() < 0.7 else networks

        # Weight by network type preference
        # Most customers use residential/mobile; traveling may use vpn
        weights = []
        for n in pool:
            if n.network_type == "residential":
                w = 5.0
            elif n.network_type == "mobile":
                w = 3.0 * customer.mobile_ratio
            elif n.network_type == "vpn":
                # ~5-10% of legit customers use VPN
                w = 0.3 if customer.segment.value != "traveling" else 1.0
            elif n.network_type == "datacenter":
                w = 0.05
            else:
                w = 0.2
            weights.append(w)

        weights_arr = np.array(weights)
        if weights_arr.sum() == 0:
            weights_arr = np.ones(len(pool))
        weights_arr = weights_arr / weights_arr.sum()

        idx = int(self.rng.choice(len(pool), p=weights_arr))
        return pool[idx]

    def _pick_category(self, customer: CustomerProfile) -> str:
        """Pick a merchant category, favoring customer's preferred categories."""
        if customer.preferred_categories and self.rng.random() < 0.7:
            idx = int(self.rng.integers(0, len(customer.preferred_categories)))
            return customer.preferred_categories[idx]
        all_cats = list(self.ds._products_by_merchant.values())
        if all_cats:
            products = all_cats[int(self.rng.integers(0, len(all_cats)))]
            if products:
                return products[int(self.rng.integers(0, len(products)))].category
        return "other"

    def _pick_merchant_by_category(
        self, category: str
    ) -> Optional[MerchantRecord]:
        """Pick a merchant matching the given category."""
        matching = [
            m for m in self.ds.merchants if m.category == category
        ]
        if not matching:
            # Fallback to any merchant
            matching = self.ds.merchants
        if not matching:
            return None
        idx = int(self.rng.integers(0, len(matching)))
        return matching[idx]

    def _pick_seller_for_merchant(
        self, merchant: Optional[MerchantRecord]
    ) -> Optional["SellerRecord"]:
        """Pick a seller for the given merchant."""
        if merchant is None:
            return None
        sellers = self.ds._sellers_by_merchant.get(merchant.merchant_id, [])
        if not sellers:
            return None
        idx = int(self.rng.integers(0, len(sellers)))
        return sellers[idx]

    def _pick_from_list(self, items: list[str]) -> str:
        """Pick a random item from a list of string IDs."""
        if len(items) == 1:
            return items[0]
        idx = int(self.rng.integers(0, len(items)))
        return items[idx]
