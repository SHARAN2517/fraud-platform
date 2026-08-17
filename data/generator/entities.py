"""Entity definitions and generators for synthetic data simulation.

Contains:
- All dataclass types shared across the generator pipeline
- Distribution constants for realistic entity generation
- EntityGenerator: creates customers, accounts, devices, networks,
  payment tokens, addresses, merchants, sellers, products
- GeneratedDataset: mutable container for the entire simulation state
- IdCounter: sequential ID generator (CUST-000001 format)

SQL compatibility:
- All field names match the Phase 1 PostgreSQL schema exactly
- Enum values match SQL CHECK constraints
- Generator-internal fields (not in SQL) are clearly marked
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Optional

import numpy as np

from data.generator.config import (
    CATEGORY_PRICE_RANGES,
    SEGMENT_PROFILES,
    CustomerSegment,
    GeneratorConfig,
)

# ---------------------------------------------------------------------------
# Distribution constants
# ---------------------------------------------------------------------------

COUNTRY_WEIGHTS: dict[str, float] = {
    "US": 0.35, "GB": 0.12, "CA": 0.08, "DE": 0.07, "FR": 0.06,
    "JP": 0.05, "AU": 0.05, "BR": 0.04, "IN": 0.04, "NL": 0.03,
    "ES": 0.03, "IT": 0.03, "SE": 0.02, "MX": 0.02, "SG": 0.01,
}

SEGMENT_WEIGHTS: dict[CustomerSegment, float] = {
    CustomerSegment.CASUAL: 0.35,
    CustomerSegment.REGULAR: 0.30,
    CustomerSegment.FREQUENT: 0.15,
    CustomerSegment.HIGH_VALUE: 0.08,
    CustomerSegment.MOBILE_HEAVY: 0.07,
    CustomerSegment.TRAVELING: 0.05,
}

# OS distribution for device generation
OS_DESKTOP: dict[str, float] = {"Windows": 0.55, "macOS": 0.35, "Linux": 0.10}
OS_MOBILE: dict[str, float] = {"iOS": 0.55, "Android": 0.45}

MERCHANT_CATEGORIES: dict[str, float] = {
    "electronics": 0.15, "clothing": 0.18, "grocery": 0.12,
    "home_garden": 0.10, "health_beauty": 0.08, "sports": 0.07,
    "books_media": 0.06, "toys_games": 0.05, "jewelry_luxury": 0.04,
    "digital_software": 0.08, "travel_tickets": 0.05, "other": 0.02,
}

PAYMENT_TYPE_WEIGHTS: dict[str, float] = {
    "credit_card": 0.45, "debit_card": 0.25, "digital_wallet": 0.18,
    "bank_transfer": 0.07, "gift_card": 0.05,
}

MERCHANT_RISK_TIER_WEIGHTS: dict[str, float] = {
    "low": 0.30, "standard": 0.50, "elevated": 0.15, "high": 0.05,
}

# Fraction of customers who legitimately share devices/addresses
LEGITIMATE_DEVICE_SHARE_RATE = 0.03
LEGITIMATE_ADDRESS_SHARE_RATE = 0.05


# ---------------------------------------------------------------------------
# ID generator
# ---------------------------------------------------------------------------

class IdCounter:
    """Sequential ID generator producing formatted IDs like CUST-000001."""

    def __init__(self) -> None:
        self._counters: dict[str, int] = {}

    def next_id(self, prefix: str) -> str:
        """Return the next sequential ID for the given prefix."""
        count = self._counters.get(prefix, 0) + 1
        self._counters[prefix] = count
        return f"{prefix}-{count:06d}"

    def current_count(self, prefix: str) -> int:
        """Return the current count for a prefix (0 if unused)."""
        return self._counters.get(prefix, 0)


# ---------------------------------------------------------------------------
# Dataclasses — entity records
# ---------------------------------------------------------------------------

@dataclass
class CustomerProfile:
    """Customer with behavioral baseline for simulation.

    SQL-mapped fields: customer_id, created_at, country, risk_flags
    Generator-internal fields: segment, behavioral baseline parameters
    """
    customer_id: str
    segment: CustomerSegment  # internal — not in SQL
    country: str
    created_at: datetime
    risk_flags: dict = field(default_factory=dict)

    # Behavioral baseline (internal — powers behavior.py)
    avg_transaction_amount: float = 50.0
    amount_std: float = 25.0
    transaction_frequency: float = 0.5  # transactions per day
    session_frequency: float = 1.0      # sessions per day
    typical_session_duration_mins: float = 15.0
    active_hours: tuple[int, int] = (9, 22)  # start, end hour
    preferred_categories: list[str] = field(default_factory=list)
    mobile_ratio: float = 0.4  # fraction of sessions on mobile


@dataclass
class AccountRecord:
    """Maps to SQL ``accounts`` table.

    Fields: account_id, customer_id, created_at, status, mfa_enabled.
    ``account_age_days`` is a generated column in SQL — not stored here.
    """
    account_id: str
    customer_id: str
    created_at: datetime
    status: str = "active"       # active | suspended | closed
    mfa_enabled: bool = False


@dataclass
class DeviceRecord:
    """Maps to SQL ``devices`` table."""
    device_id: str
    device_fingerprint_hash: str
    os: str
    is_emulator_flag: bool = False
    first_seen_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))


@dataclass
class NetworkProfile:
    """In-memory network profile — no dedicated SQL table.

    Populates ``ip_risk_score`` and ``network_type`` columns on
    transactions/sessions. Exported as Neo4j ``IPNetwork`` nodes.

    ``network_type`` values match SQL CHECK: residential|datacenter|vpn|mobile|unknown
    """
    network_id: str
    network_type: str          # matches SQL CHECK constraint
    country: str
    asn_category: str
    base_ip_risk_score: float  # [0, 1]
    is_anonymous: bool = False


@dataclass
class PaymentTokenRecord:
    """Maps to SQL ``payment_tokens`` table.

    ``token_type`` values match SQL CHECK:
    credit_card|debit_card|digital_wallet|bank_transfer|gift_card
    """
    token_id: str
    token_type: str
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))


@dataclass
class AddressRecord:
    """Maps to SQL ``addresses`` table."""
    address_id: str
    country: str
    region_hash: str
    is_freight_forwarder_flag: bool = False


@dataclass
class MerchantRecord:
    """Maps to SQL ``merchants`` table.

    ``risk_tier`` values match SQL CHECK: low|standard|elevated|high
    """
    merchant_id: str
    category: str
    risk_tier: str = "standard"


@dataclass
class SellerRecord:
    """Maps to SQL ``sellers`` table."""
    seller_id: str
    merchant_id: str
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))


@dataclass
class ProductRecord:
    """Auxiliary product data — NO SQL table. Export to auxiliary/ only."""
    product_id: str
    merchant_id: str
    category: str
    base_price: float
    price_variance: float = 0.1  # fractional variance around base_price


# ---------------------------------------------------------------------------
# Dataclasses — junction table records
# ---------------------------------------------------------------------------

@dataclass
class AccountDeviceLink:
    """Maps to SQL ``account_devices`` junction table."""
    account_id: str
    device_id: str
    first_used_at: datetime
    last_used_at: datetime


@dataclass
class AccountPaymentTokenLink:
    """Maps to SQL ``account_payment_tokens`` junction table."""
    account_id: str
    token_id: str
    first_used_at: datetime


@dataclass
class AccountAddressLink:
    """Maps to SQL ``account_addresses`` junction table.

    ``address_type`` values match SQL CHECK: billing|shipping|both
    """
    account_id: str
    address_id: str
    address_type: str  # billing | shipping | both


# ---------------------------------------------------------------------------
# Dataclasses — behavioral / event records
# ---------------------------------------------------------------------------

@dataclass
class BehaviorEvent:
    """Single behavioral event within a session.

    Internal to the generator — not a SQL table. Exported to
    auxiliary/events.csv for research use.
    """
    event_id: str
    event_type: str   # BehaviorEventType value
    timestamp: datetime
    session_id: str
    account_id: str
    device_id: str
    metadata: dict = field(default_factory=dict)


@dataclass
class SessionRecord:
    """Maps to SQL ``sessions`` table (core fields).

    The ``events`` list and ``network_id`` are generator-internal.
    SQL export uses: session_id, account_id, device_id, ip_risk_score,
    login_velocity, started_at, ended_at.
    """
    session_id: str
    account_id: str
    device_id: str
    network_id: str           # internal — not in SQL
    ip_risk_score: float
    login_velocity: int = 0
    started_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    ended_at: Optional[datetime] = None
    events: list[BehaviorEvent] = field(default_factory=list)


@dataclass
class TransactionRecord:
    """Maps to SQL ``transactions`` table.

    ``session_id`` is generator-internal (not in SQL) — links the
    transaction back to the session that produced it.
    """
    transaction_id: str
    account_id: str
    device_id: str
    payment_token_id: str
    shipping_address_id: Optional[str]
    merchant_id: str
    seller_id: Optional[str]
    amount: float
    currency: str = "USD"
    billing_country: Optional[str] = None
    shipping_country: Optional[str] = None
    ip_risk_score: float = 0.0
    network_type: str = "residential"
    timestamp: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    status: str = "approved"   # pending|approved|declined|held|reversed
    session_id: str = ""       # internal — not in SQL


# ---------------------------------------------------------------------------
# Dataclasses — labels and ground truth
# ---------------------------------------------------------------------------

@dataclass
class FraudLabel:
    """Maps to SQL ``labels`` table.

    Exported to sql/labels.csv matching the PostgreSQL schema exactly.
    """
    transaction_id: str
    fraud_label: bool
    label_source: str = "synthetic_seed"


@dataclass
class GroundTruth:
    """Auxiliary ground truth — NOT in SQL schema.

    Exported to auxiliary/ground_truth.csv with fraud pattern details
    that the SQL labels table doesn't carry.
    """
    transaction_id: str
    fraud_pattern: Optional[str] = None      # FraudPattern value or None
    fraud_severity: Optional[str] = None     # FraudSeverity value or None
    scenario_id: Optional[str] = None        # unique per fraud scenario instance


# ---------------------------------------------------------------------------
# Dataclasses — graph relationships
# ---------------------------------------------------------------------------

@dataclass
class EntityRelationship:
    """Edge in the entity graph. Exported to graph/relationships.csv.

    Matches Neo4j relationship model from Phase 1 constraints.
    """
    source_id: str
    source_type: str          # Neo4j node label
    relationship_type: str    # Neo4j relationship type
    target_id: str
    target_type: str
    first_seen: datetime
    last_seen: datetime
    event_count: int = 1


# ---------------------------------------------------------------------------
# GeneratedDataset — mutable container for all simulation state
# ---------------------------------------------------------------------------

@dataclass
class GeneratedDataset:
    """Accumulator for the entire generated dataset.

    Built incrementally by the pipeline:
    1. EntityGenerator populates entities + junction links
    2. BehaviorEngine adds sessions, events, transactions
    3. FraudEngine adds fraud entities, events, transactions
    4. RelationshipBuilder populates relationships
    5. LabelGenerator populates labels + ground_truth

    Lookup indices (_*_by_id dicts) are built via ``build_indices()``
    after entity generation and must be refreshed if entities are added.
    """
    config: GeneratorConfig

    # Entity tables
    customers: list[CustomerProfile] = field(default_factory=list)
    accounts: list[AccountRecord] = field(default_factory=list)
    devices: list[DeviceRecord] = field(default_factory=list)
    networks: list[NetworkProfile] = field(default_factory=list)
    payment_tokens: list[PaymentTokenRecord] = field(default_factory=list)
    addresses: list[AddressRecord] = field(default_factory=list)
    merchants: list[MerchantRecord] = field(default_factory=list)
    sellers: list[SellerRecord] = field(default_factory=list)
    products: list[ProductRecord] = field(default_factory=list)

    # Junction tables
    account_devices: list[AccountDeviceLink] = field(default_factory=list)
    account_payment_tokens: list[AccountPaymentTokenLink] = field(default_factory=list)
    account_addresses: list[AccountAddressLink] = field(default_factory=list)

    # Behavioral data
    sessions: list[SessionRecord] = field(default_factory=list)
    events: list[BehaviorEvent] = field(default_factory=list)
    transactions: list[TransactionRecord] = field(default_factory=list)

    # Labels and ground truth
    labels: list[FraudLabel] = field(default_factory=list)
    ground_truth: list[GroundTruth] = field(default_factory=list)

    # Graph
    relationships: list[EntityRelationship] = field(default_factory=list)

    # --- Lookup indices (built by build_indices, not serialized) ---
    _customer_by_id: dict[str, CustomerProfile] = field(
        default_factory=dict, repr=False
    )
    _account_by_id: dict[str, AccountRecord] = field(
        default_factory=dict, repr=False
    )
    _device_by_id: dict[str, DeviceRecord] = field(
        default_factory=dict, repr=False
    )
    _network_by_id: dict[str, NetworkProfile] = field(
        default_factory=dict, repr=False
    )
    _token_by_id: dict[str, PaymentTokenRecord] = field(
        default_factory=dict, repr=False
    )
    _address_by_id: dict[str, AddressRecord] = field(
        default_factory=dict, repr=False
    )
    _merchant_by_id: dict[str, MerchantRecord] = field(
        default_factory=dict, repr=False
    )
    _seller_by_id: dict[str, SellerRecord] = field(
        default_factory=dict, repr=False
    )
    _products_by_merchant: dict[str, list[ProductRecord]] = field(
        default_factory=dict, repr=False
    )
    _sellers_by_merchant: dict[str, list[SellerRecord]] = field(
        default_factory=dict, repr=False
    )
    _accounts_by_customer: dict[str, list[str]] = field(
        default_factory=dict, repr=False
    )
    _devices_by_account: dict[str, list[str]] = field(
        default_factory=dict, repr=False
    )
    _tokens_by_account: dict[str, list[str]] = field(
        default_factory=dict, repr=False
    )
    _addresses_by_account: dict[str, list[str]] = field(
        default_factory=dict, repr=False
    )

    def build_indices(self) -> None:
        """Build or rebuild all lookup indices from current entity lists."""
        self._customer_by_id = {c.customer_id: c for c in self.customers}
        self._account_by_id = {a.account_id: a for a in self.accounts}
        self._device_by_id = {d.device_id: d for d in self.devices}
        self._network_by_id = {n.network_id: n for n in self.networks}
        self._token_by_id = {t.token_id: t for t in self.payment_tokens}
        self._address_by_id = {a.address_id: a for a in self.addresses}
        self._merchant_by_id = {m.merchant_id: m for m in self.merchants}
        self._seller_by_id = {s.seller_id: s for s in self.sellers}

        self._products_by_merchant = {}
        for p in self.products:
            self._products_by_merchant.setdefault(p.merchant_id, []).append(p)

        self._sellers_by_merchant = {}
        for s in self.sellers:
            self._sellers_by_merchant.setdefault(s.merchant_id, []).append(s)

        self._accounts_by_customer = {}
        for a in self.accounts:
            self._accounts_by_customer.setdefault(a.customer_id, []).append(
                a.account_id
            )

        self._devices_by_account = {}
        for link in self.account_devices:
            self._devices_by_account.setdefault(link.account_id, []).append(
                link.device_id
            )

        self._tokens_by_account = {}
        for link in self.account_payment_tokens:
            self._tokens_by_account.setdefault(link.account_id, []).append(
                link.token_id
            )

        self._addresses_by_account = {}
        for link in self.account_addresses:
            self._addresses_by_account.setdefault(link.account_id, []).append(
                link.address_id
            )

    def get_customer_account(self, customer_id: str) -> Optional[AccountRecord]:
        """Return the primary account for a customer, or None."""
        account_ids = self._accounts_by_customer.get(customer_id, [])
        if account_ids:
            return self._account_by_id.get(account_ids[0])
        return None


# ---------------------------------------------------------------------------
# Entity Generator
# ---------------------------------------------------------------------------

class EntityGenerator:
    """Creates all entity types with realistic distributions.

    Usage::

        gen = EntityGenerator(config, rng)
        dataset = gen.generate_all()
    """

    def __init__(
        self,
        config: GeneratorConfig,
        rng: np.random.Generator,
        ids: IdCounter | None = None,
    ) -> None:
        self.config = config
        self.rng = rng
        self.ids = ids or IdCounter()

    # --- Safe selection helpers (avoid numpy string truncation) ---

    def _pick(
        self,
        values: list,
        p: list[float] | np.ndarray | None = None,
    ):
        """Pick one item from a Python list using index-based selection.

        Avoids numpy's fixed-width string dtype truncation that occurs
        when ``rng.choice`` is called directly on string/enum lists.
        """
        idx = int(self.rng.choice(len(values), p=p))
        return values[idx]

    def _pick_multi(
        self,
        values: list,
        size: int,
        replace: bool = False,
        p: list[float] | np.ndarray | None = None,
    ) -> list:
        """Pick multiple items from a Python list using index-based selection."""
        indices = self.rng.choice(len(values), size=size, replace=replace, p=p)
        return [values[int(i)] for i in indices]

    def generate_all(self) -> GeneratedDataset:
        """Generate all entities and return a partially-filled dataset.

        Sessions, events, and transactions are NOT generated here —
        those come from the BehaviorEngine and FraudEngine.
        """
        customers = self._generate_customers()
        accounts = self._generate_accounts(customers)
        devices, device_links = self._generate_devices(customers, accounts)
        networks = self._generate_networks()
        tokens, token_links = self._generate_payment_tokens(accounts)
        addresses, address_links = self._generate_addresses(customers, accounts)
        merchants = self._generate_merchants()
        sellers = self._generate_sellers(merchants)
        products = self._generate_products(merchants)

        dataset = GeneratedDataset(
            config=self.config,
            customers=customers,
            accounts=accounts,
            devices=devices,
            networks=networks,
            payment_tokens=tokens,
            addresses=addresses,
            merchants=merchants,
            sellers=sellers,
            products=products,
            account_devices=device_links,
            account_payment_tokens=token_links,
            account_addresses=address_links,
        )
        dataset.build_indices()
        return dataset

    # ----- Customers -----

    def _generate_customers(self) -> list[CustomerProfile]:
        """Generate customer profiles with segment-based behavioral baselines."""
        segments = list(SEGMENT_WEIGHTS.keys())
        seg_weights = np.array(list(SEGMENT_WEIGHTS.values()))
        seg_weights = seg_weights / seg_weights.sum()
        countries = list(COUNTRY_WEIGHTS.keys())
        cty_weights = np.array(list(COUNTRY_WEIGHTS.values()))
        cty_weights = cty_weights / cty_weights.sum()

        sim_start = datetime.fromisoformat(self.config.start_date).replace(
            tzinfo=timezone.utc
        )

        customers: list[CustomerProfile] = []
        for _ in range(self.config.n_customers):
            seg_idx = int(self.rng.choice(len(segments), p=seg_weights))
            segment = segments[seg_idx]
            cty_idx = int(self.rng.choice(len(countries), p=cty_weights))
            country = countries[cty_idx]
            profile = SEGMENT_PROFILES[segment]

            # Registration: mostly before simulation start
            reg_offset = self.rng.exponential(scale=180)
            created_at = sim_start - timedelta(days=float(reg_offset))

            # Behavioral baseline with per-customer jitter
            jitter = 1.0 + self.rng.normal(0, 0.15)
            amt_mean = max(5.0, profile["amount_mean"] * jitter)
            amt_std = max(2.0, profile["amount_std"] * abs(jitter))

            txn_lo, txn_hi = profile["txn_per_week"]
            txn_freq = max(0.02, self.rng.uniform(txn_lo, txn_hi) / 7.0)

            sess_lo, sess_hi = profile["sessions_per_week"]
            sess_freq = max(0.05, self.rng.uniform(sess_lo, sess_hi) / 7.0)

            dur_lo, dur_hi = profile["session_duration_mins"]
            sess_dur = max(2.0, self.rng.uniform(dur_lo, dur_hi))

            # 2-4 preferred categories
            n_cats = int(self.rng.integers(2, 5))
            cats = list(MERCHANT_CATEGORIES.keys())
            cat_w = np.array(list(MERCHANT_CATEGORIES.values()))
            cat_w = cat_w / cat_w.sum()
            preferred = list(
                self._pick_multi(cats, size=min(n_cats, len(cats)), replace=False, p=cat_w)
            )

            customers.append(CustomerProfile(
                customer_id=self.ids.next_id("CUST"),
                segment=segment,
                country=country,
                created_at=created_at,
                avg_transaction_amount=round(amt_mean, 2),
                amount_std=round(amt_std, 2),
                transaction_frequency=round(txn_freq, 4),
                session_frequency=round(sess_freq, 4),
                typical_session_duration_mins=round(sess_dur, 1),
                active_hours=profile["active_hours"],
                preferred_categories=preferred,
                mobile_ratio=profile["mobile_ratio"],
            ))

        return customers

    # ----- Accounts -----

    def _generate_accounts(
        self, customers: list[CustomerProfile]
    ) -> list[AccountRecord]:
        """Generate one account per customer.

        Multi-account scenarios are handled by FraudEngine (e.g., promo abuse).
        """
        accounts: list[AccountRecord] = []
        for customer in customers:
            accounts.append(AccountRecord(
                account_id=self.ids.next_id("ACC"),
                customer_id=customer.customer_id,
                created_at=customer.created_at + timedelta(
                    minutes=int(self.rng.integers(0, 60))
                ),
                status="active",
                mfa_enabled=bool(self.rng.random() < 0.35),
            ))
        return accounts

    # ----- Devices -----

    def _generate_devices(
        self,
        customers: list[CustomerProfile],
        accounts: list[AccountRecord],
    ) -> tuple[list[DeviceRecord], list[AccountDeviceLink]]:
        """Generate 1-3 devices per account with OS distribution."""
        devices: list[DeviceRecord] = []
        links: list[AccountDeviceLink] = []
        desktop_os = list(OS_DESKTOP.keys())
        desktop_w = list(OS_DESKTOP.values())
        mobile_os = list(OS_MOBILE.keys())
        mobile_w = list(OS_MOBILE.values())

        account_primary_devices: dict[str, list[str]] = {}

        for customer, account in zip(customers, accounts):
            n_devices = int(self.rng.integers(1, 4))
            acc_devs: list[str] = []

            for j in range(n_devices):
                is_mobile = self.rng.random() < customer.mobile_ratio
                if is_mobile:
                    os_name = self._pick(mobile_os, p=mobile_w)
                else:
                    os_name = self._pick(desktop_os, p=desktop_w)

                fp = hashlib.sha256(
                    f"{account.account_id}-{j}-{self.rng.integers(0, 10**6)}".encode()
                ).hexdigest()[:16]

                dev = DeviceRecord(
                    device_id=self.ids.next_id("DEV"),
                    device_fingerprint_hash=fp,
                    os=os_name,
                    is_emulator_flag=False,
                    first_seen_at=account.created_at + timedelta(
                        minutes=int(self.rng.integers(0, 60))
                    ),
                )
                devices.append(dev)
                acc_devs.append(dev.device_id)

                links.append(AccountDeviceLink(
                    account_id=account.account_id,
                    device_id=dev.device_id,
                    first_used_at=dev.first_seen_at,
                    last_used_at=dev.first_seen_at,
                ))

            account_primary_devices[account.account_id] = acc_devs

        # Legitimate shared devices (household)
        self._create_shared_devices(
            customers, accounts, devices, links, account_primary_devices
        )

        return devices, links

    def _create_shared_devices(
        self,
        customers: list[CustomerProfile],
        accounts: list[AccountRecord],
        devices: list[DeviceRecord],
        links: list[AccountDeviceLink],
        account_devices: dict[str, list[str]],
    ) -> None:
        """Cross-link devices between same-country accounts (household)."""
        n_shared = max(1, int(len(customers) * LEGITIMATE_DEVICE_SHARE_RATE))

        # Group by country
        by_country: dict[str, list[int]] = {}
        for i, c in enumerate(customers):
            by_country.setdefault(c.country, []).append(i)

        shared_count = 0
        for country, indices in by_country.items():
            if len(indices) < 2 or shared_count >= n_shared:
                break
            n_pairs = min(
                (n_shared - shared_count),
                len(indices) // 4,
            )
            if n_pairs < 1:
                continue
            chosen = self.rng.choice(indices, size=min(n_pairs * 2, len(indices)), replace=False)
            for k in range(0, len(chosen) - 1, 2):
                acc_b = accounts[chosen[k + 1]]
                acc_a = accounts[chosen[k]]
                b_devs = account_devices.get(acc_b.account_id, [])
                if b_devs:
                    shared_dev = self._pick(b_devs)
                    links.append(AccountDeviceLink(
                        account_id=acc_a.account_id,
                        device_id=shared_dev,
                        first_used_at=acc_a.created_at + timedelta(
                            days=int(self.rng.integers(0, 30))
                        ),
                        last_used_at=acc_a.created_at + timedelta(
                            days=int(self.rng.integers(30, 90))
                        ),
                    ))
                    shared_count += 1
                if shared_count >= n_shared:
                    break

    # ----- Networks -----

    def _generate_networks(self) -> list[NetworkProfile]:
        """Generate a pool of network profiles for session assignment.

        Network type values match SQL CHECK constraint on transactions.network_type.
        """
        n_networks = max(100, self.config.n_customers // 20)
        net_types = ["residential", "mobile", "vpn", "datacenter", "unknown"]
        net_weights = [0.50, 0.30, 0.08, 0.05, 0.07]
        countries = list(COUNTRY_WEIGHTS.keys())
        cty_w = list(COUNTRY_WEIGHTS.values())

        networks: list[NetworkProfile] = []
        for _ in range(n_networks):
            net_type = self._pick(net_types, p=net_weights)
            country = self._pick(countries, p=cty_w)

            # Risk score shaped by network type
            if net_type == "residential":
                risk = float(self.rng.beta(2, 20))
            elif net_type == "mobile":
                risk = float(self.rng.beta(2, 15))
            elif net_type == "vpn":
                risk = float(self.rng.beta(3, 5))
            elif net_type == "datacenter":
                risk = float(self.rng.beta(5, 3))
            else:
                risk = float(self.rng.beta(2, 8))

            networks.append(NetworkProfile(
                network_id=self.ids.next_id("NET"),
                network_type=net_type,
                country=country,
                asn_category=f"ASN-{self.rng.integers(1000, 9999)}",
                base_ip_risk_score=round(float(np.clip(risk, 0.0, 1.0)), 4),
                is_anonymous=(net_type in ("vpn", "datacenter")),
            ))

        return networks

    # ----- Payment Tokens -----

    def _generate_payment_tokens(
        self, accounts: list[AccountRecord]
    ) -> tuple[list[PaymentTokenRecord], list[AccountPaymentTokenLink]]:
        """Generate 1-4 payment tokens per account."""
        tokens: list[PaymentTokenRecord] = []
        links: list[AccountPaymentTokenLink] = []
        pay_types = list(PAYMENT_TYPE_WEIGHTS.keys())
        pay_w = list(PAYMENT_TYPE_WEIGHTS.values())

        for account in accounts:
            n_tokens = int(self.rng.integers(1, 5))
            for _ in range(n_tokens):
                token = PaymentTokenRecord(
                    token_id=self.ids.next_id("PAY"),
                    token_type=self._pick(pay_types, p=pay_w),
                    created_at=account.created_at + timedelta(
                        minutes=int(self.rng.integers(0, 120))
                    ),
                )
                tokens.append(token)
                links.append(AccountPaymentTokenLink(
                    account_id=account.account_id,
                    token_id=token.token_id,
                    first_used_at=token.created_at,
                ))

        return tokens, links

    # ----- Addresses -----

    def _generate_addresses(
        self,
        customers: list[CustomerProfile],
        accounts: list[AccountRecord],
    ) -> tuple[list[AddressRecord], list[AccountAddressLink]]:
        """Generate 1-2 addresses per account with some legitimate sharing."""
        addresses: list[AddressRecord] = []
        links: list[AccountAddressLink] = []
        account_addrs: dict[str, list[str]] = {}

        for customer, account in zip(customers, accounts):
            n_addrs = int(self.rng.integers(1, 3))
            acc_a: list[str] = []

            for j in range(n_addrs):
                region = hashlib.sha256(
                    f"region-{customer.country}-{self.rng.integers(0, 10000)}".encode()
                ).hexdigest()[:12]

                addr = AddressRecord(
                    address_id=self.ids.next_id("ADDR"),
                    country=customer.country,
                    region_hash=region,
                    is_freight_forwarder_flag=bool(self.rng.random() < 0.02),
                )
                addresses.append(addr)
                acc_a.append(addr.address_id)

                addr_type = "both" if j == 0 else self._pick(
                    ["billing", "shipping"]
                )
                links.append(AccountAddressLink(
                    account_id=account.account_id,
                    address_id=addr.address_id,
                    address_type=addr_type,
                ))

            account_addrs[account.account_id] = acc_a

        # Legitimate address sharing (household / roommates)
        n_shared = max(1, int(len(customers) * LEGITIMATE_ADDRESS_SHARE_RATE))
        by_country: dict[str, list[int]] = {}
        for i, c in enumerate(customers):
            by_country.setdefault(c.country, []).append(i)

        shared_count = 0
        for country, indices in by_country.items():
            if len(indices) < 2 or shared_count >= n_shared:
                break
            n_pairs = min(n_shared - shared_count, len(indices) // 4)
            if n_pairs < 1:
                continue
            chosen = self.rng.choice(
                indices, size=min(n_pairs * 2, len(indices)), replace=False
            )
            for k in range(0, len(chosen) - 1, 2):
                acc_b = accounts[chosen[k + 1]]
                acc_a = accounts[chosen[k]]
                b_addrs = account_addrs.get(acc_b.account_id, [])
                if b_addrs:
                    shared_addr = self._pick(b_addrs)
                    links.append(AccountAddressLink(
                        account_id=acc_a.account_id,
                        address_id=shared_addr,
                        address_type="shipping",
                    ))
                    shared_count += 1
                if shared_count >= n_shared:
                    break

        return addresses, links

    # ----- Merchants -----

    def _generate_merchants(self) -> list[MerchantRecord]:
        """Generate merchants with category and risk-tier distributions."""
        cats = list(MERCHANT_CATEGORIES.keys())
        cat_w = np.array(list(MERCHANT_CATEGORIES.values()))
        cat_w = cat_w / cat_w.sum()
        tiers = list(MERCHANT_RISK_TIER_WEIGHTS.keys())
        tier_w = list(MERCHANT_RISK_TIER_WEIGHTS.values())

        merchants: list[MerchantRecord] = []
        for _ in range(self.config.n_merchants):
            merchants.append(MerchantRecord(
                merchant_id=self.ids.next_id("MER"),
                category=self._pick(cats, p=cat_w),
                risk_tier=self._pick(tiers, p=tier_w),
            ))
        return merchants

    # ----- Sellers -----

    def _generate_sellers(
        self, merchants: list[MerchantRecord]
    ) -> list[SellerRecord]:
        """Generate 1-5 sellers per merchant."""
        sellers: list[SellerRecord] = []
        sim_start = datetime.fromisoformat(self.config.start_date).replace(
            tzinfo=timezone.utc
        )
        for merchant in merchants:
            n_sellers = int(self.rng.integers(1, 6))
            for _ in range(n_sellers):
                sellers.append(SellerRecord(
                    seller_id=self.ids.next_id("SEL"),
                    merchant_id=merchant.merchant_id,
                    created_at=sim_start - timedelta(
                        days=int(self.rng.integers(30, 365))
                    ),
                ))
        return sellers

    # ----- Products -----

    def _generate_products(
        self, merchants: list[MerchantRecord]
    ) -> list[ProductRecord]:
        """Generate products per merchant with category-based pricing."""
        products: list[ProductRecord] = []
        lo, hi = self.config.n_products_per_merchant

        for merchant in merchants:
            n_products = int(self.rng.integers(lo, hi + 1))
            price_range = CATEGORY_PRICE_RANGES.get(
                merchant.category, (5.0, 500.0, 30.0)
            )
            p_min, p_max, p_median = price_range

            for _ in range(n_products):
                # Log-normal centered near median
                log_med = np.log(p_median)
                price = float(np.clip(
                    self.rng.lognormal(mean=log_med, sigma=0.6),
                    p_min,
                    p_max,
                ))
                products.append(ProductRecord(
                    product_id=self.ids.next_id("PROD"),
                    merchant_id=merchant.merchant_id,
                    category=merchant.category,
                    base_price=round(price, 2),
                    price_variance=round(self.rng.uniform(0.02, 0.15), 3),
                ))

        return products
