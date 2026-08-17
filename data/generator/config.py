"""Configuration for the synthetic data generator.

Defines generator parameters, fraud-pattern classes, customer segments,
and behavioral profile templates for Phase 2 simulation.

Phase 1 contracts preserved:
- FraudPattern enum: 10 values, unchanged
- GeneratorConfig: original 5 fields unchanged, new fields added with defaults
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


# ---------------------------------------------------------------------------
# Fraud patterns (Phase 1 — DO NOT MODIFY)
# ---------------------------------------------------------------------------

class FraudPattern(str, Enum):
    """Ten fraud-pattern classes for synthetic data generation.

    Each pattern models a distinct adversary tactic. The generator
    produces labeled transactions matching these patterns so that
    detection models can be trained and evaluated per-pattern.
    """

    # Card-not-present fraud with stolen credentials
    STOLEN_CARD = "stolen_card"

    # Account takeover via credential stuffing or session hijack
    ACCOUNT_TAKEOVER = "account_takeover"

    # Synthetic identity built from mixed real/fake PII
    SYNTHETIC_IDENTITY = "synthetic_identity"

    # Coordinated ring sharing devices/addresses/tokens
    FRAUD_RING = "fraud_ring"

    # Rapid burst of transactions before card is blocked
    VELOCITY_BURST = "velocity_burst"

    # Exploiting promotional offers with fake accounts
    PROMO_ABUSE = "promo_abuse"

    # Legitimate purchase followed by false chargeback claim
    FRIENDLY_FRAUD = "friendly_fraud"

    # Device emulator or fingerprint spoofing
    DEVICE_SPOOFING = "device_spoofing"

    # Billing/shipping country mismatch with high-risk corridor
    GEO_MISMATCH = "geo_mismatch"

    # Reseller/mule network laundering through marketplace sellers
    RESELLER_MULE = "reseller_mule"


# ---------------------------------------------------------------------------
# Phase 2 enums
# ---------------------------------------------------------------------------

class CustomerSegment(str, Enum):
    """Customer behavioral segments for realistic profile generation."""
    CASUAL = "casual"
    REGULAR = "regular"
    FREQUENT = "frequent"
    HIGH_VALUE = "high_value"
    MOBILE_HEAVY = "mobile_heavy"
    TRAVELING = "traveling"


class FraudSeverity(str, Enum):
    """Severity classification for ground-truth fraud labels."""
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"


class BehaviorEventType(str, Enum):
    """Internal behavioral event types for session simulation.

    Extends the Phase 1 EventType (transaction, login, device_change,
    payment_method_change) with finer-grained browsing/shopping events
    needed for realistic temporal simulation.
    """
    LOGIN = "login"
    SEARCH = "search"
    PRODUCT_VIEW = "product_view"
    ADD_TO_CART = "add_to_cart"
    REMOVE_FROM_CART = "remove_from_cart"
    CHECKOUT_STARTED = "checkout_started"
    PAYMENT_ATTEMPT = "payment_attempt"
    TRANSACTION = "transaction"
    ACCOUNT_UPDATE = "account_update"
    PASSWORD_CHANGE = "password_change"
    DEVICE_CHANGE = "device_change"
    PAYMENT_METHOD_CHANGE = "payment_method_change"
    LOGOUT = "logout"


# ---------------------------------------------------------------------------
# Segment behavioral profile templates
# ---------------------------------------------------------------------------

SEGMENT_PROFILES: dict[CustomerSegment, dict] = {
    CustomerSegment.CASUAL: {
        "amount_mean": 35.0,
        "amount_std": 20.0,
        "txn_per_week": (0.5, 1.5),
        "sessions_per_week": (1.0, 3.0),
        "session_duration_mins": (5.0, 20.0),
        "active_hours": (9, 22),
        "mobile_ratio": 0.3,
    },
    CustomerSegment.REGULAR: {
        "amount_mean": 55.0,
        "amount_std": 30.0,
        "txn_per_week": (2.0, 4.0),
        "sessions_per_week": (3.0, 6.0),
        "session_duration_mins": (8.0, 30.0),
        "active_hours": (8, 23),
        "mobile_ratio": 0.4,
    },
    CustomerSegment.FREQUENT: {
        "amount_mean": 42.0,
        "amount_std": 25.0,
        "txn_per_week": (5.0, 12.0),
        "sessions_per_week": (7.0, 15.0),
        "session_duration_mins": (5.0, 25.0),
        "active_hours": (7, 24),
        "mobile_ratio": 0.5,
    },
    CustomerSegment.HIGH_VALUE: {
        "amount_mean": 280.0,
        "amount_std": 150.0,
        "txn_per_week": (2.0, 5.0),
        "sessions_per_week": (3.0, 7.0),
        "session_duration_mins": (10.0, 40.0),
        "active_hours": (9, 22),
        "mobile_ratio": 0.35,
    },
    CustomerSegment.MOBILE_HEAVY: {
        "amount_mean": 38.0,
        "amount_std": 22.0,
        "txn_per_week": (3.0, 8.0),
        "sessions_per_week": (5.0, 12.0),
        "session_duration_mins": (3.0, 15.0),
        "active_hours": (7, 24),
        "mobile_ratio": 0.85,
    },
    CustomerSegment.TRAVELING: {
        "amount_mean": 120.0,
        "amount_std": 80.0,
        "txn_per_week": (1.0, 4.0),
        "sessions_per_week": (2.0, 5.0),
        "session_duration_mins": (8.0, 30.0),
        "active_hours": (6, 24),
        "mobile_ratio": 0.6,
    },
}

# ---------------------------------------------------------------------------
# Merchant category price ranges: (min, max, median)
# ---------------------------------------------------------------------------

CATEGORY_PRICE_RANGES: dict[str, tuple[float, float, float]] = {
    "electronics": (15.0, 2000.0, 150.0),
    "clothing": (10.0, 500.0, 45.0),
    "grocery": (3.0, 200.0, 25.0),
    "home_garden": (8.0, 1000.0, 60.0),
    "health_beauty": (5.0, 300.0, 30.0),
    "sports": (10.0, 500.0, 55.0),
    "books_media": (5.0, 100.0, 15.0),
    "toys_games": (5.0, 200.0, 25.0),
    "jewelry_luxury": (20.0, 5000.0, 200.0),
    "digital_software": (1.0, 300.0, 20.0),
    "travel_tickets": (20.0, 3000.0, 150.0),
    "other": (5.0, 500.0, 30.0),
}


# ---------------------------------------------------------------------------
# Generator configuration
# ---------------------------------------------------------------------------

@dataclass
class GeneratorConfig:
    """Parameters controlling synthetic dataset generation.

    Attributes:
        n_customers: Total number of synthetic customers to generate.
        n_transactions: Target transaction count (approximate — actual
            count emerges from behavioral simulation, adjusted via
            activity scaling to reach this target).
        fraud_rate: Overall fraction of transactions that are fraudulent (0-1).
        random_seed: Fixed seed for reproducibility (NFR8).
        pattern_weights: Relative weight of each fraud pattern in the
            fraudulent subset. If empty, patterns are equally weighted.
        simulation_days: Number of days to simulate.
        n_merchants: Number of merchants to generate.
        n_products_per_merchant: (min, max) products per merchant.
        output_dir: Base directory for dataset output.
        dataset_name: Name for this dataset run.
        start_date: Simulation start date (ISO 8601 date string).
        train_ratio: Fraction of timeline for training set.
        validation_ratio: Fraction of timeline for validation set.
        test_ratio: Fraction of timeline for test set.
        drift_test_ratio: Fraction of timeline for drift test set.
    """

    # --- Existing Phase 1 fields (preserved exactly) ---
    n_customers: int = 10_000
    n_transactions: int = 100_000
    fraud_rate: float = 0.05
    random_seed: int = 42
    pattern_weights: dict[FraudPattern, float] = field(default_factory=dict)

    # --- Phase 2 extensions ---
    simulation_days: int = 90
    n_merchants: int = 50
    n_products_per_merchant: tuple[int, int] = (5, 20)
    output_dir: str = "data/datasets"
    dataset_name: str = "default"
    start_date: str = "2025-01-01"

    # Chronological split ratios (must sum to ~1.0)
    train_ratio: float = 0.60
    validation_ratio: float = 0.15
    test_ratio: float = 0.15
    drift_test_ratio: float = 0.10

    def __post_init__(self) -> None:
        if not 0 < self.fraud_rate < 1:
            raise ValueError(f"fraud_rate must be in (0, 1), got {self.fraud_rate}")
        # Default: equal weight per pattern
        if not self.pattern_weights:
            n_patterns = len(FraudPattern)
            self.pattern_weights = {
                p: 1.0 / n_patterns for p in FraudPattern
            }
        # Validate split ratios
        total = (
            self.train_ratio + self.validation_ratio
            + self.test_ratio + self.drift_test_ratio
        )
        if abs(total - 1.0) > 0.01:
            raise ValueError(
                f"Split ratios must sum to 1.0 (±0.01), got {total:.3f}"
            )
        # Validate product range
        lo, hi = self.n_products_per_merchant
        if lo < 1 or hi < lo:
            raise ValueError(
                f"n_products_per_merchant must be (min>=1, max>=min), got ({lo}, {hi})"
            )
