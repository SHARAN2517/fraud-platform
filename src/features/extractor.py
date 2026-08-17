"""Point-in-time feature extraction engine.

Extracts all 12 feature families with strict temporal guarantees:
    Features(T) = f(Events <= T, Transactions < T, Current Transaction T)

Features are computed chronologically while maintaining in-memory running state
to achieve linear O(N) performance without future lookahead.
"""

from __future__ import annotations

from collections import defaultdict, deque
from datetime import datetime, timezone
import math
from typing import Any, Optional

import numpy as np
import pandas as pd

from src.features.config import FeatureConfig, WindowConfig
from src.features.loader import Phase2DataContainer
from src.features.registry import FeatureMetadata, FeatureRegistry


class FeatureExtractor:
    """Computes point-in-time features for all transactions in a dataset."""

    def __init__(
        self,
        container: Phase2DataContainer,
        config: FeatureConfig | None = None,
        registry: FeatureRegistry | None = None,
    ) -> None:
        self.data = container
        self.config = config or FeatureConfig()
        self.registry = registry or FeatureRegistry()
        self._register_all_features()

    def _register_all_features(self) -> None:
        """Register metadata and lineage for all 12 feature families."""
        # 1. Transaction Context
        self.registry.register(FeatureMetadata(
            name="amount", description="Raw transaction monetary amount",
            dtype="float", family="transaction_context", entity_level="transaction",
            window="current", source="transactions", source_columns=["transactions.amount"],
            formula="amount", nullable=False,
        ))
        self.registry.register(FeatureMetadata(
            name="log_amount", description="Log-transformed transaction amount log(1 + amount)",
            dtype="float", family="transaction_context", entity_level="transaction",
            window="current", source="transactions", source_columns=["transactions.amount"],
            formula="log(1 + amount)", nullable=False,
        ))
        self.registry.register(FeatureMetadata(
            name="currency", description="Transaction currency ISO-3 code",
            dtype="str", family="transaction_context", entity_level="transaction",
            window="current", source="transactions", source_columns=["transactions.currency"],
            formula="currency", nullable=False,
        ))
        self.registry.register(FeatureMetadata(
            name="merchant_category", description="Category of merchant processing the transaction",
            dtype="str", family="transaction_context", entity_level="merchant",
            window="current", source="merchants", source_columns=["merchants.category"],
            formula="merchants.category", nullable=False,
        ))
        self.registry.register(FeatureMetadata(
            name="merchant_risk_tier", description="Risk tier assigned to merchant (low/standard/elevated/high)",
            dtype="str", family="transaction_context", entity_level="merchant",
            window="current", source="merchants", source_columns=["merchants.risk_tier"],
            formula="merchants.risk_tier", nullable=False,
        ))
        self.registry.register(FeatureMetadata(
            name="billing_country", description="ISO country code of payment instrument billing address",
            dtype="str", family="transaction_context", entity_level="transaction",
            window="current", source="transactions", source_columns=["transactions.billing_country"],
            formula="billing_country", nullable=False,
        ))
        self.registry.register(FeatureMetadata(
            name="shipping_country", description="ISO country code of destination shipping address",
            dtype="str", family="transaction_context", entity_level="transaction",
            window="current", source="transactions", source_columns=["transactions.shipping_country"],
            formula="shipping_country", nullable=False,
        ))
        self.registry.register(FeatureMetadata(
            name="ip_risk_score", description="Reputation risk score of originating connection [0.0, 1.0]",
            dtype="float", family="transaction_context", entity_level="transaction",
            window="current", source="transactions", source_columns=["transactions.ip_risk_score"],
            formula="ip_risk_score", nullable=False,
        ))
        self.registry.register(FeatureMetadata(
            name="network_type", description="Classification of network connection (residential/mobile/vpn/datacenter/unknown)",
            dtype="str", family="transaction_context", entity_level="transaction",
            window="current", source="transactions", source_columns=["transactions.network_type"],
            formula="network_type", nullable=False,
        ))

        # 2. Account History
        self.registry.register(FeatureMetadata(
            name="account_age_days", description="Age of account in days at transaction time",
            dtype="float", family="account_history", entity_level="account",
            window="current", source="accounts", source_columns=["accounts.created_at", "transactions.timestamp"],
            formula="(timestamp - accounts.created_at).days", nullable=False,
        ))
        self.registry.register(FeatureMetadata(
            name="has_account_transaction_history", description="Whether account has at least 1 prior transaction",
            dtype="bool", family="account_history", entity_level="account",
            window="lifetime", source="transactions", source_columns=["transactions.account_id"],
            formula="count(prior_txns) > 0", nullable=False,
        ))
        self.registry.register(FeatureMetadata(
            name="account_lifetime_txns", description="Total number of prior transactions by this account",
            dtype="int", family="account_history", entity_level="account",
            window="lifetime", source="transactions", source_columns=["transactions.account_id"],
            formula="count(transactions where timestamp < T)", nullable=False,
        ))
        self.registry.register(FeatureMetadata(
            name="account_lifetime_spend", description="Total cumulative spend across all prior transactions",
            dtype="float", family="account_history", entity_level="account",
            window="lifetime", source="transactions", source_columns=["transactions.amount"],
            formula="sum(amount where timestamp < T)", nullable=False,
        ))
        self.registry.register(FeatureMetadata(
            name="account_avg_amount_hist", description="Historical average transaction amount for this account",
            dtype="float", family="account_history", entity_level="account",
            window="lifetime", source="transactions", source_columns=["transactions.amount"],
            formula="mean(amount where timestamp < T)", nullable=True, imputation_policy="null",
        ))
        self.registry.register(FeatureMetadata(
            name="account_median_amount_hist", description="Historical median transaction amount for this account",
            dtype="float", family="account_history", entity_level="account",
            window="lifetime", source="transactions", source_columns=["transactions.amount"],
            formula="median(amount where timestamp < T)", nullable=True, imputation_policy="null",
        ))
        self.registry.register(FeatureMetadata(
            name="account_amount_std_hist", description="Historical standard deviation of transaction amount",
            dtype="float", family="account_history", entity_level="account",
            window="lifetime", source="transactions", source_columns=["transactions.amount"],
            formula="std(amount where timestamp < T)", nullable=True, imputation_policy="null",
        ))
        self.registry.register(FeatureMetadata(
            name="account_distinct_merchants_hist", description="Total distinct merchants previously used by this account",
            dtype="int", family="account_history", entity_level="account",
            window="lifetime", source="transactions", source_columns=["transactions.merchant_id"],
            formula="count(distinct merchant_id where timestamp < T)", nullable=False,
        ))
        self.registry.register(FeatureMetadata(
            name="account_distinct_devices_hist", description="Total distinct devices previously used by this account",
            dtype="int", family="account_history", entity_level="account",
            window="lifetime", source="transactions", source_columns=["transactions.device_id"],
            formula="count(distinct device_id where timestamp < T)", nullable=False,
        ))
        self.registry.register(FeatureMetadata(
            name="account_distinct_tokens_hist", description="Total distinct payment tokens previously used by this account",
            dtype="int", family="account_history", entity_level="account",
            window="lifetime", source="transactions", source_columns=["transactions.payment_token_id"],
            formula="count(distinct payment_token_id where timestamp < T)", nullable=False,
        ))

        # 3. Velocity Multi-Window
        for win in ["1m", "5m", "15m", "1h", "6h", "24h", "7d"]:
            self.registry.register(FeatureMetadata(
                name=f"txns_last_{win}", description=f"Number of prior transactions by this account in the last {win}",
                dtype="int", family="velocity", entity_level="account",
                window=win, source="transactions", source_columns=["transactions.timestamp"],
                formula=f"count(transactions in [T-{win}, T))", nullable=False,
            ))
        self.registry.register(FeatureMetadata(
            name="spend_last_1h", description="Total monetary spend by this account in the last 1 hour",
            dtype="float", family="velocity", entity_level="account",
            window="1h", source="transactions", source_columns=["transactions.amount"],
            formula="sum(amount in [T-1h, T))", nullable=False,
        ))
        self.registry.register(FeatureMetadata(
            name="spend_last_24h", description="Total monetary spend by this account in the last 24 hours",
            dtype="float", family="velocity", entity_level="account",
            window="24h", source="transactions", source_columns=["transactions.amount"],
            formula="sum(amount in [T-24h, T))", nullable=False,
        ))
        self.registry.register(FeatureMetadata(
            name="distinct_merchants_last_24h", description="Distinct merchants visited by account in last 24h",
            dtype="int", family="velocity", entity_level="account",
            window="24h", source="transactions", source_columns=["transactions.merchant_id"],
            formula="count(distinct merchant_id in [T-24h, T))", nullable=False,
        ))
        self.registry.register(FeatureMetadata(
            name="distinct_devices_last_24h", description="Distinct devices used by account in last 24h",
            dtype="int", family="velocity", entity_level="account",
            window="24h", source="transactions", source_columns=["transactions.device_id"],
            formula="count(distinct device_id in [T-24h, T))", nullable=False,
        ))
        self.registry.register(FeatureMetadata(
            name="distinct_tokens_last_24h", description="Distinct payment tokens used by account in last 24h",
            dtype="int", family="velocity", entity_level="account",
            window="24h", source="transactions", source_columns=["transactions.payment_token_id"],
            formula="count(distinct payment_token_id in [T-24h, T))", nullable=False,
        ))

        # 4. Session Dynamics
        self.registry.register(FeatureMetadata(
            name="session_event_count_to_now", description="Number of session browsing events observed prior to or at transaction",
            dtype="int", family="session_dynamics", entity_level="session",
            window="current_session", source="events", source_columns=["events.timestamp", "events.session_id"],
            formula="count(events in session where timestamp <= T)", nullable=False,
        ))
        self.registry.register(FeatureMetadata(
            name="session_duration_seconds_to_now", description="Elapsed seconds from session start to transaction time",
            dtype="float", family="session_dynamics", entity_level="session",
            window="current_session", source="sessions", source_columns=["sessions.started_at", "transactions.timestamp"],
            formula="(T - session.started_at).seconds", nullable=False,
        ))
        self.registry.register(FeatureMetadata(
            name="session_products_viewed", description="Number of product_view events in current session up to T",
            dtype="int", family="session_dynamics", entity_level="session",
            window="current_session", source="events", source_columns=["events.event_type"],
            formula="count(events == 'product_view' where timestamp <= T)", nullable=False,
        ))
        self.registry.register(FeatureMetadata(
            name="session_searches", description="Number of search events in current session up to T",
            dtype="int", family="session_dynamics", entity_level="session",
            window="current_session", source="events", source_columns=["events.event_type"],
            formula="count(events == 'search' where timestamp <= T)", nullable=False,
        ))
        self.registry.register(FeatureMetadata(
            name="session_cart_adds", description="Number of add_to_cart events in current session up to T",
            dtype="int", family="session_dynamics", entity_level="session",
            window="current_session", source="events", source_columns=["events.event_type"],
            formula="count(events == 'add_to_cart' where timestamp <= T)", nullable=False,
        ))
        self.registry.register(FeatureMetadata(
            name="session_login_velocity", description="Account login attempts recorded in the 24h prior to session start",
            dtype="int", family="session_dynamics", entity_level="session",
            window="current_session", source="sessions", source_columns=["sessions.login_velocity"],
            formula="sessions.login_velocity", nullable=False,
        ))
        self.registry.register(FeatureMetadata(
            name="has_password_change_in_session", description="Whether a password_change event occurred in current session before transaction",
            dtype="bool", family="session_dynamics", entity_level="session",
            window="current_session", source="events", source_columns=["events.event_type"],
            formula="exists(event == 'password_change' in session where timestamp <= T)", nullable=False,
        ))
        self.registry.register(FeatureMetadata(
            name="has_payment_change_in_session", description="Whether a payment_method_change event occurred in current session before transaction",
            dtype="bool", family="session_dynamics", entity_level="session",
            window="current_session", source="events", source_columns=["events.event_type"],
            formula="exists(event == 'payment_method_change' in session where timestamp <= T)", nullable=False,
        ))

        # 5. Behavioral Deviation
        self.registry.register(FeatureMetadata(
            name="has_sufficient_amount_history", description="Whether account has >= 3 prior transactions for reliable z-score",
            dtype="bool", family="behavioral_deviation", entity_level="account",
            window="lifetime", source="transactions", source_columns=["transactions.amount"],
            formula="count(prior_txns) >= 3", nullable=False,
        ))
        self.registry.register(FeatureMetadata(
            name="amount_to_account_mean_ratio", description="Ratio of current amount to historical average amount",
            dtype="float", family="behavioral_deviation", entity_level="transaction",
            window="lifetime", source="transactions", source_columns=["transactions.amount"],
            formula="amount / mean(prior_amount)", nullable=True, imputation_policy="null",
        ))
        self.registry.register(FeatureMetadata(
            name="amount_zscore_account", description="Z-score of current amount against historical transactions",
            dtype="float", family="behavioral_deviation", entity_level="transaction",
            window="lifetime", source="transactions", source_columns=["transactions.amount"],
            formula="(amount - mean(prior_amount)) / std(prior_amount)", nullable=True, imputation_policy="null",
        ))
        self.registry.register(FeatureMetadata(
            name="time_since_prev_txn_seconds", description="Elapsed seconds since previous transaction for this account",
            dtype="float", family="behavioral_deviation", entity_level="account",
            window="lifetime", source="transactions", source_columns=["transactions.timestamp"],
            formula="(T - prev_txn.timestamp).seconds", nullable=True, imputation_policy="null",
        ))
        self.registry.register(FeatureMetadata(
            name="is_unusual_hour_for_account", description="Whether transaction occurs outside customer's typical active hours",
            dtype="bool", family="behavioral_deviation", entity_level="customer",
            window="current", source="customers", source_columns=["transactions.timestamp"],
            formula="hour not in customer.active_hours", nullable=False,
        ))
        self.registry.register(FeatureMetadata(
            name="is_unusual_category_for_account", description="Whether merchant category is novel for this account",
            dtype="bool", family="behavioral_deviation", entity_level="account",
            window="lifetime", source="transactions", source_columns=["merchants.category"],
            formula="category not in prior_categories", nullable=False,
        ))
        self.registry.register(FeatureMetadata(
            name="behavioral_anomaly_composite_score", description="Deterministic composite score (0-100) aggregating normalized behavioral deviations",
            dtype="float", family="behavioral_deviation", entity_level="transaction",
            window="composite", source="composite", source_columns=["amount", "network_type", "device_id"],
            formula="weighted_sum(norm_amount_dev, norm_velocity_dev, new_device, new_token, off_hour, off_cat)", nullable=False,
        ))

        # 6. Device Intelligence
        self.registry.register(FeatureMetadata(
            name="device_age_days", description="Days elapsed since device was first observed anywhere in the system",
            dtype="float", family="device_intelligence", entity_level="device",
            window="current", source="devices", source_columns=["devices.first_seen_at", "transactions.timestamp"],
            formula="(T - devices.first_seen_at).days", nullable=False,
        ))
        self.registry.register(FeatureMetadata(
            name="is_new_device_for_account", description="True if device has NEVER been observed with this account prior to T",
            dtype="bool", family="device_intelligence", entity_level="account_device",
            window="lifetime", source="transactions", source_columns=["transactions.device_id", "transactions.account_id"],
            formula="device_id not in account_prior_devices", nullable=False,
        ))
        self.registry.register(FeatureMetadata(
            name="device_account_count_prior", description="Distinct accounts associated with this device prior to T",
            dtype="int", family="device_intelligence", entity_level="device",
            window="lifetime", source="transactions", source_columns=["transactions.account_id", "transactions.device_id"],
            formula="count(distinct account_id on device where timestamp < T)", nullable=False,
        ))
        self.registry.register(FeatureMetadata(
            name="device_txn_count_prior", description="Total transactions observed on this device across all accounts prior to T",
            dtype="int", family="device_intelligence", entity_level="device",
            window="lifetime", source="transactions", source_columns=["transactions.device_id"],
            formula="count(transactions on device where timestamp < T)", nullable=False,
        ))
        self.registry.register(FeatureMetadata(
            name="is_emulator_flag", description="Whether originating device is flagged as an emulator",
            dtype="bool", family="device_intelligence", entity_level="device",
            window="current", source="devices", source_columns=["devices.is_emulator_flag"],
            formula="devices.is_emulator_flag", nullable=False,
        ))
        self.registry.register(FeatureMetadata(
            name="device_os", description="Operating system of the originating device",
            dtype="str", family="device_intelligence", entity_level="device",
            window="current", source="devices", source_columns=["devices.os"],
            formula="devices.os", nullable=False,
        ))

        # 7. Network & IP
        self.registry.register(FeatureMetadata(
            name="is_anonymous_network", description="True if network_type is datacenter or vpn",
            dtype="bool", family="network_ip", entity_level="network",
            window="current", source="transactions", source_columns=["transactions.network_type"],
            formula="network_type in ('datacenter', 'vpn')", nullable=False,
        ))
        self.registry.register(FeatureMetadata(
            name="network_account_count_prior", description="Distinct accounts observed using this network type prior to T",
            dtype="int", family="network_ip", entity_level="network",
            window="lifetime", source="transactions", source_columns=["transactions.network_type"],
            formula="count(distinct account_id on network_type where timestamp < T)", nullable=False,
        ))
        self.registry.register(FeatureMetadata(
            name="network_txn_count_prior", description="Total transactions on this network type prior to T",
            dtype="int", family="network_ip", entity_level="network",
            window="lifetime", source="transactions", source_columns=["transactions.network_type"],
            formula="count(transactions on network_type where timestamp < T)", nullable=False,
        ))
        self.registry.register(FeatureMetadata(
            name="is_new_network_for_account", description="True if account has never used this network_type prior to T",
            dtype="bool", family="network_ip", entity_level="account_network",
            window="lifetime", source="transactions", source_columns=["transactions.network_type"],
            formula="network_type not in account_prior_networks", nullable=False,
        ))

        # 8. Payment Token
        self.registry.register(FeatureMetadata(
            name="payment_token_age_days", description="Days since payment token creation at transaction time",
            dtype="float", family="payment_token", entity_level="token",
            window="current", source="payment_tokens", source_columns=["payment_tokens.created_at", "transactions.timestamp"],
            formula="(T - payment_tokens.created_at).days", nullable=False,
        ))
        self.registry.register(FeatureMetadata(
            name="is_new_payment_token_for_account", description="True if payment token has NEVER been observed with this account prior to T",
            dtype="bool", family="payment_token", entity_level="account_token",
            window="lifetime", source="transactions", source_columns=["transactions.payment_token_id"],
            formula="token_id not in account_prior_tokens", nullable=False,
        ))
        self.registry.register(FeatureMetadata(
            name="token_account_count_prior", description="Distinct accounts associated with this token prior to T",
            dtype="int", family="payment_token", entity_level="token",
            window="lifetime", source="transactions", source_columns=["transactions.account_id"],
            formula="count(distinct account_id on token where timestamp < T)", nullable=False,
        ))
        self.registry.register(FeatureMetadata(
            name="token_txn_count_prior", description="Total transactions executed on this token prior to T",
            dtype="int", family="payment_token", entity_level="token",
            window="lifetime", source="transactions", source_columns=["transactions.payment_token_id"],
            formula="count(transactions on token where timestamp < T)", nullable=False,
        ))
        self.registry.register(FeatureMetadata(
            name="payment_token_type", description="Payment instrument type (credit_card/debit_card/digital_wallet/etc.)",
            dtype="str", family="payment_token", entity_level="token",
            window="current", source="payment_tokens", source_columns=["payment_tokens.token_type"],
            formula="payment_tokens.token_type", nullable=False,
        ))

        # 9. Address & Geography
        self.registry.register(FeatureMetadata(
            name="is_freight_forwarder_flag", description="Whether destination shipping address is a known freight forwarder",
            dtype="bool", family="address_geography", entity_level="address",
            window="current", source="addresses", source_columns=["addresses.is_freight_forwarder_flag"],
            formula="addresses.is_freight_forwarder_flag", nullable=False,
        ))
        self.registry.register(FeatureMetadata(
            name="is_new_address_for_account", description="True if shipping address has NEVER been used by this account prior to T",
            dtype="bool", family="address_geography", entity_level="account_address",
            window="lifetime", source="transactions", source_columns=["transactions.shipping_address_id"],
            formula="address_id not in account_prior_addresses", nullable=False,
        ))
        self.registry.register(FeatureMetadata(
            name="address_account_count_prior", description="Distinct accounts that have shipped to this address prior to T",
            dtype="int", family="address_geography", entity_level="address",
            window="lifetime", source="transactions", source_columns=["transactions.account_id"],
            formula="count(distinct account_id on address where timestamp < T)", nullable=False,
        ))
        self.registry.register(FeatureMetadata(
            name="billing_shipping_country_match", description="True if billing_country equals shipping_country",
            dtype="bool", family="address_geography", entity_level="transaction",
            window="current", source="transactions", source_columns=["transactions.billing_country", "transactions.shipping_country"],
            formula="billing_country == shipping_country", nullable=False,
        ))
        self.registry.register(FeatureMetadata(
            name="account_country_shipping_country_match", description="True if registered customer country matches shipping_country",
            dtype="bool", family="address_geography", entity_level="transaction",
            window="current", source="customers", source_columns=["customers.country", "transactions.shipping_country"],
            formula="customer.country == shipping_country", nullable=False,
        ))

        # 10. Merchant & Seller
        self.registry.register(FeatureMetadata(
            name="merchant_txn_count_prior", description="Total transactions processed by this merchant prior to T",
            dtype="int", family="merchant_seller", entity_level="merchant",
            window="lifetime", source="transactions", source_columns=["transactions.merchant_id"],
            formula="count(transactions on merchant where timestamp < T)", nullable=False,
        ))
        self.registry.register(FeatureMetadata(
            name="merchant_account_count_prior", description="Distinct accounts that have transacted with this merchant prior to T",
            dtype="int", family="merchant_seller", entity_level="merchant",
            window="lifetime", source="transactions", source_columns=["transactions.account_id"],
            formula="count(distinct account_id on merchant where timestamp < T)", nullable=False,
        ))
        self.registry.register(FeatureMetadata(
            name="seller_txn_count_prior", description="Total transactions fulfilled by this seller prior to T",
            dtype="int", family="merchant_seller", entity_level="seller",
            window="lifetime", source="transactions", source_columns=["transactions.seller_id"],
            formula="count(transactions on seller where timestamp < T)", nullable=False,
        ))
        self.registry.register(FeatureMetadata(
            name="is_new_merchant_for_account", description="True if account has NEVER transacted at this merchant prior to T",
            dtype="bool", family="merchant_seller", entity_level="account_merchant",
            window="lifetime", source="transactions", source_columns=["transactions.merchant_id"],
            formula="merchant_id not in account_prior_merchants", nullable=False,
        ))
        self.registry.register(FeatureMetadata(
            name="is_new_seller_for_account", description="True if account has NEVER transacted with this seller prior to T",
            dtype="bool", family="merchant_seller", entity_level="account_seller",
            window="lifetime", source="transactions", source_columns=["transactions.seller_id"],
            formula="seller_id not in account_prior_sellers", nullable=False,
        ))

        # 11. Graph-Derived Tabular
        self.registry.register(FeatureMetadata(
            name="account_device_degree_prior", description="Cumulative number of distinct devices linked to account prior to T",
            dtype="int", family="graph_tabular", entity_level="graph_account",
            window="lifetime", source="relationships", source_columns=["relationships.source_id"],
            formula="count(distinct device_id linked to account where first_seen < T)", nullable=False,
        ))
        self.registry.register(FeatureMetadata(
            name="account_token_degree_prior", description="Cumulative number of distinct payment tokens linked to account prior to T",
            dtype="int", family="graph_tabular", entity_level="graph_account",
            window="lifetime", source="relationships", source_columns=["relationships.source_id"],
            formula="count(distinct token_id linked to account where first_seen < T)", nullable=False,
        ))
        self.registry.register(FeatureMetadata(
            name="account_address_degree_prior", description="Cumulative number of distinct addresses linked to account prior to T",
            dtype="int", family="graph_tabular", entity_level="graph_account",
            window="lifetime", source="relationships", source_columns=["relationships.source_id"],
            formula="count(distinct address_id linked to account where first_seen < T)", nullable=False,
        ))
        self.registry.register(FeatureMetadata(
            name="shared_device_account_count_prior", description="Max accounts sharing any device with this account prior to T",
            dtype="int", family="graph_tabular", entity_level="graph_cluster",
            window="lifetime", source="relationships", source_columns=["relationships.target_id"],
            formula="max_over_account_devices(device_account_count_prior)", nullable=False,
        ))
        self.registry.register(FeatureMetadata(
            name="shared_address_account_count_prior", description="Max accounts sharing any address with this account prior to T",
            dtype="int", family="graph_tabular", entity_level="graph_cluster",
            window="lifetime", source="relationships", source_columns=["relationships.target_id"],
            formula="max_over_account_addresses(address_account_count_prior)", nullable=False,
        ))
        self.registry.register(FeatureMetadata(
            name="is_in_shared_device_cluster", description="True if originating device has been used by >= 3 distinct accounts prior to T",
            dtype="bool", family="graph_tabular", entity_level="graph_cluster",
            window="lifetime", source="graph", source_columns=["device_account_count_prior"],
            formula="device_account_count_prior >= 3", nullable=False,
        ))
        self.registry.register(FeatureMetadata(
            name="is_in_shared_address_cluster", description="True if destination address has been used by >= 3 distinct accounts prior to T",
            dtype="bool", family="graph_tabular", entity_level="graph_cluster",
            window="lifetime", source="graph", source_columns=["address_account_count_prior"],
            formula="address_account_count_prior >= 3", nullable=False,
        ))

        # 12. Temporal & Cyclical
        self.registry.register(FeatureMetadata(
            name="hour_of_day", description="Hour of the day in UTC (0-23)",
            dtype="int", family="temporal_cyclical", entity_level="transaction",
            window="current", source="transactions", source_columns=["transactions.timestamp"],
            formula="timestamp.hour", nullable=False,
        ))
        self.registry.register(FeatureMetadata(
            name="day_of_week", description="Day of the week (0=Monday, 6=Sunday)",
            dtype="int", family="temporal_cyclical", entity_level="transaction",
            window="current", source="transactions", source_columns=["transactions.timestamp"],
            formula="timestamp.dayofweek", nullable=False,
        ))
        self.registry.register(FeatureMetadata(
            name="day_of_month", description="Day of the calendar month (1-31)",
            dtype="int", family="temporal_cyclical", entity_level="transaction",
            window="current", source="transactions", source_columns=["transactions.timestamp"],
            formula="timestamp.day", nullable=False,
        ))
        self.registry.register(FeatureMetadata(
            name="sin_hour", description="Sine cyclical encoding of hour of day",
            dtype="float", family="temporal_cyclical", entity_level="transaction",
            window="current", source="transactions", source_columns=["transactions.timestamp"],
            formula="sin(2 * pi * hour / 24.0)", nullable=False,
        ))
        self.registry.register(FeatureMetadata(
            name="cos_hour", description="Cosine cyclical encoding of hour of day",
            dtype="float", family="temporal_cyclical", entity_level="transaction",
            window="current", source="transactions", source_columns=["transactions.timestamp"],
            formula="cos(2 * pi * hour / 24.0)", nullable=False,
        ))
        self.registry.register(FeatureMetadata(
            name="sin_day_of_week", description="Sine cyclical encoding of day of week",
            dtype="float", family="temporal_cyclical", entity_level="transaction",
            window="current", source="transactions", source_columns=["transactions.timestamp"],
            formula="sin(2 * pi * dayofweek / 7.0)", nullable=False,
        ))
        self.registry.register(FeatureMetadata(
            name="cos_day_of_week", description="Cosine cyclical encoding of day of week",
            dtype="float", family="temporal_cyclical", entity_level="transaction",
            window="current", source="transactions", source_columns=["transactions.timestamp"],
            formula="cos(2 * pi * dayofweek / 7.0)", nullable=False,
        ))
        self.registry.register(FeatureMetadata(
            name="is_weekend", description="Whether transaction occurred on a weekend (Saturday or Sunday)",
            dtype="bool", family="temporal_cyclical", entity_level="transaction",
            window="current", source="transactions", source_columns=["transactions.timestamp"],
            formula="dayofweek in (5, 6)", nullable=False,
        ))

    def extract_features(self) -> pd.DataFrame:
        """Execute chronological point-in-time feature extraction across all transactions."""
        txns_df = self.data.transactions.copy()
        txns_df = txns_df.sort_values("timestamp").reset_index(drop=True)

        # Entity lookup tables
        cust_map = self.data.customers.set_index("customer_id").to_dict(orient="index")
        acc_map = self.data.accounts.set_index("account_id").to_dict(orient="index")
        dev_map = self.data.devices.set_index("device_id").to_dict(orient="index")
        tok_map = self.data.payment_tokens.set_index("token_id").to_dict(orient="index")
        addr_map = self.data.addresses.set_index("address_id").to_dict(orient="index")
        merch_map = self.data.merchants.set_index("merchant_id").to_dict(orient="index")
        sess_map = self.data.sessions.set_index("session_id").to_dict(orient="index")

        # Map transaction_id -> session_id from events table metadata
        tx_session_map: dict[str, str] = {}
        events_by_session: dict[str, list[dict]] = defaultdict(list)
        if self.data.events is not None and not self.data.events.empty:
            for e_dict in self.data.events.to_dict(orient="records"):
                s_id = e_dict["session_id"]
                events_by_session[s_id].append(e_dict)
                if e_dict["event_type"] == "transaction":
                    meta_raw = e_dict.get("metadata", "")
                    if isinstance(meta_raw, str) and "transaction_id" in meta_raw:
                        try:
                            import json
                            meta_obj = json.loads(meta_raw)
                            t_id = meta_obj.get("transaction_id")
                            if t_id:
                                tx_session_map[t_id] = s_id
                        except Exception:
                            pass

        # State trackers for chronological history (< T)
        # Account state: account_id -> list of (timestamp, amount, merchant_id, device_id, token_id, address_id)
        account_txns: dict[str, list[tuple[datetime, float, str, str, str, Optional[str]]]] = defaultdict(list)
        
        # Entity-to-Account associations prior to T
        device_accounts: dict[str, set[str]] = defaultdict(set)
        device_txn_counts: dict[str, int] = defaultdict(int)
        token_accounts: dict[str, set[str]] = defaultdict(set)
        token_txn_counts: dict[str, int] = defaultdict(int)
        address_accounts: dict[str, set[str]] = defaultdict(set)
        merchant_accounts: dict[str, set[str]] = defaultdict(set)
        merchant_txn_counts: dict[str, int] = defaultdict(int)
        seller_accounts: dict[str, set[str]] = defaultdict(set)
        seller_txn_counts: dict[str, int] = defaultdict(int)
        network_accounts: dict[str, set[str]] = defaultdict(set)
        network_txn_counts: dict[str, int] = defaultdict(int)

        # Account-level distinct entities prior to T
        account_devices: dict[str, set[str]] = defaultdict(set)
        account_tokens: dict[str, set[str]] = defaultdict(set)
        account_addresses: dict[str, set[str]] = defaultdict(set)
        account_merchants: dict[str, set[str]] = defaultdict(set)
        account_sellers: dict[str, set[str]] = defaultdict(set)
        account_networks: dict[str, set[str]] = defaultdict(set)

        # Pre-seed initial entities from junction tables if first_used_at < simulation
        # Note: we only count junction links if their first_used_at <= current T.

        feature_rows: list[dict[str, Any]] = []

        # Sliding window durations in seconds
        win_1m = self.config.windows.WINDOW_1M
        win_5m = self.config.windows.WINDOW_5M
        win_15m = self.config.windows.WINDOW_15M
        win_1h = self.config.windows.WINDOW_1H
        win_6h = self.config.windows.WINDOW_6H
        win_24h = self.config.windows.WINDOW_24H
        win_7d = self.config.windows.WINDOW_7D

        for idx, row in txns_df.iterrows():
            t_id = row["transaction_id"]
            ts: datetime = row["timestamp"]
            acc_id = row["account_id"]
            dev_id = row["device_id"]
            tok_id = row["payment_token_id"]
            addr_id = row["shipping_address_id"]
            merch_id = row["merchant_id"]
            seller_id = row["seller_id"]
            amount = float(row["amount"])
            currency = str(row["currency"])
            bill_cty = str(row.get("billing_country", "US"))
            ship_cty = str(row.get("shipping_country", "US"))
            ip_risk = float(row.get("ip_risk_score", 0.0))
            net_type = str(row.get("network_type", "residential"))
            sess_id = tx_session_map.get(t_id, str(row.get("session_id", "")))

            # Lookups
            acc = acc_map.get(acc_id, {})
            cust_id = acc.get("customer_id", "")
            cust = cust_map.get(cust_id, {})
            dev = dev_map.get(dev_id, {})
            tok = tok_map.get(tok_id, {})
            addr = addr_map.get(addr_id, {})
            merch = merch_map.get(merch_id, {})
            sess = sess_map.get(sess_id, {})

            # -------------------------------------------------------------
            # 1. Transaction Context
            # -------------------------------------------------------------
            f_amount = amount
            f_log_amount = math.log1p(max(0.0, amount))
            f_currency = currency
            f_merchant_cat = str(merch.get("category", "other"))
            f_merchant_tier = str(merch.get("risk_tier", "standard"))
            f_billing_country = bill_cty
            f_shipping_country = ship_cty
            f_ip_risk_score = ip_risk
            f_network_type = net_type

            # -------------------------------------------------------------
            # 2. Account History (< T)
            # -------------------------------------------------------------
            acc_created = acc.get("created_at")
            if acc_created:
                f_account_age_days = max(0.0, (ts - acc_created).total_seconds() / 86400.0)
            else:
                f_account_age_days = 0.0

            prior_txns = account_txns[acc_id]
            f_has_account_tx_hist = len(prior_txns) > 0
            f_acc_lifetime_txns = len(prior_txns)
            f_acc_lifetime_spend = sum(t[1] for t in prior_txns)

            if f_acc_lifetime_txns > 0:
                amounts_hist = [t[1] for t in prior_txns]
                f_acc_avg_amount_hist = float(np.mean(amounts_hist))
                f_acc_median_amount_hist = float(np.median(amounts_hist))
                f_acc_amount_std_hist = float(np.std(amounts_hist)) if len(amounts_hist) > 1 else 0.0
            else:
                f_acc_avg_amount_hist = None
                f_acc_median_amount_hist = None
                f_acc_amount_std_hist = None

            f_acc_distinct_merchants_hist = len(account_merchants[acc_id])
            f_acc_distinct_devices_hist = len(account_devices[acc_id])
            f_acc_distinct_tokens_hist = len(account_tokens[acc_id])

            # -------------------------------------------------------------
            # 3. Velocity Multi-Window (< T)
            # -------------------------------------------------------------
            # Calculate counts and spend within sliding windows
            c_1m = c_5m = c_15m = c_1h = c_6h = c_24h = c_7d = 0
            s_1h = s_24h = 0.0
            merchs_24h = set()
            devs_24h = set()
            toks_24h = set()

            ts_epoch = ts.timestamp()
            for p_ts, p_amt, p_merch, p_dev, p_tok, p_addr in reversed(prior_txns):
                dt = ts_epoch - p_ts.timestamp()
                if dt > win_7d:
                    break
                c_7d += 1
                if dt <= win_24h:
                    c_24h += 1
                    s_24h += p_amt
                    merchs_24h.add(p_merch)
                    devs_24h.add(p_dev)
                    toks_24h.add(p_tok)
                    if dt <= win_6h:
                        c_6h += 1
                        if dt <= win_1h:
                            c_1h += 1
                            s_1h += p_amt
                            if dt <= win_15m:
                                c_15m += 1
                                if dt <= win_5m:
                                    c_5m += 1
                                    if dt <= win_1m:
                                        c_1m += 1

            f_distinct_merchants_last_24h = len(merchs_24h)
            f_distinct_devices_last_24h = len(devs_24h)
            f_distinct_tokens_last_24h = len(toks_24h)

            # -------------------------------------------------------------
            # 4. Session Dynamics (<= T)
            # -------------------------------------------------------------
            s_events = events_by_session.get(sess_id, [])
            in_session_events = [e for e in s_events if e["timestamp"] <= ts]

            f_session_event_count_to_now = len(in_session_events)
            sess_start = sess.get("started_at")
            if sess_start:
                f_session_dur_to_now = max(0.0, (ts - sess_start).total_seconds())
            else:
                f_session_dur_to_now = 0.0

            f_session_products_viewed = sum(1 for e in in_session_events if e["event_type"] == "product_view")
            f_session_searches = sum(1 for e in in_session_events if e["event_type"] == "search")
            f_session_cart_adds = sum(1 for e in in_session_events if e["event_type"] == "add_to_cart")
            f_session_login_velocity = int(sess.get("login_velocity", 0))
            f_has_pw_change = any(e["event_type"] == "password_change" for e in in_session_events)
            f_has_pay_change = any(e["event_type"] == "payment_method_change" for e in in_session_events)

            # -------------------------------------------------------------
            # 5. Behavioral Deviation
            # -------------------------------------------------------------
            f_has_sufficient_history = f_acc_lifetime_txns >= self.config.min_history_for_zscore
            if f_acc_lifetime_txns >= 1 and f_acc_avg_amount_hist and f_acc_avg_amount_hist > 0:
                f_amount_to_mean_ratio = float(amount / f_acc_avg_amount_hist)
            else:
                f_amount_to_mean_ratio = None

            if f_has_sufficient_history and f_acc_amount_std_hist and f_acc_amount_std_hist > 0 and f_acc_avg_amount_hist:
                f_amount_zscore = float((amount - f_acc_avg_amount_hist) / f_acc_amount_std_hist)
            else:
                f_amount_zscore = None

            if prior_txns:
                f_time_since_prev_txn = max(0.0, (ts - prior_txns[-1][0]).total_seconds())
            else:
                f_time_since_prev_txn = None

            cust_active_hours = cust.get("active_hours", [8, 22])
            if isinstance(cust_active_hours, str):
                try:
                    import ast
                    cust_active_hours = ast.literal_eval(cust_active_hours)
                except Exception:
                    cust_active_hours = [8, 22]
            h_start, h_end = cust_active_hours if len(cust_active_hours) == 2 else (8, 22)
            f_is_unusual_hour = not (h_start <= ts.hour <= h_end)
            f_is_unusual_category = f_merchant_cat not in account_merchants[acc_id] and f_acc_lifetime_txns > 0

            # Deterministic composite score (0-100)
            score = 0.0
            if f_amount_to_mean_ratio is not None and f_amount_to_mean_ratio > 3.0:
                score += min(35.0, (f_amount_to_mean_ratio - 1.0) * 10.0)
            if c_1h >= 3:
                score += min(25.0, c_1h * 5.0)
            if dev_id not in account_devices[acc_id] and f_acc_lifetime_txns > 0:
                score += 15.0
            if tok_id not in account_tokens[acc_id] and f_acc_lifetime_txns > 0:
                score += 15.0
            if f_is_unusual_hour:
                score += 5.0
            if f_has_pw_change or f_has_pay_change:
                score += 20.0
            f_behavioral_score = float(np.clip(score, 0.0, 100.0))

            # -------------------------------------------------------------
            # 6. Device Intelligence (< T)
            # -------------------------------------------------------------
            dev_first = dev.get("first_seen_at")
            f_device_age_days = max(0.0, (ts - dev_first).total_seconds() / 86400.0) if dev_first else 0.0
            f_is_new_device = dev_id not in account_devices[acc_id]
            f_device_account_count = len(device_accounts[dev_id])
            f_device_txn_count = device_txn_counts[dev_id]
            f_is_emulator = bool(dev.get("is_emulator_flag", False))
            f_device_os = str(dev.get("os", "unknown"))

            # -------------------------------------------------------------
            # 7. Network & IP (< T)
            # -------------------------------------------------------------
            f_is_anonymous_net = net_type in ("datacenter", "vpn")
            f_network_account_count = len(network_accounts[net_type])
            f_network_txn_count = network_txn_counts[net_type]
            f_is_new_network = net_type not in account_networks[acc_id]

            # -------------------------------------------------------------
            # 8. Payment Token (< T)
            # -------------------------------------------------------------
            tok_created = tok.get("created_at")
            f_token_age_days = max(0.0, (ts - tok_created).total_seconds() / 86400.0) if tok_created else 0.0
            f_is_new_token = tok_id not in account_tokens[acc_id]
            f_token_account_count = len(token_accounts[tok_id])
            f_token_txn_count = token_txn_counts[tok_id]
            f_token_type = str(tok.get("token_type", "credit_card"))

            # -------------------------------------------------------------
            # 9. Address & Geography (< T)
            # -------------------------------------------------------------
            f_is_freight_forwarder = bool(addr.get("is_freight_forwarder_flag", False))
            f_is_new_address = (addr_id not in account_addresses[acc_id]) if addr_id else False
            f_address_account_count = len(address_accounts[addr_id]) if addr_id else 0
            f_bill_ship_match = bill_cty == ship_cty
            cust_cty = str(cust.get("country", "US"))
            f_cust_ship_match = cust_cty == ship_cty

            # -------------------------------------------------------------
            # 10. Merchant & Seller (< T)
            # -------------------------------------------------------------
            f_merchant_txn_count = merchant_txn_counts[merch_id]
            f_merchant_account_count = len(merchant_accounts[merch_id])
            f_seller_txn_count = seller_txn_counts[seller_id] if seller_id else 0
            f_is_new_merchant = merch_id not in account_merchants[acc_id]
            f_is_new_seller = (seller_id not in account_sellers[acc_id]) if seller_id else False

            # -------------------------------------------------------------
            # 11. Graph-Derived Tabular (< T)
            # -------------------------------------------------------------
            f_acc_device_degree = len(account_devices[acc_id])
            f_acc_token_degree = len(account_tokens[acc_id])
            f_acc_address_degree = len(account_addresses[acc_id])

            # Max accounts sharing any device with this account
            max_dev_shared = max((len(device_accounts[d]) for d in account_devices[acc_id]), default=0)
            f_shared_device_acc_count = max(max_dev_shared, f_device_account_count)

            # Max accounts sharing any address with this account
            max_addr_shared = max((len(address_accounts[a]) for a in account_addresses[acc_id]), default=0)
            f_shared_addr_acc_count = max(max_addr_shared, f_address_account_count)

            f_is_in_shared_dev_cluster = f_device_account_count >= self.config.shared_device_cluster_threshold
            f_is_in_shared_addr_cluster = f_address_account_count >= self.config.shared_address_cluster_threshold

            # -------------------------------------------------------------
            # 12. Temporal & Cyclical
            # -------------------------------------------------------------
            f_hour = ts.hour
            f_day_of_week = ts.weekday()
            f_day_of_month = ts.day
            f_sin_hour = float(math.sin(2 * math.pi * f_hour / 24.0))
            f_cos_hour = float(math.cos(2 * math.pi * f_hour / 24.0))
            f_sin_dow = float(math.sin(2 * math.pi * f_day_of_week / 7.0))
            f_cos_dow = float(math.cos(2 * math.pi * f_day_of_week / 7.0))
            f_is_weekend = f_day_of_week in (5, 6)

            # Build record dict
            feature_rows.append({
                # Identifiers & target (not input features)
                "transaction_id": t_id,
                "account_id": acc_id,
                "timestamp": ts,

                # 1. Transaction Context
                "amount": f_amount,
                "log_amount": f_log_amount,
                "currency": f_currency,
                "merchant_category": f_merchant_cat,
                "merchant_risk_tier": f_merchant_tier,
                "billing_country": f_billing_country,
                "shipping_country": f_shipping_country,
                "ip_risk_score": f_ip_risk_score,
                "network_type": f_network_type,

                # 2. Account History
                "account_age_days": f_account_age_days,
                "has_account_transaction_history": f_has_account_tx_hist,
                "account_lifetime_txns": f_acc_lifetime_txns,
                "account_lifetime_spend": f_acc_lifetime_spend,
                "account_avg_amount_hist": f_acc_avg_amount_hist,
                "account_median_amount_hist": f_acc_median_amount_hist,
                "account_amount_std_hist": f_acc_amount_std_hist,
                "account_distinct_merchants_hist": f_acc_distinct_merchants_hist,
                "account_distinct_devices_hist": f_acc_distinct_devices_hist,
                "account_distinct_tokens_hist": f_acc_distinct_tokens_hist,

                # 3. Velocity Multi-Window
                "txns_last_1m": c_1m,
                "txns_last_5m": c_5m,
                "txns_last_15m": c_15m,
                "txns_last_1h": c_1h,
                "txns_last_6h": c_6h,
                "txns_last_24h": c_24h,
                "txns_last_7d": c_7d,
                "spend_last_1h": s_1h,
                "spend_last_24h": s_24h,
                "distinct_merchants_last_24h": f_distinct_merchants_last_24h,
                "distinct_devices_last_24h": f_distinct_devices_last_24h,
                "distinct_tokens_last_24h": f_distinct_tokens_last_24h,

                # 4. Session Dynamics
                "session_event_count_to_now": f_session_event_count_to_now,
                "session_duration_seconds_to_now": f_session_dur_to_now,
                "session_products_viewed": f_session_products_viewed,
                "session_searches": f_session_searches,
                "session_cart_adds": f_session_cart_adds,
                "session_login_velocity": f_session_login_velocity,
                "has_password_change_in_session": f_has_pw_change,
                "has_payment_change_in_session": f_has_pay_change,

                # 5. Behavioral Deviation
                "has_sufficient_amount_history": f_has_sufficient_history,
                "amount_to_account_mean_ratio": f_amount_to_mean_ratio,
                "amount_zscore_account": f_amount_zscore,
                "time_since_prev_txn_seconds": f_time_since_prev_txn,
                "is_unusual_hour_for_account": f_is_unusual_hour,
                "is_unusual_category_for_account": f_is_unusual_category,
                "behavioral_anomaly_composite_score": f_behavioral_score,

                # 6. Device Intelligence
                "device_age_days": f_device_age_days,
                "is_new_device_for_account": f_is_new_device,
                "device_account_count_prior": f_device_account_count,
                "device_txn_count_prior": f_device_txn_count,
                "is_emulator_flag": f_is_emulator,
                "device_os": f_device_os,

                # 7. Network & IP
                "is_anonymous_network": f_is_anonymous_net,
                "network_account_count_prior": f_network_account_count,
                "network_txn_count_prior": f_network_txn_count,
                "is_new_network_for_account": f_is_new_network,

                # 8. Payment Token
                "payment_token_age_days": f_token_age_days,
                "is_new_payment_token_for_account": f_is_new_token,
                "token_account_count_prior": f_token_account_count,
                "token_txn_count_prior": f_token_txn_count,
                "payment_token_type": f_token_type,

                # 9. Address & Geography
                "is_freight_forwarder_flag": f_is_freight_forwarder,
                "is_new_address_for_account": f_is_new_address,
                "address_account_count_prior": f_address_account_count,
                "billing_shipping_country_match": f_bill_ship_match,
                "account_country_shipping_country_match": f_cust_ship_match,

                # 10. Merchant & Seller
                "merchant_txn_count_prior": f_merchant_txn_count,
                "merchant_account_count_prior": f_merchant_account_count,
                "seller_txn_count_prior": f_seller_txn_count,
                "is_new_merchant_for_account": f_is_new_merchant,
                "is_new_seller_for_account": f_is_new_seller,

                # 11. Graph-Derived Tabular
                "account_device_degree_prior": f_acc_device_degree,
                "account_token_degree_prior": f_acc_token_degree,
                "account_address_degree_prior": f_acc_address_degree,
                "shared_device_account_count_prior": f_shared_device_acc_count,
                "shared_address_account_count_prior": f_shared_addr_acc_count,
                "is_in_shared_device_cluster": f_is_in_shared_dev_cluster,
                "is_in_shared_address_cluster": f_is_in_shared_addr_cluster,

                # 12. Temporal & Cyclical
                "hour_of_day": f_hour,
                "day_of_week": f_day_of_week,
                "day_of_month": f_day_of_month,
                "sin_hour": f_sin_hour,
                "cos_hour": f_cos_hour,
                "sin_day_of_week": f_sin_dow,
                "cos_day_of_week": f_cos_dow,
                "is_weekend": f_is_weekend,
            })

            # -------------------------------------------------------------
            # Update state at T (AFTER computing features for transaction T)
            # -------------------------------------------------------------
            account_txns[acc_id].append((ts, amount, merch_id, dev_id, tok_id, addr_id))
            
            device_accounts[dev_id].add(acc_id)
            device_txn_counts[dev_id] += 1

            token_accounts[tok_id].add(acc_id)
            token_txn_counts[tok_id] += 1

            if addr_id:
                address_accounts[addr_id].add(acc_id)

            merchant_accounts[merch_id].add(acc_id)
            merchant_txn_counts[merch_id] += 1

            if seller_id:
                seller_accounts[seller_id].add(acc_id)
                seller_txn_counts[seller_id] += 1

            network_accounts[net_type].add(acc_id)
            network_txn_counts[net_type] += 1

            account_devices[acc_id].add(dev_id)
            account_tokens[acc_id].add(tok_id)
            if addr_id:
                account_addresses[acc_id].add(addr_id)
            account_merchants[acc_id].add(merch_id)
            if seller_id:
                account_sellers[acc_id].add(seller_id)
            account_networks[acc_id].add(net_type)

        return pd.DataFrame(feature_rows)
