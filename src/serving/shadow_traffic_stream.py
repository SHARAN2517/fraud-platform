"""Staging Shadow Mode Traffic Stream Simulator.

Generates realistic high-concurrency obfuscated e-commerce traffic streams
across 8 distinct scenario classes without leaking labels into transaction payloads.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timezone
import random
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

from src.serving.schemas import TransactionPayload


@dataclass
class StreamedTransactionMeta:
    """External metadata for evaluation purposes (kept strictly outside the transaction payload)."""

    transaction_id: str
    scenario_class: str
    is_ground_truth_fraud: bool
    is_benign_sharing: bool


class ObfuscatedTrafficStreamSimulator:
    """Simulates live e-commerce transaction streams with obfuscated headers and varied patterns."""

    SCENARIOS = [
        "NORMAL",
        "ATO",
        "VELOCITY_BURST",
        "TOKEN_RECYCLING",
        "GEO_HOPPING",
        "PROMO_ABUSE",
        "FRAUD_RING",
        "BENIGN_SHARED_ENTITY",
    ]

    def __init__(self, seed: int = 42) -> None:
        self.seed = seed
        self.rng = random.Random(seed)
        self._shared_devices = [f"DEV-SHADOW-SHARE-{i:03d}" for i in range(5)]
        self._shared_addresses = [f"ADDR-SHADOW-SHARE-{i:03d}" for i in range(5)]

    def generate_transaction(
        self,
        index: int,
        forced_scenario: Optional[str] = None,
    ) -> Tuple[TransactionPayload, StreamedTransactionMeta]:
        """Generate a single realistic transaction event with external evaluation metadata."""
        scenario = forced_scenario or self.rng.choices(
            self.SCENARIOS,
            weights=[0.70, 0.05, 0.05, 0.04, 0.04, 0.04, 0.03, 0.05],
            k=1,
        )[0]

        txn_id = f"TXN-SHADOW-{index:07d}"
        acc_num = self.rng.randint(1, 999)
        acc_id = f"ACC-{acc_num:06d}"

        # Base attributes
        amt = round(self.rng.uniform(10.0, 150.0), 2)
        ip_addr = f"198.51.100.{self.rng.randint(1, 254)}"
        is_emulator = False
        is_freight = False
        is_fraud = False
        is_sharing = False

        dev_id = f"DEV-{self.rng.randint(1, 2000):06d}"
        addr_id = f"ADDR-{self.rng.randint(1, 2000):06d}"
        pay_token = f"PT-SHADOW-{self.rng.randint(1, 5000):05d}"

        # Scenario customizations
        if scenario == "NORMAL":
            amt = round(self.rng.uniform(5.0, 120.0), 2)
            is_fraud = False

        elif scenario == "ATO":
            amt = round(self.rng.uniform(350.0, 1200.0), 2)
            dev_id = f"DEV-NEW-ATO-{self.rng.randint(1, 100):03d}"
            is_fraud = True

        elif scenario == "VELOCITY_BURST":
            amt = round(self.rng.uniform(80.0, 450.0), 2)
            is_fraud = True

        elif scenario == "TOKEN_RECYCLING":
            amt = round(self.rng.uniform(1.0, 20.0), 2)
            pay_token = "PT-SHADOW-RECYCLED-9999"
            is_fraud = True

        elif scenario == "GEO_HOPPING":
            amt = round(self.rng.uniform(200.0, 800.0), 2)
            is_freight = True
            is_fraud = True

        elif scenario == "PROMO_ABUSE":
            amt = round(self.rng.uniform(0.50, 15.0), 2)
            is_fraud = True

        elif scenario == "FRAUD_RING":
            amt = round(self.rng.uniform(400.0, 1500.0), 2)
            dev_id = self.rng.choice(self._shared_devices)
            addr_id = self.rng.choice(self._shared_addresses)
            is_emulator = True
            is_fraud = True

        elif scenario == "BENIGN_SHARED_ENTITY":
            amt = round(self.rng.uniform(20.0, 95.0), 2)
            dev_id = self.rng.choice(self._shared_devices)
            addr_id = self.rng.choice(self._shared_addresses)
            is_fraud = False
            is_sharing = True

        # Construct pure TransactionPayload (ZERO ground-truth labels inside payload)
        now_iso = datetime.now(timezone.utc).isoformat()
        tx = TransactionPayload(
            transaction_id=txn_id,
            account_id=acc_id,
            amount=amt,
            currency="USD",
            timestamp=now_iso,
            merchant_id=f"MERCH-{self.rng.randint(1, 20):03d}",
            device_id=dev_id,
            payment_token=pay_token,
            shipping_address_id=addr_id,
            billing_address_id=addr_id,
            ip_address=ip_addr,
            is_emulator=is_emulator,
            is_freight_forwarder=is_freight,
            session_id=f"SESS-SHADOW-{index:07d}",
        )

        meta = StreamedTransactionMeta(
            transaction_id=txn_id,
            scenario_class=scenario,
            is_ground_truth_fraud=is_fraud,
            is_benign_sharing=is_sharing,
        )

        return tx, meta

    def run_stream(
        self,
        eval_fn: Callable[[TransactionPayload], Any],
        count: int = 500,
        concurrency: int = 10,
    ) -> List[Tuple[Any, StreamedTransactionMeta]]:
        """Stream transactions concurrently through an evaluation function."""
        results: List[Tuple[Any, StreamedTransactionMeta]] = []
        tx_pairs = [self.generate_transaction(i) for i in range(1, count + 1)]

        with ThreadPoolExecutor(max_workers=concurrency) as executor:
            future_to_meta = {
                executor.submit(eval_fn, tx): meta for tx, meta in tx_pairs
            }
            for future in as_completed(future_to_meta):
                meta = future_to_meta[future]
                try:
                    res = future.result()
                    results.append((res, meta))
                except Exception as ex:
                    results.append((ex, meta))

        return results
