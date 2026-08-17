"""Event vocabulary manager for categorical sequence tokenization."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Any, Iterable, Optional

from src.models.behavioral.config import VocabularyConfig


class EventVocabulary:
    """Vocabulary mapping discrete event types to numeric token IDs with special token support."""

    def __init__(self, config: VocabularyConfig | None = None) -> None:
        self.config = config or VocabularyConfig()
        self.pad_token = self.config.pad_token
        self.unk_token = self.config.unk_token
        self.bos_token = self.config.bos_token
        self.eos_token = self.config.eos_token

        # Initial special tokens
        self.token_to_id: dict[str, int] = {
            self.pad_token: 0,
            self.unk_token: 1,
            self.bos_token: 2,
            self.eos_token: 3,
        }
        self.id_to_token: dict[int, str] = {v: k for k, v in self.token_to_id.items()}
        self.is_fitted: bool = False

    @property
    def pad_id(self) -> int:
        return self.token_to_id[self.pad_token]

    @property
    def unk_id(self) -> int:
        return self.token_to_id[self.unk_token]

    @property
    def bos_id(self) -> int:
        return self.token_to_id[self.bos_token]

    @property
    def eos_id(self) -> int:
        return self.token_to_id[self.eos_token]

    def __len__(self) -> int:
        return len(self.token_to_id)

    def fit(self, event_types: Iterable[str]) -> EventVocabulary:
        """Fit vocabulary strictly on training event stream."""
        counts: dict[str, int] = {}
        for et in event_types:
            if et is not None and str(et).strip():
                clean_et = str(et).strip().lower()
                counts[clean_et] = counts.get(clean_et, 0) + 1

        for token, count in sorted(counts.items(), key=lambda x: (-x[1], x[0])):
            if count >= self.config.min_freq and token not in self.token_to_id:
                new_id = len(self.token_to_id)
                self.token_to_id[token] = new_id
                self.id_to_token[new_id] = token

        self.is_fitted = True
        return self

    def encode(self, token: str) -> int:
        """Map single token to ID, defaulting to unk_id if unseen."""
        if not self.is_fitted:
            raise ValueError("Vocabulary must be fitted before encoding!")
        clean = str(token).strip().lower() if token is not None else self.unk_token
        return self.token_to_id.get(clean, self.unk_id)

    def decode(self, token_id: int) -> str:
        """Map token ID back to string representation."""
        return self.id_to_token.get(token_id, self.unk_token)

    def encode_sequence(
        self,
        sequence: list[str],
        max_length: int | None = None,
        add_bos_eos: bool = False,
    ) -> list[int]:
        """Convert list of event types to integer ID array with padding / truncation."""
        tokens = [self.encode(t) for t in sequence]
        if add_bos_eos:
            tokens = [self.bos_id] + tokens + [self.eos_id]

        if max_length is not None:
            if len(tokens) > max_length:
                tokens = tokens[-max_length:]  # Keep most recent N events
            elif len(tokens) < max_length:
                tokens = [self.pad_id] * (max_length - len(tokens)) + tokens  # Left pad
        return tokens

    def save(self, filepath: str | Path) -> None:
        """Serialize vocabulary to JSON."""
        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump({
                "config": asdict(self.config),
                "token_to_id": self.token_to_id,
                "is_fitted": self.is_fitted,
            }, f, indent=2)

    @classmethod
    def load(cls, filepath: str | Path) -> EventVocabulary:
        """Load serialized vocabulary from JSON."""
        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)
        vocab = cls(config=VocabularyConfig(**data["config"]))
        vocab.token_to_id = data["token_to_id"]
        vocab.id_to_token = {int(v): k for k, v in vocab.token_to_id.items()}
        vocab.is_fitted = data["is_fitted"]
        return vocab
