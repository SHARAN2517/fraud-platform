"""PyTorch LSTM Sequence Autoencoder for behavioral anomaly detection."""

from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Any, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from src.models.behavioral.config import LSTMAutoencoderConfig
from src.models.behavioral.sequence_dataset import BehavioralSequenceBatch


class LSTMAutoencoderNetwork(nn.Module):
    """Deep sequence autoencoder modeling categorical transitions and numerical trajectories."""

    def __init__(
        self,
        vocab_size: int,
        num_features: int,
        config: LSTMAutoencoderConfig,
    ) -> None:
        super().__init__()
        self.config = config
        self.vocab_size = vocab_size
        self.num_features = num_features

        # 1. Event Embedding
        self.embedding = nn.Embedding(
            num_embeddings=vocab_size,
            embedding_dim=config.embedding_dim,
            padding_idx=0,
        )

        input_dim = config.embedding_dim + num_features

        # 2. Encoder LSTM
        self.encoder_lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=config.hidden_dim,
            num_layers=config.num_layers,
            batch_first=True,
            dropout=config.dropout if config.num_layers > 1 else 0.0,
        )

        # 3. Latent Bottleneck
        self.encoder_latent = nn.Linear(config.hidden_dim, config.latent_dim)
        self.decoder_latent = nn.Linear(config.latent_dim, config.hidden_dim)

        # 4. Decoder LSTM
        self.decoder_lstm = nn.LSTM(
            input_size=config.hidden_dim,
            hidden_size=config.hidden_dim,
            num_layers=config.num_layers,
            batch_first=True,
            dropout=config.dropout if config.num_layers > 1 else 0.0,
        )

        # 5. Output Reconstruction Heads
        self.event_head = nn.Linear(config.hidden_dim, vocab_size)
        self.num_head = nn.Linear(config.hidden_dim, num_features)

    def forward(
        self,
        token_ids: torch.Tensor,
        num_feats: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Forward pass producing event logits, reconstructed numerical features, and latent embedding."""
        batch_size, seq_len = token_ids.shape

        # Embed tokens and concat with numerical features
        emb = self.embedding(token_ids)  # [B, L, D_emb]
        x_in = torch.cat([emb, num_feats], dim=-1)  # [B, L, D_in]

        # Encode sequence
        _, (h_n, _) = self.encoder_lstm(x_in)
        last_h = h_n[-1]  # [B, hidden_dim]

        # Bottleneck latent vector
        latent = torch.relu(self.encoder_latent(last_h))  # [B, latent_dim]

        # Decoder initialization
        dec_h0 = torch.tanh(self.decoder_latent(latent))  # [B, hidden_dim]
        # Repeat latent across all time steps as decoder input
        dec_in = dec_h0.unsqueeze(1).repeat(1, seq_len, 1)  # [B, L, hidden_dim]

        dec_out, _ = self.decoder_lstm(dec_in)  # [B, L, hidden_dim]

        event_logits = self.event_head(dec_out)  # [B, L, vocab_size]
        recon_num = self.num_head(dec_out)  # [B, L, num_features]

        return event_logits, recon_num, latent


class LSTMSequenceAutoencoder:
    """Trainer and anomaly scoring wrapper for the LSTM Autoencoder."""

    def __init__(
        self,
        vocab_size: int = 15,
        num_features: int = 6,
        config: LSTMAutoencoderConfig | None = None,
        version: str = "1.0",
    ) -> None:
        self.name = "lstm_sequence_autoencoder"
        self.version = version
        self.config = config or LSTMAutoencoderConfig()
        self.vocab_size = vocab_size
        self.num_features = num_features
        self.device = torch.device(self.config.device)
        self.network: Optional[LSTMAutoencoderNetwork] = None
        self.is_fitted: bool = False

    def fit(
        self,
        train_batch: BehavioralSequenceBatch,
        val_batch: Optional[BehavioralSequenceBatch] = None,
    ) -> LSTMSequenceAutoencoder:
        """Fit autoencoder strictly on training sequences without labels."""
        torch.manual_seed(self.config.random_seed)
        np.random.seed(self.config.random_seed)

        self.network = LSTMAutoencoderNetwork(
            vocab_size=self.vocab_size,
            num_features=self.num_features,
            config=self.config,
        ).to(self.device)

        # Prepare Dataset
        train_tokens = torch.tensor(train_batch.event_ids_matrix, dtype=torch.long)
        train_nums = torch.tensor(train_batch.numerical_features_matrix, dtype=torch.float32)
        dataset = TensorDataset(train_tokens, train_nums)
        loader = DataLoader(dataset, batch_size=self.config.batch_size, shuffle=True)

        optimizer = torch.optim.Adam(
            self.network.parameters(),
            lr=self.config.learning_rate,
            weight_decay=self.config.weight_decay,
        )
        ce_loss_fn = nn.CrossEntropyLoss(ignore_index=0)  # Ignore padding
        mse_loss_fn = nn.MSELoss()

        self.network.train()
        for epoch in range(self.config.epochs):
            for batch_tok, batch_num in loader:
                batch_tok = batch_tok.to(self.device)
                batch_num = batch_num.to(self.device)

                optimizer.zero_grad()
                event_logits, recon_num, _ = self.network(batch_tok, batch_num)

                # Reshape for CE loss [B*L, vocab_size]
                loss_ce = ce_loss_fn(
                    event_logits.view(-1, self.vocab_size),
                    batch_tok.view(-1),
                )
                loss_mse = mse_loss_fn(recon_num, batch_num)
                loss = 0.5 * loss_ce + 0.5 * loss_mse

                loss.backward()
                optimizer.step()

        self.is_fitted = True
        return self

    def predict_score(self, batch: BehavioralSequenceBatch) -> np.ndarray:
        """Compute per-sequence reconstruction error as anomaly score normalized to [0, 1]."""
        if not self.is_fitted or self.network is None:
            raise ValueError("Autoencoder is not fitted yet!")

        self.network.eval()
        tokens = torch.tensor(batch.event_ids_matrix, dtype=torch.long).to(self.device)
        nums = torch.tensor(batch.numerical_features_matrix, dtype=torch.float32).to(self.device)

        ce_loss_fn = nn.CrossEntropyLoss(reduction="none", ignore_index=0)
        errors = []

        with torch.no_grad():
            event_logits, recon_num, _ = self.network(tokens, nums)

            # Per-token CE loss
            b_size, s_len, _ = event_logits.shape
            ce_flat = ce_loss_fn(
                event_logits.view(-1, self.vocab_size),
                tokens.view(-1),
            ).view(b_size, s_len)

            # Mean CE error over non-padding tokens
            mask = (tokens != 0).float()
            ce_err = (ce_flat * mask).sum(dim=1) / (mask.sum(dim=1) + 1e-6)

            # Per-token MSE loss
            mse_err = ((recon_num - nums) ** 2 * mask.unsqueeze(-1)).mean(dim=[1, 2])

            total_err = 0.5 * ce_err + 0.5 * mse_err
            errors = total_err.cpu().numpy()

        # Min-max normalization
        min_e = float(np.min(errors))
        max_e = float(np.max(errors))
        if max_e > min_e:
            norm_scores = (errors - min_e) / (max_e - min_e)
        else:
            norm_scores = np.zeros_like(errors)

        return norm_scores.astype(float)

    def extract_latent_embeddings(self, batch: BehavioralSequenceBatch) -> np.ndarray:
        """Extract bottleneck latent representation vectors [N, latent_dim]."""
        if not self.is_fitted or self.network is None:
            raise ValueError("Autoencoder is not fitted yet!")

        self.network.eval()
        tokens = torch.tensor(batch.event_ids_matrix, dtype=torch.long).to(self.device)
        nums = torch.tensor(batch.numerical_features_matrix, dtype=torch.float32).to(self.device)

        with torch.no_grad():
            _, _, latent = self.network(tokens, nums)
            return latent.cpu().numpy()

    def save(self, output_dir: str | Path) -> Path:
        """Serialize model weights and metadata to disk."""
        out_path = Path(output_dir) / self.name
        out_path.mkdir(parents=True, exist_ok=True)

        if self.network:
            torch.save(self.network.state_dict(), out_path / "model.pt")

        with open(out_path / "metadata.json", "w", encoding="utf-8") as f:
            json.dump({
                "model_name": self.name,
                "version": self.version,
                "vocab_size": self.vocab_size,
                "num_features": self.num_features,
                "config": {
                    "embedding_dim": self.config.embedding_dim,
                    "hidden_dim": self.config.hidden_dim,
                    "latent_dim": self.config.latent_dim,
                    "num_layers": self.config.num_layers,
                    "epochs": self.config.epochs,
                    "batch_size": self.config.batch_size,
                    "learning_rate": self.config.learning_rate,
                },
            }, f, indent=2)

        return out_path

    @classmethod
    def load(cls, model_dir: str | Path) -> LSTMSequenceAutoencoder:
        """Load serialized model artifact."""
        path = Path(model_dir)
        meta_file = path / "metadata.json" if (path / "metadata.json").exists() else path / "lstm_sequence_autoencoder" / "metadata.json"
        weight_file = path / "model.pt" if (path / "model.pt").exists() else path / "lstm_sequence_autoencoder" / "model.pt"

        with open(meta_file, "r", encoding="utf-8") as f:
            meta = json.load(f)

        cfg_data = meta["config"]
        config = LSTMAutoencoderConfig(
            embedding_dim=cfg_data["embedding_dim"],
            hidden_dim=cfg_data["hidden_dim"],
            latent_dim=cfg_data["latent_dim"],
            num_layers=cfg_data["num_layers"],
            epochs=cfg_data["epochs"],
            batch_size=cfg_data["batch_size"],
            learning_rate=cfg_data["learning_rate"],
        )

        instance = cls(
            vocab_size=meta["vocab_size"],
            num_features=meta["num_features"],
            config=config,
            version=meta.get("version", "1.0"),
        )
        instance.network = LSTMAutoencoderNetwork(
            vocab_size=instance.vocab_size,
            num_features=instance.num_features,
            config=instance.config,
        ).to(instance.device)
        instance.network.load_state_dict(torch.load(weight_file, map_location=instance.device))
        instance.network.eval()
        instance.is_fitted = True
        return instance
