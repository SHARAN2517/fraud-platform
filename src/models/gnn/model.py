"""Point-in-Time Heterogeneous Graph Neural Network models and classification heads."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.gnn.config import GNNArchitectureConfig
from src.models.gnn.dataset import HeteroGraphSnapshot
from src.models.gnn.layers import HeteroGATLayer, HeteroGraphSAGELayer


class PointInTimeHeteroGNN(nn.Module):
    """Point-in-Time Heterogeneous GNN with inductive node embedding and fraud prediction heads."""

    def __init__(
        self,
        node_in_dims: Dict[str, int],
        relations: List[Tuple[str, str, str]],
        config: GNNArchitectureConfig | None = None,
        model_type: str = "graphsage",  # "graphsage" or "gat"
        num_context_features: int = 0,
    ) -> None:
        super().__init__()
        self.node_in_dims = node_in_dims
        self.relations = relations
        self.config = config or GNNArchitectureConfig()
        self.model_type = model_type.lower()
        self.num_context_features = num_context_features
        emb_dim = self.config.embedding_dim

        # Layer 1: Input dimensions -> embedding_dim
        if self.model_type == "gat":
            self.layer1 = HeteroGATLayer(
                in_dims=node_in_dims,
                out_dim=emb_dim,
                relations=relations,
                num_heads=self.config.num_heads,
                dropout=self.config.dropout,
            )
        else:
            self.layer1 = HeteroGraphSAGELayer(
                in_dims=node_in_dims,
                out_dim=emb_dim,
                relations=relations,
                dropout=self.config.dropout,
                activation=self.config.activation,
            )

        # Layer 2: embedding_dim -> embedding_dim
        l2_dims = {nt: emb_dim for nt in node_in_dims}
        if self.model_type == "gat":
            self.layer2 = HeteroGATLayer(
                in_dims=l2_dims,
                out_dim=emb_dim,
                relations=relations,
                num_heads=self.config.num_heads,
                dropout=self.config.dropout,
            )
        else:
            self.layer2 = HeteroGraphSAGELayer(
                in_dims=l2_dims,
                out_dim=emb_dim,
                relations=relations,
                dropout=self.config.dropout,
                activation=self.config.activation,
            )

        # Pure Graph Fraud Classification Head (Account Embedding -> Fraud Probability)
        self.graph_classifier = nn.Sequential(
            nn.Linear(emb_dim, 32),
            nn.ReLU(),
            nn.Dropout(self.config.dropout),
            nn.Linear(32, 1),
        )

        # Multimodal Fraud Classification Head (Account Embedding + Transaction Context -> Fraud Probability)
        if num_context_features > 0:
            self.multimodal_classifier = nn.Sequential(
                nn.Linear(emb_dim + num_context_features, 64),
                nn.ReLU(),
                nn.Dropout(self.config.dropout),
                nn.Linear(64, 32),
                nn.ReLU(),
                nn.Linear(32, 1),
            )
        else:
            self.multimodal_classifier = None

    def encode_nodes(
        self,
        snapshot: HeteroGraphSnapshot,
    ) -> Dict[str, torch.Tensor]:
        """Compute inductive node embeddings for all active entities in point-in-time snapshot."""
        x_dict = {
            "Account": snapshot.node_features.account_features,
            "Device": snapshot.node_features.device_features,
            "Address": snapshot.node_features.address_features,
            "PaymentToken": snapshot.node_features.token_features,
            "Merchant": snapshot.node_features.merchant_features,
        }

        # Forward through GNN layers
        h1 = self.layer1(x_dict, snapshot.edge_indices)
        h2 = self.layer2(h1, snapshot.edge_indices)
        return h2

    def forward_graph_only(
        self,
        account_embeddings: torch.Tensor,
    ) -> torch.Tensor:
        """Predict fraud logits from account embeddings."""
        return self.graph_classifier(account_embeddings).squeeze(-1)

    def forward_multimodal(
        self,
        account_embeddings: torch.Tensor,
        context_features: torch.Tensor,
    ) -> torch.Tensor:
        """Predict fraud logits from account embeddings + transaction context features."""
        if self.multimodal_classifier is None:
            raise ValueError("Multimodal classifier not initialized (num_context_features == 0)!")
        cat_inputs = torch.cat([account_embeddings, context_features], dim=1)
        return self.multimodal_classifier(cat_inputs).squeeze(-1)

    def save(self, output_path: str | Path, metadata: Dict[str, Any] | None = None) -> Path:
        """Serialize model weights and metadata to disk."""
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)

        torch.save({
            "state_dict": self.state_dict(),
            "node_in_dims": self.node_in_dims,
            "relations": self.relations,
            "config": self.config,
            "model_type": self.model_type,
            "num_context_features": self.num_context_features,
        }, out)

        meta_file = out.parent / f"{out.stem}_metadata.json"
        with open(meta_file, "w", encoding="utf-8") as f:
            json.dump(metadata or {
                "model_type": self.model_type,
                "embedding_dim": self.config.embedding_dim,
                "num_layers": self.config.num_layers,
                "num_context_features": self.num_context_features,
            }, f, indent=2)

        return out

    @classmethod
    def load(cls, model_file: str | Path) -> PointInTimeHeteroGNN:
        """Load serialized model."""
        data = torch.load(model_file, map_location="cpu")
        model = cls(
            node_in_dims=data["node_in_dims"],
            relations=data["relations"],
            config=data["config"],
            model_type=data["model_type"],
            num_context_features=data["num_context_features"],
        )
        model.load_state_dict(data["state_dict"])
        return model
