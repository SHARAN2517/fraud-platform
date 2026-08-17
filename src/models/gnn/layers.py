"""Heterogeneous Graph Neural Network message passing layers."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class HeteroGraphSAGELayer(nn.Module):
    """Inductive Heterogeneous GraphSAGE message passing layer with relation-specific weight matrices."""

    def __init__(
        self,
        in_dims: Dict[str, int],  # Map node_type -> input feature dimension
        out_dim: int,
        relations: List[Tuple[str, str, str]],  # [(src_type, rel_type, dst_type)]
        dropout: float = 0.20,
        activation: str = "relu",
    ) -> None:
        super().__init__()
        self.in_dims = in_dims
        self.out_dim = out_dim
        self.relations = relations
        self.dropout = nn.Dropout(dropout)
        self.activation_fn = getattr(F, activation) if hasattr(F, activation) else F.relu

        # Relation-specific message projection matrices: src_dim -> out_dim
        self.rel_linears = nn.ModuleDict()
        for src_type, rel_type, dst_type in relations:
            rel_name = f"{src_type}__{rel_type}__{dst_type}"
            self.rel_linears[rel_name] = nn.Linear(in_dims[src_type], out_dim, bias=False)

        # Target node update linears: in_dims[dst_type] + out_dim -> out_dim
        self.update_linears = nn.ModuleDict()
        self.layer_norms = nn.ModuleDict()
        for node_type in in_dims:
            self.update_linears[node_type] = nn.Linear(in_dims[node_type] + out_dim, out_dim)
            self.layer_norms[node_type] = nn.LayerNorm(out_dim)

    def forward(
        self,
        x_dict: Dict[str, torch.Tensor],
        edge_indices: Dict[Tuple[str, str, str], torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        """Perform heterogeneous neighborhood message aggregation."""
        # 1. Collect incoming messages per target node type
        messages: Dict[str, List[torch.Tensor]] = {node_type: [] for node_type in self.in_dims}

        for (src_type, rel_type, dst_type), edge_index in edge_indices.items():
            rel_name = f"{src_type}__{rel_type}__{dst_type}"
            if rel_name not in self.rel_linears or edge_index.shape[1] == 0:
                continue

            src_x = x_dict[src_type]
            dst_x = x_dict[dst_type]
            num_dst = dst_x.shape[0]

            src_idx = edge_index[0]
            dst_idx = edge_index[1]

            # Transform source node features with relation matrix
            h_src = self.rel_linears[rel_name](src_x[src_idx])  # Shape: [E, out_dim]

            # Aggregate messages into destination nodes using scatter mean
            msg_agg = torch.zeros((num_dst, self.out_dim), dtype=torch.float32, device=src_x.device)
            msg_counts = torch.zeros((num_dst, 1), dtype=torch.float32, device=src_x.device)

            msg_agg.index_add_(0, dst_idx, h_src)
            ones = torch.ones((h_src.shape[0], 1), dtype=torch.float32, device=src_x.device)
            msg_counts.index_add_(0, dst_idx, ones)

            msg_mean = msg_agg / torch.clamp(msg_counts, min=1.0)
            messages[dst_type].append(msg_mean)

        # 2. Update representations for all node types
        out_dict: Dict[str, torch.Tensor] = {}
        for node_type, h_self in x_dict.items():
            type_msgs = messages[node_type]
            if type_msgs:
                combined_msgs = torch.stack(type_msgs, dim=0).mean(dim=0)
            else:
                combined_msgs = torch.zeros((h_self.shape[0], self.out_dim), dtype=torch.float32, device=h_self.device)

            # Concatenate self representation with aggregated neighbor messages
            cat_feat = torch.cat([h_self, combined_msgs], dim=1)
            h_out = self.update_linears[node_type](cat_feat)
            h_out = self.layer_norms[node_type](h_out)
            h_out = self.activation_fn(h_out)
            h_out = self.dropout(h_out)
            out_dict[node_type] = h_out

        return out_dict


class HeteroGATLayer(nn.Module):
    """Heterogeneous Graph Attention (GAT) message passing layer with multi-head attention."""

    def __init__(
        self,
        in_dims: Dict[str, int],
        out_dim: int,
        relations: List[Tuple[str, str, str]],
        num_heads: int = 4,
        dropout: float = 0.20,
    ) -> None:
        super().__init__()
        self.in_dims = in_dims
        self.out_dim = out_dim
        self.num_heads = num_heads
        self.head_dim = out_dim // num_heads
        self.relations = relations
        self.dropout = nn.Dropout(dropout)
        self.leaky_relu = nn.LeakyReLU(0.2)

        # Relation projections
        self.rel_projections = nn.ModuleDict()
        self.att_weights = nn.ParameterDict()
        for src_type, rel_type, dst_type in relations:
            rel_name = f"{src_type}__{rel_type}__{dst_type}"
            self.rel_projections[rel_name] = nn.Linear(in_dims[src_type], out_dim, bias=False)
            self.att_weights[rel_name] = nn.Parameter(torch.empty((1, num_heads, self.head_dim)))
            nn.init.xavier_uniform_(self.att_weights[rel_name])

        self.update_linears = nn.ModuleDict()
        self.layer_norms = nn.ModuleDict()
        for node_type in in_dims:
            self.update_linears[node_type] = nn.Linear(in_dims[node_type] + out_dim, out_dim)
            self.layer_norms[node_type] = nn.LayerNorm(out_dim)

    def forward(
        self,
        x_dict: Dict[str, torch.Tensor],
        edge_indices: Dict[Tuple[str, str, str], torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        """Perform heterogeneous attention aggregation."""
        messages: Dict[str, List[torch.Tensor]] = {node_type: [] for node_type in self.in_dims}

        for (src_type, rel_type, dst_type), edge_index in edge_indices.items():
            rel_name = f"{src_type}__{rel_type}__{dst_type}"
            if rel_name not in self.rel_projections or edge_index.shape[1] == 0:
                continue

            src_x = x_dict[src_type]
            dst_x = x_dict[dst_type]
            num_dst = dst_x.shape[0]

            src_idx = edge_index[0]
            dst_idx = edge_index[1]

            # Projected source features: [E, num_heads, head_dim]
            h_src = self.rel_projections[rel_name](src_x[src_idx]).view(-1, self.num_heads, self.head_dim)
            att = (h_src * self.att_weights[rel_name]).sum(dim=-1)  # [E, num_heads]
            alpha = self.leaky_relu(att)
            alpha = torch.softmax(alpha, dim=0).unsqueeze(-1)  # [E, num_heads, 1]

            weighted_msg = (h_src * alpha).view(-1, self.out_dim)

            msg_agg = torch.zeros((num_dst, self.out_dim), dtype=torch.float32, device=src_x.device)
            msg_agg.index_add_(0, dst_idx, weighted_msg)
            messages[dst_type].append(msg_agg)

        out_dict: Dict[str, torch.Tensor] = {}
        for node_type, h_self in x_dict.items():
            type_msgs = messages[node_type]
            if type_msgs:
                combined_msgs = torch.stack(type_msgs, dim=0).mean(dim=0)
            else:
                combined_msgs = torch.zeros((h_self.shape[0], self.out_dim), dtype=torch.float32, device=h_self.device)

            cat_feat = torch.cat([h_self, combined_msgs], dim=1)
            h_out = self.update_linears[node_type](cat_feat)
            h_out = self.layer_norms[node_type](h_out)
            h_out = F.elu(h_out)
            h_out = self.dropout(h_out)
            out_dict[node_type] = h_out

        return out_dict
