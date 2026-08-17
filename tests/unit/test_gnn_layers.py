"""Unit tests for Heterogeneous GraphSAGE and GAT message passing layers."""

import pytest
import torch

from src.models.gnn.config import GNNArchitectureConfig
from src.models.gnn.layers import HeteroGATLayer, HeteroGraphSAGELayer
from src.models.gnn.model import PointInTimeHeteroGNN


def test_hetero_graphsage_and_gat_forward_pass():
    """Verify forward propagation shape across GraphSAGE and GAT layers."""
    in_dims = {"Account": 4, "Device": 5}
    relations = [("Account", "USED_DEVICE", "Device"), ("Device", "USED_BY", "Account")]
    out_dim = 16

    sage_layer = HeteroGraphSAGELayer(in_dims=in_dims, out_dim=out_dim, relations=relations)
    gat_layer = HeteroGATLayer(in_dims=in_dims, out_dim=out_dim, relations=relations, num_heads=2)

    x_dict = {
        "Account": torch.randn(3, 4),
        "Device": torch.randn(2, 5),
    }
    edge_indices = {
        ("Account", "USED_DEVICE", "Device"): torch.tensor([[0, 1, 2], [0, 0, 1]], dtype=torch.long),
        ("Device", "USED_BY", "Account"): torch.tensor([[0, 0, 1], [0, 1, 2]], dtype=torch.long),
    }

    out_sage = sage_layer(x_dict, edge_indices)
    assert out_sage["Account"].shape == (3, out_dim)
    assert out_sage["Device"].shape == (2, out_dim)

    out_gat = gat_layer(x_dict, edge_indices)
    assert out_gat["Account"].shape == (3, out_dim)
    assert out_gat["Device"].shape == (2, out_dim)
