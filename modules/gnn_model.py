"""
Graph Neural Network Model for Star Identification.
Implements a lightweight EdgeConv-style architecture.
"""

import torch
import torch.nn.functional as F
from torch.nn import Sequential, Linear, ReLU

# Try to import torch_geometric, fail gracefully if not installed yet
try:
    from torch_geometric.nn import GATv2Conv
except ImportError:
    # Dummy class so the file can still be parsed if torch-geometric is missing
    class GATv2Conv(torch.nn.Module):
        pass

class StarGAT(torch.nn.Module):
    """
    2-Layer Graph Attention Network (GAT) for Star Pattern Classification.
    Inspired by the SIGNN (Star Identification via Graph Neural Network) framework.
    """
    def __init__(self, num_classes, in_channels=10, hidden_dim=64, heads=4):
        super().__init__()
        # in_channels is the number of initial node features (e.g., distances to K nearest neighbors)
        # edge_dim is 1 for the angular distance
        self.conv1 = GATv2Conv(
            in_channels=in_channels, 
            out_channels=hidden_dim, 
            heads=heads, 
            edge_dim=1,
            concat=True  # Concatenate the output of multiple heads
        )
        
        self.conv2 = GATv2Conv(
            in_channels=hidden_dim * heads, 
            out_channels=hidden_dim, 
            heads=heads, 
            edge_dim=1,
            concat=False  # Average the heads for the final node representation
        )
        
        self.classifier = Sequential(
            Linear(hidden_dim, hidden_dim),
            ReLU(),
            Linear(hidden_dim, num_classes)
        )

    def forward(self, data):
        x, edge_index, edge_attr = data.x, data.edge_index, data.edge_attr
        
        x = self.conv1(x, edge_index, edge_attr)
        x = F.elu(x) # ELU is standard for GAT
        
        x = self.conv2(x, edge_index, edge_attr)
        x = F.elu(x)
        
        out = self.classifier(x)  # [N, num_classes]
        return out
