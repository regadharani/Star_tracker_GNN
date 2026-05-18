"""
Module 6 — Star Pattern Matching (GNN Identifier)

Alternative to Module 5 (Triangle Match). Uses a Graph Neural Network (GAT)
to classify detected star vectors into Hipparcos catalogue IDs.
"""

import os
import torch
import logging
import numpy as np
from itertools import combinations
import sys

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from catalogue.catalogue_utils import angular_distance
from modules.m5_triangle_match import StarMatch

# Try to import torch_geometric
try:
    from torch_geometric.data import Data
    import torch_geometric.transforms as T
except ImportError:
    pass

logger = logging.getLogger(__name__)

def build_star_graph(star_vectors, k=10):
    """
    Builds a PyTorch Geometric Data object from detected star vectors.
    Nodes: Stars
    Node Features: Sorted angular distances to K-nearest neighbors
    Edges: Fully connected (or k-NN)
    Edge Features: Angular distance between nodes
    """
    n_stars = len(star_vectors)
    body_vecs = np.array([s.body_vector for s in star_vectors])
    
    # Compute all pairwise angular distances
    dist_matrix = np.zeros((n_stars, n_stars))
    for i in range(n_stars):
        for j in range(i + 1, n_stars):
            d = angular_distance(body_vecs[i], body_vecs[j])
            dist_matrix[i, j] = d
            dist_matrix[j, i] = d

    # Node features: sorted distances to K-nearest neighbors
    # (If n_stars <= k, pad with zeros)
    node_features = []
    actual_k = min(k, n_stars - 1)
    
    for i in range(n_stars):
        dists = dist_matrix[i].copy()
        dists.sort() # First element is 0 (distance to self)
        nearest = dists[1:actual_k+1].tolist()
        
        # Pad with 0s if less than K neighbors
        if len(nearest) < k:
            nearest.extend([0.0] * (k - len(nearest)))
        
        node_features.append(nearest)

    x = torch.tensor(node_features, dtype=torch.float)

    # Fully connected graph for edges (excluding self-loops)
    edge_index_list = []
    edge_attr_list = []
    
    for i in range(n_stars):
        for j in range(n_stars):
            if i != j:
                edge_index_list.append([i, j])
                edge_attr_list.append([dist_matrix[i, j]])
                
    edge_index = torch.tensor(edge_index_list, dtype=torch.long).t().contiguous()
    edge_attr = torch.tensor(edge_attr_list, dtype=torch.float)

    data = Data(x=x, edge_index=edge_index, edge_attr=edge_attr)
    return data, dist_matrix


def match_stars_gnn(star_vectors, catalogue, model_path=None):
    """
    Matches stars using the trained GNN model.
    Matches the interface of `match_stars` from Module 5.
    """
    n_stars = len(star_vectors)
    if n_stars < config.MIN_STARS_FOR_MATCH:
        logger.warning(f"Only {n_stars} stars, need >= {config.MIN_STARS_FOR_MATCH}")
        return [], False

    # Take the top N stars
    n_use = min(n_stars, config.TRIANGLE_TOP_N_STARS)
    selected = star_vectors[:n_use]
    
    # Load model
    if model_path is None:
        model_path = os.path.join(config.MODELS_DIR, "gnn_model.pth")
        
    if not os.path.exists(model_path):
        logger.error(f"GNN model not found at {model_path}. Please train it first.")
        return [], False

    from modules.gnn_model import StarGAT
    num_catalogue_stars = len(catalogue['hip_ids'])
    
    # Initialize and load model
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = StarGAT(num_classes=num_catalogue_stars, in_channels=10).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    # Build Graph
    data, dist_matrix = build_star_graph(selected, k=10)
    data = data.to(device)

    logger.info(f"Running GNN inference on graph with {n_use} nodes...")

    # Inference
    with torch.no_grad():
        logits = model(data)
        probs = torch.softmax(logits, dim=1)
        
        # Get top prediction for each node
        max_probs, preds = torch.max(probs, dim=1)
        
    matches = []
    
    # Verification and confidence thresholding
    confidence_threshold = 0.5
    for i in range(n_use):
        conf = max_probs[i].item()
        cat_idx = preds[i].item()
        
        if conf > confidence_threshold:
            hip_id = int(catalogue['hip_ids'][cat_idx])
            
            matches.append(StarMatch(
                star_index=i,
                hip_id=hip_id,
                catalogue_index=cat_idx,
                confidence=conf,
                vote_count=int(conf * 100) # Dummy vote count based on confidence
            ))
            
            logger.info(f"  Det#{i} -> HIP {hip_id} (confidence={conf:.3f})")

    success = len(matches) >= config.QUEST_MIN_MATCHES
    
    if not success:
        logger.warning(f"GNN only found {len(matches)} confident matches. Need {config.QUEST_MIN_MATCHES}.")
        
    return matches, success
