"""
Training script for the StarGAT Graph Neural Network.
This script can be run locally or uploaded to Google Colab.
"""

import os
import time
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np

# Adjust imports to work if running inside the project or standalone in Colab
try:
    import config
    from catalogue.hipparcos import load_catalogue
    from modules.gnn_model import StarGAT
    from modules.m6_gnn_match import build_star_graph
    from camera.camera_model import StarTrackerCamera
    from catalogue.catalogue_utils import pointing_to_quaternion, quaternion_to_rotation_matrix
except ImportError:
    print("Please run this script from the root of the star-tracker-GNN-model- repository.")
    exit(1)

# Ensure models directory exists
os.makedirs(config.MODELS_DIR, exist_ok=True)

class SyntheticStarGraphDataset(Dataset):
    """
    Generates synthetic star FOV graphs on-the-fly for training.
    """
    def __init__(self, catalogue, camera, num_samples=10000, k=10, 
                 noise_std=0.0005, drop_prob=0.1, add_false_prob=0.1):
        self.catalogue = catalogue
        self.camera = camera
        self.num_samples = num_samples
        self.k = k
        self.noise_std = noise_std
        self.drop_prob = drop_prob
        self.add_false_prob = add_false_prob
        
        self.num_catalogue_stars = len(catalogue['hip_ids'])

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        # Generate random pointing
        ra = np.random.uniform(0, 360)
        dec = np.random.uniform(-90, 90)
        roll = np.random.uniform(0, 360)
        
        q = pointing_to_quaternion(ra, dec, roll)
        
        # Get true stars in FOV
        vis = self.camera.get_visible_catalogue_stars(self.catalogue, q)
        
        # If too few stars, just return a dummy or retry (simplified here)
        n_vis = len(vis['hip_ids'])
        if n_vis < 5:
            # Recursive retry for simplicity in this dataset generator
            return self.__getitem__((idx + 1) % self.num_samples)
            
        # Data augmentation
        # 1. Positional Noise (centroiding errors)
        # 2. Star Dropout (occlusion)
        
        keep_mask = np.random.rand(n_vis) > self.drop_prob
        if keep_mask.sum() < 4: 
            keep_mask[:] = True # Ensure at least 4 stars
            
        # We need to create mock "detected stars" objects that have a body_vector
        class MockStar:
            def __init__(self, body_vector, cat_idx=None):
                self.body_vector = body_vector
                self.cat_idx = cat_idx

        mock_stars = []
        labels = []
        
        R = quaternion_to_rotation_matrix(q)
        
        for i in range(n_vis):
            if keep_mask[i]:
                # True inertial vector
                inertial_vec = vis['inertial_vectors'][i]
                
                # Perfect body vector
                body_vec = R @ inertial_vec
                
                # Add noise
                noise = np.random.normal(0, self.noise_std, 3)
                body_vec_noisy = body_vec + noise
                body_vec_noisy /= np.linalg.norm(body_vec_noisy)
                
                cat_idx = vis['catalogue_indices'][i]
                mock_stars.append(MockStar(body_vec_noisy, cat_idx))
                labels.append(cat_idx)
                
        # 3. Add False Stars (Clutter) - Not implemented in this basic version 
        # to keep the classification target clean (unless we add a "noise" class).
                
        # Build the graph using the function from m6
        data, _ = build_star_graph(mock_stars, k=self.k)
        
        # Add labels to the data object
        data.y = torch.tensor(labels, dtype=torch.long)
        
        return data

# Custom collate function since graph sizes vary
def collate_graphs(batch):
    from torch_geometric.data import Batch
    return Batch.from_data_list(batch)

def train_model():
    print("Loading catalogue...")
    catalogue = load_catalogue(config.CATALOGUE_FILE)
    camera = StarTrackerCamera()
    
    num_classes = len(catalogue['hip_ids'])
    print(f"Total classes (Catalogue Stars): {num_classes}")
    
    # Hyperparameters
    batch_size = 16
    num_epochs = 10
    learning_rate = 0.001
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    model = StarGAT(num_classes=num_classes, in_channels=10).to(device)
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    criterion = nn.CrossEntropyLoss()
    
    print("Initializing dataset...")
    # Generate 10,000 FOVs per epoch (faster but still robust)
    train_dataset = SyntheticStarGraphDataset(catalogue, camera, num_samples=10000)
    
    try:
        from torch.utils.data import DataLoader as TorchDataLoader
        # In torch_geometric, it's better to use their DataLoader, but we can use collate
        from torch_geometric.loader import DataLoader
        train_loader = DataLoader(
            train_dataset, 
            batch_size=batch_size, 
            shuffle=True, 
            num_workers=0, 
            pin_memory=True if device.type == 'cuda' else False
        )
    except ImportError:
        print("torch_geometric.loader not found. Make sure PyTorch Geometric is fully installed.")
        return

    print("Starting training...")
    
    for epoch in range(num_epochs):
        model.train()
        total_loss = 0
        correct = 0
        total_nodes = 0
        
        start_time = time.time()
        
        from tqdm import tqdm
        
        for batch in tqdm(train_loader, desc=f"Epoch {epoch+1:02d}/{num_epochs}"):
            batch = batch.to(device)
            optimizer.zero_grad()
            
            out = model(batch)
            loss = criterion(out, batch.y)
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item() * batch.num_graphs
            
            pred = out.argmax(dim=1)
            correct += int((pred == batch.y).sum())
            total_nodes += batch.num_nodes
            
        epoch_time = time.time() - start_time
        train_acc = correct / total_nodes
        
        print(f"Epoch {epoch+1:02d}/{num_epochs} | Loss: {total_loss/len(train_dataset):.4f} | Acc: {train_acc:.4f} | Time: {epoch_time:.2f}s")
        
    model_save_path = os.path.join(config.MODELS_DIR, "gnn_model.pth")
    torch.save(model.state_dict(), model_save_path)
    print(f"Training complete. Model saved to {model_save_path}")

if __name__ == "__main__":
    train_model()
