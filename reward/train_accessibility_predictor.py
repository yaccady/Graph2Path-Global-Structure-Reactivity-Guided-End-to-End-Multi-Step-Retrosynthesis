import os
import sys

# --- Workaround for OMP: Error #15 ---
# This line must be before any imports from numpy, scipy, torch, etc.

import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import random_split
from torch_geometric.loader import DataLoader
from torch_geometric.nn import global_mean_pool
from sklearn.model_selection import train_test_split
from tqdm import tqdm
import numpy as np

# --- Step 1: Add project root to Python path for cross-directory imports ---
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

try:
    from graph2path.models.chemical_gat import ChemicalGATEncoder
    from graph2path.utils.g2e_mol_features import get_atom_features, get_bond_features
except ImportError as e:
    print("Error: Could not import Graph2Path modules.")
    print("Run this script from the Graph2Path repository root.")
    print(f"Original error: {e}")
    sys.exit(1)

# --- Step 2: Graph conversion consistent with the main Graph2Path encoder ---
from rdkit import Chem
from torch_geometric.data import Data

def smiles_to_pyg_graph(smiles: str):
    """
    Converts a SMILES string into a torch_geometric.data.Data object.
    This function is copied from the main project to ensure consistency.
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None

    # Get node features
    atom_features = [get_atom_features(atom, electronegativity_map=None)[0] for atom in mol.GetAtoms()]
    x_cat = torch.tensor(atom_features, dtype=torch.long)

    # Get edge features and edge index
    edge_indices = []
    edge_features = []
    for bond in mol.GetBonds():
        i = bond.GetBeginAtomIdx()
        j = bond.GetEndAtomIdx()
        
        edge_indices.append((i, j))
        edge_indices.append((j, i))
        
        bond_feats = get_bond_features(bond, bond_energy_map=None)[0]
        edge_features.append(bond_feats)
        edge_features.append(bond_feats)
    
    if not edge_indices: # Handle single-atom molecules
        edge_index = torch.empty((2, 0), dtype=torch.long)
        edge_attr_cat = torch.empty((0, 4), dtype=torch.long)
    else:
        edge_index = torch.tensor(edge_indices, dtype=torch.long).t().contiguous()
        edge_attr_cat = torch.tensor(edge_features, dtype=torch.long)
    
    # NOTE: The main project's GNN does not use edge_attr, but we include it
    # for completeness, matching the data.py implementation.
    graph_obj = Data(
        x_cat=x_cat,
        edge_index=edge_index,
        edge_attr_cat=edge_attr_cat,
        smiles=smiles,
    )
    
    return graph_obj

# --- Step 3: Define the Accessibility Prediction Model ---
class AccessibilityPredictor(nn.Module):
    """
    A model to predict molecular accessibility score.
    It uses a GNN encoder followed by a regression head.
    """
    def __init__(self, gnn_hidden_size=256, gnn_depth=3):
        super().__init__()
        # Use the same GNN encoder as the main model for compatibility
        self.gnn_encoder = ChemicalGATEncoder(
            hidden_size=gnn_hidden_size,
            depth=gnn_depth,
            heads=4,
            atom_cont_dim=0,
            edge_cont_dim=0,
        )
        
        # A simple MLP regression head to predict a single score
        self.regression_head = nn.Sequential(
            nn.Linear(gnn_hidden_size, gnn_hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(gnn_hidden_size // 2, 1),
            nn.Sigmoid()  # Ensures the output is between 0 and 1
        )

    def forward(self, data):
        """
        Forward pass for the model.
        'data' is a PyTorch Geometric Batch object.
        """
        # Get node-level embeddings from the GNN
        node_embeddings = self.gnn_encoder(
            data.x_cat,
            data.edge_index,
            data.edge_attr_cat,
            None,
            None,
        )
        
        # Aggregate node embeddings to get a single graph-level embedding
        graph_embedding = global_mean_pool(node_embeddings, data.batch)
        
        # Pass the graph embedding through the regression head
        score = self.regression_head(graph_embedding)
        
        return score.squeeze(-1) # Remove last dimension to get a 1D tensor of scores

# --- Step 3: NEW Accuracy Calculation Function ---
def calculate_accuracy(predictions, targets, threshold=0.25):
    """
    Calculates the 'accuracy' based on a tolerance threshold.
    A prediction is considered 'accurate' if the absolute difference
    between the prediction and target is within the threshold.
    """
    with torch.no_grad():
        absolute_error = torch.abs(predictions - targets)
        correct_predictions = (absolute_error <= threshold).sum().item()
        accuracy = correct_predictions / len(targets)
    return accuracy

# --- Step 4: Create a custom PyTorch Geometric Dataset ---
class MoleculeDataset(torch.utils.data.Dataset):
    """
    Custom dataset to load SMILES and scores from the CSV and convert SMILES to graphs.
    """
    def __init__(self, df):
        self.df = df
        self.graphs = self._preprocess()

    def _preprocess(self):
        graphs = []
        for _, row in tqdm(self.df.iterrows(), total=len(self.df), desc="Preprocessing SMILES to graphs"):
            smiles = row['SMILES']
            score = row['accessibility_score']
            try:
                # --- CORRECTED FUNCTION CALL ---
                graph = smiles_to_pyg_graph(smiles)
                if graph is not None:
                    graph.y = torch.tensor([score], dtype=torch.float)
                    graphs.append(graph)
            except Exception:
                # Silently ignore SMILES that fail to process
                continue
        return graphs

    def __len__(self):
        return len(self.graphs)

    def __getitem__(self, idx):
        return self.graphs[idx]


# --- Step 4: Main Training Function ---
def train():
    """
    Main function to run the training and validation process.
    """
    # --- Configuration ---
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    csv_path = "reward/accessibility_dataset.csv"
    model_save_path = "reward/accessibility_predictor.pth"
    
    # Hyperparameters
    learning_rate = 1e-4
    batch_size = 64
    num_epochs = 40
    test_size = 0.1 # 10% for validation, 10% for test
    
    # --- Data Loading and Splitting ---
    print(f"Loading and preprocessing data from {csv_path}...")
    full_df = pd.read_csv(csv_path)
    dataset = MoleculeDataset(full_df)
    
    if len(dataset) == 0:
        print("Dataset is empty after preprocessing. Cannot train.")
        return

    # Split into train+validation and test sets
    train_val_size = int((1.0 - test_size) * len(dataset))
    test_size_actual = len(dataset) - train_val_size
    train_val_dataset, test_dataset = random_split(dataset, [train_val_size, test_size_actual])

    # Split train+validation into train and validation sets
    train_size = int((1.0 - test_size) * len(train_val_dataset))
    val_size = len(train_val_dataset) - train_size
    train_dataset, val_dataset = random_split(train_val_dataset, [train_size, val_size])

    print(f"Dataset split: {len(train_dataset)} training, {len(val_dataset)} validation, {len(test_dataset)} test samples.")

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    # --- Model, Loss, and Optimizer Initialization ---
    model = AccessibilityPredictor().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    criterion = nn.MSELoss() # Mean Squared Error is suitable for regression
    
    best_val_loss = float('inf')

    # --- Training and Validation Loop ---
    print("\nStarting training...")
    for epoch in range(num_epochs):
        # Training phase
        model.train()
        total_train_loss = 0
        all_train_preds = []
        all_train_targets = []
        for batch in tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs} [Train]"):
            batch = batch.to(device)
            optimizer.zero_grad()
            predictions = model(batch)
            loss = criterion(predictions, batch.y)
            loss.backward()
            optimizer.step()
            total_train_loss += loss.item()
            all_train_preds.append(predictions)
            all_train_targets.append(batch.y)
        
        avg_train_loss = total_train_loss / len(train_loader)
        train_accuracy = calculate_accuracy(torch.cat(all_train_preds), torch.cat(all_train_targets))

        # Validation phase
        model.eval()
        total_val_loss = 0
        all_val_preds = []
        all_val_targets = []
        with torch.no_grad():
            for batch in tqdm(val_loader, desc=f"Epoch {epoch+1}/{num_epochs} [Val]  "):
                batch = batch.to(device)
                predictions = model(batch)
                loss = criterion(predictions, batch.y)
                total_val_loss += loss.item()
                all_val_preds.append(predictions)
                all_val_targets.append(batch.y)

        avg_val_loss = total_val_loss / len(val_loader)
        val_accuracy = calculate_accuracy(torch.cat(all_val_preds), torch.cat(all_val_targets))

        print(f"Epoch {epoch+1}/{num_epochs} | Train Loss: {avg_train_loss:.6f} | Val Loss: {avg_val_loss:.6f} | Train Acc: {train_accuracy:.4f} | Val Acc: {val_accuracy:.4f}")

        # Save the best model
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save(model.state_dict(), model_save_path)
            print(f"  -> New best model saved to {model_save_path} (Val Loss: {best_val_loss:.6f})")

    # --- Final Evaluation on Test Set ---
    print("\nTraining finished. Evaluating on the test set...")
    model.load_state_dict(torch.load(model_save_path))
    model.eval()
    total_test_loss = 0
    all_test_preds = []
    all_test_targets = []
    with torch.no_grad():
        for batch in tqdm(test_loader, desc="Testing"):
            batch = batch.to(device)
            predictions = model(batch)
            loss = criterion(predictions, batch.y)
            total_test_loss += loss.item()
            all_test_preds.append(predictions)
            all_test_targets.append(batch.y)
    
    avg_test_loss = total_test_loss / len(test_loader)
    test_accuracy = calculate_accuracy(torch.cat(all_test_preds), torch.cat(all_test_targets))
    print(f"\nFinal Test MSE Loss: {avg_test_loss:.6f} | Final Test Accuracy (threshold=0.1): {test_accuracy:.4f}")


if __name__ == "__main__":
    train()
