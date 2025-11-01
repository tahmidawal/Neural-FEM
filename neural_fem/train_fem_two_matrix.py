#!/usr/bin/env python3
"""
Adapt the Two Matrix Dense Model for FEM Load Vector to Alpha Solution Mapping
Based on the successful spMV-ML two matrix architecture with 2x324 configuration
"""

import argparse
import os
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime
import json
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, TensorDataset


class FEM_TwoMatrix(nn.Module):
    """
    Two-matrix approach adapted for FEM: Alpha = W1 @ F @ W2^T
    Maps load vector F to solution alpha using two learnable matrices
    
    Based on the successful spMV-ML architecture but adapted for our 255-dimensional FEM problem
    """
    def __init__(self, vector_dim=255, matrix_shape=None):
        super().__init__()
        self.vector_dim = vector_dim
        
        # Find optimal matrix shape if not provided
        if matrix_shape is None:
            matrix_shape = self.find_optimal_shape(vector_dim)
        
        self.m, self.n = matrix_shape
        assert self.m * self.n == vector_dim, f"Matrix shape {matrix_shape} doesn't match vector dim {vector_dim}"
        
        print(f"Using matrix shape: {self.m} x {self.n} = {vector_dim}")
        
        # Two transformation matrices (similar to spMV-ML successful config)
        self.W1 = nn.Parameter(torch.randn(self.m, self.m) * 0.02)
        self.W2 = nn.Parameter(torch.randn(self.n, self.n) * 0.02)
        
        # Bias term
        self.bias = nn.Parameter(torch.zeros(vector_dim))
        
        self.total_params = self.m * self.m + self.n * self.n + vector_dim
        print(f"Total parameters: {self.total_params}")
        
    def find_optimal_shape(self, dim):
        """Find optimal matrix factorization similar to spMV-ML approach"""
        # Find factors of dim, prefer shapes similar to successful 2x324 ratio
        factors = []
        for i in range(1, int(np.sqrt(dim)) + 1):
            if dim % i == 0:
                factors.append((i, dim // i))
        
        # Prefer shapes with small first dimension (like 2x324 was successful)
        factors.sort(key=lambda x: x[0])
        
        print(f"Available matrix shapes for dim {dim}: {factors}")
        
        # Choose the first few factors (small m, large n)
        if len(factors) >= 2:
            return factors[1]  # Second smallest m
        else:
            return factors[0]
    
    def forward(self, x):
        """
        Forward pass: Alpha = W1 @ F @ W2^T + bias
        x: [batch, vector_dim] or [vector_dim] - load vectors F
        returns: [batch, vector_dim] or [vector_dim] - solution alpha
        """
        if x.dim() == 1:
            x = x.unsqueeze(0)
        
        batch_size = x.shape[0]
        
        # Reshape load vector to matrix [batch, m, n]
        F_matrix = x.view(batch_size, self.m, self.n)
        
        # Two matrix multiplications: W1 @ F @ W2^T
        # This is the key operation that worked so well in spMV-ML
        F_temp = torch.bmm(self.W1.unsqueeze(0).expand(batch_size, -1, -1), F_matrix)
        Alpha_matrix = torch.bmm(F_temp, self.W2.t().unsqueeze(0).expand(batch_size, -1, -1))
        
        # Reshape back to vector
        alpha = Alpha_matrix.view(batch_size, self.vector_dim)
        alpha = alpha + self.bias
        
        return alpha.squeeze() if batch_size == 1 else alpha


def load_fem_dataset(dataset_path):
    """Load the FEM dataset (handles both original and generalized formats)"""
    print(f"Loading FEM dataset from: {dataset_path}")
    data = np.load(dataset_path, allow_pickle=True)
    
    load_vectors = data['load_vectors']  # Input: F
    alpha_solutions = data['alpha_solutions']  # Output: alpha
    metadata = data['metadata'].item()
    
    # Check if this is the original sinusoidal dataset or generalized dataset
    if 'k1_values' in data:
        # Original sinusoidal dataset
        k1_values = data['k1_values']
        k2_values = data['k2_values']
        dataset_type = "sinusoidal"
        print(f"Dataset type: Original sinusoidal")
        print(f"  k1 range: [{np.min(k1_values)}, {np.max(k1_values)}]")
        print(f"  k2 range: [{np.min(k2_values)}, {np.max(k2_values)}]")
    else:
        # Generalized dataset
        k1_values = None
        k2_values = None
        dataset_type = "generalized"
        source_metadata = data['source_metadata']
        
        # Count function types
        type_counts = {}
        for meta in source_metadata:
            func_type = meta['type']
            type_counts[func_type] = type_counts.get(func_type, 0) + 1
        
        print(f"Dataset type: Generalized")
        print(f"  Function types: {list(type_counts.keys())}")
        for func_type, count in type_counts.items():
            percentage = (count / len(source_metadata)) * 100
            print(f"    {func_type}: {count} samples ({percentage:.1f}%)")
    
    print(f"Dataset loaded:")
    print(f"  Samples: {len(load_vectors)}")
    print(f"  Input dim (load vectors): {load_vectors.shape[1]}")
    print(f"  Output dim (alpha solutions): {alpha_solutions.shape[1]}")
    
    return load_vectors, alpha_solutions, k1_values, k2_values, metadata


def create_train_val_split(X, y, k1, k2, val_ratio=0.2, seed=42):
    """Create train/validation split (handles both original and generalized datasets)"""
    np.random.seed(seed)
    n_samples = len(X)
    indices = np.random.permutation(n_samples)
    
    n_val = int(n_samples * val_ratio)
    val_indices = indices[:n_val]
    train_indices = indices[n_val:]
    
    X_train, X_val = X[train_indices], X[val_indices]
    y_train, y_val = y[train_indices], y[val_indices]
    
    # Handle k1, k2 values (might be None for generalized dataset)
    if k1 is not None and k2 is not None:
        k1_train, k1_val = k1[train_indices], k1[val_indices]
        k2_train, k2_val = k2[train_indices], k2[val_indices]
    else:
        # For generalized dataset, create dummy values
        k1_train, k1_val = np.zeros(len(train_indices)), np.zeros(len(val_indices))
        k2_train, k2_val = np.zeros(len(train_indices)), np.zeros(len(val_indices))
    
    print(f"Train samples: {len(X_train)}")
    print(f"Validation samples: {len(X_val)}")
    
    return (X_train, y_train, k1_train, k2_train), (X_val, y_val, k1_val, k2_val)


def train_model(model, train_data, val_data, epochs=1000, lr=0.001, batch_size=32, device='cpu'):
    """Train the FEM two matrix model"""
    X_train, y_train, k1_train, k2_train = train_data
    X_val, y_val, k1_val, k2_val = val_data
    
    # Convert to tensors
    X_train = torch.FloatTensor(X_train).to(device)
    y_train = torch.FloatTensor(y_train).to(device)
    X_val = torch.FloatTensor(X_val).to(device)
    y_val = torch.FloatTensor(y_val).to(device)
    
    # Create data loaders
    train_dataset = TensorDataset(X_train, y_train)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    
    # Optimizer and scheduler (same as successful spMV-ML setup)
    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs)
    
    # Loss function
    criterion = nn.MSELoss()
    
    # Training history
    train_losses = []
    val_losses = []
    best_val_loss = float('inf')
    best_model_state = None
    
    print(f"\nStarting training for {epochs} epochs...")
    print(f"Device: {device}")
    print(f"Batch size: {batch_size}")
    print(f"Learning rate: {lr}")
    
    for epoch in range(epochs):
        # Training phase
        model.train()
        train_loss = 0.0
        
        for batch_X, batch_y in train_loader:
            optimizer.zero_grad()
            
            # Forward pass
            pred_y = model(batch_X)
            loss = criterion(pred_y, batch_y)
            
            # Backward pass
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
        
        train_loss /= len(train_loader)
        train_losses.append(train_loss)
        
        # Validation phase
        model.eval()
        with torch.no_grad():
            val_pred = model(X_val)
            val_loss = criterion(val_pred, y_val).item()
            val_losses.append(val_loss)
            
            # Save best model
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_model_state = model.state_dict().copy()
        
        # Update learning rate
        scheduler.step()
        
        # Print progress
        if (epoch + 1) % 100 == 0 or epoch == 0:
            print(f"Epoch {epoch+1:4d}/{epochs}: Train Loss = {train_loss:.6e}, Val Loss = {val_loss:.6e}")
    
    # Load best model
    model.load_state_dict(best_model_state)
    
    print(f"\nTraining completed!")
    print(f"Best validation loss: {best_val_loss:.6e}")
    
    return {
        'train_losses': train_losses,
        'val_losses': val_losses,
        'best_val_loss': best_val_loss,
        'final_train_loss': train_losses[-1]
    }


def evaluate_model(model, X_val, y_val, k1_val, k2_val, device='cpu'):
    """Evaluate model performance with detailed metrics"""
    model.eval()
    
    X_val = torch.FloatTensor(X_val).to(device)
    y_val = torch.FloatTensor(y_val).to(device)
    
    with torch.no_grad():
        y_pred = model(X_val)
        
        # Convert back to numpy for analysis
        y_pred_np = y_pred.cpu().numpy()
        y_val_np = y_val.cpu().numpy()
        
        # Compute metrics
        mse = np.mean((y_pred_np - y_val_np)**2)
        mae = np.mean(np.abs(y_pred_np - y_val_np))
        max_error = np.max(np.abs(y_pred_np - y_val_np))
        
        # Relative metrics
        y_val_norm = np.linalg.norm(y_val_np, axis=1)
        error_norm = np.linalg.norm(y_pred_np - y_val_np, axis=1)
        relative_error = np.mean(error_norm / (y_val_norm + 1e-10))
        
        print(f"\nEvaluation Results:")
        print(f"  MSE: {mse:.6e}")
        print(f"  MAE: {mae:.6e}")
        print(f"  Max Error: {max_error:.6e}")
        print(f"  Relative Error: {relative_error:.6f} ({relative_error*100:.2f}%)")
        
        return {
            'mse': mse,
            'mae': mae,
            'max_error': max_error,
            'relative_error': relative_error,
            'predictions': y_pred_np,
            'targets': y_val_np
        }


def create_visualizations(model, val_data, results, save_dir):
    """Create visualization plots"""
    X_val, y_val, k1_val, k2_val = val_data
    
    # Training curves
    plt.figure(figsize=(12, 5))
    
    plt.subplot(1, 2, 1)
    plt.semilogy(results['train_losses'], label='Train Loss')
    plt.semilogy(results['val_losses'], label='Validation Loss')
    plt.xlabel('Epoch')
    plt.ylabel('MSE Loss')
    plt.title('Training History')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Sample predictions
    plt.subplot(1, 2, 2)
    eval_results = evaluate_model(model, X_val, y_val, k1_val, k2_val)
    y_pred = eval_results['predictions']
    
    # Plot first few samples
    n_samples = min(5, len(y_val))
    for i in range(n_samples):
        plt.plot(y_val[i], alpha=0.7, label=f'True α_{i}' if i < 3 else None)
        plt.plot(y_pred[i], '--', alpha=0.7, label=f'Pred α_{i}' if i < 3 else None)
    
    plt.xlabel('Node Index')
    plt.ylabel('Alpha Value')
    plt.title('Sample Predictions')
    if n_samples <= 3:
        plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f"{save_dir}/training_results.png", dpi=300, bbox_inches='tight')
    plt.close()
    
    # Prediction accuracy scatter plot
    plt.figure(figsize=(10, 8))
    y_true_flat = y_val.flatten()
    y_pred_flat = y_pred.flatten()
    
    plt.scatter(y_true_flat, y_pred_flat, alpha=0.5, s=1)
    plt.plot([y_true_flat.min(), y_true_flat.max()], 
             [y_true_flat.min(), y_true_flat.max()], 'r--', lw=2)
    plt.xlabel('True Alpha Values')
    plt.ylabel('Predicted Alpha Values')
    plt.title('Prediction Accuracy')
    plt.grid(True, alpha=0.3)
    
    # Add R² score
    from sklearn.metrics import r2_score
    r2 = r2_score(y_true_flat, y_pred_flat)
    plt.text(0.05, 0.95, f'R² = {r2:.6f}', transform=plt.gca().transAxes,
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    
    plt.savefig(f"{save_dir}/prediction_accuracy.png", dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Visualizations saved to {save_dir}/")


def main():
    """Main training function"""
    parser = argparse.ArgumentParser(description='Train FEM Two Matrix Model')
    parser.add_argument('--dataset', type=str, default='data/fem_load_alpha_dataset_1000samples_*.npz',
                       help='Path to FEM dataset')
    parser.add_argument('--epochs', type=int, default=1000, help='Number of training epochs')
    parser.add_argument('--lr', type=float, default=0.001, help='Learning rate')
    parser.add_argument('--batch_size', type=int, default=32, help='Batch size')
    parser.add_argument('--matrix_shape', type=str, default=None, help='Matrix shape as "m,n"')
    parser.add_argument('--device', type=str, default='cpu', help='Device to use')
    
    args = parser.parse_args()
    
    # Find dataset file if wildcard
    if '*' in args.dataset:
        import glob
        dataset_files = glob.glob(args.dataset)
        if not dataset_files:
            raise ValueError(f"No dataset files found matching: {args.dataset}")
        args.dataset = sorted(dataset_files)[-1]  # Use most recent
    
    print("="*80)
    print("FEM TWO MATRIX MODEL TRAINING")
    print("="*80)
    print(f"Dataset: {args.dataset}")
    print(f"Epochs: {args.epochs}")
    print(f"Learning rate: {args.lr}")
    print(f"Batch size: {args.batch_size}")
    print(f"Device: {args.device}")
    
    # Load dataset
    load_vectors, alpha_solutions, k1_values, k2_values, metadata = load_fem_dataset(args.dataset)
    
    # Create train/val split
    train_data, val_data = create_train_val_split(load_vectors, alpha_solutions, k1_values, k2_values)
    
    # Parse matrix shape if provided
    matrix_shape = None
    if args.matrix_shape:
        m, n = map(int, args.matrix_shape.split(','))
        matrix_shape = (m, n)
    
    # Create model
    vector_dim = load_vectors.shape[1]
    model = FEM_TwoMatrix(vector_dim=vector_dim, matrix_shape=matrix_shape)
    model.to(args.device)
    
    print(f"\nModel architecture:")
    print(f"  Input/Output dimension: {vector_dim}")
    print(f"  Matrix shape: {model.m} x {model.n}")
    print(f"  Total parameters: {model.total_params}")
    
    # Train model
    results = train_model(model, train_data, val_data, 
                         epochs=args.epochs, lr=args.lr, 
                         batch_size=args.batch_size, device=args.device)
    
    # Evaluate model
    eval_results = evaluate_model(model, *val_data, device=args.device)
    
    # Create save directory
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    save_dir = f"fem_two_matrix_results_{timestamp}"
    os.makedirs(save_dir, exist_ok=True)
    
    # Save model and results
    torch.save({
        'model_state_dict': model.state_dict(),
        'model_config': {
            'vector_dim': vector_dim,
            'matrix_shape': (model.m, model.n),
            'total_params': model.total_params
        },
        'training_results': results,
        'eval_results': eval_results,
        'args': vars(args)
    }, f"{save_dir}/fem_two_matrix_best.pth")
    
    # Save results summary (convert numpy types to Python types for JSON)
    summary = {
        'model_type': 'fem_two_matrix',
        'matrix_shape': [model.m, model.n],
        'parameters': model.total_params,
        'best_val_loss': float(results['best_val_loss']),
        'final_train_loss': float(results['final_train_loss']),
        'mse': float(eval_results['mse']),
        'mae': float(eval_results['mae']),
        'max_error': float(eval_results['max_error']),
        'relative_error': float(eval_results['relative_error'])
    }
    
    with open(f"{save_dir}/results_summary.json", 'w') as f:
        json.dump(summary, f, indent=2)
    
    # Create visualizations
    create_visualizations(model, val_data, results, save_dir)
    
    print(f"\nResults saved to: {save_dir}")
    print(f"Model checkpoint: {save_dir}/fem_two_matrix_best.pth")
    print(f"Results summary: {save_dir}/results_summary.json")
    
    return model, results, eval_results


if __name__ == "__main__":
    model, results, eval_results = main()
