#!/usr/bin/env python3
"""
Plot model predictions vs true alpha_interior values
Visualize the performance of the dense matrix model for 2D FEM mapping
"""

import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import glob
import os
from datetime import datetime

# Import the model classes from the training script
class DenseSpMV_TwoMatrix(nn.Module):
    """
    Two-matrix approach: Y = W1 @ X @ W2^T
    More expressive with two learnable matrices
    """
    def __init__(self, vector_dim=961, matrix_shape=(31, 31)):
        super().__init__()
        self.vector_dim = vector_dim
        self.m, self.n = matrix_shape
        assert self.m * self.n == vector_dim
        
        # Two transformation matrices
        self.W1 = nn.Parameter(torch.randn(self.m, self.m) * 0.02)
        self.W2 = nn.Parameter(torch.randn(self.n, self.n) * 0.02)
        
        self.bias = nn.Parameter(torch.zeros(vector_dim))
        
        self.total_params = self.m * self.m + self.n * self.n + vector_dim
        
    def forward(self, x):
        if x.dim() == 1:
            x = x.unsqueeze(0)
        
        batch_size = x.shape[0]
        
        # Reshape to matrix
        X_in = x.view(batch_size, self.m, self.n)
        
        # Two matrix multiplications: W1 @ X @ W2^T
        X_temp = torch.bmm(self.W1.unsqueeze(0).expand(batch_size, -1, -1), X_in)
        X_out = torch.bmm(X_temp, self.W2.t().unsqueeze(0).expand(batch_size, -1, -1))
        
        # Reshape back
        y = X_out.view(batch_size, self.vector_dim)
        y = y + self.bias
        
        return y.squeeze() if batch_size == 1 else y


def normalize_to_range(data, target_min=-1, target_max=1):
    """Normalize data to target range [target_min, target_max]."""
    data_min = data.min()
    data_max = data.max()
    
    # Avoid division by zero
    if data_max - data_min == 0:
        return data, data_min, data_max
    
    # Normalize to [0, 1] first, then scale to target range
    normalized = (data - data_min) / (data_max - data_min)
    scaled = normalized * (target_max - target_min) + target_min
    
    return scaled, data_min, data_max

def denormalize_from_range(normalized_data, original_min, original_max, target_min=-1, target_max=1):
    """Denormalize data from target range back to original range."""
    # Scale back from target range to [0, 1]
    unscaled = (normalized_data - target_min) / (target_max - target_min)
    # Scale from [0, 1] to original range
    denormalized = unscaled * (original_max - original_min) + original_min
    return denormalized

def load_dataset():
    """Load the 2D FEM dataset with normalization (same as training)."""
    print("Loading 2D FEM dataset...")
    
    # Find the most recent dataset file
    data_files = glob.glob('data/fem_2d_dataset_*samples_*.npz')
    if not data_files:
        raise FileNotFoundError("No 2D FEM dataset found. Please run generate_fem_2d_dataset.py first.")
    
    # Use the most recent file
    data_file = sorted(data_files)[-1]
    print("Loading: {}".format(data_file))
    
    data = np.load(data_file)
    
    # Extract F_interior (input) and alpha_interior (output)
    F_interior = data['F_interior']  # Shape: (n_samples, n_interior)
    alpha_interior = data['alpha_interior']  # Shape: (n_samples, n_interior)
    k_params = data['k_params']  # Shape: (n_samples, 4)
    
    n_samples = F_interior.shape[0]
    n_interior = F_interior.shape[1]
    
    print("Dataset: {} samples, {} interior DOFs".format(n_samples, n_interior))
    
    # Normalize F_interior and alpha_interior to [-1, 1] (same as training)
    F_normalized, F_min, F_max = normalize_to_range(F_interior)
    alpha_normalized, alpha_min, alpha_max = normalize_to_range(alpha_interior)
    
    # Split into train/validation (80/20 split) - same as training
    split_idx = int(0.8 * n_samples)
    
    # Shuffle the data (same seed as training)
    np.random.seed(42)
    indices = np.random.permutation(n_samples)
    
    train_indices = indices[:split_idx]
    val_indices = indices[split_idx:]
    
    X_train = torch.FloatTensor(F_normalized[train_indices])
    Y_train = torch.FloatTensor(alpha_normalized[train_indices])
    X_val = torch.FloatTensor(F_normalized[val_indices])
    Y_val = torch.FloatTensor(alpha_normalized[val_indices])
    
    # Also get original (unnormalized) validation data for plotting
    Y_val_original = torch.FloatTensor(alpha_interior[val_indices])
    
    # Store normalization parameters
    normalization_params = {
        'F_min': F_min,
        'F_max': F_max,
        'alpha_min': alpha_min,
        'alpha_max': alpha_max
    }
    
    return X_train, Y_train, X_val, Y_val, Y_val_original, k_params[val_indices], normalization_params


def load_best_model():
    """Load the best trained model."""
    print("Loading best trained model...")
    
    # Find the most recent results directory
    result_dirs = glob.glob('dense_spmv_results_*')
    if not result_dirs:
        raise FileNotFoundError("No training results found. Please run train_fem_2d_dense.py first.")
    
    result_dir = sorted(result_dirs)[-1]
    print("Using results from: {}".format(result_dir))
    
    # Find the best model file
    model_files = glob.glob(os.path.join(result_dir, '*_best.pth'))
    if not model_files:
        raise FileNotFoundError("No trained model found in {}".format(result_dir))
    
    # Use the first model file (should be the two_matrix model)
    model_file = model_files[0]
    print("Loading model: {}".format(model_file))
    
    # Load the model
    checkpoint = torch.load(model_file, map_location='cpu')
    
    # Get matrix shape from checkpoint
    matrix_shape = checkpoint.get('matrix_shape', (31, 31))
    print("Model matrix shape: {}".format(matrix_shape))
    
    # Create model instance with correct shape
    model = DenseSpMV_TwoMatrix(vector_dim=961, matrix_shape=matrix_shape)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    print("Model loaded successfully!")
    print("Validation loss: {:.6f}".format(checkpoint.get('val_loss', 0)))
    print("Relative RMSE: {:.4f}%".format(checkpoint.get('relative_rmse', 0) * 100))
    
    return model, checkpoint


def make_predictions(model, X_val, Y_val_original, normalization_params):
    """Make predictions on validation set and denormalize."""
    print("Making predictions on validation set...")
    
    with torch.no_grad():
        predictions_normalized = model(X_val)
    
    # Denormalize predictions to original scale
    pred_np = denormalize_from_range(predictions_normalized.cpu().numpy(), 
                                   normalization_params['alpha_min'], 
                                   normalization_params['alpha_max'])
    
    # Use original (unnormalized) true values
    true_np = Y_val_original.cpu().numpy()
    
    print("Predictions shape: {}".format(pred_np.shape))
    print("True values shape: {}".format(true_np.shape))
    print("Predictions range: [{:.6f}, {:.6f}]".format(pred_np.min(), pred_np.max()))
    print("True values range: [{:.6f}, {:.6f}]".format(true_np.min(), true_np.max()))
    
    return pred_np, true_np


def plot_predictions(pred_np, true_np, k_params_val, save_dir=None):
    """Create comprehensive prediction plots."""
    print("Creating prediction plots...")
    
    if save_dir is None:
        save_dir = "prediction_plots_{}".format(datetime.now().strftime("%Y%m%d_%H%M%S"))
    os.makedirs(save_dir, exist_ok=True)
    
    n_samples, n_dofs = pred_np.shape
    
    # 1. Overall scatter plot: predicted vs true (all DOFs, all samples)
    plt.figure(figsize=(10, 8))
    
    # Flatten arrays for scatter plot
    pred_flat = pred_np.flatten()
    true_flat = true_np.flatten()
    
    # Sample points for visualization (too many points otherwise)
    n_points = min(50000, len(pred_flat))
    indices = np.random.choice(len(pred_flat), n_points, replace=False)
    
    plt.scatter(true_flat[indices], pred_flat[indices], alpha=0.5, s=1)
    
    # Perfect prediction line
    min_val = min(true_flat.min(), pred_flat.min())
    max_val = max(true_flat.max(), pred_flat.max())
    plt.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='Perfect Prediction')
    
    plt.xlabel('True alpha_interior')
    plt.ylabel('Predicted alpha_interior')
    plt.title('Model Predictions vs True Values\n(All DOFs, {} samples)'.format(n_samples))
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.axis('equal')
    
    # Add R² score (manual calculation)
    ss_res = np.sum((true_flat - pred_flat) ** 2)
    ss_tot = np.sum((true_flat - np.mean(true_flat)) ** 2)
    r2 = 1 - (ss_res / ss_tot)
    plt.text(0.05, 0.95, 'R² = {:.4f}'.format(r2), transform=plt.gca().transAxes, 
             bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'overall_scatter.png'), dpi=150, bbox_inches='tight')
    plt.close()
    
    # 2. Sample-wise error analysis
    plt.figure(figsize=(12, 8))
    
    # Compute relative error per sample
    sample_errors = np.sqrt(np.mean((pred_np - true_np)**2, axis=1))
    sample_norms = np.sqrt(np.mean(true_np**2, axis=1))
    relative_errors = sample_errors / sample_norms * 100
    
    plt.subplot(2, 2, 1)
    plt.hist(relative_errors, bins=30, alpha=0.7, edgecolor='black')
    plt.xlabel('Relative Error (%)')
    plt.ylabel('Number of Samples')
    plt.title('Distribution of Sample-wise Relative Errors')
    plt.grid(True, alpha=0.3)
    
    plt.subplot(2, 2, 2)
    plt.scatter(sample_norms, relative_errors, alpha=0.6)
    plt.xlabel('True Solution Norm')
    plt.ylabel('Relative Error (%)')
    plt.title('Relative Error vs Solution Magnitude')
    plt.grid(True, alpha=0.3)
    
    # 3. Error vs k parameters
    plt.subplot(2, 2, 3)
    k_sum = k_params_val.sum(axis=1)  # Sum of k1+k2+k3+k4
    plt.scatter(k_sum, relative_errors, alpha=0.6)
    plt.xlabel('Sum of k parameters (k1+k2+k3+k4)')
    plt.ylabel('Relative Error (%)')
    plt.title('Error vs Parameter Complexity')
    plt.grid(True, alpha=0.3)
    
    plt.subplot(2, 2, 4)
    plt.plot(relative_errors, 'o-', markersize=3, alpha=0.7)
    plt.xlabel('Sample Index')
    plt.ylabel('Relative Error (%)')
    plt.title('Relative Error by Sample')
    plt.grid(True, alpha=0.3)
    
    plt.suptitle('Error Analysis for 2D FEM Dense Matrix Model', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'error_analysis.png'), dpi=150, bbox_inches='tight')
    plt.close()
    
    # 4. Individual sample comparisons (first few samples)
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes = axes.flatten()
    
    for i in range(min(6, n_samples)):
        ax = axes[i]
        
        # Plot true vs predicted for this sample
        dof_indices = np.arange(n_dofs)
        ax.plot(dof_indices, true_np[i], 'b-', label='True', alpha=0.7)
        ax.plot(dof_indices, pred_np[i], 'r--', label='Predicted', alpha=0.7)
        
        # Compute relative error for this sample
        rel_err = relative_errors[i]
        k_vals = k_params_val[i]
        
        ax.set_xlabel('DOF Index')
        ax.set_ylabel('alpha_interior')
        ax.set_title('Sample {} (k=[{},{},{},{}])\nRel Error: {:.2f}%'.format(
            i+1, k_vals[0], k_vals[1], k_vals[2], k_vals[3], rel_err))
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    plt.suptitle('Individual Sample Predictions vs True Values', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'sample_comparisons.png'), dpi=150, bbox_inches='tight')
    plt.close()
    
    # 5. Statistics summary
    print("\n=== Prediction Statistics ===")
    print("Overall relative RMSE: {:.4f}%".format(np.sqrt(np.mean(relative_errors**2))))
    print("Mean relative error: {:.4f}%".format(np.mean(relative_errors)))
    print("Median relative error: {:.4f}%".format(np.median(relative_errors)))
    print("Min relative error: {:.4f}%".format(np.min(relative_errors)))
    print("Max relative error: {:.4f}%".format(np.max(relative_errors)))
    print("R² score: {:.6f}".format(r2))
    
    print("\nPlots saved to: {}".format(save_dir))
    
    return save_dir


def main():
    """Main function to create prediction plots."""
    print("=== 2D FEM Dense Matrix Model - Prediction Analysis (Normalized Training) ===")
    
    # Load dataset
    X_train, Y_train, X_val, Y_val, Y_val_original, k_params_val, normalization_params = load_dataset()
    
    # Load best model
    model, checkpoint = load_best_model()
    
    # Use normalization params from model if available, otherwise from dataset
    if 'normalization_params' in checkpoint:
        model_norm_params = checkpoint['normalization_params']
        print("Using normalization parameters from saved model")
    else:
        model_norm_params = normalization_params
        print("Using normalization parameters from dataset")
    
    # Make predictions (denormalized to original scale)
    pred_np, true_np = make_predictions(model, X_val, Y_val_original, model_norm_params)
    
    # Create plots
    save_dir = plot_predictions(pred_np, true_np, k_params_val)
    
    print("\n=== Analysis Complete ===")
    print("Check the plots in: {}".format(save_dir))


if __name__ == "__main__":
    main()
