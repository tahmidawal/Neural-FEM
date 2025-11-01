#!/usr/bin/env python3
"""
Dense Matrix Learning for 2D FEM F_interior -> alpha_interior Mapping
Adapted from spMV-ML to learn the mapping between F_interior and alpha_interior vectors
from 2D Poisson FEM problems with varying k parameters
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


class DenseSpMV_Simple(nn.Module):
    """
    Simple dense matrix approach: Learn a single dense matrix W
    Reshape vector to matrix, apply W, reshape back
    """
    def __init__(self, vector_dim=961, matrix_shape=(24, 27)):
        super().__init__()
        self.vector_dim = vector_dim
        self.m, self.n = matrix_shape
        assert self.m * self.n == vector_dim, "Matrix shape {} doesn't match vector dim {}".format(matrix_shape, vector_dim)
        
        # Learn a dense transformation matrix
        self.W = nn.Parameter(torch.randn(self.m, self.m) * 0.02)
        
        # Optional bias
        self.bias = nn.Parameter(torch.zeros(vector_dim))
        
        self.total_params = self.m * self.m + vector_dim
        
    def forward(self, x):
        """
        x: [batch, vector_dim] or [vector_dim]
        """
        if x.dim() == 1:
            x = x.unsqueeze(0)
        
        batch_size = x.shape[0]
        
        # Reshape to matrix [batch, m, n]
        X_in = x.view(batch_size, self.m, self.n)
        
        # Dense matrix multiplication [batch, m, m] @ [batch, m, n] = [batch, m, n]
        X_out = torch.bmm(self.W.unsqueeze(0).expand(batch_size, -1, -1), X_in)
        
        # Reshape back to vector
        y = X_out.view(batch_size, self.vector_dim)
        
        # Add bias
        y = y + self.bias
        
        return y.squeeze() if batch_size == 1 else y


class DenseSpMV_TwoMatrix(nn.Module):
    """
    Two-matrix approach: Y = W1 @ X @ W2^T
    More expressive with two learnable matrices
    """
    def __init__(self, vector_dim=961, matrix_shape=(24, 27)):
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


class DenseSpMV_LowRank(nn.Module):
    """
    Low-rank factorization: W = U @ V^T
    Reduces parameters while maintaining expressiveness
    """
    def __init__(self, vector_dim=961, matrix_shape=(24, 27), rank=8):
        super().__init__()
        self.vector_dim = vector_dim
        self.m, self.n = matrix_shape
        self.rank = rank
        assert self.m * self.n == vector_dim
        
        # Low-rank factors
        self.U = nn.Parameter(torch.randn(self.m, rank) * 0.1)
        self.V = nn.Parameter(torch.randn(self.m, rank) * 0.1)
        
        self.bias = nn.Parameter(torch.zeros(vector_dim))
        
        self.total_params = 2 * self.m * rank + vector_dim
        
    def forward(self, x):
        if x.dim() == 1:
            x = x.unsqueeze(0)
        
        batch_size = x.shape[0]
        
        # Compute W = U @ V^T
        W = torch.mm(self.U, self.V.t())
        
        # Reshape to matrix
        X_in = x.view(batch_size, self.m, self.n)
        
        # Dense multiplication
        X_out = torch.bmm(W.unsqueeze(0).expand(batch_size, -1, -1), X_in)
        
        # Reshape back
        y = X_out.view(batch_size, self.vector_dim)
        y = y + self.bias
        
        return y.squeeze() if batch_size == 1 else y


class DenseSpMV_Adaptive(nn.Module):
    """
    Adaptive approach with learned permutation for optimal reshaping
    """
    def __init__(self, vector_dim=961, matrix_shape=(24, 27), hidden_dim=64):
        super().__init__()
        self.vector_dim = vector_dim
        self.m, self.n = matrix_shape
        assert self.m * self.n == vector_dim
        
        # Learn optimal permutation (soft)
        self.perm_logits = nn.Parameter(torch.randn(vector_dim, vector_dim) * 0.01)
        
        # Main transformation
        self.W = nn.Parameter(torch.randn(self.m, self.m) * 0.02)
        
        # Output projection
        self.output_proj = nn.Linear(vector_dim, vector_dim)
        
        self.total_params = vector_dim * vector_dim + self.m * self.m + vector_dim * vector_dim
        
    def forward(self, x):
        if x.dim() == 1:
            x = x.unsqueeze(0)
        
        batch_size = x.shape[0]
        
        # Apply soft permutation
        perm_matrix = F.softmax(self.perm_logits, dim=1)
        x_perm = torch.mm(x, perm_matrix.t())
        
        # Reshape to matrix
        X_in = x_perm.view(batch_size, self.m, self.n)
        
        # Dense multiplication
        X_out = torch.bmm(self.W.unsqueeze(0).expand(batch_size, -1, -1), X_in)
        
        # Reshape back
        y = X_out.view(batch_size, self.vector_dim)
        
        # Output projection
        y = self.output_proj(y)
        
        return y.squeeze() if batch_size == 1 else y


def find_optimal_shapes(dim=961):
    """Find all valid matrix shapes for reshaping."""
    shapes = []
    for m in range(2, int(np.sqrt(dim)) + 1):
        if dim % m == 0:
            n = dim // m
            shapes.append((m, n))
    return shapes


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

def load_data():
    """Load the 2D FEM dataset with normalization."""
    print("Loading 2D FEM dataset...")
    
    # Find the most recent dataset file
    import glob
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
    print("k parameters range: {} to {}".format(k_params.min(), k_params.max()))
    print("F_interior range (original): [{:.6f}, {:.6f}]".format(F_interior.min(), F_interior.max()))
    print("alpha_interior range (original): [{:.6f}, {:.6f}]".format(alpha_interior.min(), alpha_interior.max()))
    
    # Normalize F_interior and alpha_interior to [-1, 1]
    F_normalized, F_min, F_max = normalize_to_range(F_interior)
    alpha_normalized, alpha_min, alpha_max = normalize_to_range(alpha_interior)
    
    print("F_interior range (normalized): [{:.6f}, {:.6f}]".format(F_normalized.min(), F_normalized.max()))
    print("alpha_interior range (normalized): [{:.6f}, {:.6f}]".format(alpha_normalized.min(), alpha_normalized.max()))
    
    # Split into train/validation (80/20 split)
    split_idx = int(0.8 * n_samples)
    
    # Shuffle the data
    np.random.seed(42)
    indices = np.random.permutation(n_samples)
    
    train_indices = indices[:split_idx]
    val_indices = indices[split_idx:]
    
    X_train = torch.FloatTensor(F_normalized[train_indices])
    Y_train = torch.FloatTensor(alpha_normalized[train_indices])
    X_val = torch.FloatTensor(F_normalized[val_indices])
    Y_val = torch.FloatTensor(alpha_normalized[val_indices])
    
    print("Train: {} samples".format(X_train.shape[0]))
    print("Validation: {} samples".format(X_val.shape[0]))
    print("Vector dimension: {}".format(X_train.shape[1]))
    
    # Store normalization parameters for later use (convert to Python floats for JSON serialization)
    normalization_params = {
        'F_min': float(F_min),
        'F_max': float(F_max),
        'alpha_min': float(alpha_min),
        'alpha_max': float(alpha_max)
    }
    
    return X_train, Y_train, X_val, Y_val, normalization_params


def train_epoch(model, X_train, Y_train, optimizer, criterion, batch_size=32, device='cpu'):
    """Train for one epoch."""
    model.train()
    n_samples = X_train.shape[0]
    indices = torch.randperm(n_samples)
    total_loss = 0
    num_batches = 0
    
    for start_idx in range(0, n_samples, batch_size):
        end_idx = min(start_idx + batch_size, n_samples)
        batch_indices = indices[start_idx:end_idx]
        
        x_batch = X_train[batch_indices].to(device)
        y_batch = Y_train[batch_indices].to(device)
        
        optimizer.zero_grad()
        
        # Forward pass
        pred = model(x_batch)
        loss = criterion(pred, y_batch)
        
        # Backward pass
        loss.backward()
        
        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        
        optimizer.step()
        
        total_loss += loss.item()
        num_batches += 1
    
    return total_loss / num_batches


def evaluate(model, X_val, Y_val, criterion, normalization_params, device='cpu'):
    """Evaluate the model with both absolute and relative errors."""
    model.eval()
    total_loss = 0
    all_predictions = []
    all_targets = []
    
    with torch.no_grad():
        # Process in batches for memory efficiency
        batch_size = 50
        n_samples = X_val.shape[0]
        
        for start_idx in range(0, n_samples, batch_size):
            end_idx = min(start_idx + batch_size, n_samples)
            
            x_batch = X_val[start_idx:end_idx].to(device)
            y_batch = Y_val[start_idx:end_idx].to(device)
            
            pred = model(x_batch)
            loss = criterion(pred, y_batch)
            
            total_loss += loss.item() * (end_idx - start_idx)
            
            # Store predictions and targets for relative error calculation
            all_predictions.append(pred.cpu())
            all_targets.append(y_batch.cpu())
    
    # Compute relative errors on denormalized data
    all_predictions = torch.cat(all_predictions, dim=0)
    all_targets = torch.cat(all_targets, dim=0)
    
    # Denormalize predictions and targets to original scale
    pred_denorm = denormalize_from_range(all_predictions.numpy(), 
                                       normalization_params['alpha_min'], 
                                       normalization_params['alpha_max'])
    target_denorm = denormalize_from_range(all_targets.numpy(), 
                                         normalization_params['alpha_min'], 
                                         normalization_params['alpha_max'])
    
    # Relative RMSE on original scale
    mse_denorm = np.mean((pred_denorm - target_denorm)**2)
    target_rms_denorm = np.sqrt(np.mean(target_denorm**2))
    relative_rmse = np.sqrt(mse_denorm) / target_rms_denorm
    
    # Mean relative error per sample on original scale
    sample_relative_errors = np.sqrt(np.mean((pred_denorm - target_denorm)**2, axis=1)) / np.sqrt(np.mean(target_denorm**2, axis=1))
    mean_relative_error = np.mean(sample_relative_errors)
    
    abs_mse = total_loss / n_samples
    
    return abs_mse, relative_rmse, mean_relative_error


def benchmark_inference_speed(model, X_val, device='cpu', num_runs=100):
    """Benchmark inference speed."""
    model.eval()
    x_sample = X_val[:10].to(device)  # Use 10 samples
    
    # Warmup
    with torch.no_grad():
        for _ in range(10):
            _ = model(x_sample)
    
    # Benchmark
    torch.cuda.synchronize() if device == 'cuda' else None
    start_time = time.time()
    
    with torch.no_grad():
        for _ in range(num_runs):
            _ = model(x_sample)
    
    torch.cuda.synchronize() if device == 'cuda' else None
    end_time = time.time()
    
    avg_time = (end_time - start_time) / num_runs
    throughput = 10 / avg_time  # samples per second
    
    return avg_time * 1000, throughput  # ms, samples/sec


def main():
    parser = argparse.ArgumentParser(description='Train Dense Matrix SpMV models')
    parser.add_argument('--model', type=str, default='simple', 
                       choices=['simple', 'two_matrix', 'low_rank', 'adaptive', 'all'])
    parser.add_argument('--epochs', type=int, default=150)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--weight-decay', type=float, default=1e-5)
    parser.add_argument('--device', type=str, default='cpu', choices=['cpu', 'cuda'])
    parser.add_argument('--matrix-shape', type=str, default='auto',
                       help='Matrix shape as "m,n" or "auto" to try multiple')
    
    args = parser.parse_args()
    
    # Set device
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print("Using device: {}".format(device))
    
    # Load data
    X_train, Y_train, X_val, Y_val, normalization_params = load_data()
    
    # Find valid matrix shapes
    valid_shapes = find_optimal_shapes(961)
    print("\nValid matrix shapes for 961-dim vector: {}".format(valid_shapes))
    
    # Determine shapes to try
    if args.matrix_shape == 'auto':
        # 961 = 31 * 31, so we have limited options
        # Let's try the most promising shapes
        shapes_to_try = valid_shapes[:min(3, len(valid_shapes))]  # Try first 3 shapes or all if fewer
    else:
        m, n = map(int, args.matrix_shape.split(','))
        shapes_to_try = [(m, n)]
    
    # Determine models to train
    if args.model == 'all':
        model_types = ['simple', 'two_matrix', 'low_rank']
    else:
        model_types = [args.model]
    
    # Create results directory
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    save_dir = f"dense_spmv_results_{timestamp}"
    os.makedirs(save_dir, exist_ok=True)
    
    all_results = {}
    
    print("\n" + "="*80)
    print("TRAINING DENSE MATRIX MODELS FOR SPMV")
    print("="*80)
    
    for model_type in model_types:
        for shape in shapes_to_try:
            print("\n" + "="*60)
            print("Training {} model with shape {}".format(model_type, shape))
            print("="*60)
            
            # Create model
            if model_type == 'simple':
                model = DenseSpMV_Simple(vector_dim=961, matrix_shape=shape)
            elif model_type == 'two_matrix':
                model = DenseSpMV_TwoMatrix(vector_dim=961, matrix_shape=shape)
            elif model_type == 'low_rank':
                model = DenseSpMV_LowRank(vector_dim=961, matrix_shape=shape, rank=16)
            elif model_type == 'adaptive':
                model = DenseSpMV_Adaptive(vector_dim=961, matrix_shape=shape)
            
            model = model.to(device)
            
            print("Model parameters: {:,}".format(model.total_params))
            print("Note: This is for 2D FEM F_interior -> alpha_interior mapping")
            print("Vector dimension: 961 (interior DOFs)")
            
            # Training setup
            criterion = nn.MSELoss()
            optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
            scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
            
            # Training loop
            train_losses = []
            val_losses = []
            best_val_loss = float('inf')
            best_relative_rmse = float('inf')
            
            for epoch in range(args.epochs):
                train_loss = train_epoch(model, X_train, Y_train, optimizer, criterion, 
                                       args.batch_size, device)
                val_loss, rel_rmse, mean_rel_error = evaluate(model, X_val, Y_val, criterion, normalization_params, device)
                
                train_losses.append(train_loss)
                val_losses.append(val_loss)
                
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    best_relative_rmse = rel_rmse
                    # Save model
                    torch.save({
                        'model_state_dict': model.state_dict(),
                        'model_type': model_type,
                        'matrix_shape': shape,
                        'val_loss': val_loss,
                        'relative_rmse': rel_rmse,
                        'mean_relative_error': mean_rel_error,
                        'epoch': epoch,
                        'normalization_params': normalization_params
                    }, os.path.join(save_dir, '{}_{}x{}_best.pth'.format(model_type, shape[0], shape[1])))
                
                scheduler.step()
                
                if (epoch + 1) % 30 == 0:
                    print("Epoch {}/{}: Train={:.6f}, Val={:.6f}, RelRMSE={:.4f}%, Best={:.6f}".format(
                        epoch+1, args.epochs, train_loss, val_loss, rel_rmse*100, best_val_loss))
            
            # Benchmark inference speed
            inference_time, throughput = benchmark_inference_speed(model, X_val, device)
            
            # Store results
            result_key = "{}_{}x{}".format(model_type, shape[0], shape[1])
            all_results[result_key] = {
                'model_type': model_type,
                'matrix_shape': shape,
                'parameters': model.total_params,
                'best_val_loss': best_val_loss,
                'best_relative_rmse': best_relative_rmse,
                'final_train_loss': train_losses[-1],
                'inference_time_ms': inference_time,
                'throughput_samples_per_sec': throughput,
                'train_losses': train_losses,
                'val_losses': val_losses
            }
            
            print("\nResults for {} with shape {}:".format(model_type, shape))
            print("  Best validation MSE: {:.6f}".format(best_val_loss))
            print("  Best relative RMSE: {:.4f}%".format(best_relative_rmse * 100))
            print("  Inference time: {:.2f} ms".format(inference_time))
            print("  Throughput: {:.0f} samples/sec".format(throughput))
    
    # Save all results (convert numpy types to Python types for JSON serialization)
    def convert_numpy_types(obj):
        if isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, tuple):
            return tuple(convert_numpy_types(item) for item in obj)
        elif isinstance(obj, list):
            return [convert_numpy_types(item) for item in obj]
        elif isinstance(obj, dict):
            return {k: convert_numpy_types(v) for k, v in obj.items()}
        else:
            return obj
    
    results_for_json = {}
    for k, v in all_results.items():
        results_for_json[k] = {}
        for kk, vv in v.items():
            if kk not in ['train_losses', 'val_losses']:
                results_for_json[k][kk] = convert_numpy_types(vv)
    
    with open(os.path.join(save_dir, 'all_results.json'), 'w') as f:
        json.dump(results_for_json, f, indent=2)
    
    # Create comparison plot
    create_comparison_plot(all_results, save_dir)
    
    print("\n" + "="*80)
    print("FINAL COMPARISON")
    print("="*80)
    
    # Sort by validation loss
    sorted_results = sorted(all_results.items(), key=lambda x: x[1]['best_val_loss'])
    
    print("\nModel Rankings (by validation MSE):")
    print("{:<5} {:<25} {:<12} {:<12} {:<10} {:<12}".format('Rank', 'Model', 'Val MSE', 'Rel RMSE%', 'Params', 'Speed (ms)'))
    print("-" * 80)
    
    for i, (key, res) in enumerate(sorted_results[:5], 1):
        rel_rmse_pct = res.get('best_relative_rmse', 0) * 100
        print("{:<5} {:<25} {:<12.6f} {:<12.4f} {:<10,} {:<12.2f}".format(
            i, key, res['best_val_loss'], rel_rmse_pct, res['parameters'], res['inference_time_ms']))
    
    best_model = sorted_results[0][1]
    print("\nBest Dense Model:")
    print("  MSE: {:.6f}".format(best_model['best_val_loss']))
    print("  Relative RMSE: {:.4f}%".format(best_model.get('best_relative_rmse', 0) * 100))
    print("  Parameters: {:,}".format(best_model['parameters']))
    print("  Matrix shape: {}".format(best_model['matrix_shape']))
    
    print("\nAll results saved to: {}".format(save_dir))


def create_comparison_plot(all_results, save_dir):
    """Create comparison plots."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # Extract data
    model_names = list(all_results.keys())
    val_losses = [r['best_val_loss'] for r in all_results.values()]
    params = [r['parameters'] for r in all_results.values()]
    speeds = [r['inference_time_ms'] for r in all_results.values()]
    
    # Plot 1: Validation loss comparison
    ax1 = axes[0, 0]
    bars = ax1.bar(range(len(model_names)), val_losses, color='steelblue')
    ax1.set_xticks(range(len(model_names)))
    ax1.set_xticklabels(model_names, rotation=45, ha='right')
    ax1.set_ylabel('Validation MSE')
    ax1.set_title('Model Performance Comparison')
    ax1.grid(True, alpha=0.3)
    
    # Add value labels on bars
    for bar, val in zip(bars, val_losses):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height(),
                '{:.4f}'.format(val), ha='center', va='bottom', fontsize=8)
    
    # Plot 2: Parameters comparison
    ax2 = axes[0, 1]
    bars = ax2.bar(range(len(model_names)), params, color='orange')
    ax2.set_xticks(range(len(model_names)))
    ax2.set_xticklabels(model_names, rotation=45, ha='right')
    ax2.set_ylabel('Number of Parameters')
    ax2.set_title('Model Size Comparison')
    ax2.grid(True, alpha=0.3)
    
    # Plot 3: Training curves for best model
    ax3 = axes[1, 0]
    best_key = min(all_results.keys(), key=lambda k: all_results[k]['best_val_loss'])
    best_result = all_results[best_key]
    epochs = range(1, len(best_result['train_losses']) + 1)
    ax3.plot(epochs, best_result['train_losses'], 'b-', label='Train', alpha=0.7)
    ax3.plot(epochs, best_result['val_losses'], 'r-', label='Validation', alpha=0.7)
    ax3.set_xlabel('Epoch')
    ax3.set_ylabel('MSE Loss')
    ax3.set_title('Training Curves - Best Model ({})'.format(best_key))
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    ax3.set_yscale('log')
    
    # Plot 4: Speed vs Accuracy
    ax4 = axes[1, 1]
    ax4.scatter(speeds, val_losses, s=100, alpha=0.6)
    for i, name in enumerate(model_names):
        ax4.annotate(name, (speeds[i], val_losses[i]), fontsize=8, ha='center')
    ax4.set_xlabel('Inference Time (ms)')
    ax4.set_ylabel('Validation MSE')
    ax4.set_title('Speed vs Accuracy Trade-off')
    ax4.grid(True, alpha=0.3)
    
    plt.suptitle('Dense Matrix Models for 2D FEM F_interior -> alpha_interior Mapping', fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    plt.savefig(os.path.join(save_dir, 'comparison_plots.png'), dpi=150, bbox_inches='tight')
    plt.close()
    
    print("Comparison plots saved to: {}".format(os.path.join(save_dir, 'comparison_plots.png')))


if __name__ == "__main__":
    main()
