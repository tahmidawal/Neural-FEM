#!/usr/bin/env python3
"""
Visualize FEM Two Matrix Model Predictions vs Ground Truth
"""

import numpy as np
import matplotlib.pyplot as plt
import torch
import os
from train_fem_two_matrix import FEM_TwoMatrix, load_fem_dataset, create_train_val_split

def load_best_model():
    """Load the best performing model (1x255 shape)"""
    # Load dataset to get dimensions
    dataset_path = "data/fem_load_alpha_dataset_1000samples_20251028_181041.npz"
    load_vectors, alpha_solutions, k1_values, k2_values, metadata = load_fem_dataset(dataset_path)
    
    # Create the best model (1x255 based on our results)
    vector_dim = load_vectors.shape[1]
    model = FEM_TwoMatrix(vector_dim=vector_dim, matrix_shape=(1, 255))
    
    # We'll need to retrain quickly since we don't have the saved model
    # Create train/val split
    train_data, val_data = create_train_val_split(load_vectors, alpha_solutions, k1_values, k2_values)
    
    # Quick training to get a good model
    print("Training model for visualization...")
    from train_fem_two_matrix import train_model
    results = train_model(model, train_data, val_data, epochs=200, lr=0.001, batch_size=64, device='cpu')
    
    return model, val_data, metadata

def create_prediction_plots(model, val_data, metadata, n_samples=8):
    """Create comprehensive prediction vs ground truth plots"""
    X_val, y_val, k1_val, k2_val = val_data
    x_interior = metadata['x_interior']
    
    # Get model predictions
    model.eval()
    with torch.no_grad():
        X_val_tensor = torch.FloatTensor(X_val)
        y_pred = model(X_val_tensor).numpy()
    
    # Select diverse samples for visualization
    indices = np.linspace(0, len(X_val)-1, n_samples, dtype=int)
    
    # Create figure with subplots
    fig, axes = plt.subplots(4, 2, figsize=(16, 20))
    axes = axes.flatten()
    
    for i, idx in enumerate(indices):
        ax = axes[i]
        
        k1, k2 = k1_val[idx], k2_val[idx]
        
        # Plot ground truth and prediction
        ax.plot(x_interior, y_val[idx], 'b-', linewidth=2, label='Ground Truth α', marker='o', markersize=3)
        ax.plot(x_interior, y_pred[idx], 'r--', linewidth=2, label='Model Prediction', marker='s', markersize=2)
        
        # Calculate error metrics for this sample
        mse = np.mean((y_pred[idx] - y_val[idx])**2)
        mae = np.mean(np.abs(y_pred[idx] - y_val[idx]))
        max_err = np.max(np.abs(y_pred[idx] - y_val[idx]))
        
        ax.set_title(f'Sample {idx}: k1={k1}, k2={k2}\nMSE={mse:.2e}, MAE={mae:.2e}')
        ax.set_xlabel('x (interior nodes)')
        ax.set_ylabel('α (solution)')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # Add error info
        ax.text(0.02, 0.98, f'Max Error: {max_err:.2e}', 
                transform=ax.transAxes, verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))
    
    plt.tight_layout()
    plt.savefig('plots/model_predictions_vs_ground_truth.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print("Prediction comparison plot saved to: plots/model_predictions_vs_ground_truth.png")

def create_error_analysis_plots(model, val_data, metadata):
    """Create detailed error analysis plots"""
    X_val, y_val, k1_val, k2_val = val_data
    x_interior = metadata['x_interior']
    
    # Get model predictions
    model.eval()
    with torch.no_grad():
        X_val_tensor = torch.FloatTensor(X_val)
        y_pred = model(X_val_tensor).numpy()
    
    # Calculate errors
    errors = y_pred - y_val
    abs_errors = np.abs(errors)
    
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    
    # 1. Error distribution
    axes[0, 0].hist(errors.flatten(), bins=50, alpha=0.7, color='blue', edgecolor='black')
    axes[0, 0].set_title('Error Distribution')
    axes[0, 0].set_xlabel('Prediction Error')
    axes[0, 0].set_ylabel('Frequency')
    axes[0, 0].grid(True, alpha=0.3)
    
    # Add statistics
    mean_err = np.mean(errors)
    std_err = np.std(errors)
    axes[0, 0].axvline(mean_err, color='red', linestyle='--', label=f'Mean: {mean_err:.2e}')
    axes[0, 0].axvline(mean_err + std_err, color='orange', linestyle='--', alpha=0.7, label=f'±1σ: {std_err:.2e}')
    axes[0, 0].axvline(mean_err - std_err, color='orange', linestyle='--', alpha=0.7)
    axes[0, 0].legend()
    
    # 2. Scatter plot: predicted vs true
    y_true_flat = y_val.flatten()
    y_pred_flat = y_pred.flatten()
    
    axes[0, 1].scatter(y_true_flat, y_pred_flat, alpha=0.5, s=1, color='blue')
    axes[0, 1].plot([y_true_flat.min(), y_true_flat.max()], 
                    [y_true_flat.min(), y_true_flat.max()], 'r--', lw=2)
    axes[0, 1].set_xlabel('True α Values')
    axes[0, 1].set_ylabel('Predicted α Values')
    axes[0, 1].set_title('Prediction Accuracy Scatter Plot')
    axes[0, 1].grid(True, alpha=0.3)
    
    # Add R² score (manual calculation)
    ss_res = np.sum((y_true_flat - y_pred_flat)**2)
    ss_tot = np.sum((y_true_flat - np.mean(y_true_flat))**2)
    r2 = 1 - (ss_res / ss_tot)
    axes[0, 1].text(0.05, 0.95, f'R² = {r2:.6f}', transform=axes[0, 1].transAxes,
                    bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    
    # 3. Error vs k1, k2 values
    sample_errors = np.mean(abs_errors, axis=1)  # Mean absolute error per sample
    
    # Create 2D histogram of errors vs (k1, k2)
    hist, xedges, yedges = np.histogram2d(k1_val, k2_val, bins=15, weights=sample_errors)
    counts, _, _ = np.histogram2d(k1_val, k2_val, bins=15)
    
    # Avoid division by zero
    with np.errstate(divide='ignore', invalid='ignore'):
        hist_avg = np.divide(hist, counts, out=np.zeros_like(hist), where=counts!=0)
    
    im = axes[1, 0].imshow(hist_avg.T, origin='lower', aspect='auto', cmap='viridis',
                          extent=[xedges[0], xedges[-1], yedges[0], yedges[-1]])
    axes[1, 0].set_xlabel('k1')
    axes[1, 0].set_ylabel('k2')
    axes[1, 0].set_title('Mean Absolute Error vs (k1, k2)')
    plt.colorbar(im, ax=axes[1, 0], label='Mean Absolute Error')
    
    # 4. Error vs spatial position
    mean_spatial_error = np.mean(abs_errors, axis=0)  # Mean error at each spatial point
    
    axes[1, 1].plot(x_interior, mean_spatial_error, 'b-', linewidth=2, marker='o', markersize=3)
    axes[1, 1].set_xlabel('x (interior nodes)')
    axes[1, 1].set_ylabel('Mean Absolute Error')
    axes[1, 1].set_title('Spatial Distribution of Errors')
    axes[1, 1].grid(True, alpha=0.3)
    
    # Add statistics
    max_spatial_err = np.max(mean_spatial_error)
    min_spatial_err = np.min(mean_spatial_error)
    axes[1, 1].text(0.02, 0.98, f'Max: {max_spatial_err:.2e}\nMin: {min_spatial_err:.2e}', 
                    transform=axes[1, 1].transAxes, verticalalignment='top',
                    bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8))
    
    plt.tight_layout()
    plt.savefig('plots/model_error_analysis.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print("Error analysis plot saved to: plots/model_error_analysis.png")

def create_input_output_comparison(model, val_data, metadata, n_samples=6):
    """Create plots showing input (load vector) vs output (alpha) vs prediction"""
    X_val, y_val, k1_val, k2_val = val_data
    x_interior = metadata['x_interior']
    
    # Get model predictions
    model.eval()
    with torch.no_grad():
        X_val_tensor = torch.FloatTensor(X_val)
        y_pred = model(X_val_tensor).numpy()
    
    # Select samples
    indices = np.linspace(0, len(X_val)-1, n_samples, dtype=int)
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    axes = axes.flatten()
    
    for i, idx in enumerate(indices):
        ax = axes[i]
        ax2 = ax.twinx()
        
        k1, k2 = k1_val[idx], k2_val[idx]
        
        # Plot load vector on left axis
        line1 = ax.plot(x_interior, X_val[idx], 'g-', linewidth=2, 
                       label='Load Vector F', marker='o', markersize=2)
        ax.set_ylabel('F (Load Vector)', color='g')
        ax.tick_params(axis='y', labelcolor='g')
        
        # Plot true and predicted alpha on right axis
        line2 = ax2.plot(x_interior, y_val[idx], 'b-', linewidth=2, 
                        label='True α', marker='s', markersize=2)
        line3 = ax2.plot(x_interior, y_pred[idx], 'r--', linewidth=2, 
                        label='Predicted α', marker='^', markersize=2)
        ax2.set_ylabel('α (Solution)', color='b')
        ax2.tick_params(axis='y', labelcolor='b')
        
        ax.set_title(f'Sample {idx}: k1={k1}, k2={k2}')
        ax.set_xlabel('x (interior nodes)')
        ax.grid(True, alpha=0.3)
        
        # Combined legend
        lines = line1 + line2 + line3
        labels = [l.get_label() for l in lines]
        ax.legend(lines, labels, loc='upper right')
        
        # Add error metrics
        mse = np.mean((y_pred[idx] - y_val[idx])**2)
        ax.text(0.02, 0.98, f'MSE: {mse:.2e}', 
                transform=ax.transAxes, verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))
    
    plt.tight_layout()
    plt.savefig('plots/input_output_prediction_comparison.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print("Input-output-prediction comparison saved to: plots/input_output_prediction_comparison.png")

def main():
    """Main function to create all visualization plots"""
    print("="*80)
    print("FEM TWO MATRIX MODEL - PREDICTION VISUALIZATION")
    print("="*80)
    
    # Ensure plots directory exists
    os.makedirs('plots', exist_ok=True)
    
    # Load model and data
    model, val_data, metadata = load_best_model()
    
    print("\nCreating visualization plots...")
    
    # Create all plots
    create_prediction_plots(model, val_data, metadata)
    create_error_analysis_plots(model, val_data, metadata)
    create_input_output_comparison(model, val_data, metadata)
    
    # Print summary statistics
    X_val, y_val, k1_val, k2_val = val_data
    
    model.eval()
    with torch.no_grad():
        X_val_tensor = torch.FloatTensor(X_val)
        y_pred = model(X_val_tensor).numpy()
    
    mse = np.mean((y_pred - y_val)**2)
    mae = np.mean(np.abs(y_pred - y_val))
    max_error = np.max(np.abs(y_pred - y_val))
    
    # Calculate R² score manually
    y_true_flat = y_val.flatten()
    y_pred_flat = y_pred.flatten()
    ss_res = np.sum((y_true_flat - y_pred_flat)**2)
    ss_tot = np.sum((y_true_flat - np.mean(y_true_flat))**2)
    r2 = 1 - (ss_res / ss_tot)
    
    print("\n" + "="*60)
    print("MODEL PERFORMANCE SUMMARY")
    print("="*60)
    print(f"MSE: {mse:.6e}")
    print(f"MAE: {mae:.6e}")
    print(f"Max Error: {max_error:.6e}")
    print(f"R² Score: {r2:.6f}")
    print(f"Validation samples: {len(y_val)}")
    print("="*60)
    
    print("\nAll plots saved to 'plots/' directory:")
    print("  - model_predictions_vs_ground_truth.png")
    print("  - model_error_analysis.png")
    print("  - input_output_prediction_comparison.png")

if __name__ == "__main__":
    main()
