# -*- coding: utf-8 -*-
# Plot random samples from the generated 2D FEM dataset

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.tri as tri
from mpl_toolkits.mplot3d import Axes3D
import os

def plot_random_samples(n_samples=6, dataset_path=None):
    """Plot random samples from the dataset"""
    
    # Find dataset if not provided
    if dataset_path is None:
        data_dir = "data"
        dataset_files = [f for f in os.listdir(data_dir) if f.endswith('.npz')]
        latest_file = sorted(dataset_files)[-1]
        dataset_path = os.path.join(data_dir, latest_file)
    
    print(f"Loading dataset: {dataset_path}")
    
    # Load the dataset
    data = np.load(dataset_path)
    F_interior = data['F_interior']
    alpha_interior = data['alpha_interior']
    k_params = data['k_params']
    nodes = data['nodes']
    elements = data['elements']
    interior_nodes = data['interior_nodes']
    
    n_total_samples, n_dofs = F_interior.shape
    
    # Select random samples
    np.random.seed(42)  # for reproducibility
    sample_indices = np.random.choice(n_total_samples, n_samples, replace=False)
    
    print(f"Plotting {n_samples} random samples from {n_total_samples} total samples")
    
    # Create plots directory
    os.makedirs("plots", exist_ok=True)
    
    # 1. Plot F_interior and alpha_interior as 1D vectors
    fig, axes = plt.subplots(n_samples, 2, figsize=(12, 3*n_samples))
    
    if n_samples == 1:
        axes = axes.reshape(1, -1)
    
    for i, sample_idx in enumerate(sample_indices):
        k_vals = k_params[sample_idx]
        
        # Plot F_interior
        axes[i, 0].plot(F_interior[sample_idx], 'b-', linewidth=1)
        axes[i, 0].set_title(f'Sample {sample_idx}: F_interior (k={k_vals})')
        axes[i, 0].set_xlabel('DOF index')
        axes[i, 0].set_ylabel('F value')
        axes[i, 0].grid(True, alpha=0.3)
        
        # Add statistics
        F_norm = np.linalg.norm(F_interior[sample_idx])
        F_min, F_max = F_interior[sample_idx].min(), F_interior[sample_idx].max()
        axes[i, 0].text(0.02, 0.98, f'||F||={F_norm:.4f}\nmin={F_min:.4f}\nmax={F_max:.4f}', 
                       transform=axes[i, 0].transAxes, verticalalignment='top',
                       bbox=dict(boxstyle="round,pad=0.3", facecolor='lightblue', alpha=0.7))
        
        # Plot alpha_interior
        axes[i, 1].plot(alpha_interior[sample_idx], 'r-', linewidth=1)
        axes[i, 1].set_title(f'Sample {sample_idx}: α_interior (k={k_vals})')
        axes[i, 1].set_xlabel('DOF index')
        axes[i, 1].set_ylabel('α value')
        axes[i, 1].grid(True, alpha=0.3)
        
        # Add statistics
        alpha_norm = np.linalg.norm(alpha_interior[sample_idx])
        alpha_min, alpha_max = alpha_interior[sample_idx].min(), alpha_interior[sample_idx].max()
        axes[i, 1].text(0.02, 0.98, f'||α||={alpha_norm:.4f}\nmin={alpha_min:.4f}\nmax={alpha_max:.4f}', 
                        transform=axes[i, 1].transAxes, verticalalignment='top',
                        bbox=dict(boxstyle="round,pad=0.3", facecolor='lightcoral', alpha=0.7))
    
    plt.tight_layout()
    plt.savefig('plots/random_samples_vectors.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    # 2. Plot spatial distribution (2D contour plots)
    fig, axes = plt.subplots(n_samples, 2, figsize=(12, 4*n_samples))
    
    if n_samples == 1:
        axes = axes.reshape(1, -1)
    
    # Create triangulation for plotting
    triang = tri.Triangulation(nodes[:, 0], nodes[:, 1], elements)
    
    for i, sample_idx in enumerate(sample_indices):
        k_vals = k_params[sample_idx]
        
        # Reconstruct full solution vectors (with zeros at boundaries)
        F_full = np.zeros(len(nodes))
        F_full[interior_nodes] = F_interior[sample_idx]
        
        alpha_full = np.zeros(len(nodes))
        alpha_full[interior_nodes] = alpha_interior[sample_idx]
        
        # Plot F_interior spatial distribution
        im1 = axes[i, 0].tricontourf(triang, F_full, levels=20, cmap='viridis')
        axes[i, 0].set_title(f'Sample {sample_idx}: F_interior Spatial (k={k_vals})')
        axes[i, 0].set_xlabel('x')
        axes[i, 0].set_ylabel('y')
        axes[i, 0].set_aspect('equal')
        plt.colorbar(im1, ax=axes[i, 0])
        
        # Plot alpha_interior spatial distribution
        im2 = axes[i, 1].tricontourf(triang, alpha_full, levels=20, cmap='plasma')
        axes[i, 1].set_title(f'Sample {sample_idx}: α_interior Spatial (k={k_vals})')
        axes[i, 1].set_xlabel('x')
        axes[i, 1].set_ylabel('y')
        axes[i, 1].set_aspect('equal')
        plt.colorbar(im2, ax=axes[i, 1])
    
    plt.tight_layout()
    plt.savefig('plots/random_samples_spatial.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    # 3. 3D surface plots for a few samples
    n_3d_samples = min(3, n_samples)
    fig = plt.figure(figsize=(15, 5*n_3d_samples))
    
    for i in range(n_3d_samples):
        sample_idx = sample_indices[i]
        k_vals = k_params[sample_idx]
        
        # Reconstruct full solution vectors
        F_full = np.zeros(len(nodes))
        F_full[interior_nodes] = F_interior[sample_idx]
        
        alpha_full = np.zeros(len(nodes))
        alpha_full[interior_nodes] = alpha_interior[sample_idx]
        
        # F_interior 3D surface
        ax1 = fig.add_subplot(n_3d_samples, 2, 2*i+1, projection='3d')
        ax1.plot_trisurf(nodes[:, 0], nodes[:, 1], F_full, triangles=elements, 
                        cmap='viridis', alpha=0.8)
        ax1.set_title(f'Sample {sample_idx}: F_interior 3D (k={k_vals})')
        ax1.set_xlabel('x')
        ax1.set_ylabel('y')
        ax1.set_zlabel('F value')
        
        # alpha_interior 3D surface
        ax2 = fig.add_subplot(n_3d_samples, 2, 2*i+2, projection='3d')
        ax2.plot_trisurf(nodes[:, 0], nodes[:, 1], alpha_full, triangles=elements, 
                        cmap='plasma', alpha=0.8)
        ax2.set_title(f'Sample {sample_idx}: α_interior 3D (k={k_vals})')
        ax2.set_xlabel('x')
        ax2.set_ylabel('y')
        ax2.set_zlabel('α value')
    
    plt.tight_layout()
    plt.savefig('plots/random_samples_3d.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    # 4. Input-Output comparison for one sample
    sample_idx = sample_indices[0]
    k_vals = k_params[sample_idx]
    
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    
    # 1D vector plots
    axes[0, 0].plot(F_interior[sample_idx], 'b-', linewidth=1.5)
    axes[0, 0].set_title(f'Input: F_interior (k={k_vals})')
    axes[0, 0].set_xlabel('DOF index')
    axes[0, 0].set_ylabel('F value')
    axes[0, 0].grid(True, alpha=0.3)
    
    axes[1, 0].plot(alpha_interior[sample_idx], 'r-', linewidth=1.5)
    axes[1, 0].set_title(f'Output: α_interior')
    axes[1, 0].set_xlabel('DOF index')
    axes[1, 0].set_ylabel('α value')
    axes[1, 0].grid(True, alpha=0.3)
    
    # Spatial contour plots
    F_full = np.zeros(len(nodes))
    F_full[interior_nodes] = F_interior[sample_idx]
    alpha_full = np.zeros(len(nodes))
    alpha_full[interior_nodes] = alpha_interior[sample_idx]
    
    im1 = axes[0, 1].tricontourf(triang, F_full, levels=20, cmap='viridis')
    axes[0, 1].set_title('Input: F_interior Spatial')
    axes[0, 1].set_aspect('equal')
    plt.colorbar(im1, ax=axes[0, 1])
    
    im2 = axes[1, 1].tricontourf(triang, alpha_full, levels=20, cmap='plasma')
    axes[1, 1].set_title('Output: α_interior Spatial')
    axes[1, 1].set_aspect('equal')
    plt.colorbar(im2, ax=axes[1, 1])
    
    # Scatter plot: F vs alpha values
    axes[0, 2].scatter(F_interior[sample_idx], alpha_interior[sample_idx], 
                      alpha=0.6, s=10, c='purple')
    axes[0, 2].set_xlabel('F_interior values')
    axes[0, 2].set_ylabel('α_interior values')
    axes[0, 2].set_title('F vs α Point-wise')
    axes[0, 2].grid(True, alpha=0.3)
    
    # Correlation coefficient
    corr = np.corrcoef(F_interior[sample_idx], alpha_interior[sample_idx])[0, 1]
    axes[0, 2].text(0.05, 0.95, f'Correlation: {corr:.3f}', 
                   transform=axes[0, 2].transAxes, 
                   bbox=dict(boxstyle="round", facecolor='wheat'))
    
    # Histogram comparison
    axes[1, 2].hist(F_interior[sample_idx], bins=30, alpha=0.7, color='blue', 
                   label='F_interior', density=True)
    axes[1, 2].hist(alpha_interior[sample_idx], bins=30, alpha=0.7, color='red', 
                   label='α_interior', density=True)
    axes[1, 2].set_xlabel('Value')
    axes[1, 2].set_ylabel('Density')
    axes[1, 2].set_title('Value Distributions')
    axes[1, 2].legend()
    axes[1, 2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('plots/sample_detailed_analysis.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"\n=== Random Sample Analysis ===")
    for i, sample_idx in enumerate(sample_indices):
        k_vals = k_params[sample_idx]
        F_norm = np.linalg.norm(F_interior[sample_idx])
        alpha_norm = np.linalg.norm(alpha_interior[sample_idx])
        print(f"Sample {sample_idx}: k={k_vals}, ||F||={F_norm:.4f}, ||α||={alpha_norm:.4f}")
    
    print(f"\nPlots saved:")
    print("- plots/random_samples_vectors.png (1D vector plots)")
    print("- plots/random_samples_spatial.png (2D spatial contours)")
    print("- plots/random_samples_3d.png (3D surface plots)")
    print("- plots/sample_detailed_analysis.png (detailed analysis of one sample)")

if __name__ == "__main__":
    plot_random_samples(n_samples=6)
