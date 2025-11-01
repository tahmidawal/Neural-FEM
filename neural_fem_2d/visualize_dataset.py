# -*- coding: utf-8 -*-
# Visualize and analyze the generated 2D FEM dataset

import numpy as np
import matplotlib.pyplot as plt
import json
import os

def load_and_analyze_dataset(dataset_path):
    """Load and analyze the FEM dataset"""
    
    print(f"Loading dataset: {dataset_path}")
    
    # Load data
    data = np.load(dataset_path)
    F_interior = data['F_interior']
    alpha_interior = data['alpha_interior']
    k_params = data['k_params']
    nodes = data['nodes']
    elements = data['elements']
    interior_nodes = data['interior_nodes']
    
    n_samples, n_dofs = F_interior.shape
    
    print(f"Dataset shape: {n_samples} samples × {n_dofs} DOFs")
    print(f"k parameters shape: {k_params.shape}")
    
    # Load metadata if available
    metadata_path = dataset_path.replace('.npz', '_metadata.json')
    if os.path.exists(metadata_path):
        with open(metadata_path, 'r') as f:
            metadata = json.load(f)
        print(f"Generation time: {metadata['generation_time_seconds']:.1f} seconds")
    
    # Create visualizations
    os.makedirs("plots", exist_ok=True)
    
    # 1. k parameter distribution
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    
    for i, k_name in enumerate(['k1', 'k2', 'k3', 'k4']):
        row, col = i // 2, i % 2
        axes[row, col].hist(k_params[:, i], bins=15, alpha=0.7, edgecolor='black')
        axes[row, col].set_title(f'{k_name} Distribution')
        axes[row, col].set_xlabel(f'{k_name} value')
        axes[row, col].set_ylabel('Frequency')
        axes[row, col].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('plots/dataset_k_distribution.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    # 2. F_interior and alpha_interior statistics
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    
    # F_interior statistics
    F_norms = np.linalg.norm(F_interior, axis=1)
    axes[0,0].hist(F_norms, bins=50, alpha=0.7, color='blue', edgecolor='black')
    axes[0,0].set_title('F_interior L2 Norms')
    axes[0,0].set_xlabel('||F_interior||_2')
    axes[0,0].set_ylabel('Frequency')
    axes[0,0].grid(True, alpha=0.3)
    
    axes[0,1].hist(F_interior.flatten(), bins=100, alpha=0.7, color='blue', edgecolor='black')
    axes[0,1].set_title('F_interior Values Distribution')
    axes[0,1].set_xlabel('F value')
    axes[0,1].set_ylabel('Frequency')
    axes[0,1].grid(True, alpha=0.3)
    
    # Show a few sample F_interior vectors
    sample_indices = np.random.choice(n_samples, 5, replace=False)
    for idx in sample_indices:
        axes[0,2].plot(F_interior[idx], alpha=0.7, linewidth=1)
    axes[0,2].set_title('Sample F_interior Vectors')
    axes[0,2].set_xlabel('DOF index')
    axes[0,2].set_ylabel('F value')
    axes[0,2].grid(True, alpha=0.3)
    
    # alpha_interior statistics
    alpha_norms = np.linalg.norm(alpha_interior, axis=1)
    axes[1,0].hist(alpha_norms, bins=50, alpha=0.7, color='red', edgecolor='black')
    axes[1,0].set_title('α_interior L2 Norms')
    axes[1,0].set_xlabel('||α_interior||_2')
    axes[1,0].set_ylabel('Frequency')
    axes[1,0].grid(True, alpha=0.3)
    
    axes[1,1].hist(alpha_interior.flatten(), bins=100, alpha=0.7, color='red', edgecolor='black')
    axes[1,1].set_title('α_interior Values Distribution')
    axes[1,1].set_xlabel('α value')
    axes[1,1].set_ylabel('Frequency')
    axes[1,1].grid(True, alpha=0.3)
    
    # Show corresponding alpha_interior vectors
    for idx in sample_indices:
        axes[1,2].plot(alpha_interior[idx], alpha=0.7, linewidth=1)
    axes[1,2].set_title('Sample α_interior Vectors')
    axes[1,2].set_xlabel('DOF index')
    axes[1,2].set_ylabel('α value')
    axes[1,2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('plots/dataset_sample_analysis.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    # 3. Input-Output relationship analysis
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    # Correlation between F and alpha norms
    axes[0].scatter(F_norms, alpha_norms, alpha=0.6, s=10)
    axes[0].set_xlabel('||F_interior||_2')
    axes[0].set_ylabel('||α_interior||_2')
    axes[0].set_title('F vs α L2 Norms Correlation')
    axes[0].grid(True, alpha=0.3)
    
    # Correlation coefficient
    corr_coef = np.corrcoef(F_norms, alpha_norms)[0, 1]
    axes[0].text(0.05, 0.95, f'Correlation: {corr_coef:.3f}', 
                transform=axes[0].transAxes, bbox=dict(boxstyle="round", facecolor='wheat'))
    
    # Sample input-output pairs
    sample_idx = np.random.choice(n_samples)
    k_sample = k_params[sample_idx]
    
    axes[1].plot(F_interior[sample_idx], 'b-', linewidth=1, label='F_interior')
    axes[1].set_title(f'Sample Input (k={k_sample})')
    axes[1].set_xlabel('DOF index')
    axes[1].set_ylabel('F value')
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()
    
    axes[2].plot(alpha_interior[sample_idx], 'r-', linewidth=1, label='α_interior')
    axes[2].set_title(f'Corresponding Output')
    axes[2].set_xlabel('DOF index')
    axes[2].set_ylabel('α value')
    axes[2].grid(True, alpha=0.3)
    axes[2].legend()
    
    plt.tight_layout()
    plt.savefig('plots/dataset_input_output_analysis.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    # 4. k parameter vs output relationship
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    
    for i, k_name in enumerate(['k1', 'k2', 'k3', 'k4']):
        row, col = i // 2, i % 2
        axes[row, col].scatter(k_params[:, i], alpha_norms, alpha=0.6, s=10)
        axes[row, col].set_xlabel(f'{k_name}')
        axes[row, col].set_ylabel('||α_interior||_2')
        axes[row, col].set_title(f'{k_name} vs Solution Norm')
        axes[row, col].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('plots/dataset_k_vs_output.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    print("\n=== Dataset Analysis Complete ===")
    print(f"F_interior range: [{F_interior.min():.6f}, {F_interior.max():.6f}]")
    print(f"α_interior range: [{alpha_interior.min():.6f}, {alpha_interior.max():.6f}]")
    print(f"F_interior L2 norm range: [{F_norms.min():.6f}, {F_norms.max():.6f}]")
    print(f"α_interior L2 norm range: [{alpha_norms.min():.6f}, {alpha_norms.max():.6f}]")
    print(f"F-α correlation coefficient: {corr_coef:.6f}")
    
    print("\nVisualization files saved:")
    print("- plots/dataset_k_distribution.png")
    print("- plots/dataset_sample_analysis.png") 
    print("- plots/dataset_input_output_analysis.png")
    print("- plots/dataset_k_vs_output.png")
    
    return data

if __name__ == "__main__":
    # Find the most recent dataset file
    data_dir = "data"
    dataset_files = [f for f in os.listdir(data_dir) if f.endswith('.npz')]
    
    if not dataset_files:
        print("No dataset files found in data/ directory")
        exit(1)
    
    # Use the most recent file
    latest_file = sorted(dataset_files)[-1]
    dataset_path = os.path.join(data_dir, latest_file)
    
    # Load and analyze
    data = load_and_analyze_dataset(dataset_path)
