#!/usr/bin/env python3
"""
Dataset loader and inspector for FEM load vector / alpha solution pairs
"""

import numpy as np
import matplotlib.pyplot as plt
import os

def load_dataset(filepath):
    """Load the FEM dataset from .npz file"""
    print(f"Loading dataset from: {filepath}")
    data = np.load(filepath, allow_pickle=True)
    
    # Extract components
    dataset = {
        'load_vectors': data['load_vectors'],
        'alpha_solutions': data['alpha_solutions'], 
        'k1_values': data['k1_values'],
        'k2_values': data['k2_values'],
        'k_pairs': data['k_pairs'],
        'errors': data['errors'],
        'metadata': data['metadata'].item()
    }
    
    print(f"Dataset loaded successfully!")
    print(f"  Samples: {dataset['load_vectors'].shape[0]}")
    print(f"  Load vector dimension: {dataset['load_vectors'].shape[1]}")
    print(f"  Alpha solution dimension: {dataset['alpha_solutions'].shape[1]}")
    print(f"  k1 range: [{np.min(dataset['k1_values'])}, {np.max(dataset['k1_values'])}]")
    print(f"  k2 range: [{np.min(dataset['k2_values'])}, {np.max(dataset['k2_values'])}]")
    
    return dataset

def visualize_dataset_samples(dataset, n_samples=6, save_dir="plots"):
    """Visualize some sample pairs from the dataset"""
    load_vectors = dataset['load_vectors']
    alpha_solutions = dataset['alpha_solutions']
    k1_values = dataset['k1_values']
    k2_values = dataset['k2_values']
    x_interior = dataset['metadata']['x_interior']
    
    # Select diverse samples
    indices = np.linspace(0, len(load_vectors)-1, n_samples, dtype=int)
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    axes = axes.flatten()
    
    for i, idx in enumerate(indices):
        if i >= len(axes):
            break
            
        ax = axes[i]
        
        # Create twin axis for different scales
        ax2 = ax.twinx()
        
        # Plot load vector on left axis
        line1 = ax.plot(x_interior, load_vectors[idx], 'b-', linewidth=2, 
                       label='Load vector F')
        ax.set_ylabel('F', color='b')
        ax.tick_params(axis='y', labelcolor='b')
        
        # Plot alpha solution on right axis  
        line2 = ax2.plot(x_interior, alpha_solutions[idx], 'r-', linewidth=2,
                        label='Alpha solution α')
        ax2.set_ylabel('α', color='r')
        ax2.tick_params(axis='y', labelcolor='r')
        
        k1, k2 = k1_values[idx], k2_values[idx]
        ax.set_title(f'Sample {idx}: k1={k1}, k2={k2}')
        ax.set_xlabel('x')
        ax.grid(True, alpha=0.3)
        
        # Combined legend
        lines = line1 + line2
        labels = [l.get_label() for l in lines]
        ax.legend(lines, labels, loc='upper right')
    
    plt.tight_layout()
    os.makedirs(save_dir, exist_ok=True)
    plt.savefig(f"{save_dir}/dataset_sample_pairs.png", dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Sample visualization saved to {save_dir}/dataset_sample_pairs.png")

def analyze_k_distribution(dataset, save_dir="plots"):
    """Analyze the distribution of k1, k2 values in the dataset"""
    k1_values = dataset['k1_values']
    k2_values = dataset['k2_values']
    
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    # k1 histogram
    axes[0].hist(k1_values, bins=15, alpha=0.7, color='blue', edgecolor='black')
    axes[0].set_title('Distribution of k1 values')
    axes[0].set_xlabel('k1')
    axes[0].set_ylabel('Count')
    axes[0].grid(True, alpha=0.3)
    
    # k2 histogram
    axes[1].hist(k2_values, bins=15, alpha=0.7, color='red', edgecolor='black')
    axes[1].set_title('Distribution of k2 values')
    axes[1].set_xlabel('k2')
    axes[1].set_ylabel('Count')
    axes[1].grid(True, alpha=0.3)
    
    # 2D histogram of (k1, k2) pairs
    axes[2].hist2d(k1_values, k2_values, bins=15, cmap='Blues')
    axes[2].set_title('2D Distribution of (k1, k2) pairs')
    axes[2].set_xlabel('k1')
    axes[2].set_ylabel('k2')
    
    plt.tight_layout()
    os.makedirs(save_dir, exist_ok=True)
    plt.savefig(f"{save_dir}/dataset_k_distribution.png", dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"k-value distribution plots saved to {save_dir}/dataset_k_distribution.png")

def main():
    """Main function to load and analyze the dataset"""
    # Find the most recent dataset file
    data_dir = "data"
    dataset_files = [f for f in os.listdir(data_dir) if f.endswith('.npz') and '1000samples' in f]
    
    if not dataset_files:
        print("No 1000-sample dataset found!")
        return
    
    # Use the most recent file
    dataset_files.sort()
    latest_file = os.path.join(data_dir, dataset_files[-1])
    
    # Load dataset
    dataset = load_dataset(latest_file)
    
    # Create visualizations
    print("\nCreating visualizations...")
    visualize_dataset_samples(dataset)
    analyze_k_distribution(dataset)
    
    # Print summary statistics
    print("\n" + "="*60)
    print("DATASET SUMMARY")
    print("="*60)
    
    load_vectors = dataset['load_vectors']
    alpha_solutions = dataset['alpha_solutions']
    
    print(f"Dataset file: {latest_file}")
    print(f"File size: {os.path.getsize(latest_file) / (1024*1024):.1f} MB")
    print(f"Number of samples: {len(load_vectors)}")
    print(f"Input dimension (load vectors): {load_vectors.shape[1]}")
    print(f"Output dimension (alpha solutions): {alpha_solutions.shape[1]}")
    
    # Data ranges
    F_min, F_max = np.min(load_vectors), np.max(load_vectors)
    alpha_min, alpha_max = np.min(alpha_solutions), np.max(alpha_solutions)
    
    print(f"\nData ranges:")
    print(f"  Load vectors F: [{F_min:.6f}, {F_max:.6f}]")
    print(f"  Alpha solutions α: [{alpha_min:.6f}, {alpha_max:.6f}]")
    
    # Norms
    F_norms = np.linalg.norm(load_vectors, axis=1)
    alpha_norms = np.linalg.norm(alpha_solutions, axis=1)
    
    print(f"\nNorm statistics:")
    print(f"  ||F||₂: mean={np.mean(F_norms):.4f}, std={np.std(F_norms):.4f}")
    print(f"  ||α||₂: mean={np.mean(alpha_norms):.4f}, std={np.std(alpha_norms):.4f}")
    
    print("="*60)
    
    return dataset

if __name__ == "__main__":
    dataset = main()
