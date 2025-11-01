#!/usr/bin/env python3
"""
Plot 5 random samples from the FEM dataset showing input-output pairs
"""

import numpy as np
import matplotlib.pyplot as plt
import os

def plot_random_samples(dataset_path, n_samples=5, save_dir="plots"):
    """Plot random samples showing input (source function) and output (solution) pairs"""
    
    # Load dataset
    print(f"Loading dataset from: {dataset_path}")
    data = np.load(dataset_path, allow_pickle=True)
    
    load_vectors = data['load_vectors']
    alpha_solutions = data['alpha_solutions']
    k1_values = data['k1_values']
    k2_values = data['k2_values']
    metadata = data['metadata'].item()
    x_interior = metadata['x_interior']
    
    print(f"Dataset loaded: {len(load_vectors)} samples")
    
    # Select random samples
    np.random.seed(42)  # For reproducibility
    random_indices = np.random.choice(len(load_vectors), n_samples, replace=False)
    
    # Create high-resolution x for smooth input function plotting
    x_fine = np.linspace(0, 1, 1000)
    
    # Create figure with subplots
    fig, axes = plt.subplots(n_samples, 2, figsize=(16, 3*n_samples))
    if n_samples == 1:
        axes = axes.reshape(1, -1)
    
    for i, idx in enumerate(random_indices):
        k1, k2 = k1_values[idx], k2_values[idx]
        
        # Left plot: Input source function f(x)
        ax_input = axes[i, 0]
        
        # Compute source function f(x) = sin(2πk1*x) + sin(2πk2*x)
        f_vals = np.sin(2*np.pi*k1*x_fine) + np.sin(2*np.pi*k2*x_fine)
        f1_vals = np.sin(2*np.pi*k1*x_fine)
        f2_vals = np.sin(2*np.pi*k2*x_fine)
        
        ax_input.plot(x_fine, f_vals, 'b-', linewidth=2, label=f'f(x) = sin(2π{k1}x) + sin(2π{k2}x)')
        ax_input.plot(x_fine, f1_vals, 'g--', linewidth=1.5, alpha=0.7, label=f'sin(2π{k1}x)')
        ax_input.plot(x_fine, f2_vals, 'r--', linewidth=1.5, alpha=0.7, label=f'sin(2π{k2}x)')
        
        ax_input.set_title(f'Sample {idx}: Input Source Function f(x)')
        ax_input.set_xlabel('x')
        ax_input.set_ylabel('f(x)')
        ax_input.legend()
        ax_input.grid(True, alpha=0.3)
        
        # Add statistics
        f_max = np.max(np.abs(f_vals))
        f_rms = np.sqrt(np.mean(f_vals**2))
        ax_input.text(0.02, 0.98, f'k1={k1}, k2={k2}\nmax|f|={f_max:.3f}\nRMS={f_rms:.3f}', 
                     transform=ax_input.transAxes, verticalalignment='top',
                     bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))
        
        # Right plot: Output solution (load vector F and alpha solution)
        ax_output = axes[i, 1]
        ax_output2 = ax_output.twinx()
        
        # Plot load vector F on left axis
        line1 = ax_output.plot(x_interior, load_vectors[idx], 'purple', linewidth=2, 
                              marker='o', markersize=2, label='Load vector F')
        ax_output.set_ylabel('F (Load Vector)', color='purple')
        ax_output.tick_params(axis='y', labelcolor='purple')
        
        # Plot alpha solution on right axis
        line2 = ax_output2.plot(x_interior, alpha_solutions[idx], 'orange', linewidth=2,
                               marker='s', markersize=2, label='Solution α')
        ax_output2.set_ylabel('α (Solution)', color='orange')
        ax_output2.tick_params(axis='y', labelcolor='orange')
        
        ax_output.set_title(f'Sample {idx}: Output (Load Vector F & Solution α)')
        ax_output.set_xlabel('x (interior nodes)')
        ax_output.grid(True, alpha=0.3)
        
        # Combined legend
        lines = line1 + line2
        labels = [l.get_label() for l in lines]
        ax_output.legend(lines, labels, loc='upper right')
        
        # Add statistics
        F_norm = np.linalg.norm(load_vectors[idx])
        alpha_norm = np.linalg.norm(alpha_solutions[idx])
        ax_output.text(0.02, 0.98, f'||F||₂={F_norm:.4f}\n||α||₂={alpha_norm:.4f}', 
                      transform=ax_output.transAxes, verticalalignment='top',
                      bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8))
    
    plt.tight_layout()
    
    # Save plot
    os.makedirs(save_dir, exist_ok=True)
    filename = f"{save_dir}/random_input_output_samples.png"
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Random samples plot saved to: {filename}")
    
    # Print sample information
    print(f"\nSelected random samples:")
    for i, idx in enumerate(random_indices):
        k1, k2 = k1_values[idx], k2_values[idx]
        F_norm = np.linalg.norm(load_vectors[idx])
        alpha_norm = np.linalg.norm(alpha_solutions[idx])
        print(f"  Sample {idx}: k1={k1}, k2={k2}, ||F||₂={F_norm:.4f}, ||α||₂={alpha_norm:.4f}")

def main():
    """Main function"""
    # Find the dataset file
    data_dir = "data"
    dataset_files = [f for f in os.listdir(data_dir) if f.endswith('.npz') and '1000samples' in f]
    
    if not dataset_files:
        print("No 1000-sample dataset found!")
        return
    
    # Use the most recent file
    dataset_files.sort()
    latest_file = os.path.join(data_dir, dataset_files[-1])
    
    # Plot random samples
    plot_random_samples(latest_file, n_samples=5)

if __name__ == "__main__":
    main()
