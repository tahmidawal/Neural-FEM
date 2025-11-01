# -*- coding: utf-8 -*-
# Simple script to inspect the dataset format and show sample data

import numpy as np
import os

def inspect_dataset():
    """Load and inspect the dataset"""
    
    # Find the dataset file
    data_dir = "data"
    dataset_files = [f for f in os.listdir(data_dir) if f.endswith('.npz')]
    latest_file = sorted(dataset_files)[-1]
    dataset_path = os.path.join(data_dir, latest_file)
    
    print(f"Loading: {dataset_path}")
    
    # Load the dataset
    data = np.load(dataset_path)
    
    print("\n=== Dataset Contents ===")
    for key in data.files:
        arr = data[key]
        if hasattr(arr, 'shape'):
            print(f"{key}: shape {arr.shape}, dtype {arr.dtype}")
        else:
            print(f"{key}: {arr}")
    
    # Extract main arrays
    F_interior = data['F_interior']      # Input: load vectors
    alpha_interior = data['alpha_interior']  # Output: solution coefficients
    k_params = data['k_params']          # Parameters used to generate each sample
    
    n_samples, n_dofs = F_interior.shape
    
    print(f"\n=== Training Data Format ===")
    print(f"Input (F_interior): {F_interior.shape} - Load vectors")
    print(f"Output (alpha_interior): {alpha_interior.shape} - Solution coefficients") 
    print(f"Parameters (k_params): {k_params.shape} - [k1, k2, k3, k4] for each sample")
    
    print(f"\n=== Sample Data ===")
    sample_idx = 0
    print(f"Sample {sample_idx}:")
    print(f"  k parameters: {k_params[sample_idx]}")
    print(f"  F_interior[0:5]: {F_interior[sample_idx, :5]}")
    print(f"  alpha_interior[0:5]: {alpha_interior[sample_idx, :5]}")
    print(f"  F_interior norm: {np.linalg.norm(F_interior[sample_idx]):.6f}")
    print(f"  alpha_interior norm: {np.linalg.norm(alpha_interior[sample_idx]):.6f}")
    
    print(f"\n=== Data Statistics ===")
    print(f"F_interior range: [{F_interior.min():.6f}, {F_interior.max():.6f}]")
    print(f"alpha_interior range: [{alpha_interior.min():.6f}, {alpha_interior.max():.6f}]")
    print(f"F_interior std: {F_interior.std():.6f}")
    print(f"alpha_interior std: {alpha_interior.std():.6f}")
    
    # Show unique k parameter combinations
    unique_k_combos = len(set(tuple(row) for row in k_params))
    print(f"\nUnique k combinations: {unique_k_combos} out of {n_samples} samples")
    
    # Show some example k combinations
    print("\nFirst 10 k parameter combinations:")
    for i in range(min(10, n_samples)):
        print(f"  Sample {i}: k={k_params[i]}")
    
    return data

if __name__ == "__main__":
    data = inspect_dataset()
