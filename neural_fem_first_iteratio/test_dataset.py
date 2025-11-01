#!/usr/bin/env python3
"""
Test script for dataset generation - generates a small dataset first to verify functionality
"""

import sys
import os
sys.path.append('.')

# Import the functions from fem_scenarios
from fem_scenarios import generate_dataset, analyze_dataset

def test_small_dataset():
    """Test with a small dataset first"""
    print("Testing dataset generation with 50 samples...")
    
    # Generate small dataset
    dataset, filepath = generate_dataset(n_samples=50, N=256, k_min=1, k_max=5)
    
    # Analyze the dataset
    analyze_dataset(dataset)
    
    print(f"\nTest dataset saved to: {filepath}")
    return dataset, filepath

def load_and_verify_dataset(filepath):
    """Load and verify the saved dataset"""
    import numpy as np
    
    print(f"\nLoading dataset from: {filepath}")
    data = np.load(filepath, allow_pickle=True)
    
    print("Dataset keys:", list(data.keys()))
    
    # Access the data
    load_vectors = data['load_vectors']
    alpha_solutions = data['alpha_solutions']
    k1_values = data['k1_values']
    k2_values = data['k2_values']
    metadata = data['metadata'].item()  # .item() to convert 0-d array to dict
    
    print(f"Load vectors shape: {load_vectors.shape}")
    print(f"Alpha solutions shape: {alpha_solutions.shape}")
    print(f"k1 values shape: {k1_values.shape}")
    print(f"k2 values shape: {k2_values.shape}")
    
    print(f"Metadata: {metadata}")
    
    # Show a few examples
    print(f"\nFirst 5 (k1, k2) pairs:")
    for i in range(min(5, len(k1_values))):
        print(f"  Sample {i}: k1={k1_values[i]}, k2={k2_values[i]}")
        print(f"    ||F||₂ = {np.linalg.norm(load_vectors[i]):.4f}")
        print(f"    ||α||₂ = {np.linalg.norm(alpha_solutions[i]):.4f}")
    
    return data

if __name__ == "__main__":
    # Test small dataset first
    dataset, filepath = test_small_dataset()
    
    # Load and verify
    loaded_data = load_and_verify_dataset(filepath)
    
    print("\n" + "="*50)
    print("TEST COMPLETED SUCCESSFULLY!")
    print("="*50)
