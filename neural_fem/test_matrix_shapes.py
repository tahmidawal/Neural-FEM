#!/usr/bin/env python3
"""
Test different matrix shapes for the FEM Two Matrix model
Similar to the spMV-ML approach that tested 2x324, 3x216, 4x162, 6x108
"""

import numpy as np
import torch
import json
import os
from datetime import datetime
from train_fem_two_matrix import FEM_TwoMatrix, load_fem_dataset, create_train_val_split, train_model, evaluate_model

def find_all_matrix_shapes(dim):
    """Find all possible matrix factorizations for the given dimension"""
    shapes = []
    for i in range(1, int(np.sqrt(dim)) + 1):
        if dim % i == 0:
            shapes.append((i, dim // i))
    return shapes

def test_all_shapes():
    """Test all possible matrix shapes for our 255-dimensional problem"""
    
    print("="*80)
    print("FEM TWO MATRIX MODEL - MATRIX SHAPE OPTIMIZATION")
    print("="*80)
    
    # Load dataset
    dataset_path = "data/fem_load_alpha_dataset_1000samples_20251028_181041.npz"
    load_vectors, alpha_solutions, k1_values, k2_values, metadata = load_fem_dataset(dataset_path)
    
    # Create train/val split
    train_data, val_data = create_train_val_split(load_vectors, alpha_solutions, k1_values, k2_values)
    
    # Find all possible matrix shapes
    vector_dim = load_vectors.shape[1]  # 255
    all_shapes = find_all_matrix_shapes(vector_dim)
    
    print(f"\nTesting all matrix shapes for dimension {vector_dim}:")
    print(f"Available shapes: {all_shapes}")
    
    # Test each shape
    results = {}
    
    for i, (m, n) in enumerate(all_shapes):
        print(f"\n{'='*60}")
        print(f"Testing shape {i+1}/{len(all_shapes)}: {m} x {n}")
        print(f"{'='*60}")
        
        try:
            # Create model
            model = FEM_TwoMatrix(vector_dim=vector_dim, matrix_shape=(m, n))
            
            print(f"Parameters: {model.total_params}")
            
            # Train model (shorter training for comparison)
            training_results = train_model(model, train_data, val_data, 
                                         epochs=300, lr=0.001, batch_size=64, device='cpu')
            
            # Evaluate model
            eval_results = evaluate_model(model, *val_data, device='cpu')
            
            # Store results
            results[f"{m}x{n}"] = {
                'matrix_shape': [m, n],
                'parameters': model.total_params,
                'best_val_loss': float(training_results['best_val_loss']),
                'final_train_loss': float(training_results['final_train_loss']),
                'mse': float(eval_results['mse']),
                'mae': float(eval_results['mae']),
                'max_error': float(eval_results['max_error']),
                'relative_error': float(eval_results['relative_error'])
            }
            
            print(f"✓ Shape {m}x{n} completed successfully")
            
        except Exception as e:
            print(f"✗ Shape {m}x{n} failed: {e}")
            results[f"{m}x{n}"] = {'error': str(e)}
    
    # Save results
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    save_dir = f"fem_matrix_shape_comparison_{timestamp}"
    os.makedirs(save_dir, exist_ok=True)
    
    with open(f"{save_dir}/all_shapes_results.json", 'w') as f:
        json.dump(results, f, indent=2)
    
    # Print summary
    print("\n" + "="*80)
    print("MATRIX SHAPE COMPARISON SUMMARY")
    print("="*80)
    
    # Sort by validation loss
    valid_results = {k: v for k, v in results.items() if 'error' not in v}
    sorted_results = sorted(valid_results.items(), key=lambda x: x[1]['best_val_loss'])
    
    print(f"{'Shape':<8} {'Params':<8} {'Val Loss':<12} {'MSE':<12} {'Rel Error':<10}")
    print("-" * 70)
    
    for shape_name, result in sorted_results:
        print(f"{shape_name:<8} {result['parameters']:<8} {result['best_val_loss']:<12.2e} "
              f"{result['mse']:<12.2e} {result['relative_error']:<10.3f}")
    
    print(f"\nBest performing shape: {sorted_results[0][0]} with validation loss {sorted_results[0][1]['best_val_loss']:.2e}")
    print(f"Results saved to: {save_dir}/all_shapes_results.json")
    
    return results, save_dir

def compare_with_spmv_performance():
    """Compare our FEM results with the spMV-ML performance"""
    
    # spMV-ML results for reference
    spmv_results = {
        "two_matrix_2x324": {"best_val_loss": 7.206026390251961e-16, "parameters": 105628},
        "two_matrix_3x216": {"best_val_loss": 8.526824732402183e-11, "parameters": 47313},
        "two_matrix_4x162": {"best_val_loss": 1.3746032578865197e-07, "parameters": 26908},
        "two_matrix_6x108": {"best_val_loss": 0.002260846784338355, "parameters": 12348}
    }
    
    print("\n" + "="*80)
    print("COMPARISON WITH spMV-ML PERFORMANCE")
    print("="*80)
    
    print("spMV-ML Results (648-dimensional):")
    print(f"{'Shape':<12} {'Params':<8} {'Val Loss':<12}")
    print("-" * 40)
    for name, result in spmv_results.items():
        shape = name.replace('two_matrix_', '')
        print(f"{shape:<12} {result['parameters']:<8} {result['best_val_loss']:<12.2e}")
    
    print(f"\nNote: Our FEM problem is 255-dimensional vs spMV-ML's 648-dimensional")
    print(f"The spMV-ML achieved near machine precision (7e-16) with 2x324 shape")
    print(f"Our best FEM result should be compared considering the different problem dimensions")

if __name__ == "__main__":
    # Test all matrix shapes
    results, save_dir = test_all_shapes()
    
    # Compare with spMV-ML
    compare_with_spmv_performance()
