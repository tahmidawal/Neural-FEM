# -*- coding: utf-8 -*-
# Test Neural Network Generalization on Unseen Data
# Compare neural network performance on test cases it was never trained on

import numpy as np
import matplotlib.pyplot as plt
from fem_2d_neural import solve_2d_poisson_neural, solve_2d_poisson_fem
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import time
import glob

def get_training_data_samples():
    """Get sample k parameters from the training dataset"""
    print("Loading training data samples...")
    
    # Find the dataset file
    data_files = glob.glob('data/fem_2d_dataset_*samples_*.npz')
    if not data_files:
        print("No training dataset found. Using default samples.")
        return [
            {"k1": 1, "k2": 1, "k3": 2, "k4": 2, "description": "Training-like (1,1,2,2)"},
            {"k1": 2, "k2": 1, "k3": 1, "k4": 2, "description": "Training-like (2,1,1,2)"},
            {"k1": 1, "k2": 3, "k3": 1, "k4": 1, "description": "Training-like (1,3,1,1)"},
            {"k1": 3, "k2": 2, "k3": 2, "k4": 1, "description": "Training-like (3,2,2,1)"},
            {"k1": 2, "k2": 2, "k3": 3, "k4": 3, "description": "Training-like (2,2,3,3)"},
            {"k1": 1, "k2": 2, "k3": 3, "k4": 1, "description": "Training-like (1,2,3,1)"},
            {"k1": 3, "k2": 1, "k3": 2, "k4": 3, "description": "Training-like (3,1,2,3)"},
            {"k1": 2, "k2": 3, "k3": 1, "k4": 3, "description": "Training-like (2,3,1,3)"},
            {"k1": 1, "k2": 1, "k3": 3, "k4": 2, "description": "Training-like (1,1,3,2)"},
            {"k1": 3, "k2": 3, "k3": 1, "k4": 2, "description": "Training-like (3,3,1,2)"},
        ]
    
    # Load actual training data
    data_file = sorted(data_files)[-1]
    data = np.load(data_file)
    k_params = data['k_params']
    
    # Sample 10 random cases from training data
    np.random.seed(42)  # For reproducibility
    indices = np.random.choice(len(k_params), 10, replace=False)
    
    training_samples = []
    for i, idx in enumerate(indices):
        k1, k2, k3, k4 = k_params[idx]
        training_samples.append({
            "k1": int(k1), "k2": int(k2), "k3": int(k3), "k4": int(k4),
            "description": "Training sample ({},{},{},{})".format(int(k1), int(k2), int(k3), int(k4))
        })
    
    return training_samples

def test_with_timing(test_cases, test_type="Unseen"):
    """
    Test neural network with timing comparisons
    """
    print("=== Testing Neural Network: {} Data ===".format(test_type))
    
    results = []
    neural_times = []
    fem_times = []
    
    print("\\nRunning {} test cases with timing...\\n".format(len(test_cases)))
    
    for i, test_case in enumerate(test_cases):
        k1, k2, k3, k4 = test_case["k1"], test_case["k2"], test_case["k3"], test_case["k4"]
        description = test_case["description"]
        
        print("--- Test Case {}: {} ---".format(i+1, description))
        
        try:
            # Time neural network solution
            start_time = time.time()
            neural_result = solve_2d_poisson_neural(N=32, k1=k1, k2=k2, k3=k3, k4=k4, verbose=False)
            neural_time = time.time() - start_time
            neural_times.append(neural_time)
            
            # Time traditional FEM solution
            start_time = time.time()
            fem_result = solve_2d_poisson_fem(N=32, k1=k1, k2=k2, k3=k3, k4=k4, verbose=False)
            fem_time = time.time() - start_time
            fem_times.append(fem_time)
            
            # Get solution arrays for comparison
            U_neural = neural_result['solution']
            U_fem = fem_result['solution']
            
            # Compute Neural vs FEM error (the key metric)
            neural_fem_error = np.sqrt(np.mean((U_neural - U_fem)**2))
            fem_l2 = np.sqrt(np.mean(U_fem**2))
            neural_fem_rel = neural_fem_error / fem_l2 * 100 if fem_l2 > 0 else 0
            
            # Alpha interior comparison
            alpha_neural = neural_result['alpha_interior']
            alpha_fem = fem_result['alpha_interior']
            alpha_error = np.sqrt(np.mean((alpha_neural - alpha_fem)**2))
            alpha_fem_l2 = np.sqrt(np.mean(alpha_fem**2))
            alpha_rel_error = alpha_error / alpha_fem_l2 * 100 if alpha_fem_l2 > 0 else 0
            
            # Store results
            result = {
                'k_params': (k1, k2, k3, k4),
                'description': description,
                'neural_vs_fem_rel': neural_fem_rel,
                'alpha_rel_error': alpha_rel_error,
                'neural_time': neural_time,
                'fem_time': fem_time,
                'speedup': fem_time / neural_time if neural_time > 0 else 0,
                'solutions': {
                    'neural': U_neural,
                    'fem': U_fem
                },
                'solution_ranges': {
                    'neural': (U_neural.min(), U_neural.max()),
                    'fem': (U_fem.min(), U_fem.max())
                }
            }
            results.append(result)
            
            # Print results for this test case
            print("Neural vs FEM:        {:.4f}% relative error (KEY METRIC)".format(neural_fem_rel))
            print("Alpha coefficients:   {:.4f}% relative error".format(alpha_rel_error))
            print("Neural time: {:.4f}s, FEM time: {:.4f}s, Speedup: {:.2f}x".format(
                neural_time, fem_time, fem_time/neural_time if neural_time > 0 else 0))
            
            # Check if neural network is performing well
            if neural_fem_rel < 1.0:
                print("✅ Neural network performs excellently (< 1% error vs FEM)")
            elif neural_fem_rel < 5.0:
                print("✅ Neural network performs well (< 5% error vs FEM)")
            elif neural_fem_rel < 10.0:
                print("⚠️  Neural network has moderate error (< 10% vs FEM)")
            else:
                print("❌ Neural network has high error (> 10% vs FEM)")
                
        except Exception as e:
            print("❌ Error in test case: {}".format(e))
            result = {
                'k_params': (k1, k2, k3, k4),
                'description': description,
                'error': str(e)
            }
            results.append(result)
        
        print()
    
    return results, neural_times, fem_times

def plot_comprehensive_results(unseen_results, training_results, unseen_times, training_times):
    """Plot comprehensive results including solutions, errors, and timing"""
    print("=== Comprehensive Results Analysis ===")
    
    # Filter successful results
    unseen_success = [r for r in unseen_results if 'error' not in r]
    training_success = [r for r in training_results if 'error' not in r]
    
    if not unseen_success or not training_success:
        print("Insufficient successful test cases to analyze.")
        return
    
    # Create comprehensive figure with multiple subplots
    fig = plt.figure(figsize=(20, 24))
    
    # === PART 1: Solution Visualizations (First 3 cases from each set) ===
    print("Creating solution visualizations...")
    
    for case_idx in range(min(3, len(unseen_success), len(training_success))):
        # Unseen data case
        unseen_case = unseen_success[case_idx]
        U_neural = unseen_case['solutions']['neural']
        U_fem = unseen_case['solutions']['fem']
        
        # Create coordinate arrays for plotting
        N = int(np.sqrt(len(U_neural))) - 1
        x = np.linspace(0, 1, N+1)
        y = np.linspace(0, 1, N+1)
        X, Y = np.meshgrid(x, y)
        U_neural = U_neural.reshape(N+1, N+1)
        U_fem = U_fem.reshape(N+1, N+1)
        
        # Row for unseen case
        row_start = case_idx * 6 + 1
        
        # Neural solution
        ax = plt.subplot(9, 3, row_start)
        contour = ax.contourf(X, Y, U_neural, levels=15, cmap='viridis')
        ax.set_title('Unseen {}: Neural\\n{}'.format(case_idx+1, unseen_case['k_params']), fontsize=10)
        ax.set_aspect('equal')
        plt.colorbar(contour, ax=ax, shrink=0.8)
        
        # FEM solution
        ax = plt.subplot(9, 3, row_start + 1)
        contour = ax.contourf(X, Y, U_fem, levels=15, cmap='viridis')
        ax.set_title('Unseen {}: FEM'.format(case_idx+1), fontsize=10)
        ax.set_aspect('equal')
        plt.colorbar(contour, ax=ax, shrink=0.8)
        
        # Error (Neural vs FEM)
        ax = plt.subplot(9, 3, row_start + 2)
        error = np.abs(U_neural - U_fem)
        contour = ax.contourf(X, Y, error, levels=15, cmap='Reds')
        ax.set_title('|Neural-FEM|\\nErr: {:.4f}%'.format(unseen_case['neural_vs_fem_rel']), fontsize=10)
        ax.set_aspect('equal')
        plt.colorbar(contour, ax=ax, shrink=0.8)
        
        # Training data case
        training_case = training_success[case_idx]
        U_neural_tr = training_case['solutions']['neural']
        U_fem_tr = training_case['solutions']['fem']
        
        # Create coordinate arrays for training case
        N_tr = int(np.sqrt(len(U_neural_tr))) - 1
        x_tr = np.linspace(0, 1, N_tr+1)
        y_tr = np.linspace(0, 1, N_tr+1)
        X_tr, Y_tr = np.meshgrid(x_tr, y_tr)
        U_neural_tr = U_neural_tr.reshape(N_tr+1, N_tr+1)
        U_fem_tr = U_fem_tr.reshape(N_tr+1, N_tr+1)
        
        # Row for training case
        row_start_tr = row_start + 3
        
        # Neural solution
        ax = plt.subplot(9, 3, row_start_tr)
        contour = ax.contourf(X_tr, Y_tr, U_neural_tr, levels=15, cmap='viridis')
        ax.set_title('Training {}: Neural\\n{}'.format(case_idx+1, training_case['k_params']), fontsize=10)
        ax.set_aspect('equal')
        plt.colorbar(contour, ax=ax, shrink=0.8)
        
        # FEM solution
        ax = plt.subplot(9, 3, row_start_tr + 1)
        contour = ax.contourf(X_tr, Y_tr, U_fem_tr, levels=15, cmap='viridis')
        ax.set_title('Training {}: FEM'.format(case_idx+1), fontsize=10)
        ax.set_aspect('equal')
        plt.colorbar(contour, ax=ax, shrink=0.8)
        
        # Error (Neural vs FEM)
        ax = plt.subplot(9, 3, row_start_tr + 2)
        error_tr = np.abs(U_neural_tr - U_fem_tr)
        contour = ax.contourf(X_tr, Y_tr, error_tr, levels=15, cmap='Reds')
        ax.set_title('|Neural-FEM|\\nErr: {:.4f}%'.format(training_case['neural_vs_fem_rel']), fontsize=10)
        ax.set_aspect('equal')
        plt.colorbar(contour, ax=ax, shrink=0.8)
    
    plt.tight_layout()
    plt.savefig('comprehensive_solution_comparison.png', dpi=150, bbox_inches='tight')
    print("Solution comparison plot saved to: comprehensive_solution_comparison.png")
    plt.close()
    
    # === PART 1B: Create separate plots for unseen and training data ===
    
    # Unseen data only plot
    fig = plt.figure(figsize=(15, 12))
    for case_idx in range(min(3, len(unseen_success))):
        unseen_case = unseen_success[case_idx]
        U_neural = unseen_case['solutions']['neural']
        U_fem = unseen_case['solutions']['fem']
        
        # Create coordinate arrays for plotting
        N = int(np.sqrt(len(U_neural))) - 1
        x = np.linspace(0, 1, N+1)
        y = np.linspace(0, 1, N+1)
        X, Y = np.meshgrid(x, y)
        U_neural = U_neural.reshape(N+1, N+1)
        U_fem = U_fem.reshape(N+1, N+1)
        
        # Row for unseen case
        row_start = case_idx * 3 + 1
        
        # Neural solution
        ax = plt.subplot(3, 3, row_start)
        contour = ax.contourf(X, Y, U_neural, levels=15, cmap='viridis')
        ax.set_title('Unseen {}: Neural\\n{}'.format(case_idx+1, unseen_case['k_params']), fontsize=12)
        ax.set_aspect('equal')
        plt.colorbar(contour, ax=ax, shrink=0.8)
        
        # FEM solution
        ax = plt.subplot(3, 3, row_start + 1)
        contour = ax.contourf(X, Y, U_fem, levels=15, cmap='viridis')
        ax.set_title('Unseen {}: FEM'.format(case_idx+1), fontsize=12)
        ax.set_aspect('equal')
        plt.colorbar(contour, ax=ax, shrink=0.8)
        
        # Error (Neural vs FEM)
        ax = plt.subplot(3, 3, row_start + 2)
        error = np.abs(U_neural - U_fem)
        contour = ax.contourf(X, Y, error, levels=15, cmap='Reds')
        ax.set_title('|Neural-FEM|\\nErr: {:.4f}%'.format(unseen_case['neural_vs_fem_rel']), fontsize=12)
        ax.set_aspect('equal')
        plt.colorbar(contour, ax=ax, shrink=0.8)
    
    plt.suptitle('Neural Network Performance on UNSEEN Data', fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig('comprehensive_solution_comparison_unseen.png', dpi=150, bbox_inches='tight')
    print("Unseen data comparison plot saved to: comprehensive_solution_comparison_unseen.png")
    plt.close()
    
    # Training (seen) data only plot
    fig = plt.figure(figsize=(15, 12))
    for case_idx in range(min(3, len(training_success))):
        training_case = training_success[case_idx]
        U_neural_tr = training_case['solutions']['neural']
        U_fem_tr = training_case['solutions']['fem']
        
        # Create coordinate arrays for training case
        N_tr = int(np.sqrt(len(U_neural_tr))) - 1
        x_tr = np.linspace(0, 1, N_tr+1)
        y_tr = np.linspace(0, 1, N_tr+1)
        X_tr, Y_tr = np.meshgrid(x_tr, y_tr)
        U_neural_tr = U_neural_tr.reshape(N_tr+1, N_tr+1)
        U_fem_tr = U_fem_tr.reshape(N_tr+1, N_tr+1)
        
        # Row for training case
        row_start = case_idx * 3 + 1
        
        # Neural solution
        ax = plt.subplot(3, 3, row_start)
        contour = ax.contourf(X_tr, Y_tr, U_neural_tr, levels=15, cmap='viridis')
        ax.set_title('Training {}: Neural\\n{}'.format(case_idx+1, training_case['k_params']), fontsize=12)
        ax.set_aspect('equal')
        plt.colorbar(contour, ax=ax, shrink=0.8)
        
        # FEM solution
        ax = plt.subplot(3, 3, row_start + 1)
        contour = ax.contourf(X_tr, Y_tr, U_fem_tr, levels=15, cmap='viridis')
        ax.set_title('Training {}: FEM'.format(case_idx+1), fontsize=12)
        ax.set_aspect('equal')
        plt.colorbar(contour, ax=ax, shrink=0.8)
        
        # Error (Neural vs FEM)
        ax = plt.subplot(3, 3, row_start + 2)
        error_tr = np.abs(U_neural_tr - U_fem_tr)
        contour = ax.contourf(X_tr, Y_tr, error_tr, levels=15, cmap='Reds')
        ax.set_title('|Neural-FEM|\\nErr: {:.4f}%'.format(training_case['neural_vs_fem_rel']), fontsize=12)
        ax.set_aspect('equal')
        plt.colorbar(contour, ax=ax, shrink=0.8)
    
    plt.suptitle('Neural Network Performance on TRAINING (SEEN) Data', fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig('comprehensive_solution_comparison_seen.png', dpi=150, bbox_inches='tight')
    print("Training (seen) data comparison plot saved to: comprehensive_solution_comparison_seen.png")
    plt.close()
    
    # === PART 2: Error Analysis and Timing ===
    fig, axes = plt.subplots(3, 3, figsize=(18, 15))
    
    # Extract data
    unseen_neural_vs_fem = [r['neural_vs_fem_rel'] for r in unseen_success]
    unseen_speedups = [r['speedup'] for r in unseen_success]
    unseen_alpha_errors = [r['alpha_rel_error'] for r in unseen_success]
    
    training_neural_vs_fem = [r['neural_vs_fem_rel'] for r in training_success]
    training_speedups = [r['speedup'] for r in training_success]
    training_alpha_errors = [r['alpha_rel_error'] for r in training_success]
    
    # Create separate plot for Test Case vs Relative Error (Main Plot)
    plt.figure(figsize=(14, 8))
    
    # Combine all test cases
    all_errors = unseen_neural_vs_fem + training_neural_vs_fem
    all_labels = ['Unseen'] * len(unseen_neural_vs_fem) + ['Training'] * len(training_neural_vs_fem)
    colors = ['red'] * len(unseen_neural_vs_fem) + ['blue'] * len(training_neural_vs_fem)
    
    x_pos = np.arange(len(all_errors))
    bars = plt.bar(x_pos, all_errors, color=colors, alpha=0.7, width=0.8)
    
    # Add value labels on bars
    for i, (bar, error) in enumerate(zip(bars, all_errors)):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f'{error:.3f}%', ha='center', va='bottom', fontsize=10)
    
    # Add legend
    from matplotlib.patches import Patch
    legend_elements = [Patch(facecolor='red', alpha=0.7, label='Unseen Data'),
                      Patch(facecolor='blue', alpha=0.7, label='Training Data')]
    plt.legend(handles=legend_elements, fontsize=12)
    
    plt.xlabel('Test Case', fontsize=12)
    plt.ylabel('Relative Error (%)', fontsize=12)
    plt.title('2D Neural FEM Performance: Test Case vs Relative Error', fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3, axis='y')
    plt.xticks(range(len(all_errors)))
    
    # Add performance threshold lines
    plt.axhline(y=1.0, color='orange', linestyle='--', alpha=0.7, label='1% threshold')
    plt.axhline(y=5.0, color='red', linestyle='--', alpha=0.7, label='5% threshold')
    
    plt.tight_layout()
    plt.savefig('test_case_vs_relative_error_2d.png', dpi=150, bbox_inches='tight')
    print("Main performance plot saved to: test_case_vs_relative_error_2d.png")
    plt.close()
    
    # Plot 1: Neural vs FEM (Main Performance Metric) - for the comprehensive analysis
    ax1 = axes[0, 0]
    x_pos = np.arange(len(unseen_neural_vs_fem))
    width = 0.35
    ax1.bar(x_pos - width/2, unseen_neural_vs_fem, width, label='Unseen Data', alpha=0.7, color='red')
    ax1.bar(x_pos + width/2, training_neural_vs_fem, width, label='Training Data', alpha=0.7, color='blue')
    ax1.set_xlabel('Test Case')
    ax1.set_ylabel('Relative Error (%)')
    ax1.set_title('Neural vs FEM (KEY METRIC)')
    ax1.axhline(y=1.0, color='orange', linestyle='--', label='1% threshold')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    ax1.set_yscale('log')
    
    # Plot 2: Alpha Coefficients Error
    ax2 = axes[0, 1]
    ax2.bar(x_pos - width/2, unseen_alpha_errors, width, label='Unseen Data', alpha=0.7, color='red')
    ax2.bar(x_pos + width/2, training_alpha_errors, width, label='Training Data', alpha=0.7, color='blue')
    ax2.set_xlabel('Test Case')
    ax2.set_ylabel('Relative Error (%)')
    ax2.set_title('Alpha Coefficients Error')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    ax2.set_yscale('log')
    
    # Plot 3: Solution Ranges Comparison
    ax3 = axes[0, 2]
    unseen_neural_ranges = [r['solution_ranges']['neural'] for r in unseen_success]
    unseen_fem_ranges = [r['solution_ranges']['fem'] for r in unseen_success]
    
    neural_mins = [r[0] for r in unseen_neural_ranges]
    neural_maxs = [r[1] for r in unseen_neural_ranges]
    fem_mins = [r[0] for r in unseen_fem_ranges]
    fem_maxs = [r[1] for r in unseen_fem_ranges]
    
    ax3.scatter(fem_mins, neural_mins, alpha=0.7, color='blue', label='Min values')
    ax3.scatter(fem_maxs, neural_maxs, alpha=0.7, color='red', label='Max values')
    
    # Perfect correlation line
    all_vals = neural_mins + neural_maxs + fem_mins + fem_maxs
    min_val, max_val = min(all_vals), max(all_vals)
    ax3.plot([min_val, max_val], [min_val, max_val], 'k--', alpha=0.5, label='Perfect match')
    
    ax3.set_xlabel('FEM Solution Range')
    ax3.set_ylabel('Neural Solution Range')
    ax3.set_title('Solution Range Correlation')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # Plot 4: Speedup Comparison
    ax4 = axes[1, 0]
    ax4.bar(x_pos - width/2, unseen_speedups, width, label='Unseen Data', alpha=0.7, color='green')
    ax4.bar(x_pos + width/2, training_speedups, width, label='Training Data', alpha=0.7, color='orange')
    ax4.set_xlabel('Test Case')
    ax4.set_ylabel('Speedup (FEM time / Neural time)')
    ax4.set_title('Neural Network Speedup')
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    
    # Plot 5: Timing Comparison
    ax5 = axes[1, 1]
    neural_times_unseen = [r['neural_time'] for r in unseen_success]
    fem_times_unseen = [r['fem_time'] for r in unseen_success]
    neural_times_training = [r['neural_time'] for r in training_success]
    fem_times_training = [r['fem_time'] for r in training_success]
    
    ax5.bar(x_pos - width/2, neural_times_unseen, width, label='Neural (Unseen)', alpha=0.7, color='red')
    ax5.bar(x_pos + width/2, fem_times_unseen, width, label='FEM (Unseen)', alpha=0.7, color='blue')
    ax5.set_xlabel('Test Case')
    ax5.set_ylabel('Time (seconds)')
    ax5.set_title('Computation Time Comparison')
    ax5.legend()
    ax5.grid(True, alpha=0.3)
    ax5.set_yscale('log')
    
    # Plot 6: Error Distribution
    ax6 = axes[1, 2]
    all_unseen_errors = unseen_neural_vs_fem
    all_training_errors = training_neural_vs_fem
    ax6.hist(all_unseen_errors, bins=10, alpha=0.7, label='Unseen Data', color='red')
    ax6.hist(all_training_errors, bins=10, alpha=0.7, label='Training Data', color='blue')
    ax6.set_xlabel('Neural vs FEM Error (%)')
    ax6.set_ylabel('Frequency')
    ax6.set_title('Error Distribution')
    ax6.legend()
    ax6.grid(True, alpha=0.3)
    
    # Plot 7: Speedup Distribution
    ax7 = axes[2, 0]
    ax7.hist(unseen_speedups, bins=10, alpha=0.7, label='Unseen Data', color='green')
    ax7.hist(training_speedups, bins=10, alpha=0.7, label='Training Data', color='orange')
    ax7.set_xlabel('Speedup Factor')
    ax7.set_ylabel('Frequency')
    ax7.set_title('Speedup Distribution')
    ax7.legend()
    ax7.grid(True, alpha=0.3)
    
    # Plot 8: Performance Summary
    ax8 = axes[2, 1]
    categories = ['< 0.1%', '0.1-1%', '1-5%', '5-10%', '> 10%']
    unseen_counts = [
        sum(1 for e in unseen_neural_vs_fem if e < 0.1),
        sum(1 for e in unseen_neural_vs_fem if 0.1 <= e < 1.0),
        sum(1 for e in unseen_neural_vs_fem if 1.0 <= e < 5.0),
        sum(1 for e in unseen_neural_vs_fem if 5.0 <= e < 10.0),
        sum(1 for e in unseen_neural_vs_fem if e >= 10.0)
    ]
    training_counts = [
        sum(1 for e in training_neural_vs_fem if e < 0.1),
        sum(1 for e in training_neural_vs_fem if 0.1 <= e < 1.0),
        sum(1 for e in training_neural_vs_fem if 1.0 <= e < 5.0),
        sum(1 for e in training_neural_vs_fem if 5.0 <= e < 10.0),
        sum(1 for e in training_neural_vs_fem if e >= 10.0)
    ]
    
    x_cat = np.arange(len(categories))
    ax8.bar(x_cat - width/2, unseen_counts, width, label='Unseen Data', alpha=0.7, color='red')
    ax8.bar(x_cat + width/2, training_counts, width, label='Training Data', alpha=0.7, color='blue')
    ax8.set_xlabel('Error Range')
    ax8.set_ylabel('Number of Cases')
    ax8.set_title('Performance Breakdown')
    ax8.set_xticks(x_cat)
    ax8.set_xticklabels(categories, rotation=45)
    ax8.legend()
    ax8.grid(True, alpha=0.3)
    
    # Plot 9: Summary Statistics
    ax9 = axes[2, 2]
    ax9.axis('off')
    
    # Calculate statistics
    unseen_stats = {
        'mean_error': np.mean(unseen_neural_vs_fem),
        'std_error': np.std(unseen_neural_vs_fem),
        'max_error': np.max(unseen_neural_vs_fem),
        'mean_speedup': np.mean(unseen_speedups),
        'min_speedup': np.min(unseen_speedups),
        'max_speedup': np.max(unseen_speedups)
    }
    
    training_stats = {
        'mean_error': np.mean(training_neural_vs_fem),
        'std_error': np.std(training_neural_vs_fem),
        'max_error': np.max(training_neural_vs_fem),
        'mean_speedup': np.mean(training_speedups),
        'min_speedup': np.min(training_speedups),
        'max_speedup': np.max(training_speedups)
    }
    
    stats_text = """
    UNSEEN DATA STATISTICS:
    Mean Error: {:.4f}%
    Max Error: {:.4f}%
    Mean Speedup: {:.2f}x
    Max Speedup: {:.2f}x
    
    TRAINING DATA STATISTICS:
    Mean Error: {:.4f}%
    Max Error: {:.4f}%
    Mean Speedup: {:.2f}x
    Max Speedup: {:.2f}x
    """.format(
        unseen_stats['mean_error'], unseen_stats['max_error'],
        unseen_stats['mean_speedup'], unseen_stats['max_speedup'],
        training_stats['mean_error'], training_stats['max_error'],
        training_stats['mean_speedup'], training_stats['max_speedup']
    )
    
    ax9.text(0.1, 0.5, stats_text, fontsize=12, verticalalignment='center',
             bbox=dict(boxstyle="round,pad=0.3", facecolor="lightgray"))
    ax9.set_title('Summary Statistics')
    
    plt.tight_layout()
    plt.savefig('comprehensive_analysis_results.png', dpi=150, bbox_inches='tight')
    print("Comprehensive analysis plot saved to: comprehensive_analysis_results.png")
    plt.close()
    
    return unseen_stats, training_stats

if __name__ == "__main__":
    print("=== Comprehensive Neural Network Evaluation ===")
    print("Testing on both unseen data and training data with timing analysis...")
    
    # Define unseen test cases (not in training data)
    unseen_test_cases = [
        # Simple cases
        {"k1": 1, "k2": 2, "k3": 0, "k4": 0, "description": "Single sinusoidal term (1,2,0,0)"},
        {"k1": 3, "k2": 3, "k3": 0, "k4": 0, "description": "Single sinusoidal term (3,3,0,0)"},
        
        # Moderate complexity
        {"k1": 1, "k2": 4, "k3": 2, "k4": 1, "description": "Mixed frequencies (1,4,2,1)"},
        {"k1": 2, "k2": 3, "k3": 4, "k4": 1, "description": "Mixed frequencies (2,3,4,1)"},
        
        # Higher frequencies (challenging)
        {"k1": 5, "k2": 2, "k3": 1, "k4": 6, "description": "High frequencies (5,2,1,6)"},
        {"k1": 4, "k2": 5, "k3": 3, "k4": 4, "description": "High frequencies (4,5,3,4)"},
        
        # Edge cases
        {"k1": 1, "k2": 1, "k3": 1, "k4": 1, "description": "All ones (1,1,1,1)"},
        {"k1": 6, "k2": 1, "k3": 1, "k4": 1, "description": "One high frequency (6,1,1,1)"},
        
        # Very challenging
        {"k1": 7, "k2": 3, "k3": 2, "k4": 8, "description": "Very high frequencies (7,3,2,8)"},
        {"k1": 3, "k2": 7, "k3": 5, "k4": 2, "description": "Very high frequencies (3,7,5,2)"},
    ]
    
    # Get training data samples
    training_test_cases = get_training_data_samples()
    
    print("\\n" + "="*60)
    print("PART 1: UNSEEN DATA EVALUATION")
    print("="*60)
    
    # Test on unseen data
    unseen_results, unseen_neural_times, unseen_fem_times = test_with_timing(unseen_test_cases, "Unseen")
    
    print("\\n" + "="*60)
    print("PART 2: TRAINING DATA EVALUATION")
    print("="*60)
    
    # Test on training data
    training_results, training_neural_times, training_fem_times = test_with_timing(training_test_cases, "Training")
    
    print("\\n" + "="*60)
    print("PART 3: COMPREHENSIVE ANALYSIS")
    print("="*60)
    
    # Create comprehensive plots and analysis
    unseen_stats, training_stats = plot_comprehensive_results(
        unseen_results, training_results, 
        unseen_neural_times, training_fem_times
    )
    
    print("\\n" + "="*60)
    print("FINAL SUMMARY")
    print("="*60)
    
    print("\\n🎯 UNSEEN DATA PERFORMANCE:")
    print("  Mean Neural vs FEM Error: {:.4f}%".format(unseen_stats['mean_error']))
    print("  Max Neural vs FEM Error:  {:.4f}%".format(unseen_stats['max_error']))
    print("  Mean Speedup: {:.2f}x".format(unseen_stats['mean_speedup']))
    print("  Max Speedup:  {:.2f}x".format(unseen_stats['max_speedup']))
    
    print("\\n🎯 TRAINING DATA PERFORMANCE:")
    print("  Mean Neural vs FEM Error: {:.4f}%".format(training_stats['mean_error']))
    print("  Max Neural vs FEM Error:  {:.4f}%".format(training_stats['max_error']))
    print("  Mean Speedup: {:.2f}x".format(training_stats['mean_speedup']))
    print("  Max Speedup:  {:.2f}x".format(training_stats['max_speedup']))
    
    # Overall assessment
    if unseen_stats['mean_error'] < 1.0 and training_stats['mean_error'] < 1.0:
        print("\\n🎉 EXCELLENT: Neural network shows outstanding performance on both unseen and training data!")
    elif unseen_stats['mean_error'] < 5.0 and training_stats['mean_error'] < 5.0:
        print("\\n✅ GOOD: Neural network shows good performance on both datasets!")
    else:
        print("\\n⚠️  MODERATE: Neural network shows mixed performance.")
    
    if unseen_stats['mean_speedup'] > 1.0:
        print("🚀 SPEED ADVANTAGE: Neural network is {:.2f}x faster than traditional FEM on average!".format(unseen_stats['mean_speedup']))
    
    print("\\n📊 FILES GENERATED:")
    print("  - test_case_vs_relative_error_2d.png (MAIN PLOT: Test case vs relative error)")
    print("  - comprehensive_solution_comparison.png (Combined solution visualizations)")
    print("  - comprehensive_solution_comparison_unseen.png (Unseen data only)")
    print("  - comprehensive_solution_comparison_seen.png (Training/seen data only)")
    print("  - comprehensive_analysis_results.png (Error and timing analysis)")
    
    print("\\n=== Comprehensive Evaluation Complete ===")
