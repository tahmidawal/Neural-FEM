# FEM Scenario Runner for 1D Poisson with Different k1, k2 Values
# Enhanced version of fem.py to run multiple scenarios and create comprehensive plots

import numpy as np
import math
import matplotlib.pyplot as plt
import pandas as pd
import os
from typing import List, Tuple, Dict

class FEMSolver:
    """1D Poisson FEM solver with P1 elements"""
    
    def __init__(self, N: int = 256):
        """
        Initialize FEM solver
        Args:
            N: Number of elements (resolution)
        """
        self.N = N
        self.x = np.linspace(0.0, 1.0, N+1)
        self.h = self.x[1] - self.x[0]
        self.n_int = N - 1  # number of interior DOFs
        
        # Assemble stiffness matrix (constant for all scenarios)
        self._assemble_stiffness_matrix()
        
    def _assemble_stiffness_matrix(self):
        """Assemble the stiffness matrix A for interior nodes"""
        diag = np.full(self.n_int, 2.0/self.h)
        off = np.full(self.n_int-1, -1.0/self.h)
        
        self.A = np.zeros((self.n_int, self.n_int))
        np.fill_diagonal(self.A, diag)
        np.fill_diagonal(self.A[1:], off)
        np.fill_diagonal(self.A[:,1:], off)
    
    def source_function(self, x: np.ndarray, k1: int, k2: int) -> np.ndarray:
        """Source function f(x) = sin(2π k1 x) + sin(2π k2 x)"""
        return np.sin(2*np.pi*k1*x) + np.sin(2*np.pi*k2*x)
    
    def exact_solution(self, x: np.ndarray, k1: int, k2: int) -> np.ndarray:
        """Exact solution for the given k1, k2"""
        a1 = (2*np.pi*k1)
        a2 = (2*np.pi*k2)
        return np.sin(a1*x)/a1**2 + np.sin(a2*x)/a2**2
    
    def exact_solution_prime(self, x: np.ndarray, k1: int, k2: int) -> np.ndarray:
        """Derivative of exact solution"""
        a1 = (2*np.pi*k1)
        a2 = (2*np.pi*k2)
        return np.cos(a1*x)/a1 + np.cos(a2*x)/a2
    
    def assemble_load_vector(self, k1: int, k2: int) -> np.ndarray:
        """Assemble load vector F using 2-point Gauss quadrature"""
        F = np.zeros(self.n_int)
        
        # 2-point Gauss on reference [-1,1]
        xi = np.array([-1/np.sqrt(3), 1/np.sqrt(3)])
        w = np.array([1.0, 1.0])
        
        for e in range(self.N):
            xa, xb = self.x[e], self.x[e+1]
            he = xb - xa
            iL, iR = e, e+1  # left and right global node IDs
            
            # local vector
            Fe = np.zeros(2)
            for q in range(2):
                xq = 0.5*(xa+xb) + 0.5*he*xi[q]   # map to physical x
                # P1 shape functions evaluated at xi
                phiL = 0.5*(1 - xi[q])
                phiR = 0.5*(1 + xi[q])
                f_val = self.source_function(xq, k1, k2)
                Fe[0] += f_val * phiL * w[q] * 0.5*he
                Fe[1] += f_val * phiR * w[q] * 0.5*he
            
            # scatter to global (skip boundaries)
            if 0 < iL < self.N:
                F[iL-1] += Fe[0]
            if 0 < iR < self.N:
                F[iR-1] += Fe[1]
        
        return F
    
    def solve(self, k1: int, k2: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Solve FEM system for given k1, k2
        Returns:
            alpha_int: Interior solution coefficients
            F: Load vector
            u_h: Full nodal solution (including boundaries)
        """
        # Assemble load vector
        F = self.assemble_load_vector(k1, k2)
        
        # Solve system
        alpha_int = np.linalg.solve(self.A, F)
        
        # Reconstruct full solution
        u_h = np.zeros(self.N+1)
        u_h[1:self.N] = alpha_int  # interior nodes
        # Boundary conditions: u_h[0] = u_h[N] = 0 (already set)
        
        return alpha_int, F, u_h
    
    def solve_custom_source(self, source_function) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Solve FEM system for custom source function
        Args:
            source_function: Function that takes x and returns f(x)
        Returns:
            alpha_int: Interior solution coefficients
            F: Load vector
            u_h: Full nodal solution (including boundaries)
        """
        # Assemble load vector with custom source
        F = self.assemble_load_vector_custom(source_function)
        
        # Solve system
        alpha_int = np.linalg.solve(self.A, F)
        
        # Reconstruct full solution
        u_h = np.zeros(self.N+1)
        u_h[1:self.N] = alpha_int  # interior nodes
        # Boundary conditions: u_h[0] = u_h[N] = 0 (already set)
        
        return alpha_int, F, u_h
    
    def assemble_load_vector_custom(self, source_function) -> np.ndarray:
        """Assemble load vector F using custom source function with 2-point Gauss quadrature"""
        F = np.zeros(self.n_int)
        
        # 2-point Gauss on reference [-1,1]
        xi = np.array([-1/np.sqrt(3), 1/np.sqrt(3)])
        w = np.array([1.0, 1.0])
        
        for e in range(self.N):
            xa, xb = self.x[e], self.x[e+1]
            he = xb - xa
            iL, iR = e, e+1  # left and right global node IDs
            
            # local vector
            Fe = np.zeros(2)
            for q in range(2):
                xq = 0.5*(xa+xb) + 0.5*he*xi[q]   # map to physical x
                # P1 shape functions evaluated at xi
                phiL = 0.5*(1 - xi[q])
                phiR = 0.5*(1 + xi[q])
                f_val = source_function(xq)
                Fe[0] += f_val * phiL * w[q] * 0.5*he
                Fe[1] += f_val * phiR * w[q] * 0.5*he
            
            # scatter to global (skip boundaries)
            if 0 < iL < self.N:
                F[iL-1] += Fe[0]
            if 0 < iR < self.N:
                F[iR-1] += Fe[1]
        
        return F
    
    def compute_errors(self, u_h: np.ndarray, k1: int, k2: int) -> Dict[str, float]:
        """Compute various error metrics"""
        u_ex_nodes = self.exact_solution(self.x, k1, k2)
        
        # Node-wise metrics
        mse_nodes = np.mean((u_h - u_ex_nodes)**2)
        l2_nodes = np.sqrt(np.trapz((u_h - u_ex_nodes)**2, self.x))
        
        # L2 and H1-seminorm errors via element-wise Gauss quadrature
        xi3 = np.array([-np.sqrt(3/5), 0.0, np.sqrt(3/5)])
        w3 = np.array([5/9, 8/9, 5/9])
        L2_sq = 0.0
        H1_sq = 0.0
        
        for e in range(self.N):
            xa, xb = self.x[e], self.x[e+1]
            he = xb - xa
            
            uL, uR = u_h[e], u_h[e+1]
            uh_prime = (uR - uL) / he
            
            for q in range(3):
                xq = 0.5*(xa+xb) + 0.5*he*xi3[q]
                phiL = 0.5*(1 - xi3[q])
                phiR = 0.5*(1 + xi3[q])
                uh_q = uL*phiL + uR*phiR
                ue_q = self.exact_solution(xq, k1, k2)
                L2_sq += (uh_q - ue_q)**2 * w3[q] * 0.5*he
                
                ue_prime_q = self.exact_solution_prime(xq, k1, k2)
                H1_sq += (uh_prime - ue_prime_q)**2 * w3[q] * 0.5*he
        
        return {
            'MSE_nodes': mse_nodes,
            'L2_error': np.sqrt(L2_sq),
            'H1_seminorm_error': np.sqrt(H1_sq),
            'L2_nodes': l2_nodes
        }

def run_scenarios(scenarios: List[Tuple[int, int]], N: int = 256) -> Dict:
    """
    Run FEM for multiple k1, k2 scenarios
    Args:
        scenarios: List of (k1, k2) tuples
        N: Number of elements
    Returns:
        Dictionary containing results for all scenarios
    """
    solver = FEMSolver(N)
    results = {}
    
    print(f"Running FEM simulations with N={N} elements...")
    print("Scenarios:", scenarios)
    
    for k1, k2 in scenarios:
        print(f"  Solving for k1={k1}, k2={k2}...")
        
        # Solve
        alpha_int, F, u_h = solver.solve(k1, k2)
        
        # Compute errors
        errors = solver.compute_errors(u_h, k1, k2)
        
        # Store results
        results[(k1, k2)] = {
            'alpha_int': alpha_int,
            'F': F,
            'u_h': u_h,
            'u_exact': solver.exact_solution(solver.x, k1, k2),
            'errors': errors,
            'x': solver.x,
            'x_interior': solver.x[1:-1]  # interior node positions
        }
    
    return results

def plot_load_vectors(results: Dict, save_dir: str = "plots"):
    """Plot load vectors for all scenarios"""
    plt.figure(figsize=(12, 8))
    
    scenarios = list(results.keys())
    n_scenarios = len(scenarios)
    
    # Create subplots
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    axes = axes.flatten()
    
    for i, (k1, k2) in enumerate(scenarios[:4]):  # Plot up to 4 scenarios
        if i >= len(axes):
            break
            
        ax = axes[i]
        data = results[(k1, k2)]
        
        # Plot load vector
        ax.plot(data['x_interior'], data['F'], 'b-', linewidth=2, marker='o', markersize=3)
        ax.set_title(f'Load Vector F - k1={k1}, k2={k2}')
        ax.set_xlabel('x (interior nodes)')
        ax.set_ylabel('F')
        ax.grid(True, alpha=0.3)
        
        # Add statistics
        F_max = np.max(np.abs(data['F']))
        F_norm = np.linalg.norm(data['F'])
        ax.text(0.02, 0.98, f'||F||₂ = {F_norm:.3f}\nmax|F| = {F_max:.3f}', 
                transform=ax.transAxes, verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    
    # Hide unused subplots
    for i in range(len(scenarios), len(axes)):
        axes[i].set_visible(False)
    
    plt.tight_layout()
    plt.savefig(f"{save_dir}/load_vectors_comparison.png", dpi=300, bbox_inches='tight')
    plt.close()
    
    # Single plot with all load vectors overlaid
    plt.figure(figsize=(12, 8))
    colors = ['blue', 'red', 'green', 'orange', 'purple', 'brown']
    
    for i, (k1, k2) in enumerate(scenarios):
        data = results[(k1, k2)]
        color = colors[i % len(colors)]
        plt.plot(data['x_interior'], data['F'], color=color, linewidth=2, 
                label=f'k1={k1}, k2={k2}', marker='o', markersize=2)
    
    plt.title('Load Vector Comparison - All Scenarios')
    plt.xlabel('x (interior nodes)')
    plt.ylabel('F')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(f"{save_dir}/load_vectors_overlay.png", dpi=300, bbox_inches='tight')
    plt.close()

def plot_alpha_coefficients(results: Dict, save_dir: str = "plots"):
    """Plot alpha coefficients (solution) for all scenarios"""
    scenarios = list(results.keys())
    
    # Individual plots
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    axes = axes.flatten()
    
    for i, (k1, k2) in enumerate(scenarios[:4]):
        if i >= len(axes):
            break
            
        ax = axes[i]
        data = results[(k1, k2)]
        
        # Plot alpha coefficients
        ax.plot(data['x_interior'], data['alpha_int'], 'r-', linewidth=2, 
                marker='s', markersize=3, label='α (FEM solution)')
        
        # Also plot exact solution at interior points for comparison
        u_exact_int = data['u_exact'][1:-1]
        ax.plot(data['x_interior'], u_exact_int, 'k--', linewidth=2, 
                alpha=0.7, label='Exact solution')
        
        ax.set_title(f'Solution Coefficients α - k1={k1}, k2={k2}')
        ax.set_xlabel('x (interior nodes)')
        ax.set_ylabel('α / u')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # Add error info
        error_info = data['errors']
        ax.text(0.02, 0.98, f"L2 error: {error_info['L2_error']:.2e}\nMSE: {error_info['MSE_nodes']:.2e}", 
                transform=ax.transAxes, verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8))
    
    # Hide unused subplots
    for i in range(len(scenarios), len(axes)):
        axes[i].set_visible(False)
    
    plt.tight_layout()
    plt.savefig(f"{save_dir}/alpha_coefficients_comparison.png", dpi=300, bbox_inches='tight')
    plt.close()
    
    # Overlay plot
    plt.figure(figsize=(12, 8))
    colors = ['blue', 'red', 'green', 'orange', 'purple', 'brown']
    
    for i, (k1, k2) in enumerate(scenarios):
        data = results[(k1, k2)]
        color = colors[i % len(colors)]
        plt.plot(data['x_interior'], data['alpha_int'], color=color, linewidth=2, 
                label=f'α: k1={k1}, k2={k2}', marker='o', markersize=2)
    
    plt.title('Solution Coefficients α - All Scenarios')
    plt.xlabel('x (interior nodes)')
    plt.ylabel('α')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(f"{save_dir}/alpha_coefficients_overlay.png", dpi=300, bbox_inches='tight')
    plt.close()

def plot_input_functions(results: Dict, save_dir: str = "plots"):
    """Plot input source functions f(x) for all scenarios"""
    scenarios = list(results.keys())
    solver = FEMSolver()  # Create solver instance to access source function
    
    # High-resolution x for smooth plotting
    x_fine = np.linspace(0, 1, 1000)
    
    # Individual plots
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    axes = axes.flatten()
    
    for i, (k1, k2) in enumerate(scenarios[:4]):
        if i >= len(axes):
            break
            
        ax = axes[i]
        
        # Plot source function
        f_vals = solver.source_function(x_fine, k1, k2)
        ax.plot(x_fine, f_vals, 'b-', linewidth=2, label=f'f(x) = sin(2πk₁x) + sin(2πk₂x)')
        
        # Plot individual components
        f1_vals = np.sin(2*np.pi*k1*x_fine)
        f2_vals = np.sin(2*np.pi*k2*x_fine)
        ax.plot(x_fine, f1_vals, 'g--', linewidth=1.5, alpha=0.7, label=f'sin(2π·{k1}·x)')
        ax.plot(x_fine, f2_vals, 'r--', linewidth=1.5, alpha=0.7, label=f'sin(2π·{k2}·x)')
        
        ax.set_title(f'Source Function f(x) - k1={k1}, k2={k2}')
        ax.set_xlabel('x')
        ax.set_ylabel('f(x)')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # Add function info
        f_max = np.max(np.abs(f_vals))
        f_rms = np.sqrt(np.mean(f_vals**2))
        ax.text(0.02, 0.98, f'max|f| = {f_max:.3f}\nRMS = {f_rms:.3f}', 
                transform=ax.transAxes, verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))
    
    # Hide unused subplots
    for i in range(len(scenarios), len(axes)):
        axes[i].set_visible(False)
    
    plt.tight_layout()
    plt.savefig(f"{save_dir}/input_functions_comparison.png", dpi=300, bbox_inches='tight')
    plt.close()
    
    # Overlay plot of all input functions
    plt.figure(figsize=(12, 8))
    colors = ['blue', 'red', 'green', 'orange', 'purple', 'brown']
    
    for i, (k1, k2) in enumerate(scenarios):
        color = colors[i % len(colors)]
        f_vals = solver.source_function(x_fine, k1, k2)
        plt.plot(x_fine, f_vals, color=color, linewidth=2, 
                label=f'k1={k1}, k2={k2}')
    
    plt.title('Source Functions f(x) - All Scenarios')
    plt.xlabel('x')
    plt.ylabel('f(x)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(f"{save_dir}/input_functions_overlay.png", dpi=300, bbox_inches='tight')
    plt.close()

def plot_full_solutions(results: Dict, save_dir: str = "plots"):
    """Plot full solutions (including boundaries) vs exact solutions"""
    scenarios = list(results.keys())
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    axes = axes.flatten()
    
    for i, (k1, k2) in enumerate(scenarios[:4]):
        if i >= len(axes):
            break
            
        ax = axes[i]
        data = results[(k1, k2)]
        
        # Plot solutions
        ax.plot(data['x'], data['u_exact'], 'k-', linewidth=2, label='Exact u(x)')
        ax.plot(data['x'], data['u_h'], 'r--', linewidth=2, label='FEM u_h(x)', 
                marker='o', markersize=2)
        
        ax.set_title(f'Solution Comparison - k1={k1}, k2={k2}')
        ax.set_xlabel('x')
        ax.set_ylabel('u')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # Add error info
        error_info = data['errors']
        ax.text(0.02, 0.98, f"L2 error: {error_info['L2_error']:.2e}", 
                transform=ax.transAxes, verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.8))
    
    # Hide unused subplots
    for i in range(len(scenarios), len(axes)):
        axes[i].set_visible(False)
    
    plt.tight_layout()
    plt.savefig(f"{save_dir}/full_solutions_comparison.png", dpi=300, bbox_inches='tight')
    plt.close()

def plot_input_vs_solution(results: Dict, save_dir: str = "plots"):
    """Plot input functions alongside their corresponding solutions"""
    scenarios = list(results.keys())
    solver = FEMSolver()
    x_fine = np.linspace(0, 1, 1000)
    
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    axes = axes.flatten()
    
    for i, (k1, k2) in enumerate(scenarios[:4]):
        if i >= len(axes):
            break
            
        ax = axes[i]
        data = results[(k1, k2)]
        
        # Create twin axis for different scales
        ax2 = ax.twinx()
        
        # Plot source function on left axis
        f_vals = solver.source_function(x_fine, k1, k2)
        line1 = ax.plot(x_fine, f_vals, 'b-', linewidth=2, label='f(x) [source]')
        ax.set_ylabel('f(x)', color='b')
        ax.tick_params(axis='y', labelcolor='b')
        
        # Plot solution on right axis
        u_exact_fine = solver.exact_solution(x_fine, k1, k2)
        line2 = ax2.plot(x_fine, u_exact_fine, 'r-', linewidth=2, label='u(x) [solution]')
        line3 = ax2.plot(data['x'], data['u_h'], 'r--', linewidth=2, 
                        marker='o', markersize=1.5, alpha=0.7, label='u_h(x) [FEM]')
        ax2.set_ylabel('u(x)', color='r')
        ax2.tick_params(axis='y', labelcolor='r')
        
        ax.set_title(f'Input f(x) vs Solution u(x) - k1={k1}, k2={k2}')
        ax.set_xlabel('x')
        ax.grid(True, alpha=0.3)
        
        # Combined legend
        lines = line1 + line2 + line3
        labels = [l.get_label() for l in lines]
        ax.legend(lines, labels, loc='upper right')
    
    # Hide unused subplots
    for i in range(len(scenarios), len(axes)):
        axes[i].set_visible(False)
    
    plt.tight_layout()
    plt.savefig(f"{save_dir}/input_vs_solution_comparison.png", dpi=300, bbox_inches='tight')
    plt.close()

def create_summary_table(results: Dict, save_dir: str = "plots"):
    """Create and save summary table of results"""
    data_rows = []
    
    for (k1, k2), data in results.items():
        errors = data['errors']
        F_norm = np.linalg.norm(data['F'])
        alpha_norm = np.linalg.norm(data['alpha_int'])
        
        data_rows.append({
            'k1': k1,
            'k2': k2,
            'MSE_nodes': errors['MSE_nodes'],
            'L2_error': errors['L2_error'],
            'H1_seminorm_error': errors['H1_seminorm_error'],
            'F_norm': F_norm,
            'alpha_norm': alpha_norm
        })
    
    df = pd.DataFrame(data_rows)
    
    # Save to CSV
    df.to_csv(f"{save_dir}/fem_scenarios_summary.csv", index=False)
    
    # Print summary
    print("\n" + "="*80)
    print("FEM SCENARIOS SUMMARY")
    print("="*80)
    print(df.to_string(index=False, float_format='%.3e'))
    print("="*80)
    
    return df

def generate_k_pairs(n_samples: int, k_min: int = 1, k_max: int = 15) -> List[Tuple[int, int]]:
    """
    Generate n_samples of (k1, k2) pairs with k values from k_min to k_max
    Uses a combination of systematic and random sampling for good coverage
    """
    k_pairs = []
    
    # First, ensure we have good coverage of the parameter space
    # Generate systematic grid samples
    k_range = list(range(k_min, k_max + 1))
    n_systematic = min(n_samples // 2, len(k_range) * len(k_range))
    
    # Systematic sampling: cover the grid systematically
    systematic_pairs = []
    for k1 in k_range:
        for k2 in k_range:
            systematic_pairs.append((k1, k2))
    
    # Shuffle and take subset for systematic sampling
    np.random.seed(42)  # For reproducibility
    np.random.shuffle(systematic_pairs)
    k_pairs.extend(systematic_pairs[:n_systematic])
    
    # Fill remaining with random sampling
    remaining = n_samples - len(k_pairs)
    for _ in range(remaining):
        k1 = np.random.randint(k_min, k_max + 1)
        k2 = np.random.randint(k_min, k_max + 1)
        k_pairs.append((k1, k2))
    
    return k_pairs[:n_samples]

def generate_dataset(n_samples: int = 1000, N: int = 256, k_min: int = 1, k_max: int = 15, 
                    save_dir: str = "data") -> Dict:
    """
    Generate dataset of (load vector, alpha) pairs for training ML models
    
    Args:
        n_samples: Number of samples to generate
        N: Number of FEM elements
        k_min, k_max: Range of k values (inclusive)
        save_dir: Directory to save the dataset
    
    Returns:
        Dictionary containing the dataset
    """
    print(f"Generating dataset with {n_samples} samples...")
    print(f"k1, k2 range: [{k_min}, {k_max}]")
    print(f"FEM resolution: N = {N} elements")
    
    # Generate k pairs
    k_pairs = generate_k_pairs(n_samples, k_min, k_max)
    
    # Initialize solver
    solver = FEMSolver(N)
    
    # Storage arrays
    load_vectors = []
    alpha_solutions = []
    k1_values = []
    k2_values = []
    errors = []
    
    print("\nGenerating samples...")
    for i, (k1, k2) in enumerate(k_pairs):
        if (i + 1) % 100 == 0:
            print(f"  Progress: {i+1}/{n_samples} samples")
        
        # Solve FEM system
        alpha_int, F, u_h = solver.solve(k1, k2)
        
        # Compute errors for quality assessment
        error_metrics = solver.compute_errors(u_h, k1, k2)
        
        # Store data
        load_vectors.append(F)
        alpha_solutions.append(alpha_int)
        k1_values.append(k1)
        k2_values.append(k2)
        errors.append(error_metrics)
    
    # Convert to numpy arrays
    load_vectors = np.array(load_vectors)  # Shape: (n_samples, n_interior_nodes)
    alpha_solutions = np.array(alpha_solutions)  # Shape: (n_samples, n_interior_nodes)
    k1_values = np.array(k1_values)
    k2_values = np.array(k2_values)
    
    # Create dataset dictionary
    dataset = {
        'load_vectors': load_vectors,
        'alpha_solutions': alpha_solutions,
        'k1_values': k1_values,
        'k2_values': k2_values,
        'k_pairs': k_pairs,
        'errors': errors,
        'metadata': {
            'n_samples': n_samples,
            'N_elements': N,
            'n_interior_nodes': N - 1,
            'k_min': k_min,
            'k_max': k_max,
            'x_interior': solver.x[1:-1],  # Interior node positions
            'h': solver.h,  # Element size
        }
    }
    
    # Ensure save directory exists
    os.makedirs(save_dir, exist_ok=True)
    
    # Save dataset
    from datetime import datetime
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"fem_load_alpha_dataset_{n_samples}samples_{timestamp}.npz"
    filepath = os.path.join(save_dir, filename)
    
    # Save using numpy's compressed format
    np.savez_compressed(filepath, **dataset)
    
    print(f"\nDataset saved to: {filepath}")
    print(f"Dataset shape: Load vectors {load_vectors.shape}, Alpha solutions {alpha_solutions.shape}")
    
    return dataset, filepath

def analyze_dataset(dataset: Dict):
    """Analyze the generated dataset and create summary statistics"""
    load_vectors = dataset['load_vectors']
    alpha_solutions = dataset['alpha_solutions']
    k1_values = dataset['k1_values']
    k2_values = dataset['k2_values']
    errors = dataset['errors']
    
    print("\n" + "="*60)
    print("DATASET ANALYSIS")
    print("="*60)
    
    print(f"Number of samples: {len(load_vectors)}")
    print(f"Load vector dimension: {load_vectors.shape[1]}")
    print(f"Alpha solution dimension: {alpha_solutions.shape[1]}")
    
    print(f"\nk1 range: [{np.min(k1_values)}, {np.max(k1_values)}]")
    print(f"k2 range: [{np.min(k2_values)}, {np.max(k2_values)}]")
    
    # Unique k pairs
    unique_pairs = len(set(zip(k1_values, k2_values)))
    print(f"Unique (k1, k2) pairs: {unique_pairs}")
    
    # Load vector statistics
    F_norms = np.linalg.norm(load_vectors, axis=1)
    print(f"\nLoad vector ||F||₂ statistics:")
    print(f"  Mean: {np.mean(F_norms):.4f}")
    print(f"  Std:  {np.std(F_norms):.4f}")
    print(f"  Min:  {np.min(F_norms):.4f}")
    print(f"  Max:  {np.max(F_norms):.4f}")
    
    # Alpha solution statistics
    alpha_norms = np.linalg.norm(alpha_solutions, axis=1)
    print(f"\nAlpha solution ||α||₂ statistics:")
    print(f"  Mean: {np.mean(alpha_norms):.4f}")
    print(f"  Std:  {np.std(alpha_norms):.4f}")
    print(f"  Min:  {np.min(alpha_norms):.4f}")
    print(f"  Max:  {np.max(alpha_norms):.4f}")
    
    # Error statistics
    l2_errors = [e['L2_error'] for e in errors]
    print(f"\nL2 error statistics:")
    print(f"  Mean: {np.mean(l2_errors):.2e}")
    print(f"  Std:  {np.std(l2_errors):.2e}")
    print(f"  Min:  {np.min(l2_errors):.2e}")
    print(f"  Max:  {np.max(l2_errors):.2e}")
    
    print("="*60)

def main():
    """Main function to run scenarios and generate dataset"""
    import argparse
    
    # Simple argument parsing
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == '--dataset':
        # Dataset generation mode
        n_samples = 1000
        if len(sys.argv) > 2:
            n_samples = int(sys.argv[2])
        
        print("DATASET GENERATION MODE")
        print("="*50)
        
        # Generate dataset
        dataset, filepath = generate_dataset(n_samples=n_samples, N=256, k_min=1, k_max=15)
        
        # Analyze dataset
        analyze_dataset(dataset)
        
        return dataset, filepath
    
    else:
        # Original plotting mode
        print("PLOTTING MODE")
        print("="*50)
        
        # Define scenarios to test
        scenarios = [
            (1, 1),   # Same frequency
            (1, 3),   # Low and medium frequency  
            (2, 5),   # Medium and high frequency
            (1, 5),   # Low and high frequency
            (3, 4),   # Close medium frequencies
            (2, 2),   # Same medium frequency
        ]
        
        # Ensure plots directory exists
        os.makedirs("plots", exist_ok=True)
        
        # Run scenarios
        results = run_scenarios(scenarios, N=256)
        
        # Create all plots
        print("\nGenerating plots...")
        plot_load_vectors(results)
        plot_alpha_coefficients(results)
        plot_full_solutions(results)
        plot_input_functions(results)
        plot_input_vs_solution(results)
        
        # Create summary table
        summary_df = create_summary_table(results)
        
        print(f"\nAll plots saved to 'plots/' directory:")
        print("  - load_vectors_comparison.png")
        print("  - load_vectors_overlay.png") 
        print("  - alpha_coefficients_comparison.png")
        print("  - alpha_coefficients_overlay.png")
        print("  - full_solutions_comparison.png")
        print("  - input_functions_comparison.png")
        print("  - input_functions_overlay.png")
        print("  - input_vs_solution_comparison.png")
        print("  - fem_scenarios_summary.csv")
        
        return results, summary_df

if __name__ == "__main__":
    results, summary = main()
