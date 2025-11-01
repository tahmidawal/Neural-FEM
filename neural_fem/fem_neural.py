# FEM for 1D Poisson with Dirichlet BCs on [0,1] - NEURAL NETWORK VERSION
# f(x) = sin(2π k1 x) + sin(2π k2 x)
# P1 elements on a uniform mesh with N elements (resolution)
# We'll compute the solution using NEURAL NETWORK instead of traditional solver,
# compare to the analytic solution, and report errors and timing.

import numpy as np
import math
import matplotlib.pyplot as plt
import pandas as pd
import torch
import time
import os
from train_fem_two_matrix import FEM_TwoMatrix

# --- problem setup ---
N = 256  # number of elements (user asked for 256 resolution)
k1, k2 = 1, 3  # you can change these integers freely

# mesh
x = np.linspace(0.0, 1.0, N+1)
h = x[1]-x[0]

# source function f
def f(x):
    return np.sin(2*np.pi*k1*x) + np.sin(2*np.pi*k2*x)

# exact solution (zero Dirichlet holds automatically for these f's)
def u_exact(x):
    a1 = (2*np.pi*k1)
    a2 = (2*np.pi*k2) 
    return np.sin(a1*x)/a1**2 + np.sin(a2*x)/a2**2

def u_exact_prime(x):
    a1 = (2*np.pi*k1)
    a2 = (2*np.pi*k2)
    return np.cos(a1*x)/a1 + np.cos(a2*x)/a2

# --- assemble stiffness matrix (tridiagonal) for interior nodes ---
# For uniform P1 Poisson: A = (1/h) * tridiag([-1, 2, -1]) on interior nodes
n_int = N-1  # number of interior dofs
diag = np.full(n_int, 2.0/h)
off  = np.full(n_int-1, -1.0/h)

# We'll store A in banded form via three arrays or just build dense for simplicity (n=255 is small)
A = np.zeros((n_int, n_int))
np.fill_diagonal(A, diag)
np.fill_diagonal(A[1:], off)
np.fill_diagonal(A[:,1:], off)

# --- assemble load vector F using 2-point Gauss on each element ---
F = np.zeros(n_int)

# 2-point Gauss on reference [-1,1]
xi = np.array([-1/np.sqrt(3), 1/np.sqrt(3)])
w  = np.array([1.0, 1.0])

for e in range(N):
    xa, xb = x[e], x[e+1]
    he = xb - xa
    # local node indices (global)
    iL, iR = e, e+1  # left and right global node IDs
    
    # local vector
    Fe = np.zeros(2)
    for q in range(2):
        xq = 0.5*(xa+xb) + 0.5*he*xi[q]   # map to physical x
        # P1 shape functions evaluated at xi
        phiL = 0.5*(1 - xi[q])
        phiR = 0.5*(1 + xi[q])
        Fe[0] += f(xq) * phiL * w[q] * 0.5*he
        Fe[1] += f(xq) * phiR * w[q] * 0.5*he
    
    # scatter to global (skip boundaries)
    if 0 < iL < N:
        F[iL-1] += Fe[0]
    if 0 < iR < N:
        F[iR-1] += Fe[1]

# --- apply Dirichlet BCs (u=0 at x=0 and x=1) ---
# Already handled by using only interior DOFs

def load_trained_neural_model():
    """Load the trained neural network model"""
    print("Loading trained neural network model...")
    
    # Create model with same architecture as training
    vector_dim = n_int  # 255 for N=256
    model = FEM_TwoMatrix(vector_dim=vector_dim, matrix_shape=(1, 255))
    
    # We need to train the model quickly since we don't have a saved checkpoint
    # Load dataset to train the model
    try:
        from train_fem_two_matrix import load_fem_dataset, create_train_val_split, train_model
        dataset_path = "data/fem_load_alpha_dataset_1000samples_20251028_181041.npz"
        load_vectors, alpha_solutions, k1_values, k2_values, metadata = load_fem_dataset(dataset_path)
        train_data, val_data = create_train_val_split(load_vectors, alpha_solutions, k1_values, k2_values)
        
        print("Training neural network model...")
        results = train_model(model, train_data, val_data, epochs=200, lr=0.001, batch_size=64, device='cpu')
        print(f"Neural model trained! Best validation loss: {results['best_val_loss']:.2e}")
        
    except Exception as e:
        print(f"Warning: Could not load/train neural model: {e}")
        return None
    
    return model

# Load neural network model
neural_model = load_trained_neural_model()

# --- solve with both methods and compare timing ---
print("\n" + "="*60)
print("SOLVING COMPARISON: TRADITIONAL vs NEURAL NETWORK")
print("="*60)

# Traditional solver timing
print("Solving with traditional linear solver...")
start_time = time.time()
alpha_int_traditional = np.linalg.solve(A, F)
traditional_time = time.time() - start_time
print(f"Traditional solver time: {traditional_time:.6f} seconds")

# Neural network solver timing
if neural_model is not None:
    print("Solving with neural network...")
    neural_model.eval()
    start_time = time.time()
    with torch.no_grad():
        F_tensor = torch.FloatTensor(F).unsqueeze(0)  # Add batch dimension
        alpha_int_neural = neural_model(F_tensor).squeeze().numpy()
    neural_time = time.time() - start_time
    print(f"Neural network solver time: {neural_time:.6f} seconds")
    print(f"Speedup factor: {traditional_time/neural_time:.2f}x")
    
    # Compare solutions
    solution_diff = np.linalg.norm(alpha_int_neural - alpha_int_traditional)
    print(f"Solution difference ||α_neural - α_traditional||: {solution_diff:.2e}")
else:
    print("Neural network not available, using traditional solver only")
    alpha_int_neural = alpha_int_traditional
    neural_time = 0

# Use traditional solution as primary (for compatibility)
alpha_int = alpha_int_traditional

# reconstruct nodal solutions (include boundaries)
u_h_traditional = np.zeros(N+1)
u_h_traditional[1:N] = alpha_int_traditional  # interior

# Neural network solution
if neural_model is not None:
    u_h_neural = np.zeros(N+1)
    u_h_neural[1:N] = alpha_int_neural  # interior
else:
    u_h_neural = u_h_traditional.copy()

# exact on nodes
u_ex_nodes = u_exact(x)

# Use traditional solution as primary for error calculations
u_h = u_h_traditional

# --- errors ---
# Node-wise metrics
mse_nodes = np.mean((u_h - u_ex_nodes)**2)
l2_nodes = np.sqrt(np.trapz((u_h - u_ex_nodes)**2, x))

# L2 and H1-seminorm errors via element-wise Gauss quadrature (3-point for accuracy)
xi3 = np.array([-np.sqrt(3/5), 0.0, np.sqrt(3/5)])
w3  = np.array([5/9, 8/9, 5/9])
L2_sq = 0.0
H1_sq = 0.0
for e in range(N):
    xa, xb = x[e], x[e+1]
    he = xb - xa
    
    # local linear uh on element
    uL, uR = u_h[e], u_h[e+1]
    uh_prime = (uR - uL) / he  # constant on element
    
    for q in range(3):
        xq = 0.5*(xa+xb) + 0.5*he*xi3[q]
        # shape functions at xi3
        phiL = 0.5*(1 - xi3[q])
        phiR = 0.5*(1 + xi3[q])
        uh_q = uL*phiL + uR*phiR
        ue_q = u_exact(xq)
        L2_sq += (uh_q - ue_q)**2 * w3[q] * 0.5*he
        
        ue_prime_q = u_exact_prime(xq)
        H1_sq += (uh_prime - ue_prime_q)**2 * w3[q] * 0.5*he

L2_err = np.sqrt(L2_sq)
H1_semi_err = np.sqrt(H1_sq)

# Calculate errors for neural network solution
if neural_model is not None:
    # Node-wise metrics for neural solution
    mse_nodes_neural = np.mean((u_h_neural - u_ex_nodes)**2)
    l2_nodes_neural = np.sqrt(np.trapz((u_h_neural - u_ex_nodes)**2, x))
    
    # L2 and H1-seminorm errors for neural solution
    L2_sq_neural = 0.0
    H1_sq_neural = 0.0
    for e in range(N):
        xa, xb = x[e], x[e+1]
        he = xb - xa
        
        # local linear uh on element
        uL, uR = u_h_neural[e], u_h_neural[e+1]
        uh_prime = (uR - uL) / he  # constant on element
        
        for q in range(3):
            xq = 0.5*(xa+xb) + 0.5*he*xi3[q]
            # shape functions at xi3
            phiL = 0.5*(1 - xi3[q])
            phiR = 0.5*(1 + xi3[q])
            uh_q = uL*phiL + uR*phiR
            ue_q = u_exact(xq)
            L2_sq_neural += (uh_q - ue_q)**2 * w3[q] * 0.5*he
            
            ue_prime_q = u_exact_prime(xq)
            H1_sq_neural += (uh_prime - ue_prime_q)**2 * w3[q] * 0.5*he
    
    L2_err_neural = np.sqrt(L2_sq_neural)
    H1_semi_err_neural = np.sqrt(H1_sq_neural)
else:
    mse_nodes_neural = mse_nodes
    l2_nodes_neural = l2_nodes
    L2_err_neural = L2_err
    H1_semi_err_neural = H1_semi_err

# Create comparison table
df = pd.DataFrame({
    "Method": ["Traditional", "Neural Network"],
    "N_elements": [N, N],
    "k1": [k1, k1],
    "k2": [k2, k2],
    "MSE_nodes": [mse_nodes, mse_nodes_neural],
    "L2_error": [L2_err, L2_err_neural],
    "H1_seminorm_error": [H1_semi_err, H1_semi_err_neural],
    "Solve_time_sec": [traditional_time, neural_time]
})

print("\n" + "="*80)
print("SOLUTION COMPARISON RESULTS")
print("="*80)
print(df.to_string(index=False, float_format='%.6e'))
print("="*80)

# Create neural plots directory
neural_plots_dir = "plots/neural"
os.makedirs(neural_plots_dir, exist_ok=True)

# Create comprehensive comparison plots
def create_neural_comparison_plots():
    """Create comprehensive plots comparing neural vs traditional vs exact solutions"""
    
    # 1. Main comparison plot
    plt.figure(figsize=(14, 10))
    
    # Main solution comparison
    plt.subplot(2, 2, 1)
    plt.plot(x, u_ex_nodes, 'k-', linewidth=2, label="Exact u(x)")
    plt.plot(x, u_h_traditional, 'b--', linewidth=2, label="Traditional FEM", alpha=0.8)
    if neural_model is not None:
        plt.plot(x, u_h_neural, 'r:', linewidth=2, label="Neural Network", alpha=0.8)
    plt.title(f"Solution Comparison: k1={k1}, k2={k2}")
    plt.xlabel("x")
    plt.ylabel("u")
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Error comparison
    plt.subplot(2, 2, 2)
    error_traditional = u_h_traditional - u_ex_nodes
    plt.plot(x, error_traditional, 'b-', linewidth=2, label="Traditional Error")
    if neural_model is not None:
        error_neural = u_h_neural - u_ex_nodes
        plt.plot(x, error_neural, 'r-', linewidth=2, label="Neural Error")
    plt.title("Solution Errors")
    plt.xlabel("x")
    plt.ylabel("Error")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.ticklabel_format(style='scientific', axis='y', scilimits=(0,0))
    
    # Load vector and alpha comparison
    plt.subplot(2, 2, 3)
    x_interior = x[1:-1]  # Interior nodes
    plt.plot(x_interior, F, 'g-', linewidth=2, label="Load Vector F", marker='o', markersize=3)
    plt.title("Load Vector F")
    plt.xlabel("x (interior)")
    plt.ylabel("F")
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.subplot(2, 2, 4)
    plt.plot(x_interior, alpha_int_traditional, 'b-', linewidth=2, label="Traditional α", marker='s', markersize=3)
    if neural_model is not None:
        plt.plot(x_interior, alpha_int_neural, 'r--', linewidth=2, label="Neural α", marker='^', markersize=3)
    plt.title("Solution Coefficients α")
    plt.xlabel("x (interior)")
    plt.ylabel("α")
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f"{neural_plots_dir}/neural_vs_traditional_comparison.png", dpi=300, bbox_inches='tight')
    plt.close()
    
    # 2. Detailed error analysis
    if neural_model is not None:
        plt.figure(figsize=(16, 6))
        
        # Error magnitude comparison
        plt.subplot(1, 3, 1)
        abs_error_traditional = np.abs(error_traditional)
        abs_error_neural = np.abs(error_neural)
        plt.semilogy(x, abs_error_traditional, 'b-', linewidth=2, label="Traditional |Error|")
        plt.semilogy(x, abs_error_neural, 'r-', linewidth=2, label="Neural |Error|")
        plt.title("Absolute Error Comparison (Log Scale)")
        plt.xlabel("x")
        plt.ylabel("|Error|")
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # Neural vs Traditional solution scatter
        plt.subplot(1, 3, 2)
        plt.scatter(u_h_traditional, u_h_neural, alpha=0.7, s=20)
        min_val = min(np.min(u_h_traditional), np.min(u_h_neural))
        max_val = max(np.max(u_h_traditional), np.max(u_h_neural))
        plt.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2)
        plt.xlabel("Traditional Solution")
        plt.ylabel("Neural Solution")
        plt.title("Neural vs Traditional Solutions")
        plt.grid(True, alpha=0.3)
        
        # Add R² score
        ss_res = np.sum((u_h_neural - u_h_traditional)**2)
        ss_tot = np.sum((u_h_traditional - np.mean(u_h_traditional))**2)
        r2 = 1 - (ss_res / ss_tot)
        plt.text(0.05, 0.95, f'R² = {r2:.8f}', transform=plt.gca().transAxes,
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
        
        # Performance comparison
        plt.subplot(1, 3, 3)
        methods = ['Traditional\nLinear Solver', 'Neural\nNetwork']
        times = [traditional_time, neural_time]
        colors = ['blue', 'red']
        bars = plt.bar(methods, times, color=colors, alpha=0.7)
        plt.ylabel("Time (seconds)")
        plt.title("Solver Performance Comparison")
        plt.grid(True, alpha=0.3, axis='y')
        
        # Add speedup annotation
        speedup = traditional_time / neural_time if neural_time > 0 else 0
        plt.text(0.5, max(times) * 0.8, f'Speedup: {speedup:.1f}x', 
                ha='center', fontsize=12, fontweight='bold',
                bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.8))
        
        # Add time values on bars
        for bar, time_val in zip(bars, times):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(times)*0.02,
                    f'{time_val:.6f}s', ha='center', va='bottom')
        
        plt.tight_layout()
        plt.savefig(f"{neural_plots_dir}/detailed_neural_analysis.png", dpi=300, bbox_inches='tight')
        plt.close()
    
    print(f"\nPlots saved to {neural_plots_dir}/:")
    print("  - neural_vs_traditional_comparison.png")
    if neural_model is not None:
        print("  - detailed_neural_analysis.png")

# Create all plots
create_neural_comparison_plots()

# Calculate residuals
resid_traditional = np.linalg.norm(A @ alpha_int_traditional - F)
if neural_model is not None:
    resid_neural = np.linalg.norm(A @ alpha_int_neural - F)
    print(f"\nResidual comparison:")
    print(f"Traditional residual: {resid_traditional:.2e}")
    print(f"Neural residual: {resid_neural:.2e}")
else:
    print(f"\nTraditional residual: {resid_traditional:.2e}")

print(f"\nAll results saved to {neural_plots_dir}/")
print("="*80)

