# -*- coding: utf-8 -*-
# 2D Poisson FEM Solver
# Implements the same method as used in generate_fem_2d_dataset.py
# Solves: -∇²u = f on [0,1]×[0,1] with homogeneous Dirichlet BC

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import spsolve
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import torch
import torch.nn as nn
import glob
import os

# --- Neural Network Model ---
class DenseSpMV_TwoMatrix(nn.Module):
    """
    Two-matrix approach: Y = W1 @ X @ W2^T
    More expressive with two learnable matrices
    """
    def __init__(self, vector_dim=961, matrix_shape=(31, 31)):
        super().__init__()
        self.vector_dim = vector_dim
        self.m, self.n = matrix_shape
        assert self.m * self.n == vector_dim
        
        # Two transformation matrices
        self.W1 = nn.Parameter(torch.randn(self.m, self.m) * 0.02)
        self.W2 = nn.Parameter(torch.randn(self.n, self.n) * 0.02)
        
        self.bias = nn.Parameter(torch.zeros(vector_dim))
        
    def forward(self, x):
        if x.dim() == 1:
            x = x.unsqueeze(0)
        
        batch_size = x.shape[0]
        
        # Reshape to matrix
        X_in = x.view(batch_size, self.m, self.n)
        
        # Two matrix multiplications: W1 @ X @ W2^T
        X_temp = torch.bmm(self.W1.unsqueeze(0).expand(batch_size, -1, -1), X_in)
        X_out = torch.bmm(X_temp, self.W2.t().unsqueeze(0).expand(batch_size, -1, -1))
        
        # Reshape back
        y = X_out.view(batch_size, self.vector_dim)
        y = y + self.bias
        
        return y.squeeze() if batch_size == 1 else y

def normalize_to_range(data, target_min=-1, target_max=1):
    """Normalize data to target range [target_min, target_max]."""
    data_min = data.min()
    data_max = data.max()
    if data_max - data_min == 0:
        return data, data_min, data_max
    normalized = (data - data_min) / (data_max - data_min)
    scaled = normalized * (target_max - target_min) + target_min
    return scaled, data_min, data_max

def denormalize_from_range(normalized_data, original_min, original_max, target_min=-1, target_max=1):
    """Denormalize data from target range back to original range."""
    unscaled = (normalized_data - target_min) / (target_max - target_min)
    denormalized = unscaled * (original_max - original_min) + original_min
    return denormalized

def load_trained_neural_network():
    """Load the best trained neural network model."""
    print("Loading trained neural network...")
    
    # Find the most recent results directory
    result_dirs = glob.glob('dense_spmv_results_*')
    if not result_dirs:
        raise FileNotFoundError("No training results found. Please run train_fem_2d_dense.py first.")
    
    result_dir = sorted(result_dirs)[-1]
    print("Using results from: {}".format(result_dir))
    
    # Find the best model file
    model_files = glob.glob(os.path.join(result_dir, '*_best.pth'))
    if not model_files:
        raise FileNotFoundError("No trained model found in {}".format(result_dir))
    
    # Use the first model file
    model_file = model_files[0]
    print("Loading model: {}".format(model_file))
    
    # Load the model
    checkpoint = torch.load(model_file, map_location='cpu')
    
    # Get matrix shape from checkpoint
    matrix_shape = checkpoint.get('matrix_shape', (31, 31))
    print("Model matrix shape: {}".format(matrix_shape))
    
    # Create model instance with correct shape
    model = DenseSpMV_TwoMatrix(vector_dim=961, matrix_shape=matrix_shape)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    # Get normalization parameters
    normalization_params = checkpoint.get('normalization_params', {})
    
    print("Neural network loaded successfully!")
    print("Validation loss: {:.6f}".format(checkpoint.get('val_loss', 0)))
    print("Relative RMSE: {:.4f}%".format(checkpoint.get('relative_rmse', 0) * 100))
    
    return model, normalization_params

# --- Mesh Generation (same as generate_fem_2d_dataset.py) ---
def generate_triangular_mesh(N):
    """Generate a structured triangular mesh on [0,1]×[0,1]"""
    # Generate nodes
    x = np.linspace(0.0, 1.0, N+1)
    y = np.linspace(0.0, 1.0, N+1)
    X, Y = np.meshgrid(x, y)
    nodes = np.column_stack([X.ravel(), Y.ravel()])
    n_nodes = len(nodes)
    
    # Generate elements (triangles)
    elements = []
    for i in range(N):
        for j in range(N):
            n0 = i * (N+1) + j      # bottom-left
            n1 = i * (N+1) + j + 1  # bottom-right
            n2 = (i+1) * (N+1) + j  # top-left
            n3 = (i+1) * (N+1) + j + 1  # top-right
            
            elements.append([n0, n1, n2])  # lower triangle
            elements.append([n1, n3, n2])  # upper triangle
    
    elements = np.array(elements)
    
    # Find boundary and interior nodes
    boundary_nodes = set()
    for i in range(N+1):
        boundary_nodes.add(i)              # bottom edge
        boundary_nodes.add(i * (N+1))      # left edge
        boundary_nodes.add(i * (N+1) + N)  # right edge
        boundary_nodes.add(N * (N+1) + i)  # top edge
    
    boundary_nodes = sorted(list(boundary_nodes))
    interior_nodes = [i for i in range(n_nodes) if i not in boundary_nodes]
    
    return nodes, elements, boundary_nodes, interior_nodes

def compute_triangle_area_and_gradients(nodes_elem):
    """Compute area and shape function gradients for a triangle"""
    x1, y1 = nodes_elem[0]
    x2, y2 = nodes_elem[1] 
    x3, y3 = nodes_elem[2]
    
    area = 0.5 * abs((x2-x1)*(y3-y1) - (x3-x1)*(y2-y1))
    
    grad_phi = np.zeros((3, 2))
    grad_phi[0] = [(y2-y3), (x3-x2)] / (2*area)  # ∇φ₁
    grad_phi[1] = [(y3-y1), (x1-x3)] / (2*area)  # ∇φ₂  
    grad_phi[2] = [(y1-y2), (x2-x1)] / (2*area)  # ∇φ₃
    
    return area, grad_phi

def assemble_stiffness_matrix(nodes, elements, interior_nodes):
    """Assemble the stiffness matrix (this is constant for fixed mesh)"""
    n_nodes = len(nodes)
    n_elements = len(elements)
    n_interior = len(interior_nodes)
    
    # Use sparse matrix format
    row_indices = []
    col_indices = []
    values = []

    for e in range(n_elements):
        elem_nodes = elements[e]
        nodes_elem = nodes[elem_nodes]
        
        area, grad_phi = compute_triangle_area_and_gradients(nodes_elem)
        
        # Local stiffness matrix: K_ij = ∫ ∇φᵢ · ∇φⱼ dΩ
        for i in range(3):
            for j in range(3):
                K_ij = np.dot(grad_phi[i], grad_phi[j]) * area
                
                global_i = elem_nodes[i]
                global_j = elem_nodes[j]
                
                row_indices.append(global_i)
                col_indices.append(global_j)
                values.append(K_ij)

    # Create sparse stiffness matrix and extract interior block
    A_full = csr_matrix((values, (row_indices, col_indices)), shape=(n_nodes, n_nodes))
    A_interior = A_full[interior_nodes][:, interior_nodes]
    
    return A_interior, A_full

def assemble_load_vector(nodes, elements, interior_nodes, k1, k2, k3, k4):
    """Assemble load vector for given k parameters"""
    n_nodes = len(nodes)
    n_elements = len(elements)
    
    # Source function
    def f(x, y):
        return (np.sin(2*np.pi*k1*x) * np.sin(2*np.pi*k2*y) + 
                np.sin(2*np.pi*k3*x) * np.sin(2*np.pi*k4*y))
    
    F_full = np.zeros(n_nodes)
    
    # Gauss quadrature on reference triangle
    xi_ref = np.array([[1/6, 1/6], [2/3, 1/6], [1/6, 2/3]])
    w_ref = np.array([1/6, 1/6, 1/6])

    for e in range(n_elements):
        elem_nodes = elements[e]
        nodes_elem = nodes[elem_nodes]
        
        area, _ = compute_triangle_area_and_gradients(nodes_elem)
        
        F_local = np.zeros(3)
        
        for q in range(3):
            xi, eta = xi_ref[q]
            zeta = 1 - xi - eta
            
            # Physical coordinates
            x_phys = zeta*nodes_elem[0,0] + xi*nodes_elem[1,0] + eta*nodes_elem[2,0]
            y_phys = zeta*nodes_elem[0,1] + xi*nodes_elem[1,1] + eta*nodes_elem[2,1]
            
            # Shape functions at quadrature point
            phi = np.array([zeta, xi, eta])
            
            # Source function value
            f_val = f(x_phys, y_phys)
            
            # Add to local load vector
            F_local += f_val * phi * w_ref[q] * 2 * area
        
        # Scatter to global
        for i in range(3):
            F_full[elem_nodes[i]] += F_local[i]

    # Extract interior load vector
    F_interior = F_full[interior_nodes]
    return F_interior, F_full

def solve_2d_poisson_neural(N=32, k1=1, k2=1, k3=1, k4=1, verbose=True):
    """
    Solve 2D Poisson equation using neural network: -∇²u = f on [0,1]×[0,1]
    
    Parameters:
    - N: mesh resolution (N×N squares)
    - k1, k2, k3, k4: parameters for source function
    - verbose: print information
    
    Returns:
    - solution: full solution vector (including boundary zeros)
    - F_interior: interior load vector
    - alpha_interior: interior solution coefficients (from neural network)
    - nodes: mesh nodes
    - elements: mesh elements
    - interior_nodes: interior node indices
    """
    
    if verbose:
        print("=== 2D Poisson Neural FEM Solver ===")
        print("Mesh resolution: {}×{} squares".format(N, N))
        print("k parameters: k1={}, k2={}, k3={}, k4={}".format(k1, k2, k3, k4))
    
    # Generate mesh
    nodes, elements, boundary_nodes, interior_nodes = generate_triangular_mesh(N)
    n_nodes = len(nodes)
    n_elements = len(elements)
    n_interior = len(interior_nodes)
    
    if verbose:
        print("Mesh: {} nodes, {} elements, {} interior DOFs".format(n_nodes, n_elements, n_interior))
    
    # Check if we have the right mesh size for the neural network
    if n_interior != 961:
        raise ValueError("Neural network expects 961 interior DOFs, but mesh has {}. Use N=32.".format(n_interior))
    
    # Assemble stiffness matrix (for reference, not used in neural prediction)
    A_interior, A_full = assemble_stiffness_matrix(nodes, elements, interior_nodes)
    
    # Assemble load vector
    F_interior, F_full = assemble_load_vector(nodes, elements, interior_nodes, k1, k2, k3, k4)
    
    if verbose:
        print("F_interior range: [{:.6f}, {:.6f}]".format(F_interior.min(), F_interior.max()))
    
    # Load trained neural network
    model, normalization_params = load_trained_neural_network()
    
    # Normalize F_interior using training normalization parameters
    F_min = normalization_params['F_min']
    F_max = normalization_params['F_max']
    alpha_min = normalization_params['alpha_min']
    alpha_max = normalization_params['alpha_max']
    
    F_normalized = (F_interior - F_min) / (F_max - F_min) * 2 - 1  # Scale to [-1, 1]
    
    if verbose:
        print("F_interior normalized range: [{:.6f}, {:.6f}]".format(F_normalized.min(), F_normalized.max()))
    
    # Predict alpha_interior using neural network
    with torch.no_grad():
        F_tensor = torch.FloatTensor(F_normalized)
        alpha_normalized = model(F_tensor).numpy()
    
    # Denormalize alpha_interior
    alpha_interior = denormalize_from_range(alpha_normalized, alpha_min, alpha_max)
    
    if verbose:
        print("alpha_interior (neural) range: [{:.6f}, {:.6f}]".format(alpha_interior.min(), alpha_interior.max()))
    
    # Reconstruct full solution (interior + boundary)
    solution = np.zeros(n_nodes)
    solution[interior_nodes] = alpha_interior
    # Boundary nodes remain zero (homogeneous Dirichlet BC)
    
    return {
        'solution': solution,
        'F_interior': F_interior,
        'alpha_interior': alpha_interior,
        'nodes': nodes,
        'elements': elements,
        'interior_nodes': interior_nodes,
        'boundary_nodes': boundary_nodes,
        'A_interior': A_interior,
        'F_full': F_full,
        'method': 'neural'
    }

def solve_2d_poisson_fem(N=32, k1=1, k2=1, k3=1, k4=1, verbose=True):
    """
    Solve 2D Poisson equation using traditional FEM: -∇²u = f on [0,1]×[0,1]
    
    Parameters:
    - N: mesh resolution (N×N squares)
    - k1, k2, k3, k4: parameters for source function
    - verbose: print information
    
    Returns:
    - solution: full solution vector (including boundary zeros)
    - F_interior: interior load vector
    - alpha_interior: interior solution coefficients (from sparse solver)
    - nodes: mesh nodes
    - elements: mesh elements
    - interior_nodes: interior node indices
    """
    
    if verbose:
        print("=== 2D Poisson Traditional FEM Solver ===")
        print("Mesh resolution: {}×{} squares".format(N, N))
        print("k parameters: k1={}, k2={}, k3={}, k4={}".format(k1, k2, k3, k4))
    
    # Generate mesh
    nodes, elements, boundary_nodes, interior_nodes = generate_triangular_mesh(N)
    n_nodes = len(nodes)
    n_elements = len(elements)
    n_interior = len(interior_nodes)
    
    if verbose:
        print("Mesh: {} nodes, {} elements, {} interior DOFs".format(n_nodes, n_elements, n_interior))
    
    # Assemble stiffness matrix
    A_interior, A_full = assemble_stiffness_matrix(nodes, elements, interior_nodes)
    
    # Assemble load vector
    F_interior, F_full = assemble_load_vector(nodes, elements, interior_nodes, k1, k2, k3, k4)
    
    if verbose:
        print("F_interior range: [{:.6f}, {:.6f}]".format(F_interior.min(), F_interior.max()))
    
    # Solve the system using sparse solver
    alpha_interior = spsolve(A_interior, F_interior)
    
    if verbose:
        print("alpha_interior (FEM) range: [{:.6f}, {:.6f}]".format(alpha_interior.min(), alpha_interior.max()))
    
    # Reconstruct full solution (interior + boundary)
    solution = np.zeros(n_nodes)
    solution[interior_nodes] = alpha_interior
    # Boundary nodes remain zero (homogeneous Dirichlet BC)
    
    return {
        'solution': solution,
        'F_interior': F_interior,
        'alpha_interior': alpha_interior,
        'nodes': nodes,
        'elements': elements,
        'interior_nodes': interior_nodes,
        'boundary_nodes': boundary_nodes,
        'A_interior': A_interior,
        'F_full': F_full,
        'method': 'fem'
    }

def analytical_solution(x, y, k1, k2, k3, k4):
    """
    Analytical solution for -∇²u = f where
    f(x,y) = sin(2πk1*x)*sin(2πk2*y) + sin(2πk3*x)*sin(2πk4*y)
    
    For each term sin(2πki*x)*sin(2πkj*y), the analytical solution is:
    u_ij(x,y) = sin(2πki*x)*sin(2πkj*y) / (4π²(ki² + kj²))
    
    Derivation: If -∇²u = sin(2πki*x)*sin(2πkj*y), then
    ∇²u = -sin(2πki*x)*sin(2πkj*y)
    Since ∇²[sin(2πki*x)*sin(2πkj*y)] = -4π²(ki² + kj²)*sin(2πki*x)*sin(2πkj*y)
    We get: u = sin(2πki*x)*sin(2πkj*y) / (4π²(ki² + kj²))
    """
    # First term: sin(2πk1*x)*sin(2πk2*y)
    if k1 == 0 and k2 == 0:
        u1 = 0
    else:
        u1 = np.sin(2*np.pi*k1*x) * np.sin(2*np.pi*k2*y) / (4*np.pi**2*(k1**2 + k2**2))
    
    # Second term: sin(2πk3*x)*sin(2πk4*y)
    if k3 == 0 and k4 == 0:
        u2 = 0
    else:
        u2 = np.sin(2*np.pi*k3*x) * np.sin(2*np.pi*k4*y) / (4*np.pi**2*(k3**2 + k4**2))
    
    return u1 + u2

def plot_solution(result, title_suffix="", save_path=None, k1=1, k2=1, k3=1, k4=1, compare_analytical=True):
    """Plot the 2D FEM solution and optionally compare with analytical solution"""
    nodes = result['nodes']
    solution = result['solution']
    
    # Extract coordinates
    x = nodes[:, 0]
    y = nodes[:, 1]
    
    N = int(np.sqrt(len(nodes))) - 1  # Assuming square mesh
    X = x.reshape(N+1, N+1)
    Y = y.reshape(N+1, N+1)
    U_fem = solution.reshape(N+1, N+1)
    
    if compare_analytical:
        # Compute analytical solution
        U_analytical = analytical_solution(X, Y, k1, k2, k3, k4)
        
        # Compute error
        U_error = np.abs(U_fem - U_analytical)
        
        # Create plots with analytical comparison
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        
        # Plot 1: FEM solution
        ax1 = axes[0, 0]
        contour1 = ax1.contourf(X, Y, U_fem, levels=20, cmap='viridis')
        ax1.contour(X, Y, U_fem, levels=20, colors='black', alpha=0.3, linewidths=0.5)
        plt.colorbar(contour1, ax=ax1)
        ax1.set_xlabel('x')
        ax1.set_ylabel('y')
        ax1.set_title('FEM Solution' + title_suffix)
        ax1.set_aspect('equal')
        
        # Plot 2: Analytical solution
        ax2 = axes[0, 1]
        contour2 = ax2.contourf(X, Y, U_analytical, levels=20, cmap='viridis')
        ax2.contour(X, Y, U_analytical, levels=20, colors='black', alpha=0.3, linewidths=0.5)
        plt.colorbar(contour2, ax=ax2)
        ax2.set_xlabel('x')
        ax2.set_ylabel('y')
        ax2.set_title('Analytical Solution' + title_suffix)
        ax2.set_aspect('equal')
        
        # Plot 3: Absolute error
        ax3 = axes[0, 2]
        contour3 = ax3.contourf(X, Y, U_error, levels=20, cmap='Reds')
        ax3.contour(X, Y, U_error, levels=20, colors='black', alpha=0.3, linewidths=0.5)
        plt.colorbar(contour3, ax=ax3)
        ax3.set_xlabel('x')
        ax3.set_ylabel('y')
        ax3.set_title('Absolute Error |FEM - Analytical|' + title_suffix)
        ax3.set_aspect('equal')
        
        # Plot 4: 3D FEM surface
        ax4 = fig.add_subplot(234, projection='3d')
        surf4 = ax4.plot_surface(X, Y, U_fem, cmap='viridis', alpha=0.8)
        ax4.set_xlabel('x')
        ax4.set_ylabel('y')
        ax4.set_zlabel('u(x,y)')
        ax4.set_title('FEM Solution - 3D')
        
        # Plot 5: 3D Analytical surface
        ax5 = fig.add_subplot(235, projection='3d')
        surf5 = ax5.plot_surface(X, Y, U_analytical, cmap='viridis', alpha=0.8)
        ax5.set_xlabel('x')
        ax5.set_ylabel('y')
        ax5.set_zlabel('u(x,y)')
        ax5.set_title('Analytical Solution - 3D')
        
        # Plot 6: 3D Error surface
        ax6 = fig.add_subplot(236, projection='3d')
        surf6 = ax6.plot_surface(X, Y, U_error, cmap='Reds', alpha=0.8)
        ax6.set_xlabel('x')
        ax6.set_ylabel('y')
        ax6.set_zlabel('Error')
        ax6.set_title('Absolute Error - 3D')
        
        # Print error statistics
        max_error = np.max(U_error)
        mean_error = np.mean(U_error)
        rms_error = np.sqrt(np.mean(U_error**2))
        
        # L2 norm of analytical solution for relative error
        analytical_l2 = np.sqrt(np.mean(U_analytical**2))
        relative_l2_error = rms_error / analytical_l2 * 100 if analytical_l2 > 0 else 0
        
        print("=== FEM vs Analytical Solution Error Analysis ===")
        print("Max absolute error: {:.2e}".format(max_error))
        print("Mean absolute error: {:.2e}".format(mean_error))
        print("RMS error: {:.2e}".format(rms_error))
        print("Relative L2 error: {:.4f}%".format(relative_l2_error))
        print("Analytical solution range: [{:.6f}, {:.6f}]".format(U_analytical.min(), U_analytical.max()))
        print("FEM solution range: [{:.6f}, {:.6f}]".format(U_fem.min(), U_fem.max()))
        
    else:
        # Create plots without analytical comparison (original behavior)
        fig, axes = plt.subplots(1, 2, figsize=(15, 6))
        
        # 2D contour plot
        ax1 = axes[0]
        contour = ax1.contourf(X, Y, U_fem, levels=20, cmap='viridis')
        ax1.contour(X, Y, U_fem, levels=20, colors='black', alpha=0.3, linewidths=0.5)
        plt.colorbar(contour, ax=ax1)
        ax1.set_xlabel('x')
        ax1.set_ylabel('y')
        ax1.set_title('2D Solution - Contour Plot' + title_suffix)
        ax1.set_aspect('equal')
        
        # 3D surface plot
        ax2 = fig.add_subplot(122, projection='3d')
        surf = ax2.plot_surface(X, Y, U_fem, cmap='viridis', alpha=0.8)
        ax2.set_xlabel('x')
        ax2.set_ylabel('y')
        ax2.set_zlabel('u(x,y)')
        ax2.set_title('2D Solution - Surface Plot' + title_suffix)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print("Plot saved to: {}".format(save_path))
    
    plt.show()

def compare_neural_fem_analytical(neural_result, fem_result, k1, k2, k3, k4, title_suffix="", save_path=None):
    """
    Comprehensive comparison of Neural, FEM, and Analytical solutions
    """
    # Extract solutions
    nodes = neural_result['nodes']
    solution_neural = neural_result['solution']
    solution_fem = fem_result['solution']
    
    # Extract coordinates
    x = nodes[:, 0]
    y = nodes[:, 1]
    
    N = int(np.sqrt(len(nodes))) - 1  # Assuming square mesh
    X = x.reshape(N+1, N+1)
    Y = y.reshape(N+1, N+1)
    
    # Reshape solutions
    U_neural = solution_neural.reshape(N+1, N+1)
    U_fem = solution_fem.reshape(N+1, N+1)
    
    # Compute analytical solution
    U_analytical = analytical_solution(X, Y, k1, k2, k3, k4)
    
    # Compute errors
    U_error_neural_analytical = np.abs(U_neural - U_analytical)
    U_error_fem_analytical = np.abs(U_fem - U_analytical)
    U_error_neural_fem = np.abs(U_neural - U_fem)
    
    # Create comprehensive comparison plot
    fig, axes = plt.subplots(3, 4, figsize=(20, 15))
    
    # Row 1: Solutions
    # Neural solution
    ax1 = axes[0, 0]
    contour1 = ax1.contourf(X, Y, U_neural, levels=20, cmap='viridis')
    ax1.contour(X, Y, U_neural, levels=20, colors='black', alpha=0.3, linewidths=0.5)
    plt.colorbar(contour1, ax=ax1)
    ax1.set_xlabel('x')
    ax1.set_ylabel('y')
    ax1.set_title('Neural Solution' + title_suffix)
    ax1.set_aspect('equal')
    
    # FEM solution
    ax2 = axes[0, 1]
    contour2 = ax2.contourf(X, Y, U_fem, levels=20, cmap='viridis')
    ax2.contour(X, Y, U_fem, levels=20, colors='black', alpha=0.3, linewidths=0.5)
    plt.colorbar(contour2, ax=ax2)
    ax2.set_xlabel('x')
    ax2.set_ylabel('y')
    ax2.set_title('FEM Solution' + title_suffix)
    ax2.set_aspect('equal')
    
    # Analytical solution
    ax3 = axes[0, 2]
    contour3 = ax3.contourf(X, Y, U_analytical, levels=20, cmap='viridis')
    ax3.contour(X, Y, U_analytical, levels=20, colors='black', alpha=0.3, linewidths=0.5)
    plt.colorbar(contour3, ax=ax3)
    ax3.set_xlabel('x')
    ax3.set_ylabel('y')
    ax3.set_title('Analytical Solution' + title_suffix)
    ax3.set_aspect('equal')
    
    # Neural vs FEM difference
    ax4 = axes[0, 3]
    contour4 = ax4.contourf(X, Y, U_error_neural_fem, levels=20, cmap='Reds')
    ax4.contour(X, Y, U_error_neural_fem, levels=20, colors='black', alpha=0.3, linewidths=0.5)
    plt.colorbar(contour4, ax=ax4)
    ax4.set_xlabel('x')
    ax4.set_ylabel('y')
    ax4.set_title('|Neural - FEM|')
    ax4.set_aspect('equal')
    
    # Row 2: Errors vs Analytical
    # Neural vs Analytical error
    ax5 = axes[1, 0]
    contour5 = ax5.contourf(X, Y, U_error_neural_analytical, levels=20, cmap='Reds')
    ax5.contour(X, Y, U_error_neural_analytical, levels=20, colors='black', alpha=0.3, linewidths=0.5)
    plt.colorbar(contour5, ax=ax5)
    ax5.set_xlabel('x')
    ax5.set_ylabel('y')
    ax5.set_title('|Neural - Analytical|')
    ax5.set_aspect('equal')
    
    # FEM vs Analytical error
    ax6 = axes[1, 1]
    contour6 = ax6.contourf(X, Y, U_error_fem_analytical, levels=20, cmap='Reds')
    ax6.contour(X, Y, U_error_fem_analytical, levels=20, colors='black', alpha=0.3, linewidths=0.5)
    plt.colorbar(contour6, ax=ax6)
    ax6.set_xlabel('x')
    ax6.set_ylabel('y')
    ax6.set_title('|FEM - Analytical|')
    ax6.set_aspect('equal')
    
    # 3D Neural solution
    ax7 = fig.add_subplot(2, 4, 3, projection='3d')
    surf7 = ax7.plot_surface(X, Y, U_neural, cmap='viridis', alpha=0.8)
    ax7.set_xlabel('x')
    ax7.set_ylabel('y')
    ax7.set_zlabel('u(x,y)')
    ax7.set_title('Neural - 3D')
    
    # 3D Analytical solution
    ax8 = fig.add_subplot(2, 4, 4, projection='3d')
    surf8 = ax8.plot_surface(X, Y, U_analytical, cmap='viridis', alpha=0.8)
    ax8.set_xlabel('x')
    ax8.set_ylabel('y')
    ax8.set_zlabel('u(x,y)')
    ax8.set_title('Analytical - 3D')
    
    # Row 3: Alpha interior comparisons
    alpha_neural = neural_result['alpha_interior']
    alpha_fem = fem_result['alpha_interior']
    dof_indices = np.arange(len(alpha_neural))
    
    # Alpha comparison
    ax9 = axes[2, 0]
    ax9.plot(dof_indices, alpha_neural, 'r-', label='Neural', alpha=0.7, linewidth=1)
    ax9.plot(dof_indices, alpha_fem, 'b--', label='FEM', alpha=0.7, linewidth=1)
    ax9.set_xlabel('DOF Index')
    ax9.set_ylabel('alpha_interior')
    ax9.set_title('Alpha Interior Comparison')
    ax9.legend()
    ax9.grid(True, alpha=0.3)
    
    # Alpha scatter plot
    ax10 = axes[2, 1]
    ax10.scatter(alpha_fem, alpha_neural, alpha=0.6, s=1)
    min_val = min(alpha_fem.min(), alpha_neural.min())
    max_val = max(alpha_fem.max(), alpha_neural.max())
    ax10.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='Perfect Match')
    ax10.set_xlabel('FEM alpha_interior')
    ax10.set_ylabel('Neural alpha_interior')
    ax10.set_title('Alpha Correlation')
    ax10.legend()
    ax10.grid(True, alpha=0.3)
    
    # Alpha error
    alpha_error = np.abs(alpha_neural - alpha_fem)
    ax11 = axes[2, 2]
    ax11.plot(dof_indices, alpha_error, 'g-', alpha=0.7)
    ax11.set_xlabel('DOF Index')
    ax11.set_ylabel('|Neural - FEM| Alpha')
    ax11.set_title('Alpha Absolute Error')
    ax11.grid(True, alpha=0.3)
    ax11.set_yscale('log')
    
    # Solution value comparison
    ax12 = axes[2, 3]
    ax12.scatter(U_fem.flatten(), U_neural.flatten(), alpha=0.6, s=1)
    min_val = min(U_fem.min(), U_neural.min())
    max_val = max(U_fem.max(), U_neural.max())
    ax12.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='Perfect Match')
    ax12.set_xlabel('FEM Solution u(x,y)')
    ax12.set_ylabel('Neural Solution u(x,y)')
    ax12.set_title('Solution Correlation')
    ax12.legend()
    ax12.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # Print comprehensive error statistics
    print("\\n=== Comprehensive Solution Comparison ===")
    
    # Neural vs Analytical
    rms_neural_analytical = np.sqrt(np.mean(U_error_neural_analytical**2))
    analytical_l2 = np.sqrt(np.mean(U_analytical**2))
    rel_neural_analytical = rms_neural_analytical / analytical_l2 * 100 if analytical_l2 > 0 else 0
    
    # FEM vs Analytical  
    rms_fem_analytical = np.sqrt(np.mean(U_error_fem_analytical**2))
    rel_fem_analytical = rms_fem_analytical / analytical_l2 * 100 if analytical_l2 > 0 else 0
    
    # Neural vs FEM
    rms_neural_fem = np.sqrt(np.mean(U_error_neural_fem**2))
    fem_l2 = np.sqrt(np.mean(U_fem**2))
    rel_neural_fem = rms_neural_fem / fem_l2 * 100 if fem_l2 > 0 else 0
    
    # Alpha comparison
    alpha_rms_error = np.sqrt(np.mean(alpha_error**2))
    alpha_rel_error = alpha_rms_error / np.sqrt(np.mean(alpha_fem**2)) * 100
    
    print("Neural vs Analytical:")
    print("  RMS error: {:.2e}, Relative L2 error: {:.4f}%".format(rms_neural_analytical, rel_neural_analytical))
    print("FEM vs Analytical:")
    print("  RMS error: {:.2e}, Relative L2 error: {:.4f}%".format(rms_fem_analytical, rel_fem_analytical))
    print("Neural vs FEM:")
    print("  RMS error: {:.2e}, Relative L2 error: {:.4f}%".format(rms_neural_fem, rel_neural_fem))
    print("Alpha Interior (Neural vs FEM):")
    print("  RMS error: {:.2e}, Relative error: {:.4f}%".format(alpha_rms_error, alpha_rel_error))
    
    print("\\nSolution ranges:")
    print("  Neural: [{:.6f}, {:.6f}]".format(U_neural.min(), U_neural.max()))
    print("  FEM: [{:.6f}, {:.6f}]".format(U_fem.min(), U_fem.max()))
    print("  Analytical: [{:.6f}, {:.6f}]".format(U_analytical.min(), U_analytical.max()))
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print("\\nPlot saved to: {}".format(save_path))
    
    plt.show()
    
    return {
        'neural_vs_analytical_rms': rms_neural_analytical,
        'neural_vs_analytical_rel': rel_neural_analytical,
        'fem_vs_analytical_rms': rms_fem_analytical,
        'fem_vs_analytical_rel': rel_fem_analytical,
        'neural_vs_fem_rms': rms_neural_fem,
        'neural_vs_fem_rel': rel_neural_fem,
        'alpha_rms_error': alpha_rms_error,
        'alpha_rel_error': alpha_rel_error
    }

# Example usage and testing
if __name__ == "__main__":
    import matplotlib
    matplotlib.use('Agg')  # Use non-interactive backend for server
    
    print("=== Neural FEM vs Traditional FEM vs Analytical Comparison ===")
    
    # Test case
    k1, k2, k3, k4 = 2, 1, 1, 3
    print("\\nTest case: k1={}, k2={}, k3={}, k4={}".format(k1, k2, k3, k4))
    
    try:
        # Solve using neural network
        print("\\n1. Solving with Neural Network...")
        neural_result = solve_2d_poisson_neural(N=32, k1=k1, k2=k2, k3=k3, k4=k4, verbose=True)
        
        # Solve using traditional FEM
        print("\\n2. Solving with Traditional FEM...")
        fem_result = solve_2d_poisson_fem(N=32, k1=k1, k2=k2, k3=k3, k4=k4, verbose=True)
        
        # Comprehensive comparison
        print("\\n3. Comprehensive Comparison...")
        comparison_stats = compare_neural_fem_analytical(
            neural_result, fem_result, k1, k2, k3, k4,
            title_suffix=" (k1={}, k2={}, k3={}, k4={})".format(k1, k2, k3, k4),
            save_path="neural_fem_analytical_comparison.png"
        )
        
        print("\\n=== Summary ===")
        print("Neural Network Performance:")
        print("  vs Analytical: {:.4f}% relative error".format(comparison_stats['neural_vs_analytical_rel']))
        print("  vs FEM: {:.4f}% relative error".format(comparison_stats['neural_vs_fem_rel']))
        print("Traditional FEM Performance:")
        print("  vs Analytical: {:.4f}% relative error".format(comparison_stats['fem_vs_analytical_rel']))
        
        if comparison_stats['neural_vs_analytical_rel'] < comparison_stats['fem_vs_analytical_rel']:
            print("\\n🎉 Neural network is MORE ACCURATE than traditional FEM!")
        else:
            print("\\n📊 Traditional FEM is more accurate than neural network.")
            
    except FileNotFoundError as e:
        print("\\nError: {}".format(e))
        print("Please make sure you have trained a neural network first by running:")
        print("  python3 train_fem_2d_dense.py --model DenseSpMV_TwoMatrix --epochs 100")
        
    except Exception as e:
        print("\\nUnexpected error: {}".format(e))
        print("\\nFalling back to traditional FEM example...")
        
        # Fallback: traditional FEM with analytical comparison
        fem_result = solve_2d_poisson_fem(N=32, k1=k1, k2=k2, k3=k3, k4=k4, verbose=True)
        plot_solution(fem_result, title_suffix=" (k1={}, k2={}, k3={}, k4={})".format(k1, k2, k3, k4), 
                     k1=k1, k2=k2, k3=k3, k4=k4, compare_analytical=True,
                     save_path="fem_analytical_comparison.png")