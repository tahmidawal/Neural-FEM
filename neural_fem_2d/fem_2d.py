# -*- coding: utf-8 -*-
# 2D Poisson FEM Solver
# Implements the same method as used in generate_fem_2d_dataset.py
# Solves: -∇²u = f on [0,1]×[0,1] with homogeneous Dirichlet BC

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import spsolve
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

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

def solve_2d_poisson(N=32, k1=1, k2=1, k3=1, k4=1, verbose=True):
    """
    Solve 2D Poisson equation: -∇²u = f on [0,1]×[0,1]
    
    Parameters:
    - N: mesh resolution (N×N squares)
    - k1, k2, k3, k4: parameters for source function
    - verbose: print information
    
    Returns:
    - solution: full solution vector (including boundary zeros)
    - F_interior: interior load vector
    - alpha_interior: interior solution coefficients
    - nodes: mesh nodes
    - elements: mesh elements
    - interior_nodes: interior node indices
    """
    
    if verbose:
        print("=== 2D Poisson FEM Solver ===")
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
    
    # Solve the system
    alpha_interior = spsolve(A_interior, F_interior)
    
    if verbose:
        print("alpha_interior range: [{:.6f}, {:.6f}]".format(alpha_interior.min(), alpha_interior.max()))
    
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
        'F_full': F_full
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

def compare_with_neural_prediction(fem_result, neural_prediction, title_suffix=""):
    """Compare FEM solution with neural network prediction"""
    alpha_fem = fem_result['alpha_interior']
    alpha_neural = neural_prediction
    
    # Compute errors
    abs_error = np.abs(alpha_fem - alpha_neural)
    rel_error = abs_error / (np.abs(alpha_fem) + 1e-12) * 100
    
    print("=== FEM vs Neural Comparison ===")
    print("FEM alpha range: [{:.6f}, {:.6f}]".format(alpha_fem.min(), alpha_fem.max()))
    print("Neural alpha range: [{:.6f}, {:.6f}]".format(alpha_neural.min(), alpha_neural.max()))
    print("Absolute error range: [{:.2e}, {:.2e}]".format(abs_error.min(), abs_error.max()))
    print("Relative error range: [{:.4f}%, {:.4f}%]".format(rel_error.min(), rel_error.max()))
    print("Mean relative error: {:.6f}%".format(rel_error.mean()))
    print("RMS relative error: {:.6f}%".format(np.sqrt(np.mean(rel_error**2))))
    
    # Plot comparison
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # DOF indices for plotting
    dof_indices = np.arange(len(alpha_fem))
    
    # Plot 1: Direct comparison
    ax1 = axes[0, 0]
    ax1.plot(dof_indices, alpha_fem, 'b-', label='FEM', alpha=0.7)
    ax1.plot(dof_indices, alpha_neural, 'r--', label='Neural', alpha=0.7)
    ax1.set_xlabel('DOF Index')
    ax1.set_ylabel('alpha_interior')
    ax1.set_title('FEM vs Neural Prediction' + title_suffix)
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Scatter plot
    ax2 = axes[0, 1]
    ax2.scatter(alpha_fem, alpha_neural, alpha=0.6, s=1)
    min_val = min(alpha_fem.min(), alpha_neural.min())
    max_val = max(alpha_fem.max(), alpha_neural.max())
    ax2.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='Perfect Match')
    ax2.set_xlabel('FEM alpha_interior')
    ax2.set_ylabel('Neural alpha_interior')
    ax2.set_title('Correlation Plot')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # Plot 3: Absolute error
    ax3 = axes[1, 0]
    ax3.plot(dof_indices, abs_error, 'g-', alpha=0.7)
    ax3.set_xlabel('DOF Index')
    ax3.set_ylabel('Absolute Error')
    ax3.set_title('Absolute Error Distribution')
    ax3.grid(True, alpha=0.3)
    ax3.set_yscale('log')
    
    # Plot 4: Relative error
    ax4 = axes[1, 1]
    ax4.plot(dof_indices, rel_error, 'orange', alpha=0.7)
    ax4.set_xlabel('DOF Index')
    ax4.set_ylabel('Relative Error (%)')
    ax4.set_title('Relative Error Distribution')
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()

# Example usage and testing
if __name__ == "__main__":
    # Example 1: Solve a single problem with analytical comparison
    print("Example 1: Single 2D FEM problem with analytical comparison")
    k1, k2, k3, k4 = 2, 3, 1, 4
    result = solve_2d_poisson(N=32, k1=k1, k2=k2, k3=k3, k4=k4)
    
    # Plot the solution with analytical comparison
    plot_solution(result, title_suffix=" (k1={}, k2={}, k3={}, k4={})".format(k1, k2, k3, k4), 
                 k1=k1, k2=k2, k3=k3, k4=k4, compare_analytical=True)
    
    print("\nExample 2: Multiple problems with different k parameters")
    k_combinations = [(1, 1, 1, 1), (2, 2, 2, 2), (1, 3, 2, 4), (5, 1, 3, 2)]
    
    for i, (k1, k2, k3, k4) in enumerate(k_combinations):
        print("\n--- Problem {} ---".format(i+1))
        result = solve_2d_poisson(N=32, k1=k1, k2=k2, k3=k3, k4=k4)
        
        print("Solution range: [{:.6f}, {:.6f}]".format(result['solution'].min(), result['solution'].max()))
        print("F_interior norm: {:.6f}".format(np.linalg.norm(result['F_interior'])))
        print("alpha_interior norm: {:.6f}".format(np.linalg.norm(result['alpha_interior'])))
        
        # Quick analytical comparison (without plotting)
        nodes = result['nodes']
        x = nodes[:, 0]
        y = nodes[:, 1]
        N = int(np.sqrt(len(nodes))) - 1
        X = x.reshape(N+1, N+1)
        Y = y.reshape(N+1, N+1)
        U_analytical = analytical_solution(X, Y, k1, k2, k3, k4)
        U_fem = result['solution'].reshape(N+1, N+1)
        
        rms_error = np.sqrt(np.mean((U_fem - U_analytical)**2))
        analytical_l2 = np.sqrt(np.mean(U_analytical**2))
        relative_l2_error = rms_error / analytical_l2 * 100 if analytical_l2 > 0 else 0
        
        print("RMS error vs analytical: {:.2e}".format(rms_error))
        print("Relative L2 error: {:.4f}%".format(relative_l2_error))