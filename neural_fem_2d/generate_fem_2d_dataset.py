# -*- coding: utf-8 -*-
# Generate dataset of F_interior -> alpha_interior pairs for 2D Poisson FEM
# Varying k1, k2, k3, k4 from 1 to 15 (integers)
# This creates training data for neural networks to learn the FEM solver mapping

import numpy as np
# import pandas as pd  # Not needed for this script
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import spsolve
import time
from datetime import datetime
import os

# --- Mesh Generation (same as fem_2d.py) ---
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
    
    return A_interior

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
    return F_interior

def generate_dataset(N=32, k_range=(1, 15), n_samples=None, save_file=True):
    """
    Generate dataset of F_interior -> α_interior pairs
    
    Parameters:
    - N: mesh resolution (N×N squares)
    - k_range: tuple (min_k, max_k) for k values
    - n_samples: number of samples to generate (if None, generates all combinations)
    - save_file: whether to save the dataset to file
    """
    
    print("=== 2D FEM Dataset Generation ===")
    print(f"Mesh resolution: {N}×{N} squares")
    print(f"k parameter range: {k_range[0]} to {k_range[1]}")
    
    # Generate mesh (this is done once)
    print("Generating mesh...")
    nodes, elements, boundary_nodes, interior_nodes = generate_triangular_mesh(N)
    n_nodes = len(nodes)
    n_elements = len(elements)
    n_interior = len(interior_nodes)
    
    print(f"Mesh: {n_nodes} nodes, {n_elements} elements, {n_interior} interior DOFs")
    
    # Assemble stiffness matrix (this is constant for fixed mesh)
    print("Assembling stiffness matrix...")
    A_interior = assemble_stiffness_matrix(nodes, elements, interior_nodes)
    
    # Generate parameter combinations
    k_min, k_max = k_range
    k_values = list(range(k_min, k_max + 1))
    
    if n_samples is None:
        # Generate all combinations
        from itertools import product
        k_combinations = list(product(k_values, repeat=4))
        n_samples = len(k_combinations)
        print(f"Generating all {n_samples} combinations of (k1,k2,k3,k4)")
    else:
        # Generate random combinations
        np.random.seed(42)  # for reproducibility
        k_combinations = []
        for _ in range(n_samples):
            k_combo = tuple(np.random.choice(k_values, 4))
            k_combinations.append(k_combo)
        print(f"Generating {n_samples} random combinations of (k1,k2,k3,k4)")
    
    # Storage for dataset
    F_data = np.zeros((n_samples, n_interior))
    alpha_data = np.zeros((n_samples, n_interior))
    k_params = np.zeros((n_samples, 4), dtype=int)
    
    print("Generating F_interior -> α_interior pairs...")
    start_time = time.time()
    
    for i, (k1, k2, k3, k4) in enumerate(k_combinations):
        if i % 100 == 0:
            elapsed = time.time() - start_time
            print(f"  Sample {i+1}/{n_samples} (k1={k1}, k2={k2}, k3={k3}, k4={k4}) - {elapsed:.1f}s")
        
        # Assemble load vector for this k combination
        F_interior = assemble_load_vector(nodes, elements, interior_nodes, k1, k2, k3, k4)
        
        # Solve the system
        alpha_interior = spsolve(A_interior, F_interior)
        
        # Store data
        F_data[i] = F_interior
        alpha_data[i] = alpha_interior
        k_params[i] = [k1, k2, k3, k4]
    
    total_time = time.time() - start_time
    print(f"Dataset generation complete! Total time: {total_time:.1f}s")
    
    # Dataset statistics
    print("\n=== Dataset Statistics ===")
    print(f"F_interior range: [{F_data.min():.6f}, {F_data.max():.6f}]")
    print(f"α_interior range: [{alpha_data.min():.6f}, {alpha_data.max():.6f}]")
    print(f"F_interior std: {F_data.std():.6f}")
    print(f"α_interior std: {alpha_data.std():.6f}")
    
    # k parameter distribution
    print(f"k1 range: {k_params[:,0].min()} to {k_params[:,0].max()}")
    print(f"k2 range: {k_params[:,1].min()} to {k_params[:,1].max()}")
    print(f"k3 range: {k_params[:,2].min()} to {k_params[:,2].max()}")
    print(f"k4 range: {k_params[:,3].min()} to {k_params[:,3].max()}")
    
    if save_file:
        # Save dataset
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"fem_2d_dataset_{n_samples}samples_{timestamp}.npz"
        
        # Create data directory if it doesn't exist
        os.makedirs("data", exist_ok=True)
        filepath = os.path.join("data", filename)
        
        np.savez_compressed(filepath,
                          F_interior=F_data,
                          alpha_interior=alpha_data,
                          k_params=k_params,
                          nodes=nodes,
                          elements=elements,
                          interior_nodes=interior_nodes,
                          boundary_nodes=boundary_nodes,
                          mesh_N=N,
                          k_range=k_range)
        
        print(f"\nDataset saved to: {filepath}")
        print(f"File size: {os.path.getsize(filepath) / 1024**2:.1f} MB")
        
        # Save metadata
        metadata = {
            'n_samples': n_samples,
            'n_interior_dofs': n_interior,
            'mesh_resolution': f"{N}x{N}",
            'k_range': f"{k_range[0]}-{k_range[1]}",
            'generation_time_seconds': total_time,
            'timestamp': timestamp,
            'F_min': float(F_data.min()),
            'F_max': float(F_data.max()),
            'alpha_min': float(alpha_data.min()),
            'alpha_max': float(alpha_data.max()),
        }
        
        metadata_file = filepath.replace('.npz', '_metadata.json')
        import json
        with open(metadata_file, 'w') as f:
            json.dump(metadata, f, indent=2)
        
        print(f"Metadata saved to: {metadata_file}")
    
    return F_data, alpha_data, k_params, nodes, elements, interior_nodes

if __name__ == "__main__":
    # Generate dataset with different options
    
    # Option 1: Small test dataset (1000 random samples)
    print("Generating small test dataset...")
    F_data, alpha_data, k_params, nodes, elements, interior_nodes = generate_dataset(
        N=32, 
        k_range=(1, 15), 
        n_samples=1000, 
        save_file=True
    )
    
    # Option 2: Medium dataset (5000 random samples) - uncomment to run
    # print("\nGenerating medium dataset...")
    # F_data, alpha_data, k_params, nodes, elements, interior_nodes = generate_dataset(
    #     N=32, 
    #     k_range=(1, 15), 
    #     n_samples=5000, 
    #     save_file=True
    # )
    
    # Option 3: Full combinatorial dataset (15^4 = 50625 samples) - uncomment to run
    # WARNING: This will take a long time and generate a large file!
    # print("\nGenerating full combinatorial dataset...")
    # F_data, alpha_data, k_params, nodes, elements, interior_nodes = generate_dataset(
    #     N=32, 
    #     k_range=(1, 15), 
    #     n_samples=None,  # All combinations
    #     save_file=True
    # )
    
    print("\n=== Dataset Generation Complete ===")
