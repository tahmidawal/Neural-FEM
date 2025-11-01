#!/usr/bin/env python3
"""
Generate Generalized FEM Dataset with Various Source Function Types
- Multiple sinusoids (2-3 components)
- Gaussian functions with different sharpness
- Random functions with various characteristics
- Polynomial functions
- Exponential functions
"""

import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime
import os
from typing import List, Tuple, Dict, Callable
from fem_scenarios import FEMSolver

class GeneralizedSourceFunctions:
    """Collection of various source function types for FEM problems"""
    
    def __init__(self, x_domain: np.ndarray):
        self.x = x_domain
        
    def multi_sinusoid(self, frequencies: List[float], amplitudes: List[float] = None, phases: List[float] = None) -> np.ndarray:
        """Multiple sinusoidal components: f(x) = Σ A_i * sin(2π * freq_i * x + φ_i)"""
        if amplitudes is None:
            amplitudes = [1.0] * len(frequencies)
        if phases is None:
            phases = [0.0] * len(frequencies)
            
        f_vals = np.zeros_like(self.x)
        for freq, amp, phase in zip(frequencies, amplitudes, phases):
            f_vals += amp * np.sin(2 * np.pi * freq * self.x + phase)
        return f_vals
    
    def gaussian_functions(self, centers: List[float], widths: List[float], amplitudes: List[float] = None) -> np.ndarray:
        """Multiple Gaussian functions: f(x) = Σ A_i * exp(-((x - c_i) / w_i)^2)"""
        if amplitudes is None:
            amplitudes = [1.0] * len(centers)
            
        f_vals = np.zeros_like(self.x)
        for center, width, amp in zip(centers, widths, amplitudes):
            f_vals += amp * np.exp(-((self.x - center) / width)**2)
        return f_vals
    
    def random_fourier_series(self, n_modes: int, seed: int = None) -> np.ndarray:
        """Random Fourier series with random coefficients"""
        if seed is not None:
            np.random.seed(seed)
            
        f_vals = np.zeros_like(self.x)
        for k in range(1, n_modes + 1):
            a_k = np.random.uniform(-1, 1)
            b_k = np.random.uniform(-1, 1)
            f_vals += a_k * np.cos(2 * np.pi * k * self.x) + b_k * np.sin(2 * np.pi * k * self.x)
        return f_vals
    
    def polynomial_functions(self, coefficients: List[float]) -> np.ndarray:
        """Polynomial functions: f(x) = Σ c_i * x^i"""
        f_vals = np.zeros_like(self.x)
        for i, coeff in enumerate(coefficients):
            f_vals += coeff * (self.x ** i)
        return f_vals
    
    def exponential_functions(self, rates: List[float], amplitudes: List[float] = None, shifts: List[float] = None) -> np.ndarray:
        """Exponential functions: f(x) = Σ A_i * exp(r_i * (x - s_i))"""
        if amplitudes is None:
            amplitudes = [1.0] * len(rates)
        if shifts is None:
            shifts = [0.5] * len(rates)  # Center in domain
            
        f_vals = np.zeros_like(self.x)
        for rate, amp, shift in zip(rates, amplitudes, shifts):
            f_vals += amp * np.exp(rate * (self.x - shift))
        return f_vals
    
    def piecewise_functions(self, breakpoints: List[float], values: List[float]) -> np.ndarray:
        """Piecewise constant functions"""
        f_vals = np.zeros_like(self.x)
        breakpoints = [0.0] + sorted(breakpoints) + [1.0]
        
        for i in range(len(breakpoints) - 1):
            mask = (self.x >= breakpoints[i]) & (self.x < breakpoints[i + 1])
            if i < len(values):
                f_vals[mask] = values[i]
        return f_vals
    
    def mixed_functions(self, function_types: List[str], parameters: List[Dict]) -> np.ndarray:
        """Combine multiple function types"""
        f_vals = np.zeros_like(self.x)
        
        for func_type, params in zip(function_types, parameters):
            if func_type == 'sinusoid':
                f_vals += self.multi_sinusoid(**params)
            elif func_type == 'gaussian':
                f_vals += self.gaussian_functions(**params)
            elif func_type == 'polynomial':
                f_vals += self.polynomial_functions(**params)
            elif func_type == 'exponential':
                f_vals += self.exponential_functions(**params)
            elif func_type == 'piecewise':
                f_vals += self.piecewise_functions(**params)
                
        return f_vals

def generate_diverse_source_functions(n_samples: int = 2000, N: int = 256, seed: int = 42) -> List[Tuple[np.ndarray, Dict]]:
    """Generate diverse source functions for FEM training"""
    
    np.random.seed(seed)
    x_fine = np.linspace(0, 1, 1000)  # High resolution for function generation
    source_gen = GeneralizedSourceFunctions(x_fine)
    
    functions = []
    
    print(f"Generating {n_samples} diverse source functions...")
    
    # 1. Multi-sinusoids (30% of data)
    n_sinusoids = int(0.3 * n_samples)
    print(f"  Generating {n_sinusoids} multi-sinusoidal functions...")
    
    for i in range(n_sinusoids):
        n_components = np.random.choice([2, 3, 4])  # 2-4 sinusoidal components
        frequencies = np.random.uniform(1, 10, n_components)
        amplitudes = np.random.uniform(0.5, 2.0, n_components)
        phases = np.random.uniform(0, 2*np.pi, n_components)
        
        f_vals = source_gen.multi_sinusoid(frequencies, amplitudes, phases)
        
        metadata = {
            'type': 'multi_sinusoid',
            'frequencies': frequencies.tolist(),
            'amplitudes': amplitudes.tolist(),
            'phases': phases.tolist(),
            'n_components': n_components
        }
        
        functions.append((f_vals, metadata))
    
    # 2. Gaussian functions (25% of data)
    n_gaussians = int(0.25 * n_samples)
    print(f"  Generating {n_gaussians} Gaussian functions...")
    
    for i in range(n_gaussians):
        n_peaks = np.random.choice([1, 2, 3])  # 1-3 Gaussian peaks
        centers = np.random.uniform(0.1, 0.9, n_peaks)
        widths = np.random.uniform(0.05, 0.3, n_peaks)  # Various sharpness
        amplitudes = np.random.uniform(0.5, 3.0, n_peaks)
        
        f_vals = source_gen.gaussian_functions(centers.tolist(), widths.tolist(), amplitudes.tolist())
        
        metadata = {
            'type': 'gaussian',
            'centers': centers.tolist(),
            'widths': widths.tolist(),
            'amplitudes': amplitudes.tolist(),
            'n_peaks': n_peaks
        }
        
        functions.append((f_vals, metadata))
    
    # 3. Random Fourier series (20% of data)
    n_fourier = int(0.2 * n_samples)
    print(f"  Generating {n_fourier} random Fourier series...")
    
    for i in range(n_fourier):
        n_modes = np.random.choice([3, 5, 7, 10])
        f_vals = source_gen.random_fourier_series(n_modes, seed=seed + i)
        
        metadata = {
            'type': 'random_fourier',
            'n_modes': n_modes,
            'seed': seed + i
        }
        
        functions.append((f_vals, metadata))
    
    # 4. Polynomial functions (10% of data)
    n_poly = int(0.1 * n_samples)
    print(f"  Generating {n_poly} polynomial functions...")
    
    for i in range(n_poly):
        degree = np.random.choice([2, 3, 4])
        coefficients = np.random.uniform(-2, 2, degree + 1)
        
        f_vals = source_gen.polynomial_functions(coefficients.tolist())
        
        metadata = {
            'type': 'polynomial',
            'coefficients': coefficients.tolist(),
            'degree': degree
        }
        
        functions.append((f_vals, metadata))
    
    # 5. Mixed functions (15% of data)
    n_mixed = n_samples - len(functions)  # Remaining samples
    print(f"  Generating {n_mixed} mixed functions...")
    
    for i in range(n_mixed):
        # Randomly combine 2-3 function types
        available_types = ['sinusoid', 'gaussian', 'polynomial']
        n_types = np.random.choice([2, 3])
        selected_types = np.random.choice(available_types, n_types, replace=False)
        
        function_types = []
        parameters = []
        
        for func_type in selected_types:
            if func_type == 'sinusoid':
                n_comp = np.random.choice([1, 2])
                function_types.append('sinusoid')
                parameters.append({
                    'frequencies': np.random.uniform(1, 8, n_comp).tolist(),
                    'amplitudes': np.random.uniform(0.3, 1.0, n_comp).tolist()
                })
            elif func_type == 'gaussian':
                n_peaks = np.random.choice([1, 2])
                function_types.append('gaussian')
                parameters.append({
                    'centers': np.random.uniform(0.2, 0.8, n_peaks).tolist(),
                    'widths': np.random.uniform(0.1, 0.2, n_peaks).tolist(),
                    'amplitudes': np.random.uniform(0.5, 1.5, n_peaks).tolist()
                })
            elif func_type == 'polynomial':
                degree = np.random.choice([2, 3])
                function_types.append('polynomial')
                parameters.append({
                    'coefficients': np.random.uniform(-1, 1, degree + 1).tolist()
                })
        
        f_vals = source_gen.mixed_functions(function_types, parameters)
        
        metadata = {
            'type': 'mixed',
            'function_types': function_types,
            'parameters': parameters
        }
        
        functions.append((f_vals, metadata))
    
    print(f"Generated {len(functions)} diverse source functions")
    return functions

def create_generalized_fem_dataset(n_samples: int = 2000, N: int = 256, save_dir: str = "data"):
    """Create generalized FEM dataset with diverse source functions"""
    
    print("="*80)
    print("GENERALIZED FEM DATASET GENERATION")
    print("="*80)
    
    # Generate diverse source functions
    source_functions = generate_diverse_source_functions(n_samples, N)
    
    # Initialize FEM solver
    solver = FEMSolver(N)
    x_fine = np.linspace(0, 1, 1000)
    
    # Storage arrays
    load_vectors = []
    alpha_solutions = []
    source_metadata = []
    errors = []
    
    print(f"\nSolving FEM systems for {n_samples} samples...")
    
    for i, (f_vals, metadata) in enumerate(source_functions):
        if (i + 1) % 200 == 0:
            print(f"  Progress: {i+1}/{n_samples} samples")
        
        # Create custom source function
        def custom_source(x):
            # Interpolate the generated function to the query points
            return np.interp(x, x_fine, f_vals)
        
        # Solve FEM system with custom source
        alpha_int, F, u_h = solver.solve_custom_source(custom_source)
        
        # Compute errors (we don't have exact solution, so use numerical reference)
        # For now, we'll store basic metrics
        error_metrics = {
            'residual': np.linalg.norm(solver.A @ alpha_int - F),
            'solution_norm': np.linalg.norm(alpha_int),
            'load_norm': np.linalg.norm(F)
        }
        
        # Store data
        load_vectors.append(F)
        alpha_solutions.append(alpha_int)
        source_metadata.append(metadata)
        errors.append(error_metrics)
    
    # Convert to numpy arrays
    load_vectors = np.array(load_vectors)
    alpha_solutions = np.array(alpha_solutions)
    
    # Create dataset dictionary
    dataset = {
        'load_vectors': load_vectors,
        'alpha_solutions': alpha_solutions,
        'source_metadata': source_metadata,
        'errors': errors,
        'metadata': {
            'n_samples': n_samples,
            'N_elements': N,
            'n_interior_nodes': N - 1,
            'x_interior': solver.x[1:-1],
            'h': solver.h,
            'function_types': ['multi_sinusoid', 'gaussian', 'random_fourier', 'polynomial', 'mixed'],
            'generation_date': datetime.now().isoformat()
        }
    }
    
    # Ensure save directory exists
    os.makedirs(save_dir, exist_ok=True)
    
    # Save dataset
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"fem_generalized_dataset_{n_samples}samples_{timestamp}.npz"
    filepath = os.path.join(save_dir, filename)
    
    # Save using numpy's compressed format
    np.savez_compressed(filepath, **dataset)
    
    print(f"\nGeneralized dataset saved to: {filepath}")
    print(f"Dataset shape: Load vectors {load_vectors.shape}, Alpha solutions {alpha_solutions.shape}")
    
    # Create summary statistics
    print_dataset_summary(dataset)
    
    return dataset, filepath

def print_dataset_summary(dataset: Dict):
    """Print summary statistics of the generalized dataset"""
    load_vectors = dataset['load_vectors']
    alpha_solutions = dataset['alpha_solutions']
    source_metadata = dataset['source_metadata']
    
    print("\n" + "="*60)
    print("GENERALIZED DATASET SUMMARY")
    print("="*60)
    
    print(f"Total samples: {len(load_vectors)}")
    print(f"Load vector dimension: {load_vectors.shape[1]}")
    print(f"Alpha solution dimension: {alpha_solutions.shape[1]}")
    
    # Function type distribution
    type_counts = {}
    for metadata in source_metadata:
        func_type = metadata['type']
        type_counts[func_type] = type_counts.get(func_type, 0) + 1
    
    print(f"\nFunction type distribution:")
    for func_type, count in type_counts.items():
        percentage = (count / len(source_metadata)) * 100
        print(f"  {func_type}: {count} samples ({percentage:.1f}%)")
    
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
    
    print("="*60)

def main():
    """Main function to generate generalized dataset"""
    import argparse
    
    parser = argparse.ArgumentParser(description='Generate Generalized FEM Dataset')
    parser.add_argument('--samples', type=int, default=2000, help='Number of samples to generate')
    parser.add_argument('--elements', type=int, default=256, help='Number of FEM elements')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    
    args = parser.parse_args()
    
    # Set random seed for reproducibility
    np.random.seed(args.seed)
    
    # Generate dataset
    dataset, filepath = create_generalized_fem_dataset(
        n_samples=args.samples,
        N=args.elements,
        save_dir="data"
    )
    
    print(f"\nGeneralized FEM dataset generation completed!")
    print(f"Dataset saved to: {filepath}")
    
    return dataset, filepath

if __name__ == "__main__":
    dataset, filepath = main()
