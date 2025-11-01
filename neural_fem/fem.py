# FEM for 1D Poisson with Dirichlet BCs on [0,1]
# f(x) = sin(2π k1 x) + sin(2π k2 x)
# P1 elements on a uniform mesh with N elements (resolution)
# We'll compute the solution, compare to the analytic solution, and report errors.

import numpy as np
import math
import matplotlib.pyplot as plt
import pandas as pd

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

# --- solve ---
alpha_int = np.linalg.solve(A, F)

# reconstruct nodal solution (include boundaries)
u_h = np.zeros(N+1)
u_h[1:N] = alpha_int  # interior

# exact on nodes
u_ex_nodes = u_exact(x)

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

# Show a small table
df = pd.DataFrame({
    "N_elements":[N],
    "k1":[k1],
    "k2":[k2],
    "MSE_nodes":[mse_nodes],
    "L2_error":[L2_err],
    "H1_seminorm_error":[H1_semi_err],
})
# Save the plots

plt.figure()
plt.plot(x, u_ex_nodes, label="Exact u(x)")
plt.plot(x, u_h, linestyle="--", label="FEM u_h(x)")
plt.title("1D Poisson: Exact vs FEM (P1, N=256)")
plt.xlabel("x")
plt.ylabel("u")
plt.legend()
plt.savefig("plots/exact_vs_fem.png")
plt.close()
resid = np.linalg.norm(A @ alpha_int - F)
resid

