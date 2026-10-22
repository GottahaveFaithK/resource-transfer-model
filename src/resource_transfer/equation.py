import numpy as np
import numpy.typing as npt

from resource_transfer.graph_utils import get_stochastic_weight_matrix


def run_simplest_graph(G, starting_spread: npt.NDArray, added_values: npt.NDArray, task_demand: npt.NDArray, alpha: float, print_eigenvectors=False) -> dict:
    W = get_stochastic_weight_matrix(G, alpha)
    return run_simplest(W, starting_spread, added_values,task_demand, print_eigenvectors)

def run_simplest(matrix: npt.NDArray, x: npt.NDArray, added_values: npt.NDArray, task_demand: npt.NDArray, print_eigenvectors=False) -> dict:
    check_eigens(matrix.T, print_eigenvectors)
    starting_values = x.copy()
    
    max_iterations = 10000
    tolerance = 0.000001

    convergence = False
    iterations = 0

    for i in range(max_iterations):
        new_x = matrix.T @ x + added_values - task_demand
        iterations += 1

        if np.allclose(new_x, x, atol=tolerance, rtol = 0):
            convergence = True
            
            break

        x = new_x
    
    resid_x = matrix.T @ new_x + added_values - task_demand

    resid_x = resid_x - new_x
    abs_resid = np.abs(resid_x)

    return {
         "final_values": new_x,
         "initial_values": starting_values,
         "converged": convergence,
         "iterations": iterations,
         "initial_total": starting_values.sum(),
         "final_total": new_x.sum(),
         "residual" : np.max(abs_resid), #how much it would change with one more iteration
         "net_external_flow": added_values.sum() - task_demand.sum() #check if overall things are leaving the system
    }
    


def check_eigens(matrix: npt.NDArray):
        eigenvalues, eigenvectors = np.linalg.eig(matrix)

        spectral_radius = np.max(np.abs(eigenvalues))

        eigenvalue_behavior = []
        tol = 1e-6 #tolerance as magnitude may not be exact
        eigenvalue_oscillating = []

        for eigen in eigenvalues:
            if abs(abs(eigen) - 1) < tol: #|eigen| == 1
                    category = "Persistent"
            elif abs(eigen) < 1 - tol: #|eigen| < 1
                category = "Decaying"
            else:
                category = "Growing" #|eigen| > 1

            eigenvalue_behavior.append(category)

            if abs(np.imag(eigen)) > tol or np.real(eigen) < 0:
                eigenvalue_oscillating.append(True)
            else:
                 eigenvalue_oscillating.append(False)
            
                 
        return {
             "eigenvalues": eigenvalues,
             "eigenvectors": eigenvectors,
             "spectral_radius": spectral_radius,
             "eigenvalue_behavior": eigenvalue_behavior,
             "eigenvalue_oscillating": eigenvalue_oscillating
        }
