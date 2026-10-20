import numpy as np
import numpy.typing as npt

from resource_transfer.graph_utils import get_stochastic_weight_matrix


def run_simplest_graph(G, starting_spread: npt.NDArray, added_values: npt.NDArray, task_demand: npt.NDArray, alpha: float, print_eigenvectors=False) -> dict:
    W = get_stochastic_weight_matrix(G, alpha)
    return run_simplest(W, starting_spread, added_values,task_demand, print_eigenvectors)

def run_simplest(matrix: npt.NDArray, x: npt.NDArray, added_values: npt.NDArray, task_demand: npt.NDArray, print_eigenvectors=False) -> dict:
    check_eigens(matrix, print_eigenvectors)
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
            print(f"Converged after {i + 1} iterations")
            print(new_x)
            
            print("Initial total:", starting_values.sum())
            print("Final total:", new_x.sum())
            print("Row sums:", matrix.sum(axis=1))
            print("Added values:", added_values)
            print("External outflow:", task_demand)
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
         "residual" : np.max(abs_resid) #how much it would change with one more iteration
    }
    


def check_eigens(matrix: npt.NDArray, print_eigens: bool):
        eigenvalues, eigenvectors = np.linalg.eig(matrix)

        if print_eigens:
            print("Eigenvalues:")
            print(eigenvalues)

            print("\nEigenvectors:")
            print(eigenvectors)

        spectral_radius = np.max(np.abs(eigenvalues))

        if spectral_radius < 1:
            print("Spectral radius < 1: It will converge.")
        else:
            print("Spectral radius >= 1: convergence unknown.")
