import numpy as np
import numpy.typing as npt

from resource_transfer.check_eigens import check_eigens
from resource_transfer.graph_utils import get_stochastic_weight_matrix


def run_nonnegative_transfer_graph(
        G, 
        starting_spread: npt.NDArray, 
        added_values: npt.NDArray, 
        subtracted_values: npt.NDArray, 
        alpha: float, 
        max_iterations: int = 10000
        ) -> dict:

    """
    Get a stochastic weight matrix with self loops before calling the run_nonnegative_transfer equation to simulate resource 
    transfer across nodes in a graph. Prevents nodes from transfering negative values. This model discards negatives rather 
    than preserving debt across iterations.

    Parameters
    ----------
    G : DiGraph
        The directed graph.
    starting_spread : numpy.ndarray
        The starting distribution of resources across nodes.
    added_values : numpy.ndarray
        External resource additions at each iteration.
    subtracted_values : numpy.ndarray
        Resources removed from the system at each iteration.
    alpha : float
        The percentage of resources distributed to other nodes. Ex: 0.8 means a node retains 20% and distributes 80%.
    max_iterations : int
        Maximum number of iterations.

    Returns
    -------
    dict
        Final resource values, convergence information,
        resource totals, residual, external flow, and
        eigenvalue analysis.
    """

    W = get_stochastic_weight_matrix(G, alpha)
    return run_nonnegative_transfer(W, starting_spread, added_values,subtracted_values, max_iterations)

def run_nonnegative_transfer(
        matrix: npt.NDArray, 
        x: npt.NDArray, 
        added_values: npt.NDArray, 
        subtracted_values: npt.NDArray, 
        max_iterations: int = 10000
        ) -> dict:
    
    """
    Simulate iterative resource transfer between nodes on a graph. Prevents nodes from transfering negative values.
    This model discards negatives rather than preserving debt across iterations.

    Parameters
    ----------
    matrix : numpy.ndarray
        Weight matrix.
    x : numpy.ndarray
        Initial resource values for each node.
    added_values : numpy.ndarray
        External resource additions at each iteration.
    subtracted_values : numpy.ndarray
        Resources removed from the system at each iteration.
    max_iterations : int
        Maximum number of iterations.

    Returns
    -------
    dict
        Final resource values, convergence information,
        resource totals, residual, external flow, and
        eigenvalue analysis.
    """
        
    eigens = check_eigens(matrix.T)
    starting_values = x.copy()
    
    tolerance = 0.000001

    convergence = False
    iterations = 0

    for i in range(max_iterations):
        balance = x + added_values - subtracted_values
        new_x = matrix.T @ np.maximum(balance, 0)
        iterations += 1

        if np.allclose(new_x, x, atol=tolerance, rtol = 0):
            convergence = True
            
            break

        x = new_x
    
    resid_x = matrix.T @ new_x + added_values - subtracted_values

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
         "net_external_flow": added_values.sum() - subtracted_values.sum(), #check if overall things are leaving the system
         "eigens": eigens #return the dictionary from check_eigens
    }
    