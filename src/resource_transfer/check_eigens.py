import numpy as np
import numpy.typing as npt


def check_eigens(matrix: npt.NDArray):

        """
        Retrive eigenvalues, specteral radius, the growing/decaying/persistent behavior, and whether they oscillate. 

        Parameters
        ----------
        matrix : numpy.ndarray
            Weight matrix.

        Returns
        -------
        dict
            eigenvalues, eigenvectors, spectral radius, eigenvalue behavior, eigenvalue oscillating booleans.
        """
            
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
