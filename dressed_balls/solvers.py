"""Sparse linear solvers. Each function returns a function b -> x that can be reused."""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla


def cholesky(matrix):
    """Factorisation of a symmetric positive definite matrix (MKL PARDISO, else SuperLU)."""
    try:
        import pypardiso
    except ImportError:
        return spla.splu(sp.csc_matrix(matrix), diag_pivot_thresh=0,
                         options=dict(SymmetricMode=True)).solve
    upper = sp.csr_matrix(sp.triu(matrix, format='csr'))
    upper.sort_indices()
    pardiso = _Pardiso(upper, pypardiso)
    return pardiso.solve


class _Pardiso:
    """Keeps the PARDISO factors alive and frees them with the object."""

    def __init__(self, upper, pypardiso):
        self.matrix = upper
        self.solver = pypardiso.PyPardisoSolver(mtype=2)
        self._call(12, np.zeros(upper.shape[0]))

    def _call(self, phase, b):
        self.solver.set_phase(phase)
        return self.solver._call_pardiso(self.matrix, b)

    def solve(self, b):
        return self._call(33, np.asfortranarray(b, dtype=float))

    def __del__(self):
        try:
            self._call(-1, np.zeros(self.matrix.shape[0]))
        except Exception:       # the interpreter may already be closing
            pass


def sparse_lu(matrix):
    """Factorisation of a non-symmetric matrix (MKL PARDISO, else SuperLU)."""
    try:
        import pypardiso
    except ImportError:
        return spla.splu(sp.csc_matrix(matrix)).solve
    matrix = sp.csr_matrix(matrix)
    solver = pypardiso.PyPardisoSolver()
    solver.factorize(matrix)
    return lambda b: solver.solve(matrix, b)


def multigrid_cg(matrix, tolerance=1e-10, max_iterations=5000):
    """Conjugate gradients preconditioned by algebraic multigrid, for large systems."""
    import pyamg
    matrix = matrix.tocsr()
    preconditioner = pyamg.smoothed_aggregation_solver(matrix, symmetry='symmetric')
    preconditioner = preconditioner.aspreconditioner(cycle='V')

    def solve(b, guess=None):
        x, info = spla.cg(matrix, b, x0=guess, M=preconditioner, rtol=tolerance,
                          maxiter=max_iterations)
        if info != 0:
            raise RuntimeError('the conjugate gradients did not converge')
        return x
    return solve


def symmetric_solver(matrix, tolerance=1e-10):
    """Direct solver for small systems, multigrid for large ones."""
    n = matrix.shape[0]
    if n < 60000 or (matrix.nnz / n < 6.5 and n < 400000):
        return spla.splu(matrix.tocsc()).solve
    return multigrid_cg(matrix, tolerance)
