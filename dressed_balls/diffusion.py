"""Steady and transient diffusion on any set of cells (diffusion coefficient 1 in the pores)."""
import time

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components

from .solvers import cholesky, multigrid_cg, symmetric_solver


def dirichlet_terms(cells, values):
    """Diagonal and right-hand side for given values on box faces, e.g. {'lo0': 1, 'hi0': 0}."""
    diagonal, rhs = np.zeros(cells.n), np.zeros(cells.n)
    for name, value in values.items():
        touched, trans = cells.boundary[name]
        np.add.at(diagonal, touched, trans)
        np.add.at(rhs, touched, trans * value)
    return diagonal, rhs


def solve_steady(cells, values):
    """Steady field for given values on some box faces and no flux elsewhere.

    Cells that are not connected to one of these faces get NaN.
    """
    laplacian = cells.laplacian()
    diagonal, rhs = dirichlet_terms(cells, values)
    _, cluster = connected_components(laplacian, directed=False)
    active = np.flatnonzero(np.isin(cluster, np.unique(cluster[diagonal > 0])))
    matrix = (laplacian + sp.diags(diagonal)).tocsr()[active][:, active]
    u = np.full(cells.n, np.nan)
    u[active] = symmetric_solver(matrix)(rhs[active])
    return u


def inlet_flux(cells, u, axis=0):
    """Total flux entering through the low face of `axis`, where u = 1."""
    touched, trans = cells.boundary[f'lo{axis}']
    return float(np.nansum(trans * (1 - u[touched])))


def cross_section(shape, axis):
    return np.prod([n for k, n in enumerate(shape) if k != axis])


def effective_diffusivity(cells, shape, axis=0):
    """D_eff / D of the sample along `axis`."""
    u = solve_steady(cells, {f'lo{axis}': 1.0, f'hi{axis}': 0.0})
    return inlet_flux(cells, u, axis) * shape[axis] / cross_section(shape, axis)


def through_diffusion(cells, schedule, record_every, snapshot_times, time_scale=1.0):
    """Diffusion along axis 0 from an empty sample, c = 1 at the inlet and c = 0 at the outlet.

    schedule: list of (time step, end time), solved with implicit Euler. time_scale is the size of
    the time unit of this grid (used when two voxel sizes are compared).
    Returns the curves (time, cumulative outlet flux Q, mass M) and the fields at snapshot_times.
    """
    laplacian = cells.laplacian()
    diagonal, rhs = dirichlet_terms(cells, {'lo0': 1.0, 'hi0': 0.0})
    outlet, trans_out = cells.boundary['hi0']
    c = np.zeros(cells.n)
    t = flux = solver_time = 0.0
    curves = dict(t=[0.0], Q=[0.0], M=[0.0])
    fields = {}
    start = time.time()
    for step, end in schedule:
        dt = step / time_scale
        tic = time.time()
        matrix = sp.diags(cells.volume) + dt * (laplacian + sp.diags(diagonal))
        if cells.n < 600_000:
            factor = cholesky(matrix)
            solve = lambda b, guess: factor(b)
        else:
            solve = multigrid_cg(matrix, tolerance=1e-8, max_iterations=500)
        solver_time += time.time() - tic
        while t < end - 1e-9:
            tic = time.time()
            c = solve(cells.volume * c + dt * rhs, c)
            solver_time += time.time() - tic
            flux += dt * float(np.sum(trans_out * c[outlet]))
            t += step
            if abs(t / record_every - round(t / record_every)) < 1e-9:
                curves['t'].append(t)
                curves['Q'].append(flux)
                curves['M'].append(float(cells.volume @ c))
            for wanted in snapshot_times:
                if abs(t - wanted) < 1e-6:
                    fields[wanted] = c.copy()
    curves.update(wall=time.time() - start, t_solve=solver_time)
    return curves, fields
