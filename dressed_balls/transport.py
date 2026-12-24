"""Advection and diffusion of a tracer carried by a given flow along axis 0."""
import time

import numpy as np
import scipy.sparse as sp

from .solvers import sparse_lu


def transport_matrix(cells, fluxes, inflow, outflow, diffusion):
    """First-order upwind advection plus two-point diffusion.

    Tracer enters with the inflow and leaves with the outflow; nothing diffuses through the ends.
    """
    i, j = cells.edges.T
    forward, backward = np.maximum(fluxes, 0), np.maximum(-fluxes, 0)
    advection = sp.coo_matrix((np.r_[forward, -forward, backward, -backward],
                               (np.r_[i, j, j, i], np.r_[i, i, j, j])), shape=(cells.n,) * 2)
    leaving = np.maximum(outflow, 0) + np.maximum(-inflow, 0)
    return (advection.tocsr() + sp.diags(leaving) + diffusion * cells.laplacian()).tocsc()


def breakthrough(volume, matrix, inflow, outflow, pore_volumes=3.0, steps=600, snapshots=()):
    """Inject c = 1 and record the outlet concentration against the pore volumes injected.

    Returns (pore volumes, outlet concentration, {pore volume: field}, timing).
    """
    source, sink = np.maximum(inflow, 0), np.maximum(outflow, 0)
    dt = pore_volumes * volume.sum() / source.sum() / steps
    start = time.time()
    solve = sparse_lu(sp.diags(volume) + dt * matrix)
    timing = dict(t_factor=time.time() - start)
    c = np.zeros(len(volume))
    curve, fields = [0.0], {}
    start = time.time()
    for step in range(1, steps + 1):
        c = solve(volume * c + dt * source)
        curve.append(float((sink * c).sum() / sink.sum()))
        for wanted in snapshots:
            if abs(step * pore_volumes / steps - wanted) < 1e-9:
                fields[wanted] = c.copy()
    timing['t_steps'] = time.time() - start
    return np.linspace(0, pore_volumes, steps + 1), np.array(curve), fields, timing
