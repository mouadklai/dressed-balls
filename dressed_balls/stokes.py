"""Reference flow: Stokes equations on the voxels (staggered grid, viscosity 1).

One pressure per pore voxel and one velocity per open voxel face. The velocity is zero on the
solid and on the sides of the box. A layer of fluid with fixed pressure (1 and 0) is added
before and after the sample along axis 0.
"""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla


def solve_stokes(pore, slip_sides=False, direct=None):
    """Returns dict(K, pressure, velocity): permeability, pressure image, and face velocities
    along each axis (on the image with its two extra layers).

    slip_sides=True makes the sides of the box symmetry planes instead of walls.
    """
    fluid = np.pad(pore, [(1, 1), (0, 0), (0, 0)], constant_values=True)
    reservoir = np.zeros(fluid.shape, bool)
    reservoir[[0, -1]] = True
    fixed_pressure = np.zeros(fluid.shape)
    fixed_pressure[0] = 1.0

    free = fluid & ~reservoir
    n_p = int(free.sum())
    p_number = np.full(fluid.shape, -1, np.int64)
    p_number[free] = np.arange(n_p)
    # u_number[k][x] is the velocity between voxels x and x + e_k
    u_number, n_u = [], 0
    for k in range(3):
        a, b = _neighbours(fluid, k)
        ra, rb = _neighbours(reservoir, k)
        is_open = a & b & ~(ra & rb)
        number = np.full(is_open.shape, -1, np.int64)
        number[is_open] = n_u + np.arange(is_open.sum())
        n_u += int(is_open.sum())
        u_number.append(number)

    diagonal, rhs = np.zeros(n_u), np.zeros(n_u)
    rows, columns = [], []                              # viscous links between velocities
    grad_rows, grad_columns, grad_values = [], [], []   # pressure gradient
    for k in range(3):
        number = u_number[k]
        where = np.argwhere(number >= 0)
        me = number[number >= 0]
        for m in range(3):
            for step in (-1, 1):
                other = where.copy()
                other[:, m] += step
                inside = (other[:, m] >= 0) & (other[:, m] < number.shape[m])
                neighbour = np.full(len(me), -1, np.int64)
                neighbour[inside] = number[tuple(other[inside].T)]
                linked = neighbour >= 0
                rows.append(me[linked])
                columns.append(neighbour[linked])
                diagonal[me[linked]] += 1
                # where there is no neighbour: no slip on walls, no stress on open or slip sides
                wall = ~linked
                if m == 0:
                    wall &= inside
                    if k != 0:
                        wall[inside] &= ~reservoir[tuple(other[inside].T)]
                elif slip_sides and m != k:
                    wall &= inside
                # a wall parallel to the velocity is only half a voxel away
                diagonal[me[wall]] += 1 if m == k else 2
        for shift, sign in ((0, -1.0), (1, 1.0)):
            voxel = where.copy()
            voxel[:, k] += shift
            voxel = tuple(voxel.T)
            p = p_number[voxel]
            known = p < 0
            grad_rows.append(me[~known])
            grad_columns.append(p[~known])
            grad_values.append(np.full((~known).sum(), sign))
            rhs[me[known]] -= sign * fixed_pressure[voxel][known]
    rows, columns = np.concatenate(rows), np.concatenate(columns)
    viscous = sp.coo_matrix((-np.ones(len(rows)), (rows, columns)), shape=(n_u, n_u))
    viscous = (viscous + sp.diags(diagonal)).tocsr()
    gradient = sp.coo_matrix((np.concatenate(grad_values),
                              (np.concatenate(grad_rows), np.concatenate(grad_columns))),
                             shape=(n_u, n_p)).tocsr()

    system = sp.bmat([[viscous, gradient], [gradient.T, None]], format='csc')
    rhs = np.concatenate([rhs, np.zeros(n_p)])
    if direct is None:
        direct = n_u + n_p < 150_000
    if direct:
        x = spla.spsolve(system, rhs)
    else:
        x = _minres(system, rhs, viscous, n_u)

    pressure = np.full(fluid.shape, np.nan)
    pressure[free] = x[n_u:]
    velocity = [np.where(number >= 0, x[np.maximum(number, 0)], 0.0) for number in u_number]
    flux = float(velocity[0][0].sum())
    K = flux * (pore.shape[0] + 1) / (pore.shape[1] * pore.shape[2])
    return dict(K=K, pressure=pressure[1:-1], velocity=velocity)


def _neighbours(image, axis):
    """The image without its last layer, and without its first layer, along `axis`."""
    return (image[tuple(slice(None, -1) if k == axis else slice(None) for k in range(3))],
            image[tuple(slice(1, None) if k == axis else slice(None) for k in range(3))])


def _minres(system, rhs, viscous, n_u):
    import pyamg
    multigrid = pyamg.smoothed_aggregation_solver(viscous, symmetry='symmetric')
    velocity_part = multigrid.aspreconditioner(cycle='V')
    preconditioner = spla.LinearOperator(
        system.shape, matvec=lambda v: np.concatenate([velocity_part @ v[:n_u], v[n_u:]]))
    x, _ = spla.minres(system, rhs, M=preconditioner, rtol=1e-9, maxiter=20000)
    return x


def fluxes_through(velocity, cells):
    """Stokes flux through each interface of a set of cells, and through the inlet and outlet."""
    faces = cells.faces
    shape = cells.labels.shape
    u = np.empty(len(faces.first))
    for k in range(3):
        mine = faces.axis == k
        z, y, x = np.unravel_index(faces.first[mine], shape)
        u[mine] = velocity[k][z + 1, y, x]
    box = []
    for layer in (0, -1):
        labels = cells.labels[layer]
        inside = labels >= 0
        box.append(np.bincount(labels[inside], velocity[0][layer][inside], cells.n))
    return faces.sum(faces.sign * u), box[0], box[1]


def voxel_fluxes(velocity, voxels):
    """The same for the voxel cells."""
    labels = np.pad(voxels.labels, [(1, 1), (0, 0), (0, 0)], constant_values=-1)
    flux = []
    for k in range(3):
        a, b = _neighbours(labels, k)
        flux.append(velocity[k][(a >= 0) & (b >= 0)])
    inflow, outflow = np.zeros(voxels.n), np.zeros(voxels.n)
    for total, layer in ((inflow, 0), (outflow, -1)):
        inside = voxels.labels[layer] >= 0
        total[voxels.labels[layer][inside]] = velocity[0][layer][inside]
    return np.concatenate(flux), inflow, outflow


def speed(velocity):
    """Speed at the centre of every voxel of the sample."""
    total = 0.0
    for k, u in enumerate(velocity):
        u = np.pad(u, [(1, 1) if m == k else (0, 0) for m in range(3)])
        low, high = _neighbours(u, k)
        total = total + (0.5 * (low + high)) ** 2
    return np.sqrt(total)[1:-1]
