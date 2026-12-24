# cython: boundscheck=False, wraparound=False, cdivision=True, language_level=3
"""Compiled loops: ball covering, lattice Boltzmann diffusion and microbial kinetics."""
import numpy as np
from cython.parallel import prange
from libc.math cimport floor, ceil

ctypedef long long i64


cdef inline double square(double v) noexcept nogil:
    return v * v


# ---------------------------------------------------------------- ball covering

def select_disjoint(const double[:, ::1] balls, double min_gap):
    """Greedy choice of balls (z, y, x, r) that must be sorted by decreasing radius.

    A ball is kept if |c - c_k| >= r + r_k - min_gap for every ball k kept before it.
    The kept balls are stored in a coarse grid, so only the 27 cells around a ball are searched.
    """
    cdef Py_ssize_t n = balls.shape[0], i
    if n == 0:
        return np.zeros(0, dtype=np.int64)
    cdef double size = 2.0 * balls[0, 3] + 1e-9
    low_np = np.min(balls, axis=0)
    high_np = np.max(balls, axis=0)
    cdef double[::1] low = low_np, high = high_np
    cdef i64 nz = <i64>((high[0] - low[0]) / size) + 1
    cdef i64 ny = <i64>((high[1] - low[1]) / size) + 1
    cdef i64 nx = <i64>((high[2] - low[2]) / size) + 1
    # linked list of the kept balls of each grid cell
    cdef i64[::1] head = np.full(nz * ny * nx, -1, dtype=np.int64)
    cdef i64[::1] following = np.full(n, -1, dtype=np.int64)
    kept_np = np.zeros(n, dtype=np.int64)
    cdef i64[::1] kept = kept_np
    cdef i64 gz, gy, gx, a, b, c, cell, j, n_kept = 0
    cdef double dz, dy, dx, reach
    cdef bint free
    for i in range(n):
        gz = <i64>((balls[i, 0] - low[0]) / size)
        gy = <i64>((balls[i, 1] - low[1]) / size)
        gx = <i64>((balls[i, 2] - low[2]) / size)
        free = True
        for a in range(max(gz - 1, 0), min(gz + 2, nz)):
            for b in range(max(gy - 1, 0), min(gy + 2, ny)):
                for c in range(max(gx - 1, 0), min(gx + 2, nx)):
                    j = head[(a * ny + b) * nx + c]
                    while free and j >= 0:
                        dz = balls[i, 0] - balls[j, 0]
                        dy = balls[i, 1] - balls[j, 1]
                        dx = balls[i, 2] - balls[j, 2]
                        reach = balls[i, 3] + balls[j, 3] - min_gap
                        if reach > 0 and dz * dz + dy * dy + dx * dx < reach * reach:
                            free = False
                        j = following[j]
                    if not free: break
                if not free: break
            if not free: break
        if free:
            cell = (gz * ny + gy) * nx + gx
            following[i] = head[cell]
            head[cell] = i
            kept[n_kept] = i
            n_kept += 1
    return kept_np[:n_kept].copy()


def fill_balls(unsigned char[:, :, ::1] image, const double[:, ::1] balls):
    """Set to 1 every voxel of `image` that lies in at least one ball."""
    cdef i64 Z = image.shape[0], Y = image.shape[1], X = image.shape[2], z, y, x
    cdef Py_ssize_t k
    cdef double cz, cy, cx, r
    for k in range(balls.shape[0]):
        cz = balls[k, 0]; cy = balls[k, 1]; cx = balls[k, 2]; r = balls[k, 3]
        for z in range(max(<i64>floor(cz - r), 0), min(<i64>ceil(cz + r) + 1, Z)):
            for y in range(max(<i64>floor(cy - r), 0), min(<i64>ceil(cy + r) + 1, Y)):
                for x in range(max(<i64>floor(cx - r), 0), min(<i64>ceil(cx + r) + 1, X)):
                    if square(z - cz) + square(y - cy) + square(x - cx) <= r * r:
                        image[z, y, x] = 1


def power_labels(const unsigned char[:, :, ::1] pore, const double[:, ::1] balls):
    """Number of the ball with the smallest power distance |x - c|^2 - r^2, for the pore voxels
    that lie in at least one ball; -1 elsewhere."""
    cdef i64 Z = pore.shape[0], Y = pore.shape[1], X = pore.shape[2], z, y, x
    labels_np = np.full((Z, Y, X), -1, dtype=np.int32)
    cdef int[:, :, ::1] labels = labels_np
    cdef double[:, :, ::1] best = np.full((Z, Y, X), np.inf)
    cdef Py_ssize_t k
    cdef double cz, cy, cx, r, power
    for k in range(balls.shape[0]):
        cz = balls[k, 0]; cy = balls[k, 1]; cx = balls[k, 2]; r = balls[k, 3]
        for z in range(max(<i64>floor(cz - r), 0), min(<i64>ceil(cz + r) + 1, Z)):
            for y in range(max(<i64>floor(cy - r), 0), min(<i64>ceil(cy + r) + 1, Y)):
                for x in range(max(<i64>floor(cx - r), 0), min(<i64>ceil(cx + r) + 1, X)):
                    if not pore[z, y, x]:
                        continue
                    power = square(z - cz) + square(y - cy) + square(x - cx) - r * r
                    if power <= 0 and power < best[z, y, x]:
                        best[z, y, x] = power
                        labels[z, y, x] = k
    return labels_np


# ---------------------------------------------------------------- microbial kinetics

def bio_step(double[:, ::1] mass, const double[::1] volume, double dt, double respiration,
             double mortality, double recycled, double v_fom, double v_som, double v_dom,
             double k_dom, int substeps):
    """Explicit sub-steps of the five carbon pools, independently in every node.

    Rows of `mass`: 0 biomass, 1 DOM, 2 SOM, 3 FOM, 4 CO2. No pool can become negative.
    """
    cdef Py_ssize_t i, n = mass.shape[1]
    cdef int s
    cdef double h = dt / substeps, dom, uptake, resp, dead, from_fom, from_som
    for i in prange(n, nogil=True, schedule='static'):
        for s in range(substeps):
            dom = mass[1, i] / volume[i]
            uptake = min(v_dom * dom / (dom + k_dom) * mass[0, i] * h, mass[1, i])
            dead = mortality * mass[0, i] * h
            resp = respiration * mass[0, i] * h
            if resp + dead > mass[0, i]:
                dead = min(dead, mass[0, i])
                resp = mass[0, i] - dead
            from_fom = min(v_fom * mass[3, i] * h, mass[3, i])
            from_som = min(v_som * mass[2, i] * h, mass[2, i])
            mass[0, i] += uptake - dead - resp
            mass[1, i] += recycled * dead - uptake + from_fom + from_som
            mass[2, i] += (1.0 - recycled) * dead - from_som
            mass[3, i] -= from_fom
            mass[4, i] += resp


# ---------------------------------------------------------------- lattice Boltzmann (D3Q7, TRT)
# Populations: 0 at rest, then -x0, +x0, -x1, +x1, -x2, +x2. Neighbours are stored in the same
# order: neighbours[i, q - 1] is the voxel next to i in direction q, or one of these codes.
WALL, INLET, OUTLET = -1, -2, -3


def pore_neighbours(const unsigned char[:, :, ::1] pore):
    """Number the pore voxels and list their six neighbours (WALL where there is none)."""
    cdef Py_ssize_t Z = pore.shape[0], Y = pore.shape[1], X = pore.shape[2], z, y, x
    cdef i64 n = 0, p
    number_np = np.full((Z, Y, X), -1, dtype=np.int64)
    cdef i64[:, :, ::1] number = number_np
    for z in range(Z):
        for y in range(Y):
            for x in range(X):
                if pore[z, y, x]:
                    number[z, y, x] = n
                    n += 1
    neighbours_np = np.full((n, 6), -1, dtype=np.int64)
    cdef i64[:, ::1] nb = neighbours_np
    for z in range(Z):
        for y in range(Y):
            for x in range(X):
                p = number[z, y, x]
                if p < 0:
                    continue
                if z > 0: nb[p, 0] = number[z - 1, y, x]
                if z < Z - 1: nb[p, 1] = number[z + 1, y, x]
                if y > 0: nb[p, 2] = number[z, y - 1, x]
                if y < Y - 1: nb[p, 3] = number[z, y + 1, x]
                if x > 0: nb[p, 4] = number[z, y, x - 1]
                if x < X - 1: nb[p, 5] = number[z, y, x + 1]
    return number_np, neighbours_np


def lbm_steps(double[:, ::1] f, double[:, ::1] f_new, const i64[:, ::1] neighbours,
              double w0, double tau_odd, double tau_even, int steps):
    """Collision and streaming, repeated `steps` times.

    Half-way bounce-back on walls, anti-bounce-back with c = 1 at the inlet and c = 0 at the
    outlet. Returns True if the result ended up in `f_new`.
    """
    cdef Py_ssize_t n = f.shape[0], i
    cdef int q, s, opposite
    cdef i64 source
    cdef double w = (1.0 - w0) / 6.0, total, even, odd
    cdef double rate_odd = 1.0 / tau_odd, rate_even = 1.0 / tau_even
    cdef double[:, ::1] a = f, b = f_new, swap
    for s in range(steps):
        for i in prange(n, nogil=True, schedule='static'):
            total = 0.0
            for q in range(7):
                total = total + a[i, q]
            a[i, 0] = a[i, 0] - rate_even * (a[i, 0] - w0 * total)
            for q in range(1, 7, 2):
                even = 0.5 * (a[i, q] + a[i, q + 1])
                odd = 0.5 * (a[i, q] - a[i, q + 1])
                even = even - rate_even * (even - w * total)
                odd = odd - rate_odd * odd
                a[i, q] = even + odd
                a[i, q + 1] = even - odd
        for i in prange(n, nogil=True, schedule='static'):
            b[i, 0] = a[i, 0]
            for q in range(1, 7):
                opposite = q + 1 if q % 2 == 1 else q - 1
                source = neighbours[i, opposite - 1]
                if source >= 0:
                    b[i, q] = a[source, q]
                elif source == -1:
                    b[i, q] = a[i, opposite]
                elif source == -2:
                    b[i, q] = -a[i, opposite] + 2.0 * w
                else:
                    b[i, q] = -a[i, opposite]
        swap = a; a = b; b = swap
    return steps % 2 == 1
