"""Error against resolution on shapes with a known answer (Figure 6). ~20 min

One unit cell cut in N^3 voxels: a straight tube, three lattices of solid spheres (SC, BCC, FCC) and
a random pack of spheres. The faces of the lattices are mirror planes.

Writes resolution_diffusion.json and resolution_flow.json

    python -m experiments.resolution [diffusion] [flow]
"""
import sys

import numpy as np

import dressed_balls as db
from dressed_balls import flow as fl
from dressed_balls.images import distance_map, spanning_cluster
from dressed_balls.stokes import solve_stokes

from .common import build_cells, load, save, timed
from .error_budget import budget

TUBE_RADIUS = 0.3
CORNER, CENTRE = (0, 0, 0), (0.5, 0.5, 0.5)
LATTICES = {'SC': (0.45, [CENTRE]), 'BCC': (0.40, [CORNER, CENTRE]),
            'FCC': (0.33, [CORNER, (0.5, 0.5, 0), (0.5, 0, 0.5), (0, 0.5, 0.5)])}   # radius, centres
SHAPES = ['tube', *LATTICES, 'random']
PACK_RADIUS, PACK_SOLID = 0.1, 0.36


def random_centres():
    """Spheres dropped one by one in a slightly larger box, without overlap."""
    a, rng = PACK_RADIUS, np.random.default_rng(0)
    wanted = PACK_SOLID * (1 + 2 * a) ** 3 / (4 / 3 * np.pi * a ** 3)
    centres = []
    while len(centres) < wanted:
        new = rng.uniform(-a, 1 + a, 3)
        if all(np.sum((new - c) ** 2) >= (2 * a) ** 2 for c in centres):
            centres.append(new)
    return centres


def make_shape(name, n):
    """Pore mask with n voxels per unit length."""
    x = (np.arange(n) + 0.5) / n
    points = np.stack(np.meshgrid(x, x, x, indexing='ij'), -1)
    if name == 'tube':
        return (points[..., 1] - 0.5) ** 2 + (points[..., 2] - 0.5) ** 2 < TUBE_RADIUS ** 2
    if name == 'random':
        radius, centres = PACK_RADIUS, random_centres()
    else:
        radius, basis = LATTICES[name]
        shifts = np.stack(np.meshgrid(*[[-1, 0, 1]] * 3, indexing='ij'), -1).reshape(-1, 3)
        centres = [np.array(c) + s for c in basis for s in shifts]
    solid = np.zeros((n,) * 3, bool)
    for c in centres:
        if np.all((c > -radius - 1e-9) & (c < 1 + radius + 1e-9)):
            solid |= np.sum((points - c) ** 2, -1) < radius ** 2
    return ~solid


def smallest_radii(n):
    """r1: always one voxel, the cells shrink with the voxels. scaled: cells of constant size."""
    return {'r1': 1, 'scaled': max(1, n // 16)}


def diffusion():
    results = load('resolution_diffusion.json')
    for shape in SHAPES:
        for n in [16, 24, 32, 48, 64, 96, 128]:
            for mode, r in smallest_radii(n).items():
                name = f'{shape}_N{n}_{mode}'
                if name in results or (mode == 'scaled' and r == 1):
                    continue
                pore = make_shape(shape, n)
                results[name] = dict(tag=name, N=n, mode=mode, porosity=pore.mean(), **budget(pore, r))
                save('resolution_diffusion.json', results)
                print(name, 'error %+.2f %%' % (100 * results[name]['err']))


def permeability_with_mirrors(pore):
    """Local permeability when the sides of the box are mirror planes instead of walls."""
    half = len(pore) // 2
    larger = np.pad(pore, half, mode='symmetric')
    distance = distance_map(np.pad(larger, 1, constant_values=True))[1:-1, 1:-1, 1:-1]
    k = fl.local_permeability(larger, distance=distance)
    return k[half:-half, half:-half, half:-half]


def flow():
    results = load('resolution_flow.json')
    for shape in SHAPES:
        for n in [16, 24, 32, 48, 64]:
            name = f'{shape}_N{n}'
            if name in results:
                continue
            pore = spanning_cluster(make_shape(shape, n))
            mirrors = shape in LATTICES
            solution, seconds = timed(solve_stokes, pore, slip_sides=mirrors, direct=n < 32)
            k = permeability_with_mirrors(pore) if mirrors else fl.local_permeability(pore, open_axis=0)
            voxels = db.voxel_cells(pore)
            result = dict(N=n, porosity=pore.mean(), K_stokes=solution['K'], t_stokes=seconds,
                          K_vox_darcy=fl.solve_flow(voxels, fl.voxel_darcy_law(voxels, k, pore), pore.shape)[0])
            if shape == 'tube':
                result['K_exact'] = np.pi * TUBE_RADIUS ** 4 / 8 * n ** 2       # Poiseuille
            for mode, r in smallest_radii(n).items():
                cells = build_cells(pore, r)
                K, _ = fl.solve_flow(cells, fl.poiseuille_law(cells, k), pore.shape)
                result[mode] = dict(rmin=r, n=cells.n, K_darcy_lam1=K, lam_self=solution['K'] / K)
            results[name] = result
            save('resolution_flow.json', results)
            print(name, 'lambda = %.3f' % result['r1']['lam_self'])


if __name__ == '__main__':
    parts = sys.argv[1:] or ['diffusion', 'flow']
    if 'diffusion' in parts:
        diffusion()
    if 'flow' in parts:
        flow()
