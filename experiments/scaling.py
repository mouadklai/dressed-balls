"""Wall time from 64^3 voxels to the whole 512^3 image, with the same solver on cells and voxels.

Writes scaling.json (Figure 2f). ~1 h, up to 30 GB of memory for the largest voxel model.
Every size runs in a fresh process:  python -m experiments.scaling [size]
"""
import json
import subprocess
import sys

import dressed_balls as db
from dressed_balls.images import forget_images, soil_centre
from dressed_balls.diffusion import inlet_flux

from .common import exists, save, timed

SIZES = [64, 96, 128, 192, 256, 384, 512]
LARGEST_VOXEL_MODEL = 384


def steady_flux(cells):
    return inlet_flux(cells, db.solve_steady(cells, {'lo0': 1.0, 'hi0': 0.0}))


def measure(size):
    pore = soil_centre(size)
    forget_images()
    result = dict(N=size, n_vox=int(pore.sum()))
    balls, result['t_cover'] = timed(db.cover_with_balls, pore)
    cells, result['t_cells'] = timed(db.dressed_cells, pore, balls)
    result.update(n_balls=cells.n, n_faces=len(cells.edges))
    result['Q_balls'], result['t_solve_balls'] = timed(steady_flux, cells)
    del balls, cells
    if size <= LARGEST_VOXEL_MODEL:
        voxels, result['t_vox_setup'] = timed(db.voxel_cells, pore)
        result['Q_vox'], result['t_solve_vox'] = timed(steady_flux, voxels)
    return result


def main():
    if exists('scaling.json'):
        return
    results = []
    for size in SIZES:
        run = subprocess.run([sys.executable, '-m', 'experiments.scaling', str(size)], stdout=subprocess.PIPE,
                             text=True, check=True)
        results.append(json.loads(run.stdout.splitlines()[-1]))
        print(results[-1])
    save('scaling.json', results)


if __name__ == '__main__':
    if len(sys.argv) > 1:
        print(json.dumps(measure(int(sys.argv[1]))))
    else:
        main()
