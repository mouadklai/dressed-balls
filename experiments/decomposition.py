"""Two days of microbial decomposition in crop S (Figures 13 and 14). ~1 h 30 min

Writes decomposition.json and one decomposition_<model>.npz per model.

    python -m experiments.decomposition [models]
"""
import sys
from functools import partial

import numpy as np

import dressed_balls as db
from dressed_balls.images import hotspots, paint, soil_crop, spanning_cluster
from dressed_balls.lattice_boltzmann import LatticeBoltzmann
from dressed_balls.microbes import Decomposition

from .common import build_cells, load, save, save_fields, timed

SNAPSHOTS = [0.01, 0.1, 0.5, 2.0]       # days


def graph_factor(pore):
    """Diffusion factor that gives the ball graph the same mean D_eff as the voxels."""
    graph, ratios = ball_graph(pore), []
    for axis in range(3):
        cluster = spanning_cluster(pore, axis)
        if cluster.any():
            ratios.append(db.effective_diffusivity(db.voxel_cells(cluster), pore.shape, axis)
                          / db.effective_diffusivity(graph, pore.shape, axis))
    return float(np.mean(ratios))


def ball_graph(pore):
    balls = build_cells(pore).balls()
    graph = db.ball_graph(balls, pore.shape)
    graph.labels = db.assign_voxels(pore, balls)
    return graph


MODELS = {'dressed_chol': build_cells, 'VGA_chol': db.voxel_cells, 'LBM': LatticeBoltzmann,
          'graph': ball_graph, 'graph_cal': ball_graph, 'regions': db.skeleton_regions}


def run(model, pore, positions, bacteria):
    cells, build_time = timed(MODELS[model], pore)
    factor = graph_factor(pore) if model == 'graph_cal' else 1.0
    simulation = Decomposition(cells, positions, bacteria, diffusion_factor=factor)
    curves, fields = simulation.run(days=2.0, snapshots=SNAPSHOTS)
    z = int(np.bincount(positions[:, 0]).argmax())      # slice with the most hot-spots
    result = dict(curves, build=build_time, n=cells.n, D_scale=factor, spots_used=simulation.spots_used, zslice=z)
    draw = partial(paint, cells.labels)
    pictures = {f'dom_{day}': draw(dom)[z] for day, (dom, _) in fields.items()}
    if model in ('LBM', 'dressed_chol'):
        pictures['dom3d_0.1'] = draw(fields[0.1][0]).astype(np.float16)
    if model == 'LBM':
        pictures.update(mask=pore, hotspots=positions)
    save_fields(f'decomposition_{model}.npz', zslice=z, **pictures)
    return result


def main(models):
    pore, spots = soil_crop('S'), hotspots('S')
    results = load('decomposition.json')
    for model in models:
        if model not in results:
            results[model] = run(model, pore, *spots)
            save('decomposition.json', results)
            print(model, results[model]['n'], 'unknowns, %.0f s' % results[model]['wall'])


if __name__ == '__main__':
    main(sys.argv[1:] or MODELS)
