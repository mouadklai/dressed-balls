"""A tracer injected in four soil crops at Peclet numbers 1, 10 and 100 (Figures 10 and 11). ~8 min

voxel     Stokes flow on the voxels (reference)
balls_S   dressed cells, with the Stokes fluxes summed over their interfaces
balls_D   dressed cells, with their own flow (local Poiseuille law times lambda)
balls_T   dressed cells, with the flow of the throat law

Writes transport.json and transport_fields.npz
"""
import numpy as np

import dressed_balls as db
from dressed_balls import flow as fl
from dressed_balls import stokes
from dressed_balls.images import soil_crop
from dressed_balls.transport import breakthrough, transport_matrix

from .common import load, paint_on_cells, save, save_fields
from .flow import factor_for

SNAPSHOTS = (0.25, 0.5, 1.0)        # pore volumes injected


def flows(pore, crop):
    """For each model: the cells, the fluxes through the interfaces, the inflow and the outflow."""
    velocity = stokes.solve_stokes(pore)['velocity']
    voxels = db.voxel_cells(pore)
    cells = db.dressed_cells(pore, db.cover_with_balls(pore))
    models = {'voxel': (voxels, *stokes.voxel_fluxes(velocity, voxels)),
              'balls_S': (cells, *stokes.fluxes_through(velocity, cells))}
    laws = {'balls_D': fl.scale(fl.poiseuille_law(cells, fl.local_permeability(pore, open_axis=0)),
                                factor_for(crop)),
            'balls_T': fl.throat_law(cells, fl.wall_distance(pore))}
    for name, law in laws.items():
        _, pressure = fl.solve_flow(cells, law, pore.shape)
        models[name] = (cells, *fl.interface_fluxes(cells, law, pressure))
    return models


def curve_statistics(x, curve, reference):
    """Distance to the reference curve, time of half concentration, mean and variance."""
    middle, arriving = 0.5 * (x[1:] + x[:-1]), np.diff(curve)
    total = max(arriving.sum(), 1e-12)
    mean = (middle * arriving).sum() / total
    return dict(L1=np.abs(curve - reference).mean(), t50=np.interp(0.5, curve, x) if curve.max() > 0.5 else None,
                mean=mean, var=((middle - mean) ** 2 * arriving).sum() / total)


def study(crop, keep_fields=False):
    pore = soil_crop(crop)
    models = flows(pore, crop)
    pore_size = 2 * fl.wall_distance(pore, open_axis=0)[pore].mean()
    inflow = models['voxel'][2]
    velocity = inflow.sum() / (pore.shape[1] * pore.shape[2] * pore.mean())
    result = dict(sample=crop, l=pore_size, u_pore=velocity, curves={})
    pictures = {}
    for peclet in (1, 10, 100):
        diffusion = velocity * pore_size / peclet
        curves, timing = {}, {}
        for name, (cells, flux, inflow, outflow) in models.items():
            matrix = transport_matrix(cells, flux, inflow, outflow, diffusion)
            x, curves[name], fields, timing[name] = breakthrough(cells.volume, matrix, inflow, outflow,
                                                                 snapshots=SNAPSHOTS if keep_fields else ())
            for injected, c in fields.items():
                field = paint_on_cells(cells, c)
                pictures[f'{name}_Pe{peclet}_pv{injected}_slice'] = field[:, pore.shape[1] // 2]
                if injected == 0.5 and peclet > 1 and name in ('voxel', 'balls_D'):
                    pictures[f'{name}_Pe{peclet}_pv0.5_3d'] = field.astype(np.float16)
        result['curves'][str(peclet)] = dict(pv=x, timing=timing, **curves)
        for name, curve in curves.items():
            for key, value in curve_statistics(x, curve, curves['voxel']).items():
                result['curves'][str(peclet)][f'{key}_{name}'] = value
        print(crop, 'Pe', peclet, {name: round(result['curves'][str(peclet)][f'L1_{name}'], 4) for name in models})
    if keep_fields:
        save_fields('transport_fields.npz', mask=pore, **pictures)
    return result


def main():
    results = load('transport.json')
    for crop in 'CAGE':
        if crop not in results:
            results[crop] = study(crop, keep_fields=crop == 'C')
            save('transport.json', results)


if __name__ == '__main__':
    main()
