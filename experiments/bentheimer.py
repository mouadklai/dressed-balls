"""Bentheimer sandstone scanned at 6 um ('LR') and 2 um ('HR') (Figures 18, 19 and 20).

diffusion  D_eff of 8 blocks of 450 um along 3 axes       bentheimer_diffusion.json          ~1 h 20 min
flow       permeability of 8 blocks of 300 um             bentheimer_flow.json               ~1 h 20 min
transient  through-diffusion in one block                 bentheimer_transient.json, .npz    ~1 h
whole      the whole 2 um volume, 675^3 voxels            bentheimer_whole.json, .npz        ~30 min

    python -m experiments.bentheimer [parts]
"""
import sys

import numpy as np

import dressed_balls as db
from dressed_balls import flow as fl
from dressed_balls.images import (distance_map, forget_images, sandstone_block, sandstone_image,
                                  spanning_cluster)
from dressed_balls.stokes import solve_stokes
from dressed_balls.transport import breakthrough, transport_matrix

from .common import build_cells, load, paint_on_cells, relative_l2, save, save_fields, timed
from .flow import geometric_mean, soil_factor
from .geometry import interface_quality, summary

VOXEL = {'LR': 6.0, 'HR': 2.0}      # um
DARCY = 0.9869                      # um^2
LABORATORY = 1.636                  # permeability of the whole core in darcy (Zenodo 5542624)


# ---------------------------------------------------------------- effective diffusivity

DIFFUSION_BLOCKS = [(0, 0, 0), (2, 2, 2), (0, 2, 1), (2, 0, 1), (1, 1, 0), (1, 0, 2), (0, 1, 2), (2, 1, 0)]


def block_diffusivity(pore, axis, radii, regions):
    pore = spanning_cluster(pore, axis)
    exact, seconds = timed(db.effective_diffusivity, db.voxel_cells(pore), pore.shape, axis)
    result = dict(n_vox=pore.sum(), deff_voxel=exact, t_voxel=seconds)
    for r in radii:
        cells, build_time = timed(build_cells, pore, r)
        deff, seconds = timed(db.effective_diffusivity, cells, pore.shape, axis)
        in_ball = db.fill_balls(pore.shape, cells.balls()) & pore
        result[f'r{r}'] = dict(n=cells.n, deff=deff, err=deff / exact - 1, t_build=build_time, t_solve=seconds,
                               in_balls=in_ball[pore].mean(), sin=summary(interface_quality(cells))['sin_mean_w'])
    if regions:
        cells = db.skeleton_regions(pore)
        deff = db.effective_diffusivity(cells, pore.shape, axis)
        result['regions'] = dict(n=cells.n, deff=deff, err=deff / exact - 1)
    return result


def diffusion():
    results = load('bentheimer_diffusion.json')
    for block in DIFFUSION_BLOCKS:
        for axis in range(3):
            name = '%d%d%d_%d' % (*block, axis)
            if name in results:
                continue
            coarse = block_diffusivity(sandstone_block('LR', block), axis, [1, 2], regions=False)
            fine = block_diffusivity(sandstone_block('HR', block), axis, [1, 2, 3, 4], regions=True)
            exact = fine['deff_voxel']
            coarse['voxel_err_truth'] = coarse['deff_voxel'] / exact - 1
            for models in (coarse, fine):
                for model in models.values():
                    if isinstance(model, dict):
                        model['err_truth'] = model['deff'] / exact - 1
            results[name] = dict(LR=coarse, HR=fine)
            save('bentheimer_diffusion.json', results)
            print(name)


# ---------------------------------------------------------------- permeability

FLOW_BLOCKS = [(0, 0, 0), (3, 3, 3), (0, 3, 1), (3, 0, 2), (1, 2, 0), (2, 1, 3), (1, 1, 1), (2, 2, 2)]
FLOW_RADII = {'LR': [1], 'HR': [1, 2, 3]}


def block_permeability(resolution, block):
    pore = spanning_cluster(sandstone_block(resolution, block, width_um=300))
    solution, seconds = timed(solve_stokes, pore)
    result = dict(n_vox=pore.sum(), porosity=pore.mean(), K_stokes=solution['K'], t_stokes=seconds,
                  K_stokes_D=solution['K'] * VOXEL[resolution] ** 2 / DARCY)
    k, distance = fl.local_permeability(pore, open_axis=0), fl.wall_distance(pore)
    for r in FLOW_RADII[resolution]:
        cells = build_cells(pore, r)
        result[f'r{r}'] = dict(
            n=cells.n, K_darcy=fl.solve_flow(cells, fl.poiseuille_law(cells, k), pore.shape)[0],
            K_throat=fl.solve_flow(cells, fl.throat_law(cells, distance), pore.shape)[0])
    return result


def flow():
    results = load('bentheimer_flow.json') or dict(lam_soil=soil_factor(), blocks={})
    blocks = results['blocks']
    for block in FLOW_BLOCKS:
        name = '%d%d%d' % block
        if name not in blocks:
            blocks[name] = {resolution: block_permeability(resolution, block) for resolution in VOXEL}
            save('bentheimer_flow.json', results)
            print(name)
    # errors with lambda from the soil, from the other blocks, and without lambda
    for resolution, radii in FLOW_RADII.items():
        for r in radii:
            ratio = {name: b[resolution]['K_stokes'] / b[resolution][f'r{r}']['K_darcy'] for name, b in blocks.items()}
            for name, own in ratio.items():
                others = geometric_mean([x for other, x in ratio.items() if other != name])
                model = blocks[name][resolution][f'r{r}']
                model.update(lam_self=own, lam_loo=others, err_soil=results['lam_soil'] / own - 1,
                             err_loo=others / own - 1, err_lam1=1 / own - 1,
                             err_throat=model['K_throat'] / blocks[name][resolution]['K_stokes'] - 1)
    save('bentheimer_flow.json', results)


# ---------------------------------------------------------------- transient diffusion

TIMES = [1500, 6000, 24000, 96000]                              # in (2 um)^2 / D
SCHEDULE = [(10.0, 6000), (100.0, 30000), (500.0, 400000)]      # (time step, until)


def three_times_finer(image):
    return image.repeat(3, 0).repeat(3, 1).repeat(3, 2)


def transient():
    results = load('bentheimer_transient.json')
    if results:
        return
    pore = {resolution: spanning_cluster(sandstone_block(resolution, (0, 0, 0))) for resolution in VOXEL}
    models = {'HR_voxel': db.voxel_cells, 'HR_r1': build_cells, 'HR_r2': lambda p: build_cells(p, 2),
              'HR_r3': lambda p: build_cells(p, 3), 'LR_voxel': db.voxel_cells, 'LR_r1': build_cells}
    common = pore['HR'] & three_times_finer(pore['LR'])
    results = dict(times=TIMES, n_vox_HR=pore['HR'].sum(), n_vox_LR=pore['LR'].sum(),
                   coverage=common.sum() / pore['HR'].sum(), models={}, err={})
    # slices at the same height: voxel 112 of the fine image is in voxel 37 of the coarse one
    pictures = dict(maskH=pore['HR'][:, 112], maskL=pore['LR'][:, 37])
    for name, build in models.items():
        resolution = name[:2]
        cells = build(pore[resolution])
        curves, found = db.through_diffusion(cells, SCHEDULE, 500.0, TIMES,
                                             time_scale=(VOXEL[resolution] / VOXEL['HR']) ** 2)
        results['models'][name] = dict(curves, n=cells.n)
        print(name, cells.n, 'cells, %.0f s' % curves['wall'])
        fields = {t: paint_on_cells(cells, c) for t, c in found.items()}
        for t, field in fields.items():
            pictures[f'{name}_{t}'] = field[:, 112 if resolution == 'HR' else 37]
        if name == 'HR_voxel':
            reference = fields
            continue
        where = pore['HR'] if resolution == 'HR' else common
        results['err'][name] = {}
        for t, field in fields.items():
            field = field if resolution == 'HR' else three_times_finer(field)
            results['err'][name][str(t)] = relative_l2(field, reference[t], where & np.isfinite(field))
    save_fields('bentheimer_transient_fields.npz', **pictures)
    save('bentheimer_transient.json', results)


# ---------------------------------------------------------------- the whole sample

def permeability(cells, pore, factor, lean=False):
    """Permeability with the Poiseuille law times lambda, with the law and the pressures."""
    law = fl.scale(fl.poiseuille_law(cells, fl.local_permeability(pore, open_axis=0, lean=lean)), factor)
    return (*fl.solve_flow(cells, law, pore.shape), law)


def whole_coarse(factor):
    pore = spanning_cluster(sandstone_image('LR'))
    cells, build_time = timed(build_cells, pore)
    K, _, _ = permeability(cells, pore, factor)
    return dict(n_vox=pore.sum(), n_cells=cells.n, t_build=build_time,
                deff_voxel=db.effective_diffusivity(db.voxel_cells(pore), pore.shape),
                deff_dressed=db.effective_diffusivity(cells, pore.shape),
                K_dressed=K, K_dressed_D=K * VOXEL['LR'] ** 2 / DARCY)


def whole_fine(factor, peclet=10):
    """66 million pore voxels: lean=True keeps the memory below 16 GB."""
    import psutil
    pore = spanning_cluster(sandstone_image('HR'))
    forget_images()
    balls, cover_time = timed(db.cover_with_balls, pore, min_radius=2.0, lean=True)
    cells, dress_time = timed(db.dressed_cells, pore, balls, lean=True)
    memory = psutil.Process().memory_info()
    result = dict(n_vox=pore.sum(), n_cells=cells.n, rmin=2, t_cover=cover_time, t_dress=dress_time,
                  rss_build=getattr(memory, 'peak_wset', memory.rss) / 1024 ** 3)
    result['deff_dressed'] = [db.effective_diffusivity(cells, pore.shape, axis) for axis in range(3)]
    K, pressure, law = permeability(cells, pore, factor, lean=True)
    result.update(K=K, K_D=K * VOXEL['HR'] ** 2 / DARCY, K_lab_D=LABORATORY)

    flux, inflow, outflow = fl.interface_fluxes(cells, law, pressure)
    velocity = np.maximum(inflow, 0).sum() / (pore.shape[1] * pore.shape[2] * pore.mean())
    pore_size = 2 * float(distance_map(pore)[pore].mean())
    matrix = transport_matrix(cells, flux, inflow, outflow, velocity * pore_size / peclet)
    x, curve, fields, timing = breakthrough(cells.volume, matrix, inflow, outflow, pore_volumes=2.0, steps=400,
                                            snapshots=(0.5, 1.0))
    result.update(pv=x, btc=curve, Pe=peclet, t_factor_tr=timing['t_factor'], t_steps_tr=timing['t_steps'])
    thinned = (slice(None, None, 3),) * 3
    save_fields('bentheimer_whole_fields.npz', mask_ds=pore[thinned],
                **{f'c_{injected}_3d': paint_on_cells(cells, c)[thinned].astype(np.float16)
                   for injected, c in fields.items()})
    return result


def whole():
    results = load('bentheimer_whole.json')
    factor = soil_factor()
    for name, study in (('LR', whole_coarse), ('HR', whole_fine)):
        if name not in results:
            results[name] = study(factor)
            save('bentheimer_whole.json', results)


PARTS = dict(diffusion=diffusion, flow=flow, transient=transient, whole=whole)

if __name__ == '__main__':
    for part in sys.argv[1:] or PARTS:
        PARTS[part]()
