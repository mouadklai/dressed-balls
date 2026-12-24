"""Diffusion in the soil crops (Figures 7 and 8).

through    through-diffusion on crop C with six models      through_diffusion.json, .npz   ~10 min
crops      effective diffusivity, all crops and axes        effective_diffusivity.json     ~15 min
cap        smaller and smaller balls on crop C              radius_cap.json                 ~3 min
upsampling the same crops with voxels cut in eight          upsampling.json                 ~3 min

    python -m experiments.diffusion [parts]
"""
import sys
import time
from dataclasses import replace

import numpy as np

import dressed_balls as db
from dressed_balls.images import CROPS, paint, soil_crop, spanning_cluster
from dressed_balls.lattice_boltzmann import LatticeBoltzmann
from dressed_balls.lattice_boltzmann import effective_diffusivity as lattice_diffusivity

from .common import (average_on_cells, build_cells, exists, load, paint_on_cells, relative_l2, save, save_fields,
                     timed)
from .geometry import centre_in_own_cell, interface_quality, summary

TIMES = [500, 2000, 8000, 32000]
SCHEDULE = [(10.0, 2000), (50.0, 12000), (250.0, 160000)]       # (time step, until)
RECORD = 250.0


def balls_in_cluster(pore, balls, cluster):
    """Balls that own at least one voxel of a connected part of the pore space."""
    owner = db.assign_voxels(pore, balls)[cluster]
    return balls[np.unique(owner[owner >= 0])]


def scale_diffusion(cells, factor):
    return replace(cells, trans=cells.trans * factor,
                   boundary={name: (touched, t * factor) for name, (touched, t) in cells.boundary.items()})


# ---------------------------------------------------------------- through-diffusion on crop C

def lattice_through_diffusion(pore):
    """The same experiment with the lattice Boltzmann model."""
    model = LatticeBoltzmann(pore, open_ends=True)
    outlet = model.labels[-1][pore[-1]]
    steps_per_time = 1 / model.diffusion
    parts = 10                      # the outlet flux is integrated on 10 intervals per record
    curves, fields = dict(t=[0.0], Q=[0.0], M=[0.0]), {}
    flux, total, t = 0.0, 0.0, 0.0
    start = time.time()
    while t < SCHEDULE[-1][1]:
        for _ in range(parts):
            before = flux
            model.advance(int(RECORD * steps_per_time) // parts)
            flux = model.flux_through(outlet)
            total += RECORD / parts * steps_per_time * 0.5 * (before + flux)
        t += RECORD
        c = model.concentration()
        for key, value in (('t', t), ('Q', total), ('M', c.sum())):
            curves[key].append(float(value))
        if t in TIMES:
            fields[int(t)] = c
    curves['wall'] = time.time() - start
    return curves, {t: paint(model.labels, c) for t, c in fields.items()}


def through():
    if exists('through_diffusion.json'):
        return
    whole = soil_crop('C')
    pore = spanning_cluster(whole)
    balls = balls_in_cluster(whole, db.cover_with_balls(whole), pore)
    models = {'voxel': db.voxel_cells(pore)}
    models['dressed'], build_time = timed(db.dressed_cells, pore, balls)
    balls = models['dressed'].balls()
    graph = db.ball_graph(balls, pore.shape)
    graph.labels = np.where(db.fill_balls(pore.shape, balls), db.assign_voxels(pore, balls), -1)
    models['graph'] = graph
    models['regions'] = db.skeleton_regions(pore)
    deff = {name: db.effective_diffusivity(cells, pore.shape) for name, cells in models.items()}
    factor = deff['voxel'] / deff['graph']
    models['graph_cal'] = scale_diffusion(graph, factor)
    deff['graph_cal'] = deff['voxel']

    curves, fields = {}, {}
    for name, cells in models.items():
        curves[name], found = db.through_diffusion(cells, SCHEDULE, RECORD, TIMES)
        fields[name] = {t: paint_on_cells(cells, c) for t, c in found.items()}
        print(name, cells.n, 'cells, %.1f s' % curves[name]['wall'])
    curves['LBM'], fields['LBM'] = lattice_through_diffusion(pore)

    errors = {name: field_errors(fields[name], fields['voxel'], models.get(name), pore)
              for name in fields if name != 'voxel'}
    save('through_diffusion.json', dict(
        n_vox=pore.sum(), n={name: cells.n for name, cells in models.items()}, deff=deff, f_cal=factor,
        t_build_dressed=build_time, times=TIMES, models=curves, err=errors,
        profiles={name: {t: layer_means(f) for t, f in found.items()} for name, found in fields.items()}))
    middle = pore.shape[1] // 2
    save_fields('through_diffusion_fields.npz', mask=pore,
                **{f'{name}_{t}_slice': fields[name][t][:, middle] for name in fields for t in TIMES},
                **{f'{name}_8000_3d': fields[name][8000].astype(np.float16) for name in ('voxel', 'dressed')})


def field_errors(fields, reference, cells, pore):
    """L2 differences with the voxel fields, before and after averaging these on the cells."""
    errors = {}
    for t, field in fields.items():
        where = np.isfinite(field) & pore
        errors[f'L2_vox_{t}'] = relative_l2(field, reference[t], where)
        if cells is not None:
            mean = average_on_cells(cells.labels, np.nan_to_num(reference[t]), cells.n)
            errors[f'L2_cell_{t}'] = relative_l2(field, paint_on_cells(cells, mean), where)
    return errors


def layer_means(field):
    known = np.isfinite(field)
    return np.where(known, field, 0).sum((1, 2)) / np.maximum(known.sum((1, 2)), 1)


# ---------------------------------------------------------------- effective diffusivity

def crops():
    results = load('effective_diffusivity.json')
    for crop in 'ADCEFGHSL':
        if crop in results:
            continue
        pore = soil_crop(crop)
        start = time.time()
        balls = db.dressed_cells(pore, db.cover_with_balls(pore)).balls()
        result = dict(origin=CROPS[crop][:3], N=CROPS[crop][3], porosity=pore.mean(), t_cover=time.time() - start,
                      axes={})
        for axis in range(3):
            cluster = spanning_cluster(pore, axis)
            if cluster.any():
                result['axes'][str(axis)] = compare_on_axis(pore, balls, cluster, axis, lattice=crop == 'A')
                print(crop, axis, result['axes'][str(axis)])
        results[crop] = result
        save('effective_diffusivity.json', results)


def compare_on_axis(pore, balls, cluster, axis, lattice):
    balls = balls_in_cluster(pore, balls, cluster)
    models = dict(VGA=db.voxel_cells(cluster), dressed=db.dressed_cells(cluster, balls),
                  graph=db.ball_graph(balls, pore.shape), regions_raw=db.skeleton_regions(cluster, factor=1.0))
    result = {}
    for name, cells in models.items():
        result[name], result['t_' + name] = timed(db.effective_diffusivity, cells, pore.shape, axis)
        result['n_' + name] = cells.n
    if lattice:
        (result['LBM'], result['steps_LBM']), result['t_LBM'] = timed(
            lattice_diffusivity, np.ascontiguousarray(np.moveaxis(cluster, axis, 0)))
    return result


# ---------------------------------------------------------------- refining the cells or the image

def cap():
    results = load('radius_cap.json')
    pore = spanning_cluster(soil_crop('C'))
    if 'voxel' not in results:
        deff, seconds = timed(db.effective_diffusivity, db.voxel_cells(pore), pore.shape)
        results['voxel'] = dict(deff=deff, n=pore.sum(), t_solve=seconds)
    for largest in [1e9, 8, 6, 5, 4, 3, 2.5, 2, 1.5, 1.0]:
        if str(largest) in results:
            continue
        cells, build_time = timed(build_cells, pore, max_radius=largest, clip_radius=True)
        deff, seconds = timed(db.effective_diffusivity, cells, pore.shape)
        results[str(largest)] = dict(
            rmax=largest, n=cells.n, deff=deff, err=deff / results['voxel']['deff'] - 1, t_build=build_time,
            t_solve=seconds, frac_centre_outside=1 - centre_in_own_cell(cells).mean())
        save('radius_cap.json', results)


def upsampling():
    results = load('upsampling.json')
    for crop in 'AGD':
        for factor in (1, 2):
            if f'{crop}{factor}' in results:
                continue
            pore = spanning_cluster(soil_crop(crop)).repeat(factor, 0).repeat(factor, 1).repeat(factor, 2)
            cells = build_cells(pore)
            in_ball = db.fill_balls(pore.shape, cells.balls()) & pore
            exact = db.effective_diffusivity(db.voxel_cells(pore), pore.shape)
            result = dict(crop=crop, s=factor, n_vox=pore.sum(), n_cells=cells.n, deff_voxel=exact,
                          faces=summary(interface_quality(cells, in_ball)))
            for name, model in (('dressed', cells), ('graph', db.ball_graph(cells.balls(), pore.shape)),
                                ('regions', db.skeleton_regions(pore))):
                result['deff_' + name] = db.effective_diffusivity(model, pore.shape)
                result['err_' + name] = result['deff_' + name] / exact - 1
            results[f'{crop}{factor}'] = result
            save('upsampling.json', results)


PARTS = dict(through=through, crops=crops, cap=cap, upsampling=upsampling)

if __name__ == '__main__':
    for part in sys.argv[1:] or PARTS:
        PARTS[part]()
