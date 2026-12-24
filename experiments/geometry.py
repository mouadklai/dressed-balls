"""Covering and dressing of the soil crops: iterations, cell sizes, quality of the interfaces.

Writes geometry.json, crop_C_covering.npz and crop_C_cells.npz (Figures 2, 3 and 4). ~20 s
"""
import numpy as np

import dressed_balls as db
from dressed_balls.images import CROPS, soil_crop

from .common import SOIL_CROPS, load, save, save_fields, timed


def interface_quality(cells, in_ball=None):
    """Counted area, vector area and misalignment with the line of centres, per interface."""
    faces = cells.faces
    vector = faces.vector_area()
    size = np.linalg.norm(vector, axis=1)
    across = np.linalg.norm(np.cross(vector, cells.normal), axis=1)
    quality = dict(count=faces.count, size=size, projection=(vector * cells.normal).sum(1),
                   sin=across / np.maximum(size, 1e-12))
    if in_ball is not None:         # share of voxel faces between two voxels inside balls
        a, b = faces.sides(in_ball)
        quality['radical'] = faces.sum((a & b).astype(float)) / faces.count
    return quality


def summary(quality, chosen=slice(None)):
    """Means over the interfaces, weighted by their number of voxel faces."""
    count, size = quality['count'][chosen], quality['size'][chosen]
    projection, sin = quality['projection'][chosen], quality['sin'][chosen]
    return dict(n_faces=len(sin), sin_mean_w=np.average(sin, weights=count),
                frac_sin_gt_0_5=count[sin > 0.5].sum() / count.sum(),
                frac_proj_neg=count[projection <= 0].sum() / count.sum(),
                staircase_factor=count.sum() / size.sum(), proj_over_S=projection.sum() / size.sum())


def centre_in_own_cell(cells):
    nearest = np.clip(np.round(cells.centres).astype(int), 0, np.array(cells.labels.shape) - 1)
    return cells.labels[tuple(nearest.T)] == np.arange(cells.n)


def iteration_of_first_cover(pore, balls, history):
    """Iteration that covered each voxel, 0 if none did."""
    image = np.zeros(pore.shape, np.uint8)
    last = 0
    for record in history:
        new = balls[last:last + record['n_new']]
        image[db.fill_balls(pore.shape, new) & pore & (image == 0)] = record['it']
        last += record['n_new']
    return image


def study(crop):
    pore, history = soil_crop(crop), []
    balls, cover_time = timed(db.cover_with_balls, pore, history=history)
    cells, dress_time = timed(db.dressed_cells, pore, balls)
    in_ball = db.fill_balls(pore.shape, cells.balls()) & pore
    quality = interface_quality(cells, in_ball)
    radical = quality['radical'] >= 0.999
    own = centre_in_own_cell(cells)
    regions, region_time = timed(db.skeleton_regions, pore)
    region_quality = interface_quality(regions)
    result = dict(
        crop=crop, origin=CROPS[crop][:3], N=CROPS[crop][3], n_vox=pore.sum(), porosity=pore.mean(),
        t_cover=cover_time, t_dress=dress_time, t_regions=region_time,
        n_balls=len(balls), n_cells=cells.n, n_edges=len(cells.edges), n_regions=regions.n,
        frac_vox_in_balls=in_ball.sum() / pore.sum(),
        r_quantiles=np.quantile(cells.radius, [0, .1, .5, .9, 1]),
        frac_centre_outside=1 - own.mean(),
        frac_vol_centre_outside=cells.volume[~own].sum() / cells.volume.sum(),
        faces_per_cell_mean=2 * len(cells.edges) / cells.n, V_mean=cells.volume.mean(),
        faces_all=summary(quality), faces_radical=summary(quality, radical), faces_gap=summary(quality, ~radical),
        area_share_radical=quality['count'][radical].sum() / quality['count'].sum(),
        regions_faces=summary(region_quality),
        regions_frac_centre_outside=1 - centre_in_own_cell(regions).mean())
    if crop == 'C':
        result['iterations'] = history
        save_fields('crop_C_covering.npz', it_img=iteration_of_first_cover(pore, balls, history), balls=balls,
                    pore=pore)
        save_fields('crop_C_cells.npz', labels=cells.labels.astype(np.int32), balls=cells.balls(),
                    centers=cells.centres, edges=cells.edges, inball=in_ball, V=cells.volume,
                    sin=quality['sin'], count=quality['count'], radical=quality['radical'],
                    fedges=cells.edges, rsin=region_quality['sin'], rcount=region_quality['count'])
    return result


def main():
    results = load('geometry.json')
    for crop in SOIL_CROPS:
        if crop not in results:
            results[crop] = study(crop)
            save('geometry.json', results)
            print(crop, results[crop]['n_vox'], 'voxels,', results[crop]['n_cells'], 'cells')


if __name__ == '__main__':
    main()
