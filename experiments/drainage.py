"""Air invading water-filled soil crops, then microbes living in the water left behind (Figure 12).

Reference: pore morphology on the voxels, with trapped water. On the dressed cells the water is
trapped either on the voxels (S_sub, 'Bs') or on the cells (S_cell, 'Bb').

Writes drainage.json and drainage_fields.npz. ~4 min
"""
import numpy as np

import dressed_balls as db
from dressed_balls import drainage as dr
from dressed_balls import flow as fl
from dressed_balls.images import soil_crop
from dressed_balls.microbes import co2_in_water, random_organic_matter

from .common import load, save, save_fields, timed

SATURATIONS = (0.9, 0.7, 0.5, 0.3)


class Sample:
    """Cells of a crop and the distances that decide where air can enter."""

    def __init__(self, crop):
        self.pore = soil_crop(crop)
        self.distance = fl.wall_distance(self.pore, open_axis=0)
        self.thickness = fl.local_thickness(self.pore, self.distance)
        self.cells = db.dressed_cells(self.pore, db.cover_with_balls(self.pore))
        self.radii = dr.drainage_radii(self.thickness, self.pore)

    def drain(self):
        """Air saturations and air masks: V = voxels, Bs = trapping on voxels, Bb = on cells."""
        pore, cells, radii = self.pore, self.cells, self.radii
        runs = dict(V=timed(dr.drain_voxels, pore, self.distance, radii),
                    Bs=timed(dr.drain_cells, cells, self.distance, self.thickness, radii, pore),
                    Bb=timed(dr.drain_cells_only, cells, self.distance, self.thickness, radii))
        air = {name: run[0][0] for name, run in runs.items()}
        states = {name: run[0][1] for name, run in runs.items()}
        numbers = dict(n_vox=pore.sum(), n_cells=cells.n, radii=radii, S_vox=air['V'], S_sub=air['Bs'],
                       S_cell=air['Bb'], t_vox=runs['V'][1], t_subcell=runs['Bs'][1], t_cell=runs['Bb'][1],
                       mae_sub=np.abs(air['V'] - air['Bs']).mean(), mae_cell=np.abs(air['V'] - air['Bb']).mean(),
                       Swr_vox=1 - air['V'][-1], Swr_sub=1 - air['Bs'][-1], Swr_cell=1 - air['Bb'][-1])
        return numbers, air, states


def closest(values, target):
    return int(np.argmin(np.abs(values - target)))


def overlap(a, b):
    return (a & b).sum() / max((a | b).sum(), 1)


# ---------------------------------------------------------------- crop C: curves and pictures

def crop_c():
    sample = Sample('C')
    pore, cells, radii = sample.pore, sample.cells, sample.radii
    result, air, states = sample.drain()
    # the same without trapping, where the ball graph can be compared too
    (voxels, _), result['t_vox_notrap'] = timed(dr.drain_voxels, pore, sample.distance, radii, trapping=False)
    (balls, _), result['t_cell_notrap'] = timed(dr.drain_cells_only, cells, sample.distance, sample.thickness,
                                                radii, trapping=False)
    graph = db.ball_graph(cells.balls(), pore.shape)
    network, result['t_graph'] = timed(dr.drain_ball_graph, graph, radii, pore.sum())
    result.update(S_vox_notrap=voxels, S_cell_notrap=balls, S_graph=network,
                  mae_cell_notrap=np.abs(voxels - balls).mean(), mae_graph_notrap=np.abs(voxels - network).mean())
    pictures = {}
    for target in SATURATIONS:
        reference = closest(1 - air['V'], target)
        row = {}
        for name in ('V', 'Bb', 'Bs'):
            k = closest(air[name], air['V'][reference])     # state with the same amount of water
            pictures[f'{name}_{target}'] = states[name][k]
            row.update({f'k{name}': k, f'Sw_{name}': 1 - air[name][k], f'R_{name}': radii[k]})
        for name in ('Bb', 'Bs'):
            row[f'iou_{name}'] = overlap(pictures[f'V_{target}'], pictures[f'{name}_{target}'])
        result[f'snap_{target}'] = row
    save_fields('drainage_fields.npz', mask=pore, radii=radii, seq_V=step_of_invasion(states['V']),
                seq_Bs=step_of_invasion(states['Bs']), **{f'{name}_0.5': pictures[f'{name}_0.5'] for name in air})
    return result


def step_of_invasion(states):
    """Number of the first step at which each voxel holds air, -1 if it never does."""
    invaded = np.array(states)
    return np.where(invaded.any(0), invaded.argmax(0), -1).astype(np.int16)


# ---------------------------------------------------------------- crops A, D, G: CO2 in the remaining water

def two_steps(crop):
    sample = Sample(crop)
    result, air, states = sample.drain()
    biomass, fresh = random_organic_matter(sample.pore, spots=40)
    result['curve'] = {}
    for name in ('V', 'Bs', 'Bb'):
        points = []
        for k in range(0, len(sample.radii), 2):
            water = sample.pore & ~states[name][k]
            cells = db.voxel_cells(water) if name == 'V' else dr.water_cells(sample.cells, water)
            points.append((1 - air[name][k], co2_in_water(cells, biomass * water, fresh * water)))
        result['curve'][name] = points
    for name in ('Bs', 'Bb'):
        result[f'curve_err_{name}'] = compare_curves(result['curve'][name], result['curve']['V'])
    print(crop, {name: round(result[f'curve_err_{name}']['mae'], 3) for name in ('Bs', 'Bb')})
    return result


def compare_curves(points, reference):
    """Relative difference in CO2 at equal water saturation."""
    sw, co2 = np.array(sorted(points)).T
    sw_ref, co2_ref = np.array(sorted(reference)).T
    common = np.linspace(max(sw[0], sw_ref[0]), min(sw[-1], sw_ref[-1]), 20)
    exact = np.interp(common, sw_ref, co2_ref)
    error = np.interp(common, sw, co2) / exact - 1
    return dict(Sw=common, err=error, mae=np.abs(error).mean())


def main():
    results = load('drainage.json')
    for crop in 'CADG':
        if crop not in results:
            results[crop] = crop_c() if crop == 'C' else two_steps(crop)
            save('drainage.json', results)


if __name__ == '__main__':
    main()
