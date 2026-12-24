"""Stokes flow and permeability of seven soil crops along axis 0 (Figure 9). ~10 min

Reference: Stokes equations on the voxels. On the dressed cells, four laws for the flux between
two cells: throat, chareyre (hydraulic radius), darcy (local Poiseuille permeability) and calib
(darcy times a factor lambda learned on the six other crops).

Writes flow.json, flow_speed_errors.json, flow_local_accuracy.json, flow_fields.npz
"""
import numpy as np

import dressed_balls as db
from dressed_balls import flow as fl
from dressed_balls import stokes
from dressed_balls.images import paint, soil_crop

from .common import average_on_cells, exists, load, need, save, save_fields, timed

CROPS = ['A', 'D', 'C', 'E', 'F', 'G', 'H']
LAWS = ['throat', 'chareyre', 'darcy', 'calib']


def geometric_mean(values):
    return float(np.exp(np.mean(np.log(values))))


class Sample:
    """A soil crop with its Stokes solution, its dressed cells and its local permeability."""

    def __init__(self, crop):
        self.crop, self.pore = crop, soil_crop(crop)
        solution, self.stokes_time = timed(stokes.solve_stokes, self.pore)
        self.K, self.velocity = solution['K'], solution['velocity']
        balls = db.cover_with_balls(self.pore)
        self.cells, self.build_time = timed(db.dressed_cells, self.pore, balls)
        self.permeability = fl.local_permeability(self.pore, open_axis=0)
        distance = fl.wall_distance(self.pore)
        self.laws = dict(throat=fl.throat_law(self.cells, distance),
                         chareyre=fl.hydraulic_radius_law(self.cells, distance),
                         darcy=fl.poiseuille_law(self.cells, self.permeability))
        self.darcy_K = fl.solve_flow(self.cells, self.laws['darcy'], self.pore.shape)[0]

    def learn_factor(self, others):
        """Lambda is the geometric mean of K_Stokes / K_Darcy over the other samples."""
        self.factor = geometric_mean([s.K / s.darcy_K for s in others])
        self.laws['calib'] = fl.scale(self.laws['darcy'], self.factor)


def compare(sample, network):
    pore, cells = sample.pore, sample.cells
    exact = stokes.fluxes_through(sample.velocity, cells)[0]
    result = dict(sample=sample.crop, n_vox=pore.sum(), n_cells=cells.n, porosity=pore.mean(), K_stokes=sample.K,
                  t_stokes=sample.stokes_time, t_build=sample.build_time, lam=sample.factor,
                  lam_self=sample.K / sample.darcy_K)
    permeability, solutions = {}, {}
    for law in LAWS:
        (permeability[law], pressure), result[f't_{law}'] = timed(
            fl.solve_flow, cells, sample.laws[law], pore.shape)
        flux = fl.interface_fluxes(cells, sample.laws[law], pressure)[0]
        result[f'faceflux_err_{law}'] = np.linalg.norm(flux - exact) / np.linalg.norm(exact)
        solutions[law] = flux

    voxels = db.voxel_cells(pore)
    permeability['voxel_darcy'] = fl.solve_flow(
        voxels, fl.voxel_darcy_law(voxels, sample.permeability, pore), pore.shape)[0]
    graph = db.ball_graph(cells.balls(), pore.shape)
    (permeability['graph_HP'], _), result['t_graph_HP'] = timed(
        fl.solve_flow, graph, fl.tube_law(graph), pore.shape)
    if 'K' in network.get(sample.crop + '0', {}):
        permeability['PNM'], result['t_PNM'] = network[sample.crop + '0']['K'], network[sample.crop + '0']['t']
    for name, K in permeability.items():
        result[f'K_{name}'], result[f'err_{name}'] = K, K / sample.K - 1
    return result, exact, solutions


def speeds(sample, flux):
    """Speed in the voxels: the same in the whole cell, or shared out like the local permeability."""
    cells, k = sample.cells, sample.permeability
    per_cell = paint(cells.labels, fl.cell_speed(cells, flux))
    mean_k = paint(cells.labels, average_on_cells(cells.labels, k, cells.n))
    return per_cell, per_cell * k / np.maximum(mean_k, 1e-30)


def study_fields(sample, exact, fluxes):
    """Local accuracy on crop C, and the fields shown in Figure 9."""
    reference = stokes.speed(sample.velocity)
    flowing = sample.pore & (reference > 1e-3 * reference.max())
    fields = {}
    for law in LAWS:
        fields[f'speed_{law}'], fields[f'speedsub_{law}'] = speeds(sample, fluxes[law])
    save('flow_speed_errors.json', {name: speed_error(field, reference, flowing) for name, field in fields.items()})
    local = {law: flux_error(fluxes[law], exact) for law in ('calib', 'throat')}
    for name in ('speed_calib', 'speedsub_calib', 'speedsub_throat'):
        local[name] = fastest_voxels(fields[name], reference, flowing)
    save('flow_local_accuracy.json', local)
    save_fields('flow_fields.npz', mask=sample.pore, speed_stokes=reference.astype(np.float32),
                F_stokes=exact.astype(np.float32),
                **{f'F_{law}': fluxes[law].astype(np.float32) for law in ('throat', 'calib')},
                **{name: fields[name].astype(np.float32)
                   for name in ('speed_calib', 'speedsub_calib', 'speedsub_throat')})


def speed_error(speed, reference, flowing):
    known = flowing & np.isfinite(speed)
    a, b = speed[known], reference[known]
    return dict(pearson=np.corrcoef(a, b)[0, 1], rel_L1=np.abs(a - b).sum() / b.sum())


def flux_error(flux, exact):
    used = np.abs(exact) > 0
    flux, exact = flux[used], exact[used]
    share = np.abs(exact) / np.abs(exact).sum()
    largest = np.argsort(-share)
    half = largest[:np.searchsorted(np.cumsum(share[largest]), 0.5) + 1]   # they carry half of the flux
    relative = np.abs(flux - exact) / np.abs(exact)
    return dict(rel_L2=np.linalg.norm(flux - exact) / np.linalg.norm(exact), n_faces=len(exact),
                frac_faces_half_flux=len(half) / len(exact),
                rel_L2_half_flux_faces=np.linalg.norm((flux - exact)[half]) / np.linalg.norm(exact[half]),
                median_rel_err=np.median(relative), fluxweighted_mean_rel=(relative * share).sum(),
                flux_in_reversed_faces=share[np.sign(flux) != np.sign(exact)].sum())


def fastest_voxels(speed, reference, flowing):
    """Overlap of the 10 % fastest voxels with those of the Stokes solution."""
    known = flowing & np.isfinite(speed)
    fast = known & (speed >= np.quantile(speed[known], 0.9))
    exact = flowing & (reference >= np.quantile(reference[flowing], 0.9))
    both, error = exact & known, np.abs(speed - reference)
    return dict(IoU_top10=(fast & exact).sum() / (fast | exact).sum(),
                relL1=error[known].sum() / reference[known].sum(),
                relL1_on_top10_stokes_voxels=error[both].sum() / reference[both].sum())


def main():
    if exists('flow.json'):
        return
    network = load('pore_network.json')     # optional
    samples = []
    for crop in CROPS:
        samples.append(Sample(crop))
        print(crop, 'K = %.4g voxel^2' % samples[-1].K)
    results = []
    for sample in samples:
        sample.learn_factor([s for s in samples if s is not sample])
        result, exact, fluxes = compare(sample, network)
        results.append(result)
        if sample.crop == 'C':
            study_fields(sample, exact, fluxes)
    save('flow.json', results)


def factor_for(crop):
    """Lambda learned without this crop, read from flow.json."""
    return next(r['lam'] for r in need('flow.json', 'flow') if r['sample'] == crop)


def soil_factor():
    """Lambda of the whole soil: geometric mean over the seven crops."""
    return geometric_mean([r['lam_self'] for r in need('flow.json', 'flow')])


if __name__ == '__main__':
    main()
