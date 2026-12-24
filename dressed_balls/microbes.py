"""Microbial decomposition of dissolved organic matter (DOM).

Two models. `Decomposition` follows Klai et al. (2025): bacterial hot-spots read from a file,
real units (days, micrograms, 24 um voxels). `co2_in_water` is a simpler, dimensionless
model used after drainage.
"""
import time

import numpy as np
import scipy.sparse as sp
from scipy import ndimage as ndi

from . import kernels
from .lattice_boltzmann import LatticeBoltzmann
from .solvers import cholesky, symmetric_solver

VOXEL_VOLUME = 24.0 ** 3                # um^3
DOM_DIFFUSION = 100950.0                # voxel^2 per day
CELL_MASS = 5.41e-8                     # ug per bacterial cell
DOM_PER_VOXEL = 289.5 / 23_056_832      # ug: total DOM / pore voxels of the whole soil image
RATES = dict(respiration=0.2, mortality=0.5, recycled=0.55, v_fom=0.3, v_som=0.0, v_dom=9.6,
             k_dom=1e-9)                # per day, except the fraction and k_dom (ug per um^3)


class Decomposition:
    """Five carbon pools on a set of cells: biomass, DOM, SOM, FOM and CO2 (ug in each cell).

    Every time step does the microbial reactions first, then the diffusion of DOM.
    """

    def __init__(self, cells, positions, bacteria, diffusion_factor=1.0, rates=RATES):
        """`cells` can be any Cells with labels, or a LatticeBoltzmann model."""
        self.cells, self.rates = cells, rates
        self.volume = np.asarray(cells.volume, float)
        self.diffusion = DOM_DIFFUSION * diffusion_factor
        self.pore_voxels = np.bincount(cells.labels[cells.labels >= 0],
                                       minlength=cells.n).astype(float)
        self.mass = np.zeros((5, cells.n))
        total_voxels, total_volume = self.pore_voxels.sum(), self.volume.sum()
        if abs(total_voxels / total_volume - 1) < 1e-3:
            self.mass[1] = DOM_PER_VOXEL * self.pore_voxels
        else:       # ball graph: the volumes of the balls do not add up to the pore volume
            self.mass[1] = DOM_PER_VOXEL * total_voxels * self.volume / total_volume
        cell = cells.labels[tuple(positions.T)]
        self.spots_used, self.spots_lost = int((cell >= 0).sum()), int((cell < 0).sum())
        np.add.at(self.mass[0], cell[cell >= 0], bacteria[cell >= 0] * CELL_MASS)

    def react(self, dt, substeps):
        r = self.rates
        kernels.bio_step(self.mass, self.volume * VOXEL_VOLUME, dt, r['respiration'],
                         r['mortality'], r['recycled'], r['v_fom'], r['v_som'], r['v_dom'],
                         r['k_dom'], substeps)

    def run(self, days=2.0, dt_seconds=30.0, substeps=70, record_every=0.05, snapshots=()):
        """Returns (curves, {day: (DOM, biomass) per cell}); curves['tot'] has one row per record."""
        lattice = isinstance(self.cells, LatticeBoltzmann)
        dt = dt_seconds / 86400
        if lattice:
            model = self.cells
            lattice_dt = model.diffusion / self.diffusion
            per_step = max(1, round(dt / lattice_dt))
            model.set_concentration(self.mass[1] / VOXEL_VOLUME)
            tick = lattice_dt
        else:
            solve = cholesky(sp.diags(self.volume) + self.diffusion * dt * self.cells.laplacian())
            per_step, tick = 1, dt
        n_ticks, record = round(days / tick), max(1, round(record_every / tick))
        wanted = {round(day / tick): day for day in snapshots}
        curves = dict(t=[0.0], tot=[self.mass.sum(1).tolist()])
        fields = {0.0: self._fields()}
        start = time.time()
        for k in range(1, n_ticks + 1):
            if lattice:
                if (k - 1) % per_step == 0:
                    before = model.concentration()
                    self.mass[1] = before * VOXEL_VOLUME
                    self.react(lattice_dt * per_step, substeps)
                    model.add(self.mass[1] / VOXEL_VOLUME - before)
                model.advance(1)
                if k % record == 0 or k in wanted or k == n_ticks:
                    self.mass[1] = model.concentration() * VOXEL_VOLUME
            else:
                self.react(dt, substeps)
                self.mass[1] = np.maximum(solve(self.mass[1]), 0) * self.volume
            if k % record == 0 or (k == n_ticks and not lattice):
                curves['t'].append(k * tick)
                curves['tot'].append(self.mass.sum(1).tolist())
            if k in wanted:
                fields[wanted[k]] = self._fields()
        curves['wall'] = time.time() - start
        return curves, fields

    def _fields(self):
        return self.mass[1] / self.volume, self.mass[0] / np.maximum(self.pore_voxels, 1)


# ---------------------------------------------------------------- simpler model, after drainage

def random_organic_matter(pore, spots, seed=1):
    """Fresh organic matter in 5 % of the pore space and `spots` small colonies of microbes."""
    rng = np.random.default_rng(seed)
    voxels = np.argwhere(pore)
    biomass = np.zeros(pore.shape)
    for centre in voxels[rng.choice(len(voxels), spots, replace=False)]:
        biomass[tuple(slice(max(x - 4, 0), x + 5) for x in centre)] = 0.1
    noise = ndi.gaussian_filter(rng.standard_normal(pore.shape), 6)
    fresh = (noise > np.quantile(noise[pore], 0.95)) & pore
    return biomass * pore, fresh.astype(float)


def co2_in_water(cells, biomass, fresh, dt=5.0, steps=200, substeps=5):
    """CO2 produced in the water-filled `cells`; biomass and fresh matter are voxel images."""
    inside = cells.labels >= 0

    def mean(image):
        return np.bincount(cells.labels[inside], image[inside], cells.n) / cells.volume

    microbes, fom = mean(biomass), mean(fresh)
    dom, som, co2 = np.zeros((3, cells.n))
    solve = symmetric_solver((sp.diags(cells.volume) + dt * cells.laplacian()).tocsr(), 1e-9)
    h = dt / substeps
    for _ in range(steps):
        dom = solve(cells.volume * dom)
        for _ in range(substeps):
            uptake = np.minimum(0.02 * dom / (0.05 + dom) * microbes, dom / h)
            from_fom, from_som = 0.001 * fom, 0.0002 * som
            dead, respired = 0.002 * microbes, 0.004 * microbes
            dom = dom + h * (from_som + from_fom - uptake)
            microbes = microbes + h * (uptake - dead - respired)
            som = som + h * (dead - from_som)
            fom = fom - h * from_fom
            co2 = co2 + h * respired
    return float((co2 * cells.volume).sum())
