"""Lattice Boltzmann model of diffusion on the pore voxels (D3Q7, two relaxation times)."""
import numpy as np

from . import kernels


class LatticeBoltzmann:
    def __init__(self, pore, open_ends=False, diffusion=0.5, magic=0.25, w0=0.25):
        """open_ends=True keeps c = 1 on the low face of axis 0 and c = 0 on the high face."""
        self.labels, self.neighbours = kernels.pore_neighbours(
            np.ascontiguousarray(pore, dtype=np.uint8))
        if open_ends:
            self.neighbours[self.labels[0][pore[0]], 0] = kernels.INLET
            self.neighbours[self.labels[-1][pore[-1]], 1] = kernels.OUTLET
        self.n = len(self.neighbours)
        self.volume = np.ones(self.n)
        self.w0 = w0
        self.diffusion = diffusion                      # voxel^2 per lattice step
        self.tau_odd = 3 * diffusion / (1 - w0) + 0.5
        self.tau_even = magic / (self.tau_odd - 0.5) + 0.5
        self.weights = np.r_[w0, np.full(6, (1 - w0) / 6)]
        self.set_concentration(np.zeros(self.n))

    def set_concentration(self, c):
        self.f = c[:, None] * self.weights
        self._other = np.empty_like(self.f)

    def concentration(self):
        return self.f.sum(1)

    def add(self, change):
        """Add a concentration change, shared among the populations as at equilibrium."""
        self.f += change[:, None] * self.weights

    def advance(self, steps):
        if kernels.lbm_steps(self.f, self._other, self.neighbours, self.w0, self.tau_odd,
                             self.tau_even, steps):
            self.f, self._other = self._other, self.f

    def flux_through(self, nodes):
        """Diffusive flux along axis 0 through a layer of voxels, per lattice step."""
        return (1 - 0.5 / self.tau_odd) * float((self.f[nodes, 2] - self.f[nodes, 1]).sum())


def effective_diffusivity(pore, tolerance=1e-6, max_steps=300_000):
    """D_eff / D along axis 0, by running the model to its steady state."""
    model = LatticeBoltzmann(pore, open_ends=True)
    length = pore.shape[0]
    layers = [model.labels[z][pore[z]] for z in np.linspace(0, length - 1, 9).astype(int)]
    chunk = max(200, int(length ** 2 / model.diffusion / 20))
    previous, steps = None, 0
    while steps < max_steps:
        model.advance(chunk)
        steps += chunk
        fluxes = np.array([model.flux_through(nodes) for nodes in layers])
        flux = fluxes.mean()
        if (previous is not None and abs(flux - previous) < tolerance * abs(flux)
                and fluxes.std() < 1e-4 * abs(flux)):
            break
        previous = flux
    return float(flux / model.diffusion * length / (pore.shape[1] * pore.shape[2])), steps
