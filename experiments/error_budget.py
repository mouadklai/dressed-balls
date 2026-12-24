"""Where does the error on the effective diffusivity come from? (Figure 5, Appendix C.2) ~9 min

The voxel solution is read at the ball centres (u*). Through each interface, the voxel flux Phi
differs from the two-point flux T (u*_i - u*_j) by a defect. The balance on the cells is linear, so
the error on D_eff is exactly the sum of what each defect causes. The defects are grouped

- by class of interface: radical (between voxels inside balls only), gap (no such voxel), mixed,
  corrected (the lower bound on the area is active), and the inlet and outlet of the box;
- by mechanism, with G the mean gradient on the interface, S its vector area, A the area used and
  n the direction of the centres:
      Phi + G.S                    the gradient varies over the interface
      A G.n - G.S                  the interface is not orthogonal to the line of centres
      -A G.n - T (u*_i - u*_j)     two-point difference

A contribution is how much D_eff would rise if that part were exact. Writes error_budget.json
"""
from dataclasses import replace

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components

import dressed_balls as db
from dressed_balls import kernels
from dressed_balls.diffusion import cross_section, dirichlet_terms
from dressed_balls.images import sandstone_block, soil_crop, spanning_cluster
from dressed_balls.solvers import cholesky

from .common import load, save

CLASSES = ['radical', 'mixed', 'gap', 'corrected']


class SteadyProblem:
    """Steady diffusion on the cells between c = 1 (inlet) and c = 0 (outlet) along axis 0."""

    def __init__(self, cells, shape):
        self.cells = cells
        self.to_deff = shape[0] / cross_section(shape, 0)
        diagonal, self.rhs = dirichlet_terms(cells, {'lo0': 1.0, 'hi0': 0.0})
        laplacian = cells.laplacian()
        _, cluster = connected_components(laplacian, directed=False)
        self.active = np.flatnonzero(np.isin(cluster, np.unique(cluster[diagonal > 0])))
        matrix = (laplacian + sp.diags(diagonal)).tocsr()[self.active][:, self.active]
        self._solve = cholesky(matrix)

    def solve(self, rhs):
        u = np.zeros(self.cells.n)
        u[self.active] = self._solve(rhs[self.active])
        return u

    def deff(self):
        u = self.solve(self.rhs)
        inlet, trans = self.cells.boundary['lo0']
        connected = np.isin(inlet, self.active)
        return float((trans * (1 - u[inlet]))[connected].sum() * self.to_deff)

    def effect(self, defect, through_inlet=0.0):
        """Change of D_eff caused by the flux defects leaving each cell."""
        change = -self.solve(defect)
        inlet, trans = self.cells.boundary['lo0']
        return float((-(trans * change[inlet]).sum() - through_inlet) * self.to_deff)


def leaving(cells, defect):
    """Sum of interface defects around each cell, counted positive when leaving."""
    i, j = cells.edges.T
    return np.bincount(i, defect, cells.n) - np.bincount(j, defect, cells.n)


def voxel_solution(pore):
    voxels = db.voxel_cells(pore)
    u = db.solve_steady(voxels, {'lo0': 1.0, 'hi0': 0.0})
    image = np.full(pore.shape, np.nan)
    image[pore] = u
    inlet, trans = voxels.boundary['lo0']
    return image, float(np.sum(trans * (1 - u[inlet])) * pore.shape[0] / cross_section(pore.shape, 0))


def voxel_gradient(u):
    """Central differences in the pores, one-sided next to the solid."""
    gradient = []
    for axis in range(3):
        step = np.diff(u, axis=axis)
        edge = np.full_like(np.take(u, [0], axis=axis), np.nan)
        after, before = np.concatenate([step, edge], axis), np.concatenate([edge, step], axis)
        centred = 0.5 * (after + before)
        choice = np.where(np.isfinite(centred), centred, np.where(np.isfinite(after), after, before))
        gradient.append(np.nan_to_num(choice))
    return gradient


def mean_gradient(cells, u):
    """Mean voxel gradient on every interface; the part normal to a voxel face is exact."""
    faces = cells.faces
    a, b = faces.sides(u)
    normal_part = np.nan_to_num(b - a)
    means = []
    for axis, component in enumerate(voxel_gradient(u)):
        g1, g2 = faces.sides(component)
        on_face = np.where(faces.axis == axis, normal_part, 0.5 * (g1 + g2))
        means.append(faces.sum(on_face) / faces.count)
    return np.column_stack(means)


def box_defect(cells, name, u, u_star, value):
    """The same defect at the inlet or the outlet, for each cell."""
    side = 0 if name == 'lo0' else -1
    labels, near = cells.labels[side], u[side]
    known = (labels >= 0) & np.isfinite(near)
    voxel_flux = np.bincount(labels[known], 2 * (near[known] - value), cells.n)
    touched, trans = cells.boundary[name]
    defect = np.zeros(cells.n)
    defect[touched] = voxel_flux[touched] - trans * (u_star[touched] - value)
    return np.nan_to_num(defect)


def interface_classes(cells, pore, vector):
    """Index in CLASSES for each interface."""
    faces = cells.faces
    in_ball = kernels.power_labels(np.ascontiguousarray(pore, np.uint8), cells.balls()) >= 0
    a, b = faces.sides(in_ball)
    radical = faces.sum((a & b).astype(float))
    kind = np.where(radical == faces.count, 0, np.where(radical == 0, 2, 1))
    kind[(vector * cells.normal).sum(1) < faces.count / 3] = 3
    return kind


def disconnected_pieces(labels):
    """Number of extra pieces: 0 when every cell is in one piece."""
    voxels = db.voxel_cells(labels >= 0)
    owner = labels[labels >= 0]
    i, j = voxels.edges[owner[voxels.edges[:, 0]] == owner[voxels.edges[:, 1]]].T
    links = sp.coo_matrix((np.ones(len(i)), (i, j)), shape=(voxels.n,) * 2)
    return connected_components(links, directed=False)[0] - (labels.max() + 1)


def budget(pore, min_radius=1):
    """Error of the dressed balls on D_eff along axis 0, split by class and by mechanism."""
    pore = spanning_cluster(pore)
    cells = db.dressed_cells(pore, db.cover_with_balls(pore, min_radius=float(min_radius)))
    faces, vector = cells.faces, cells.faces.vector_area()
    problem = SteadyProblem(cells, pore.shape)
    deff = problem.deff()
    u, exact = voxel_solution(pore)
    u_star = u[tuple(cells.centres.astype(int).T)]

    # flux defects of the interfaces
    i, j = cells.edges.T
    known = np.isfinite(u_star[i]) & np.isfinite(u_star[j])
    a, b = faces.sides(u)
    voxel_flux = faces.sum(faces.sign * np.nan_to_num(a - b))
    two_point = cells.trans * (u_star[i] - u_star[j])
    defect = np.where(known, voxel_flux - two_point, 0)

    kind = interface_classes(cells, pore, vector)
    by_class = {name: problem.effect(leaving(cells, np.where(kind == k, defect, 0)))
                for k, name in enumerate(CLASSES)}
    inlet = box_defect(cells, 'lo0', u, u_star, 1.0)
    by_class['inlet box'] = problem.effect(inlet, through_inlet=inlet.sum())
    by_class['outlet box'] = problem.effect(box_defect(cells, 'hi0', u, u_star, 0.0))

    gradient = mean_gradient(cells, u)
    through_staircase = (gradient * vector).sum(1)
    along_centres = cells.area * (gradient * cells.normal).sum(1)
    mechanisms = {'sub-face gradient variation': voxel_flux + through_staircase,
                  'misalignment (Prop. 3)': along_centres - through_staircase,
                  'two-point difference': -along_centres - two_point}
    by_mechanism = {name: problem.effect(leaving(cells, np.where(known, part, 0)))
                    for name, part in mechanisms.items()}

    # other choices for the area of an interface
    size, projected = np.linalg.norm(vector, axis=1), (vector * cells.normal).sum(1)
    rules = {'implemented max(S.n, |Sigma|/3)': cells.area, 'no correction (S.n > 0)': np.maximum(projected, 1e-9),
             '|S|': size, '|Sigma| counted': faces.count}
    rules = {name: SteadyProblem(replace(cells, trans=area / np.maximum(cells.distance, 0.5)), pore.shape).deff()
             for name, area in rules.items()}

    sin = np.linalg.norm(np.cross(vector, cells.normal), axis=1) / np.maximum(size, 1e-12)
    statistics = {}
    for k, name in enumerate(CLASSES):
        mine, flux = kind == k, np.abs(voxel_flux)
        statistics[name] = dict(
            n=mine.sum(), area_share=faces.count[mine].sum() / faces.count.sum(),
            flux_share=flux[mine].sum() / flux.sum(),
            sin_area_weighted=(sin * faces.count)[mine].sum() / max(faces.count[mine].sum(), 1),
            rel_defect=np.abs(defect[mine]).sum() / max(flux[mine].sum(), 1e-30))
    in_balls = db.fill_balls(pore.shape, cells.balls()) & pore
    return dict(
        rmin=min_radius, n_vox=pore.sum(), n_cells=cells.n, n_faces=len(cells.edges),
        gap_voxel_fraction=1 - in_balls.sum() / pore.sum(), D_vox=exact, D_dressed=deff, err=deff / exact - 1,
        contrib_rel={name: value / exact for name, value in by_class.items()},
        mech_rel={name: value / exact for name, value in by_mechanism.items()},
        budget_residual_rel=(exact - deff - sum(by_class.values())) / exact, classes=statistics,
        D_rules_rel={name: value / exact - 1 for name, value in rules.items()},
        cells_disconnected=disconnected_pieces(cells.labels))


def samples():
    """(name, pore mask, smallest radii)"""
    for crop in 'CADG':
        yield f'soil_{crop}', soil_crop(crop), [1]
    yield 'benth_LR_000', sandstone_block('LR', (0, 0, 0)), [1]
    yield 'benth_HR_000', sandstone_block('HR', (0, 0, 0)), [1, 2, 3]
    yield 'benth_HR_111', sandstone_block('HR', (1, 1, 1)), [1, 2, 3]


def main():
    results = load('error_budget.json')
    for name, pore, radii in samples():
        for r in radii:
            if f'{name}_r{r}' in results:
                continue
            results[f'{name}_r{r}'] = dict(tag=name, **budget(pore, r))
            save('error_budget.json', results)
            print(name, 'r_min', r, 'error %+.2f %%' % (100 * results[f'{name}_r{r}']['err']))


if __name__ == '__main__':
    main()
