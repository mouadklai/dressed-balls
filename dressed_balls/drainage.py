"""Slow invasion of a water-filled sample by air, from the low face of axis 0.

The capillary pressure rises in steps; at each step air can pass where the pore radius is at
least R. Every function returns the air saturation and, except for the ball graph, the air mask
at each R. Water is trapped once it is no longer connected to the outlet.
"""
import numpy as np
import scipy.sparse as sp
from scipy import ndimage as ndi
from scipy.sparse.csgraph import connected_components

from .cells import dressed_cells
from .flow import throat_radii
from .images import touching


def drainage_radii(thickness, pore, steps=24):
    """Decreasing entry radii, from the widest pore to one voxel."""
    return np.unique(np.round(np.geomspace(thickness[pore].max(), 1.0, steps), 2))[::-1]


def drain_voxels(pore, distance, radii, trapping=True):
    """Pore morphology on the voxels: the reference."""
    air = np.zeros(pore.shape, bool)
    saturation, states = [], []
    for R in radii:
        if trapping:
            water, _ = ndi.label(pore & ~air)
            allowed = air | np.isin(water, touching(water, 0, -1))
        else:
            allowed = pore
        centres, _ = ndi.label((distance >= R) & allowed)
        reached = np.isin(centres, touching(centres, 0, 0))
        if reached.any():
            new = (ndi.distance_transform_edt(~reached) <= R) & allowed
            air = air | new if trapping else new
        saturation.append(air.sum() / pore.sum())
        states.append(air)
    return np.array(saturation), states


class CellDrainage:
    """Entry radii of the dressed cells and of their interfaces."""

    def __init__(self, cells, distance):
        self.cells = cells
        self.throat, box = throat_radii(cells, distance)
        self.inlet, self.inlet_throat = cells.box['lo0'][0], box['lo0']
        inside = cells.labels >= 0
        self.inscribed = np.zeros(cells.n)
        np.maximum.at(self.inscribed, cells.labels[inside], distance[inside])

    def invaded(self, R, allowed):
        """Allowed cells that air reaches from the inlet at entry radius R."""
        passable = (self.inscribed >= R) & allowed
        return _reached(self.cells.n, self.cells.edges, self.throat >= R, passable,
                        self.inlet[self.inlet_throat >= R])

    def with_neighbours(self, invaded, allowed):
        """Invaded cells and their allowed neighbours, where the menisci bulge in."""
        i, j = self.cells.edges.T
        beside = np.zeros(self.cells.n, bool)
        touched = invaded[i] | invaded[j]
        beside[i[touched]] = beside[j[touched]] = True
        return invaded | (beside & allowed)

    def to_voxels(self, flags):
        image = np.zeros(self.cells.labels.shape, bool)
        inside = self.cells.labels >= 0
        image[inside] = flags[self.cells.labels[inside]]
        return image


def _clusters(n, edges):
    links = sp.coo_matrix((np.ones(len(edges)), (edges[:, 0], edges[:, 1])), shape=(n, n))
    return connected_components(links, directed=False)[1]


def _reached(n, edges, open_edge, passable, sources):
    """Passable cells connected to one of the sources through open edges."""
    i, j = edges.T
    cluster = _clusters(n, edges[open_edge & passable[i] & passable[j]])
    sources = sources[passable[sources]]
    return np.isin(cluster, np.unique(cluster[sources])) & passable


def drain_cells(cells, distance, thickness, radii, pore):
    """Invasion decided on the cells, water and trapping followed on the voxels.

    In an invaded cell, or next to one, a voxel turns to air if its local thickness is at least R,
    its water can still escape, and it is connected to the inlet.
    """
    rule = CellDrainage(cells, distance)
    labels = np.where(cells.labels >= 0, cells.labels, cells.n)
    air = np.zeros(pore.shape, bool)
    invaded = np.zeros(cells.n, bool)
    saturation, states = [], []
    for R in radii:
        water, _ = ndi.label(pore & ~air)
        escapes = np.isin(water, touching(water, 0, -1))
        movable = escapes | air
        allowed = invaded | (np.bincount(labels[movable], minlength=cells.n + 1)[:-1] > 0)
        invaded = invaded | rule.invaded(R, allowed)
        open_voxels = rule.to_voxels(rule.with_neighbours(invaded, allowed))
        new, _ = ndi.label(open_voxels & (thickness >= R) & movable)
        air = air | np.isin(new, touching(new, 0, 0))
        saturation.append(air.sum() / pore.sum())
        states.append(air)
    return np.array(saturation), states


def drain_cells_only(cells, distance, thickness, radii, trapping=True):
    """Everything decided on the cells: an invaded cell blocks the water completely."""
    rule = CellDrainage(cells, distance)
    edges, outlet = cells.edges, cells.box['hi0'][0]
    everywhere = np.ones(cells.n, bool)
    invaded = np.zeros(cells.n, bool)
    air = np.zeros(cells.labels.shape, bool)
    saturation, states = [], []
    for R in radii:
        if trapping:
            escapes = _reached(cells.n, edges, np.ones(len(edges), bool), ~invaded, outlet)
            allowed = invaded | escapes
            invaded = invaded | rule.invaded(R, allowed)
        else:
            allowed = everywhere
            invaded = rule.invaded(R, allowed)
        wide = thickness >= R
        new = rule.to_voxels(rule.with_neighbours(invaded, allowed) & allowed) & wide
        air = air | new if trapping else new
        saturation.append(air.sum() / cells.volume.sum())
        states.append(air)
    return np.array(saturation), states


def drain_ball_graph(graph, radii, pore_volume):
    """Invasion of whole balls through the links of a ball graph, without trapping."""
    link = graph.radius[graph.edges].min(1)
    inlet = graph.box['lo0'][0]
    saturation = []
    for R in radii:
        invaded = _reached(graph.n, graph.edges, link >= R, graph.radius >= R, inlet)
        saturation.append(graph.volume[invaded].sum() / pore_volume)
    return np.array(saturation)


def water_cells(cells, water):
    """The dressed cells restricted to the voxels that still hold water."""
    return dressed_cells(water, cells.balls(), labels=np.where(water, cells.labels, -1))
