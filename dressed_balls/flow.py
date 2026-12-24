"""Slow single-phase flow on the cells: local permeability, conductances, permeability of the
sample. The viscosity is 1 and lengths are in voxels.

Two cells exchange the flux g_ij (p_i - p_j); a `law` says how g_ij is computed.
"""
from dataclasses import replace

import numpy as np

from .cells import BOX_FACES
from .diffusion import cross_section, inlet_flux, solve_steady
from .images import distance_map


def wall_distance(pore, open_axis=None, lean=False):
    """Distance to the solid, where the sides of the box also count as solid.

    The two box faces normal to `open_axis` are not walls: the image is mirrored through them.
    """
    if open_axis is None:
        return distance_map(np.pad(pore, 1), lean)[1:-1, 1:-1, 1:-1]
    depth = max(8, int(distance_map(pore, lean).max()) + 2)
    depth = min(depth, pore.shape[open_axis])
    mirrored = np.pad(pore, [(depth, depth) if k == open_axis else (0, 0) for k in range(3)],
                      mode='reflect')
    walled = np.pad(mirrored, [(0, 0) if k == open_axis else (1, 1) for k in range(3)])
    distance = distance_map(walled, lean)
    return distance[tuple(slice(depth, -depth) if k == open_axis else slice(1, -1)
                          for k in range(3))]


def local_thickness(pore, distance, lean=False):
    """Radius of the largest ball of pore space that contains each voxel, in steps of 0.5."""
    thickness = np.zeros(pore.shape, distance.dtype)
    for radius in np.arange(1.0, float(distance.max()) + 0.5, 0.5):
        centres = distance >= radius
        if not centres.any():
            break
        thickness[(distance_map(~centres, lean) <= radius) & pore] = radius
    thickness[pore & (thickness == 0)] = 1.0
    return thickness


def local_permeability(pore, open_axis=None, distance=None, lean=False):
    """Poiseuille profile in a tube of the local size: k = s (2h - s) / 4, with s the distance to
    the wall and h the local thickness."""
    if distance is None:
        distance = wall_distance(pore, open_axis, lean)
    size = np.maximum(local_thickness(pore, distance, lean), distance)
    s = np.clip(distance - 0.5, 0.25, None)
    k = s * (2 * size - s) / 4
    k[~pore] = 0
    return k


# ---------------------------------------------------------------- conductances

def _on_box_face(cells, name, image):
    """Labels and image values of the pore voxels that touch a box face."""
    _, axis, side = next(face for face in BOX_FACES if face[0] == name)
    labels, values = np.take(cells.labels, side, axis=axis), np.take(image, side, axis=axis)
    return labels[labels >= 0], values[labels >= 0]


def throat_radii(cells, distance):
    """Largest wall distance on every interface, and on every contact with a box face."""
    a, b = cells.faces.sides(distance)
    throat = cells.faces.max(np.minimum(a, b))
    box = {}
    for name, (touched, _, _) in cells.box.items():
        labels, values = _on_box_face(cells, name, distance)
        largest = np.zeros(cells.n)
        np.maximum.at(largest, labels, values)
        box[name] = largest[touched]
    return throat, box


def poiseuille_law(cells, permeability):
    """g = (integral of the local permeability over the interface) / distance. Used in the paper."""
    faces = cells.faces
    a, b = faces.sides(permeability)
    k = 2 * a * b / (a + b)
    along_normal = faces.sign * cells.normal[faces.pair, faces.axis]
    g = np.maximum(faces.sum(along_normal * k), faces.sum(k) / 3) / cells.distance
    box = {}
    for name, (touched, _, distance) in cells.box.items():
        labels, values = _on_box_face(cells, name, permeability)
        box[name] = (touched, np.bincount(labels, values, cells.n)[touched] / distance)
    return g, box


def throat_law(cells, distance):
    """Usual pore-network law: g = A rho^2 / (8 d), with rho the throat radius."""
    throat, box_throat = throat_radii(cells, distance)
    g = cells.area / cells.distance * np.maximum(throat, 0.5) ** 2 / 8
    box = {name: (touched, area / d * np.maximum(box_throat[name], 0.5) ** 2 / 8)
           for name, (touched, area, d) in cells.box.items()}
    return g, box


def hydraulic_radius_law(cells, distance):
    """Law of Chareyre et al. (2012): g = A R^2 / (2 d), with the hydraulic radius R estimated
    as 1.5 times the mean wall distance on the interface."""
    a, b = cells.faces.sides(distance)
    mean = cells.faces.sum(0.5 * (a + b) - 0.5) / cells.faces.count
    g = 0.5 * cells.area * (1.5 * np.maximum(mean, 0.25)) ** 2 / cells.distance
    box = {}
    for name, (touched, area, d) in cells.box.items():
        labels, values = _on_box_face(cells, name, distance)
        mean = np.bincount(labels, values - 0.5, cells.n)[touched] / area
        box[name] = (touched, 0.5 * area * (1.5 * np.maximum(mean, 0.25)) ** 2 / d)
    return g, box


def tube_law(graph):
    """Hagen-Poiseuille tubes between the balls of a ball graph."""
    g = np.pi * graph.radius[graph.edges].min(1) ** 4 / (8 * graph.distance)
    box = {name: (touched, np.pi * graph.radius[touched] ** 4 / (8 * d))
           for name, (touched, _, d) in graph.box.items()}
    return g, box


def voxel_darcy_law(voxels, permeability, pore):
    """The local permeability used directly on the voxels."""
    k = permeability[pore]
    i, j = voxels.edges.T
    box = {name: (touched, trans * k[touched]) for name, (touched, trans) in voxels.boundary.items()}
    return 2 * k[i] * k[j] / (k[i] + k[j]), box


def scale(conductances, factor):
    g, box = conductances
    return g * factor, {name: (touched, t * factor) for name, (touched, t) in box.items()}


# ---------------------------------------------------------------- solution

def solve_flow(cells, conductances, shape, axis=0):
    """Permeability of the sample and pressure in the cells, for p = 1 at the inlet, 0 at the outlet.

    The pressure drop acts over N + 1 voxels, as in the Stokes solver, which has a layer of fluid
    on both sides of the sample.
    """
    g, box = conductances
    pressure = solve_steady(replace(cells, trans=g, boundary=box),
                            {f'lo{axis}': 1.0, f'hi{axis}': 0.0})
    flux = inlet_flux(replace(cells, boundary=box), pressure, axis)
    return flux * (shape[axis] + 1) / cross_section(shape, axis), pressure


def interface_fluxes(cells, conductances, pressure):
    """Flux from i to j through every interface, and through the inlet and outlet of axis 0."""
    g, box = conductances
    i, j = cells.edges.T
    p = np.nan_to_num(pressure)
    inflow, outflow = np.zeros(cells.n), np.zeros(cells.n)
    touched, t = box['lo0']
    inflow[touched] = t * (1 - p[touched])
    touched, t = box['hi0']
    outflow[touched] = t * p[touched]
    return g * (p[i] - p[j]), inflow, outflow


def cell_speed(cells, fluxes):
    """Mean speed in each cell, rebuilt from the fluxes through its interfaces."""
    faces = cells.faces
    position = np.column_stack(np.unravel_index(faces.first, cells.labels.shape)).astype(float)
    position[np.arange(len(position)), faces.axis] += 0.5
    centroid = np.column_stack([faces.sum(position[:, k]) / faces.count for k in range(3)])
    velocity = np.zeros((cells.n, 3))
    i, j = cells.edges.T
    np.add.at(velocity, i, fluxes[:, None] * (centroid - cells.centres[i]))
    np.add.at(velocity, j, -fluxes[:, None] * (centroid - cells.centres[j]))
    return np.linalg.norm(velocity / cells.volume[:, None], axis=1)
