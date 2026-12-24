"""Control volumes and their two-point geometry: voxels, dressed balls, and the two coarse
models they are compared with (ball graph and skeleton regions).

The box faces are called 'lo0', 'hi0', 'lo1', ... : low and high end of each axis.
"""
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from skimage.morphology import skeletonize

from .covering import assign_voxels

BOX_FACES = [('lo0', 0, 0), ('hi0', 0, -1), ('lo1', 1, 0), ('hi1', 1, -1), ('lo2', 2, 0),
             ('hi2', 2, -1)]


class Interfaces:
    """Voxel faces between different cells, grouped by pair of cells (i, j) with i < j."""

    def __init__(self, labels):
        labels = np.ascontiguousarray(labels)
        n = int(labels.max()) + 1
        first, second, axes, keys, signs = [], [], [], [], []
        for axis in range(3):
            step = labels.strides[axis] // labels.itemsize
            a = labels[tuple(slice(None, -1) if k == axis else slice(None) for k in range(3))]
            b = labels[tuple(slice(1, None) if k == axis else slice(None) for k in range(3))]
            position = np.nonzero((a >= 0) & (b >= 0) & (a != b))
            voxel = np.ravel_multi_index(position, labels.shape)
            a, b = a[position].astype(np.int64), b[position].astype(np.int64)
            first.append(voxel)
            second.append(voxel + step)
            axes.append(np.full(len(voxel), axis, np.int8))
            signs.append(np.where(a < b, 1.0, -1.0))
            keys.append(np.minimum(a, b) * n + np.maximum(a, b))
        self.first, self.second = np.concatenate(first), np.concatenate(second)
        self.axis = np.concatenate(axes)
        self.sign = np.concatenate(signs)       # +1 if the voxel face points from i to j
        pairs, self.pair = np.unique(np.concatenate(keys), return_inverse=True)
        self.edges = np.column_stack([pairs // n, pairs % n])
        self.count = self.sum(np.ones(len(self.pair)))

    def sum(self, values):
        """Sum over the voxel faces of each interface."""
        return np.bincount(self.pair, values, minlength=len(self.edges))

    def max(self, values):
        out = np.zeros(len(self.edges))
        np.maximum.at(out, self.pair, values)
        return out

    def sides(self, image):
        """Values of an image in the two voxels of every voxel face."""
        flat = np.ascontiguousarray(image).ravel()
        return flat[self.first], flat[self.second]

    def vector_area(self):
        """Sum of the oriented voxel faces of each interface."""
        return np.column_stack([self.sum(np.where(self.axis == k, self.sign, 0.0))
                                for k in range(3)])


@dataclass
class Cells:
    """What the solvers need to know about a set of control volumes."""
    volume: np.ndarray                  # number of voxels
    edges: np.ndarray                   # pairs of neighbours
    trans: np.ndarray                   # area / distance for each pair
    boundary: dict                      # box face -> (cells, area / distance to the face)
    labels: np.ndarray = None           # cell of every voxel, -1 in the solid
    centres: np.ndarray = None
    radius: np.ndarray = None           # radius of the ball of each cell
    # measured on the image, for dressed cells and skeleton regions
    faces: Interfaces = None
    area: np.ndarray = None
    distance: np.ndarray = None
    normal: np.ndarray = None           # unit vector from centre i to centre j
    box: dict = field(default_factory=dict)      # box face -> (cells, area, distance)

    @property
    def n(self):
        return len(self.volume)

    def balls(self):
        return np.column_stack([self.centres, self.radius])

    def laplacian(self):
        """Matrix L with (L u)_i = sum_j T_ij (u_i - u_j)."""
        i, j = self.edges.T
        t = self.trans
        links = sp.coo_matrix((np.r_[-t, -t], (np.r_[i, j], np.r_[j, i])), shape=(self.n,) * 2)
        diagonal = np.bincount(i, t, self.n) + np.bincount(j, t, self.n)
        return (links.tocsr() + sp.diags(diagonal)).tocsr()


def voxel_cells(pore):
    """One cell per pore voxel: the reference finite-volume model."""
    n = int(pore.sum())
    labels = np.full(pore.shape, -1, np.int64)
    labels[pore] = np.arange(n)
    edges = []
    for axis in range(3):
        a = np.take(labels, range(pore.shape[axis] - 1), axis=axis)
        b = np.take(labels, range(1, pore.shape[axis]), axis=axis)
        both = (a >= 0) & (b >= 0)
        edges.append(np.column_stack([a[both], b[both]]))
    edges = np.vstack(edges)
    boundary = {}
    for name, axis, side in BOX_FACES:
        layer = np.take(labels, side, axis=axis)
        cells = layer[layer >= 0]
        boundary[name] = (cells, np.full(len(cells), 2.0))      # area 1, distance 1/2
    return Cells(np.ones(n), edges, np.ones(len(edges)), boundary, labels)


def dressed_cells(pore, balls, labels=None, lean=False):
    """Dressed balls: each pore voxel belongs to one ball, and areas are measured on the image.

    The area of an interface is its vector area projected on the line of centres, but never less
    than a third of its number of voxel faces.
    """
    balls = np.asarray(balls, float)
    labels = assign_voxels(pore, balls, lean) if labels is None else labels.copy()
    # drop the balls that received no voxel
    inside = labels >= 0
    size = np.bincount(labels[inside], minlength=len(balls))
    kept = np.flatnonzero(size)
    number = np.full(len(balls), -1, np.int32)
    number[kept] = np.arange(len(kept), dtype=np.int32)
    labels[inside] = number[labels[inside]]
    del inside
    centres, radius = balls[kept, :3], balls[kept, 3]

    faces = Interfaces(labels)
    normal, distance = _centre_lines(faces.edges, centres)
    area = np.maximum((faces.vector_area() * normal).sum(1), faces.count / 3)
    box = _box_contacts(labels, centres)
    return Cells(volume=size[kept].astype(float), edges=faces.edges,
                 trans=area / np.maximum(distance, 0.5),
                 boundary={name: (cells, a / d) for name, (cells, a, d) in box.items()},
                 labels=labels, centres=centres, radius=radius, faces=faces, area=area,
                 distance=distance, normal=normal, box=box)


def _centre_lines(edges, centres):
    line = centres[edges[:, 1]] - centres[edges[:, 0]]
    distance = np.linalg.norm(line, axis=1)
    return line / np.maximum(distance, 1e-12)[:, None], distance


def _box_contacts(labels, centres):
    """Cells that touch each face of the box, their area there and their distance to it."""
    contacts = {}
    for name, axis, side in BOX_FACES:
        layer = np.take(labels, side, axis=axis)
        cells, area = np.unique(layer[layer >= 0], return_counts=True)
        plane = -0.5 if side == 0 else labels.shape[axis] - 0.5
        distance = np.maximum(np.abs(centres[cells, axis] - plane), 0.5)
        contacts[name] = (cells, area.astype(float), distance)
    return contacts


def ball_graph(balls, shape, face_factor=1.3, tolerance=1.5):
    """Network of balls that nearly touch, built without the image.

    Volumes are ball volumes; the face between two balls is a disc of radius
    face_factor * (smaller radius).
    """
    centres, radius = balls[:, :3], balls[:, 3]
    pairs = cKDTree(centres).query_pairs(2 * radius.max() + tolerance, output_type='ndarray')
    distance = np.linalg.norm(centres[pairs[:, 0]] - centres[pairs[:, 1]], axis=1)
    close = np.abs(distance - radius[pairs].sum(1)) <= tolerance
    pairs, distance = pairs[close], distance[close]
    trans = np.pi * (face_factor * radius[pairs].min(1)) ** 2 / distance
    box, boundary = {}, {}
    for name, axis, side in BOX_FACES:
        plane = -0.5 if side == 0 else shape[axis] - 0.5
        gap = np.abs(centres[:, axis] - plane)
        cells = np.flatnonzero(gap <= radius + 1.0)
        area = np.pi * (face_factor * radius[cells]) ** 2
        box[name] = (cells, area, np.maximum(gap[cells], 0.5))
        boundary[name] = (cells, area / box[name][2])
    return Cells(4 / 3 * np.pi * radius ** 3, pairs, trans, boundary, centres=centres,
                 radius=radius, distance=distance, box=box)


def skeleton_regions(pore, factor=0.35):
    """One cell per branch of the curve skeleton (after Belghali et al. 2025).

    Areas are plain counts of voxel faces, distances join the centroids, and every conductance is
    multiplied by `factor`.
    """
    labels = _branch_labels(pore)
    n = labels.max() + 1
    inside = labels >= 0
    where = np.argwhere(inside)
    volume = np.bincount(labels[inside], minlength=n).astype(float)
    centres = np.column_stack([np.bincount(labels[inside], where[:, k], minlength=n)
                               for k in range(3)]) / np.maximum(volume, 1)[:, None]
    faces = Interfaces(labels)
    normal, distance = _centre_lines(faces.edges, centres)
    box = _box_contacts(labels, centres)
    return Cells(volume, faces.edges, factor * faces.count / np.maximum(distance, 0.5),
                 {name: (cells, factor * a / d) for name, (cells, a, d) in box.items()},
                 labels, centres, faces=faces, area=faces.count, distance=distance,
                 normal=normal, box=box)


def _branch_labels(pore):
    """Cut the skeleton at its junctions and give each pore voxel to the nearest branch."""
    pore = np.asarray(pore, bool)
    cube = np.ones((3, 3, 3), np.int32)
    skeleton = skeletonize(pore).astype(bool)
    neighbours = ndi.convolve(skeleton.astype(np.int32), cube, mode='constant') - 1
    junctions = skeleton & (neighbours > 2)
    branches = skeleton & ~junctions
    seeds, n_branches = ndi.label(branches, structure=cube)
    # junctions with no branch around them make their own region
    lonely, _ = ndi.label(junctions & ~ndi.binary_dilation(branches, cube), structure=cube)
    seeds[lonely > 0] = lonely[lonely > 0] + n_branches
    _, nearest = ndi.distance_transform_edt(seeds == 0, return_indices=True)
    region = np.where(pore, seeds[tuple(nearest)], 0)
    # split the regions that are in several pieces
    labels = np.full(pore.shape, -1, np.int64)
    n = 0
    for k, window in enumerate(ndi.find_objects(region), start=1):
        if window is None:
            continue
        piece, n_pieces = ndi.label(region[window] == k)
        labels[window][piece > 0] = piece[piece > 0] - 1 + n
        n += n_pieces
    return labels
