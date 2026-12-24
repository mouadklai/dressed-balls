"""Covering of the pore space with maximal balls. A ball is a row (z, y, x, radius), in voxels."""
import time

import numpy as np
from scipy import ndimage as ndi
from skimage.morphology import skeletonize
from skimage.segmentation import watershed

from . import kernels
from .images import distance_map


def cover_with_balls(pore, min_radius=1.0, max_radius=np.inf, min_gap=0.5, clip_radius=False,
                     max_iterations=50, history=None, lean=False):
    """Cover the pore space with balls centred on its skeleton.

    Each iteration takes the skeleton of what is still uncovered, gives every skeleton voxel the
    radius read on the distance map, and keeps the largest balls that do not overlap by more than
    `min_gap`. With clip_radius=True, radii above `max_radius` are cut instead of rejected.
    Pass a list as `history` to get one record per iteration.
    """
    pore = np.ascontiguousarray(pore, dtype=bool)
    shape = np.array(pore.shape)
    covered = np.zeros(pore.shape, np.uint8)
    remaining = pore.copy()
    chosen = []
    start = time.time()
    for iteration in range(1, max_iterations + 1):
        if not remaining.any():
            break
        skeleton = skeletonize(remaining, method='lee').astype(bool)
        distance = distance_map(remaining, lean)
        if not skeleton.any():      # a perfect prism can have an empty 3D skeleton
            skeleton = remaining & (distance >= ndi.maximum_filter(distance, size=3) - 1e-9)
        centre = np.argwhere(skeleton)
        # squared distances are integers: rounding gives the same radii in single precision
        radius = np.sqrt(np.rint(distance[skeleton].astype(float) ** 2))
        if clip_radius:
            radius = np.minimum(radius, max_radius)
        ok = (radius >= min_radius) & (radius <= max_radius)
        ok &= np.all(centre - radius[:, None] >= -1, axis=1)
        ok &= np.all(centre + radius[:, None] <= shape + 1, axis=1)
        candidates = np.column_stack([centre[ok], radius[ok]])
        candidates = candidates[np.argsort(-candidates[:, 3], kind='stable')]
        new = candidates[kernels.select_disjoint(candidates, min_gap)]
        if len(new) == 0:
            break
        kernels.fill_balls(covered, new)
        remaining = pore & (covered == 0)
        chosen.append(new)
        if history is not None:
            history.append(dict(it=iteration, n_skel=len(candidates), n_new=len(new),
                                r_max=new[:, 3].max(), r_min=new[:, 3].min(),
                                r_mean=new[:, 3].mean(), uncovered=int(remaining.sum()),
                                t=time.time() - start))
    return np.vstack(chosen) if chosen else np.zeros((0, 4))


def fill_balls(shape, balls):
    """Mask of the voxels that lie in at least one ball."""
    image = np.zeros(shape, np.uint8)
    kernels.fill_balls(image, np.ascontiguousarray(balls, dtype=float))
    return image.astype(bool)


def assign_voxels(pore, balls, lean=False):
    """Give every pore voxel to one ball.

    Voxels inside balls follow the power distance |x - c|^2 - r^2. The others (gaps) are reached
    by growing the balls inside the pore space. Pore clusters without any ball keep the label -1.
    With lean=True the growth is done slab by slab to save memory; it can then choose the other
    ball when a voxel is equally far from two of them.
    """
    pore = np.ascontiguousarray(pore, dtype=bool)
    labels = kernels.power_labels(pore.view(np.uint8), np.ascontiguousarray(balls, dtype=float))
    gaps = pore & (labels < 0)
    if not gaps.any():
        return labels
    if not lean:
        return _grow(labels, pore, distance_map(labels < 0))
    margin = int(np.ceil(distance_map(labels < 0, lean=True)[gaps].max())) + 3
    del gaps
    grown = labels.copy()
    depth, thickness = len(pore), 96
    for z in range(0, depth, thickness):
        a, b = max(0, z - margin), min(depth, z + thickness + margin)
        slab = _grow(labels[a:b], pore[a:b], distance_map(labels[a:b] < 0, lean=True))
        end = min(z + thickness, depth)
        grown[z:end] = slab[z - a:end - a]
    return grown


def _grow(labels, pore, distance):
    markers = np.where(labels >= 0, labels + 1, 0)
    return watershed(distance, markers=markers, mask=pore).astype(np.int32) - 1
