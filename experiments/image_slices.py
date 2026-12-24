"""Small pieces of the images, so that every figure can be drawn without downloading them. ~2 min

Writes soil_half_resolution.npz (Figure 1) and bentheimer_slices.npz (Figure 18).
"""
import numpy as np

from dressed_balls.images import sandstone_block, sandstone_grey, soil_image

from .common import build_cells, exists, save_fields


def soil():
    pore = soil_image()[::2, ::2, ::2]
    save_fields('soil_half_resolution.npz', pore=np.packbits(pore), shape=pore.shape)


def sandstone():
    slices = {}
    # the same window of 300 um at both resolutions
    for resolution, width, height, radii in (('HR', 150, 112, (1, 2, 3)), ('LR', 50, 37, (1,))):
        window = (slice(width), height, slice(width))
        pore = sandstone_block(resolution, (0, 0, 0))
        slices[f'grey_{resolution}'] = sandstone_grey(resolution)[window]
        slices[f'pore_{resolution}'] = pore[window]
        for r in radii:
            cells = build_cells(pore, r)
            slices[f'cells_{resolution}_r{r}'] = cells.labels[window]
            slices[f'compression_{resolution}_r{r}'] = pore.sum() / cells.n
    save_fields('bentheimer_slices.npz', **slices)


if __name__ == '__main__':
    if not exists('soil_half_resolution.npz'):
        soil()
    if not exists('bentheimer_slices.npz'):
        sandstone()
