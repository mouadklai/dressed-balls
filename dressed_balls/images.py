"""The images used in the paper and a few tools for pore masks (True = pore)."""
import os

import numpy as np
from scipy import ndimage as ndi

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.environ.get('DRESSED_BALLS_DATA', os.path.join(ROOT, 'data'))

SOIL_FILE = 'im.tif'                    # Bullion Field soil, 512^3 voxels of 24 um, pore = 0
HOTSPOT_FILE = 'biomasse'               # 1000 bacterial hot-spots: x y z number_of_cells
SANDSTONE_FILE = 'Core1_Subvol1_{}_filtered.tif'    # Bentheimer, HR = 2 um, LR = 6 um

# crops of the soil image: first voxel along each axis, then the edge length
CROPS = {'C': (192, 192, 192, 128), 'A': (150, 50, 50, 80), 'D': (50, 350, 150, 80),
         'E': (102, 78, 346, 80), 'F': (375, 251, 17, 80), 'G': (14, 49, 195, 80),
         'H': (253, 74, 318, 80), 'S': (130, 336, 150, 128), 'L': (128, 128, 128, 256)}

_loaded = {}


def data_file(name):
    path = os.path.join(DATA, name)
    if not os.path.exists(path):
        raise FileNotFoundError(f'{path} is missing: see "Data" in README.md')
    return path


def soil_image():
    """Pore mask of the whole soil image."""
    if 'soil' not in _loaded:
        import tifffile
        _loaded['soil'] = np.ascontiguousarray(tifffile.imread(data_file(SOIL_FILE)) == 0)
    return _loaded['soil']


def soil_crop(name):
    z, y, x, n = CROPS[name]
    return soil_image()[z:z + n, y:y + n, x:x + n].copy()


def soil_centre(n):
    """Central cube of n^3 voxels of the soil image."""
    start = (512 - n) // 2
    return soil_image()[(slice(start, start + n),) * 3].copy()


def hotspots(crop):
    """Hot-spots inside a crop: positions in the crop and number of bacterial cells."""
    table = np.loadtxt(data_file(HOTSPOT_FILE), skiprows=1).astype(np.int64)
    position = table[:, [2, 1, 0]] - np.array(CROPS[crop][:3])
    inside = np.all((position >= 0) & (position < CROPS[crop][3]), axis=1)
    return position[inside], table[inside, 3]


def sandstone_grey(resolution):
    import tifffile
    return tifffile.imread(data_file(SANDSTONE_FILE.format(resolution)))


def sandstone_image(resolution):
    """Pore mask of the sandstone ('HR' or 'LR'), segmented with Otsu's threshold."""
    if resolution not in _loaded:
        from skimage.filters import threshold_otsu
        grey = sandstone_grey(resolution)
        sample = grey[::3, ::3, ::3] if resolution == 'HR' else grey
        _loaded[resolution] = grey < threshold_otsu(sample)
    return _loaded[resolution]


def sandstone_block(resolution, block, width_um=450):
    """Cube number `block` = (i, j, k): the same piece of rock at both resolutions."""
    n = width_um // (2 if resolution == 'HR' else 6)
    window = tuple(slice(i * n, (i + 1) * n) for i in block)
    return np.ascontiguousarray(sandstone_image(resolution)[window])


def forget_images():
    """Free the memory of the images loaded so far."""
    _loaded.clear()


def touching(labels, axis, side):
    """Labels (> 0) present on one face of the image; side is 0 or -1."""
    found = np.unique(np.take(labels, side, axis=axis))
    return found[found > 0]


def spanning_cluster(pore, axis=0):
    """Pore voxels connected to both faces of the image along `axis`."""
    labels, _ = ndi.label(pore)
    both = np.intersect1d(touching(labels, axis, 0), touching(labels, axis, -1))
    return np.isin(labels, both)


def distance_map(mask, lean=False):
    """Distance from each True voxel to the nearest False voxel.

    lean=True uses the `edt` package in single precision, for images of 10^8 voxels and more.
    """
    if lean:
        import edt
        return np.sqrt(edt.edtsq(np.ascontiguousarray(mask), black_border=False, parallel=4))
    return ndi.distance_transform_edt(mask)


def paint(labels, values):
    """Image with values[i] on the voxels labelled i, and NaN where the label is negative."""
    image = np.full(labels.shape, np.nan, np.float32)
    inside = labels >= 0
    image[inside] = values[labels[inside]]
    return image
