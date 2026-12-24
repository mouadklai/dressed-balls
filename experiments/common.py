"""Reading and writing the result files, and a few things several experiments share."""
import json
import os
import time

import numpy as np

import dressed_balls as db
from dressed_balls.images import ROOT, paint

RESULTS = os.environ.get('DRESSED_BALLS_RESULTS', os.path.join(ROOT, 'results'))
SOIL_CROPS = ['C', 'A', 'D', 'E', 'F', 'G', 'H']


def path(name):
    os.makedirs(RESULTS, exist_ok=True)
    return os.path.join(RESULTS, name)


def exists(name):
    return os.path.exists(path(name))


def load(name):
    """Content of a json result file, or an empty dictionary if it does not exist yet."""
    if not exists(name):
        return {}
    with open(path(name)) as f:
        return json.load(f)


def need(name, script):
    """Same as load, for a file that another experiment must have written."""
    if not exists(name):
        raise SystemExit(f'{name} is missing: run "python -m experiments.{script}" first')
    return load(name)


def save(name, results):
    def plain(x):
        return x.tolist() if isinstance(x, (np.ndarray, np.generic)) else str(x)
    with open(path(name), 'w') as f:
        json.dump(results, f, indent=1, default=plain)


def save_fields(name, **arrays):
    np.savez_compressed(path(name), **arrays)


def timed(function, *args, **kwargs):
    """Result of a function and its wall time in seconds."""
    start = time.time()
    result = function(*args, **kwargs)
    return result, time.time() - start


def build_cells(pore, min_radius=1.0, **options):
    """Covering and dressing in one go."""
    return db.dressed_cells(pore, db.cover_with_balls(pore, min_radius=float(min_radius), **options))


def relative_l2(field, reference, where):
    return float(np.linalg.norm(field[where] - reference[where]) / np.linalg.norm(reference[where]))


def average_on_cells(labels, image, n):
    """Mean of an image over the voxels of each cell."""
    inside = labels >= 0
    size = np.bincount(labels[inside], minlength=n)
    return np.bincount(labels[inside], image[inside], n) / np.maximum(size, 1)


def paint_on_cells(cells, values):
    return paint(cells.labels, values)
