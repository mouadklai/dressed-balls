"""3D pictures of the pore space, made with PyVista without opening a window."""
import os

import matplotlib.pyplot as plt
import numpy as np
import pyvista as pv
from scipy import ndimage as ndi

from .style import FIGURES

pv.OFF_SCREEN = True


def new_scene(size=(900, 850)):
    scene = pv.Plotter(off_screen=True, window_size=list(size))
    scene.set_background('white')
    return scene


def pore_surface(mask, step=1):
    """Smoothed surface of a voxel mask."""
    values = np.pad(mask[::step, ::step, ::step].astype(np.float32), 1)
    grid = pv.ImageData(dimensions=values.shape, spacing=(step,) * 3, origin=(-step,) * 3)
    grid.point_data['v'] = values.ravel(order='F')
    surface = grid.contour([0.5], scalars='v')
    return surface.smooth_taubin(n_iter=30, pass_band=0.1) if surface.n_points else surface


def values_on(surface, image):
    """Value of a voxel image (NaN = no value) at the points of a surface: nearest voxel."""
    nearest = ndi.distance_transform_edt(~np.isfinite(image), return_distances=False,
                                         return_indices=True)
    points = np.clip(np.round(surface.points).astype(int), 0, np.array(image.shape) - 1)
    return image[tuple(nearest[(slice(None), *points.T)])]


def add_box(scene, low, high, **style):
    box = pv.Box(bounds=[x for pair in zip(low, high) for x in pair])
    scene.add_mesh(box.extract_all_edges(), **style)


def add_frame(scene, shape):
    add_box(scene, (-0.5,) * 3, np.array(shape) - 0.5, color='#4d4d4d', line_width=1.5)


def add_balls(scene, balls, resolution, scalars, **style):
    points = pv.PolyData(balls[:, :3])
    points['r'] = balls[:, 3]
    points['colour'] = scalars
    sphere = pv.Sphere(radius=1, theta_resolution=resolution, phi_resolution=resolution)
    scene.add_mesh(points.glyph(scale='r', geom=sphere, orient=False), scalars='colour',
                   smooth_shading=True, **style)


def picture(scene, name, zoom=1.05):
    """Take the picture, save it in figures/renders and return it without its white margins."""
    scene.view_isometric()
    scene.camera.azimuth = 30
    scene.camera.elevation = 10
    scene.camera.zoom(zoom)
    folder = os.path.join(FIGURES, 'renders')
    os.makedirs(folder, exist_ok=True)
    scene.screenshot(os.path.join(folder, name + '.png'), transparent_background=False)
    scene.close()
    return saved_picture(name)


def saved_picture(name):
    image = plt.imread(os.path.join(FIGURES, 'renders', name + '.png'))
    rows, columns = np.where(image[..., :3].mean(-1) < 0.985)
    return image[max(rows.min() - 6, 0):rows.max() + 6, max(columns.min() - 6, 0):columns.max() + 6]


def field_on_walls(pore, field, name, cmap, clim, log=False, size=(900, 850), arrow=None):
    """A voxel field painted on the pore walls."""
    scene = new_scene(size)
    surface = pore_surface(pore)
    surface.point_data['c'] = values_on(surface, field)
    scene.add_mesh(surface, scalars='c', cmap=cmap, clim=clim, log_scale=log, smooth_shading=True,
                   show_scalar_bar=False)
    add_frame(scene, pore.shape)
    if arrow is not None:
        scene.add_mesh(pv.Arrow(start=arrow, direction=(30, 0, 0), scale=25), color='#2166ac')
    return picture(scene, name)


def phase_in_pores(pore, phase, name, field=None, cmap=None, clim=None, colour=None, opacity=0.12):
    """Part of the pore space (air, fast voxels...) inside the transparent pore walls."""
    scene = new_scene()
    scene.add_mesh(pore_surface(pore), color='#9fb7cc', opacity=opacity, smooth_shading=True)
    surface = pore_surface(phase)
    if field is None:
        scene.add_mesh(surface, color=colour, smooth_shading=True)
    else:
        surface.point_data['v'] = values_on(surface, field).astype(float)
        scene.add_mesh(surface, scalars='v', cmap=cmap, clim=clim, smooth_shading=True,
                       show_scalar_bar=False)
    add_frame(scene, pore.shape)
    return picture(scene, name, zoom=1.1)
