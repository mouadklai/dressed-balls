"""Figure 1: from the image to the applications. Uses the renders made by the other figures."""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap

from . import render
from .style import load, save, show_picture

APPLICATIONS = [('diffusion_dressed', 'diffusion'), ('flow_subcell', 'flow (Darcy × λ)'),
                ('transport_balls_D_100', 'advection–diffusion'), ('drainage_voxel_trapping', 'drainage'),
                ('decomposition_dressed_chol', 'microbial decomposition')]
KEY_POINTS = '''One finite-volume method on the cells:

• conservative, monotone (M-matrix)
• two-point fluxes between ball centres
• areas and volumes measured on the image
• factorise once, reuse every step

~7× fewer unknowns than pore voxels
(soil, 24 µm)'''


def soil_picture():
    """The whole soil image with one octant removed, and crop C in red."""
    stored = load('soil_half_resolution.npz')
    shape = stored['shape']
    pore = np.unpackbits(stored['pore'], count=shape.prod()).reshape(shape).astype(bool)
    surface = render.pore_surface(pore)
    surface.points *= 2         # back to the voxels of the full image
    surface = surface.clip_box(bounds=(256, 520) * 3, invert=True)
    low, high = 191.5, 319.5
    in_crop = np.all((surface.points >= low) & (surface.points <= high), axis=1)
    surface.point_data['crop'] = in_crop.astype(float)
    scene = render.new_scene((1100, 1050))
    scene.add_mesh(surface, scalars='crop', cmap=ListedColormap(['#b9c4cc', '#d62728']),
                   smooth_shading=True, show_scalar_bar=False)
    render.add_frame(scene, 2 * shape)
    render.add_box(scene, (low,) * 3, (high,) * 3, color='#d62728', line_width=2)
    return render.picture(scene, 'whole_soil')


def overview():
    fig = plt.figure(figsize=(12, 5.6))
    grid = fig.add_gridspec(2, 5, height_ratios=[1.25, 1], wspace=0.05, hspace=0.18)
    show_picture(fig.add_subplot(grid[:, 0:2]), soil_picture(),
                 'Bullion Field soil image, 512$^3$ voxels of 24 µm\n'
                 '(pore space; red: crop C, 128$^3$ voxels)', fontsize=9)
    show_picture(fig.add_subplot(grid[0, 2]), render.saved_picture('balls'),
                 'maximal balls\n(skeleton + distance map)')
    show_picture(fig.add_subplot(grid[0, 3]), render.saved_picture('cells'),
                 'dressed cells\n(power cells + gap voxels)')
    ax = fig.add_subplot(grid[0, 4])
    ax.axis('off')
    ax.text(0.02, 0.92, KEY_POINTS, fontsize=8, va='top')
    bottom = grid[1, 2:5].subgridspec(1, 5, wspace=0.03)
    for column, (name, title) in enumerate(APPLICATIONS):
        show_picture(fig.add_subplot(bottom[0, column]), render.saved_picture(name), title, fontsize=8)
    return save(fig, 'fig01_overview')
