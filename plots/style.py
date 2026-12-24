"""Colours, labels and small helpers shared by all the figures."""
import json
import os

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.environ.get('DRESSED_BALLS_RESULTS', os.path.join(ROOT, 'results'))
FIGURES = os.environ.get('DRESSED_BALLS_FIGURES', os.path.join(ROOT, 'figures'))

mpl.rcParams.update({
    'font.size': 8.5, 'font.family': 'DejaVu Sans', 'axes.titlesize': 9, 'axes.labelsize': 8.5,
    'axes.spines.top': False, 'axes.spines.right': False, 'legend.frameon': False,
    'figure.dpi': 120, 'savefig.dpi': 220, 'savefig.bbox': 'tight'})

RED, PINK, ORANGE, BROWN = '#d62728', '#ff9896', '#ff7f0e', '#8c564b'
BLUE, LIGHT_BLUE, CYAN = '#1f77b4', '#aec7e8', '#17becf'
GREEN, PURPLE, MAGENTA = '#2ca02c', '#9467bd', '#e377c2'
GREY, BLACK = '#7f7f7f', '#222222'
SOLID = '#e9e4da'           # solid phase in the slices
WATER = '#cfe3f3'

# one colour and one label per model, the same in every figure
COLOUR = {
    'voxel': GREY, 'LBM': BLACK, 'dressed': RED, 'graph': BLUE, 'graph_cal': CYAN, 'regions': GREEN,
    'PNM': PURPLE, 'graph_HP': BLUE, 'throat': ORANGE, 'chareyre': BROWN, 'darcy': MAGENTA, 'calib': RED,
    'balls_S': PINK, 'balls_D': RED, 'balls_T': ORANGE}
LABEL = {
    'voxel': 'voxel FV (VGA operator)', 'LBM': 'LBM (D3Q7-TRT)', 'dressed': 'dressed balls (this work)',
    'graph': 'ball graph (tangency, β = 1.3)', 'graph_cal': 'ball graph, D calibrated',
    'regions': 'skeleton regions (α = 0.35)', 'PNM': 'pore network (SNOW2)',
    'graph_HP': 'ball graph + Hagen–Poiseuille', 'throat': 'dressed cells + throat law',
    'chareyre': 'dressed cells + hydraulic radius', 'darcy': 'dressed cells + local Poiseuille',
    'calib': 'dressed cells + local Poiseuille × λ', 'balls_S': 'dressed balls, Stokes fluxes',
    'balls_D': 'dressed balls, own Darcy × λ fluxes', 'balls_T': 'dressed balls, throat-law fluxes'}


def load(name):
    """A result file: a dictionary for .json, arrays for .npz."""
    path = os.path.join(RESULTS, name)
    if name.endswith('.npz'):
        return np.load(path)
    with open(path) as f:
        return json.load(f)


def save(fig, name):
    os.makedirs(FIGURES, exist_ok=True)
    for extension in ('.pdf', '.png'):
        fig.savefig(os.path.join(FIGURES, name + extension))
    plt.close(fig)
    return fig


def panel(ax, letter):
    """Put a bold letter in front of the title of a panel."""
    title = ax.get_title() or ax.get_title(loc='left')
    ax.set_title('')
    ax.set_title(r'$\bf{' + letter + '}$   ' + title, loc='left', fontsize=8.5)


def show_picture(ax, picture, title=None, fontsize=8.5):
    """A 3D render in a panel."""
    ax.imshow(picture)
    ax.axis('off')
    if title:
        ax.set_title(title, fontsize=fontsize)


def show_slice(ax, values, pore, cmap='viridis', vmin=None, vmax=None, norm=None, title=None):
    """Values on the pore pixels of a slice, with the solid in a neutral colour."""
    ax.imshow(np.where(pore, np.nan, 1.0), cmap=mpl.colors.ListedColormap([SOLID]), vmin=0, vmax=1,
              interpolation='nearest')
    limits = dict(norm=norm) if norm else dict(vmin=vmin, vmax=vmax)
    image = ax.imshow(np.where(pore, values, np.nan), cmap=cmap, interpolation='nearest', **limits)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    if title:
        ax.set_title(title)
    return image


def random_colours(n, seed=0):
    return mpl.colors.ListedColormap(np.random.default_rng(seed).random((n + 1, 3)) * 0.7 + 0.25)


def show_cells(ax, labels, pore, seed=1):
    """A slice through the cells, one random colour per cell."""
    inside = pore & (labels >= 0)
    found, number = np.unique(np.where(inside, labels, -1), return_inverse=True)
    number = number.reshape(labels.shape)
    last = number[inside].max()
    shuffled = np.random.default_rng(seed).permutation(last + 2)
    show_slice(ax, shuffled[number].astype(float), inside, cmap=random_colours(len(shuffled), seed))


def show_black(ax, where):
    ax.imshow(np.where(where, 1.0, np.nan), cmap=mpl.colors.ListedColormap(['#111111']),
              interpolation='nearest')


def draw_ball_sections(ax, balls, z, **style):
    """Circles where the balls cut the plane x0 = z."""
    height = balls[:, 0] - z
    for ball, h in zip(balls, height):
        if abs(h) < ball[3]:
            ax.add_patch(Circle((ball[2], ball[1]), np.sqrt(ball[3] ** 2 - h ** 2), fill=False, **style))


def row_label(ax, text, fontsize=8.5):
    """Horizontal text on the left of the first panel of a row."""
    ax.set_ylabel(text, fontsize=fontsize, rotation=0, ha='right', va='center')
    ax.yaxis.set_label_coords(-0.04, 0.5)


def write_error(ax, error, decimals=None):
    """Small percentage in the corner of a slice."""
    if decimals is None:
        decimals = 0 if error >= 0.01 else 1
    text = f'{100 * error:.{decimals}f}%'
    ax.text(0.98, 0.02, text, transform=ax.transAxes, ha='right', va='bottom', fontsize=7, color='w',
            bbox=dict(fc='k', alpha=0.45, lw=0, pad=1))


def light_grid(ax, **which):
    ax.grid(color='#eeeeee', lw=0.6, **which)
    ax.set_axisbelow(True)


def plain_ticks(ax, ticks, axis='x'):
    """Write the ticks of a log axis as ordinary numbers."""
    set_ticks = ax.set_xticks if axis == 'x' else ax.set_yticks
    set_ticks(ticks, [f'{t:g}' for t in ticks])
