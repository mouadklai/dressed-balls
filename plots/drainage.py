"""Figure 12: air invading the water-filled soil, then decomposition in the water left behind."""
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

from . import render
from .style import COLOUR, PINK, WATER, load, panel, save, show_picture, show_slice

TRAPPING = {'Bs': ('trapping on voxels', COLOUR['dressed'], '-'), 'Bb': ('trapping on cells', PINK, ':')}


def drainage():
    states, result = load('drainage_fields.npz'), load('drainage.json')
    crop, half = result['C'], result['C']['snap_0.5']
    pore, radii = states['mask'], states['radii']

    fig = plt.figure(figsize=(12, 7.6))
    grid = fig.add_gridspec(2, 4, height_ratios=[1.1, 1], hspace=0.35, wspace=0.42)
    pictures = [('V', 'drainage_voxels', 'voxel pore morphology (reference)'),
                ('Bs', 'drainage_voxel_trapping', 'dressed balls, trapping on voxels'),
                ('Bb', 'drainage_cell_trapping', 'dressed balls, trapping on cells')]
    for column, (key, name, title) in enumerate(pictures):
        step = None
        if key != 'Bb':         # colour = step at which the voxel was invaded
            step = states[f'seq_{key}'].astype(float)
            step[step < 0] = np.nan
        picture = render.phase_in_pores(pore, states[f'{key}_0.5'], name, step, cmap='plasma_r',
                                        clim=[0, len(radii) - 1], colour='#7b3294')
        ax = fig.add_subplot(grid[0, column])
        show_picture(ax, picture, f'{title}\n$S_w$ = {half["Sw_" + key]:.2f}')
        panel(ax, 'abc'[column])
    scale = mpl.cm.ScalarMappable(norm=mpl.colors.Normalize(radii[0], radii[-1]), cmap='plasma')
    bar = fig.colorbar(scale, cax=fig.add_axes([0.13, 0.565, 0.3, 0.012]), orientation='horizontal')
    bar.set_label('entry radius $R$ (voxels) at which the voxel was invaded; $P_c\\propto 1/R$', fontsize=7.5)
    bar.ax.invert_xaxis()

    ax = fig.add_subplot(grid[0, 3])
    _agreement(ax, pore[64], states['V_0.5'][64], states['Bs_0.5'][64], half['iou_Bs'])
    panel(ax, 'd')
    ax = fig.add_subplot(grid[1, 0:2])
    _capillary_curves(ax, crop)
    panel(ax, 'e')
    ax = fig.add_subplot(grid[1, 2:4])
    _co2_errors(ax, result)
    panel(ax, 'f')
    return save(fig, 'fig12_drainage')


def _agreement(ax, pore, voxels, balls, overlap):
    kind = np.select([voxels & balls, voxels, balls], [1, 2, 3], 0)
    colours = [WATER, '#542788', '#2166ac', '#e66101']
    names = ['water in both', 'air in both', 'air: voxels only', 'air: balls only']
    show_slice(ax, kind, pore, cmap=mpl.colors.ListedColormap(colours), vmin=-0.5, vmax=3.5)
    ax.legend(handles=[Patch(color=c, label=n) for c, n in zip(colours, names)], fontsize=6.8,
              loc='upper center', bbox_to_anchor=(0.5, -0.01), ncol=2)
    ax.set_title('slice 64, $S_w\\approx0.5$: voxels vs dressed (voxel trapping)\n'
                 f'(IoU of the air phase {overlap:.2f})')


def _capillary_curves(ax, crop):
    red = COLOUR['dressed']
    curves = [('S_vox', '-', 'k', 2, 'voxels, trapping (reference)'),
              ('S_sub', '-o', red, 1.5, f'dressed, trapping on voxels (MAE {crop["mae_sub"]:.3f})'),
              ('S_cell', '-s', PINK, 1.5, f'dressed, trapping on cells (MAE {crop["mae_cell"]:.3f})'),
              ('S_vox_notrap', '--', '0.45', 1.5, 'voxels, no trapping'),
              ('S_cell_notrap', '--', red, 1, f'dressed, no trapping (MAE {crop["mae_cell_notrap"]:.3f})'),
              ('S_graph', ':', COLOUR['graph'], 1.8,
               f'ball graph, no trapping (MAE {crop["mae_graph_notrap"]:.3f})')]
    pressure = 1 / np.array(crop['radii'])
    for key, style, colour, width, label in curves:
        ax.plot(1 - np.array(crop[key]), pressure, style, color=colour, lw=width, ms=3, label=label)
    ax.set_xlabel('water saturation $S_w$')
    ax.set_ylabel('capillary pressure $1/R$ (voxel$^{-1}$)')
    ax.set_xlim(0, 1.02)
    ax.legend(fontsize=7, loc='upper right')
    ax.set_title('primary drainage of crop C')


def _co2_errors(ax, result):
    crops = {'A': 'o', 'D': 's', 'G': '^'}
    for crop, marker in crops.items():
        for key, (name, colour, line) in TRAPPING.items():
            curve = result[crop][f'curve_err_{key}']
            ax.plot(curve['Sw'], 100 * np.array(curve['err']), line, marker=marker, ms=3, color=colour,
                    label=f'crop {crop}, {name}')
    mean = {key: 100 * np.mean([result[c][f'curve_err_{key}']['mae'] for c in crops]) for key in TRAPPING}
    ax.axhline(0, color='k', lw=0.6)
    ax.set_ylim(-60, 60)
    ax.set_xlabel('water saturation $S_w$ after drainage')
    ax.set_ylabel('error in CO$_2$ vs voxels at equal $S_w$ (%)')
    ax.legend(fontsize=6.5, ncol=2, loc='lower left')
    ax.set_title('2nd step: decomposition in the water left behind (crops A, D, G)\n'
                 f'mean |error|: trapping on voxels {mean["Bs"]:.0f}%, on cells {mean["Bb"]:.0f}%')
