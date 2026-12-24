"""Figure 9: slow flow and permeability of the soil."""
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

from . import render
from .style import COLOUR, LABEL, load, panel, save, show_picture, show_slice

PICTURES = [('speed_stokes', 'flow_stokes', 'voxel Stokes (reference)'),
            ('speedsub_calib', 'flow_subcell', 'dressed balls, Darcy × λ,\nsub-cell reconstruction'),
            ('speed_calib', 'flow_cells', 'dressed balls, Darcy × λ,\none velocity per cell')]


def flow():
    fields, crops = load('flow_fields.npz'), load('flow.json')
    pore, stokes = fields['mask'], fields['speed_stokes']
    fastest, top = np.nanpercentile(stokes[pore], [90, 99.5])

    fig = plt.figure(figsize=(12, 8.6))
    grid = fig.add_gridspec(2, 4, height_ratios=[1.05, 1], hspace=0.3, wspace=0.42)
    for column, (key, name, title) in enumerate(PICTURES):
        speed = np.nan_to_num(fields[key])
        picture = render.phase_in_pores(pore, pore & (speed >= fastest), name, speed, cmap='plasma',
                                        clim=[0, 0.6 * top], opacity=0.10)
        ax = fig.add_subplot(grid[0, column])
        show_picture(ax, picture, title + '\n(10% fastest voxels)')
        panel(ax, 'abc'[column])

    ax = fig.add_subplot(grid[0, 3])
    y = pore.sum(axis=(0, 2)).argmax()
    image = show_slice(ax, stokes[:, y], pore[:, y], cmap='plasma', norm=mpl.colors.PowerNorm(0.5, 0, top))
    ax.set_title('slice: Stokes speed (flow ↓)')
    panel(ax, 'd')
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.02).set_label('|u| (a.u.)', fontsize=7.5)

    ax = fig.add_subplot(grid[1, 0:2])
    _permeability(ax, crops)
    panel(ax, 'e')
    ax = fig.add_subplot(grid[1, 2])
    _interface_fluxes(ax, fields, next(r for r in crops if r['sample'] == 'C'))
    panel(ax, 'f')
    ax = fig.add_subplot(grid[1, 3])
    _speeds(ax, load('flow_speed_errors.json'))
    panel(ax, 'g')
    return save(fig, 'fig09_flow')


def _permeability(ax, crops):
    models = ['PNM', 'graph_HP', 'throat', 'chareyre', 'darcy', 'calib']
    x, width = np.arange(len(crops)), 0.13
    for k, model in enumerate(models):
        error = np.array([100 * r.get(f'err_{model}', np.nan) for r in crops])
        place = x + (k - 2.5) * width
        ax.bar(place, np.clip(error, -100, 95), width, color=COLOUR[model],
               label=LABEL[model] + (' (leave-one-out)' if model == 'calib' else ''))
        for xi, e in zip(place, error):
            if e > 95:
                ax.text(xi, 97, f'+{e:.0f}%', ha='center', va='bottom', fontsize=6, rotation=90)
    ax.axhline(0, color='k', lw=0.8)
    ax.set_xticks(x, [r['sample'] for r in crops])
    ax.set_xlabel('crop of the Bullion Field soil image (flow along $x_0$)')
    ax.set_ylabel('permeability error vs voxel Stokes (%)')
    ax.set_ylim(-100, 130)
    ax.legend(fontsize=6.5, ncol=3, loc='upper center', bbox_to_anchor=(0.5, -0.13))
    factor = [r['lam_self'] for r in crops]
    ax.set_title(f'permeability; λ = K$_{{Stokes}}$/K$_{{Darcy}}$ = {min(factor):.2f}–{max(factor):.2f} '
                 'across crops')


def _interface_fluxes(ax, fields, crop):
    stokes = np.abs(fields['F_stokes'])
    carrying = np.flatnonzero(stokes > 1e-6 * stokes.max())
    shown = np.random.default_rng(0).permutation(carrying)[:25000]
    for model, opacity in (('throat', 0.25), ('calib', 0.35)):
        ax.loglog(stokes[shown], np.abs(fields[f'F_{model}'][shown]), '.', ms=1.2, alpha=opacity,
                  color=COLOUR[model], label=LABEL[model], rasterized=True)
    low, high = stokes[carrying].min(), stokes.max()
    ax.plot([low, high], [low, high], 'k-', lw=0.8)
    ax.set_xlabel('Stokes flux through the interface')
    ax.set_ylabel('model flux')
    ax.legend(fontsize=6.3, markerscale=6)
    ax.set_xlim(high * 1e-5, high * 2)
    ax.set_ylim(high * 1e-5, high * 2)
    ax.set_title(f'interface fluxes, crop C\n(rel. L2 error: throat {crop["faceflux_err_throat"]:.2f}, '
                 f'Darcy×λ {crop["faceflux_err_calib"]:.2f})')


def _speeds(ax, errors):
    models = ['throat', 'chareyre', 'darcy', 'calib']
    x = np.arange(len(models))
    for shift, kind, colour, label in ((-0.18, 'speed', '0.6', 'one velocity per cell'),
                                       (0.18, 'speedsub', COLOUR['dressed'], 'sub-cell reconstruction')):
        ax.bar(x + shift, [errors[f'{kind}_{m}']['rel_L1'] for m in models], 0.36, color=colour, label=label)
    ax.set_xticks(x, ['throat', 'hydr.\nradius', 'Darcy', 'Darcy×λ'], fontsize=7.5)
    ax.set_ylabel('voxelwise relative L1 error of |u| vs Stokes')
    ax.set_ylim(0, 1.0)
    ax.legend(fontsize=6.5, loc='upper left')
    ax.set_title('local speeds (flowing voxels)')
