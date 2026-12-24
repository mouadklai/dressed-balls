"""Figures 10 and 11: a tracer carried by the flow."""
import matplotlib.pyplot as plt
import numpy as np

from . import render
from .style import COLOUR, LABEL, load, panel, row_label, save, show_picture, show_slice

ROWS = {'voxel': 'voxels, Stokes\n(reference)', 'balls_S': 'dressed balls,\nStokes fluxes',
        'balls_D': 'dressed balls,\nown Darcy×λ flow', 'balls_T': 'dressed balls,\nthroat-law flow'}
LINE = {'voxel': '-', 'balls_S': '--', 'balls_D': '-', 'balls_T': ':'}


def transport_snapshots(peclet=10):
    fields = load('transport_fields.npz')
    pore = fields['mask']
    middle = pore.shape[1] // 2
    fig = plt.figure(figsize=(12, 8.4))
    grid = fig.add_gridspec(4, 7, width_ratios=[1, 1, 1, 0.06, 0.32, 0.9, 0.9], wspace=0.06, hspace=0.08)
    for r, (model, name) in enumerate(ROWS.items()):
        for c, injected in enumerate((0.25, 0.5, 1.0)):
            ax = fig.add_subplot(grid[r, c])
            field = fields[f'{model}_Pe{peclet}_pv{injected}_slice']
            image = show_slice(ax, field, pore[:, middle] & np.isfinite(field), vmin=0, vmax=1)
            if r == 0:
                ax.set_title(f'{injected:g} pore volumes injected', fontsize=8.5)
            if c == 0:
                row_label(ax, name)
    bar = fig.colorbar(image, cax=fig.add_subplot(grid[:, 3]))
    bar.set_label(f'tracer concentration (Pe = {peclet}; inlet at top)')
    for r, pe in enumerate((10, 100)):
        for c, (model, name) in enumerate((('voxel', 'voxels'), ('balls_D', 'dressed, own flow'))):
            field = fields[f'{model}_Pe{pe}_pv0.5_3d'].astype(np.float32)
            picture = render.field_on_walls(pore, field, f'transport_{model}_{pe}', 'viridis', [0, 1],
                                            size=(800, 760))
            show_picture(fig.add_subplot(grid[2 * r:2 * r + 2, 5 + c]), picture,
                         f'{name}, Pe = {pe}\n0.5 pore volume')
    return save(fig, 'fig10_transport_snapshots')


def breakthrough():
    crops = load('transport.json')
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.3), gridspec_kw=dict(wspace=0.32))
    for ax, peclet in zip(axes, ('1', '10', '100')):
        _curves(ax, crops['C']['curves'][peclet])
        ax.set_title(f'Pe = {peclet}')
    axes[0].set_ylabel('outlet concentration')
    axes[0].legend(fontsize=6.3, loc='upper left')
    _curve_errors(axes[3], crops)
    for ax, letter in zip(axes, 'abcd'):
        panel(ax, letter)
    return save(fig, 'fig11_breakthrough')


def _curves(ax, curves):
    x = curves['pv']
    inset = ax.inset_axes([0.45, 0.12, 0.5, 0.38])
    for model in ROWS:
        if model == 'voxel':
            ax.plot(x, curves[model], color='k', lw=2, label='voxels, Stokes (reference)')
            continue
        style = dict(color=COLOUR[model], ls=LINE[model])
        ax.plot(x, curves[model], lw=1.3, label=LABEL[model], **style)
        inset.plot(x, np.subtract(curves[model], curves['voxel']), lw=1, **style)
    ax.set_xlabel('pore volumes injected')
    ax.set_xlim(0, 3)
    inset.axhline(0, color='k', lw=0.6)
    inset.set_xlim(0, 3)
    inset.set_ylim(-0.15, 0.05)
    inset.tick_params(labelsize=6)
    inset.set_title('model − voxels', fontsize=6.5)


def _curve_errors(ax, crops):
    for model, marker in (('balls_S', 'o'), ('balls_D', 's'), ('balls_T', '^')):
        for crop, result in crops.items():
            error = [result['curves'][pe][f'L1_{model}'] for pe in ('1', '10', '100')]
            ax.loglog([1, 10, 100], error, marker + '-', color=COLOUR[model], ms=3.5, lw=1,
                      alpha=1 if crop == 'C' else 0.35, label=LABEL[model] if crop == 'C' else None)
    ax.set_xlabel('Péclet number')
    ax.set_ylabel('mean |Δc| of the breakthrough curve')
    ax.set_ylim(5e-4, 0.4)
    ax.legend(fontsize=6, loc='upper left')
    ax.set_title(f'crops {", ".join(crops)} (C bold)')
