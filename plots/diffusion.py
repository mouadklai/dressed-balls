"""Figures 7 and 8: diffusion through the soil."""
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

from . import render
from .style import COLOUR, LABEL, load, panel, row_label, save, show_picture, show_slice, write_error

NOTE = '''Through-diffusion on crop C (spanning cluster).
Slices: mid-plane parallel to the inlet axis.
Numbers: relative L2 difference with the voxel
solution on the pore voxels.
Blue arrow: inlet face ($c=1$).'''


def diffusion_snapshots():
    fields, result = load('through_diffusion_fields.npz'), load('through_diffusion.json')
    pore, times = fields['mask'], result['times']
    middle = pore.shape[1] // 2
    rows = {'voxel': 'voxel FV\n(reference)', 'LBM': 'lattice\nBoltzmann',
            'dressed': 'dressed balls\n(this work)', 'graph_cal': 'ball graph,\nD calibrated',
            'regions': 'skeleton\nregions'}
    norm = mpl.colors.LogNorm(1e-3, 1)

    fig = plt.figure(figsize=(12, 9.2))
    grid = fig.add_gridspec(len(rows), len(times) + 3, wspace=0.06, hspace=0.08,
                            width_ratios=[1] * len(times) + [0.06, 0.32, 1.55])
    for r, (model, name) in enumerate(rows.items()):
        for c, t in enumerate(times):
            ax = fig.add_subplot(grid[r, c])
            field = fields[f'{model}_{t}_slice']
            show_slice(ax, np.clip(field, 1e-3, 1), pore[:, middle] & np.isfinite(field), cmap='magma', norm=norm)
            if r == 0:
                ax.set_title(f't = {t:g}', fontsize=9)
            if c == 0:
                row_label(ax, name)
            if model != 'voxel':
                write_error(ax, result['err'][model][f'L2_vox_{t}'], decimals=0)
    bar = fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap='magma'), cax=fig.add_subplot(grid[:, len(times)]))
    bar.set_label('concentration $c$ (inlet $c = 1$ at top)', fontsize=9)

    for r, (model, title) in enumerate([('voxel', 'voxels, t = 8000'), ('dressed', 'dressed balls, t = 8000')]):
        field = np.clip(fields[f'{model}_8000_3d'].astype(np.float32), 1e-3, 1)
        picture = render.field_on_walls(pore, field, f'diffusion_{model}', 'magma', [1e-3, 1], log=True,
                                        arrow=(-25, 64, 140))
        show_picture(fig.add_subplot(grid[2 * r:2 * r + 2, -1]), picture, title, fontsize=9)
    ax = fig.add_subplot(grid[4, -1])
    ax.axis('off')
    ax.text(0.0, 0.85, NOTE, fontsize=7.5, va='top')
    return save(fig, 'fig07_diffusion_snapshots')


def diffusion_numbers():
    result = load('through_diffusion.json')
    fig = plt.figure(figsize=(12, 7))
    grid = fig.add_gridspec(2, 3, hspace=0.45, wspace=0.32)
    axes = [fig.add_subplot(grid[k // 3, k % 3]) for k in range(6)]
    _outlet_flux(axes[0], result)
    _profiles(axes[1], result)
    _field_errors(axes[2], result)
    _all_crops(axes[3], load('effective_diffusivity.json'), load('pore_network.json'))
    _radius_cap(axes[4], load('radius_cap.json'))
    _finer_image(axes[5], load('upsampling.json'))
    for ax, letter in zip(axes, 'abcdef'):
        panel(ax, letter)
    return save(fig, 'fig08_diffusion_numbers')


def _outlet_flux(ax, result):
    for model in ('voxel', 'LBM', 'dressed', 'graph_cal', 'regions'):
        run = result['models'][model]
        ax.plot(np.array(run['t']) / 1e3, np.array(run['Q']) / 1e3, '--' if model == 'LBM' else '-',
                color=COLOUR[model], lw=2 if model in ('voxel', 'dressed') else 1.2, label=LABEL[model])
    ax.set_xlabel('time (10$^3$, voxel$^2$/D)')
    ax.set_ylabel('cumulative outlet flux (10$^3$ voxels)')
    ax.legend(fontsize=6.5)
    ax.set_title('time-lag curves (Crank 1975)')


def _profiles(ax, result):
    for t, style in ((2000, '-'), (8000, '--')):
        for model in ('voxel', 'LBM', 'dressed', 'graph_cal', 'regions'):
            ax.semilogy(result['profiles'][model][str(t)], style, color=COLOUR[model], lw=1.3,
                        label=LABEL[model] if t == 2000 else None)
    ax.set_ylim(1e-4, 1.2)
    ax.set_xlabel('distance from inlet (voxels)')
    ax.set_ylabel('mean concentration in the layer')
    ax.plot([], [], 'k-', lw=1, label='t = 2000')
    ax.plot([], [], 'k--', lw=1, label='t = 8000')
    ax.legend(fontsize=6.3, loc='lower left')
    ax.set_title('penetration profiles')


def _field_errors(ax, result):
    times = result['times']
    for model in ('LBM', 'dressed', 'graph_cal', 'regions'):
        errors = result['err'][model]
        ax.semilogy(times, [errors[f'L2_vox_{t}'] for t in times], 'o-', color=COLOUR[model], label=LABEL[model])
        if model != 'LBM':
            ax.semilogy(times, [errors[f'L2_cell_{t}'] for t in times], 's:', color=COLOUR[model], ms=3)
    ax.plot([], [], 'ko-', ms=3, label='voxelwise')
    ax.plot([], [], 'ks:', ms=3, label='vs cell averages')
    ax.set_xscale('log')
    ax.set_xlabel('time (voxel$^2$/D)')
    ax.set_ylabel('relative $L^2$ difference with the voxels')
    ax.set_ylim(3e-4, 200)
    ax.legend(fontsize=6, loc='upper center', ncol=2)
    ax.set_title('field error decays as the front spreads')


def _all_crops(ax, crops, network):
    cases = [(name, axis, d) for name, crop in crops.items() for axis, d in crop['axes'].items()]
    reference = np.array([d['VGA'] for _, _, d in cases])
    models = [('dressed', 'dressed', 'o', 'dressed balls'), ('graph', 'graph', 's', 'ball graph (raw)'),
              ('regions_raw', 'regions', 'd', 'skeleton regions (raw, α = 1)')]
    for key, colour, marker, label in models:
        ax.semilogy([d[key] for _, _, d in cases] / reference, marker, color=COLOUR[colour], ms=4, label=label)
    pnm = [network.get(name + axis, {}).get('Deff', np.nan) for name, axis, _ in cases]
    ax.semilogy(pnm / reference, '^', color=COLOUR['PNM'], ms=4, label='pore network (SNOW2)')
    ax.axhline(1, color='k', lw=0.8)
    limits = np.cumsum([0] + [len(crop['axes']) for crop in crops.values()])
    for x in limits[1:-1]:
        ax.axvline(x - 0.5, color='0.88', lw=0.6, zorder=0)
    ax.set_xticks((limits[:-1] + limits[1:] - 1) / 2, list(crops))
    ax.set_xlabel(f'crop (one point per percolating axis, {len(cases)} cases)')
    ax.set_ylabel('$D_{eff}$ / voxel $D_{eff}$')
    ax.set_ylim(0.05, 30)
    ax.legend(fontsize=6.5, loc='lower right')
    ax.set_title('effective diffusivity, all crops and axes')


def _radius_cap(ax, runs):
    n_voxels = runs.pop('voxel')['n']
    caps = list(runs)
    cells = np.array([runs[c]['n'] for c in caps]) / 1e3
    error = 100 * np.array([runs[c]['err'] for c in caps])
    ax.plot(cells, error, 'o-', color=COLOUR['dressed'])
    for k in {0, len(caps) - 1, int(error.argmax())}:
        cap = '∞' if float(caps[k]) > 1e8 else f'{float(caps[k]):g}'
        ax.annotate(f'$r_{{max}}$={cap}', (cells[k], error[k]), fontsize=6.5, xytext=(3, 3),
                    textcoords='offset points')
    ax.axhline(0, color='k', lw=0.8)
    ax.set_xlabel('cells (10$^3$); voxels: %d k' % (n_voxels / 1e3))
    ax.set_ylabel('$D_{eff}$ error vs voxels (%)')
    ax.set_title('capping radii refines the cells\nbut the error levels off')


def _finer_image(ax, runs):
    crops, factors = 'AGD', (1, 2)
    for crop, marker, shift in zip(crops, 'os^', (-5, 0, 5)):
        error = [100 * runs[f'{crop}{s}']['err_dressed'] for s in factors]
        ax.plot(factors, error, marker + '-', color=COLOUR['dressed'], ms=6)
        ax.annotate(f'crop {crop}', (2, error[1]), xytext=(6, shift), textcoords='offset points',
                    fontsize=6.8, va='center')

    def mean(value):
        return [np.mean([value(runs[f'{c}{s}']) for c in crops]) for s in factors]

    sin = mean(lambda r: r['faces']['sin_mean_w'])
    voxels = mean(lambda r: r['n_vox'] / r['n_cells'])
    error = mean(lambda r: 100 * r['err_dressed'])
    ax.text(0.04, 0.96, f'mean sin θ of the interfaces: {sin[0]:.3f} → {sin[1]:.3f}\n'
                        f'pore voxels per cell: {voxels[0]:.1f} → {voxels[1]:.1f}',
            transform=ax.transAxes, fontsize=6.8, va='top')
    ax.axhline(0, color='k', lw=0.8)
    ax.set_xticks(factors, ['24 µm', '12 µm\n(upsampled ×2)'])
    ax.set_xlim(0.8, 2.35)
    ax.set_ylim(-10, 1)
    ax.set_xlabel('voxel size')
    ax.set_ylabel('$D_{eff}$ error of the dressed balls (%)')
    ax.set_title(f'refining the image: dressed error\n{error[0]:.1f}% → {error[1]:.1f}% '
                 f'(mean of {len(crops)} crops)')
