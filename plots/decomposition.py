"""Figures 13 to 15: microbes consuming the dissolved organic matter (DOM) of the soil."""
import matplotlib.pyplot as plt
import numpy as np

from . import render
from .style import (COLOUR, GREEN, RED, light_grid, load, panel, plain_ticks, row_label, save, show_picture,
                    show_slice, write_error)

BIOMASS, CO2 = 0, 4         # columns of the carbon pools
MODELS = {'LBM': ('LBM (reference)', COLOUR['LBM']), 'VGA_chol': ('VGA (voxel graph)', COLOUR['voxel']),
          'dressed_chol': ('dressed balls (this work)', COLOUR['dressed']),
          'graph_cal': ('ball graph, D calibrated', COLOUR['graph_cal']),
          'graph': ('ball graph, raw', COLOUR['graph']),
          'regions': ('skeleton regions (α = 0.35)', COLOUR['regions'])}
NOTE = '''Crop S: 128$^3$ voxels, 525 bacterial
hot-spots, 416 898 pore voxels.
DOM uniform at t = 0, consumed by the colonies
(Monod uptake), resupplied by diffusion.
Numbers: relative L2 difference with LBM
on the slice.'''


def decomposition_snapshots():
    rows = ['LBM', 'VGA_chol', 'dressed_chol', 'graph_cal', 'regions']
    times = {0.01: '15 min', 0.1: '2.4 h', 0.5: '12 h', 2.0: '2 days'}
    fields = {model: load(f'decomposition_{model}.npz') for model in rows}
    reference = fields['LBM']
    pore, z, spots = reference['mask'], int(reference['zslice']), reference['hotspots']
    near = spots[np.abs(spots[:, 0] - z) <= 2]
    initial = reference['dom_0.0'][pore[z]].mean()

    fig = plt.figure(figsize=(12.5, 9.6))
    grid = fig.add_gridspec(len(rows), len(times) + 3, wspace=0.06, hspace=0.08,
                            width_ratios=[1] * len(times) + [0.06, 0.32, 1.5])
    for r, model in enumerate(rows):
        for c, (t, title) in enumerate(times.items()):
            ax = fig.add_subplot(grid[r, c])
            dom, exact = fields[model][f'dom_{t}'], reference[f'dom_{t}']
            image = show_slice(ax, dom / initial, pore[z] & np.isfinite(dom), cmap='cividis', vmin=0, vmax=1)
            ax.plot(near[:, 2], near[:, 1], 'o', mfc='none', mec='#e7298a', ms=3.2, mew=0.7)
            if model != 'LBM':
                write_error(ax, np.linalg.norm((dom - exact)[pore[z]]) / np.linalg.norm(exact[pore[z]]))
            if r == 0:
                ax.set_title(title, fontsize=9)
            if c == 0:
                row_label(ax, MODELS[model][0].replace(' (', '\n('), fontsize=8)
    bar = fig.colorbar(image, cax=fig.add_subplot(grid[:, len(times)]))
    bar.set_label('DOM / initial DOM (circles: hot-spots within ±2 slices)', fontsize=9)
    for r, model in enumerate(('LBM', 'dressed_chol')):
        field = fields[model]['dom3d_0.1'].astype(np.float32) / initial
        picture = render.field_on_walls(pore, field, f'decomposition_{model}', 'cividis', [0, 1])
        name = MODELS[model][0].split(' (')[0]
        show_picture(fig.add_subplot(grid[2 * r:2 * r + 2, -1]), picture, f'{name}, 2.4 h: DOM on the pore walls')
    ax = fig.add_subplot(grid[4, -1])
    ax.axis('off')
    ax.text(0, 0.9, NOTE, fontsize=7.5, va='top')
    return save(fig, 'fig13_decomposition_snapshots')


def decomposition_numbers():
    runs = load('decomposition.json')
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.3), gridspec_kw=dict(wspace=0.4))
    for ax, pool, title in ((axes[0], BIOMASS, 'microbial biomass (µg)'), (axes[1], CO2, 'CO$_2$ produced (µg)')):
        for model, (label, colour) in MODELS.items():
            ax.plot(runs[model]['t'], np.array(runs[model]['tot'])[:, pool], color=colour, label=label,
                    lw=2 if model in ('LBM', 'dressed_chol') else 1.2, ls='--' if model == 'VGA_chol' else '-')
        ax.set_ylabel(title)
        ax.set_xlabel('time (days)')
    axes[0].legend(fontsize=6.3)
    _final_errors(axes[2], runs)
    _cost(axes[3], runs)
    for ax, letter in zip(axes, 'abcd'):
        panel(ax, letter)
    return save(fig, 'fig14_decomposition_numbers')


def _final(run, pool):
    return run['tot'][-1][pool]


def _final_errors(ax, runs):
    models = [m for m in MODELS if m != 'LBM']
    colours = [MODELS[m][1] for m in models]
    x = np.arange(len(models))
    for shift, pool, label, opacity in ((-0.2, BIOMASS, 'biomass', 0.55), (0.2, CO2, 'CO$_2$', 1)):
        errors = [100 * (_final(runs[m], pool) / _final(runs['LBM'], pool) - 1) for m in models]
        ax.bar(x + shift, errors, 0.4, color=colours, alpha=opacity, label=label)
        for xi, e in zip(x + shift, errors):
            ax.text(xi, e + (0.8 if e >= 0 else -0.8), f'{e:+.1f}', ha='center', fontsize=5.8, rotation=90,
                    va='bottom' if e >= 0 else 'top')
    ax.axhline(0, color='k', lw=0.8)
    ax.set_ylim(-10, 45)
    ax.set_xticks(x, ['VGA', 'dressed', 'graph cal.', 'graph raw', 'regions'], rotation=30, fontsize=7.5)
    ax.set_ylabel('error at 2 days vs LBM (%)')
    ax.legend(fontsize=6.5, loc='upper left')


def _cost(ax, runs):
    for model, (label, colour) in MODELS.items():
        point = runs[model]['n'], runs[model]['wall']
        ax.loglog(*point, 'o', color=colour, ms=6)
        if model == 'graph':
            continue
        name = 'ball graphs (raw, cal.)' if model == 'graph_cal' else label.split(' (')[0]
        left = model in ('VGA_chol', 'LBM', 'graph_cal')
        ax.annotate(name, point, fontsize=6.3, xytext=(-4, 5) if left else (5, -2),
                    textcoords='offset points', ha='right' if left else 'left')
    ax.set_xlabel('unknowns')
    ax.set_ylabel('wall time, 2 days (s)')
    ax.set_xlim(200, 3e6)


# ---------------------------------------------------------------- Figure 15

def robustness():
    runs, baseline = load('decomposition_robustness.json'), load('decomposition.json')
    # the baseline has a time step of 30 s and the nominal uptake rate
    runs['dressed_dt30'] = runs['dressed_vdom1'] = baseline['dressed_chol']
    runs['VGA_dt30'] = runs['VGA_vdom1'] = baseline['VGA_chol']
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.8))
    _time_step(axes[0], runs, baseline['LBM'])
    _uptake_rate(axes[1], runs)
    _summary(axes[2], runs)
    for ax in axes:
        light_grid(ax)
    fig.tight_layout()
    return save(fig, 'fig15_robustness')


def _time_step(ax, runs, reference):
    for pool, name, colour in ((BIOMASS, 'biomass', GREEN), (CO2, 'CO$_2$', RED)):
        for key, label, steps, style, fill in (
                ('dressed', 'dressed balls', ('7.5', '15', '30', '60', '120'), 'o-', colour),
                ('VGA', 'voxels (VGA)', ('15', '30', '120'), 's--', 'white')):
            error = [100 * (_final(runs[f'{key}_dt{s}'], pool) / _final(reference, pool) - 1) for s in steps]
            ax.semilogx([float(s) for s in steps], error, style, color=colour, mfc=fill, label=f'{label}, {name}')
    ax.axhline(0, color='k', lw=0.6)
    plain_ticks(ax, [7.5, 15, 30, 60, 120])
    ax.set_xlabel('splitting step (s)')
    ax.set_ylabel('error at 2 days against LBM (%)')
    ax.set_title('(a) splitting time step', loc='left')
    ax.legend(fontsize=6.5)


def _uptake_rate(ax, runs):
    cases = [('vdom0.5', r'$v_{DOM}\times0.5$', '#1f77b4', '-'), ('vdom1', r'$v_{DOM}\times1$', '#000000', '-'),
             ('vdom1.5', r'$v_{DOM}\times1.5$', '#ff7f0e', '-'),
             ('dt15', r'$v_{DOM}\times1$, $\Delta t=15$ s', '#000000', ':')]
    for case, label, colour, line in cases:
        balls, voxels = runs[f'dressed_{case}'], runs[f'VGA_{case}']
        t = np.array(balls['t'])
        reference = np.interp(t, voxels['t'], np.array(voxels['tot'])[:, CO2])
        later = t > 0.02
        ratio = np.array(balls['tot'])[later, CO2] / reference[later]
        ax.plot(t[later], 100 * (ratio - 1), line, color=colour, lw=1.5, label=label)
    ax.axhline(0, color='k', lw=0.6)
    ax.set_xlabel('time (days)')
    ax.set_ylabel('CO$_2$, dressed against voxels (%)')
    ax.legend(fontsize=6.5)
    ax.set_title(r'(b) uptake rate $\pm50\%$ and step', loc='left')


def _summary(ax, runs):
    cases = [('baseline', 'dressed_dt30', 'VGA_dt30'),
             (r'$v_{DOM}\times0.5$', 'dressed_vdom0.5', 'VGA_vdom0.5'),
             (r'$v_{DOM}\times1.5$', 'dressed_vdom1.5', 'VGA_vdom1.5'),
             (r'$\Delta t=15$ s', 'dressed_dt15', 'VGA_dt15'), (r'$\Delta t=120$ s', 'dressed_dt120', 'VGA_dt120'),
             (r'$r_{\min}=2$', 'dressed_rmin2', 'VGA_dt30')]
    y = np.arange(len(cases))[::-1]
    for shift, pool, label, colour in ((0.18, BIOMASS, 'biomass', GREEN), (-0.18, CO2, 'CO$_2$', RED)):
        error = [100 * (_final(runs[a], pool) / _final(runs[b], pool) - 1) for _, a, b in cases]
        ax.barh(y + shift, error, height=0.34, color=colour, label=label)
    ax.set_yticks(y, [name for name, _, _ in cases])
    ax.axvline(0, color='k', lw=0.6)
    ax.set_xlabel('dressed balls against voxels, same setting (%)')
    ax.legend(fontsize=7)
    ax.set_title('(c) geometry error under each change', loc='left')
