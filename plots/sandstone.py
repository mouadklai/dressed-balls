"""Figures 18 to 20: Bentheimer sandstone at 6 um and 2 um."""
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

from . import render
from .style import load, panel, row_label, save, show_cells, show_picture, show_slice, write_error

DARCY = 0.9869              # um^2
VOXEL = {'LR': 6, 'HR': 2}  # um
COLOUR = {'LR_r1': '#9467bd', 'LR_r2': '#c5b0d5', 'HR_r1': '#d62728', 'HR_r2': '#ff7f0e', 'HR_r3': '#2ca02c',
          'HR_r4': '#17becf', 'LR_voxel': '#7f7f7f', 'HR_voxel': '#222222', 'throat': '#bcbd22'}
LABEL = {'HR_voxel': '2 µm voxels (reference)', 'LR_voxel': '6 µm voxels',
         **{f'{key}_r{r}': f'{um} µm, r$_{{min}}$ = {r}' for key, um in VOXEL.items() for r in (1, 2, 3, 4)}}


def short_number(n):
    return f'{n / 1e3:.0f} k' if n >= 1e4 else f'{n:.0f}'


# ---------------------------------------------------------------- Figure 18

def sandstone_accuracy():
    slices, blocks = load('bentheimer_slices.npz'), load('bentheimer_diffusion.json')
    fig = plt.figure(figsize=(12.5, 7.0))
    top = fig.add_gridspec(1, 6, top=0.92, bottom=0.67, wspace=0.08)
    bottom = fig.add_gridspec(1, 3, top=0.58, bottom=0.085, wspace=0.38)
    axes = [fig.add_subplot(top[0, k]) for k in range(6)] + [fig.add_subplot(bottom[k]) for k in range(3)]
    for ax, key, title in ((axes[0], 'LR', '6 µm image\n(75$^3$ block)'),
                           (axes[1], 'HR', '2 µm image\n(same 225$^3$ block)')):
        ax.imshow(slices[f'grey_{key}'], cmap='gray', interpolation='nearest')
        ax.axis('off')
        ax.set_title(title)
    for ax, key, r in zip(axes[2:6], ('HR', 'HR', 'HR', 'LR'), (1, 2, 3, 1)):
        show_cells(ax, slices[f'cells_{key}_r{r}'], slices[f'pore_{key}'])
        ax.set_title(f'{VOXEL[key]} µm cells, r$_{{min}}$ = {r}\n'
                     f'{slices[f"compression_{key}_r{r}"]:.0f} voxels per cell')
    _compression(axes[6], blocks, load('effective_diffusivity.json'))
    _against_fine_image(axes[7], blocks)
    _sandstone_flow(axes[8], load('bentheimer_flow.json'))
    for ax, letter in zip(axes, 'abcdefghi'):
        panel(ax, letter)
        if letter in 'abcdef':
            ax.title.set_fontsize(8)
    return save(fig, 'fig18_bentheimer')


def _compression(ax, blocks, soil):
    for key, r in (('LR', 1), ('LR', 2), ('HR', 1), ('HR', 2), ('HR', 3), ('HR', 4)):
        runs = [(b[key]['n_vox'], b[key][f'r{r}']) for b in blocks.values()]
        ax.loglog([n / run['n'] for n, run in runs], [100 * abs(run['err']) for _, run in runs], 'o',
                  color=COLOUR[f'{key}_r{r}'], ms=4, alpha=0.8, label=LABEL[f'{key}_r{r}'])
    runs = [d for crop in soil.values() for d in crop['axes'].values()]
    ax.loglog([d['n_VGA'] / d['n_dressed'] for d in runs], [100 * abs(d['dressed'] / d['VGA'] - 1) for d in runs],
              'x', color='0.35', ms=4, label='BF soil, 24 µm, r$_{min}$ = 1')
    ax.set_xlabel('pore voxels per cell (compression)')
    ax.set_ylabel('|D$_{eff}$ error| vs voxels, same image (%)')
    ax.set_ylim(1, 90)
    ax.legend(fontsize=6.3, loc='upper center', ncol=3, columnspacing=0.8, handletextpad=0.2)
    ax.set_title('compression vs accuracy, all blocks and axes')


def _cloud(ax, position, values, colour, opacity=0.8):
    """Points of one model, with their mean."""
    shift = np.random.default_rng(position).uniform(-0.15, 0.15, len(values))
    ax.plot(position + shift, values, 'o', color=colour, ms=3.5, alpha=opacity)
    ax.plot([position - 0.3, position + 0.3], [np.mean(values)] * 2, 'k-', lw=1.5)


def _against_fine_image(ax, blocks):
    models = [('LR', 'voxel'), ('LR', 'r1'), ('HR', 'r1'), ('HR', 'r2'), ('HR', 'r3'), ('HR', 'r4')]
    for k, (key, cells) in enumerate(models):
        runs = [b[key] for b in blocks.values()]
        if cells == 'voxel':
            errors, sizes = [r['voxel_err_truth'] for r in runs], [r['n_vox'] for r in runs]
        else:
            errors, sizes = [r[cells]['err_truth'] for r in runs], [r[cells]['n'] for r in runs]
        _cloud(ax, k, 100 * np.array(errors), COLOUR[f'{key}_{cells}'])
        ax.text(k, 10, short_number(np.mean(sizes)), ha='center', fontsize=6.5, color='0.3')
    ax.axhline(0, color='k', lw=0.8)
    ax.set_xticks(range(len(models)), ['6 µm\nvoxels', '6 µm\nr$_{min}$=1', '2 µm\nr$_{min}$=1',
                                       '2 µm\nr$_{min}$=2', '2 µm\nr$_{min}$=3', '2 µm\nr$_{min}$=4'], fontsize=7)
    ax.set_ylabel('D$_{eff}$ error vs 2 µm voxels (%)')
    ax.set_ylim(-25, 12)
    ax.set_title('scan finer, then coarsen (numbers: unknowns)')


def _sandstone_flow(ax, result):
    blocks, factor = result['blocks'].values(), result['lam_soil']
    exact = np.array([b['HR']['K_stokes_D'] for b in blocks])
    models = [('LR', 'voxel', None), ('LR', 'r1', 'darcy'), ('HR', 'r1', 'darcy'), ('HR', 'r2', 'darcy'),
              ('HR', 'r3', 'darcy'), ('HR', 'r1', 'throat')]
    for k, (key, cells, law) in enumerate(models):
        to_darcy = VOXEL[key] ** 2 / DARCY
        if cells == 'voxel':
            permeability, sizes = [b[key]['K_stokes_D'] for b in blocks], [b[key]['n_vox'] for b in blocks]
        else:
            permeability = [b[key][cells][f'K_{law}'] * to_darcy * (factor if law == 'darcy' else 1) for b in blocks]
            sizes = [b[key][cells]['n'] for b in blocks]
        colour = COLOUR['throat' if law == 'throat' else f'{key}_{cells}']
        _cloud(ax, k, 100 * (permeability / exact - 1), colour, opacity=1)
        ax.text(k, 128, short_number(np.mean(sizes)), ha='center', fontsize=6.5, color='0.3')
    ax.axhline(0, color='k', lw=0.8)
    ax.set_xticks(range(len(models)), ['6 µm\nvoxels', '6 µm\nr$_{min}$=1', '2 µm\nr$_{min}$=1',
                                       '2 µm\nr$_{min}$=2', '2 µm\nr$_{min}$=3', '2 µm\nthroat law'], fontsize=6.5)
    ax.set_ylim(-100, 140)
    ax.set_ylabel('permeability error vs 2 µm voxel Stokes (%)')
    ax.set_title(f'flow: λ = {factor:.2f} learned on the BF soil, not refitted')


# ---------------------------------------------------------------- Figure 19

def sandstone_transient():
    result, fields = load('bentheimer_transient.json'), load('bentheimer_transient_fields.npz')
    rows, times = ['HR_voxel', 'HR_r1', 'HR_r2', 'HR_r3', 'LR_voxel', 'LR_r1'], result['times']
    norm = mpl.colors.LogNorm(1e-3, 1)
    fig = plt.figure(figsize=(12.5, 10.5))
    grid = fig.add_gridspec(len(rows), len(times), left=0.13, right=0.60, top=0.95, bottom=0.10, wspace=0.05,
                            hspace=0.08)
    for r, model in enumerate(rows):
        pore = fields['maskH' if model.startswith('HR') else 'maskL']
        for c, t in enumerate(times):
            ax = fig.add_subplot(grid[r, c])
            field = fields[f'{model}_{t}']
            show_slice(ax, np.clip(field, 1e-3, 1), pore & np.isfinite(field), cmap='magma', norm=norm)
            if r == 0:
                ax.set_title(f't = {t:g}', fontsize=9)
            if c == 0:
                row_label(ax, f'{LABEL[model]}\n{short_number(result["models"][model]["n"])} unknowns',
                          fontsize=7.5)
            if model != 'HR_voxel':
                write_error(ax, result['err'][model][str(t)])
    bar = fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap='magma'), cax=fig.add_axes([0.20, 0.055, 0.34, 0.012]),
                       orientation='horizontal')
    bar.set_label('concentration (c = 1 on the inlet face, top of each slice)', fontsize=8)
    fig.text(0.015, 0.965, 'a', fontweight='bold', fontsize=11)

    ax = fig.add_axes([0.70, 0.59, 0.28, 0.35])
    for model in rows[1:]:
        ax.loglog(times, [100 * result['err'][model][str(t)] for t in times], 'o-', color=COLOUR[model],
                  label=LABEL[model])
    ax.set_xlabel('time ((2 µm)$^2$/D)')
    ax.set_ylabel('relative L2 difference with\nthe 2 µm voxels (%)')
    ax.set_yticks([2, 5, 10, 20], ['2', '5', '10', '20'])
    ax.yaxis.set_minor_formatter(mpl.ticker.NullFormatter())
    ax.legend(fontsize=7)
    ax.set_title('field error')
    panel(ax, 'b')

    ax = fig.add_axes([0.70, 0.10, 0.28, 0.35])
    for model in rows:
        run, fine = result['models'][model], model == 'HR_voxel'
        volume = 27 if model.startswith('LR') else 1        # one 6 um voxel holds 27 voxels of 2 um
        ax.plot(np.array(run['t']) / 1e3, volume * np.array(run['Q']) / 1e3, '--' if fine else '-',
                color=COLOUR[model], lw=2.2 if fine else 1.2, zorder=3 if fine else 2, label=LABEL[model])
    ax.set_xlabel('time (10$^3$ (2 µm)$^2$/D)')
    ax.set_ylabel('cumulative outlet flux (10$^3$ (2 µm)$^3$)')
    ax.legend(fontsize=6.5, loc='upper left')
    ax.set_title('time-lag curves')
    panel(ax, 'c')
    return save(fig, 'fig19_bentheimer_transient')


# ---------------------------------------------------------------- Figure 20

def whole_sandstone():
    result, fields = load('bentheimer_whole.json'), load('bentheimer_whole_fields.npz')
    fine, coarse, pore = result['HR'], result['LR'], fields['mask_ds']
    fig = plt.figure(figsize=(12.5, 4.9))
    grid = fig.add_gridspec(2, 4, width_ratios=[1.3, 1.3, 1, 1], hspace=0.5, wspace=0.3, top=0.92, bottom=0.12,
                            left=0.02, right=0.98)
    for column, injected in enumerate((0.5, 1.0)):
        field = fields[f'c_{injected}_3d'].astype(np.float32)
        picture = render.field_on_walls(pore, field, f'sandstone_{injected}', 'viridis', [0, 1])
        ax = fig.add_subplot(grid[:, column])
        show_picture(ax, picture, f'{injected:g} pore volume injected, Pe = {fine["Pe"]}')
        panel(ax, 'ab'[column])
    scale = mpl.cm.ScalarMappable(norm=mpl.colors.Normalize(0, 1), cmap='viridis')
    bar = fig.colorbar(scale, cax=fig.add_axes([0.14, 0.07, 0.30, 0.025]), orientation='horizontal')
    bar.set_label('tracer concentration (inlet face on the right)', fontsize=8)

    ax = fig.add_subplot(grid[0, 2:4])
    ax.plot(fine['pv'], fine['btc'], color=COLOUR['HR_r2'], lw=2)
    ax.set_xlabel('pore volumes injected')
    ax.set_ylabel('outlet concentration')
    ax.set_title('breakthrough, whole 2 µm volume')
    panel(ax, 'c')
    ax = fig.add_subplot(grid[1, 2:4])
    ax.axis('off')
    ax.text(0, 1, _summary(fine, coarse), fontsize=8, va='top')
    panel(ax, 'd')
    return save(fig, 'fig20_bentheimer_whole')


def _summary(fine, coarse):
    diffusivity = ', '.join(f'{d:.4f}' for d in fine['deff_dressed'])
    return (f'2 µm volume, 675$^3$ voxels (1.35 mm), {fine["n_vox"] / 1e6:.0f} M pore voxels\n'
            f'dressed balls, r$_{{min}}$ = {fine["rmin"]}: {fine["n_cells"] / 1e3:.0f} k cells '
            f'({fine["n_vox"] / fine["n_cells"]:.0f} voxels per cell)\n'
            f'cells built in {(fine["t_cover"] + fine["t_dress"]) / 60:.0f} min '
            f'(peak memory {fine["rss_build"]:.1f} GB)\n'
            f'D$_{{eff}}$/D along $x_0$, $x_1$, $x_2$: {diffusivity}\n'
            f'permeability along $x_0$: {fine["K_D"]:.2f} D (laboratory, whole core: {fine["K_lab_D"]:.2f} D)\n'
            f'transport: factorisation {fine["t_factor_tr"]:.0f} s, 400 steps {fine["t_steps_tr"]:.0f} s\n'
            f'6 µm volume along $x_0$: D$_{{eff}}$/D {coarse["deff_voxel"]:.4f} (voxels), '
            f'{coarse["deff_dressed"]:.4f} (dressed),\n'
            f'    permeability {coarse["K_dressed_D"]:.2f} D (dressed, {coarse["n_cells"] / 1e3:.0f} k cells)')
