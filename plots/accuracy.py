"""Figures 5, 6, 16 and 17: where the error comes from, and what the method costs."""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch
from matplotlib.ticker import NullFormatter
from scipy.optimize import curve_fit

from .style import (BLUE, COLOUR, GREEN, LIGHT_BLUE, ORANGE, PINK, PURPLE, RED, light_grid, load, panel,
                    plain_ticks, save)


# ---------------------------------------------------------------- Figure 5

SAMPLES = {'soil_C_r1': 'BF soil, crop C', 'soil_A_r1': 'BF soil, crop A', 'soil_D_r1': 'BF soil, crop D',
           'soil_G_r1': 'BF soil, crop G', 'benth_LR_000_r1': 'Benth. 6 µm, block 1, $r_{min}$ = 1',
           'benth_HR_000_r1': 'Benth. 2 µm, block 1, $r_{min}$ = 1', 'benth_HR_000_r2': 'block 1, $r_{min}$ = 2',
           'benth_HR_000_r3': 'block 1, $r_{min}$ = 3', 'benth_HR_111_r1': 'Benth. 2 µm, block 2, $r_{min}$ = 1',
           'benth_HR_111_r2': 'block 2, $r_{min}$ = 2', 'benth_HR_111_r3': 'block 2, $r_{min}$ = 3'}
CLASSES = [('radical', 'radical', RED), ('mixed', 'mixed', PINK), ('gap', 'gap', PURPLE),
           ('corrected', 'corrected', '#000000'), ('inlet box', 'inlet box', BLUE),
           ('outlet box', 'outlet box', LIGHT_BLUE)]
MECHANISMS = [('sub-face gradient variation', 'sub-face variation of the gradient', '#bdbdbd'),
              ('misalignment (Prop. 3)', 'misalignment of face and centres', BLUE),
              ('two-point difference', 'two-point difference', ORANGE),
              ('box faces', 'box faces (inlet + outlet)', LIGHT_BLUE)]
AREA_RULES = [('implemented max(S.n, |Sigma|/3)', r'$\max(\mathbf{S}\cdot\mathbf{n},|\Sigma|/3)$ (used)', 'o', RED),
              ('no correction (S.n > 0)', r'$\mathbf{S}\cdot\mathbf{n}$ (no correction)', 'x', '#000000'),
              ('|S|', r'$|\mathbf{S}|$', 's', BLUE), ('|Sigma| counted', r'$|\Sigma|$ (counted)', '^', GREEN)]


def error_budget():
    budget = load('error_budget.json')
    for case in budget.values():
        ends = case['contrib_rel']
        case['mech_rel']['box faces'] = ends['inlet box'] + ends['outlet box']
    y = np.arange(len(budget))[::-1]
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.8), sharey=True, gridspec_kw=dict(width_ratios=[1.25, 1, 1]))
    _contributions(axes[0], budget, y, 'contrib_rel', CLASSES, '(a) error by interface class')
    _contributions(axes[1], budget, y, 'mech_rel', MECHANISMS, '(b) error by mechanism')
    axes[0].set_yticks(y, [SAMPLES[case] for case in budget])

    ax = axes[2]
    for key, label, marker, colour in AREA_RULES:
        ax.plot([100 * case['D_rules_rel'][key] for case in budget.values()], y, marker, color=colour, ms=5.5,
                mfc=colour if marker == 'x' else 'none', label=label)
    ax.axvline(0, color='k', lw=0.6)
    ax.set_xscale('symlog', linthresh=3)
    ax.set_xlim(-15, 45)
    ax.set_xticks([-10, -3, 0, 3, 10, 30], ['−10', '−3', '0', '3', '10', '30'])
    ax.set_title('(c) interface area rule', loc='left')
    ax.set_xlabel(r'$D_{\mathrm{eff}}$ error against voxels (%)')
    ax.legend(fontsize=7, loc='upper center', bbox_to_anchor=(0.5, -0.16), ncol=2)
    for ax in axes:
        ax.grid(axis='x', color='#e6e6e6', lw=0.6)
        ax.set_axisbelow(True)
    fig.tight_layout()
    return save(fig, 'fig05_error_budget')


def _contributions(ax, budget, y, field, parts, title):
    """Stacked bars: negative parts to the left of zero, positive parts to the right."""
    for yi, case in zip(y, budget.values()):
        left = right = 0.0
        for key, _, colour in parts:
            # the stored number is how much D_eff would rise if this part were exact
            value = -100 * case[field].get(key, 0.0)
            ax.barh(yi, value, left=left if value < 0 else right, color=colour, height=0.7, edgecolor='white',
                    linewidth=0.6)
            if value < 0:
                left += value
            else:
                right += value
        ax.plot(100 * case['err'], yi, 'k|', ms=11, mew=1.6)
    ax.axvline(0, color='k', lw=0.6)
    ax.set_title(title, loc='left')
    ax.set_xlabel(r'contribution to the $D_{\mathrm{eff}}$ error (%)')
    handles = [Patch(color=colour, label=label) for _, label, colour in parts]
    handles.append(plt.Line2D([], [], color='k', marker='|', ls='', ms=10, mew=1.6, label='total error'))
    ax.legend(handles=handles, loc='upper center', bbox_to_anchor=(0.45, -0.16), ncol=3, fontsize=7)
    ax.set_xlim(-11.5, 1.5)


# ---------------------------------------------------------------- Figure 6

SHAPES = {'tube': ('straight tube', '#4d4d4d'), 'SC': ('SC lattice', BLUE), 'BCC': ('BCC lattice', GREEN),
          'FCC': ('FCC lattice', PURPLE), 'random': ('random pack', RED)}


def resolution():
    fig, axes = plt.subplots(2, 3, figsize=(12.5, 7.2))
    axes = axes.ravel()
    runs = load('resolution_diffusion.json').values()
    fine, scaled = {}, {}       # smallest radius of one voxel, or of N/16 voxels
    for shape in SHAPES:
        mine = sorted((r for r in runs if r['tag'].startswith(shape + '_')), key=lambda r: r['N'])
        fine[shape] = [r for r in mine if r['mode'] == 'r1']
        scaled[shape] = [r for r in mine if r['mode'] == 'scaled' and r['n_cells'] >= 10]
    _error_with_resolution(axes[0], fine)
    _mechanisms_with_resolution(axes[1], fine)
    _fixed_cell_size(axes[2], scaled)
    _against_continuum(axes[3], fine)
    runs = load('resolution_flow.json').items()
    flows = {shape: sorted((r for name, r in runs if name.startswith(shape + '_')), key=lambda r: r['N'])
             for shape in SHAPES}
    soil_factor = load('bentheimer_flow.json')['lam_soil']
    _flow_factor(axes[4], flows, soil_factor)
    _flow_error(axes[5], flows, soil_factor)
    for ax in axes:
        light_grid(ax)
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.yaxis.set_minor_formatter(NullFormatter())
    fig.tight_layout()
    return save(fig, 'fig06_resolution')


def _error_with_resolution(ax, runs):
    for shape, (label, colour) in SHAPES.items():
        ax.loglog([r['N'] for r in runs[shape]], [-100 * r['err'] for r in runs[shape]], 'o-', color=colour,
                  ms=4, lw=1.4, label=label)
    trend = np.array([16, 128])
    ax.loglog(trend, 7 * (trend / 16) ** -0.5, ':', color='k', lw=1)
    ax.text(90, 2.2, r'$N^{-1/2}$', fontsize=8)
    ax.set_xlabel('voxels per unit cell $N$')
    ax.set_ylabel(r'$-$error of $D_{\mathrm{eff}}$ against voxels (%)')
    ax.set_title(r'(a) $r_{\min}=1$: error against resolution', loc='left')
    ax.legend(fontsize=7)
    plain_ticks(ax, [16, 32, 64, 128])
    plain_ticks(ax, [1, 2, 5, 10], axis='y')


def _mechanisms_with_resolution(ax, runs):
    for shape in ('SC', 'BCC', 'FCC', 'random'):
        colour, n = SHAPES[shape][1], [r['N'] for r in runs[shape]]
        for key, style, fill in (('misalignment (Prop. 3)', 'o-', colour), ('two-point difference', 's--', 'white')):
            ax.semilogx(n, [100 * r['mech_rel'][key] for r in runs[shape]], style, color=colour, ms=3.5, lw=1.2,
                        mfc=fill)
    ax.plot([], [], 'ko-', ms=3.5, label='misalignment')
    ax.plot([], [], 'ks--', ms=3.5, mfc='white', label='two-point difference')
    plain_ticks(ax, [16, 32, 64, 128])
    ax.set_xlabel('$N$')
    ax.set_ylabel('contribution (%)')
    ax.legend(fontsize=7)
    ax.set_title(r'(b) $r_{\min}=1$: mechanisms (lattices, pack)', loc='left')


def _fixed_cell_size(ax, runs):
    for shape, (_, colour) in SHAPES.items():
        ax.semilogx([r['N'] for r in runs[shape]], [-100 * r['err'] for r in runs[shape]], 'o-', color=colour,
                    ms=4, lw=1.4)
    plain_ticks(ax, [32, 64, 128])
    ax.set_xlabel(r'$N$ ($r_{\min}=N/16$)')
    ax.set_ylabel(r'$-$error of $D_{\mathrm{eff}}$ (%)')
    ax.set_ylim(0, 18)
    ax.set_title(r'(c) cell size fixed in physical units', loc='left')


def _limit(n, d):
    """Value of D for an infinitely fine image, from D(n) = D_inf + c n^-q."""
    try:
        fit, _ = curve_fit(lambda n, limit, c, q: limit + c * n ** -q, n, d, p0=(d[-1], -1, 1), maxfev=20000)
    except RuntimeError:
        return d[-1]
    return fit[0] if 0.6 < fit[2] < 3 else d[-1]


def _against_continuum(ax, runs):
    # the FCC lattice is left out: its throats are thinner than one voxel at N = 16
    for shape in ('SC', 'BCC', 'random'):
        colour = SHAPES[shape][1]
        n = np.array([r['N'] for r in runs[shape]], float)
        voxels = np.array([r['D_vox'] for r in runs[shape]])
        balls = np.array([r['D_dressed'] for r in runs[shape]])
        limit = _limit(n[2:], voxels[2:])
        ax.semilogx(n, voxels / limit, 'o-', color=colour, ms=3.5, lw=1.2)
        ax.semilogx(n, balls / limit, 's--', color=colour, ms=3.5, lw=1.2, mfc='white')
    ax.plot([], [], 'ko-', ms=3.5, label='voxel model')
    ax.plot([], [], 'ks--', ms=3.5, mfc='white', label=r'dressed balls, $r_{\min}=1$')
    ax.axhline(1, color='k', lw=0.6)
    ax.legend(fontsize=7, loc='lower right')
    plain_ticks(ax, [16, 32, 64, 128])
    ax.set_xlabel('$N$')
    ax.set_ylabel(r'$D_{\mathrm{eff}}/D_{\mathrm{eff}}^{\infty}$ (extrapolated voxels)')
    ax.set_title('(d) both models against the continuum', loc='left')


def _flow_factor(ax, flows, soil_factor):
    for shape, (label, colour) in SHAPES.items():
        n = [r['N'] for r in flows[shape]]
        ax.semilogx(n, [r['r1']['lam_self'] for r in flows[shape]], 'o-', color=colour, ms=4, lw=1.4, label=label)
        ax.semilogx(n, [r['K_stokes'] / r['K_vox_darcy'] for r in flows[shape]], 's--', color=colour, ms=3.5,
                    lw=1.0, mfc='white')
    ax.axhline(soil_factor, color='k', ls=':', lw=1)
    ax.text(36, soil_factor - 0.035, r'$\lambda$ learned on the BF soil', fontsize=7)
    ax.axhline(1, color='k', lw=0.6)
    plain_ticks(ax, [16, 24, 32, 48, 64])
    ax.set_xlabel('$N$')
    ax.set_ylabel(r'$\lambda_{\mathrm{self}}=K_{\mathrm{Stokes}}/K_{\mathrm{Darcy},\lambda=1}$')
    ax.plot([], [], 'ks--', ms=3.5, mfc='white', lw=1.0, label='same law on the voxels')
    ax.set_title(r'(e) flow constant, $r_{\min}=1$', loc='left')
    ax.legend(fontsize=7, ncol=2)


def _flow_error(ax, flows, soil_factor):
    for shape, (_, colour) in SHAPES.items():
        ax.semilogx([r['N'] for r in flows[shape]],
                    [100 * (soil_factor / r['r1']['lam_self'] - 1) for r in flows[shape]], 'o-', color=colour,
                    ms=4, lw=1.4)
    tube = flows['tube']
    ax.semilogx([r['N'] for r in tube], [100 * (r['K_stokes'] / r['K_exact'] - 1) for r in tube], 'x:',
                color=SHAPES['tube'][1], ms=5, lw=1)
    ax.plot([], [], 'kx:', label='voxel Stokes against Poiseuille (tube)')
    ax.legend(fontsize=7)
    ax.axhline(0, color='k', lw=0.6)
    plain_ticks(ax, [16, 24, 32, 48, 64])
    ax.set_xlabel('$N$')
    ax.set_ylabel(r'error of $K$ against voxel Stokes (%)')
    ax.set_title(r'(f) permeability with $\lambda$ from the BF soil', loc='left')


# ---------------------------------------------------------------- Figure 16

# model: (name in the figure, colour, shift of the name in points)
POINTS = {'voxel': ('voxels', COLOUR['voxel'], (-5, 4)), 'LBM': ('LBM', COLOUR['LBM'], (-5, 4)),
          'VGA_chol': ('VGA', COLOUR['voxel'], (-5, 5)), 'stokes': ('Stokes', 'k', (4, 2)),
          'morphology': ('voxels', 'k', (4, 2)), 'dressed': ('dressed', RED, (4, 2)),
          'balls_D': ('dressed', RED, (4, 2)), 'S_sub': ('dressed', RED, (4, 2)),
          'dressed_chol': ('dressed', RED, (4, 2)), 'calib': ('Darcy×λ', RED, (5, -3)),
          'S_cell': ('dressed, cell trap.', PINK, (6, 4)), 'balls_T': ('dressed+throat', ORANGE, (4, 2)),
          'throat': ('throat', ORANGE, (4, -9)), 'chareyre': ('hydr. radius', COLOUR['chareyre'], (4, -9)),
          'darcy': ('Darcy', COLOUR['darcy'], (4, 4)), 'graph': ('graph', COLOUR['graph'], (4, 2)),
          'S_graph': ('graph', COLOUR['graph'], (4, 2)), 'graph_HP': ('graph HP', COLOUR['graph'], (4, -6)),
          'graph_cal': ('graph cal.', COLOUR['graph_cal'], (5, -7)), 'PNM': ('PNM', COLOUR['PNM'], (5, 2)),
          'regions': ('regions', COLOUR['regions'], (4, 2))}
OURS = ('dressed', 'balls_D', 'S_sub', 'S_cell', 'dressed_chol', 'calib')


def accuracy_and_cost():
    geometry = load('geometry.json')['C']
    build_time = geometry['t_cover'] + geometry['t_dress']
    problems = {'diffusion': _diffusion_points(), 'flow': _flow_points(), 'transport': _transport_points(),
                'drainage': _drainage_points(), 'decomposition': _decomposition_points()}
    fig, axes = plt.subplots(1, 5, figsize=(13, 3.2), gridspec_kw=dict(wspace=0.45))
    for ax, letter, (problem, points) in zip(axes, 'abcde', problems.items()):
        for model, time, error, *second in points:
            name, colour, shift = POINTS[model]
            ours, error = model in OURS, max(error, 1e-4)
            ax.loglog(time, error, 'o', color=colour, ms=7 if ours else 5, mec='k' if ours else 'none', zorder=3)
            if second and second[0]:
                other = max(second[0], 1e-4)
                ax.loglog(time, other, 's', mfc='none', mec=colour, ms=5, zorder=3)
                ax.plot([time, time], [error, other], ':', color=colour, lw=0.8)
            ax.annotate(name, (time, error), fontsize=6.3, xytext=shift, textcoords='offset points',
                        ha='right' if shift[0] < 0 else 'left')
        ax.axvline(build_time, color=RED, lw=0.8, ls='--', alpha=0.6)
        ax.set_xlabel('wall time (s)')
        ax.set_title(problem)
        panel(ax, letter)
        ax.set_ylim(5e-5, 3)
        ax.set_xlim(0.05, 5000)
        ax.set_xticks([0.1, 1, 10, 100, 1000])
        ax.axhspan(5e-5, 1.2e-4, color='0.92', zorder=0)
        ax.text(0.03, 0.03, 'reference', transform=ax.transAxes, fontsize=6.3, color='0.4')
    axes[0].text(build_time * 1.15, 1.5, 'building the cells\nof crop C (once)', fontsize=5.8, color=RED, va='top')
    axes[0].text(0.06, 2.2e-4, '● field L2, t = 8000\n□ outlet flux, end', fontsize=5.8, color='0.3')
    axes[0].set_ylabel('error vs fine-scale reference')
    return save(fig, 'fig16_accuracy_cost')


# each function below returns a list of (model, wall time, error)

def _diffusion_points():
    result = load('through_diffusion.json')
    runs, exact = result['models'], result['models']['voxel']['Q'][-1]
    points = [('voxel', runs['voxel']['wall'], 0)]
    for model in ('LBM', 'dressed', 'graph_cal', 'graph', 'regions'):
        points.append((model, runs[model]['wall'], result['err'][model]['L2_vox_8000'],
                       abs(runs[model]['Q'][-1] / exact - 1)))
    return points


def _flow_points():
    crops = load('flow.json')
    shown = next(r for r in crops if r['sample'] == 'C')
    points = [('stokes', shown['t_stokes'], 0)]
    for model in ('throat', 'chareyre', 'darcy', 'calib', 'graph_HP', 'PNM'):
        points.append((model, shown[f't_{model}'], np.mean([abs(r[f'err_{model}']) for r in crops])))
    return points


def _transport_points():
    curves = load('transport.json')['C']['curves']['10']
    stokes = next(r['t_stokes'] for r in load('flow.json') if r['sample'] == 'C')
    time = {model: t['t_factor'] + t['t_steps'] for model, t in curves['timing'].items()}
    return [('voxel', time['voxel'] + stokes, 0)] + [(m, time[m], curves[f'L1_{m}']) for m in ('balls_D', 'balls_T')]


def _drainage_points():
    crop = load('drainage.json')['C']
    return [('morphology', crop['t_vox'], 0), ('S_sub', crop['t_subcell'], crop['mae_sub']),
            ('S_cell', crop['t_cell'], crop['mae_cell']), ('S_graph', crop['t_graph'], crop['mae_graph_notrap'])]


def _decomposition_points():
    runs = load('decomposition.json')
    exact = runs['LBM']['tot'][-1][4]
    return [(model, run['wall'], abs(run['tot'][-1][4] / exact - 1)) for model, run in runs.items()]


# ---------------------------------------------------------------- Figure 17

STAGES = [('geometry', 'geometry', '#7f7f7f'), ('assembly', 'assembly', '#c7c7c7'),
          ('setup', 'factorisation / AMG setup (steady)', BLUE), ('solve', 'steady solve', LIGHT_BLUE),
          ('setup_transient', 'factorisation / AMG setup (transient)', ORANGE),
          ('steps', '100 implicit steps', '#ffbb78')]
IMAGES = [('soil_C_128', 'BF soil, crop C ($128^3$)', RED), ('benth_HR_block_225', 'Bentheimer $225^3$', BLUE),
          ('soil_full_512', 'BF soil, whole ($512^3$)', None)]


def benchmark():
    runs = load('benchmark.json')
    rows = []
    for image, label, _ in IMAGES:
        if f'{image}_voxel' in runs:
            rows.append((f'{label}, voxels', runs[f'{image}_voxel']))
        for r in (1, 2, 3):
            if f'{image}_dressed_r{r}' in runs:
                rows.append((f'{label}, dressed $r_{{\\min}}={r}$', runs[f'{image}_dressed_r{r}']))
    y = np.arange(len(rows))[::-1]
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 0.42 * len(rows) + 1.6),
                             gridspec_kw=dict(width_ratios=[1.5, 0.8, 1.0]))
    ax = axes[0]
    total = np.zeros(len(rows))
    for stage, label, colour in STAGES:
        seconds = np.array([run[stage]['s'] for _, run in rows])
        ax.barh(y, seconds, left=total, color=colour, height=0.7, edgecolor='white', linewidth=0.5, label=label)
        total += seconds
    for yi, t, (_, run) in zip(y, total, rows):
        ax.text(t * 1.05, yi, f'{t:.0f} s, n = {run["n"]:,}', va='center', fontsize=7)
    ax.set_xscale('log')
    ax.set_xlim(0.5, 2e7)
    ax.set_yticks(y, [label for label, _ in rows])
    ax.set_xlabel('cumulative wall time (s), log scale')
    ax.set_title('(a) time by stage (one steady solve + one transient run)', loc='left')
    ax.legend(fontsize=6.5, loc='center right')

    ax = axes[1]
    ax.barh(y, [max(run[stage]['peak_GB'] for stage, _, _ in STAGES) for _, run in rows], color=PURPLE, height=0.6)
    ax.set_yticks(y, [])
    ax.set_xlabel('peak resident memory (GB)')
    ax.set_title('(b) memory', loc='left')

    _repeated_runs(axes[2], runs)
    for ax in axes:
        light_grid(ax, axis='x')
    light_grid(axes[2])
    fig.tight_layout()
    return save(fig, 'fig17_benchmark')


def _repeated_runs(ax, runs):
    repeats = np.array([1, 3, 10, 30, 100, 300, 1000])
    for image, label, colour in IMAGES[:2]:
        for model, name, line in (('voxel', 'voxel', ':'), ('dressed_r1', 'dressed $r_{min}$=1', '-'),
                                  ('dressed_r2', 'dressed $r_{min}$=2', '--')):
            if f'{image}_{model}' not in runs:
                continue
            seconds = {stage: runs[f'{image}_{model}'][stage]['s'] for stage, _, _ in STAGES}
            once = seconds['geometry'] + seconds['assembly']
            each = seconds['setup_transient'] + seconds['steps']
            ax.loglog(repeats, once + repeats * each, line, color=colour, lw=1.4, label=f'{label}, {name}')
    ax.set_xlabel('number of transient runs (100 steps each)')
    ax.set_ylabel('total wall time (s)')
    ax.set_title('(c) repeated simulations, geometry built once', loc='left')
    ax.legend(fontsize=6.5)
