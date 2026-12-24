"""Figures 2 to 4: the covering, the dressed cells and the checks of the theory."""
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, Patch
from scipy.ndimage import uniform_filter

from . import render
from .style import (COLOUR, PINK, WATER, draw_ball_sections, load, panel, random_colours, save, show_black,
                    show_cells, show_picture, show_slice)


# ---------------------------------------------------------------- Figure 2

def covering():
    stored = load('crop_C_covering.npz')
    geometry = load('geometry.json')
    crop = geometry['C']
    iterations = crop['iterations']
    ball_iteration = np.repeat([r['it'] for r in iterations], [r['n_new'] for r in iterations])
    colours = mpl.colors.ListedColormap(['#b2182b', '#ef8a62', '#fddbc7', '#d1e5f0', '#67a9cf', '#2166ac'])

    fig = plt.figure(figsize=(12, 7.2))
    grid = fig.add_gridspec(2, 4, height_ratios=[1.15, 1], hspace=0.42, wspace=0.62)
    _covering_3d(fig.add_subplot(grid[0, 0:2]), stored['balls'], ball_iteration, colours)
    _covering_slice(fig.add_subplot(grid[0, 2:4]), stored, ball_iteration, colours)
    _covering_convergence(fig.add_subplot(grid[1, 0]), iterations, crop['n_vox'])
    _ball_sizes(fig.add_subplot(grid[1, 1]), load('crop_C_cells.npz'))
    _voxels_per_cell(fig.add_subplot(grid[1, 2]), geometry)
    _build_time(fig.add_subplot(grid[1, 3]), load('scaling.json'))
    return save(fig, 'fig02_covering')


def _covering_3d(ax, balls, iteration, colours, size=72):
    inside = np.all(balls[:, :3] < size, axis=1)
    scene = render.new_scene((1100, 1000))
    render.add_balls(scene, balls[inside], 14, np.minimum(iteration[inside], 6).astype(float),
                     cmap=colours, clim=[0.5, 6.5], show_scalar_bar=False)
    render.add_frame(scene, (size,) * 3)
    show_picture(ax, render.picture(scene, 'covering', zoom=1.15),
                 f'maximal balls in a {size}$^3$ corner of the crop, coloured by iteration')
    panel(ax, 'a')
    names = [f'iteration {k}' for k in range(1, 6)] + ['iteration ≥ 6']
    ax.legend(handles=[Patch(color=colours(k), label=name) for k, name in enumerate(names)],
              loc='center left', fontsize=7, bbox_to_anchor=(0.9, 0.5))


def _covering_slice(ax, stored, ball_iteration, colours, z=64):
    covered_at, pore = stored['it_img'][z], stored['pore'][z]
    show_slice(ax, np.where(covered_at > 0, np.minimum(covered_at, 6.0), np.nan), pore, cmap=colours,
               vmin=0.5, vmax=6.5)
    never = pore & (covered_at == 0)
    ax.imshow(np.where(never, 1.0, np.nan), cmap=mpl.colors.ListedColormap(['#000000']),
              interpolation='nearest')
    draw_ball_sections(ax, stored['balls'][ball_iteration <= 2], z, ec='k', lw=0.45, alpha=0.8)
    ax.set_xlim(-0.5, 127.5)
    ax.set_ylim(127.5, -0.5)
    ax.set_title('slice $x_0=64$: iteration that covered each voxel\n'
                 '(black: gap voxels never covered; circles: balls of iterations 1–2)')
    panel(ax, 'b')


def _covering_convergence(ax, iterations, n_voxels):
    numbers = [r['it'] for r in iterations]
    uncovered = np.array([n_voxels] + [r['uncovered'] for r in iterations])
    ax.semilogy([0] + numbers, uncovered / n_voxels, 'o-', color='k', ms=3.5)
    ax.set_xlabel('iteration')
    ax.set_ylabel('uncovered pore fraction')
    right = ax.twinx()
    right.bar(numbers, [r['n_new'] for r in iterations], color='#67a9cf', alpha=0.45, width=0.7)
    right.spines['right'].set_visible(True)
    ax.set_zorder(right.get_zorder() + 1)
    ax.patch.set_visible(False)
    ax.set_title('convergence of the covering\n(bars: new balls, right axis)')
    panel(ax, 'c')


def _ball_sizes(ax, cells):
    radius, volume = cells['balls'][:, 3], cells['V']
    limits = [1, 1.01, 1.5, 2, 3, 4, 6, 8, 12]
    names = ['1', '(1,1.5)', '[1.5,2)', '[2,3)', '[3,4)', '[4,6)', '[6,8)', '≥8']
    classes = [(radius >= a) & (radius < b) for a, b in zip(limits[:-1], limits[1:])]
    x = np.arange(len(names))
    ax.bar(x - 0.2, [c.mean() for c in classes], 0.4, color='0.55', label='share of cells')
    ax.bar(x + 0.2, [volume[c].sum() / volume.sum() for c in classes], 0.4, color=COLOUR['dressed'],
           label='share of pore volume')
    ax.set_xticks(x, names, rotation=45, fontsize=7)
    ax.set_xlabel('ball radius (voxels)')
    ax.legend(fontsize=7)
    small, large = np.mean(radius == 1), volume[radius >= 2].sum() / volume.sum()
    ax.set_title(f'{100 * small:.0f}% of balls have r = 1, but\n'
                 f'balls with r ≥ 2 hold {100 * large:.0f}% of the pore')
    panel(ax, 'd')


def _voxels_per_cell(ax, geometry):
    crops = list(geometry)
    ratio = [geometry[c]['n_vox'] / geometry[c]['n_cells'] for c in crops]
    ax.bar(crops, ratio, color=COLOUR['dressed'], alpha=0.85)
    for crop, value in zip(crops, ratio):
        ax.text(crop, value + 0.1, f'{value:.1f}', ha='center', fontsize=7)
    ax.set_ylabel('pore voxels per dressed cell')
    ax.set_xlabel('crop of the Bullion Field soil image')
    ax.set_title('6–7 voxels per cell\nat 24 µm resolution')
    panel(ax, 'e')


def _build_time(ax, scaling):
    runs = [r for r in scaling if 'n_balls' in r and r['n_vox'] > 20000]
    on_voxels = [r for r in runs if 't_solve_vox' in r]
    curves = [(runs, 't_cover', 'o-', 'k', 'covering (skeleton + EDT + selection)'),
              (runs, 't_cells', 's-', COLOUR['dressed'], 'dressing (power labels + faces)'),
              (runs, 't_solve_balls', '^-', '#2166ac', 'one steady solve, AMG-CG'),
              (on_voxels, 't_solve_vox', 'v--', '0.5', 'same solve on voxels')]
    for rows, key, style, colour, label in curves:
        ax.loglog([r['n_vox'] for r in rows], [r[key] for r in rows], style, color=colour, ms=3.5, label=label)
    ax.set_xlabel('pore voxels (crop of 64$^3$ … whole 512$^3$ image)')
    ax.set_ylabel('wall time (s)')
    ax.legend(fontsize=6, loc='upper left', bbox_to_anchor=(-0.02, 1.02))
    ax.set_ylim(0.05, 3e5)
    whole = runs[-1]
    ax.set_title(f'whole 512$^3$ image:\n{whole["n_balls"] / 1e6:.1f} M cells in '
                 f'{(whole["t_cover"] + whole["t_cells"]) / 60:.0f} min')
    panel(ax, 'f')


# ---------------------------------------------------------------- Figure 3

def dressed_slices(width=56):
    cells = load('crop_C_cells.npz')
    labels, centres, edges = cells['labels'], cells['centers'], cells['edges']
    z, y0, x0 = _most_porous_window(labels >= 0, width)
    window = (z, slice(y0, y0 + width), slice(x0, x0 + width))
    cell, pore, in_ball = labels[window], labels[window] >= 0, cells['inball'][window]

    fig, axes = plt.subplots(1, 4, figsize=(12, 3.4))
    ax = axes[0]
    show_slice(ax, np.ones(pore.shape), pore, cmap=mpl.colors.ListedColormap([WATER]))
    draw_ball_sections(ax, cells['balls'] - [0, y0, x0, 0], z, ec='#08306b', lw=0.7)
    ax.set_title('1. maximal balls (sections)')

    ax = axes[1]
    show_cells(ax, cell, pore & in_ball, seed=3)
    show_black(ax, pore & ~in_ball)
    ax.set_title('2. power (Laguerre) split of the balls\n(black: gap voxels outside every ball)')

    show_cells(axes[2], cell, pore, seed=3)
    axes[2].set_title('3. dressed cells: gaps joined by\ngeodesic growth, exact partition')

    ax = axes[3]
    show_cells(ax, cell, pore, seed=3)
    shown = (np.abs(centres[:, 0] - z) <= 1.5) & np.all(
        (centres[:, 1:] >= (y0, x0)) & (centres[:, 1:] < (y0 + width, x0 + width)), axis=1)
    y, x = centres[:, 1] - y0, centres[:, 2] - x0
    for i, j in edges[shown[edges].all(1)]:
        ax.plot([x[i], x[j]], [y[i], y[j]], '-', color='k', lw=0.5)
    ax.plot(x[shown], y[shown], 'o', ms=2.2, color='k')
    ax.set_title('4. cell points = ball centres;\nfluxes along centre lines')
    for ax, letter in zip(axes, 'abcd'):
        ax.set_xlim(-0.5, width - 0.5)
        ax.set_ylim(width - 0.5, -0.5)
        panel(ax, letter)
    return save(fig, 'fig03a_dressed_slices')


def _most_porous_window(pore, width):
    best = (-1, None)
    half = width // 2
    for z in range(32, 97, 4):
        porosity = uniform_filter(pore[z].astype(float), width, mode='constant')
        porosity = porosity[half:-half + 1, half:-half + 1]
        y, x = np.unravel_index(porosity.argmax(), porosity.shape)
        if porosity[y, x] > best[0]:
            best = (porosity[y, x], (z, y, x))
    return best[1]


def dressed_3d(size=40):
    import pyvista as pv
    cells = load('crop_C_cells.npz')
    labels, balls = cells['labels'], cells['balls']
    half = size // 2
    porosity = uniform_filter((labels >= 0).astype(float), size, mode='constant')
    porosity = porosity[(slice(half, -half),) * 3]
    corner = np.array(np.unravel_index(porosity.argmax(), porosity.shape))
    block = labels[tuple(slice(c, c + size) for c in corner)]

    inside = np.all((balls[:, :3] >= corner) & (balls[:, :3] < corner + size), axis=1)
    shown = balls[inside] - [*(corner - 0.5), 0]
    scene = render.new_scene((1100, 1000))
    render.add_balls(scene, shown, 16, shown[:, 3], cmap='viridis', log_scale=True, scalar_bar_args=dict(
        title='ball radius (voxels)', vertical=False, position_x=0.2, position_y=0.04, width=0.6,
        height=0.06, title_font_size=26, label_font_size=22, fmt='%.0f'))
    render.add_frame(scene, block.shape)
    ball_picture = render.picture(scene, 'balls', zoom=1.1)

    grid = pv.ImageData(dimensions=np.array(block.shape) + 1)
    shuffled = np.random.default_rng(5).permutation(labels.max() + 2)
    colour = np.where(block >= 0, shuffled[np.maximum(block, 0)] % 4096, -1)
    grid.cell_data['cell'] = colour.ravel(order='F').astype(float)
    scene = render.new_scene((1100, 1000))
    scene.add_mesh(grid.threshold(-0.5, scalars='cell'), scalars='cell', cmap=random_colours(4096, 2),
                   show_scalar_bar=False)
    render.add_frame(scene, block.shape)
    cell_picture = render.picture(scene, 'cells', zoom=1.1)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6))
    show_picture(axes[0], ball_picture, f'maximal balls of a {size}$^3$ block')
    show_picture(axes[1], cell_picture, 'the same block: dressed cells (one colour per cell)')
    panel(axes[0], 'a')
    panel(axes[1], 'b')
    return save(fig, 'fig03b_dressed_3d')


# ---------------------------------------------------------------- Figure 4

def theory_checks():
    cells = load('crop_C_cells.npz')
    fig = plt.figure(figsize=(12, 3.5))
    grid = fig.add_gridspec(1, 4, wspace=0.35)
    axes = [fig.add_subplot(grid[k]) for k in range(4)]
    _radical_plane(axes[0])
    _misalignment(axes[1], cells)
    _separation(axes[2], cells)
    _staircase(axes[3], load('geometry.json'))
    for ax, letter in zip(axes, 'abcd'):
        panel(ax, letter)
    return save(fig, 'fig04_theory_checks')


def _radical_plane(ax):
    """Sketch of two overlapping balls and of the plane that separates their cells."""
    ci, ri, blue = np.array([0.0, 0.0]), 3.2, '#2166ac'
    cj, rj, red = np.array([4.6, 1.6]), 2.4, '#b2182b'
    d = np.linalg.norm(cj - ci)
    normal = (cj - ci) / d
    tangent = np.array([-normal[1], normal[0]])
    hi = (d ** 2 + ri ** 2 - rj ** 2) / (2 * d)
    middle, half = ci + hi * normal, np.sqrt(ri ** 2 - hi ** 2)
    for centre, radius, colour in ((ci, ri, blue), (cj, rj, red)):
        ax.add_patch(Circle(centre, radius, fc=colour, alpha=0.12, ec=colour, lw=1.2))
        ax.plot(*centre, 'o', color=colour, ms=4)
    for length, style, width in ((1.7 * half, '--', 1), (half, '-', 2.2)):
        ax.plot(*np.array([middle - length * tangent, middle + length * tangent]).T, style, color='k', lw=width)
    ax.annotate('', xy=cj, xytext=ci, arrowprops=dict(arrowstyle='->', lw=0.8, color='0.3'))
    ax.text(*(0.5 * (ci + cj) + 0.35 * tangent), '$d_{ij}$', fontsize=8)
    ax.text(*(middle + 1.75 * half * tangent + [0.1, 0]), 'radical plane\n$\\pi_i=\\pi_j$', fontsize=7.5)
    ax.text(*(ci - [0.6, 0.9]), '$\\mathbf{c}_i, r_i$', fontsize=8, color=blue)
    ax.text(*(cj + [0.1, -0.8]), '$\\mathbf{c}_j, r_j$', fontsize=8, color=red)
    for x in np.arange(-3.5, 8.5, 1.0):         # voxel grid
        ax.axvline(x, color='0.88', lw=0.4, zorder=0)
        ax.axhline(x - 2, color='0.88', lw=0.4, zorder=0)
    ax.set_aspect('equal')
    ax.set_xlim(-3.8, 7.5)
    ax.set_ylim(-3.8, 4.6)
    ax.axis('off')
    ax.set_title('the radical plane cuts the\nsegment between centres\n($h_i,h_j>0$)')


def _misalignment(ax, cells):
    sizes = np.array([1, 2, 4, 8, 16, 32, 128])
    x = np.sqrt(sizes[:-1] * sizes[1:])

    def mean_by_size(sin, count):
        classes = [(count >= a) & (count < b) for a, b in zip(sizes[:-1], sizes[1:])]
        return [sin[c].mean() if c.sum() >= 20 else np.nan for c in classes]

    sin, count, radical = cells['sin'], cells['count'], cells['radical'] >= 0.999
    ax.semilogx(x, mean_by_size(sin[radical], count[radical]), 'o-', color=COLOUR['dressed'],
                label='dressed, radical interfaces')
    ax.semilogx(x, mean_by_size(sin[~radical], count[~radical]), 's--', color=PINK,
                label='dressed, mixed and gap interfaces')
    ax.semilogx(x, mean_by_size(cells['rsin'], cells['rcount']), '^-', color=COLOUR['regions'],
                label='skeleton regions')
    trend = np.geomspace(1.5, 40, 50)
    ax.semilogx(trend, 0.62 / np.sqrt(trend), ':', color='0.4',
                label='$\\propto |\\Sigma_{ij}|^{-1/2}$ (perimeter/area)')
    ax.set_xticks(x, ['1', '2–3', '4–7', '8–15', '16–31', '≥32'])
    ax.minorticks_off()
    ax.set_xlabel('interface size $|\\Sigma_{ij}|$ (voxel faces)')
    ax.set_ylabel('mean $\\sin\\theta_{ij}$ (consistency defect)')
    ax.legend(fontsize=6.5, loc='upper right')
    ax.set_ylim(0, 0.85)
    ax.set_title('the defect is a staircase effect\nthat shrinks with interface size')


def _separation(ax, cells):
    i, j = cells['edges'].T
    centre, r = cells['centers'], cells['balls'][:, 3]
    d = np.linalg.norm(centre[i] - centre[j], axis=1)
    h = (d ** 2 + r[i] ** 2 - r[j] ** 2) / (2 * d)
    h = np.minimum(h, d - h)
    separation = d / np.maximum(r[i], r[j])
    bins = np.linspace(0, 3, 61)
    ax.hist(separation, bins=bins, color='0.5', alpha=0.8, label='$d_{ij}/\\max(r_i,r_j)$')
    ax.hist(h / d * 2, bins=bins, color=COLOUR['dressed'], alpha=0.55, label='$2\\min(h_i,h_j)/d_{ij}$')
    ax.axvline(1, color='k', lw=0.8, ls=':')
    ax.set_yscale('log')
    ax.set_xlabel('ratio')
    ax.set_ylabel('interfaces')
    ax.legend(fontsize=6.8, loc='upper right')
    ax.set_title('Prop. 2: no centre in another ball\n'
                 f'(min $d/\\max r$ = {separation.min():.2f}, min $h/d$ = {(h / d).min():.2f})')


def _staircase(ax, geometry):
    crops = list(geometry)
    x = np.arange(len(crops))
    for shift, key, model, label in ((-0.2, 'faces_all', 'dressed', 'dressed cells'),
                                     (0.2, 'regions_faces', 'regions', 'skeleton regions')):
        ax.bar(x + shift, [geometry[c][key]['staircase_factor'] for c in crops], 0.4,
               color=COLOUR[model], label=label)
    ax.axhline(1.5, color='k', ls=':', lw=0.8)
    ax.text(-0.4, 1.52, 'random plane: 3/2', fontsize=7)
    ax.set_xticks(x, crops)
    ax.set_ylim(1, 1.65)
    ax.set_xlabel('crop')
    ax.set_ylabel('counted / vector area')
    ax.legend(fontsize=6.8, loc='lower right')
    ax.set_title('counting voxel faces overestimates\nareas by 30–50%')
