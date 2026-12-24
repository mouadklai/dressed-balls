"""The run of decomposition.py with other time steps, uptake rates and ball sizes (Figure 15). ~2 h

Writes decomposition_robustness.json
"""
import dressed_balls as db
from dressed_balls.images import hotspots, soil_crop
from dressed_balls.microbes import RATES, Decomposition

from .common import build_cells, load, save

# name: (dressed balls or voxels, smallest radius, time step in seconds, factor on the uptake rate)
VARIANTS = {'dressed_dt15': ('dressed', 1, 15, 1.0), 'dressed_dt60': ('dressed', 1, 60, 1.0),
            'dressed_dt120': ('dressed', 1, 120, 1.0), 'dressed_rmin2': ('dressed', 2, 30, 1.0),
            'dressed_vdom0.5': ('dressed', 1, 30, 0.5), 'dressed_vdom1.5': ('dressed', 1, 30, 1.5),
            'VGA_dt120': ('voxels', 1, 120, 1.0), 'VGA_vdom0.5': ('voxels', 1, 30, 0.5),
            'VGA_vdom1.5': ('voxels', 1, 30, 1.5), 'dressed_dt7.5': ('dressed', 1, 7.5, 1.0),
            'VGA_dt15': ('voxels', 1, 15, 1.0)}


def main():
    pore, (positions, bacteria) = soil_crop('S'), hotspots('S')
    results = load('decomposition_robustness.json')
    for name, (model, min_radius, dt, factor) in VARIANTS.items():
        if name in results:
            continue
        cells = build_cells(pore, min_radius) if model == 'dressed' else db.voxel_cells(pore)
        rates = dict(RATES, v_dom=RATES['v_dom'] * factor)
        substeps = max(1, round(70 * dt / 30))
        simulation = Decomposition(cells, positions, bacteria, rates=rates)
        curves, _ = simulation.run(days=2.0, dt_seconds=dt, substeps=substeps)
        results[name] = dict(curves, n=cells.n, spots_used=simulation.spots_used, spots_lost=simulation.spots_lost,
                             dt_s=dt, nsub=substeps, vdom=rates['v_dom'])
        save('decomposition_robustness.json', results)
        print(name, '%.0f s' % curves['wall'])


if __name__ == '__main__':
    main()
