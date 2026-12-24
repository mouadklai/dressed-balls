"""Time and memory of every stage, on the voxels and on the dressed balls (Figure 17). ~3 h

Writes benchmark.json. The largest case needs about 30 GB of memory.
"""
import os
import platform
import subprocess
import sys
import time
from contextlib import contextmanager

import numpy as np
import scipy.sparse as sp

import dressed_balls as db
from dressed_balls import flow as fl
from dressed_balls.diffusion import cross_section, dirichlet_terms
from dressed_balls.images import sandstone_block, soil_crop, soil_image, spanning_cluster
from dressed_balls.solvers import cholesky, multigrid_cg
from dressed_balls.stokes import solve_stokes

from .common import build_cells, load, save

TIME_STEP, STEPS = 10.0, 100

# a second process reads our memory every 5 ms and answers with the largest value seen
WATCHER = '''
import psutil, sys, threading, time
process, peak = psutil.Process(int(sys.argv[1])), [0]
def watch():
    while True:
        try: peak[0] = max(peak[0], process.memory_info().rss)
        except psutil.Error: return
        time.sleep(0.005)
threading.Thread(target=watch, daemon=True).start()
for line in sys.stdin:
    if line.strip() == 'reset': peak[0] = process.memory_info().rss
    print(peak[0], flush=True)
'''


class Stopwatch:
    """Wall time and peak memory of named stages."""

    def __init__(self):
        self.watcher = subprocess.Popen([sys.executable, '-c', WATCHER, str(os.getpid())], text=True,
                                        stdin=subprocess.PIPE, stdout=subprocess.PIPE)

    def ask(self, question):
        self.watcher.stdin.write(question + '\n')
        self.watcher.stdin.flush()
        return int(self.watcher.stdout.readline())

    @contextmanager
    def stage(self, record, name):
        self.ask('reset')
        start = time.perf_counter()
        yield
        record[name] = dict(s=time.perf_counter() - start, peak_GB=self.ask('peak') / 1024 ** 3)


def factorise(matrix):
    if matrix.shape[0] <= 1_500_000:
        return cholesky(matrix)
    return multigrid_cg(matrix, max_iterations=500)


def diffusion_stages(watch, build, pore):
    """One steady solution and 100 implicit time steps, with the time of each stage."""
    record = {}
    with watch.stage(record, 'geometry'):
        cells = build(pore)
    with watch.stage(record, 'assembly'):
        diagonal, rhs = dirichlet_terms(cells, {'lo0': 1.0, 'hi0': 0.0})
        steady = (cells.laplacian() + sp.diags(diagonal)).tocsc()
        transient = (sp.diags(cells.volume) + TIME_STEP * steady).tocsc()
    with watch.stage(record, 'setup'):
        solve = factorise(steady)
    with watch.stage(record, 'solve'):
        u = solve(rhs)
    with watch.stage(record, 'setup_transient'):
        solve = factorise(transient)
    with watch.stage(record, 'steps'):
        c = np.zeros(cells.n)
        for _ in range(STEPS):
            c = solve(cells.volume * c + TIME_STEP * rhs)
    inlet, trans = cells.boundary['lo0']
    record['n'] = cells.n
    record['D_eff'] = np.sum(trans * (1 - u[inlet])) * pore.shape[0] / cross_section(pore.shape, 0)
    return record, cells


def flow_stages(watch, record, cells, pore):
    with watch.stage(record, 'flow_kloc'):
        k = fl.local_permeability(pore, open_axis=0)
    with watch.stage(record, 'flow_faces'):
        law = fl.poiseuille_law(cells, k)
    with watch.stage(record, 'flow_solve'):
        fl.solve_flow(cells, law, pore.shape)


def main():
    results, watch = load('benchmark.json'), Stopwatch()
    results.setdefault('machine', dict(cpu=platform.processor(), cores=os.cpu_count(),
                                       python=platform.python_version()))
    cases = [('soil_C_128', lambda: soil_crop('C'), [1]),
             ('benth_HR_block_225', lambda: sandstone_block('HR', (0, 0, 0)), [1, 2, 3]),
             ('soil_full_512', soil_image, [1])]
    for name, image, radii in cases:
        pore = spanning_cluster(image())
        # the voxel model of the whole soil (23 million unknowns) is too large
        if f'{name}_voxel' not in results and name != 'soil_full_512':
            results[f'{name}_voxel'], _ = diffusion_stages(watch, db.voxel_cells, pore)
            save('benchmark.json', results)
        for r in radii:
            if f'{name}_dressed_r{r}' not in results:
                record, cells = diffusion_stages(watch, lambda p: build_cells(p, r), pore)
                flow_stages(watch, record, cells, pore)
                results[f'{name}_dressed_r{r}'] = record
                save('benchmark.json', results)
        if name == 'soil_C_128' and f'{name}_stokes' not in results:
            results[f'{name}_stokes'] = {}
            with watch.stage(results[f'{name}_stokes'], 'stokes'):
                solve_stokes(pore)
            save('benchmark.json', results)
        print(name, 'done')


if __name__ == '__main__':
    main()
