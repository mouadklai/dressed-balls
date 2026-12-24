"""The figures of the paper, drawn from the files in results/.

    python -m plots             all the figures
    python -m plots 9 12        only these ones
"""
from .accuracy import accuracy_and_cost, benchmark, error_budget, resolution
from .decomposition import decomposition_numbers, decomposition_snapshots, robustness
from .diffusion import diffusion_numbers, diffusion_snapshots
from .drainage import drainage
from .flow import flow
from .method import covering, dressed_3d, dressed_slices, theory_checks
from .overview import overview
from .sandstone import sandstone_accuracy, sandstone_transient, whole_sandstone
from .transport import breakthrough, transport_snapshots

# Figure 1 is assembled from pictures made for Figures 3b, 7, 9, 10, 12 and 13
FIGURES = {'2': covering, '3a': dressed_slices, '3b': dressed_3d, '4': theory_checks, '5': error_budget,
           '6': resolution, '7': diffusion_snapshots, '8': diffusion_numbers, '9': flow,
           '10': transport_snapshots, '11': breakthrough, '12': drainage, '13': decomposition_snapshots,
           '14': decomposition_numbers, '15': robustness, '16': accuracy_and_cost, '17': benchmark,
           '18': sandstone_accuracy, '19': sandstone_transient, '20': whole_sandstone, '1': overview}
