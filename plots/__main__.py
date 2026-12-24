import sys

import matplotlib

matplotlib.use('Agg')

from . import FIGURES  # noqa: E402  (the backend must be chosen first)

for number in sys.argv[1:] or FIGURES:
    print('Figure', number, flush=True)
    FIGURES[number]()
