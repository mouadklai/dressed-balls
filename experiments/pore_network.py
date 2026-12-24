"""Permeability and diffusivity of the soil crops with a classical pore network.

Writes pore_network.json (Figures 8d, 9e and 16). ~5 min. It needs PoreSpy and OpenPNM, in their
own environment: see requirements-pore-network.txt.
"""
import numpy as np

from dressed_balls.images import soil_crop, spanning_cluster
from dressed_balls.pore_network import network_properties

from .common import SOIL_CROPS, load, save, timed


def main():
    results = load('pore_network.json')
    for crop in SOIL_CROPS:
        pore = soil_crop(crop)
        for axis in range(3):
            cluster = spanning_cluster(pore, axis)
            if f'{crop}{axis}' in results or not cluster.any():
                continue
            try:
                result, seconds = timed(network_properties, np.ascontiguousarray(np.moveaxis(cluster, axis, 0)))
                result['t'] = seconds
            except Exception as error:      # the extraction can fail when a throat is too thin
                result = dict(failed=str(error)[:200])
            results[f'{crop}{axis}'] = result
            save('pore_network.json', results)
            print(crop, axis, result)


if __name__ == '__main__':
    main()
