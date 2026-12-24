"""Pore-network baseline: SNOW2 extraction (PoreSpy) and OpenPNM, flow and diffusion along axis 0.

These two packages need older versions of other libraries, so they live in their own environment
(requirements-pore-network.txt).
"""
import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components


def network_properties(pore, border=3):
    """Permeability and effective diffusivity, in voxel units."""
    import openpnm as op
    import porespy as ps
    op.Workspace().clear()
    snow = ps.networks.snow2(pore, voxel_size=1, boundary_width=[border, 0, 0])
    net = op.io.network_from_porespy(snow.network)
    # keep the pores connected to both faces
    a, b = net['throat.conns'].T
    links = sp.coo_matrix((np.ones(len(a)), (a, b)), shape=(net.Np, net.Np))
    cluster = connected_components(links, directed=False)[1]
    spanning = np.intersect1d(cluster[net.pores('xmin')], cluster[net.pores('xmax')])
    drop = np.flatnonzero(~np.isin(cluster, spanning))
    if len(drop):
        op.topotools.trim(network=net, pores=drop)
    # standard shapes, with the inscribed diameters measured by SNOW2
    net.add_model_collection(op.models.collections.geometry.spheres_and_cylinders)
    for name in ('pore.diameter', 'throat.diameter'):
        for model in (name + '@all', name):
            if model in net.models:
                del net.models[model]
    pores = np.array(net['pore.inscribed_diameter'], float)
    throats = np.array(net['throat.inscribed_diameter'], float)
    a, b = net['throat.conns'].T
    missing = ~np.isfinite(pores) | (pores <= 0)
    if missing.any():
        largest = np.zeros(net.Np)
        np.maximum.at(largest, a, throats)
        np.maximum.at(largest, b, throats)
        pores[missing] = largest[missing]
    net['pore.diameter'] = pores
    net['throat.diameter'] = np.minimum(throats, 0.99 * np.minimum(pores[a], pores[b]))
    net.regenerate_models()

    fluid = op.phase.Phase(network=net)
    fluid['pore.viscosity'] = 1.0
    fluid['pore.diffusivity'] = 1.0
    fluid.add_model_collection(op.models.collections.physics.basic)
    fluid.regenerate_models()
    inlet, outlet = net.pores('xmin'), net.pores('xmax')
    scale = (pore.shape[0] + border) / np.prod(pore.shape[1:])
    result = {}
    for name, algorithm in (('K', op.algorithms.StokesFlow),
                            ('Deff', op.algorithms.FickianDiffusion)):
        problem = algorithm(network=net, phase=fluid)
        problem.set_value_BC(pores=inlet, values=1.0)
        problem.set_value_BC(pores=outlet, values=0.0)
        problem.run()
        result[name] = float(abs(problem.rate(pores=inlet)[0]) * scale)
    return dict(result, n_pores=int(net.Np), n_throats=int(net.Nt))
