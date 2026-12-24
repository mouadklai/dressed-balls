# Finite volumes on dressed balls

**Simulating what happens inside the pores of a soil or a rock, directly from its 3D image, with far
fewer unknowns than voxels.**

![From the image to the applications](figures/fig01_overview.png)

This repository contains the code, the results and the figures of the paper

> M. Klai, *Finite volumes on dressed balls: a geometry-first method for transport, flow, drainage and
> reactions in complex pore spaces*, 2026. arXiv link: *to be added*

> **Coming soon: a Python package.** It will build the dressed-ball finite volumes from a 3D image of any
> porous medium and run a range of problems on it, such as diffusion, flow, transport, drainage and
> microbial decomposition. Until then, this repository holds the research code of the paper.

## The idea in one minute

An X-ray scanner gives a 3D picture of a soil or a rock, made of small cubes called **voxels**. Water,
nutrients and microbes live in the empty part, the **pores**. The usual way to simulate them is to solve
equations with one unknown in every pore voxel. That is accurate, but an image easily has millions of them.

Here the pores are first filled with **balls**, as large as possible, and every ball is then *dressed* with
the pore voxels around it. The result is a small number of cells that still fit the real shape of the pores.

![The four steps of the construction](figures/fig03a_dressed_slices.png)

1. **Cover** the pores with the largest balls that fit.
2. **Split** the balls where they overlap, along the flat plane between two balls.
3. **Dress** them: the voxels left between the balls join the nearest one. Every pore voxel now belongs to
   exactly one cell.
4. **Connect** the cells: what flows from one cell to the next depends on the area they share and on the
   distance between their centres, both measured on the image.

The same block of soil, as balls (left) and as dressed cells (right):

![Balls and dressed cells in 3D](figures/fig03b_dressed_3d.png)

## What it can simulate

| Problem | In plain words | Compared with | Result in the paper |
|---|---|---|---|
| Diffusion | a substance spreading in still water | one unknown per voxel | effective diffusivity typically 3–10 % too low |
| Flow | water pushed slowly through the pores | Stokes equations on the voxels | permeability within 11 %, with one constant learned on the soil |
| Transport | a tracer carried by the flow | the same on the voxels | outlet concentration within 0.02 on average (scale 0 to 1) |
| Drainage | air replacing water | invasion of the voxels | saturation within 0.04 on average |
| Decomposition | microbes eating organic matter and breathing CO₂ | lattice Boltzmann | CO₂ after two days within 1 % |

**Fewer unknowns.** There are about 7 voxels per cell in the soil (voxels of 24 µm), and up to a thousand in
the sandstone scanned at 2 µm. In the example below, the two days of decomposition took 166 s on the dressed
balls and 2893 s with the lattice Boltzmann method, on the same laptop.

![Microbial decomposition in the soil](figures/fig13_decomposition_snapshots.png)

*Dissolved organic matter around bacterial hot-spots (pink circles) during two days: yellow = intact, dark
blue = consumed. The third row is this method. The numbers are differences with the first row.*

**A larger case.** A tracer crossing a whole sandstone sample with 66 million pore voxels, on 229 000 cells:

![Tracer in the Bentheimer sandstone](figures/fig20_bentheimer_whole.png)

**Its limits.** Diffusion is slightly underestimated, and a finer image reduces this error only slowly. The
constant used for the flow works for the soil and the sandstone, but not for idealised shapes such as regular
packs of spheres. Building the cells takes time, so the gain comes from long or repeated simulations, not
from a single small one. The paper measures all of this (Figures 5, 6, 16 and 17).

## Try it

You need Python 3.11 or later and a C compiler ([Build Tools for Visual
Studio](https://visualstudio.microsoft.com/visual-cpp-build-tools/) on Windows, `gcc` on Linux).
In a terminal, inside this folder:

```
pip install -r requirements.txt
python setup.py build_ext --inplace
```

If Windows answers "Unable to find a compatible Visual Studio installation", open the *x64 Native Tools Command
Prompt* from the Start menu, go to this folder, and type:

```
set DISTUTILS_USE_SDK=1
python setup.py build_ext --inplace
```

A first example, on a piece of soil that is already in the repository:

```python
import numpy as np
import dressed_balls as db

pore = np.load('results/crop_C_covering.npz')['pore']   # 3D array, True in the pores

balls = db.cover_with_balls(pore)
cells = db.dressed_cells(pore, balls)
print(pore.sum(), 'pore voxels become', cells.n, 'cells')

print('effective diffusivity:', db.effective_diffusivity(cells, pore.shape))
```

Any 3D array of booleans, with `True` in the pores, can take the place of `pore`.

## Reproduce the figures

Open **[reproduce_figures.ipynb](reproduce_figures.ipynb)** and run all the cells: it draws the 20 figures of
the paper in a few minutes, from the results stored in `results/`. No image has to be downloaded.
Without a notebook, `python -m plots` does the same.

To compute the results again, download the images (next section) and run the scripts of `experiments/`, or set
`RECOMPUTE = True` in the notebook. The whole set takes about 11 hours on a laptop with 16 threads and 32 GB
of memory. Each script can also be run alone:

| Figures | Script | Time |
|---|---|---|
| 1, 18 (pictures of the images) | `python -m experiments.image_slices` | 2 min |
| 2, 3, 4 | `python -m experiments.geometry` | 20 s |
| 2f | `python -m experiments.scaling` | 1 h |
| 5 | `python -m experiments.error_budget` | 9 min |
| 6 | `python -m experiments.resolution` | 20 min |
| 7, 8 | `python -m experiments.diffusion` | 35 min |
| 8d, 9e (pore network) | `python -m experiments.pore_network` | 5 min |
| 9 | `python -m experiments.flow` | 10 min |
| 10, 11 | `python -m experiments.transport` | 8 min |
| 12 | `python -m experiments.drainage` | 4 min |
| 13, 14 | `python -m experiments.decomposition` | 1 h 30 min |
| 15 | `python -m experiments.decomposition_robustness` | 2 h |
| 16 | drawn from the results above | |
| 17 | `python -m experiments.benchmark` | 3 h |
| 18, 19, 20 | `python -m experiments.bentheimer` | 4 h |

The scripts skip what is already in `results/`. To start from nothing without losing the stored results, set
the environment variable `DRESSED_BALLS_RESULTS` to an empty folder. The pore-network comparison needs its own
Python environment, described in `requirements-pore-network.txt`.

**Where the stored results come from.** They were computed on the author's laptop on 23 December 2026, with an
earlier and longer version of these scripts; the computing times quoted in the paper are from that run. The
scripts were then rewritten to be easier to read, and run again on 24 December 2026:

- the experiments behind Figures 2 to 12, except the timing of Figure 2f and the pore network, were run again
  in full and give the same results: to rounding error for diffusion, drainage and geometry, and to small
  differences from the iterative Stokes solver for flow and transport, invisible in the figures;
- the two days of decomposition (Figure 13) were run again for the dressed balls, and the sandstone results
  (Figures 18 and 20) on a few blocks and on the 6 µm image, with the same agreement;
- the longest runs were not repeated: the other models of Figures 13 and 14, Figures 15, 17 and 19, and the
  rest of the sandstone.

## The images

They are too large for this repository. Put the files in `data/`:

| File | What it is | Where |
|---|---|---|
| `im.tif` | Bullion Field soil: an **undisturbed** sandy loam, 512³ voxels of 24 µm | [Kaggle](https://www.kaggle.com/datasets/mouadklai/threed-image-sandy-loam-soil/data) |
| `biomasse` | positions of the bacterial hot-spots in this soil | same page |
| `Core1_Subvol1_HR_filtered.tif` | Bentheimer sandstone, 675³ voxels of 2 µm | [Zenodo 5542624](https://doi.org/10.5281/zenodo.5542624) (CC BY 4.0) |
| `Core1_Subvol1_LR_filtered.tif` | the same sandstone, 225³ voxels of 6 µm | same page |

## What is in the folder

```
dressed_balls/            the method
    covering.py               cover the pores with balls, give each voxel to a ball
    cells.py                  volumes, areas and distances of the cells
    diffusion.py              steady and transient diffusion
    flow.py                   permeability and slow flow
    transport.py              a tracer carried by the flow
    drainage.py               air invading the water
    microbes.py               microbial decomposition
    stokes.py                 reference: Stokes flow on the voxels
    lattice_boltzmann.py      reference: diffusion with lattice Boltzmann
    pore_network.py           comparison: classical pore network
    images.py  solvers.py  kernels.pyx     images, linear systems, fast loops
experiments/              the computations of the paper, one script per topic
plots/                    the figures, one function per figure
results/                  the numbers behind the figures
figures/                  the figures
reproduce_figures.ipynb   all of them, with short explanations
```

A good place to start reading is `cover_with_balls` in `dressed_balls/covering.py`, then `dressed_cells` in
`dressed_balls/cells.py`: these two functions are the method.

## Author contributions

M. Klai conceived the study and the idea of using the balls as finite-volume control volumes, building on his
earlier work on ball and voxel models of soil. He developed the original ball-based representation and its
first implementation, provided the soil image, chose the physical problems and the experiments, directed the
development of the method, and decided the content of the paper. He verified the code, the results and the
text, and takes full responsibility for them.

## Use of AI tools

Claude (Anthropic) was used under the author's direction to develop and reorganise the code from the author's
implementation, to run numerical experiments, to prepare the figures, to draft, condense and edit the text,
and to search the literature and check citations.

## Citation and licence

If this work is useful to you, please cite the paper (see `CITATION.cff`). The code is under the
[MIT licence](LICENSE). The images keep the licences of their own pages.
