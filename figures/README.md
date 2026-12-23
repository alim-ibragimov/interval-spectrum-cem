# Cross-entropy sampling for boundary points of spectral sets of interval matrices

Code and data for the paper

> A. Ibragimov, O. Fozilov, B. Yusupov, D. Ashurova, J. Samandarov.
> *Cross-entropy sampling for boundary points of spectral sets of real interval matrices.*
> Submitted to *Numerical Algorithms*, 2026.

**Authors**

- Alimzhan Ibragimov (corresponding author), Navoi State University, Navoi, Uzbekistan
- Orifjon Fozilov, Navoi State Mining and Technological University, Navoi, Uzbekistan
- Bakhodir Yusupov, Institute of Information and Communication Technologies and Military Communications, Tashkent, Uzbekistan
- Dilfuza Ashurova, Navoi State University, Navoi, Uzbekistan
- Javlon Samandarov, Uzbekistan State World Languages University, Tashkent, Uzbekistan

Questions about the code: Alimzhan Ibragimov, alim-ibragimov@mail.ru, or open an issue in this repository.

For a real interval matrix **A** = [A_c − A_Δ, A_c + A_Δ], the code computes:

- an **inner approximation** of the spectral set Λ(**A**). This is a set of eigenvalues of concrete matrices from the family, found by:
  - uniform Monte Carlo;
  - vertex Monte Carlo;
  - the cross-entropy method (CEM) over sign matrices, run separately for each direction θ of the complex plane. It is followed by sign refinement (SIGN) based on eigenvalue sensitivities and by continuous refinement (L-BFGS-B) inside the intervals.
- **outer bounds** (rectangles that contain the whole set): Rohn (1998), and Hladík (2013) with the exact Hertz formula for symmetric interval matrices.

Every point of the inner approximation is an eigenvalue of a matrix from **A**, computed in floating point. The method does not certify that the true boundary has been reached; the outer bounds show how large the remaining gap can be.

## Installation

Python 3.10 or newer.

```
pip install -r requirements.txt
```

## Quick start

The easiest way to enter your own matrix is in `src/interval_eig_mc.py` (variables `A` and `B` at the top of the file). Each entry is either `[lower, upper]` or a number:

```python
A = [
    [[-3, -2], [4, 5], [4, 6], [-1, 1.5]],
    [[-4, -3], [-4, -3], [-4, -3], [1, 2]],
    [[-5, -4], [2, 3], [-5, -4], [-1, 0]],
    [[-1, 0.1], [0, 1], [1, 2], [-4, 2.5]],
]
```

`B` is used for the generalised problem A x = λ B x; leave it as the identity for the standard problem.

```
python src/interval_eig_mc.py
```

The program saves `fig1_components.png`, `fig2_methods.png` and `report_4x4.json` in the current folder.

From your own code:

```python
import numpy as np
from interval_spectrum_mc import cem_boundary_polished
from outer_bounds import hladik_box

Ac = ...   # centre, n×n numpy array
AD = ...   # radius, n×n numpy array (non-negative)
points, cloud, n_evals = cem_boundary_polished(Ac, AD)   # inner approximation
box = hladik_box(Ac, AD, method="hertz")                 # (Re_min, Re_max, Im_min, Im_max)
```

## Contents

| File | Purpose |
|---|---|
| `src/interval_spectrum_mc.py` | Uniform and vertex Monte Carlo, CEM, sign and continuous refinement |
| `src/cem_core.py` | The algorithm with switchable components (CEM / SIGN / L-BFGS-B) used for the ablation study |
| `src/outer_bounds.py` | Outer bounds of Rohn and Hladík (`rohn` and `hertz` variants) |
| `src/interval_eig_mc.py` | Input in "interval or number" format, generalised problem, spectral components, figures |
| `scripts/benchmarks.py` | Benchmark Examples A–C from the literature, Fig. `fig4_benchmarks.png` |
| `scripts/mizukoshi_compare.py` | Comparison with Mizukoshi et al. (2026), Examples D and E; includes full enumeration of 2²⁵ vertices (about 3 min) |
| `scripts/polish_check.py` | CEM over vertices versus CEM with continuous refinement on all benchmark examples |
| `scripts/interior_check.py` | Check that the maximum of Im λ in Example D lies inside the intervals |
| `scripts/exampleD_ridge.py` | Example D in detail: vertex versus interior maximum, 1D slices, set of maximisers, `fig_exampleD.png` |
| `scripts/gradient_check.py` | Finite-difference check of the analytic eigenvalue gradient |
| `scripts/revision_series_job.py` | Main series: 200 random matrices × 5 seeds, ablation variants A–F and baselines (about 16 min on 2 cores) |
| `scripts/revision_sensitivity_job.py` | One-at-a-time sensitivity to the CEM parameters K, M, I, ρ, α (about 5 min) |
| `scripts/revision_summary.py` | Statistics tables and `fig_ablation.png` from the two runs above |
| `scripts/experiments.py`, `scripts/plot_experiments.py` | First, smaller series of 40 matrices (original submission), `fig3_experiments.png` |
| `results/` | Results of all computations used in the paper |
| `figures/` | Figures produced by the scripts |

Ablation variants in `cem_core.run_all`: **A** CEM only; **B** CEM + SIGN; **C** SIGN from the centre (local improvement, no CEM); **D** C + L-BFGS-B; **E** full algorithm (union of A–D); **F** CEM + SIGN + L-BFGS-B started from the CEM best vertex.

Metric: shortfall = mean over 72 directions θ of (h_ref(θ) − h(θ)) / width(θ), in %, where h is the support function of the point set, h_ref is the best value found by all methods and seeds (for n = 4 also by enumerating all vertices), and width(θ) = h_ref(θ) + h_ref(θ + π).

## Reproducing the results

The scripts write their output to the current folder. From the repository root:

```
mkdir run && cd run
python ../scripts/benchmarks.py
python ../scripts/mizukoshi_compare.py
python ../scripts/exampleD_ridge.py
python ../scripts/gradient_check.py
python ../scripts/revision_series_job.py
python ../scripts/revision_sensitivity_job.py
python ../scripts/revision_summary.py
```

Random seeds are fixed, so results agree with the files in `results/` up to differences between linear-algebra libraries on different machines. Reference timings: x86_64, 2 cores, Python 3.13, NumPy 2.5, SciPy 1.18.

## Limitations

- The method gives an inner approximation and does not guarantee that the global boundary has been found.
- Outer bounds are computed in floating point without directed rounding.
- The Hertz formula needs 2^(2n−1) eigen-decompositions and is practical only for small n.
- Sign refinement relies on Rohn's vertex theorem, which holds for real eigenvalues; for complex directions it is a heuristic, which is why the continuous refinement is included.

## Citation

The paper is under review. Until it is published, please cite it as follows (the reference will be updated after publication):

```bibtex
@unpublished{Ibragimov2026cem,
  author = {Ibragimov, Alimzhan and Fozilov, Orifjon and Yusupov, Bakhodir and
            Ashurova, Dilfuza and Samandarov, Javlon},
  title  = {Cross-entropy sampling for boundary points of spectral sets of real
            interval matrices},
  note   = {Submitted to Numerical Algorithms},
  year   = {2026}
}
```

To cite the software itself:

```bibtex
@misc{interval-spectrum-cem,
  author = {Ibragimov, Alimzhan and Fozilov, Orifjon and Yusupov, Bakhodir and
            Ashurova, Dilfuza and Samandarov, Javlon},
  title  = {interval-spectrum-cem: code and data for cross-entropy sampling of
            spectral sets of interval matrices},
  year   = {2026},
  url    = {https://github.com/alim-ibragimov/interval-spectrum-cem}
}
```

## License

MIT, see `LICENSE`.
