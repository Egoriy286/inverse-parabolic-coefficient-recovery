# Recovery of a Nonstationary Lower-Order Coefficient of a Parabolic Equation

Inverse problem of recovering the nonstationary lower-order coefficient
$P(t)$ in a two-dimensional parabolic equation from an additional integral
overdetermination condition. The spatial approximation is done with the
finite element method (FEniCSx / DOLFINx + PETSc); the inverse problem is
solved at each time step by a decomposition method that splits the
nonlinear problem into two independent linear elliptic problems.

**Author:** Egoriy Egorievich Monastyrev, student, group M-VT-25
Institute of Mathematics and Informatics,
M.K. Ammosov North-Eastern Federal University (Yakutsk)

📄 Full text: [Preprint-EN.pdf](Preprint-EN.pdf) · [Preprint-RU.pdf](Preprint-RU.pdf)

## Abstract

We consider the inverse problem of recovering the nonstationary lower-order
coefficient $P(t)$ in a two-dimensional parabolic equation from an
additional integral overdetermination condition. The spatial approximation
is carried out by the finite element method. For time discretization, an
implicit Euler scheme with lagged coefficient is used. The inverse problem
is solved at each time step by a decomposition method that splits the
nonlinear problem into two independent linear elliptic problems.

In the numerical experiments, an approximate solution of the direct problem
was obtained for a given exact coefficient $P(t)$, after which the integral
overdetermination condition $\Phi(t)$ was computed using a Riemann cubature
formula. To study the algorithm's robustness to measurement errors,
multiplicative random noise was added to the exact condition $\Phi(t)$.
Savitzky–Golay and Gaussian filters were applied to suppress the noise. The
Savitzky–Golay filter shows the best results, allowing the coefficient to
be recovered with an error of about 5%.

**Keywords:** inverse problem; parabolic equation; coefficient recovery;
finite element method; data smoothing; Savitzky–Golay filter.

## Problem setup

Domain $\Omega = [0,1]^2 \subset \mathbb{R}^2$, time interval $T = 0.1$,
right-hand side $f \equiv 0$:

```
u0(x) = sin(pi*x1) * sin(pi*x2)
eta(x) = sin(pi*x1) * sin(pi*x2)
P(t)  = 1000*t / (1 + exp(100*(t - T/2)))
```

FEM mesh: 100 × 100 triangular elements (fixed for all M).
Time steps: M ∈ {64, 96, 144, 256}.

Four cases are studied:

1. No noise (δ = 0).
2. Noise δ = 5%, no smoothing.
3. Noise δ = 5%, Savitzky–Golay filter (W = 35, K = 3).
4. Noise δ = 5%, Gaussian filter (S = 2.5).

## Repository structure

```
.
├── main.py             # decomposition solver: FEM direct problem + coefficient recovery
├── experiment.py        # noisy-data experiments (cases 2-4): noise generation + SG/Gaussian smoothing
├── without_noise.py     # baseline run, case 1 (δ = 0)
├── results/              # figures and metrics produced by the scripts (SG/ and G/ subfolders)
├── Preprint-EN.pdf       # paper, English version
├── Preprint-RU.pdf       # paper, Russian version
├── LICENSE
└── README.md
```

## Requirements

- Python 3.10+
- [FEniCSx (DOLFINx)](https://fenicsproject.org/) with PETSc
- numpy, scipy, matplotlib

```bash
pip install numpy scipy matplotlib
# DOLFINx: follow the official installation guide
# https://github.com/FEniCS/dolfinx#installation
```

## Usage

Run the noise-free baseline (Case 1):

```bash
python without_noise.py
```

Run the noisy-data experiments (Cases 2–4: no smoothing, Savitzky–Golay,
Gaussian) for a given number of time steps M:

```bash
python experiment.py
```

Core decomposition solver (direct problem + explicit coefficient formula),
used by both scripts above:

```bash
python main.py
```

Output figures and tables are written to `results/SG/` (baseline and
Savitzky–Golay cases) and `results/G/` (Gaussian filter case).

## Results

### Case 1 — no noise (M = 256)

| M | τ | max e_u | e_p |
|---|---|---------|-----|
| 64  | 1.56·10⁻³ | 6.5·10⁻¹⁵ | 7.02·10⁻¹³ |
| 96  | 1.04·10⁻³ | 5.4·10⁻¹⁵ | 1.65·10⁻¹³ |
| 144 | 6.94·10⁻⁴ | 3.2·10⁻¹⁵ | 4.16·10⁻¹³ |
| 256 | 3.91·10⁻⁴ | 3.9·10⁻¹⁵ | 2.68·10⁻¹³ |

| ![Measurement Φ(t)](results/SG/256_case1_phi.png) | ![Recovered p(t)](results/SG/256_case1_p.png) |
|:---:|:---:|
| Measurement Φ(t) | Recovered p(t) |

| ![‖Y-y‖_L2](results/SG/256_case1_Y_y.png) | ![\|P-p\|](results/SG/256_case1_P_p.png) |
|:---:|:---:|
| ‖Y^j − y^j‖_{L2(Ω)} | \|P(t) − p^j\| |

### Case 2 — noise, no smoothing (M = 256)

| M | max e_u (%) | mean e_u (%) | e_p (%) |
|---|---|---|---|
| 64  | 1.11 | 0.198 | 87.2 |
| 96  | 1.02 | 0.170 | 102  |
| 144 | 1.05 | 0.172 | 174  |
| 256 | 1.05 | 0.173 | 294  |

| ![Noisy Φ(t)](results/SG/256_case2_phi.png) | ![Recovered p(t)](results/SG/256_case2_p.png) |
|:---:|:---:|
| Noisy Φ^δ(t) | Recovered p(t) |

| ![‖Y-y‖_L2](results/SG/256_case2_Y_y.png) | ![\|P-p\|](results/SG/256_case2_P_p.png) |
|:---:|:---:|
| ‖Y^j − y^j‖_{L2(Ω)} | \|P(t) − p^j\| |

### Case 3 — Savitzky–Golay filter, W = 35, K = 3 (M = 256)

| M | max e_u (%) | mean e_u (%) | e_p (%) |
|---|---|---|---|
| 64  | 0.4817 | 0.0969 | 1.60 |
| 96  | 0.5752 | 0.0489 | 4.31 |
| 144 | 0.4828 | 0.0570 | 7.29 |
| 256 | 0.2459 | 0.0333 | 5.21 |

| ![Smoothed Φ(t)](results/SG/256_case3_phi.png) | ![Recovered p(t)](results/SG/256_case3_p.png) |
|:---:|:---:|
| Smoothed Φ^δ(t) | Recovered p(t) |

| ![‖Y-y‖_L2](results/SG/256_case3_Y_y.png) | ![\|P-p\|](results/SG/256_case3_P_p.png) |
|:---:|:---:|
| ‖Y^j − y^j‖_{L2(Ω)} | \|P(t) − p^j\| |

### Case 4 — Gaussian filter, S = 2.5 (M = 256)

| M | max e_u (%) | mean e_u (%) | e_p (%) |
|---|---|---|---|
| 64  | 1.5867 | 0.1429 | 11.2 |
| 96  | 0.5034 | 0.0783 | 8.02 |
| 144 | 0.2965 | 0.0609 | 10.2 |
| 256 | 0.4591 | 0.0523 | 14.1 |

| ![Smoothed Φ(t)](results/G/256_case3_phi.png) | ![Recovered p(t)](results/G/256_case3_p.png) |
|:---:|:---:|
| Smoothed Φ^δ(t) | Recovered p(t) |

| ![‖Y-y‖_L2](results/G/256_case3_Y_y.png) | ![\|P-p\|](results/G/256_case3_P_p.png) |
|:---:|:---:|
| ‖Y^j − y^j‖_{L2(Ω)} | \|P(t) − p^j\| |

### Comparison (M = 256, δ = 5%)

| Case | Filter | e_p (%) |
|---|---|---|
| 1. No noise               | —                 | 2.68·10⁻¹¹ |
| 2. Noise, no smoothing    | —                 | 294  |
| 3. Noise, S–G filter      | W = 35, K = 3     | 5.21 |
| 4. Noise, Gaussian filter | S = 2.5           | 14.1 |

## Conclusion

Without smoothing the method is practically unusable (e_p = 294% at
M = 256). Both filters fix this, but the Savitzky–Golay filter is
noticeably more accurate (5.21% vs 14.1%), since it fits a polynomial in a
sliding window and better reproduces the sharp pulse of P(t) instead of
blurring it like the Gaussian kernel does.

## Citing

If you use this code or results, please cite the preprint
([Preprint-EN.pdf](Preprint-EN.pdf) / [Preprint-RU.pdf](Preprint-RU.pdf)).

## Application

Computational Mathematics • Inverse Problems • Finite Element Methods • Scientific Computing • NEFU IMI Graduate Student

## Google Colab

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1z-jxrwgliG34Ptz_9gWTG-xN-yq-OiKD?usp=sharing)

## License

See [LICENSE](LICENSE).


