# Chemical reaction networks: quantum many-body simulations

Exact simulation of stochastic chemical reaction networks (CRNs) written as quantum many-body problems.
The main application is the **cAMP signalling model**: G-protein inflows (Gi, Gs) bind and unbind the enzyme adenylyl cyclase (AC).

This code was written for my master's thesis. The chemical master equation is rewritten in second quantisation (Doi–Peliti) as an imaginary-time Schrödinger equation

$$
\frac{d}{dt}\,|\psi(t)\rangle = -H\,|\psi(t)\rangle ,
$$

Here $|\psi\rangle$ is the probability vector over occupation-number states, and $H$ is a non-Hermitian generator built from creation and annihilation operators.

- **Why Monte Carlo is not used:** $H$ is not Hermitian, so quantum Monte Carlo does not apply.
- **What makes exact computation possible:** the total number of AC molecules (free AC, AC-Gi and AC-Gs) is conserved. The code projects $H$ onto the fixed-AC sector, which shrinks the Hilbert space enough for exact diagonalisation and time evolution. With the default settings it goes from 7776 to 360 states.

---

## Repository layout

```
Biophysics/
├── main.py                     # Entry point: builds H for the cAMP model, finds the steady state,
│                               #   runs the periodically driven time evolution, saves the plot
├── generators.py               # CRNStructureGenerator: stoichiometry matrices (y, y_bar) of each network
├── plot.py                     # Plot: number operators, periodic (Floquet-like) driving,
│                               #   time evolution (RK45 or matrix exponential) and figures
├── src/
│   ├── __init__.py
│   ├── utils.py                # Ladder operators, sparse Kronecker products, basis states,
│   │                           #   steady-state helpers (exact diagonalisation, power method)
│   ├── reaction_hamiltonian.py # ReactionHamiltonian: generic reaction H from (k, y, y_bar),
│   │                           #   inflow / outflow / reaction terms, number operators
│   ├── diffusion_hamiltonian.py# DiffusionHamiltonian: hopping between neighbouring voxels (1D, open BCs)
│   └── reduced_hilbert.py      # ReducedHilbertSpace: projection onto the conserved-AC subspace
├── pyproject.toml              # Project metadata and dependencies (numpy, scipy, matplotlib)
├── uv.lock                     # Locked dependency versions for uv
├── .python-version             # Python 3.11
└── .gitignore                  # .venv, caches, generated *.svg figures
```

---

## Formalism

### Hilbert space
- Each chemical $i$ in each voxel $x$ is a truncated bosonic mode with occupations $n = 0, \dots, M$.
- The full space is the tensor product over chemicals and voxels: dimension $(M+1)^{S\cdot V}$ for $S$ chemicals and $V$ voxels.
- Operators are assembled with `sparse_kron` (`src/utils.py`). The ordering is voxel-major: all chemicals of voxel 0, then all of voxel 1, and so on.

### Operators (`src/utils.py`)

| Function | Action |
|---|---|
| `raise_op(M)` | $a^\dagger\,\lvert n\rangle = \lvert n+1\rangle$ (truncated at $M$) |
| `lower_op(M)` | $a\,\lvert n\rangle = n\,\lvert n-1\rangle$ (Doi annihilation) |
| `ReactionHamiltonian.number_operator` | $a^\dagger a\,\lvert n\rangle = n\,\lvert n\rangle$ |

- Expectation values use the flat state $\langle P\rvert = (1,1,\dots,1)$: $\langle n_i \rangle = \langle P \rvert\, n_i\, \lvert \psi \rangle$.
- `proj=True` enables projectors. They forbid transitions that would leave the truncated space (occupation above $M$), so total probability is conserved at finite $M$.

### Describing a reaction network (`generators.py`)
A network with $S$ chemicals and $R$ reactions is given by two sparse $S \times R$ matrices:
- `y[i, A]`: number of molecules of chemical $i$ consumed by reaction $A$ (reactants);
- `y_bar[i, A]`: number of molecules of chemical $i$ produced by reaction $A$ (products).

Each reaction is classified automatically:

| Case | Type |
|---|---|
| empty `y` column | inflow ($\emptyset \to \dots$) |
| empty `y_bar` column | outflow ($\dots \to \emptyset$) |
| both columns non-empty | conversion |

The rate list `k_l` has one entry per reaction.

### Available networks

| Generator | Chemicals | Reactions |
|---|---|---|
| `cAMP()` | Gi, Gs, AC, AC-Gi, AC-Gs | 8: $\emptyset\to$Gi, $\emptyset\to$Gs, Gi+AC$\to$AC-Gi, Gs+AC$\to$AC-Gs, AC-Gi$\to$Gi+AC, AC-Gs$\to$Gs+AC, Gi$\to\emptyset$, Gs$\to\emptyset$ |
| `closed_cAMP()` | same | binding and unbinding only, no inflow or outflow |
| `cAMP_bath()` | same | 12 reactions, with AC-Gi and AC-Gs exchanged with a bath (AC not conserved) |
| `Schloegel(S, R)` | A, B, X | Schlögl model: A+2X ⇌ 3X, B ⇌ X |

### Diffusion (`src/diffusion_hamiltonian.py`)
- Particles hop between neighbouring voxels $x \to x+1$ on a 1D chain with open boundaries. Left and right rates come from `generate_D`.
- The default sets $D_L = 0$ and $D_R = 1$, i.e. fully asymmetric hopping.
- With `num_of_voxels = 1` (the default in `main.py`) the diffusion Hamiltonian is identically zero.

### Reduced Hilbert space (`src/reduced_hilbert.py`)
- `AC_number` builds $N_{AC} = \sum_x (n_{AC} + n_{AC\text{-}Gi} + n_{AC\text{-}Gs})(x)$.
- `reduced_HS_proj` selects the basis states with $N_{AC} = $ `AC`.
- `reduced_HS_basis` permutes these states into the leading block and returns $H$ restricted to it.
- `generate_reduced_psi` maps a full-space initial state into the reduced basis.
- The reduction is only valid when AC is conserved, i.e. for `cAMP()` / `closed_cAMP()`, not `cAMP_bath()`.

### Periodic driving and time evolution (`plot.py`)
- The inflow rates of Gi and Gs are modulated in the chosen voxels (`Floquet_voxels`):
  - $k_1(t) = k_1\,(1 + A\cos\omega t)$
  - $k_2(t) = k_2\,(1 + A\cos(\omega t + \phi))$
- `Plot.plt` integrates $\dot\psi = -H(t)\psi$ in one of two ways:
  - `RK=True`: `scipy.integrate.solve_ivp` (RK45), renormalising $\psi$ at each step;
  - `RK=False`: stepwise `expm(-Δt H)`, exact but much slower.
- At each step it records $\langle n_i\rangle$ for every chemical. It then plots them (`'one'` = voxel `voxel_x`, `'both'` = all voxels plus voxel `voxel_x`) and returns the AC-Gi current $d\langle n_{AC\text{-}Gi}\rangle/dt$.

---

## Installation

Python ≥ 3.11. With [uv](https://docs.astral.sh/uv/) (recommended, uses `uv.lock`):

```bash
git clone https://github.com/Zozo9k/Biophysics.git
cd Biophysics
uv sync
```

Or with pip:

```bash
python -m venv .venv && source .venv/bin/activate
pip install numpy scipy matplotlib
```

## Usage

Run from the repository root, so that `src` and the top-level modules are importable:

```bash
uv run python main.py
```

With the default parameters this takes about 10 s on a laptop. The script:
1. builds the cAMP reaction Hamiltonian (7776 × 7776) and reduces it to the AC = 3 sector (360 × 360);
2. diagonalises it exactly and prints the lowest eigenvalues. The steady state is the eigenvalue 0;
3. prints the steady-state occupations, e.g. Gi ≈ Gs ≈ 0.50, AC ≈ 0.27, AC-Gi ≈ AC-Gs ≈ 1.36 (total AC = 3);
4. evolves the steady state under periodic driving for 10 000 time steps;
5. saves the plot to `poster_zero.svg`. `*.svg` files are git-ignored.

### Parameters (top of `main.py`)

| Name | Default | Meaning |
|---|---|---|
| `M` | 5 | Maximum occupation per chemical per voxel |
| `AC` | 3 | Conserved total number of AC molecules (reduced space) |
| `num_of_chemicals` | 5 | Must be 5 for the cAMP model |
| `num_of_voxels` | 1 | Number of voxels (diffusion only acts if > 1) |
| `k_l` | `[.05, .05, .1, .1, .01, .01, .1, .1]` | Rates $k_1 \dots k_8$, in the reaction order above |
| `reduced` | `True` | Work in the conserved-AC subspace |
| `bath` | `False` | Use `cAMP_bath()` (forces `reduced = False`) |
| `W`, `A`, `phase` | $\omega_{\min}$, 0.99, $-\pi/2$ | Driving frequency, amplitude and Gi/Gs phase shift |
| `timesteps_number`, `delta_t` | 10000, 1 | Length and resolution of the time evolution |
| `Floquet_voxels` | `[0]` | Voxels whose inflow rates are driven |

### Using the building blocks directly

```python
from generators import CRNStructureGenerator
from src.reaction_hamiltonian import ReactionHamiltonian
from src.reduced_hilbert import ReducedHilbertSpace

M, S, V, AC = 5, 5, 1, 3
y, y_bar = CRNStructureGenerator.cAMP()
H = ReactionHamiltonian.generate_general_reaction_hamiltonian(
    M, [.05, .05, .1, .1, .01, .01, .1, .1], y, y_bar, V, S, proj=True)
H_red = ReducedHilbertSpace.generate_reduced_matrix(H, AC, M, S, V)
```

## Scaling

- The full space grows as $(M+1)^{S V}$, so exact methods quickly become infeasible as $M$ or $V$ grows.
- The conserved-AC reduction keeps only the states with exactly `AC` enzymes. For one voxel that leaves $(M+1)^2 \times \binom{AC+2}{2}$ states.
- Building the projector loops over the full basis in Python, so the full space still has to fit in memory.

## Known limitations
- `Plot.plt(plot='all', ...)` calls `single_figure` without its `phase` argument and raises a `TypeError`. Use `'one'` or `'both'`.
- The `RK=False` branch uses an older parametrisation of the drive (see the comment in `plot.py`). It differs from the RK45 branch.
- `_cAMP_reaction_term_x` and `generate_cAMP_reaction_hamiltonian` are deprecated: they only work for $M = 1$. Use `generate_general_reaction_hamiltonian`.
- Periodic boundary conditions for diffusion are not implemented (TODO in `diffusion_hamiltonian.py`).
