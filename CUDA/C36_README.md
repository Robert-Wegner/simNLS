# C36 CUDA — canonical genomic conversion

Based on simNLS main commit `b5fc9f425ba0c75d20d410c7a6325b9c86df8047`. This new CUDA architecture is distinct from the older browser C36 transport experiment; no browser simulation files are replaced.

## Run

Extract the update ZIP at the repository root, merging CUDA and viewer. Keep viewer/data and your existing runs. Upload **only C36_CUDA_runner.ipynb** to the GPU instance, then run its four code cells. Skip installation if NumPy/CuPy already work. The notebook embeds the engine and visualization module, and writes to `c36_runs/<run-id>/`. The standalone engine requires the adjacent visualizations.py. The viewer needs a restart (python server.py) and browser refresh. Existing C28/C34 notebooks and archives continue to work.

The initial settings deliberately use a small 256² grid, length 128, dt 0.005, seed 423, noiseScale 16, duration 1000 and snapshot interval 0.8. For the very first run, try duration 20 with selfTest true. These are experimental starting settings, not stability-guaranteed or benchmarked values. `cudaGraphSteps=53` divides the 159 interior steps per 160-step recording interval. Valid graph size is 0..64.

## Physics

Fields psi1, Z in C^37, psi3. n=Z†Z; rho1=|psi1|², rho3=|psi3|². The same canonical Schrödinger equations, periodic domain, kinetic energies and intrinsic energies as C34 are retained. The frequency matrix, previous pair-conversion and phase-input terms are completely removed. There is no baseline scalar mixing independent of the genome.

Let S=arg Z0, X+iY=exp(-iS) Z_tail. On the regular region |Z0|>0,

```
theta = X/sqrt(n)
pi    = 2 sqrt(n) Y
Phi   = S + (X dot Y)/n
chi   = sqrt(n) exp(i Phi)
```

The canonical one-form Im(Z†dZ)=n dPhi−pi·dtheta. Thus all local Hamiltonian terms independent of pi in these coordinates preserve theta, including genetically regulated conversion. Genetic variation comes from spatial dynamics. This is exact for the continuum local RHS, not necessarily for finite precision midpoint steps. chi and pi are derived coordinates, not evolved fields.

3 density inputs `x_i=2q_i−1`, `q_i=rho_i/(r_i+rho_i)`; three tanh hidden neurons; six logits. One-based gene assignment: 1–9 W1, 10–12 b1, 13–30 W2, 31–36 b2, row-major. We use `weightGain*sqrt(36/3)` and `biasGain*sqrt(36)`; this scaling is a design choice. All genes have joint norm <=1.

Let p=softmax(logits), alpha=interactionRestriction in [0,1], pDmean=mean(p[:3]). Density outputs are `(1-alpha)*tanh(z_i)+1.5*alpha*(pDmean-p_i)` for i=0..2; conversion outputs are `(1-alpha)*sigmoid(z_i)+alpha*p_i` for i=3..5. Channel order G12,G13,G23,C12,C13,C23. Alpha=0 gives independent outputs; alpha=1 gives zero-sum density couplings and a shared allocation budget. Partial restriction blends the two; full restriction does not guarantee complex evolutionary behavior.

```
K  = (d1 |grad psi1|² + d2 ||grad Z||² + d3 |grad psi3|²)/2
U1 = -a1 rho1²/2 + b1 rho1³/3
U2 = epsilon2 n + a2 n²/2
U3 = epsilon3 rho3 + a3 rho3²/2
WD = lambda q2 (q1 G12 + q1 q3 G13 + q3 G23)
WC = 2 q2 [kappa12 C12 Re(conj(chi) psi1)
           +kappa13 C13 Re(conj(psi1) psi3)
           +kappa23 C23 Re(conj(chi) psi3)]
H  = integral (K+U1+U2+U3+WD+WC) dx
```

The GPU and CPU rates differentiate the entire Hamiltonian, including q_i, neural output restrictions, theta and corrected collective phase. Local source rates A=2 q2 kappa12 C12 Im(conj(chi) psi1), B=2 q2 kappa23 C23 Im(conj(chi) psi3), C=2 q2 kappa13 C13 Im(conj(psi1) psi3); sources C−A, A+B, −C−B. Total mass, energy and momentum are continuum invariants (away from singularities). No dissipation, extra fields or stochastic driving after initialization.

## New settings

| Parameter | Default | Meaning |
|---|---:|---|
| interactionRestriction | 1 | Full shared budget and zero-sum density outputs; 0 = independently controlled |
| kappa12 | 0.35 | Maximum physical coupling scale for red/genome conversion |
| kappa13 | 0.48 | Maximum physical coupling scale for red/blue conversion |
| kappa23 | 0.30 | Maximum physical coupling scale for blue/genome conversion |

The kappa values are starting guesses, not equivalent rates to C34. All other retained physical defaults follow recent C34 settings. `mode=fixed` accepts 36 fixed decoded genes of norm <=1; `mode=decoupled` disables all genetic interaction and conversion energies. Old C34 keys eta0, etaG, mu, zetaA, zetaB, phaseInputScale, phaseReferenceDensity, initializePhaseGenes are not accepted. The initial state uses the established smooth seeded texture method with 36 tail components. `relativePhases` is an initialization option, not a phase input.

## Experimental singularity and numerical limitations

As agreed, no artificial reference-component floor or protective potential is introduced. At complete genomic vacuum, the local genomic rate is zero; at a nonvacuum Z0=0 the decoder/force is undefined. Exact singularities cause nonfinite evolution, and the runner rejects nonfinite snapshots instead of silently publishing invalid frames. Near-zero reference amplitudes can cause very stiff dynamics well before that happens. Use `rgb:referenceFraction` (or numerical `referenceFraction`) to inspect this issue. A smaller timestep may help but cannot remove the intrinsic singularity. Completed snapshots are flushed if a run fails; do not assume long simulations are converged. The exact local gene-preservation identity does not imply spatial inheritance or faithful numerical preservation.

## Implementation and validation

One CUDA warp per spatial site; lanes 2–9 hold the eight additional tail components. The solver retains batched cuFFT, exact linear kinetic propagators, Strang splitting, finite-iteration local midpoint, optional CUDA graphs, and bounded asynchronous ZIP writing. Selective recording and raw/RGB formats are supported. See VISUALIZATIONS.md for modes. The new model is tested on CPU via `python test_c36_cpu.py` (finite differences of the local energy for all 39 fields, local mass, instantaneous decoded gene invariance, gauge symmetry, source rates, vacuum and singularity, and archive/viewer round trips). `python test_visualizations.py` checks C28/C34 compatibility. CUDA kernel compilation/execution and speed were not tested in the authoring environment; selfTest performs a GPU/CPU midpoint comparison, Fourier test, and selected diagnostic comparison on the instance. Long-run stability, emergence and performance are unverified.
