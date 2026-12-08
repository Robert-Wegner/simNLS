# C34 CUDA experiment

Open `C34_CUDA_runner.ipynb` in Jupyter. Run the four code cells in order (skip installation if your existing CuPy setup works). The notebook embeds the engine, so no other upload is needed. The standalone `c34_cuda_engine.py` is the same code. Outputs go into `c34_runs/<run-id>/`.

Default: 512² grid, length 128, dt 0.025, seed 420, noiseScale 16, eta0 0.08, etaG 0.48, mu 0.2, zetaA 0.35, zetaB 0.3. First test duration 1000, interval 0.8, RGB8 exposure 3. Set duration 4000 to reproduce the last C28 experiment's length.

## Model decisions
- 34 genes: original 28 assignments unchanged; genes 29..34 (one-based) are the two phase-input weights for hidden rows 1..3. Original weight and bias scales retained.
- The phase inputs are 2 Re(conj(psi1) psi3)/R and 2 Im(conj(psi1) psi3)/R, R = phaseReferenceDensity + rho1 + rho3; both multiplied by phaseInputScale.
- Original frequency shifts unchanged. The six appended components have shifts +0.35, -0.35, +0.675, -0.675, +1, -1. Their initialization uses six additional seeded Fourier textures (plus six imaginary textures if relativePhases is true); the entire tail is renormalized to maintain initial genome density. Consequently active C34 does not have identical original 28 local genes to the C28 initial condition.
- For a C28 control set phaseInputScale=0 and initializePhaseGenes=false. The initial original components and CPU rates match the C28 implementation exactly in the tested case. GPU reductions can round differently. If initializePhaseGenes=true the extra components remain physical even at phaseInputScale=0.
- The effective mixing coefficient is T + q2/R (F4 - i F5); both scalar diagonal terms acquire -q2/R (q4 F4 + q5 F5). All derivatives include phaseInputScale through the chain rule. No new spatial derivatives or external driving.
- One CUDA warp per site, lanes 2..7 hold two complex amplitudes each. The 37-field FFT and existing RGB format remain independent. Extra frequency shifts and seeded initialization are design choices, not derived unique values.

## Recording
Use `output.visualizations` to select numerical diagnostics, rendered RGB8 images or full fields. The updated viewer handles both C28 and C34, including full raw C34 states. See [VISUALIZATIONS.md](VISUALIZATIONS.md) for all options. `read_frame(path,index=-1)` returns data, frame metadata and manifest; selective data is a dictionary of dataset arrays. The standalone engine now imports `visualizations.py`, and the notebook embeds both sources.

## Validation
CPU-only tests (`python test_c34_cpu.py`) verify local Hamiltonian derivatives against finite differences, mass conservation of the instantaneous local rate, and byte-exact ZIP round trips for RGB/raw/shuffled raw. The original viewer's server was checked against a C34 RGB block. CUDA execution is not available in the authoring environment; the notebook runs GPU-versus-CPU midpoint and Fourier self-tests before evolution. Actual GPU performance and stability remain to be tested. The chosen dt is inherited, not a new convergence guarantee.
