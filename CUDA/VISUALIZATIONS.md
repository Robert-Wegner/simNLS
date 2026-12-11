# simNLS visualization contract v1 — C28 and C34

This update is based on the pushed repository tree `f413db9b3624fa41cc8e05917a16bfa4c2b0ce61`. It changes recording and viewing only, not the Hamiltonian, initialization, local evolution, Strang splitting, FFT or CUDA graph kernels. C28 and C34 use the same catalog, dependency resolver and evaluator/renderer in `CUDA/visualizations.py`, with architecture-specific field counts and neural/phase derivatives.

## Installation and use

Extract the update ZIP at the **repository root**, merging the `CUDA` and `viewer` directories. Do not remove `viewer/data`. The notebook includes the shared module and engine verbatim; upload only the appropriate `.ipynb` to Jupyter and run the four code cells. If using the standalone engine, keep `visualizations.py` beside it. Run `python sync_notebooks.py` in `CUDA/` after editing either shared or engine source to regenerate embedded cells.

On the local Windows viewer, one new dependency is required: `python -m pip install numpy`. Restart `python server.py` from the viewer directory and refresh the browser. The server imports `../CUDA/visualizations.py` and serves only localhost. Existing raw C28/C34 and fixed DensityRGB archives remain readable; no data conversion is necessary. The previous C28-only WebGL diagnostic shader is replaced by the shared NumPy renderer on the local server. The viewport still uses WebGL2 for display, pan, zoom and filtering. Compact RGB runs need no diagnostic computation on the server. Complex raw or numerical reconstruction may be slower than the previous C28 browser GPU shader. This is a deliberate consistency/maintainability tradeoff, not a measured performance improvement for raw playback.

## Select recording in cell 2

Use `output.visualizations` (a nonempty array of the identifiers below). Example:

```json
"output": {
  "visualizations": ["densityRGB", "genomeRGB", "rgb:phase1", "rgb:phase3"],
  "duration": 1000,
  "snapshotInterval": 0.8,
  "blockSeconds": 100,
  "maxBlockMiB": 512,
  "compressionLevel": 0,
  "byteShuffle": false,
  "cudaGraphSteps": 31,
  "pollSteps": 64
}
```

This records four independent RGB8 images. The original notebook defaults are retained apart from replacing `recording` with `visualizations: ["densityRGB"]`. The prior `output.recording` (`raw` or `densityRGB`) still works if no visualization list is supplied; when supplied the list takes precedence. Selecting only full fields or only DensityRGB uses the unchanged optimized legacy format/path. Otherwise the engine evaluates only selected datasets and their prerequisites at each snapshot on the GPU, also calculating three mass sums for metadata. No extra physics/NN evolution is skipped. It uses a single packed GPU-to-CPU byte transfer plus the mass metadata. The archive writer, block limits, compression and atomic publication remain as before; byte shuffle is disabled for mixed datasets.

### Common choices and per-frame sizes (512² grid, before ZIP compression)

| Identifier | Storage | What it enables |
|---|---:|---|
| `fullFields` (or `raw`) | 62 MiB C28 / 74 MiB C34 | Exact complex64 state, all views, offline analysis and possible restart with a separate restart implementation |
| `densityRGB` | 0.75 MiB | Fixed exposure-3 RGB density only |
| `densities` | 3 MiB | Three densities, density RGB, total, fractions, frequency shift, adjustable tone/exposure |
| `rho1`, `rho2`, `rho3` | 1 MiB each | Individual numerical density |
| `genomeRGB` | 0.75 MiB | Fixed all-gene projection color (not unique genetic identity) |
| `W1RGB`, `W2RGB` | 0.75 MiB each | Fixed first-row weight color (three decoded genes) |
| `hiddenRGB` | 0.75 MiB | Fixed RGB of three hidden neuron activations |
| `hiddenActivations` | 3 MiB | Three numerical post-tanh hidden activations; enables hiddenRGB and point inspection |
| `genome` (or `genomes`) | 29 MiB C28 / 35 MiB C34 | All decoded real genes plus genomic density; genomeRGB, W1/W2, gene selector, spatial variation |
| `phases` | 4 MiB | Fluid 1/3 phase and density; relative phase, scalar-fluid currents, both scalar densities |
| `phase1`, `phase3` | 2 MiB each | One phase and its density, for hue and brightness |
| `spinorPhases` | 58 MiB C28 / 70 MiB C34 | All spinor angles AND component densities; component phase/amplitude/density, relative phase, decoded genes, B, DZ, genomic currents and overlap |
| `spinorDensities` | 29 MiB C28 / 35 MiB C34 | All spinor densities; component density/amplitude, total genomic density and DZ |
| `currents` | 6 MiB | All six numerical current components, current magnitude RGB and individual magnitude/direction |
| `couplings` | 4 MiB | All four NN outputs including coupling RGB |
| `transfers` | 3 MiB | A, B and C conversion rates, all net sources |
| `sources` | 2 MiB | Two independent net sources; third derived by mass conservation |
| `potentials` | 8 MiB or less | Genetic and full diagonal potentials, effective complex mixing, W, frequency shift |
| `rgb:<mode>` | 0.75 MiB | Fixed rendered RGB8 of any non-selector mode, e.g. `rgb:phase1`, `rgb:currentRGB`, `rgb:source2` |

Sizes of combinations can be less than the sum: the planner removes datasets that can be reconstructed from other requested data. For example `densities` + `densityRGB` retains only densities. `densities` + `genome` + `phases` keeps decoded genes, rho2, and the two phase/density pairs (39 MiB C34, 33 MiB C28). `fullFields` takes precedence over all derivatives. `rgb:` images are discarded when their numerical data are already selected; this avoids redundant computation and storage. `rgb:gene` and the selected-component modes cannot be baked because they have an adjustable selector; use the numerical dataset instead. `rgb:densityRGB`, `rgb:genomeRGB`, `rgb:W1RGB`, `rgb:W2RGB`, `rgb:hiddenRGB` are aliases for the already baked names.

## All public visualization IDs

Every name in this table is accepted in the list. Unless marked RGB8 or selector, the numerical result is stored (float32) and displayed with the appropriate adjustable coloring. Dataset groups above are also accepted. Prefix with `rgb:` for a fixed image except for selectors.

| Category | IDs | Semantics / channels |
|---|---|---|
| Density | `densityRGB` | RGB8; R/G/B = fluid 1/genome/fluid 3, exposure 3 |
| Density | `rho1`, `rho2`, `rho3`, `totalDensity` | One nonnegative density each |
| Density | `densityFractions` | Three fractional densities, zero if total zero |
| Density | `spinorDensity`, `spinorAmplitude` | Selector; all component densities stored |
| Genome | `genomeRGB` | RGB8; all-gene projection with sensitivity 6 and visibility 0.08 |
| Genome | `gene` | Selector; decoded genes and rho2 stored |
| Genome | `W1RGB`, `W2RGB` | RGB8; first-row triplet, exposure 3, visibility 0.08 |
| Genome | `genomeVariation` | RMS difference of decoded genes across valid nearest neighbors / dx |
| Genome | `alignment`, `tailAlignment` | Normalized pair coherence, and rho2 for visibility |
| Genome | `neighborOverlap` | Mean normalized squared spinor overlap across valid nearest neighbors |
| Phase | `phase1`, `phase3` | Angle in radians and density (2 channels each) |
| Phase | `relativePhase13` | S3 − S1 and min(rho1,rho3) |
| Phase | `spinorPhase`, `relativeSpinorPhase` | Selector; all spinor phases and densities, relative to Z0 |
| Interactions | `hiddenRGB` | RGB8; R/G/B = (1+h1,1+h2,1+h3)/2, h = post-tanh hidden activations |
| Interactions | `couplingRGB` | Three numeric outputs G12, G13, G23; `rgb:couplingRGB` is the 8-bit image |
| Interactions | `G12`, `G13`, `G23`, `Gc` | One NN output each |
| Interactions | `geneticV1`, `geneticV3` | NN-derived real diagonal potentials, including C34 phase diagonal term |
| Interactions | `V1`, `V3` | Full scalar diagonal potentials including baseline and frequency-moment term |
| Interactions | `W` | Full local interaction energy density |
| Interactions | `Treal`, `Timag` | Effective scalar mixing coefficient (C28 imaginary part zero) |
| Interactions | `frequencyShift` | μ q3 |
| Conversion | `transferA`, `transferB`, `transferC` | Signed reversible local transfers 1→2, 3→2, 3→1 respectively |
| Conversion | `source1`, `source2`, `source3` | Signed net local mass production rates (not transport divergence) |
| Currents | `currentRGB` | Three numeric magnitudes; `rgb:currentRGB` is RGB8 |
| Currents | `current1`, `current2`, `current3` | Two Cartesian current components each; hue = direction |
| Currents | `current1Magnitude`, `current2Magnitude`, `current3Magnitude` | One nonnegative magnitude each |

Advanced numerical dataset IDs also accepted: `genes` (all decoded genes alone; add rho2 or densities for gene coloring), `pairAmplitude` (Re B, Im B), `frequencyMoment` (Z†DZ). These are useful for reconstructing interaction energy and pair conversion rates. The catalog determines availability from the actual stored data and architecture, not the original requested list. C34 NN outputs need relative phase information in addition to densities and genes (unless phaseInputScale=0); C28 outputs only need densities and genes. A baked image never counts as numerical input. Some mathematically possible inversions (e.g. recovering densities from saturated RGB or normalized fractions) are deliberately not attempted. The resolver uses explicit forward recipes; zero-parameter special cases are not exhaustively simplified.

## Mathematical/visualization definitions

- Density RGB exponential tone: `round(255 * clamp(1 - exp(-exposure*rho),0,1))`. Fixed exposure 3. Adjustable numerical tones also include linear and relative-to-mean, preserving the old renderer's formulas.
- The genome projection is `0.5 + 0.5*sin(sensitivity * sum(theta[k]*cos((k+1)*omega)) + phaseOffset)`, multiplied by `smoothstep(0,visibility,rho2)`; omega = (1.37,2.19,2.93), phase offsets = (0,2π/3,4π/3). All 34 genes included for C34. W1/W2 RGB instead color the first three weights of the corresponding row: `0.5 + 0.5*clip(exposure*theta,-1,1)` with the same visibility mask.
- Hidden RGB is `round(255 * clamp(0.5 + 0.5*h,0,1))`, using the actual post-tanh hidden activations of the local network (including C34 phase inputs). No exposure, density mask, or color sensitivity is applied. Zero is neutral gray; in dynamic mode at exactly zero genomic density the decoder returns zero genes and h=0. Numerical `hiddenActivations` retains all three float32 values. The dependency planner removes a redundant hiddenRGB image if numerical activations or all their required inputs are retained. The viewer can derive this mode from full fields in old C28/C34 recordings too.
- Phases use hue with the amplitude `sqrt(rho)` controlling brightness. Numerical phase data contain angles/densities, not exact complex amplitudes. Reconstructing complex numbers from these has floating-point rounding; only full fields preserve the exact state.
- Currents: periodic centered differences of complex fields, `d_i Im(conj(psi_i) grad psi_i)`, summing over all spinor components for fluid 2. They are NOT spectral derivative currents. Reconstructing from stored phases/densities has rounding error.
- Neighbor statistics use a fixed genomic density validity threshold of 0.08 on both endpoints. Undefined neighborhoods are stored as NaN and rendered gray. This replaces the old adjustable validity threshold, so the value has a consistent meaning across storage and playback. Genome visibility remains adjustable for gene/projection/alignment coloring when underlying numeric data are available.
- The C34 effective complex T and Vphase include the full neural chain rule. Conversion C is `2 Im(T_eff conj(psi1) psi3)`. Pair transfers use B = sum(Z_j²); sources use (C−A, A+B, −C−B). Reversible, signed. The signs match the actual local CPU RHS.

## Format and dependency rules

Mixed archives have format `simnls-visualization-block-v1`, `encoding: datasets-v1`. Each frame member is a concatenated byte buffer of the `datasets` array in manifest order. Each descriptor gives `id`, `dtype`, `shape`, `offset`, `bytes`; baked RGB has a `rendering` object with fixed settings. Numerical arrays are little-endian `<f4` [channel,y,x], images `|u1` [RGB,y,x]. Physical y=0 is the first row. No implicit padding. ZIP compression is lossless. `read_frame` returns a dictionary of decoded arrays in selective mode; legacy raw/RGB modes return the previous NumPy array format. Per-frame mass and time metadata are retained for every recording.

The viewer receives a mode availability catalog from the local server. It computes a requested view only when the dependencies exist, caches recent frame payloads and rendered images, and sends RGB8 to the browser. Unavailable modes are individually disabled. The original no-loading-message change is preserved. The point inspector lists numerical values only when available; baked RGB gives RGB bytes, not invented densities/genes. Old raw files use their manifest architecture (31 or 37 fields); full fields are not recoverable from selective data. A full checkpoint restart workflow remains outside this update.

## Validation and limitations

Run `python test_visualizations.py` from CUDA/ with NumPy. CPU tests cover all 48 modes on both C28 and C34, each individual selection (including fixed RGB aliases), dependency pruning, selected-data round trips, reconstruction within two RGB levels, scalar Hamiltonian RHS and source signs against existing engine CPU references, raw/shuffled/raw/RGB/mixed ZIPs, extracted duplicates, and point inspector. HTTP endpoints were also exercised successfully on synthetic fixtures. Notebook Python and JavaScript syntax checked. Actual CUDA execution was not available during authoring; the new selective path compares a tiny GPU sample against CPU results on startup when `selfTest` is enabled. Browser interactive playback could not be exercised due to the author's browser policy blocking localhost; it needs a smoke test on your machine. No measured CUDA or viewer throughput claims. Keep old copies until confirmed.


## C36 extension (canonical conversion; base commit b5fc9f425ba0c75d20d410c7a6325b9c86df8047)

The preceding C28/C34 descriptions remain valid for those architectures. C36 uses 39 complex fields and 36 decoded genes. `fullFields` is 312 bytes/pixel (78 MiB at 512²); `genome` is 148 bytes/pixel, `couplings` is 24 bytes/pixel, `spinorPhases` is 296 bytes/pixel including component densities. Each RGB8 mode is still 3 bytes/pixel. `couplings` order is G12, G13, G23, C12, C13, C23; `Gc` and `frequencyShift` are not present. C36 uses the new reference-relative decoder and its own conversion rates, not the C28/C34 pair-conversion equations. The `alignment` and `tailAlignment` views are still available as spinor coherence diagnostics, but do not enter C36 physics.

| C36 recording identifier | Meaning |
|---|---|
| `conversionRGB` | Numerical C12,C13,C23, RGB intensity from 0 to 1; `rgb:conversionRGB` bakes it |
| `C12`, `C13`, `C23` | Individual nonnegative neural conversion coefficients |
| `collectivePhase` | Corrected genomic phase Phi and genomic density |
| `referenceFraction` | `abs(Z0)^2/n`, recorded with n for density masking |
| `conjugateMagnitude` | Norm of normalized imaginary quadratures Y/sqrt(n), with density mask |
| `transferA`, `transferB`, `transferC` | Signed transfers 1→2, 3→2, 3→1 respectively |
| `source2` | Sum of transfers 1→2 and 3→2 |

Use the `rgb:` prefix to bake any of the new non-selector views. C36 local dynamics are defined in C36_README.md. C28/C34 notebooks and their recording semantics have not changed. The new shared viewer can read all three CUDA architectures.

## C36-P extension (population encoding)

Architecture ID `c36p` has the same six coupling channels and byte counts as C36, but uses theta=L f with f_k=|Z_k|²/n and Q=sum |Z_k| Z_k/sqrt(n). Sources use Q instead of the canonical C36 amplitude chi. See C36P_README.md. `genes` can be derived directly from component densities without phases. The raw format identifier is `simnls-c36p-raw-block-v1`; selective and densityRGB formats remain unchanged. Two additional modes:

| Identifier | Meaning | Numerical storage |
|---|---|---|
| `phaseCoherence` | Population-weighted phase coherence, abs(Q)/sqrt(n) | One float32 plus rho2 for rendering |
| `populationConcentration` | Normalized population purity, (37 sum f_k²−1)/36 | One float32 plus rho2 for rendering |

Use `rgb:phaseCoherence` or `rgb:populationConcentration` for a fixed 3-byte/pixel image. `collectivePhase` stores arg Q and |Q|², unlike canonical C36 (where the second channel is n). `alignment` remains the old double-phase diagnostic only. `referenceFraction`, `conjugateMagnitude`, `tailAlignment` and `relativeSpinorPhase` are unavailable in C36-P; older architectures are unchanged. The shared viewer reads all four CUDA architectures. The new notebook contains the shared catalog, and old self-contained notebooks need no changes.
