# Spinor NLS

A WebGL2 simulator for the two scalar fields and seven-component spinor in [the spinor evolution specification](spinor_nls_evolution_spec.md). It uses the phase-and-amplitude decoder (Variant A), the A6 density-conditioned interaction energy, and its complete Hamiltonian derivatives.

The architecture selector also offers the H24 model from [the addendum](markdown_addendum.md), with 24 decoded weights and biases and a fully connected 3–3–3 network. Select an architecture and reset to apply it. H24 starts at a 128² grid and Δt = 0.005. Its weight and bias gains apply on reset, and the fixed-genome control starts at zero with editable raw genes. The selected-gene view and inspector show raw and effective genes. H24's all-gene variation includes all 24 coordinates.

[H30](markdown_addendum_h30.md) adds a fourth neural output for coherent scalar conversion and two polarization coordinates for spin–orbit coupling. It starts at 128² and Δt = 0.005. Set conversion η and spin–orbit ν independently in **Physical coefficients** and reset. The decoupled preset disables the two local interaction strengths and leaves ν at the entered setting. With conversion, the diagnostics track conservation of combined scalar mass and spinor mass. The Field view menu includes conversion, scalar exchange, and polarization views.

H30 uses the same Perlin density and common-phase textures as H24. Its internal textures use smooth, seeded Fourier modes on the periodic domain with a range of spatial frequencies and directions. A separate smooth periodic angle sets the initial motility direction and avoids singular normalization of the two motility coordinates. Noise amplitude zero still gives uniform initial fields.

[C28](markdown_addendum_c28.md) couples scalar and spinor material through reciprocal pair conversion, with scalar mixing, background-dependent phase shifts, and a weakly defocusing third fluid. Its current preset uses a 256² grid, box length 128, seed 420, and Δt = 0.01. Its periodic Fourier genome textures and seeded relative phases give reproducible initial conditions. The C28 views show signed transfer and coherence. Diagnostics track total mass, individual family mass changes, integrated sources, and the maximum midpoint residual for a local probe at the sampled state. Current magnitudes use periodic centered differences. Density changes compare successive diagnostic samples and are normalized by twice the total mass.

[C36](markdown_addendum_c36_transport.md) extends C28 with a genome-controlled vector potential for the scalar fluids. It uses Δt = 0.005 and initializes the eight added spinor components with 8% of the spinor density. Select **C36** and click **Reset**. The C36 field views show the vector potential, mechanical currents, transport outputs, and transport forces. The diagnostics include the transport energy correction and the largest midpoint residual in the last batch. If a transport solve misses the tolerance, the batch is discarded. The transport controls are part of the same copy/paste settings JSON as the other physical coefficients.

## Run the spinor simulator

From the repository root, run `npm run dev` (or `node server.js`) and open <http://localhost:5173/>. Start with **Run**, or select **Step** to advance once. A browser with WebGL2 and `EXT_color_buffer_float` is required. `npm run build` (or `node build.js`) writes a static app to `spinor/dist/` for HTTP hosting.

For GitHub Pages, set the repository's Pages source to **GitHub Actions**. The Pages workflow tests and builds pushes to `main`, then publishes `spinor/dist/` at the site root. It can also be run manually from the Actions tab.

The simulator starts paused with periodic noise seeded with **42**. Enter a **Noise seed** or select **Generate a seed**, then **Reset** to load it. **Noise frequency** controls the spatial scale of the initial textures. Frequency, grid, seed, and physical coefficients take effect on reset. Use the same seed, frequency, and domain to sample the same continuous textures at a different resolution.

**Noise amplitude (×)** controls the initial density, phase, and spinor perturbations. Use 0 for uniform initial fields or 1 for the standard amplitude. Apply changes with **Reset**. H24 offsets each internal noise texture within the periodic domain to avoid shared lattice zeros during spinor normalization.

The solver uses a periodic Fourier kinetic step and the frozen-star midpoint update. GPU passes process packed complex fields, keep the midpoint inside the local shader, and reuse the spectrum across batches. Mass, energy, and spectral-tail diagnostics use GPU reductions. The displayed tail is the fraction of kinetic energy in modes for which either wave-number coordinate reaches three quarters of its Nyquist limit. The inspector reads the selected cell. JSON export includes the run configuration and diagnostics, and CSV export includes the diagnostic samples.

**Use suggested Δt** sets a starting timestep to min(0.01, 0.16 Δx²/max(d₁,d₂,d₃)) from the currently entered grid, box size, and dispersion coefficients. Reset applies it. This heuristic does not account for nonlinear densities or guarantee accuracy or stability. Compare smaller timesteps and monitor the diagnostics. FPS counts completed simulation batches per second and steps/s counts completed solver steps, including rendering, synchronization, and diagnostics. Both are measured while running and depend on browser refresh and hardware.

**A gene variation**, **B gene variation**, and **All gene variation** show the root-mean-square change in the selected decoded genes between each cell and its four nearest neighbors, divided by grid spacing. Dark blue indicates spatial consistency and yellow indicates stronger variation. The views wrap at the domain edges and only compare cells with spinor density at or above 0.08. Gray marks cells without a usable comparison. The cell inspector shows the change per unit distance and the number of neighbors used. Use the corresponding gene color view or inspector values to tell which genes are present within a consistent region.

**Custom genetic color key** projects all decoded genes into three fixed color channels and applies a repeating sine mapping. Similar genomes produce similar colors locally, while different genomes can share a color. Color sensitivity controls the rate of repetition. The view fades to black at low spinor density and shows the spinor's decoded genome in both dynamical and fixed-genome modes.

Turn on **Copy cell on click** in the field toolbar to copy each clicked cell's inspector values, coordinates, step, and simulated time as tab-separated text.

The **Phase** views show the absolute phase of either scalar fluid or any spinor component. **Spinor phase relative to Z₀** shows the selected component's phase minus the phase of Z₀, wrapped to a single turn. Red represents zero and cyan represents ±π. Brightness follows the amplitude, using the smaller amplitude in the relative view, so phase fades near nodes. The inspector reports the selected phase in radians.

Run `node --test` for the CPU checks. With the dev server running, open <http://localhost:5173/spinor/webgl-check.html> to compare the WebGL2 FFT, dynamics, and diagnostics with the double-precision reference on a small grid.

## Previous version · 4×4 NLS laboratory

A local browser simulator for four interacting fluids, each with four complex wave components. The twelve densities in the other three fluids encode the parameters of a local 4–2–4 neural interaction network for each fluid. No network is trained.

## Run

Start the same development server and open <http://localhost:5173/index.html> for the previous simulator. Its static snapshot remains in `dist/`.

WebGL2 is selected when renderable float textures and four draw buffers are available; otherwise the application uses a float64 CPU worker. Select a backend and reset to change it. The browser's **Run WebGL self-test** compares the GPU and CPU results on a small seeded problem.

## Views and controls

Each fluid has four waves. Selected fluid RGB displays its first three densities; total density sums all four. Choose any one of the 16 waves under **Individual wave** for a grayscale density view. Parameter-source RGB displays the first three densities in one of the other fluids. The source selector identifies which of the three source groups supplies the corresponding weights or biases; its fourth density is accessible in the individual-wave view. Wave phase · hue + density shows arg(ψ) of the selected wave; Relative phase · hue + density shows arg(ψ selected × conjugate(ψ reference)) using the selected reference wave. Red indicates zero phase and cyan ±π; brightness is 1−exp(−exposure × density), using the lower density for relative phase. Densities at or below 10⁻⁸ are black for display only. Absolute phase uses the solver’s convention with the common Laplacian diagonal phase omitted; this common phase cancels in relative phase.

Architecture, timestep, wave dispersion D, β, parameter bound, encoding slope and interaction strength apply on the next batch. Switching architecture reinterprets the same 12 source densities without resetting the fields. Earlier fixed-reference configurations are rejected on import because the local-mean model has different dynamics. Grid, domain, seed and initialization variations apply on reset. Grid presets maintain h = 0.25 by setting L = n/4. Use the same L at different grid sizes to study spatial refinement and reduce Δt with h². The timestep panel shows h and DΔt/h² for the currently selected grid and domain; Use scaled Δt sets Δt = 0.08h²/D, matching the original exploratory default. This is a starting point for refinement, not a stability or accuracy guarantee. Selecting a grid preset resets L and Δt; later editing L does not automatically change Δt. The seeded initial fields use smooth periodic value noise; no smoothing is applied to evolving fields. Config export/import stores parameters and seed, not a running wave checkpoint. Older model configurations are not compatible.

## Equations

The application renders the equations below the simulator using browser-native MathML with embedded LaTeX annotations; no external math service is needed. The displayed network equations follow the selected architecture.

Let g = 0,…,3 index the fluids, i = 0,…,3 index their components, and let group indices wrap modulo four. On a periodic square [0,L)² define ρ[g,i] = |ψ[g,i]|² and R = Σ[g,i]ρ[g,i]. The other three fluids supply 12 ordered densities z[0..11]: four each from fluids g+1, g+2 and g+3. Each parameter is encoded by

    z̄ = (1/12) Σ[k=0..11] z[k]
    θ[k] = B tanh(K (z[k] − z̄)),  k = 0,…,11.

B is the nonnegative parameter bound and K the nonnegative encoding slope. The mean is evaluated independently at each location and time from the 12 source densities for that fluid; it is not a spatial average or a separate evolving field. A source below the local mean gives a negative parameter; one above it gives a positive parameter. All parameters vanish when the sources are equal, and small contrasts can make the interaction initially weak. Before tanh the offsets sum to zero, but their nonlinear encoded values do not necessarily sum to zero. Since each encoded parameter depends on the local mean, all 12 source densities influence it.

With x[i]=ρ[g,i], choose one of two 12-parameter architectures. Index θ from zero. Architecture B (the default) uses six input weights, two biases and four output weights:

    h₁ = tanh(θ[6] + θ[0]x[0] + θ[1]x[1] + θ[2]x[2]) − tanh(θ[6])
    h₂ = tanh(θ[7] + θ[3]x[1] + θ[4]x[2] + θ[5]x[3]) − tanh(θ[7])
    y[i] = θ[8+i] (h₁ + s[i] h₂),  s = (+1,−1,+1,−1).

Architecture A uses eight input weights, two biases and two output weights. Each hidden neuron sees all four input densities; its output patterns are fixed:

    h₁ = tanh(θ[8] + Σ[j=0..3] θ[j] x[j]) − tanh(θ[8])
    h₂ = tanh(θ[9] + Σ[j=0..3] θ[4+j] x[j]) − tanh(θ[9])
    y[i] = θ[10] h₁ + θ[11] q[i] h₂,
    q = (1, 1/3, −1/3, −1). Both architectures use

    V[g,i] = λ y[i] + βR²,
    i ∂t ψ[g,i] = −(D/2) Δψ[g,i] + V[g,i]ψ[g,i].

Here λ is the nonnegative interaction-strength control and D > 0 controls the strength of wave dispersion (default D = 1). Increasing D modifies the PDE and can shift characteristic scales; it does not damp or remove high-frequency modes, and need not prevent short-wavelength growth for nonreciprocal coupling. The zero connections and output sign pattern of B and fixed output patterns of A are architectural choices: neither has a fully independent output layer. The same 12 densities have different parameter roles in A and B; the source selector labels identify them. Subtracting zero-input hidden activations makes the neural potential vanish if the fluid's four input densities are zero. Since each |hₖ| ≤ 2 and |θ[k]| ≤ B, the neural contribution is bounded in magnitude by 4λB. No final output tanh is used. If β > 0, the added βR² contribution is not bounded by that limit.

Each potential is real and each wave's mass is conserved in the continuum model. The source densities evolve through their own NLS equations; they are not attached genomes. Coupling is local and can be nonreciprocal. Bounded neural potential does not establish total-energy conservation, global regularity, macroscopic persistence, or evolutionary behavior. There are no resources, population replacement, fitness, gain/loss, or externally imposed organisms.

## Numerics and diagnostics

The CPU backend stores 32 float64 values per cell. The WebGL2 backend stores them in eight RGBA32F textures per state; two passes per split substep write four textures each, reading the same previous state. On an even periodic grid the local phase half-step is followed by horizontal even, horizontal odd, vertical even half-steps, vertical odd full-step, and the reverse three half-steps, then a phase half-step. Each bond applies an exact two-site wave rotation. The five-point Laplacian's constant diagonal 2D/h² is omitted as a common global phase.

The display reports all sixteen relative mass drifts, maximum density, and the largest of sixteen density roughness values. For each wave this statistic is Σ[(ρ[x+1,y]−ρ[x,y])²+(ρ[x,y+1]−ρ[x,y])²] / (8 Σ[ρ−mean(ρ)]²), using periodic neighbors; a perfectly constant density is reported as unavailable. It is zero for smooth constant-neighbor values, 0.5 for grid-alternating stripes, and 1 for a perfect checkerboard. This is a dimensionless grid-relative contrast measure, not a power spectrum or convergence test, and it can change with resolution even for the same physical field. It is evaluated with periodic diagnostics, approximately once per second while running. It pauses on nonfinite or extreme density; GPU diagnostics read back roughly once per second and when paused, and the displayed step identifies the snapshot. Float32 GPU roundoff accumulates. A GPU fence bounds work in flight and counts completed steps; displayed throughput includes rendering, synchronization and occasional diagnostics. With one step per frame display refresh caps steps/s. A large batch can block while GPU commands are submitted.

`node --test` checks the local-mean mapping, common-offset invariance, signs and bounds, density roughness on uniform, stripe and checkerboard fields, both neural architectures, display phase and relative-phase invariance, vacuum response, each wave's mass, adjustable dispersion scaling, deterministic initialization and linear plane-wave time refinement. The browser self-test compares all sixteen wave fields against a 16² float64 reference after 20 steps for each architecture; an in-app browser run showed maximum absolute differences of 2.24×10⁻⁶ (A) and 2.33×10⁻⁶ (B) at D = 1.7. Long-time GPU agreement, fixed-domain spatial refinement and laptop throughput have not been established. Large DΔt/h² can introduce splitting error, regardless of pairwise unitarity.

