# Spinor NLS addendum: fully connected 24-gene model

Implementation target: [Robert-Wegner/simNLS](https://github.com/Robert-Wegner/simNLS), `main`, spinor application. This is an additive specification, not a replacement for `spinor_nls_evolution_spec.md`. Preserve the existing six-gene model and its behavior, presets, tests and entry point. Add a selectable 24-gene model in parallel. No repository modifications are made by this document.

## 1. Purpose and scope

The aim is to investigate whether local Hamiltonian wave dynamics can produce persistent information-bearing structures, where the information encodes the physical interaction laws that influence its own evolution. The new model increases the expressive power of the interaction law, not the number of physical fluid families. There are still three families, no species labels, no agents, no spatial nonlocality, no extra spatial dimensions, no transport equations, no externally trained network and no explicit reproduction or mutation law. Heredity and evolutionary behavior are hypotheses to test, not guaranteed properties.

The existing six-gene conditional coupling architecture remains the control. The new architecture is a fully connected 3 → 3 → 3 MLP with one hidden layer, tanh at both layers, and all 24 weights and biases decoded from the spinor. A 3 → 2 → 3 network would have 17 genes; a 3 → 4 → 3 network would have 31. Only implement K=24 for this addendum unless generalizing is convenient.

## 2. State and baseline physics

On the periodic square $\Omega=\mathbb T_L^2$, evolve

$$\Psi=(\psi_1,Z_0,Z_1,\ldots,Z_{24},\psi_3)^T\in\mathbb C^{27},\qquad Z\in\mathbb C^{25}.$$

Every field depends only on $(x,y,t)$. Define $\rho_1=|\psi_1|^2$, $\rho_2=n=Z^\dagger Z$, $\rho_3=|\psi_3|^2$. The baseline nonlinear potentials remain

$$f_1(\rho)=-a_1\rho+b_1\rho^2,\quad f_2(n)=a_2 n,\quad f_3(\rho)=-a_3\rho/(s_3+\rho).$$

Dispersion coefficients $d_1,d_2,d_3>0$; all 25 spinor components have the same $d_2$. The baseline energy densities are

$$U_1(\rho)=-a_1\rho^2/2+b_1\rho^3/3,\quad U_2(n)=a_2 n^2/2,\quad U_3(\rho)=-a_3[\rho-s_3\log(1+\rho/s_3)].$$

The cubic defocusing spinor baseline discourages localization independently of the genetically controlled interactions. It is not changed by this extension.

## 3. Genome decoder and normalization

For $k=1,\ldots,K=24$, let $H_k=e_0e_k^T+e_ke_0^T$. At $n>0$,

$$\theta_k=Z^\dagger H_k Z/n=2\operatorname{Re}(\overline Z_0 Z_k)/n.$$

At exact vacuum use $\theta=0$ as a computational convention. The decoder is invariant under multiplication of the spinor by any nonzero complex scalar, and $\|\theta\|_2^2\le4|Z_0|^2(n-|Z_0|^2)/n^2\le1$. Do not renormalize theta or Z dynamically. The genes are correlated by this unit-ball constraint, not independent hypercube coordinates.

Use a fixed scaling to compensate for the typical small raw coordinates at larger K:

$$s_w=g_w\sqrt{K/3},\qquad s_b=\eta_b\sqrt K,$$

with defaults $g_w=1$, $\eta_b=0.3$. Both gains are fixed physical parameters during a run. At K=24, $s_w=\sqrt8$ and $s_b\approx1.46969$. These are exploratory gains, not a guarantee of matching the six-gene interaction strength. Do not silently multiply by the old gain=2 as well. If a separate activation gain is later introduced its chain-rule factors must be included. Bounded tanh outputs and compact raw genome space imply bounded effective weights and derivatives for fixed gains, but larger derivatives can increase stiffness.

### Exact layout (zero-based array indices)

| raw theta indices | effective block | layout |
|---|---|---|
| 0..8 | W1 | row-major 3×3 |
| 9..11 | b1 | 3 |
| 12..20 | W2 | row-major 3×3 |
| 21..23 | b2 | 3 |

In array notation `theta[j]` corresponds to mathematical $\theta_{j+1}$ and $Z_{j+1}$. Effective weights equal `sw * theta[j]`; biases equal `sb * theta[j]`. Use this same order for CPU, GLSL, UI, export, initial conditions, and derivative arrays.

## 4. Network and interaction energy

Define $q_i=\rho_i/(r_i+\rho_i)$ with $r_i>0$, $q_i'=r_i/(r_i+\rho_i)^2$, and the centered dimensionless input $X=2q-\mathbf1$. (Use `X` or `input` in code to distinguish from spatial position.)

$$h=\tanh(W_1X+b_1),\qquad G=\tanh(W_2h+b_2),\qquad G=(G_{12},G_{13},G_{23})^T.$$

Here NN bias vectors b1,b2 are distinct from the scalar baseline coefficient b1; use `bias1`, `bias2` in code. All activations are componentwise. The existing interaction energy structure is unchanged:

$$m(q)=(q_1,q_1q_3,q_3)^T,\quad F=m^TG,\quad \mathcal W=\lambda q_2 F.$$

The factor $q_2$ ensures that genetically controlled interaction energy disappears when the information-bearing fluid is absent, and its influence saturates. $|\mathcal W|\le3\lambda$. This bound concerns the energy, not a K-independent bound on derivatives. The network controls conditional interactions (including effective density-dependent self-potentials in the presence of other fluids); it cannot replace the isolated baseline terms.

## 5. Exact analytic derivatives

All partial derivatives with respect to q hold raw theta fixed, and vice versa. Define

$$\delta_2=m\odot(1-G^2),\qquad \delta_1=(W_2^T\delta_2)\odot(1-h^2).$$

Then

$$\nabla_q F=(G_{12}+q_3G_{13},\ 0,\ G_{23}+q_1G_{13})^T+2W_1^T\delta_1.$$

The direct term differentiates m; the factor two differentiates the centered inputs. The raw genome gradient, in the exact layout above, is

$$\nabla_\theta F=\operatorname{concat}\big[s_w\operatorname{vec}_{row}(\delta_1 X^T),\ s_b\delta_1,\ s_w\operatorname{vec}_{row}(\delta_2 h^T),\ s_b\delta_2\big].$$

Both bias and weight scaling factors are essential. In code return the existing `interaction` shape `{ coupling, F, dq, dg }` where `dg` is the gradient with respect to **raw** theta. All 24 derivatives feed the spinor; none are training updates. Avoid finite differences on GPU.

## 6. Complete PDE

The energy is

$$E=\int_\Omega[\tfrac{d_1}{2}|\nabla\psi_1|^2+\tfrac{d_2}{2}\|\nabla Z\|^2+\tfrac{d_3}{2}|\nabla\psi_3|^2+U_1+U_2+U_3+\mathcal W]dx.$$

Define

$$V_1=f_1(\rho_1)+\lambda q_2 q_1' F_{q_1},\quad V_3=f_3(\rho_3)+\lambda q_2 q_3' F_{q_3},$$
$$\gamma_k=\frac{\lambda}{r_2+n} F_{\theta_k},\quad \alpha=a_2 n+\lambda q_2'(F+q_2 F_{q_2})-\sum_{k=1}^{24}\gamma_k\theta_k.$$

Here q2' means differentiation with respect to n. The factor $q_2/n=1/(r_2+n)$ has already been simplified to avoid division by n. The final equations are

$$\begin{aligned}
i\partial_t\psi_1&=-\tfrac{d_1}{2}\Delta\psi_1+V_1\psi_1,\\
i\partial_t Z_0&=-\tfrac{d_2}{2}\Delta Z_0+\alpha Z_0+\sum_{k=1}^{24}\gamma_kZ_k,\\
i\partial_t Z_k&=-\tfrac{d_2}{2}\Delta Z_k+\alpha Z_k+\gamma_kZ_0,\quad k=1,\ldots,24,\\
i\partial_t\psi_3&=-\tfrac{d_3}{2}\Delta\psi_3+V_3\psi_3.
\end{aligned}$$

These are the Hamiltonian variational derivatives of E with respect to the conjugate fields. In particular, differentiating the decoder gives $(H_k-\theta_k I)Z/n$, accounting for the subtraction in alpha. The local spinor operator remains a real symmetric star matrix, not a dense 25×25 operator. At exact spinor vacuum its product with Z vanishes; normalized genes themselves are undefined there. No division by n should be introduced into gamma. The existing normalized-amplitude GPU decoder is a good starting point. Do not introduce an epsilon in only the decoder while keeping the unregularized Hamiltonian derivatives.

For regular periodic solutions, E and the three separate masses $\int\rho_i dx$ are conserved. Individual spinor component masses are generally not conserved. Local genetic change satisfies $\dot\theta_k=i\sum_l\gamma_l z^\dagger[H_l,H_k]z$ with $z=Z/\sqrt n$ when spatial terms are ignored. In particular a purely real normalized spinor has zero instantaneous local gene derivative, but subsequent motion need not vanish. This is Hamiltonian dynamics, not gradient descent. No theorem of persistent heredity or global regularity is claimed.

### Frozen genome control

Retain the existing `fixed` preset semantics. Evaluate F and dq with a fixed raw 24-vector instead of decoded genes and set all gamma to zero. Then alpha has no gamma subtraction. Use the same frozen phenotype for energy diagnostics. A reasonable deterministic default control vector is generated by a fixed seed and normalized to norm 0.6 (or expose zero and user-editable vectors); validate norm <=1 for comparisons to attainable dynamic genomes. Do not freeze decoded genes by repeatedly overwriting the spinor.

## 7. Initial conditions and defaults

Reuse the existing periodic Perlin noise and physical initialization as closely as possible for a controlled comparison. Default physical densities [0.45,0.55,0.45], each multiplied by the existing small smooth perturbation (0.08 times periodic noise). Retain common phases 0.3 times noise. Use a separate deterministic RNG stream for new internal fields so baseline density and phase noise can match the old model at the same seed.

For the new model only, generate smooth independent real fields A_k and B_k from periodic noise. Set v=A+i epsilon_phase B, with epsilon_phase=0.5 by default (0 if relative phases are disabled). Normalize u=v/||v||; if ||v|| is zero use a deterministic unit basis vector, or add a small constant to A_1 before normalizing to avoid degeneracy. Then initialize

$$Z_0=\sqrt{n/2}e^{iS},\qquad Z_k=\sqrt{n/2}e^{iS}u_k.$$

This ensures theta=Re(u) and gives the reference component half the density, avoiding the weak decoder produced by equal density across all 25 components. Smooth initial noise is an initial condition, not continuous stochastic forcing. This initialization differs from the old `encode`-based initialization; preserve that old behavior. For comparisons also offer a matched raw-norm preset (e.g. existing encode generalized to K) if useful. No fixed list of genomes is seeded.

| Parameter | Default |
|---|---:|
| K | 24 |
| L | 64 |
| grid | 128 initially; 256 selectable |
| dt | 0.005 initially |
| seed | 42 |
| noiseScale | 1 |
| d1,d2,d3 | 1,0.8,0.8 |
| a1,b1,a2,a3,s3 | 2,1.5,0.7,1,1 |
| r1,r2,r3 | 1,1,1 |
| lambda | 2 |
| weightGain | 1 |
| biasGain | 0.3 |
| relativePhases | true |
| epsilon_phase | 0.5 |

The smaller grid and dt are exploratory performance/stability starting points, not rigorous bounds. For direct comparisons use identical grid, physical parameters, seed and dt. The old gain/center controls remain only for the old model; new model uses fixed centered input 2q-1 and the two new gains. Gains may be editable before reset. If changed mid-run, restart energy baseline and explicitly label the change as external forcing.

## 8. Numerical integration: reuse the existing algorithm

Use the existing Fourier split-step kinetic / local nonlinear / kinetic scheme. For duration h, Fourier component of fluid family i rotates by exp(-i d_i |k|^2 h/2). No convolution is added to the physical PDE.

For a frozen local spinor operator let $Y=(Z_1,\ldots,Z_K)$, $b=\gamma$, $R=\|b\|$, $T=b^T Y$ (complex), $x=hR$, $m=h\operatorname{sinc}(x)$ and $v=-\tfrac12[h\operatorname{sinc}(x/2)]^2$. Here sinc(0)=1. Then

$$Z_0^+=e^{-ih\alpha}(\cos(x)Z_0-imT),$$
$$Y^+=e^{-ih\alpha}[Y+b(vT-imZ_0)].$$

Scalar components rotate by exp(-ih V_i). This exact frozen update is O(K); evaluate from the original input, not partially overwritten state. Use the existing small-argument sinc approximation. For state-dependent coefficients, use the existing exponential midpoint predictor: half-step from initial coefficients to predict midpoint, recompute all coefficients there, then full frozen step from the original state. This is formally second order for smooth states, norm-preserving up to roundoff, not an exactly energy-conserving method. At vacuum nonsmoothness can complicate convergence. Do not replace it by explicit Euler or gradient descent.

## 9. Repository integration (observed main tree)

Repository inspected through GitHub: [spinor directory](https://github.com/Robert-Wegner/simNLS/tree/main/spinor). Observed files include `model.js`, `reference.js`, `initial.js`, `gpu.js`, `shaders.js`, `app.js`, `index.html`, `webgl-check.js`; tests in `test/spinor.test.js`. The current model hardcodes 9 complex fields, stride 18, K=6 and 5 RGBA32F array layers. The current GPU already batches MRT outputs and uses array textures. CPU reference FFT already accepts a width argument but its callers and diagnostics use fixed model constants. Source tree may change; verify current checkout before edits.

Recommended approach: a model descriptor with ID, K, component count, stride, family mapping, gene names, defaults, interaction evaluator and shader specialization. Keep the existing API/default model working for old tests, or implement an isolated sibling module if safer. UI model selector with reset on model change, not live reinterpretation of state. No changes to unrelated root-level simulations. Check build/deployment so both modes remain reachable.

### CPU and GPU layout

For K=24: 27 complex fields, stride 54 real numbers. Component indices: psi1=0, Z_j=1+j (j=0..24), psi3=26. Pack two complex numbers per RGBA32F texel, 14 array layers. Layer 0=(psi1,Z0); layers 1..12=(Z_{2l-1},Z_{2l}); layer 13=(psi3,padding). Keep padding zero. CPU interleaved psi3 offset=52; old offset=16 remains in K6. Generalize final layer logic rather than adding unrelated special cases. Family map [0, ...25 copies of 1, 2].

- `spinor/model.js`: keep current K6 interaction; implement new descriptor and analytical MLP evaluator; dimension-aware densities/decode/encode/coefficient and frozenAdvance helpers. Preserve `fixed` handling.
- `spinor/reference.js`: pass stride into FFT, use model descriptor for all loops, kinetic family and diagnostics. Keep Float64 reference independent of GPU implementation.
- `spinor/initial.js`: add new initialization without modifying old RNG output; dimension-aware allocation.
- `spinor/shaders.js`: generate compile-time constants K, component count, layer count; use fixed-size arrays/loops for GLSL ES 3.00, new MLP derivative code. Generalize Wave, coefficients, packing, kinetic phase selection, local update, spectral diagnostic and display. The old gene variation grouping assumes three pairs; replace only for new mode with full-vector RMS or norm variation, optionally selected gene. Never read and write the same texture in a pass.
- `spinor/gpu.js`: derive number of layers from model; keep existing MRT batching based on MAX_DRAW_BUFFERS and MAX_COLOR_ATTACHMENTS. Generalize upload, readback, padding, memory allocation, program creation, phase application and resource disposal. Check MAX_ARRAY_TEXTURE_LAYERS, MAX_TEXTURE_SIZE, float rendering extension, framebuffer completeness and shader compile/link errors. Do not require 14 simultaneous render attachments. Current kinetic phase texture only needs three family phases, not 27 independent phases.
- `spinor/app.js` / `index.html`: model selector, parameter controls, fixed gene editor, component phase selector, inspector, exports and legends generated from descriptor. Use names W1[0,0]... and b1[0] etc. Remove hardcoded offsets for new mode. Keep original displays intact. For new model show raw genome norm, reference fraction |Z0|²/n, selected raw/effective gene, three NN output channels, and optionally gamma norm. Mask undefined genome display near vacuum without changing dynamics. Export model ID and gains with snapshots.
- `spinor/webgl-check.js` and tests: parameterize or add parallel checks; keep old suite intact.

Memory: 14 RGBA32F layers at 256² = 14 MiB per wave bank (14*256²*16 bytes); three banks = 42 MiB, excluding auxiliary textures and driver overhead. Old 5-layer bank is 5 MiB. At 128² new bank is 3.5 MiB. Existing packed local shaders may recompute whole-cell nonlinear evolution once per MRT batch. First implement correctness; profile before optimizing, and if needed precompute coefficients or shared intermediates in separate textures rather than changing mathematical model. Use highp floats. Do not assume every GPU can sustain real-time speed. Provide clear errors/fallback to smaller grid.

## 10. Verification and acceptance criteria

1. Existing `npm test` and old WebGL checks still pass; old initial state and trajectories are unchanged for same parameters.
2. New model shape tests: 24 genes, 27 components, 54 stride, 14 layers, correct psi3 offset, round-trip packing/unpacking including final padding.
3. Independent central finite differences of F in each of 3 q and 24 raw theta directions at random interior states; verify dq/dg including the scales and centered-input factor. Check zero gains and zero theta, and compare explicit hand-computed cases. For finite differences of theta near boundary choose interior test points (no clipping).
4. Check complex Hamiltonian derivatives against central differences of local energy: real/imag derivative equals twice real/imag of the Wirtinger derivative. Check vacuum and tiny-density finite outputs, global-phase invariance of decoded genes, norm <=1.
5. Check frozen star exponential against independent dense reference or high-accuracy ODE integration; test gamma=0, small gamma and random states. Check local preservation of rho1,n,rho3 and midpoint second-order convergence.
6. GPU versus Float64 reference on small periodic grids for both models, including all 27 components and nontrivial relative phases. Test odd final packed component and MRT batching on hardware supporting only four draw buffers. Use reasonable Float32 tolerances with recorded measured errors.
7. Verify full-step mass conservation and energy convergence under dt halving; report high-frequency kinetic energy tail using existing diagnostic. Test lambda=0, fixed genome, zero weight gain (bias-only), and active genome. Monitor gamma norm and genetic autocorrelation. Compare 128/256 grids at fixed L; don't interpret unresolved high-frequency structure as evolution.
8. Check controls, reset/switch, resource cleanup, inspection/export metadata, and build/deployment. Report real browser performance and actual GPU limitations; do not claim tests passed without running them.

## 11. Interpretation and limitations

The network can now encode nonmonotone response curves, density-window interactions and correlated responses across the three channels. These are representational possibilities, not evidence that they emerge dynamically. Hidden layers could also suppress interactions if weights/inputs are too small; output biases can dominate early behavior. Monitor activation and derivative distributions, vary fixed gains only in controlled experiments, and retain the six-gene baseline. Because internal genes are local observables of a single spinor, overlapping states can interfere and genetic identity can be lost. There is still no demonstrated template replication or genuine Darwinian selection. No new amplification, reaction-diffusion, noise forcing, resource system or nonlocal smoothing is part of this addendum.

The repository was read, not modified. The new PDE and implementation plan are proposed; numerical integration, browser testing and performance validation remain for Codex. The specific new gains, initialization and initial timestep are design choices to evaluate rather than empirically optimized values.
