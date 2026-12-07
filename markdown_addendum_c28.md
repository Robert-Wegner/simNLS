# C28 — Conservative Conversion and Coherence

## Architecture specification for simNLS / Codex

**Status:** proposed fourth simulation architecture, alongside A6, H24 and H30. This is a specification, not an implementation or a claim of observed evolutionary behavior. All parameters below are nondimensional. Implement C28 as an independently selectable model; do not silently change the other architectures or their defaults.

Repository: https://github.com/Robert-Wegner/simNLS . The repository tree inspected for this proposal contains `spinor/model.js`, `spinor/reference.js`, `spinor/gpu.js`, `spinor/shaders.js`, `spinor/h24-shaders.js`, `spinor/h30-shaders.js`, `spinor/initial.js`, `spinor/app.js`, `spinor/index.html`, `spinor/webgl-check.js` and tests for A6, H24 and H30 (main tree `37946c07bfb16dbb53994189d170592a46098b30`). Inspect the actual current code before modifying it. This addendum is self-contained for C28 physics and supersedes previous documents only for C28.

## 1. Scientific objective and design choices

A6 and H24 produce localized, slowly merging structures. H30 adds coherent scalar conversion and spin–orbit coupling; the reported effect of large spin–orbit coupling is primarily internal stripes, not sustained motility. The next experiment changes the physical constraints on persistence instead of adding more motility or more NN capacity.

The central idea is to make the three fluid families intrinsically asymmetric:

- **Fluid 1:** cubic–quintic, naturally condensing. Concentrated material can undergo coherent conversion into genomic material. Its depletion can undermine the very confinement it supplies.
- **Fluid 2:** a defocusing information-bearing spinor, with no intrinsic attraction. It can gain or lose mass via phase-sensitive conversion. Its relative phases are perturbed by fluid 3.
- **Fluid 3:** a weakly defocusing, highly dispersive scalar fluid. It produces differential shifts of genomic component frequencies and can carry converted mass and energy away from concentrated regions as waves.

The genome encodes a fully evolvable neural interaction law and modulates coherent conversion *between the two substrate fluids*. It does not choose its own direct amplification, depletion, or dephasing coefficients. It can influence these processes indirectly through density organization, phase evolution, local detuning, and internal mixing. There is no prescribed fitness, reproduction rule, death rate, noise during evolution, preferred species, particles, spatial convolution, or reaction-diffusion subsystem. All equations are autonomous, Hamiltonian and spatially local. Initial noise only prepares initial conditions.

A static sheltered blob remains possible. The hypothesis is that its material conversion, susceptibility to dephasing, and dependence on fresh concentrated material may create a dynamic trade-off between confinement, protection and amplification. Neither directional conversion nor heredity is guaranteed in a closed reversible system. Do not interpret a rise in total spinor mass as reproduction without testing information preservation.

Specific choice: retain the star decoder, use a 3→3→4 MLP (28 genes), remove spin–orbit coupling, replace fluid 3's focusing nonlinearity by weak defocusing, and add two fixed pair-conversion channels, fixed differential phase shifts, and a weak substrate conversion channel with a genome-dependent correction. No new fields beyond the 28-gene spinor. No damping, external drive, artificial mass replenishment or runtime renormalization. These choices define C28.

## 2. State, geometry and genetic decoder

Use the periodic square $\Omega=\mathbb T_L^2$ (numerical approximation to a 2D medium). The fields are

$$\Psi=(\psi_1,Z_0,Z_1,\ldots,Z_{28},\psi_3)^T\in\mathbb C^{31},\qquad Z\in\mathbb C^{29}.$$

$$\rho_1=|\psi_1|^2,\quad \rho_2=n=Z^\dagger Z,\quad \rho_3=|\psi_3|^2,\qquad q_i=\frac{\rho_i}{r_i+\rho_i},\quad q_i'=\frac{r_i}{(r_i+\rho_i)^2}.$$

For $n>0$, set $z=Z/\sqrt n$, $H_k=e_0e_k^T+e_ke_0^T$, and

$$\theta_k=z^\dagger H_k z=\frac{2\operatorname{Re}(\bar Z_0Z_k)}{n},\quad k=1,\ldots,28.$$

The attainable genome is the closed real unit ball, $\|\theta\|_2\le1$. In particular the genome is invariant to uniform complex scaling of $Z$. Use the actual normalized spinor, not an independently transported gene array. At exact vacuum choose $\theta=0$ as a computational convention. Evaluate normalized amplitudes robustly (the existing GPU decoder uses scaled amplitudes); never divide by zero. A tiny-density visibility threshold for plots is not a physical density floor. With the terms below the nonlinear force on $Z$ is zero at exact vacuum; $Z=0$ is an invariant subspace. Pair conversion is stimulated and requires a seed.

## 3. Neural architecture and explicit ordering

Let $x=2q-\mathbf1$ and define

$$h=\tanh(W_1x+b_1^{\rm NN}),\qquad G=\tanh(W_2h+b_2^{\rm NN}),$$

with $W_1\in\mathbb R^{3\times3}$, $W_2\in\mathbb R^{4\times3}$, hidden bias in $\mathbb R^3$, output bias in $\mathbb R^4$. Tanh is componentwise, $G=(G_{12},G_{13},G_{23},G_c)^T$. The NN biases are unrelated to the cubic–quintic coefficient $b_1$.

**One-based gene ordering, row-major:**

| Genes | Parameter block |
|---|---|
| 1–9 | $W_1$, rows 1–3 |
| 10–12 | hidden biases |
| 13–24 | $W_2$, rows 1–4, in output order 12,13,23,c |
| 25–28 | output biases in the same order |

Explicitly $(W_1)_{ij}=s_w\theta_{3(i-1)+j}$, $(b_1^{\rm NN})_i=s_b\theta_{9+i}$, $(W_2)_{ij}=s_w\theta_{12+3(i-1)+j}$, $(b_2^{\rm NN})_i=s_b\theta_{24+i}$, where

$$s_w=g_w\sqrt{28/3},\qquad s_b=g_b\sqrt{28},\qquad g_w=1,\quad g_b=0.3.$$

Both layers have fan-in three. Fixed scaling compensates for smaller individual raw genes at higher $K$. Do not normalize $\theta$ to unit length, clip learned weights independently, or introduce conventional NN training. Do not reuse H24's $\sqrt8$ normalization or assume its indexing matches C28. Backpropagate through the fixed scaling exactly.

## 4. Hamiltonian: the complete model

Baseline onsite potentials and energies:

$$f_1(\rho)=\epsilon_1-a_1\rho+b_1\rho^2,\quad U_1(\rho)=\epsilon_1\rho-a_1\rho^2/2+b_1\rho^3/3,$$
$$f_2(n)=\epsilon_2+a_2n,\quad U_2(n)=\epsilon_2n+a_2n^2/2,$$
$$f_3(\rho)=\epsilon_3+a_3\rho,\quad U_3(\rho)=\epsilon_3\rho+a_3\rho^2/2.$$

Here $a_1,b_1,a_2,a_3>0$. Only fluid 1 focuses. All $d_i>0$.

Introduce the local scalars

$$S=\operatorname{Re}(\bar\psi_1\psi_3),\quad B=Z^TZ=\sum_{k=0}^{28}Z_k^2,\quad P=\zeta_A\psi_1^2+\zeta_B\psi_3^2.$$

Note $B$ is a complex bilinear square, **not** $n$. Define

$$F=q_1G_{12}+q_1q_3G_{13}+q_3G_{23},\qquad J=\lambda F+2\eta_g S G_c.$$

Fixed differential-frequency matrix $D=\operatorname{diag}(\omega_0,\ldots,\omega_{28})$:

$$\omega_0=0,\qquad \omega_{2j-1}=0.35+0.65\frac{j-1}{13},\qquad \omega_{2j}=-\omega_{2j-1},\quad j=1,\ldots,14.$$

It has zero trace and spectral norm one. The deterministic pairing avoids one-sided frequency bias, but it does privilege the reference component and assigns different shifts to genes. Keep the spectrum fixed across seeds; permutation sensitivity is a later control. Put $D_Z=Z^\dagger DZ=\sum_k\omega_k|Z_k|^2$ (real).

The interaction energy is

$$\boxed{\mathcal W=q_2J+2\eta_0 S+\mu q_3 D_Z+\operatorname{Re}(P\bar B).}$$

The full energy is

$$E=\int_\Omega\left[\frac{d_1}{2}|\nabla\psi_1|^2+\frac{d_2}{2}\sum_{k=0}^{28}|\nabla Z_k|^2+\frac{d_3}{2}|\nabla\psi_3|^2+U_1(\rho_1)+U_2(n)+U_3(\rho_3)+\mathcal W\right]dx.$$

Use $i\partial_t\Psi=\delta E/\delta\bar\Psi$. This integral defines a local PDE by variation. There is no spatial integral in its right-hand side. Energy terms have separate purposes:

1. $\lambda q_2 F$: the existing density-mediated interaction law. The NN can attract, expel or organize substrate, and alter chemical potentials and internal mixing. A coupling output's sign alone does not determine the full force when it depends on density.
2. $2(\eta_0+\eta_g q_2G_c)S$: coherent scalar mixing. A weak fixed background mixing is present even in the absence of genomic material; the NN can enhance, reverse the sign, or locally reduce it. The sign of this amplitude is not a preferred direction of conversion.
3. $\mu q_3 D_Z$: relative genomic frequency shifts caused by fluid 3. This is conservative phase evolution, not irreversible decoherence. Spatially inhomogeneous exposure can generate internal phase textures and differential currents.
4. $\operatorname{Re}(\zeta_A\psi_1^2\bar B)$ and $\operatorname{Re}(\zeta_B\psi_3^2\bar B)$: reversible two-for-two wave mixing between each scalar fluid and the spinor. Fixed coefficients, not NN outputs. These are generic phenomenological Hamiltonian terms inspired by phase-sensitive four-wave mixing, not a microscopic atomic species model.

The background and genome differ in their energy offsets and dispersion. This matters because conversion breaks independent phase symmetries. Fix $\epsilon_1=0$ as the common frequency gauge. A common shift of all three offsets is physically irrelevant.

## 5. All local NN derivatives

Take partial derivatives of $J(q,\theta,S)$ at fixed $S$ when differentiating $q$, and fixed $q,S$ when differentiating $\theta$. This is important: $S$ also depends on the scalar wavefunctions and must be differentiated separately.

Let

$$m=(\lambda q_1,\lambda q_1q_3,\lambda q_3,2\eta_g S)^T,\qquad J=m^TG.$$

The backpropagation equations are

$$\delta_2=m\odot(1-G^2),\qquad \delta_1=(W_2^T\delta_2)\odot(1-h^2).$$

$$J_q=\begin{pmatrix}\lambda(G_{12}+q_3G_{13})\\0\\\lambda(G_{23}+q_1G_{13})\end{pmatrix}+2W_1^T\delta_1.$$

Pack $J_\theta$ into the 28 entries in precisely the same order as the genes:

$$\boxed{J_\theta=\left[\operatorname{vec}_{\rm row}(s_w\delta_1x^T),\ s_b\delta_1,\ \operatorname{vec}_{\rm row}(s_w\delta_2h^T),\ s_b\delta_2\right].}$$

$J_S=2\eta_gG_c$. Do not apply a second factor of $\lambda$ to these derivatives; it is already included in $m$. Do not add a direct NN gain from previous A6 controls.

## 6. Explicit componentwise PDEs

Set

$$T=\eta_0+\eta_g q_2G_c,$$
$$V_1=f_1(\rho_1)+q_2q_1'J_{q_1},$$
$$V_3=f_3(\rho_3)+q_2q_3'J_{q_3}+\mu q_3'D_Z,$$
$$\gamma_k=\frac{J_{\theta_k}}{r_2+n},\qquad \alpha=f_2(n)+q_2'(J+q_2J_{q_2})-\sum_{k=1}^{28}\gamma_k\theta_k.$$

Then

$$\boxed{\begin{aligned}
i\partial_t\psi_1&=-\frac{d_1}{2}\Delta\psi_1+V_1\psi_1+T\psi_3+\zeta_A\bar\psi_1 B,\\
i\partial_t\psi_3&=-\frac{d_3}{2}\Delta\psi_3+V_3\psi_3+T\psi_1+\zeta_B\bar\psi_3 B,\\
i\partial_t Z_0&=-\frac{d_2}{2}\Delta Z_0+(\alpha+\mu q_3\omega_0)Z_0+\sum_{k=1}^{28}\gamma_kZ_k+P\bar Z_0,\\
i\partial_t Z_k&=-\frac{d_2}{2}\Delta Z_k+(\alpha+\mu q_3\omega_k)Z_k+\gamma_k Z_0+P\bar Z_k,\qquad k=1,\ldots,28.
\end{aligned}}$$

Every coefficient is evaluated at the same local state. The spinor's internal matrix $\alpha I+\sum\gamma_kH_k+\mu q_3D$ is Hermitian; the anomalous term $P\bar Z$ is not a complex-linear matrix acting on $Z$. The latter exchanges mass with the substrate. Do not evolve it using the H24/H30 frozen Hermitian exponential as though it conserved spinor mass.

Derivation checks: $\partial_{\bar Z}\theta_k=(H_k-\theta_kI)Z/n$ and $q_2/n=1/(r_2+n)$. Also $\partial_{\bar Z}\operatorname{Re}(P\bar B)=P\bar Z$, $\partial_{\bar\psi_1}\operatorname{Re}(P\bar B)=\zeta_A\bar\psi_1B$ (all conversion constants real). The explicit derivative of $S$ produces $T\psi_3$ and $T\psi_1$. Omitting any of these reciprocal terms breaks the intended Hamiltonian.

## 7. Exact balances and limits

Define $j_i=d_i\operatorname{Im}(\bar\psi_i\nabla\psi_i)$ for $i=1,3$ and $j_2=d_2\operatorname{Im}(Z^\dagger\nabla Z)$. No spin–orbit current in C28. Set

$$s_A=2\zeta_A\operatorname{Im}(\psi_1^2\bar B),\quad s_B=2\zeta_B\operatorname{Im}(\psi_3^2\bar B),\quad s_c=2T\operatorname{Im}(\bar\psi_1\psi_3).$$

The pointwise continuity equations are

$$\partial_t\rho_1+\nabla\cdot j_1=s_c-s_A,\qquad \partial_t n+\nabla\cdot j_2=s_A+s_B,\qquad \partial_t\rho_3+\nabla\cdot j_3=-s_c-s_B.$$

Thus the only generic family-mass invariant is

$$M=\int_\Omega(\rho_1+n+\rho_3)dx,$$

and the energy $E$ is conserved. The continuous translationally invariant model also conserves canonical momentum. The PDE is time reversible under conjugation and reversal of time (real fixed coefficients). Individual masses are expected to vary; report the change rather than label it numerical drift. If all conversion amplitudes vanish, all three masses are separately conserved. If $\zeta_A=\zeta_B=0$, spinor mass is conserved even if scalar conversion remains. With $\psi_1=\psi_3=0$, C28 reduces to the defocusing spinor NLS with common frequency offset; it still preserves a uniform normalized internal orientation. It does NOT create obligatory substrate dependence or guaranteed death in a vacuum.

Stability of the energy: the pair terms obey $|\operatorname{Re}(P\bar B)|\le (|\zeta_A|\rho_1+|\zeta_B|\rho_3)n$. The $n,\rho_3$ quadratic form remains positive definite when $\zeta_B^2<a_2a_3$. The mixed $\rho_1 n$ term can be absorbed in part of this positive form plus a quadratic term in $\rho_1$, dominated by the positive quintic energy $b_1\rho_1^3/3$. The density NN energy is bounded, $|\lambda q_2F|\le3|\lambda|$, the scalar mixing is bounded by $(|\eta_0|+|\eta_g|)(\rho_1+\rho_3)$, and $|\mu q_3D_Z|\le|\mu|n$. Hence at fixed total mass on the finite periodic domain the Hamiltonian is bounded below and controls positive gradient energy (for the stated strict inequality and positive dispersions). This does not exclude unresolved small-scale dynamics. Treat $|\zeta_B|<\sqrt{a_2a_3}$ as a safe design constraint, not a complete PDE stability theorem.

## 8. Why these physical asymmetries could matter

### 8.1 Condensation and conversion compete

For the isolated cubic–quintic material, the pressure is $p_1=\rho f_1-U_1=-a_1\rho^2/2+2b_1\rho^3/3$. Its nonzero zero-pressure bulk density is $\rho_*=3a_1/(4b_1)=1$ for the defaults below. The chemical potential there is $f_1(1)=-0.5$. At the proposed diffuse initial mean $\rho_1=0.45$, $f_1'(\rho_1)=-0.65$, so the isolated homogeneous fluid is modulationally unstable. Its fastest growing wavenumber satisfies $k_*^2=-2\rho_1 f_1'(\rho_1)/d_1=0.585$, giving wavelength about 8.2 and rate $-\rho_1 f_1'=0.2925$. These are isolated-fluid estimates, not predictions for the coupled system.

For insight into conversion, freeze a spatially uniform coherent pump $\psi_1=\sqrt{\rho_1}e^{-i\mu_1 t}$, neglect other interactions and backreaction, and examine a small spinor component in the rotating frame. For a Fourier mode and its conjugate partner the linearized equation is of the form

$$i\dot u_k=\delta_k u_k+\zeta_A\rho_1\bar u_{-k},\qquad \delta_k=\epsilon_2+d_2|k|^2/2-\mu_1.$$

A pair of eigenvalues yields exponential amplitude amplification with rate $\sigma_k=\sqrt{(\zeta_A\rho_1)^2-\delta_k^2}$ if the radicand is positive; otherwise the motion is oscillatory (at equality there can be algebraic growth). The pump is not actually fixed in C28, so this is only an explanatory local limit. With $\mu_1=f_1(\rho_1)$, $\epsilon_2=-0.25$, $\zeta_A=0.40$, the zero-wave-number detuning at the bulk droplet density is 0.25 and the estimated growth exponent is 0.312. At the initial diffuse density 0.45 the detuning is 0.34625, larger than the pair amplitude 0.18: no growth in this simplified limit. There are other density windows, and actual interaction shifts and phase interference can change either conclusion. In particular, the normalized NN decoder means that its forces near spinor vacuum are direction dependent; this is not a full linearization of C28 about vacuum.

The network has no direct growth knob. Instead it can alter local densities, scalar/spinor phase velocities, and mixing of internal modes, thereby moving the system into or out of resonance. A growing spinor can reduce the condensed material that confines it and change the detuning through its defocusing pressure. This feedback may favor transient structures over static coarsening, but it does not mathematically exclude stationary states.

### 8.2 Dispersive disruption is not mass damping

The extra local phase velocity of component $k$ is $-\mu q_3\omega_k$. At the default background density 0.4, $q_3=2/7$ and $\mu q_3=0.4$ for $\mu=1.4$. The largest differential frequency relative to the reference is 0.4, comparable to the maximum pair amplitude 0.4 in a unit-density droplet. This creates a plausible competition of timescales rather than making perturbations arbitrarily fast. Different modes shift in opposite directions: some may actually become more resonant, and some may be detuned. A uniform static background only rotates relative phases; meaningful spatial disruption requires nonuniform exposure, transport or interference. The local pure-state spinor remains pure; information is not destroyed microscopically.

The NN can potentially reduce exposure by organizing substrate densities, generate internal mixing, or change phase velocities. It cannot turn off $D$ or set $\mu$ to zero dynamically. It may also discover static shielding; test that possibility rather than assuming it away.

### 8.3 Dispersive mass conversion can export waves

The $\zeta_B$ channel permits transfer in either direction. In the idealized case of a frozen phase-aligned spinor pump $Z=e^{-i\mu_Z t}R$ with real $R$, the small fluid-3 Fourier mode has detuning $\epsilon_3+d_3|k|^2/2-\mu_Z$ and conjugate coupling magnitude $|\zeta_B|n$. Choosing $\epsilon_3$ below typical genomic chemical potentials makes finite-wavenumber resonance possible. At $n=0.4$ the isolated genomic chemical potential is $-0.25+0.7(0.4)=0.03$; with $\epsilon_3=-0.9$, $d_3=3$, the vacuum-background estimate for the resonant wavenumber is $\sqrt{2(0.03+0.9)/3}\approx0.787$, and the coupling amplitude is 0.072. The group speed is about 2.36. This is a plausible outgoing radiation scale, not a directional decay law. With the actual nonzero background, all other couplings and nonlinearities alter the resonance. The discrete periodic wavenumbers may miss a narrow resonance, and radiated waves can return (crossing time of order 27 at that group speed for $L=64$).

The fixed scalar channel $\eta_0$ lets dispersive material seed condensing material even without genomic activity; the NN can locally alter that channel with $G_c$. There is no guarantee of directed regeneration, sustained cycling, or a permanent mass sink. An exactly empty spinor remains empty even if scalar conversion is present.

### 8.4 Hereditary amplification is a real test, not a given

Define the phase-alignment observable $C=|B|/n$ for $n>0$. By the triangle inequality $0\le C\le1$, and

$$|s_A|\le2|\zeta_A|\rho_1 n C,\quad |s_B|\le2|\zeta_B|\rho_3 n C.$$

If $Z=e^{iS_g}R$ for a real vector $R$, then $C=1$ and the pair-conversion contribution is a complex scalar times $Z$, so it preserves the normalized genome during this contribution alone. For arbitrary complex $Z$ it does not. Pair amplification favors particular quadratures and can reshape genomes, including selecting just a few modes. High $C$ means phase alignment up to signs, not inheritance of a particular genotype; low $C$ does not preclude future growth. The relatively heavy reference component can inflate $C$. Also monitor the tail alignment $C_{\rm tail}=|\sum_{k=1}^{28}Z_k^2|/\sum_{k=1}^{28}|Z_k|^2$, reference fraction $p_0=|Z_0|^2/n$, raw genome norm and functional phenotype. At zero relevant denominator mark these observables undefined. Do not equate $C$ with biological fitness or add $C$ as an artificial growth multiplier.

## 9. Specific parameter defaults

| Parameter | Default | Suggested diagnostic sweep / meaning |
|---|---:|---|
| `architecture` | `c28` | new independent model |
| `grid` | 128 | 128, 256; convergence at fixed $L$ |
| `length` | 64 | 64, 128; larger domain checks recirculation |
| `dt` | 0.005 | 0.0025, 0.00125; test convergence |
| `seed` | 42 | several independent seeds |
| `d1` | 1 | existing value |
| `d2` | 0.8 | existing value |
| `d3` | 3 | 2, 3, 4; faster background dispersion |
| `a1` | 2 | cubic focusing |
| `b1` | 1.5 | quintic repulsion, bulk density one |
| `a2` | 0.7 | spinor repulsion |
| `a3` | 0.35 | weak positive cubic repulsion, NOT saturable focusing |
| `epsilon1` | 0 | common phase gauge; fixed |
| `epsilon2` | -0.25 | -0.5, -0.25, 0, 0.25; pair resonance |
| `epsilon3` | -0.9 | -1.2, -0.9, -0.6; radiation detuning |
| `r1,r2,r3` | 1, 1, 1 | existing bounded-density scales |
| `lambda` | 1.5 | 0, 0.75, 1.5, 2; retain meaningful but not overwhelming NN shifts |
| `weightGain` | 1 | fixed scaling multiplier $g_w$ |
| `biasGain` | 0.3 | fixed scaling multiplier $g_b$ |
| `eta0` | 0.06 | 0, 0.03, 0.06, 0.12; weak scalar conversion |
| `etaG` | 0.20 | 0, 0.1, 0.2, 0.4; genomic modulation of scalar mixing |
| `mu` | 1.4 | 0, 0.7, 1.4, 2.1; environmental phase shifts |
| `zetaA` | 0.40 | 0, 0.2, 0.4, 0.6; condensed pair conversion |
| `zetaB` | 0.18 | 0, 0.09, 0.18, 0.30; dispersive pair conversion |
| `midpointIterations` | 6 | GPU Picard iterations; convergence checked |
| `relativePhases` | true | initial preparation, no runtime forcing |

Do not expose an irrelevant H24/A6 network `gain`, `center`, H30 spin–orbit `nu`, or saturable `s3` in the C28 controls. `epsilon1` may be fixed. The $\zeta_B$ safety bound at these defaults is $\sqrt{0.7\cdot0.35}\approx0.495$, comfortably larger than 0.18. Guard parameter edits against violation of this strict bound (or clearly mark as an unsupported unstable-parameter experiment). Parameter changes midrun alter the Hamiltonian; reset energy-drift baselines or require a reset for changed physics. No guaranteed interesting regime has been established; the values are chosen from isolated condensation and resonance scales and are initial hypotheses.

## 10. Smooth initial conditions

Start with mean densities $(\bar\rho_1,\bar n,\bar\rho_3)=(0.45,0.10,0.40)$. Unlike H24's larger initial spinor abundance, genomic material starts relatively dilute, providing room for appreciable transfer from substrate. The total starting mean density is 0.95.

Use seeded smooth periodic Perlin or Fourier noise with independent channels. One exact implementation recipe (reuse periodic Perlin infrastructure):

1. Generate independent mean-zero smooth real fields $p_i(x)$ with values in $[-1,1]$ (e.g. existing periodic Perlin, optionally divided by its maximum absolute value per field; if identically zero leave it zero). Use the existing octaves 2,4,8 on the periodic domain. Set $\rho_1=0.45(1+0.15p_1)$, $n=0.10(1+0.12p_2)$, $\rho_3=0.40(1+0.25p_3)$. This produces nonzero seeds everywhere and a spatially varying dispersive background. Renormalize initial mean densities only if desired for comparison; never renormalize during evolution.
2. Use independent smooth phase fields $S_1=\beta_1+0.5p_4$, $S_g=\beta_g+0.35p_5$, $S_3=\beta_3+0.7p_6$. Draw each constant $\beta$ independently from uniform $[0,2\pi)$ with the seed. Initial relative phases matter physically now; do not set all to zero. Set $\psi_i=\sqrt{\rho_i}e^{iS_i}$.
3. Generate 28 independent smooth real noise fields $v_k$ and 28 $w_k$. Define $u=(v+i\xi w)/\|v+i\xi w\|_2$ with $\xi=0.15$ if `relativePhases=true`, otherwise zero. If the denominator vanishes choose $u=e_1$. This initializes mostly real orientations without forcing perfect phase alignment. Use the same amplitude scale for real and imaginary field generators.
4. Set $Z_0=\sqrt{n/2}e^{iS_g}$ and $Z_k=\sqrt{n/2}e^{iS_g}u_k$. This has exactly the desired local $n$ and $\theta_k=\operatorname{Re}u_k$. No prescribed genomic species. The initial reference fraction is 1/2, but it evolves freely. Do not use H24's exact initializer if it generates substantially different total density or gene strength.

Initialize the reference runs from identical arrays when disabling physical couplings. For controlled inheritance experiments only, add separately a localized seed of a known real normalized orientation in an otherwise dilute spinor background; this is a diagnostic initial condition, not a runtime species rule. Keep the standard random smooth initialization as the main default.

## 11. Numerical integration: new local solver required

Retain constant-coefficient Fourier kinetic flow for each complex field:

$$\widehat\psi_j(t+h)=e^{-ih d_j |k|^2/2}\widehat\psi_j(t),$$

with the same $d_2$ for all 29 spinor components. No new kinetic shader math beyond the existing general layer mapping; use C28's different $d_3$. Keep the energy offsets in the local flow (not both steps).

Use Strang splitting: kinetic half-step, local full-step, kinetic half-step. Adjacent kinetic half-steps may be merged using the existing architecture if correct. With exact or sufficiently converged second-order local integration this yields second-order time convergence for smooth resolved solutions. There is no FFT nonlocal interaction in the mathematical PDE; FFT is merely a numerical method for the local Laplacian.

### 11.1 Local implicit midpoint (recommended)

Let $U=(\psi_1,Z_0,\ldots,Z_{28},\psi_3)$ at a single cell, and $R(U)$ the complete right-hand side of $i\dot U=R(U)$ from section 6 with the Laplacians omitted. Set $f(U)=-iR(U)$. Use the following in CPU and GPU implementations:

```text
mid = U + (h/2)*f(U)                 // predictor
repeat midpointIterations times:
    mid = U + (h/2)*f(mid)           // Jacobi/Picard; all entries from same old mid
out = U + h*f(mid)
residual = mid - (U + out)/2        // should be zero at converged midpoint
```

All RHS terms, including NN forward/backward pass, $B,P,D_Z$ and density decoder, must be reevaluated at the current stage. In CPU reference use Float64, iterate to residual norm <= $10^{-12}\max(1,\|U\|_2)$ (up to 50 iterations; otherwise flag/reduce timestep). In GPU use six fixed iterations initially; periodically compute maximum normalized residual over the grid, with warning threshold $5\times10^{-6}$ in FP32. Validate that the GPU result is close to the converged CPU reference; if needed increase iterations or reduce dt. A finite iteration count is not exactly implicit midpoint and does not guarantee exact conservation or time reversibility. Do not hide integration errors with density renormalization. A local substep may be split into two halves if convergence is poor, using a consistently selected timestep for the entire field. Avoid silent dynamic per-cell stepping in the first version.

The reason for this choice: at any local state $\operatorname{Re}(U^\dagger f(U))=0$ (sum of the three mass sources cancels). For a converged midpoint $v=(U+U_{\rm out})/2$, the change in total local squared norm is $2h\operatorname{Re}(v^\dagger f(v))=0$. Kinetic flow likewise preserves global total mass. Implicit midpoint does not generally conserve the nonlinear Hamiltonian energy exactly. Monitor its drift and convergence rather than claim exact discrete energy conservation. It is also second order and symmetric when solved accurately. A generic explicit RK4 can serve as an independent short-time reference, but not the primary long-time GPU algorithm.

The existing frozen star exponential cannot be reused as the complete local step: conjugate conversion couples $Z$ to $\bar Z$ and changes spinor norm, while the diagonal dephasing term breaks the pure star structure. Even using a frozen combined coefficient without reciprocal substrate updates is wrong. The midpoint approach avoids a dense matrix exponential and remains $O(K)$ plus the small NN per RHS evaluation.

## 12. WebGL2 and repository implementation

Use the existing model selection infrastructure; add `c28` and a dedicated default configuration. Do not change H30's physical meaning or A6/H24 defaults. C28 has 31 complex components, CPU stride 62, and 16 RGBA32F layers; the last layer contains $\psi_3$ in RG and zero padding in BA. At 128² a wave bank occupies 4 MiB; at 256² it occupies 16 MiB. Three wave banks at 256² require 48 MiB before phase textures, diagnostics, optional stage buffers, and framebuffer overhead. Use device capability checks and the existing attachment batching (do not assume 16 MRT outputs are supported).

### State layout

Zero-based complex index: `0=psi1`, `1=Z0`, `2..29=Z1..Z28`, `30=psi3`. Real interleaved scalar offsets: 0, 2, 4..58, 60 respectively. `family = [0, ...29 copies of 1, 2]`. Texture layer $\ell$ holds complex components $2\ell,2\ell+1$. Padding is zero. For generic shapes use `Math.ceil(components/2)`; the existing even-K formulas are equivalent for C28.

### Suggested implementation plan by file

- `spinor/model.js`: C28 defaults, 28 gene names, shape, NN evaluation and analytic derivatives, complete local RHS, local midpoint solver. Dispatch through architecture, not by fallthrough to H30. Existing `coefficients` or equivalent may expose `J`, `dq`, `dg`, `V1`, `V3`, `alpha`, `b`/`gamma`, `T`, `P`, `B`, `D_Z`, densities, energy, and sources. Maintain existing API for legacy modes. Complex RHS signs: if `R = re + i im`, `f = im - i re`. Use one source of truth for gene ordering.
- `spinor/reference.js`: dispatch to the C28 local midpoint solver, use shape-aware FFT and diagnostic energy. CPU tests should run without WebGL. Use a high-accuracy reference solve for GPU comparisons. Check all 62 real coordinates of a cell.
- `spinor/shaders.js` / new `spinor/c28-shaders.js`: implement C28 GLSL forward/backprop and RHS with compile-time sizes (28,29,31). Avoid copying H30 code and leaving stale assumptions about 30 genes or two motility coordinates. Include all reciprocal forces and offsets. Keep complex square, conjugate, multiplication explicit. For large local arrays use `highp` float/int. Use stable normalized amplitudes and no artificial physical epsilon in the decoder. Implement local midpoint shader using a full-wave temporary state; if GPU compiler/register pressure is excessive, use stage ping-pong texture banks. Never read and render to the same texture image in a pass. In MRT batches, calculate all output layers from the same old stage, not sequentially updated components. A GPU design that repeats the full solve per batch is correct but may be slow; optimize only after verifying accuracy.
- `spinor/gpu.js`: C28 shape allocation, physics uniforms, architecture shader selection, optional stage textures, residual diagnostics. The kinetic phase cache key should cover all relevant kinetic parameters (C28 has no SOC). Do not use a stale cached spectrum after a state-changing pass. Keep exact resource disposal and framebuffer checks. Reuse FFT packing and diagnostics reductions where possible.
- `spinor/initial.js`: independent C28 initializer; retain seeded reproducibility and smooth periodic fields. `relativePhases` controls only initialization.
- `spinor/app.js` / `spinor/index.html`: expose C28 as fourth model; show its own controls and defaults, independent architecture selection versus any preset selection. Reallocate/reset appropriately on architecture switch. Provide all 28 genes and 29 spinor phase selections in inspector. Show `Mtotal` drift, separate M1/M2/M3 transfers, total energy, conversion sources and coherence metrics. Do not flag intentional individual mass changes as errors. Preserve legacy visual modes and IDs; C28-specific views can be appended. Scalar offsets and nonlinearity labels must reflect C28. Keep reset/seed/export working. A legacy fixed-genome override must be hidden or explicitly defined as a diagnostic: evaluate NN with a fixed external 28-vector and set $J_\theta=0$ consistently, while actual spinor decoder, phase disruption and pair conversion still operate. It is not a model default.
- `spinor/webgl-check.js` and `test/spinor-c28.test.js`: extend CPU/GPU parity tests and add tests listed below. Run the existing test suite unchanged. Review build/Pages paths as in the repository; do not hand-edit generated files when build scripts already manage them.

Performance target: correctness at 128² first, then 256². Because the new local solver reevaluates the NN several times, actual runtime may be more than the simple field-count ratio to H24/H30 suggests. Do not promise specific frame rates. Consider splitting GPU coefficient evaluation into separate passes only after measuring the full shader.

## 13. Diagnostics, visualization and experimental protocol

Do not evaluate success solely by the appearance of the density plot. At minimum retain the family densities, composite color view, energy, spectral tail and local cell inspector. Add:

- Total mass $M$ and relative drift, individual mass histories $M_i$, signed spatial maps of $s_A,s_B,s_c$ (zero-centered diverging palettes), and spatial integrals of these sources. The integrated source should agree with family-mass changes to the expected temporal quadrature error. Show sign conventions in the legends (positive $s_A,s_B$ means transfer **into** $Z$, not necessarily growth of a particular genome).
- Phase alignment $C$, tail alignment $C_{\rm tail}$, reference fraction $p_0$, raw genome norm, and $D_Z/n$. Density-mask genomic quantities for display only. For aggregate coherence use mass weighting, e.g. $\int nC/\int n$ and separately report the mass below a chosen visibility threshold.
- A spatial orientation coherence diagnostic using gauge-invariant neighbor fidelity $|z(x)^\dagger z(x+\Delta x)|^2$ (mask points of negligible density), and an analogous decoded-gene distance $\|\theta(x)-\theta(y)\|_2$. These are diagnostics, not terms in the PDE. Use neighborhood statistics for visualization only. Preserve existing H24/H30 visualization semantics.
- Functional genomic comparison: evaluate the NN at several common probe inputs $q$ such as $(0.2,0.1,0.3)$, $(0.8,0.1,0.3)$ and $(0.8,0.5,0.1)$, regardless of the actual local density. This separates changes of network parameters from changes of environment. For inheritance experiments track both raw gene distance and fixed-probe output distances, along with spatial orientation fidelity. Hidden-neuron permutations can yield equivalent phenotypes, so raw parameter distance alone is insufficient.
- Spatially integrated current magnitude (with ordinary NLS currents) and time variation of the density maps; for example $\int|\rho_i(t+\tau)-\rho_i(t)|dx/(2M(t))$. These are activity indicators, not proof of motility or replication. Distinguish oscillating or growing stationary blobs from genuinely moving, fragmenting, or regenerating structures. Record spectra and compare at fixed physical times and resolution.

Recommended sequence, keeping the same initial conditions in each comparison:

1. **Baseline asymmetric fluid test:** set `zetaA=zetaB=eta0=etaG=mu=0`, retain NN coupling. This tests whether removing fluid 3's focusing tendency alone changes coarsening.
2. **Disruption only:** restore `mu=1.4`; all conversion remains off. Test whether genetic coherence is actually reduced, or the background simply gets expelled.
3. **Condensed conversion:** restore `zetaA=0.40`. Compare source maps and spinor growth inside versus outside fluid-1 droplets. Check whether amplification preserves the local functional genotype or merely selects one internal mode.
4. **Radiative conversion:** restore `zetaB=0.18`. Examine whether the dispersive channel exports genomic mass locally or simply supplies another amplification pump. Measure signed sources; do not infer transfer direction from the names of the fluids.
5. **Full C28:** restore `eta0=0.06, etaG=0.20`. Look for continued material turnover, movement, fragmentation and propagation. Compare with fixed scalar conversion (`etaG=0`) and `mu=0` ablations. These are parameter presets of C28, not new architectures.
6. **NN necessity control:** set `lambda=etaG=0`, retaining all fixed physical channels; the genome then has no NN-mediated influence. Does the full model improve preservation and transfer of functional genomic information relative to this control? Use several seeds, compare both mass and identity metrics, and avoid declaring a generic coherence score a fitness function.
7. **Long-time and finite-domain test:** run several return times, refine timestep and grid and enlarge domain. Any apparent persistent directional cycle might be transient pump depletion or periodic wave recirculation. Test for macroscopic steady blobs and mode-selection collapse as negative outcomes.

If a parameter sweep is needed, start with `mu` and `epsilon2`, then `zetaA` and `zetaB`. A strong $\mu$ can erase decoded genes by fast relative phase rotations without making useful selection possible; a strong pair channel can erase information by projecting onto a few favored quadratures. Larger rates are not automatically better. Consider the defaults a hypothesis, not a tuned optimum.

## 14. Required numerical acceptance tests

1. `modelShape(c28)` yields 28 genes, 31 complex components, stride 62, 16 layers. Check last layer padding, packed ordering, family mapping, readback and phase selection. Existing architecture shape tests remain unchanged.
2. NN value and derivatives: compare all $J_{q_i}$ and $J_{\theta_k}$ with centered finite differences at independent fixed $S$ and $q,\theta$. Use both weak and strong activations, verify row-major ordering and chain-rule scaling. Test $q$ near 0 and 1 without crossing the intended test domain. Independently verify $J_S=2\eta_gG_c$.
3. Local Hamiltonian derivative: for random nonzero complex cell states compare the entire $R$ to $(\partial_{\operatorname{Re}U}E_{\rm loc}+i\partial_{\operatorname{Im}U}E_{\rm loc})/2$ by centered finite differences. Include nonzero complex $B,P$, nonzero $S$, all couplings enabled. Include near-vacuum limits and finite exact-zero output (do not demand a direction-independent linearization at spinor vacuum).
4. Check the three family mass derivatives against $s_c-s_A,s_A+s_B,-s_c-s_B$ and their sum zero. With all conversion off verify all three individual family masses; with only scalar mixing verify $M_2$ and $M_1+M_3$.
5. Phase-disruption-only local limit: disable all other onsite and conversion terms (or remove their common phase). Verify exact $Z_k(t)=Z_k(0)\exp[-i\mu q_3\omega_kt]$, unchanged masses, and reciprocal scalar phase shift. Also test common-phase gauge invariance of $\theta$, $C$ and the whole local Hamiltonian.
6. Frozen-pump analytic checks (test harness only): for a scalar $i\dot z=\delta z+P\bar z$, check exponential, oscillatory and threshold limits against the exact real-linear $2\times2$ solution. At $\delta=0$, $P>0$ real, $(1-i)$ is an amplifying quadrature. Verify that phase-aligned real spinor orientations stay proportional under pair-only evolution, and arbitrary nonaligned ones need not. In the actual coupled run check reciprocal depletion rather than treating the pump as fixed.
7. Local midpoint: compare six-iteration FP32-like and converged Float64 results; check residual, total mass and one-step reversibility. Test CPU step-halving convergence and an independent RK4 short-time reference. Include high-density states to trigger convergence warnings. No post-step mass correction.
8. FFT and full PDE: linear limit at the C28 dispersions, all families; compare GPU and CPU at several short resolved times, then check total mass and energy drift under step halving. Energy is not exactly preserved by the numerical scheme. For smooth solutions, global time errors should decrease approximately fourfold when dt is halved in the second-order regime. Verify spectral tail and grid convergence separately. Long-time pointwise agreement is not a suitable criterion for chaotic dynamics.
9. Regression: all A6/H24/H30 tests pass; toggling models resets/reallocates cleanly, repeated reset and seed changes are deterministic, controls affect only the chosen architecture, diagnostics handle vacuum and no NaNs appear. Include actual WebGL2 smoke testing if a browser/GPU is available; distinguish unavailable device tests from passing ones.

### Independent algebra check performed for this proposal

A separate Float64 Python/NumPy implementation of the above local Hamiltonian and analytic RHS was checked on 100 seeded random complex states with varying spinor density (0.01–2). The largest absolute centered-finite-difference Wirtinger derivative discrepancy was $2.17\times10^{-9}$, the largest family-source discrepancy $3.61\times10^{-15}$, and the largest total source imbalance $3.64\times10^{-15}$. With the proposed timestep and six Picard iterations the largest absolute midpoint residual norm was $6.04\times10^{-10}$ and local total-mass error $1.85\times10^{-11}$. This checks the algebra in this reference calculation, not the repository implementation, FP32 GPU behavior, spatial solver, or emergence of interesting dynamics. All required implementation tests above remain to be done.

## 15. What this architecture does and does not achieve

C28 combines three physical effects not simultaneously present in the previous architectures: conversion of condensed matter into/out of genomic matter, environmental disruption of internal phase organization, and radiation into/out of an extended dispersive field. Its fourth neural output allows genomic influence over the substrate conversion channel, which exists weakly even in the absence of genomes. Fixed physical coefficients, rather than a learned growth function, determine the direct transfer processes.

A successful genotype might establish a phase-matched environment, retain coherence while using nearby condensed material, and propagate to new regions when its local source is depleted. This is a plausible hypothesis, not a proven behavior. All mechanisms are reversible, and isolated genomic mass is still stable when no substrate is present. Uniform phase shifts are not information destruction. There is no guarantee that the system avoids static phase-locked condensates, genotype homogenization, mode selection or small-scale complexity. The model contains only one local coherent spinor, not a distribution of coexisting independently replicating genomes. If the experiment fails, use the diagnostics to decide whether the bottleneck is shielding, amplification fidelity, spatial overlap, or lack of sustained material turnover before adding further mechanisms.

Contextual references (physical analogues, not evidence for C28 dynamics):

- NIST, *Theory of Four-Wave Mixing of Matter Waves from a Bose-Einstein Condensate* (2000): https://www.nist.gov/publications/theory-four-wave-mixing-matter-waves-bose-einstein-condensate — phase matching and conservation in matter-wave mixing.
- *A spinor Bose-Einstein condensate phase-sensitive amplifier for SU(1,1) interferometry*: https://pmc.ncbi.nlm.nih.gov/articles/PMC6513353/ — phase-sensitive amplification and limitations of the undepleted-pump approximation.
- *The Midpoint Scheme and Variants for Hamiltonian Systems: Advantages and Pitfalls*: https://epubs.siam.org/doi/abs/10.1137/S1064827597316059 — geometric properties of the implicit midpoint method.
