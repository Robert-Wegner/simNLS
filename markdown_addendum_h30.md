# H30 — spin–orbit and genome-controlled coherent conversion

## Implementation addendum for simNLS

Repository: https://github.com/Robert-Wegner/simNLS . This is a third selectable architecture alongside A6 and H24, not a replacement. Repository tree inspected: `184ab38ff91b6341e8dcc8fbedaee36defebfe33` (main, 2026-12-07). Existing source includes `spinor/model.js`, `spinor/h24-shaders.js`, `spinor/shaders.js`, `spinor/gpu.js`, `spinor/reference.js`, `spinor/initial.js`, `spinor/app.js`, `spinor/index.html`, `spinor/webgl-check.js`, and tests for A6/H24. Preserve their behavior, defaults, presets and tests. No repository modifications have been made by the author of this addendum.

## 1. Scientific goal and scope

A6 and H24 both tend to produce slowly moving, merging localized blobs. Increasing neural capacity alone does not appear to introduce qualitatively new physical activity. H30 adds two distinct physical mechanisms: coherent conversion between the two scalar fluids, governed by a fourth neural output, and a spin–orbit term connecting internal polarization to spatial current. The hypothesis is that these can promote internal oscillations, wave emission, deformation, directed movement, collisions and possibly fragmentation. No behavior is guaranteed, and there is no explicit fitness, species, particle, reaction-diffusion, spatial convolution, external driving or reproduction rule. In particular, spinor mass remains conserved; replication and sustained evolution are open questions, not implementation claims.

Use a periodic square Ω = T_L². All fields are defined on this same two-dimensional domain. All coefficients are nondimensional. Time evolution is autonomous and Hamiltonian. The model contains 28 neural genes and two additional motility coordinates, collectively called K=30 internal coordinates. Do not treat the latter as neural weights. H30 is the proposed architecture identifier `h30`.

## 2. State, baseline and genome decoder

$$
\Psi=(\psi_1,Z_0,\ldots,Z_{30},\psi_3)^T\in\mathbb C^{33},\qquad Z\in\mathbb C^{31}.
$$

$$\rho_1=|\psi_1|^2,\quad n=\rho_2=Z^\dagger Z,\quad \rho_3=|\psi_3|^2,\quad q_i=\rho_i/(r_i+\rho_i),\quad q'_i=r_i/(r_i+\rho_i)^2.$$

All r_i>0. The baseline nonlinear potentials are unchanged:

$$f_1(\rho)=-a_1\rho+b_1\rho^2,\qquad f_2(n)=a_2 n,\qquad f_3(\rho)=-a_3\rho/(s_3+\rho).$$

All a_i,b_1,s_3,d_i are positive. Their corresponding energy densities are

$$U_1=-a_1\rho_1^2/2+b_1\rho_1^3/3,\quad U_2=a_2 n^2/2,\quad U_3=-a_3[\rho_3-s_3\log(1+\rho_3/s_3)].$$

Let H_k=e_0 e_k^T+e_k e_0^T be the real symmetric star matrices (k=1,...,30). Define

$$\theta_k=Z^\dagger H_k Z/n=2\operatorname{Re}(\overline Z_0 Z_k)/n.$$

For n=0 set theta=0 by convention; the spinor potential times Z vanishes. The exact decoder is scale- and common-phase-invariant at nonzero n. Its range is the unit ball: ||theta||² <= 4|Z_0|²(n-|Z_0|²)/n² <=1. Do not renormalize theta or Z at each step. If numerical underflow requires scaled decoding, follow the existing H24 strategy using normalized amplitudes and a zero branch, not an arbitrary denominator floor in the Hamiltonian. Density floors for visualization are separate.

The first 28 theta entries parameterize the neural network; theta29,theta30 are a vector polarization. They share the norm budget, so a large motility polarization can reduce available neural parameter magnitude. This trade-off is intentional but should be monitored.

## 3. Fully connected neural network (3 → 3 → 4)

Define x=2q-1, h=tanh(W x+b), G=tanh(V h+c), componentwise. W is 3x3, b is length 3, V is 4x3, c is length 4. G=(G12,G13,G23,Gc), in that order. All 28 weights and biases are decoded, none are trained externally.

Use row-major order, zero-based JS indices in the following table; mathematical theta indices start at 1:

| Array | theta indices (1-based) | JS slice | Scale |
|---|---|---|---|
| W | 1..9 | [0,9) | sw |
| b | 10..12 | [9,12) | sb |
| V | 13..24 | [12,24) | sw |
| c | 25..28 | [24,28) | sb |
| motility | 29..30 | [28,30) | 1 |

Use sw = weightGain * sqrt(28/3), sb = biasGain * sqrt(28), initially weightGain=1, biasGain=0.3. Use 28 rather than 30 for these scaling constants because only 28 entries represent network parameters. No additional H24/A6 gain multiplier. The fixed scaling factors must enter the chain rule. Network activations are bounded but their derivatives may be substantial; monitor stiffness.

## 4. Local interaction and conversion energy

Define the real coherence C=2 Re(conj(psi1) psi3) and

$$F=q_1G_{12}+q_1q_3G_{13}+q_3G_{23},\quad J=\lambda F+\eta C G_c,\quad \mathcal W=q_2J.$$

Here lambda>=0 controls density coupling, eta>=0 controls conversion, and nu>=0 below controls spin–orbit coupling. Conversion is a reversible coherent off-diagonal coupling, not a growth term. It can act even if one of the scalar fields is initially zero, provided spinor and other scalar field are present. The fourth output is signed; no rectification, no direct genetic gain or loss. Its sign affects coherent phase evolution. For ablations, implement an optional conversion mode `constant` with Gc=1 and zero derivatives of Gc; the default H30 is `neural`. eta=0 disables conversion exactly (but H30 is not H24 due to the larger spinor and decoder). nu=0 disables SOC exactly.

The density part obeys |lambda q2 F|<=3lambda. The conversion term is not uniformly bounded in raw densities: |eta q2 C Gc|<=eta(rho1+rho3), by 2|psi1 psi3|<=rho1+rho3. This mass-linear lower bound is sufficient for a formal coercive energy estimate with conserved masses and positive kinetic coefficients. This choice intentionally retains the simple conversion term previously proposed; do not silently replace it with a saturated overlap or omit its derivatives.

## 5. Hamiltonian and complete PDE

$$E=\int_\Omega \left[\frac{d_1}{2}|\nabla\psi_1|^2+\frac{d_2}{2}\|\nabla Z\|^2+\frac{d_3}{2}|\nabla\psi_3|^2+U_1+U_2+U_3+\mathcal W+\nu\operatorname{Im}(Z^\dagger H_{29}\partial_x Z+Z^\dagger H_{30}\partial_y Z)\right]dx.$$

Canonical dynamics i dt(field)=δE/δ(conj(field)). All density derivatives below hold C and theta fixed; C is differentiated separately. All theta derivatives hold q,C fixed. Set

$$V_1=f_1+q_2q'_1 J_{q_1},\quad V_3=f_3+q_2q'_3 J_{q_3},\quad T=\eta q_2G_c,$$

$$\gamma_k=J_{\theta_k}/(r_2+n),\quad \alpha=a_2n+q'_2(J+q_2J_{q_2})-\sum_{k=1}^{30}\gamma_k\theta_k.$$

J_theta29=J_theta30=0, hence gamma29=gamma30=0. These coordinates still evolve under kinetic SOC, scalar alpha and the common reference component. The PDE is

$$\boxed{\begin{aligned}
i\partial_t\psi_1&=-\tfrac{d_1}{2}\Delta\psi_1+V_1\psi_1+T\psi_3,\\
i\partial_t\psi_3&=-\tfrac{d_3}{2}\Delta\psi_3+V_3\psi_3+T\psi_1,\\
i\partial_t Z&=-\tfrac{d_2}{2}\Delta Z-i\nu(H_{29}\partial_x+H_{30}\partial_y)Z+(\alpha I+\sum_{k=1}^{30}\gamma_kH_k)Z.
\end{aligned}}$$

In components the local spinor operator is alpha Z0+sum gamma_k Zk on component 0, and alpha Zk+gamma_k Z0 on components k>=1. The SOC term is -i nu (dx Z29+dy Z30) on component 0, -i nu dx Z0 on 29, -i nu dy Z0 on 30, and zero otherwise. The scalar conversion T is real. Both scalar diagonal derivatives include the density sensitivity of Gc; spinor derivatives include the same fourth output. Do not add just the off-diagonal T terms without these backreactions.

Derivation: derivative of C w.r.t. conj(psi1) is psi3, and w.r.t. conj(psi3) is psi1. Derivative of theta_k w.r.t. conj(Z) is (H_k-theta_k I)Z/n. Since q2/n=1/(r2+n), the genetic coupling has no singular coefficient at vacuum. For SOC integration by parts on the periodic domain gives the Hermitian operator -i nu H_j partial_j (no factor 1/2). At n=0 the local spinor RHS is zero; kinetic terms need not be zero because they involve neighboring spatial points.

## 6. Exact neural derivatives (single backward pass)

In neural conversion mode define

$$m=(\lambda q_1,\lambda q_1q_3,\lambda q_3,\eta C)^T,\qquad J=m^TG.$$

$$\delta_o=m\odot(1-G^2),\qquad \delta_h=(V^T\delta_o)\odot(1-h^2).$$

$$\nabla_q J=\lambda(G_{12}+q_3G_{13},\ 0,\ G_{23}+q_1G_{13})^T+2W^T\delta_h.$$

$$\nabla_W J=\delta_h x^T,\quad \nabla_b J=\delta_h,\quad \nabla_V J=\delta_o h^T,\quad \nabla_c J=\delta_o.$$

Flatten row-major in the exact order above and multiply weight entries by sw, bias entries by sb. Append two zeros. For constant conversion mode compute J with eta C replacing eta C Gc, set m4=0 for backprop, and use T=eta q2; the fourth neural row/bias remains dynamically inactive. For a fixed-genome diagnostic preset use externally supplied first 28 parameters for forward evaluation and density derivatives, set ALL gamma=0, and omit the alpha subtraction; keep SOC active if nu!=0. A fixed neural phenotype is not equivalent to freezing the entire spinor. Avoid fixed presets with arbitrary invalid genome values; if encoding a spinor state respect its unit-ball constraint.

## 7. Physical invariants and interpretation

For sufficiently regular periodic solutions:

$$\partial_t\rho_1+\nabla\cdot j_1=2T\operatorname{Im}(\overline\psi_1\psi_3),\quad \partial_t\rho_3+\nabla\cdot j_3=-2T\operatorname{Im}(\overline\psi_1\psi_3),$$

where j_i=d_i Im(conj(psi_i) grad psi_i). The spinor current is

$$j_2=d_2\operatorname{Im}(Z^\dagger\nabla Z)+\nu n(\theta_{29},\theta_{30})^T,\quad \partial_t n+\nabla\cdot j_2=0.$$

Thus M13=integral(rho1+rho3), M2=integral n, total mass and E are conserved. M1 and M3 individually are not conserved when eta>0. When eta=0 all three masses recover conservation. Translation invariance also yields canonical momentum conservation formally. SOC is rotationally covariant in the continuum if (Z29,Z30) rotates as a vector with spatial coordinates and all other Z components are scalars; a periodic square/grid has only its compatible discrete rotations. No claim of Galilean invariance or self-propulsion: phase gradients can compensate the SOC current and composite structures may remain stationary. This is a conservative model, not an active matter drive.

Formal lower bound: the SOC energy is bounded in absolute value by nu sqrt(2)||Z||_2||grad Z||_2, and Young's inequality absorbs it into positive spinor gradient energy plus a mass-linear constant. U1 and U3 are bounded below by mass-linear terms, U2>=0, W_int bounded on the box, W_conv mass-linear. This supplies a formal energy control, not a global regularity theorem or guarantee of no ultraviolet cascade.

## 8. Numerical integration — preserve the existing split-step approach

Use the existing periodic Fourier split-step solver: K(dt/2) L(dt) K(dt/2). Here K is the linear kinetic operator including SOC, L the full local nonlinear operator. Both substeps are unitary for frozen coefficients. Recompute the full local nonlinear coefficients at a midpoint predictor: Uhalf=exp(-i dt A(U)/2)U; Unew=exp(-i dt A(Uhalf))U. Use the original U in the second exponential, not Uhalf. This is an explicit second-order local method for smooth solutions, not exact nonlinear integration or exactly energy-preserving. It preserves M13 and M2 locally to roundoff. Scalar densities change under conversion, so their coefficients cannot be assumed constant during a local step.

### 8.1 Exact frozen scalar conversion block

For a frozen state, scalar local operator B=[[V1,T],[T,V3]]. Define a=(V1+V3)/2, z=(V1-V3)/2, omega=sqrt(z²+T²). For duration h:

$$\binom{\psi_1'}{\psi_3'}=e^{-iha}\left[\cos(h\omega)I-ih\operatorname{sinc}(h\omega)\begin{pmatrix}z&T\\T&-z\end{pmatrix}\right]\binom{\psi_1}{\psi_3}.$$

sinc(x)=sin(x)/x with analytic limit 1, use existing small-argument polynomial. Compute simultaneously from the input (no in-place overwrite of psi1 before psi3). At T=0 this reduces to independent scalar phases; optionally use legacy path for exact regression. This block must be applied at both predictor and corrector stages.

### 8.2 Exact frozen spinor star block

For real vector b (here gamma), A=alpha I+S(b), where S has b in reference row and column. Set R=||b||, p=sum b_k Z_k (complex, no conjugation of Z), x=hR, m=h sinc(x), v=-0.5[h sinc(x/2)]². Then

$$Z_0'=e^{-ih\alpha}(\cos(x)Z_0-im p),$$
$$Z_k'=e^{-ih\alpha}[Z_k+b_k(vp-im Z_0)].$$

Here `im` in equations denotes i times the real coefficient m, not imaginary-part extraction. This is the existing O(K) star exponential and is regular at R=0. All outputs depend on the input reference and p, not partially updated entries. The two motility slots have b=0 in this local block, but receive the common phase.

### 8.3 Fourier kinetic SOC

For signed periodic wavevector k=(2π/L)(mx,my), the spinor Fourier operator is

$$K_Z(k)=\frac{d_2}{2}|k|^2 I+\nu(k_x H_{29}+k_y H_{30}).$$

Use the SAME star exponential with alpha=d2 |k|²/2, b29=nu kx, b30=nu ky, all other b=0. This needs only Fourier coefficients Z0,Z29,Z30 for the special mixing; all other spinor components receive the usual kinetic phase. Scalar kinetic phases unchanged. At k=0 and nu=0 recover ordinary kinetic evolution. Use existing signedMode convention including Nyquist (-N/2), same in reference solver, shader and diagnostics. Do not approximate SOC with separate x and y exponentials (the matrices do not commute), or update only one of the three coupled Fourier components. Compute all from the same input bank before swapping. Use existing phase cache with nu included in its key if caching SOC coefficients; alternatively calculate analytic sinc factors in shader. Existing merging of adjacent kinetic steps remains valid for constant coefficients.

## 9. Initialization and suggested parameters

Use existing baseline parameters (d1,d2,d3)=(1,.8,.8), (a1,b1,a2,a3,s3)=(2,1.5,.7,1,1), r_i=1, lambda=2, L=64. Start at grid=128, dt=.005 (exploratory; halve for convergence). Default H30 nu=.3, eta=.3. Expose both with exact zero allowed, scan nu={0,.1,.3,.6,1}, eta={0,.1,.3,.6,1}; these are not stability thresholds. Include constant conversion mode for comparison. Neural conversion can be much weaker than eta because Gc may be near zero; inspect actual T. Keep physical parameters identical to H24 for controlled comparisons where possible.

Initialize smooth periodic densities and common phases using the existing seeded Perlin scheme. For H30 set half of spinor density in Z0:

$$Z_0=\sqrt{n/2}e^{iS},\qquad Z_k=\sqrt{n/2}e^{iS}u_k.$$

Construct complex unit vector u from independent smooth periodic noise for neural and motility blocks. Normalize the 28-vector and 2-vector separately and multiply by sqrt(1-p) and sqrt(p), respectively, with p=.10 initially. If a norm is exactly zero use a deterministic unit basis vector fallback. Both real and imaginary parts should be present when relativePhases is enabled; when disabled use real noise with the same norm rule. Then ||u||=1 and theta=Re(u). This gives motility a modest initial norm budget without globally selecting a direction. The block fraction is an initialization parameter only, never enforced dynamically. Use distinct deterministic seeded noise streams and keep A6/H24 initializers untouched. Expose p if useful, default .10; zero allowed (SOC may generate polarization later). No fixed genome families or predefined blobs. Optional matched initial density/phase seeds are valuable for ablations.

## 10. Repository integration (WebGL2)

The current H24 implementation already parameterizes most of the shape, but has architecture branches and generated shader substitutions. Add `h30` explicitly, do not alias it to H24 or make every non-A6 branch assume H24. Suggested shape: genes=30 (internal coordinates), networkGenes=28, components=33, stride=66, layers=17. Layout in current packed convention: complex component 0 psi1, 1 Z0, 2..31 Z1..Z30, 32 psi3. Layer 0=(psi1,Z0), layers 1..15=(Z1,Z2),...,(Z29,Z30), layer16=(psi3,padding). Last two channels always zero. Float64 CPU state per cell 66 scalars. At 128² a RGBA32F wave bank costs 4.25 MiB, at 256² 17 MiB; three banks cost 12.75/51 MiB respectively, excluding caches/diagnostics. Validate texture array and MRT limits, batch draw buffers as existing GPU class does. Never sample an attached output bank. GPU performance must be measured, not inferred from storage alone.

- `spinor/model.js`: add H30 defaults, shape, names/order, forward/backward, coefficients (including T, energy), frozen scalar block; preserve exports and legacy semantics. Avoid confusing existing `b` star vector with NN bias or SOC coefficients. `fixed` must not inadvertently disable SOC.
- `spinor/h24-shaders.js` / `spinor/shaders.js`: add H30 shader generator or refactor architecture-specialized GLSL via shared generator. GLSL ES 3.00 compile-time array sizes and loops; explicit row-major layout and chain rule. Audit every literal 6/7/9/24/25/27/14 and all shader packing and display branches. Add H30 nonlinear scalar block and SOC kinetic block. Avoid repeating full network evaluation per output attachment within a batch when possible; existing batching may repeat per batch, profile before optimizing.
- `spinor/gpu.js`: H30 uniforms eta, nu, conversion mode, gains, etc; pass Fourier k or cached SOC coefficients in kinetic shader, cache invalidation includes nu, L, grid, d_i and duration. Preserve old kinetic path for A6/H24. Verify correct source bank and FFT normalization; readback of padding and last layer correct.
- `spinor/reference.js`: add CPU Fourier SOC and local conversion reference, generalize diagnostics; use same signed modes and all physical parameters. `spinor/initial.js`: add smooth H30 initializer, seeded and reproducible. `spinor/app.js` / `spinor/index.html`: third architecture selector, independent eta/nu controls, conversion mode, motility fraction and H30 names; reset/reallocate on architecture switch, clean old resources, preserve old presets and existing simulation links/build.
- `spinor/webgl-check.js` and tests: add H30 cases rather than deleting legacy tests. Run `npm test` and browser WebGL checks; update documentation/build deployment as appropriate. Do not claim browser tests pass if hardware/browser unavailable.

## 11. Diagnostics and visualization

Show M1,M3 individually as exchange observables; measure conservation drift using M13 and M2, not individual scalar masses for eta>0. Display E_total=baseline kinetic+SOC+local potential (including W_conv). SOC spectral energy is nu [kx * 2 Re(conj(Zhat0) Zhat29)+ky * 2 Re(conj(Zhat0) Zhat30)] with the same Parseval normalization as existing kinetic energy. For an unnormalized forward FFT on N² points, weight each Fourier cell by dx²/N². SOC is signed; use the positive baseline kinetic energy alone in the denominator of the existing high-frequency tail fraction, not the signed total kinetic+SOC. Display SOC energy separately. The conversion energy is eta q2 C Gc, or eta q2 C for constant mode. Energy drift is a convergence metric, not a discrete invariant.

Add views of Gc, T, signed exchange 2T Im(conj(psi1)psi3), motility angle and magnitude, and if feasible actual total spinor current (periodic derivative, label approximations). Do not label nu*theta as the complete fluid velocity; j2/n also contains phase gradients. Mask polarization in vacuum for display only. Existing gene variation visualization hardcoded for three pairs needs H30 handling: group neural layers or report RMS gradient of 28 decoded genes separately from two motility coordinates. Inspector should show all 30 coordinates and four network outputs, n, C, T, alpha, ||gamma||, conversion source. Retain old A6/H24 views and CSV behavior where possible. Add metrics for density-weighted polarization, genomic spatial correlation, high-k energy, and temporal autocorrelation if practical. Distinguish oscillation/transport from heritable replication.

## 12. Verification checklist

1. Existing A6/H24 tests unchanged and pass. Verify legacy output/initialization and model switching; H30 zero eta/nu is an H30 ablation, NOT identical to H24.
2. H30 forward and derivatives: compare analytic J_q and J_theta against centered finite differences at random nondegenerate states. Hold C fixed for q/theta tests. Check all 28 entries including conversion-output row and bias, and exactly zero entries 29/30. Test constant conversion branch.
3. Finite-difference the full local energy in real/imag coordinates of all 33 complex components. Wirtinger derivative is (dE/dRe+i dE/dIm)/2. Compare to assembled local RHS including T, spinor gamma and alpha. At exact vacuum check finite RHS, but do not require a smooth Hessian there. Check common scalar and spinor phase invariance.
4. Frozen local scalar 2x2 and spinor star update against independent dense matrix exponential or analytic reference; verify both masses, zero coefficients, small omega/R, and predictor/corrector semantics. For homogeneous equal diagonal frozen scalar block with initial psi1=1, psi3=0, rho1=cos²(Tt), rho3=sin²(Tt). This is a frozen-block test, not the full nonlinear evolution.
5. Fourier SOC: single Fourier mode with only Z0 nonzero, b29=nu kx,b30=nu ky; Z0'=exp(-ih a)cos(hR)Z0, Zj'=-i exp(-ih a) b_j h sinc(hR)Z0. Test axis modes, mixed modes, k=0, nu=0, Nyquist and norm. Compare kinetic spectral energy with independent reference.
6. Compare CPU/GPU one local step, one kinetic step and complete step on small grids, random smooth states and zero/nonzero eta/nu. Compare diagnostics, verify shader compilation and GPU capability errors. Test 17 layers with MRT batching and padding, especially if final batch is partial.
7. On smooth states at fixed grid, compare dt,dt/2,dt/4 to verify roughly second-order global temporal convergence before long-time chaos dominates; test grid convergence separately. Mass drift should be consistent with floating-point error, energy drift should shrink under refinement. Do not impose mass projection or filtering as hidden fixes.
8. Check ablation matrix: eta=nu=0; SOC only; constant conversion only; neural conversion only; both. Use matched H30 initial states. Compare H24 separately. Track actual T and gamma, mobility, exchange, high-k tail and deformation; do not interpret a numerical instability as emergent activity. Long-time simulations and all parameter defaults remain exploratory.

## 13. Optional follow-up, not part of H30

If structures still coarsen, investigate frequency detuning or weak forcing separately, rather than silently adding gain/loss or modifying baseline potentials. H30 does not convert scalar material into genomic mass; it is intended as a minimal conservative step toward richer dynamics. A future reproduction mechanism would need a separate derivation and tests of heredity. Do not implement that in this addendum.
