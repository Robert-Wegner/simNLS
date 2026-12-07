# C36 — C28 with genetically controlled transport

## Architecture addendum for simNLS / Codex

Repository: https://github.com/Robert-Wegner/simNLS . This is a new, independently selectable architecture (`c36`), not a replacement for C28. The existing `markdown_addendum_c28.md` remains the reference for C28's local conversion physics. The repository tree inspected for this specification is `c38d27524d255e2a4ee9e31af278767785e517e7`. Reinspect the working tree before changing it. This addendum also explicitly replaces the **default settings of C28** with the user's successful experimental configuration in section 2. Do not change the default physics of A6, H24 or H30.

## 1. Objective and architectural decisions

C28 has produced coherent genomic territories, apparently different condensation-supported and dispersive-supported organizations, boundaries between some individuals, and competitive exclusion. The user reports that interactions become less frequent as the structures grow and their separation increases. These observations motivate this experiment but are not yet evidence of hereditary reproduction or sustained active motion.

C36 retains all C28 physics: asymmetric scalar substrate fluids, a defocusing genomic spinor, bounded density-dependent neural interactions, coherent scalar and pair conversion, and dispersive-fluid-induced internal frequency splitting. It adds a **state-dependent vector potential to the scalar substrate kinetic energies**, giving the genome control over physical currents in the surrounding material, not simply over its own carrier's motion. The vector potential is constructed from the local dispersive-fluid density gradient and its perpendicular. This is a local Hamiltonian derivative Schrödinger system. No damping, runtime noise, imposed swimming direction, explicit chemotaxis, fitness, reproduction, external drive, convolution, or new spatial dimension is introduced.

Choices for this first implementation:

- A single fully evolvable 3→3→6 MLP: four C28 outputs and two transport outputs. 36 raw genetic coordinates, 37 complex spinor components, 39 complex fields total.
- The original three density inputs are retained. The transport outputs multiply a geometric gradient basis rather than feeding Cartesian gradient components into the NN. This allows directional response without selecting a global Cartesian direction.
- Fluid 1 and fluid 3 receive different vector potentials; the spinor has no direct new vector potential. Its reciprocal response follows from variation of the same Hamiltonian. This is intentionally phenotypic transport, not H30 spin–orbit motion.
- A single shared transport vector, with scalar fluid 3 receiving a weaker, opposite vector potential by default. Relative currents can therefore be generated. This fixed asymmetry is exploratory and adjustable, not an encoded biological task.
- The perpendicular gradient uses a fixed orientation of the plane. The continuum model is translation invariant and covariant under proper rotations; it is not generally reflection invariant with a nonzero chiral output. A reflection-symmetric ablation disables the perpendicular channel. No claim is made of Galilean invariance or guaranteed self-propulsion.
- Retain the C28 decoder and the C28 weight scaling for **all** 36 genes. This deliberate choice enables exact embedding of a C28 state when new components are zero and transport is off. Do not silently use sqrt(36) for the old weights or normalize the raw genome at each step.

## 2. Required defaults: replace C28 preset, add C36 preset

The following is the user's exact most interesting baseline. Update `c28Defaults` in `spinor/model.js` and ensure switching to/resetting C28 actually loads these values, including the grid, seed, initialization, batch and timestep wherever those are managed by the UI. Do not apply these changes to other architecture presets. Existing saved settings must still override defaults. This is a request to change the C28 default preset, not necessarily the application's startup architecture.

```json
{
  "format": "spinor-nls-settings-v1",
  "architecture": "c28",
  "mode": "dynamic",
  "grid": 256,
  "length": 128,
  "dt": 0.01,
  "seed": 420,
  "noiseScale": 8,
  "noiseAmplitude": 3,
  "relativePhases": true,
  "batch": 10,
  "d1": 0.5,
  "d2": 0.45,
  "d3": 1,
  "a1": 1.515,
  "b1": 1.6,
  "a2": 1.3,
  "a3": 0.25,
  "r1": 1,
  "r2": 1,
  "r3": 0.4,
  "lambda": 3,
  "weightGain": 1,
  "biasGain": 0.3,
  "epsilon2": -0.25,
  "epsilon3": -0.55,
  "eta0": 0.04,
  "etaG": 0.16,
  "mu": 0.8,
  "zetaA": 0.35,
  "zetaB": 0.22,
  "midpointIterations": 8
}
```

C36 defaults inherit those values except for architecture, a more conservative timestep, and the added controls. The smaller timestep is intentional because the new derivative-dependent Hamiltonian has a spatially coupled nonlinear substep; it is not a proven stability bound.

```json
{
  "format": "spinor-nls-settings-v1",
  "architecture": "c36",
  "mode": "dynamic",
  "grid": 256,
  "length": 128,
  "dt": 0.005,
  "seed": 420,
  "noiseScale": 8,
  "noiseAmplitude": 3,
  "relativePhases": true,
  "batch": 10,
  "d1": 0.5,
  "d2": 0.45,
  "d3": 1,
  "a1": 1.515,
  "b1": 1.6,
  "a2": 1.3,
  "a3": 0.25,
  "r1": 1,
  "r2": 1,
  "r3": 0.4,
  "lambda": 3,
  "weightGain": 1,
  "biasGain": 0.3,
  "epsilon2": -0.25,
  "epsilon3": -0.55,
  "eta0": 0.04,
  "etaG": 0.16,
  "mu": 0.8,
  "zetaA": 0.35,
  "zetaB": 0.22,
  "midpointIterations": 8,
  "transportStrength": 0.8,
  "transportLength": 2.0,
  "transport3Ratio": -0.5,
  "transportChiral": true,
  "transportMidpointIterations": 8
}
```

New controls: $\nu=$ `transportStrength` (nonnegative, suggested sweep 0, 0.2, 0.4, 0.8, 1.2, 1.6); $\ell=$ `transportLength` (positive, suggested 0.5–4); $s=$ `transport3Ratio` (signed, suggested -1 to 1); $\xi=$ 1 if `transportChiral` true, 0 otherwise; transport midpoint iteration limit (integer 1–24). Preserve existing C28 midpoint setting for the local conversion substep. Support higher iterations or smaller dt when needed; never silently accept a failed solve. All physical parameters are nondimensional. No added control is a growth or death rate.

Why these defaults: at $n=0.5$, $q_2=1/3$. With a gradient scale of order $1/\ell$, and an output near 0.5, the transport velocity correction for fluid 1 is of order $0.05$ in simulation units, comparable to a modest phase current, not an overwhelming imposed drift. The exact bound for the chosen parallel/perpendicular basis is $|A|\le\sqrt2\nu q_2$, hence $|\Delta v_1|\le d_1\sqrt2\nu q_2$, with the actual value determined by the state. At the same $q_2$, that upper bound is about 0.19. $\ell=2$ is four grid spacings at the default resolution; it is a local gradient normalization length, not a convolution radius. No spatial simulation has established the best value of any new parameter.

## 3. Fields and genome

Use the periodic square $\Omega=\mathbb T_L^2$, with

$$\Psi=(\psi_1,Z_0,\ldots,Z_{36},\psi_3)^T\in\mathbb C^{39},\qquad Z\in\mathbb C^{37}.$$

$$\rho_1=|\psi_1|^2,\quad \rho_2=n=Z^\dagger Z,\quad \rho_3=|\psi_3|^2,\qquad q_i=\frac{\rho_i}{r_i+\rho_i},\quad q_i'=\frac{r_i}{(r_i+\rho_i)^2}.$$

For $n>0$, $H_k=e_0e_k^T+e_ke_0^T$ and

$$\theta_k=\frac{Z^\dagger H_kZ}{n}=\frac{2\operatorname{Re}(\bar Z_0Z_k)}{n},\qquad k=1,\ldots,36.$$

The raw genome lies in the real unit ball. At exact vacuum choose zero genes and evaluate forces by their zero limits, not by inserting a density floor into the physical Hamiltonian. Plot visibility thresholds are separate. As in C28, all genes evolve through the spinor PDE, not independent transport or training.

## 4. Network and ordering (preserve C28 indexing)

$$x=2q-\mathbf1,\quad h=\tanh(W_1x+b_h),\quad G=\tanh(W_2h+b_o),$$

with $W_1\in\mathbb R^{3\times3}$, $W_2\in\mathbb R^{6\times3}$ and biases in $\mathbb R^3,\mathbb R^6$. Output order: $G=(G_{12},G_{13},G_{23},G_c,G_\parallel,G_\perp)$. All activations are componentwise tanh.

Use C28's exact 28-slot layout and append the new parameters. One-based indices (JS arrays subtract one):

| Genes | Block |
|---|---|
| 1–9 | $W_1$ row-major |
| 10–12 | $b_h$ |
| 13–24 | $W_2$ rows 1–4 row-major |
| 25–28 | $b_o$ entries 1–4 |
| 29–31 | $W_2$ row 5 (parallel) |
| 32–34 | $W_2$ row 6 (perpendicular) |
| 35–36 | $b_o$ entries 5–6 |

Every weight is its raw gene times $s_w=g_w\sqrt{28/3}$; every bias is its raw gene times $s_b=g_b\sqrt{28}$, where $g_w=$ `weightGain`, $g_b=$ `biasGain`. The 28 is deliberate: this architecture extends the existing network without changing the meaning of its first 28 coordinates. Do not derive the index of a bias from the total output count. Do not automatically multiply the old parameters by $\sqrt{36/28}$. The new parameters have the same gain as the old parameters. A later normalization experiment can be a separate explicit setting, not a hidden default.

For any scalar function of outputs with adjoint vector $v=\partial L/\partial G$ at fixed explicit inputs, the standard reverse pass is

$$\delta_o=v\odot(1-G^2),\quad \delta_h=(W_2^T\delta_o)\odot(1-h^2),$$
$$L_q^{\rm NN}=2W_1^T\delta_h,\quad L_{W_1}=\delta_hx^T,\quad L_{b_h}=\delta_h,\quad L_{W_2}=\delta_oh^T,\quad L_{b_o}=\delta_o.$$

Scatter the latter four blocks using the exact indices above, multiplying by $s_w,s_b$ to obtain raw gene derivatives. This is Hamiltonian differentiation, not optimization.

## 5. Full Hamiltonian

Let $D_x=-i\nabla$ denote the spatial momentum operator, and use $D_g$ for the diagonal genomic frequency matrix to avoid confusion. Let $B=Z^TZ$, $C=2\operatorname{Re}(\bar\psi_1\psi_3)$, $P=\zeta_A\psi_1^2+\zeta_B\psi_3^2$ and

$$F=q_1G_{12}+q_1q_3G_{13}+q_3G_{23},\qquad J=\lambda F+\eta_gG_c C.$$

Retain the C28 local energy density:

$$\begin{aligned}
U_1&=-a_1\rho_1^2/2+b_1\rho_1^3/3,\\
U_2&=\epsilon_2 n+a_2 n^2/2,\\
U_3&=\epsilon_3\rho_3+a_3\rho_3^2/2,\\
\mathcal W_0&=q_2J+\eta_0 C+\mu q_3 Z^\dagger D_g Z+\operatorname{Re}(P\bar B).
\end{aligned}$$

Keep the original C28 frequency entries exactly: $\omega_0=0$; for $j=0,\ldots,13$, $\omega_{2j+1}=0.35+0.65j/13$ and $\omega_{2j+2}=-\omega_{2j+1}$. Append four pairs $\pm0.35,\pm0.55,\pm0.75,\pm0.95$ in that order for indices 29–36. This is a fixed physical splitting, not encoded by the network. The original C28 entries are not redistributed. The extension respects its approximate sign balance and keeps $\|D_g\|=1$.

### 5.1 Transport vector

Let $R$ be the 90-degree rotation $R(v_x,v_y)=(-v_y,v_x)$. Define

$$g=\nabla q_3,\qquad u=\ell g,\qquad s_u=\sqrt{1+|u|^2},\qquad b=u/s_u,$$
$$a=G_\parallel,\quad c=\xi G_\perp,\qquad A=\nu q_2(a b+cRb).$$

The scalar substrate potentials are $A_1=A$, $A_3=s A$, where $s=$ `transport3Ratio`. Set $s_1=1,s_3=s$. The spinor's kinetic energy remains unchanged. The fixed positive $\ell$ merely bounds gradient response; the continuum formula uses no nonlocal operator. For constant $q_3$ or zero genomic density, $A=0$.

### 5.2 Complete energy

$$\boxed{E=\int_\Omega\left[\sum_{i=1,3}\frac{d_i}{2}|(D_x-A_i)\psi_i|^2+\frac{d_2}{2}|\nabla Z|^2+U_1+U_2+U_3+\mathcal W_0\right]dx.}$$

This is the defining mathematical object; all PDE terms must be obtained by its variation. Do not add a separate advection rule. The square form of the kinetic energy is nonnegative, and the transport correction is not a standalone positive energy. With the original quartic constraint $\zeta_B^2<a_2a_3$ and positive quintic coefficient, the same large-density coercivity reasoning as C28 applies to the local potential (on the finite domain at fixed mass). This does not constitute a proof of PDE global well-posedness.

## 6. Exact continuum PDE and all reciprocal transport terms

Define $p_i=\operatorname{Im}(\bar\psi_i\nabla\psi_i)$ and the mechanical scalar currents

$$j_i=d_i(p_i-\rho_i A_i),\quad i=1,3,\qquad j_2=d_2\operatorname{Im}(Z^\dagger\nabla Z).$$

Variation of the kinetic energy with respect to the common real vector $A$ at fixed wavefunctions and their gradients gives

$$L_A=-j_1-sj_3=-J_v.$$

Here $J_v$ is a real two-vector, not the scalar local interaction $J$. The derivatives below hold this adjoint fixed in the chain rule: it already includes the derivative of the quadratic $A^2$ term. Do not differentiate $J_v$ again when computing first partial derivatives.

### 6.1 Transport derivatives with respect to density and genes

The output adjoint for the transport energy is

$$v_T=(0,0,0,0,-\nu q_2 J_v\cdot b,-\nu q_2\xi J_v\cdot Rb)^T.$$

Use the reverse pass in section 4 with $v_T$. Denote its raw gene gradient by $t_\theta$ and its input gradient by $t_q^{\rm NN}$. Add the explicit $q_2$ gate derivative:

$$t_q=t_q^{\rm NN}-\nu[J_v\cdot(a b+cRb)]e_2.$$

These are partial derivatives at fixed $g=\nabla q_3$ and fixed explicit wavefunctions and their derivatives. Do not include an additional derivative of the density appearing in $j_i$ here: that is accounted for by the fixed-$A_i$ covariant operator.

The gradient adjoint is

$$M_b=\frac{I}{s_u}-\frac{uu^T}{s_u^3},$$
$$\boxed{t_g=-\nu q_2\ell M_b(a I-cR)J_v.}$$

This follows from $R^T=-R$. The transport density potentials and spinor coefficients are

$$V_{T,1}=q_1't_{q_1},\quad V_{T,3}=q_3'(t_{q_3}-\nabla\cdot t_g),$$
$$\gamma_{T,k}=t_{\theta_k}/n,\qquad \alpha_T=q_2't_{q_2}-\sum_k\gamma_{T,k}\theta_k.$$

Numerically avoid the apparent division by zero: $v_T$ contains an explicit $q_2$. Backpropagate also (or instead) with $v_T/q_2$ evaluated algebraically without division, i.e. omit the $q_2$ factors in its last two entries. Then $\gamma_T$ is that scaled gene gradient divided by $r_2+n$. The fixed-genome mode sets $\gamma_T=0$ and does not subtract a decoder term, while retaining the density and gradient derivatives. At exact vacuum the spinor force is zero. $t_g$ is a local flux-like adjoint; its divergence is essential. Omitting it breaks the Hamiltonian model.

### 6.2 C28 local coefficients generalized to 36 coordinates

Compute the local NN derivatives $J_q,J_\theta$ with $C$ held fixed; the output adjoint is $(\lambda q_1,\lambda q_1q_3,\lambda q_3,\eta_g C,0,0)^T$. Add the explicit input derivative $\lambda(G_{12}+q_3G_{13},0,G_{23}+q_1G_{13})^T$ to the reverse-pass density derivative. Then

$$T=\eta_0+\eta_gq_2G_c,$$
$$V_1^0=-a_1\rho_1+b_1\rho_1^2+q_2q_1'J_{q_1},$$
$$V_3^0=\epsilon_3+a_3\rho_3+q_2q_3'J_{q_3}+\mu q_3'Z^\dagger D_gZ,$$
$$\gamma_k^0=J_{\theta_k}/(r_2+n),\qquad \alpha_0=\epsilon_2+a_2n+q_2'(J+q_2J_{q_2})-\sum_k\gamma_k^0\theta_k.$$

Again fixed mode sets the genetic derivative to zero. At fixed density the transport-output genes have zero direct local derivative, though all shared hidden genes can have nonzero derivative. Existing C28 pair conversion and dephasing act on all 37 spinor components, including new ones.

### 6.3 Full equations

$$\boxed{\begin{aligned}
i\partial_t\psi_1={}&\frac{d_1}{2}(D_x-A_1)^2\psi_1+(V_1^0+V_{T,1})\psi_1+T\psi_3+\zeta_A\bar\psi_1B,\\
i\partial_t\psi_3={}&\frac{d_3}{2}(D_x-A_3)^2\psi_3+(V_3^0+V_{T,3})\psi_3+T\psi_1+\zeta_B\bar\psi_3B,\\
i\partial_t Z={}&-\frac{d_2}{2}\Delta Z+\left[(\alpha_0+\alpha_T)I+\mu q_3D_g+\sum_{k=1}^{36}(\gamma_k^0+\gamma_{T,k})H_k\right]Z+P\bar Z.
\end{aligned}}$$

The covariant square means a sum of squares over axes, acting on the field. At fixed real $A_i(x)$ it expands to

$$ (D_x-A_i)^2\psi_i=-\Delta\psi_i+i(\nabla\cdot A_i)\psi_i+2iA_i\cdot\nabla\psi_i+|A_i|^2\psi_i.$$

Both derivative terms and the square term are required. The explicit state-dependence of $A$ generates the separate real potentials and spinor operator above. This is a derivative-dependent, generally quasilinear Hamiltonian Schrödinger system, not a reaction–diffusion equation. It is not strictly hyperbolic, and no finite propagation speed is implied by these terms.

## 7. Conservation, interpretation and limitations

The common global $U(1)$ phase symmetry gives total conserved mass $M=\int(\rho_1+n+\rho_3)dx$. The autonomous Hamiltonian conserves $E$ for regular continuum solutions. Periodic translation invariance gives conserved total canonical momentum $\int(p_1+\operatorname{Im} Z^\dagger\nabla Z+p_3)dx$. Mechanical and canonical momentum need not coincide. No claim of conservation of angular momentum on the periodic square. Local mass equations retain precisely the C28 sources:

$$R_A=2\zeta_A\operatorname{Im}(\psi_1^2\bar B),\quad R_B=2\zeta_B\operatorname{Im}(\psi_3^2\bar B),\quad R_C=2T\operatorname{Im}(\bar\psi_1\psi_3),$$
$$\partial_t\rho_1+\nabla\cdot j_1=-R_A+R_C,\quad \partial_t n+\nabla\cdot j_2=R_A+R_B,\quad \partial_t\rho_3+\nabla\cdot j_3=-R_B-R_C.$$

Transport changes currents, not the explicit mass conversion laws. In a transport-only substep each fluid's global mass is separately conserved. A nonzero $A$ does not imply a nonzero net current: phase gradients can compensate it. A parallel gradient potential with constant coefficient may be pure gauge in a static setting; the perpendicular channel and spatially varying coefficients permit nonzero curl. Neither channel guarantees propulsion or arrest of coarsening. Whole structures may still phase-lock, rotate, translate, fragment, or remain stationary. These are experimental possibilities, not programmed outcomes. Uniform $q_3$ removes the instantaneous vector potential, but a nonzero current can still produce a reciprocal gradient force through $\nabla\cdot t_g$; do not assume every transport derivative vanishes merely because $A=0$. All transport forces vanish when $\nu=0$.

## 8. Initialization and controls

Preserve the exact C28 initialization for C28 (including the seed, noiseScale and noiseAmplitude of its new preset). Implement a C36 initializer that starts from the C28 state, preserving $\psi_1,\psi_3$ and total pointwise spinor density. For a new random C36 run, reserve a small fixed fraction $f=0.08$ of the spinor's density for the new eight components. Let $Z^{old}$ be the original 29-component spinor; initialize the old coordinates as $\sqrt{1-f}Z^{old}$ and the new coordinates as $\sqrt{fn}e^{iS_0}u(x)$, where $u\in\mathbb C^8$ is a smooth periodic normalized field, and $S_0=\arg Z_0^{old}$ (take zero if reference component vanishes). Construct $u$ from seeded smooth periodic real/imaginary noise fields using an independent RNG stream so the original scalar initialization and old spinor RNG calls are unchanged. Use the existing relativePhases setting to choose real signed or weakly complex $u$. If the norm is zero use a fixed unit vector. For $n=0$ all spinor components are zero. No species are seeded. $f$ is a documented initialization choice, not a runtime constraint; no renormalization after initialization.

This makes old decoded genes smaller by factor $1-f$ initially. It is intentionally not exact equivalence with a C28 run. For an exact embedding test or checkpoint import use $f=0$ and set all extra components to zero, preserving the original state without rescaling. With $\nu=0$, the extra components remain zero and the original C28 continuum and discrete local updates are recovered (up to numerical roundoff and solver choice). With transport enabled, initially zero extra coordinates may evolve through transport backreaction. Include an explicit zero-extra embedding test even if checkpoint import is not currently supported.

Fixed-genome mode should have 36 fields and use fixed decoded genes only for evaluating the neural network, just as C28. Do not freeze the actual spinor or its mass. Decoupled mode should set neural density coupling, neural scalar conversion correction and transport strength to zero; retain C28 fixed conversion and dephasing as appropriate for the existing C28 control semantics. Verify actual code rather than silently changing existing controls. A `transportStrength=0` control is the clean transport ablation. For fair comparisons of dynamics from a C36 checkpoint, change only that strength and reset the diagnostic energy baseline if physics parameters change mid-run.

## 9. Numerical method: split three Hamiltonians

The current C28 solver uses Fourier kinetic propagation and a local implicit midpoint for onsite conversion. Do not insert derivative terms into its per-pixel local shader: neighboring midpoint states must be synchronized.

Split $E=E_K+E_0+E_T$, where $E_K$ is the original free quadratic kinetic energy, $E_0=\int(U_1+U_2+U_3+\mathcal W_0)$ and

$$E_T=\sum_{i=1,3}\frac{d_i}{2}\int\left(|(D_x-A_i)\psi_i|^2-|D_x\psi_i|^2\right)dx.$$

Use a symmetric second-order composition:

```
K(dt/2) -> T(dt/2) -> LocalC28(dt) -> T(dt/2) -> K(dt/2)
```

Here `K` is the current FFT propagation generalized to 39 fields, `LocalC28` is the existing local midpoint generalized to 36 genes, and `T` is a new global stencil midpoint step. This subtraction avoids counting the free scalar kinetic term twice. At zero transport strength skip both T steps completely. FFT reuse across consecutive steps is allowed only if the existing synchronization conditions remain satisfied.

### 9.1 Discrete transport Hamiltonian (required for the first implementation)

Use a periodic centered first derivative $\delta_a f(x)=[f(x+h e_a)-f(x-h e_a)]/(2h)$, $h=L/N$. Its adjoint in the discrete uniform cell inner product is $-\delta_a$; $D_a^h=-i\delta_a$ is self-adjoint. Use the same derivative operator for every occurrence in the discrete transport energy and its variation. Define $g^h=(\delta_x q_3,\delta_y q_3)$, and compute $A$ pointwise from this gradient. For each axis and scalar fluid, form

$$E_T^h=h^2\sum_x\sum_{i=1,3}\sum_a\frac{d_i}{2}\left(|D_a^h\psi_i-A_{i,a}\psi_i|^2-|D_a^h\psi_i|^2\right).$$

This is a local stencil approximation to only the correction. The free kinetic part remains the spectral Hamiltonian. Its discrete variational derivative (divide the ordinary coordinate derivative by $h^2$) at fixed $A$ is

$$\boxed{Q_i^h=\frac{d_i}{2}\sum_a[-D_a^h(A_{i,a}\psi_i)-A_{i,a}D_a^h\psi_i+A_{i,a}^2\psi_i].}$$

Do **not** substitute a discretized continuum product-rule expansion: centered differences do not obey that rule exactly. This operator is the exact discrete derivative of the correction, using the adjoint of the chosen stencil. For the chain rule, replace $p_{i,a}$ with $\operatorname{Im}(\bar\psi_i\delta_a\psi_i)$ in $J_v$ and use all formulas of section 6.1; replace $\nabla\cdot t_g$ by $\delta_xt_{g,x}+\delta_yt_{g,y}$. Then the complete transport substep force is

$$F_{T,1}=Q_1^h+V_{T,1}\psi_1,\quad F_{T,3}=Q_3^h+V_{T,3}\psi_3,\quad F_{T,Z}=(\alpha_TI+\sum_k\gamma_{T,k}H_k)Z.$$

The discrete transport force is not an approximation obtained by separately discretizing a continuum PDE; it is the exact derivative of the specified discrete energy. This is important for mass conservation and verification. The stencil has poor response at the Nyquist mode (centered first derivative vanishes there). Monitor high-frequency energy and repeat with finer grid. Do not introduce silent damping or filtering to fix a bad run. A later spectral derivative implementation is possible but must use matching adjoints throughout; no need to implement it in the first version.

### 9.2 Implicit midpoint for the coupled stencil

For input state $U$ and duration $\tau=dt/2$, solve globally

$$Y=U-\frac{i\tau}{2}F_T(Y),\qquad U_{out}=U-i\tau F_T(Y).$$

Use Picard iterations, initially $Y^{(0)}=U$, each iteration reading a frozen complete previous iterate. This is a spatially coupled solve, not 39 independent solves or a per-cell loop. A converged implicit midpoint step preserves every fluid's global quadratic mass for this transport Hamiltonian; it does not exactly conserve its nonlinear energy. The full composition is symplectic in the converged semidiscrete limit and second order; a finite Picard residual compromises these properties. Fixed iteration count is a performance choice, not a convergence guarantee.

Practical WebGL2 design: each iteration has at least two passes. (1) Read previous midpoint bank and neighbors, compute and cache $A_x,A_y,t_{g,x},t_{g,y}$ in one RGBA32F texture plus other per-cell data only if beneficial. (2) Read midpoint bank and cached fields, calculate the adjoint stencil derivatives and transport forces, recompute the local NN reverse pass if cheaper than storing 36 derivatives, and write the next midpoint bank. Never read and write the same texture in a draw. Cache $A$ and $t_g$ from the same iterate. The neighboring $A\psi$ products use neighboring midpoint fields and neighboring cached $A$. For each pass all MRT batches must complete before the next iteration or swap. Do not recompute the entire 39-component RHS per output lane if avoidable. The existing star multiplication can be generalized without a dense matrix.

After the final iteration, recompute the force at the final $Y$ (and cache pass) for the output update. Check a normalized fixed-point residual such as

$$\mathcal R=\max_x\frac{\|Y-U+i\tau F_T(Y)/2\|_2}{\max(1,\|U\|_2)}.$$

Use a GPU reduction and monitor residuals; recommended float32 target $10^{-6}$ with a warning/failure threshold around $10^{-5}$ initially, subject to actual device precision. CPU reference solve target $10^{-12}$, maximum e.g. 50 iterations. If the threshold is not met, pause and report a failed step, or retry with a smaller explicitly reported step from the original state. Never advance silently from an unconverged iterate. Retain the original bank until the check passes. Do not renormalize to hide drift. Smaller dt may be necessary at high strength or fine resolution. No claimed unconditional stability.

### 9.3 Texture shape and performance

39 complex fields = 78 float channels per point = 20 RGBA32F array layers, last layer has only two used channels. At 256², one full bank is 20 MiB, vs 16 MiB for C28; additional midpoint banks and scratch are required. Reuse resources where safe, but preserve immutable input during each midpoint solve. Check WebGL2 texture layer, attachment, sampler and float renderability capabilities. At 256² with many midpoint passes, performance may be materially lower than C28; provide a 128² debugging preset, not a change to the requested default. Avoid readback per draw; residual/diagnostic reductions should be GPU-side, with a robust acceptance strategy. CPU reference should first work on 8²–32² grids.

## 10. Repository integration checklist

Current code has `c28Defaults`, `modelShape`, `interactionC28`, `coefficients`, `c28Rate`, `midpointC28` in `spinor/model.js`; FFT splitting in `spinor/reference.js`, `spinor/gpu.js`; shader generation in `spinor/shaders.js`, `spinor/h24-shaders.js`, `spinor/h30-shaders.js`, `spinor/c28-shaders.js`; architecture-dependent controls and JSON import/export in `spinor/app.js` and `spinor/index.html`. Current code contains hardcoded C28 checks and sizes. Do not merely replace all occurrences of `28` with `36`: the NN ordering, old frequency entries, display modes and other architecture paths must be maintained.

- `model.js`: update C28 defaults; add `c36Defaults`, names (first 28 identical, then the new two rows and biases), shape, decoder handling, new network and reverse pass, C36 local coefficients and pair conversion for dynamic component count, and reusable transport functions. Audit any hardcoded 29 or scalar-fluid offsets (C36 scalar 3 real offset = 76). Retain C28 numerical behavior and public APIs.
- `initial.js`: add C36 initialization, and tests for density preservation, deterministic seed and zero-extra embedding. Do not change C28 initializer algorithm.
- `reference.js`: implement discrete transport energy, force and global midpoint; include transport correction in energy diagnostics; use symmetric split and actual shape for loops. Preserve all prior solvers.
- `gpu.js`: allocate architecture-dependent banks, scratch and reduction targets; add C36-specific transport programs and global midpoint stages, check convergence; retain spectral and physical diagnostics. Update uniform binding and resource cleanup. Use 20 layers for C36.
- Shader files: add `c36-shaders.js` or structured generator; reuse C28 equations but explicitly adapt shape, frequency spectrum and network indexing. Avoid accidental string replacements that shift the C28 output-bias indices or display-loop counts. Add stencil cache and force programs. Ensure all genes (36) participate in decoder, gene variation, custom genetic color projection and inspector. Retain C28 display semantics; do not interpret a color as unique identity.
- `app.js`, `index.html`: add independent C36 option, new controls and settings schema; preserve JSON format version and legacy import. C28 default reset must use the exact user JSON in section 2. C36 export includes all new keys; imported C28 files lacking them remain valid. Apply current C28 stability constraint `zetaB**2 < a2*a3` to C36 too. Validate all values, including positive reference densities and length, nonnegative transport strength, finite signed ratio and valid iteration count. Preserve other architecture presets and fixed/decoupled controls. Add transport diagnostics and visualizations below.
- `spinor/webgl-check.js` and `test/`: add C36 CPU/GPU regression and acceptance tests; run existing tests. No changes to unrelated root simulations or generated build artifacts unless required by the existing build pipeline.

## 11. Diagnostics and experimental protocol

Retain existing C28 mass, total energy, conversion sources, alignment, tail alignment, genetic coloring and overlap, residual and activity diagnostics. Include $E_T^h$ in total energy accounting, separate from the spectral free kinetic energy; the correction can be negative, so do not compute a high-wavenumber fraction using it as a denominator. Add these transport-specific views:

- $|A|$, scalar mechanical currents $j_1,j_3$ and their difference, transport contribution $-d_i\rho_i A_i$, and curl $\partial_xA_y-\partial_yA_x$. Vector field view may use sparse arrows as a visualization only.
- $G_\parallel,G_\perp$, genome-dependent transport force on the spinor, local density and transport divergence. Inspect raw values; avoid excessive color saturation.
- Global canonical momentum and mean mechanical current. The finite-difference transport energy breaks continuous translation symmetry at finite resolution, so exact continuum momentum conservation should not be claimed for the discrete method. Monitor convergence of momentum drift with resolution.
- Region tracking as an offline diagnostic only: density masks, weighted mean full genome, spinor overlap, centroid motion (unwrap periodic crossings), shape, local mass conversion, and identity before/after fragmentation. Compare actual transport with growth on one side and decay on the other; a moving density centroid does not itself prove a coherent structure is swimming.

Start with the exact successful C28 default as reference. Run C36 with transport disabled, then $\nu=0.4,0.8,1.2$ at the same seed and all other settings held fixed. Compare from the same C36 initial state or checkpoint. Next test $s=0$ (only fluid 1), $s=-0.5$ (default), $s=+0.5$ (co-directed vector potentials); compare chiral channel on/off. Test fixed genome and decoupled controls, and multiple seeds. Do not select solely on visual activity: monitor mass/energy drift, high-k activity, coherence, longevity, centroid displacement and interaction frequency per surviving region. Look for persistent transport or recurring shape changes, not merely a more energetic transient. Keep changes to spatial-scale selection, noise, and damping out of this architecture.

## 12. Acceptance tests before interpreting results

1. Network ordering and gradients: verify 36 slots, preservation of C28 mapping, finite differences of both output adjoints and input derivatives; include fixed-genome case. Verify new output gene derivatives vanish for the local energy and are active for transport when appropriate.
2. Full discrete energy gradient: random small periodic complex states in float64, including nonuniform densities/phases, signed $s$, both $\xi$ settings. For each real or imaginary coordinate check $\partial E_T^h/\partial\operatorname{Re}\psi=2h^2\operatorname{Re}F_T$, $\partial E_T^h/\partial\operatorname{Im}\psi=2h^2\operatorname{Im}F_T$. Test every field family and both the explicit covariant and reciprocal force terms. Use directional derivatives as additional efficient tests. Test zero and tiny densities without modifying physical equations.
3. Zero strength: $A=0$, $E_T^h=0$, $F_T=0$, and skip the step. Embed a C28 state into C36 with zero extra components, and verify C28 local energy, coefficients, transfer sources and time evolution at equal dt agree up to roundoff. No new runtime noise.
4. Gauge geometry: analytic constant-density/constant-current cases and periodic plane waves; verify $A=0$ for uniform $q_3$, but do not assume force zero when reciprocal gradient adjoint varies. Verify orientation covariance of continuum formulas and proper behavior under sign changes of $s$ and $\xi$.
5. Mass: check transport-only instantaneous total and each-family mass derivatives vanish; check converged midpoint preserves each family to solver precision. Full C36 must preserve total mass, not necessarily individual masses. Verify C28 source signs and physical diagnostics remain unchanged.
6. Time convergence: compare dt, dt/2, dt/4 at fixed spatial grid and sufficiently tight midpoint residuals; expect second order in smooth resolved regimes. Verify reversibility by stepping forward and backward in the CPU reference. Test residual failure path and no state commit on failure.
7. Spatial convergence: repeat at 128², 256² and if feasible 512² at fixed L; use smooth common initial data or interpolated checkpoint, not independent random noise. Verify derivative stencil consistency and high-k behavior. A color image is not a convergence test.
8. CPU/GPU agreement on small grids for force, one transport step, full split step, energy and mass. Test MRT batching on devices with only four draw buffers and verify last-layer padding is zero. Validate all visualization modes and settings round-trip for every architecture.
9. Regression: old imported C28 settings should reproduce their former equations and initialization, while the new default settings are exactly the user JSON. A6/H24/H30 remain unchanged. Run `npm test` and the existing WebGL check page with C36 added.

## 13. Deliverable and limitations

Implement the new model in parallel with C28, update the C28 default only as explicitly requested, and report test results and any numerical limitations. Do not claim emergent evolution, directed locomotion, hereditary reproduction or stability from an untested parameter set. This specification is a concrete Hamiltonian experiment in genetically controlled physical transport, not a proven motility mechanism. A static current-free solution can remain possible, and a finite spatial scale is not guaranteed. If C36 still coarsens, investigate whether the actual current is cancelled by phase gradients or whether coherent structures experience only transient transport before introducing other physical mechanisms.
