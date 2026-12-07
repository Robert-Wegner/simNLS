# simNLS addendum: C44P — spinorial substrate transport

## Objective and scope

Add an optional architecture `c44p` alongside C28 and C36, not a replacement. Preserve C28's conservative material exchange, genetic decoder, density-dependent neural interactions, and disruption. Replace C36's derivative-dependent vector potentials with constant-coefficient linear polarization transport in the two substrate fluids. The genome influences polarization through pointwise Hamiltonian interactions. The purpose is to explore motion without the expensive spatially coupled nonlinear midpoint solve. Do not introduce particles, nonlocal kernels, damping, noise during evolution, explicit locomotion rules, or fitness functions. Do not change C28/C36 defaults or existing solver behavior.

Design choice: use three complex components per substrate, rather than a Pauli doublet, so that both scalar coherent conversion and pair conversion can retain simple rotation-invariant expressions, and C28 has an exact embedded limit. Use four new neural outputs (16 new genes) for independent control of each substrate's polarization energy and rotation. The extra fields are inexpensive compared with C36's repeated spatial passes. This is a new model, not an algebraically equivalent implementation of C36.

## 1. Fields and decoder

On the periodic 2D domain, let `Y1=(u1,v1x,v1y)`, `Z=(Z0,...,Z44)`, `Y3=(u3,v3x,v3y)`. There are 51 complex fields, 102 real numbers per cell, 26 RGBA layers (last two channels unused). `Y_i` transforms under proper spatial rotations as a scalar plus a real two-vector representation, with complex amplitudes. Define

$$\rho_i=Y_i^\dagger Y_i\quad(i=1,3),\qquad n=\rho_2=Z^\dagger Z,\qquad q_i=\rho_i/(r_i+\rho_i),\quad q_i'=r_i/(r_i+\rho_i)^2.$$

$$\theta_k=2\operatorname{Re}(\bar Z_0 Z_k)/n,\quad k=1,\ldots,44.$$

Use C28's normalized-amplitude decoder and vacuum convention. At n=0 set theta=0 and use the continuous zero-spinor limit for the rate. The energy terms depending on theta are multiplied by q2; their first derivatives with respect to Z extend continuously at vacuum (not necessarily second derivatives). Preserve fixed-genome semantics: use prescribed theta for network evaluation and suppress decoder derivatives only in that mode.

## 2. Linear transport and polarization

Define real symmetric matrices

$$S_x=\begin{pmatrix}0&1&0\\1&0&0\\0&0&0\end{pmatrix},\qquad S_y=\begin{pmatrix}0&0&1\\0&0&0\\1&0&0\end{pmatrix},$$

and Hermitian matrices

$$Q=\operatorname{diag}(0,1,1),\qquad L=\begin{pmatrix}0&0&0\\0&0&-i\\0&i&0\end{pmatrix}.$$

For each substrate, introduce the local polarization vector and invariants

$$\boldsymbol s_i=(Y_i^\dagger S_xY_i,Y_i^\dagger S_yY_i)=2\operatorname{Re}(\bar u_i\boldsymbol v_i),\quad N_i=Y_i^\dagger QY_i,\quad C_i=Y_i^\dagger LY_i=2\operatorname{Im}(\bar v_{ix}v_{iy}).$$

`N_i` measures vector-component occupation; `C_i` measures internal angular polarization. The linear operator is

$$K_i(D)=\tfrac{d_i}{2}|D|^2 I_3+c_i(S_xD_x+S_yD_y),\qquad D=-i\nabla.$$

For Z keep `K2=d2 |D|² I45 /2`. The current of each substrate is

$$\boldsymbol j_i=d_i\operatorname{Im}(Y_i^\dagger\nabla Y_i)+c_i\boldsymbol s_i,$$

and `j2=d2 Im(Z†∇Z)`. Hence the genome can influence current by changing internal polarization, not by changing the differential operator. `|s_i|≤rho_i`. A nonzero local polarization does not necessarily mean net blob motion; circulating or compensating flows may occur.

## 3. Neural law

Use `3 → 3 → 8`, tanh on both layers, inputs `2q-1`. Keep C28's exact first 28 gene meanings and scales `sw=weightGain*sqrt(28/3)`, `sb=biasGain*sqrt(28)`.

* 1–9: W1 row-major; 10–12: b1.
* 13–24: W2 rows 0–3, row-major; 25–28: biases rows 0–3.
* 29–40: W2 rows 4–7, row-major; 41–44: biases rows 4–7.
* Outputs (zero-based): 0 G12, 1 G13, 2 G23, 3 Gc, 4 Ggap1, 5 Grot1, 6 Ggap3, 7 Grot3.

The new outputs control each substrate's scalar/vector energy gap and rotation of its internal vector polarization. They are scalars; no Cartesian direction is encoded. Gap control can change the relative phase and occupation response between scalar and vector components; the L generator can rotate existing vector polarization. Neither can create a chosen direction from perfectly symmetric data. Directional seeds come from the physical linear transport, collisions, and spontaneous symmetry breaking. The L term permits chirality (proper rotational symmetry, not necessarily reflection symmetry). No gradient or current inputs are required.

## 4. Complete Hamiltonian

Let `B=Z^T Z`, `A_i=Y_i^T Y_i`, `R13=Re(Y1†Y3)`, `F=q1 G12+q1 q3 G13+q3 G23`, `T=eta0+etaG q2 Gc`, `P=zetaA A1+zetaB A3`. Define Dg diagonal: first 29 entries exactly `c28Frequencies`; append eight +/- pairs of magnitudes `0.35+0.65*j/7`, j=0..7. Set `Dsum=Z†Dg Z`.

$$\begin{aligned}E=\int_\Omega [&\sum_{i=1,3}(\tfrac{d_i}{2}|\nabla Y_i|^2+c_i\operatorname{Re}(Y_i^\dagger(S_xD_x+S_yD_y)Y_i)) +\tfrac{d_2}{2}|\nabla Z|^2\\
&-\tfrac{a_1}{2}\rho_1^2+\tfrac{b_1}{3}\rho_1^3+\epsilon_2 n+\tfrac{a_2}{2}n^2+\epsilon_3\rho_3+\tfrac{a_3}{2}\rho_3^2\\
&+\lambda q_2 F+2T R_{13}+\mu q_3 Dsum+\operatorname{Re}(P\bar B)\\
&+\sum_{i=1,3}\left[m_iN_i+q_2(g_i G_{\mathrm{gap},i}N_i+w_i G_{\mathrm{rot},i}C_i)\right]]\,dx.\end{aligned}$$

`m_i` is a fixed gap; `g_i,w_i` are strengths. All coefficients are real. Pair conversion uses the symmetric real-representation bilinear `Y_i^T Y_i`, not the density. This and `Y1†Y3` are invariant under simultaneous spatial and internal proper rotations. All terms are invariant under the common U(1) phase transformation. The linear first-order energy is bounded below relative to positive dispersion (`d_i>0`), by completing the square in Fourier space; it does not introduce an unbounded negative high-k branch. Keep C28's `zetaB²<a2*a3` validation. Local polarization terms are bounded in magnitude by constants times the mass.

## 5. Explicit local rates (implement analytically)

Define

$$U=\lambda F+2\eta_gG_c R_{13}+\sum_{i=1,3}(g_iG_{\mathrm{gap},i}N_i+w_iG_{\mathrm{rot},i}C_i).$$

During NN differentiation, hold `R13,N_i,C_i` fixed. Let `U_q,U_theta` denote partial derivatives of this expression, including explicit q dependence in F. Backpropagate once with output adjoints

`[lambda*q1, lambda*q1*q3, lambda*q3, 2*etaG*R13, g1*N1, w1*C1, g3*N3, w3*C3]`.

For `U_q`, add the explicit F derivatives `lambda*(G12+q3*G13, 0, q1*G13+G23)` to the derivatives through the network. Define

$$\gamma_k=\frac{\partial_{\theta_k}U}{r_2+n},\quad \alpha=\epsilon_2+a_2 n+q'_2(U+q_2U_{q_2})-\sum_k\gamma_k\theta_k.$$

For fixed genomes set gamma=0. Define `v1=-a1*rho1+b1*rho1²+q2*q1'*U_q1`, `v3=epsilon3+a3*rho3+q2*q3'*U_q3+mu*q3'*Dsum`. Define `M_i=(m_i+q2*g_i*Ggap_i)Q+q2*w_i*Grot_i*L`.

The complete PDE (linear operator plus local rate) is

$$\begin{aligned}i\partial_tY_1&=K_1Y_1+v_1Y_1+M_1Y_1+TY_3+\zeta_A B\bar Y_1,\\
i\partial_tY_3&=K_3Y_3+v_3Y_3+M_3Y_3+TY_1+\zeta_B B\bar Y_3,\\
i\partial_t Z&=K_2Z+(\alpha I+\mu q_3D_g+\sum_k\gamma_kH_k)Z+P\bar Z,\end{aligned}$$

where `H_k=e0 ek^T+ek e0^T`. Differentiate all q and decoder dependencies; do not treat NN outputs as externally prescribed potentials. The explicit `M_i`, `T`, and pair terms account for derivatives of the held-fixed invariants. No additional force or conversion term is needed.

Conserved quantities in the continuum: total E, total mass `integral(rho1+n+rho3)`, total canonical momentum by translation symmetry. Individual fluid masses change by conversion; the linear polarization terms and local Hermitian M_i do not exchange mass between fluids. For diagnostics the pair source into Z is `2 Im(P conj(B))`; scalar conversion source into Y1 is `2 T Im(Y1†Y3)` and the opposite into Y3. These follow from `i U_t=...`. Exact time integration conserves these quantities; the split solver conserves mass up to midpoint convergence/roundoff and approximates energy conservation. Global well-posedness is not claimed.

## 6. Efficient Fourier step — no spatial nonlinear solver

For each Fourier mode k define `S(k)=kx*Sx+ky*Sy`, `r=|k|`. Since `S³=r² S`,

$$e^{-i\tau K_i(k)}=e^{-i\tau d_i r^2/2}\left[I-i\frac{\sin(c_i\tau r)}r S+\frac{\cos(c_i\tau r)-1}{r^2}S^2\right].$$

At k=0 use identity; stable small-argument evaluation of sin/r and cos-minus-one/r² (or use normalized direction and `-2*sin(angle/2)^2`). Explicit implementation: for r>0 let `e=k/r`, `vL=e·v`, `vT=v-e*vL`; then `u'=cos(a)*u-i*sin(a)*vL`, `vL'=cos(a)*vL-i*sin(a)*u`, `v'=vT+e*vL'`, with `a=c_i*tau*r`. Multiply all three by the ordinary dispersion phase. Use complex arithmetic. Z gets the existing single phase. Cache phase/cos/sin textures by duration, c_i, d_i, grid and length. No FFTs beyond the ordinary C28 forward/inverse pair. The transverse mode is unchanged except for the common dispersion phase. Keep m_i in the local step for simplicity.

Use existing symmetric split `K(h/2) L(h) K(h/2)` with C28 pointwise implicit midpoint for L. No transport cache, stencil, spatial midpoint iteration, transport residual readback, or C36 rollback mechanism is needed for this architecture. Each local midpoint invocation can load all fields and iterate within the shader as C28 does. Maintain spectral caching and consecutive half-step merging.

## 7. Repository integration

Repo reviewed at `399190b01b342111f95adfe70fcd44a92fb41f9f`. Add a dedicated C44P shape and shader generator rather than attempting to blindly extend the current scalar-first/scalar-last replacements.

* `spinor/model.js`: `c44pDefaults`, `c44pNames`, model shape with explicit family ranges, density/decoder/NN/local-rate routines. Keep existing architectures unchanged.
* `spinor/shaders.js`, new `spinor/c44p-shaders.js`: explicit load/pack functions. Suggested layout: complex indices 0..2 Y1, 3..47 Z, 48..50 Y3; RGBA layer j contains indices 2j,2j+1. Final unused channel pair zero. No assumptions that all fields between first and last scalar are genomic. FFT remains generic; kinetic shader must handle layers containing mixed families, gather each substrate triplet where necessary. Keep padded values zero. Pointwise local and diagnostics use same shared formulas.
* `spinor/gpu.js`: compile/select the C44P shader and kinetic phase textures; use C28 step scheduling, not C36 branch. Preserve existing fallback paths.
* `spinor/initial.js`: initialize original scalar amplitudes using C28 initialization for u1,u3. Initialize vector amplitudes at zero (linear transport then creates them from scalar gradients). Initialize Z using existing genomic scheme generalized to 44 genes; no imposed motion or directional bias. Optional exact C28 comparison: embed a C28 state by copying Z0..28 and zeroing Z29..44 and v1,v3. With c1=c3=0 this subspace is invariant, and the original C28 dynamics are recovered (even nonzero gap/rotation strengths vanish on the subspace). Fresh C44P random initialization need not match C28 because it has extra genes.
* `spinor/reference.js`: add CPU local rate/kinetic representation for the new layout; existing diagnostics and exporter must use family ranges, not hardcoded scalar positions.
* `spinor/app.js`, `index.html`: selectable architecture; expose new controls; settings round-trip; total substrate densities in RGB; scalar phase view explicitly labeled u_i; add optional polarization magnitude/direction and physical current view for each substrate, and the four neural output views. Existing genetic RGB projection extends to 44. Inspector shows density, polarization and genes. Use existing diagnostic cadence, no synchronous readback per substep.

## 8. Defaults (exploratory)

Use C28's current successful defaults unchanged except architecture and the added parameters below. The new constants are deliberately moderate, not fitted. Start with dt=0.01; user can reduce if conservation worsens. Speeds have units length/time, gaps and rotation strengths frequency. Set `spinSpeed1`/`spinSpeed3` independently (including zero). Set gap/rotation strengths to zero independently for controls. A negative spin speed reverses the polarization contribution; no required opposite-sign constraint.

```json
{
  "format": "spinor-nls-settings-v1", "architecture": "c44p", "mode": "dynamic",
  "grid": 256, "length": 128, "dt": 0.01, "seed": 420, "noiseScale": 8, "noiseAmplitude": 3,
  "relativePhases": true, "batch": 10,
  "d1": 0.5, "d2": 0.45, "d3": 1,
  "a1": 1.515, "b1": 1.6, "a2": 1.3, "a3": 0.25,
  "r1": 1, "r2": 1, "r3": 0.4, "lambda": 3, "weightGain": 1, "biasGain": 0.3,
  "epsilon2": -0.25, "epsilon3": -0.55, "eta0": 0.04, "etaG": 0.16, "mu": 0.8,
  "zetaA": 0.35, "zetaB": 0.22, "midpointIterations": 8,
  "spinSpeed1": 0.5, "spinSpeed3": 0.7,
  "spinGap1": 0.4, "spinGap3": 0.4,
  "spinGapGain1": 0.8, "spinGapGain3": 0.8,
  "spinRotationGain1": 0.8, "spinRotationGain3": 0.8
}
```

Mapping: spinSpeed=c, spinGap=m, spinGapGain=g, spinRotationGain=w. Keep all existing settings defaults for other models. The physical speed and local neural controls should be user adjustable. Expected cost: more FFT channels and local arithmetic than C28, but no C36 spatial iteration passes; actual speed and phenotype behavior unknown. This is not a guarantee of propulsion or evolutionary improvement.

## 9. Implementation acceptance

Keep validation lightweight: ensure the app builds, shader compiles and a short run has finite fields with working controls. If convenient check the embedded zero-speed C28 limit once. Do not spend time on extensive test suites, parameter sweeps, long simulations or automated behavioral validation; the user will perform experiments. Do not modify the existing C28/C36 physics in this task.
