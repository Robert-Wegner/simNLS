# C36-P CUDA — population-encoded genome

This update is based on the previous C36 canonical-conversion update ZIP (itself based on simNLS commit `b5fc9f425ba0c75d20d410c7a6325b9c86df8047`). It adds architecture ID `c36p` alongside C28, C34 and canonical C36. It does not replace the legacy browser C36 transport experiment.

## Run

Extract the update into the simNLS repository root. Upload only `CUDA/C36P_CUDA_runner.ipynb` to the GPU instance, then run its four code cells. The notebook embeds all dependencies except NumPy and CuPy. The separate `c36p_cuda_engine.py` requires the adjacent `visualizations.py`. Restart the viewer server and refresh the browser. Download completed block ZIPs from `c36p_runs/<run-id>/` to `viewer/data/` on your local machine. Existing recordings and notebooks remain valid.

The notebook starts with grid 256, length 128, dt 0.005, seed 423, noiseScale 16, noiseAmplitude 3, duration 20, snapshotInterval 0.1, graph size 19 (19 interior steps). Seven RGB8 modes give 201 frames and 263.81 MiB before ZIP overhead. This short run is intended to check GPU compilation and initial evolution. Longer runs are not yet benchmarked. For duration 1000, snapshotInterval 0.8, graph size 53, there are 1251 frames and approximately 1.60 GiB of data. Graph sizes remain limited to 0..64.

## Fundamental fields and genome

Two complex scalar fluids psi1, psi3 and a 37-component complex spinor Z, 39 complex fields in total. Define

```
n = sum |Z_k|^2,  f_k = |Z_k|^2/n
Q = sum |Z_k| Z_k / sqrt(n)
```

At total genomic vacuum define Q and genes to be zero. There is no special reference-component phase or inverse reference amplitude. The 36 genes are theta=L f, using the fixed orthonormal Householder basis of the zero-sum subspace of R^37:

```
A = 1/sqrt(37), B = 1/(37-sqrt(37))
theta_k = f_k + A*f_0 - B*sum(f_1,...,f_36), k=1..36
```

Thus LL^T=I and L 1=0. The label 0 enters only as a coordinate convention for the linear encoding; its population may freely vanish. The accessible genes lie in a rotated simplex, with squared norm sum(f_k^2)-1/37 <= 36/37. Unlike the old C36 decoder, every individual component phase can change without altering the genes. The orientation of the simplex relative to the neural weights is a design choice. Fixed mode accepts 36 external test genes with norm <=1 as before; these are a control, not necessarily realizable by a population vector.

Initialization uses the same smooth physical-density and physical-phase textures as C36. For genomic populations, 37 independent smooth Fourier textures are standardized to unit spatial standard deviation and converted to log-populations using 0.5*noiseAmplitude, then normalized by softmax. When noiseAmplitude=0 all fractions are equal (zero genes). The notebook defaults to relativePhases=false, giving all components a common local initial phase. When true, independent smooth relative phases of RMS 0.15*noiseAmplitude are added. No phase locking or noise is imposed during evolution. The population initialization changes the distribution of genes relative to C36; existing weightGain and biasGain are initially unchanged. For weak network contrasts, a separate experiment with weightGain=3, biasGain=0.9 may be useful; those values are not calibrated.

## Neural network and Hamiltonian

Same C36 six-output network: density inputs x_i=2q_i-1, q_i=rho_i/(r_i+rho_i); 3 tanh hidden units, 6 logits. Genes 1..9 W1, 10..12 hidden biases, 13..30 W2, 31..36 output biases. Weight and bias multipliers are weightGain*sqrt(12), biasGain*6. With p=softmax(logits), alpha=interactionRestriction, pDmean=mean(p[:3]):

```
G_i = (1-alpha)*tanh(z_i) + 1.5*alpha*(pDmean-p_i), i=0..2
C_i = (1-alpha)*sigmoid(z_i) + alpha*p_i, i=3..5
```

Order G12,G13,G23,C12,C13,C23. At alpha=1 the density couplings sum to zero and all six functions share the allocation budget. At alpha=0 the outputs are independent. Same physical coefficients as canonical C36, no added potential or phase inputs. The local energy is

```
K  = (d1 |grad psi1|² + d2 ||grad Z||² + d3 |grad psi3|²)/2
U1 = -a1 rho1²/2 + b1 rho1³/3
U2 = epsilon2 n + a2 n²/2
U3 = epsilon3 rho3 + a3 rho3²/2
WD = lambda q2 (q1 G12 + q1 q3 G13 + q3 G23)
WC = 2 q2 [kappa12 C12 Re(conj(Q) psi1)
           +kappa13 C13 Re(conj(psi1) psi3)
           +kappa23 C23 Re(conj(Q) psi3)]
H  = integral (K+U1+U2+U3+WD+WC) dx
```

The PDEs are the canonical complex Hamiltonian derivatives, with all neural and decoder backreaction. For implementation let F=(WD+WC)/q2 be the expression inside that factor, t=partial F/partial theta, F_i=partial F/partial q_i (holding Q and explicit coherences fixed), M=kappa12 C12 psi1+kappa23 C23 psi3. Write u=Z/sqrt(n), m_k=|u_k|, e_k=u_k/m_k (zero if m_k=0), and q2'=r2/(r2+n)^2. The local genomic force is

```
A0 = epsilon2+a2*n+q2'*(F+q2*F_2)
     -(t dot theta+Re(conj(Q)*M))/(r2+n)
i dZ_k/dt = [A0 + (L^T t)_k/(r2+n)]*Z_k
            +q2*(1.5*m_k*M + 0.5*u_k*e_k*conj(M))
```

In fixed mode set t=0. At full genomic vacuum the genomic force is zero. The expression uses normalized components, not inverse unnormalized component amplitudes. The apparent phase unit at an individual zero is multiplied by a vanishing component and has a continuous zero force limit. This removes the prior reference singularity. The full vacuum extension has a continuous force; it is not claimed to be analytic there.

## Inheritance and sources

For local conversion the component-population rates are

```
dot n_k = 2 q2 m_k Im(conj(Z_k)*M)
J_A = 2 q2 kappa12 C12 Im(conj(Q)*psi1)
J_B = 2 q2 kappa23 C23 Im(conj(Q)*psi3)
J_C = 2 q2 kappa13 C13 Im(conj(psi1)*psi3)
source1=J_C-J_A; source2=J_A+J_B; source3=-J_C-J_B
```

If all nonzero genomic components share a phase, their fractional population rates coincide, so instantaneous conversion preserves all genes exactly. This is not a generally invariant aligned manifold: the backreaction creates component-dependent phase rates, and the kinetic operator can redistribute populations. Differential conversion can modify genes when phases differ. Local density interactions themselves do not directly transfer component populations. The full continuum system conserves total mass, energy and momentum; numerical midpoint iterations and complex64 arithmetic only approximate these invariants. No ongoing forcing, damping, artificial frequency splitting or pair-conversion energy.

## Diagnostics and limitations

`phaseCoherence` is |Q|/sqrt(n) in [0,1]; 1 means all occupied components have the same phase. `populationConcentration` is (37 sum f_k²-1)/36 in [0,1]; 0 means equal populations, 1 means a single occupied component. Both use a genomic visibility mask for RGB. `collectivePhase` now means arg Q (brightness uses |Q|²). The old `alignment` is still the separate diagnostic |sum Z_k²|/n, which is not the conversion amplitude. `referenceFraction`, `conjugateMagnitude`, `tailAlignment` and reference-relative phase are not shown in C36-P. Existing canonical C36 archives retain their original semantics.

Validated on CPU: analytic local gradient versus finite differences for all 39 complex fields; all restriction levels sampled, fixed and decoupled modes; total mass and common-phase symmetry; decoder invariance to independent component phase shifts; coherent instantaneous inheritance; individual zeros and full vacuum; scalar/genomic sources; recording and viewer round trips; legacy C28/C34/C36 regressions. C++ host emulation of the CUDA warp rate agreed with the independent CPU reference to max absolute complex error 7.11e-8 for the tested states. A 16² length-8 CPU split-step test reached t=2 with mass drift 4.44e-15 and energy drift -5.36e-7. These are small tests, not long-run validation. No NVIDIA device was available for compiling or running the actual GPU kernel. Leave selfTest enabled for the first GPU run. Emergent cells, replication fidelity and performance are unverified.
