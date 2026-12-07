# Evolutionary dynamics in a local nonlinear Schrödinger spinor fluid

**Mathematical model and WebGL2 simulation specification**  
**Status:** exploratory theoretical design; not yet a demonstrated evolutionary system.  
**Implementation target:** a browser-based, two-dimensional WebGL2 simulation.

## 0. Executive summary and scope

The project aims to discover whether evolutionary-like dynamics can emerge from a single autonomous, nonlinear wave equation rather than from an evolutionary algorithm attached to a physical simulation. The substrate is composed of a small number of qualitatively different nonlinear Schrödinger (NLS) fluids. One fluid has internal degrees of freedom that encode the parameters of a neural network. That network specifies local couplings between the physical fluids. The couplings in turn modify the motion and internal state of the information-bearing fluid. The intended feedback is therefore

$$
\text{internal information}\longrightarrow\text{physical interaction law}
\longrightarrow\text{physical structures}\longrightarrow\text{internal information and its propagation}.
$$

The central hypothesis is that some internal states may construct physical configurations that maintain, transport, or propagate those states more effectively than others. Persistent information-bearing structures, rather than individual field components, are the candidates for emergent organisms. No such behavior is assumed or guaranteed.

**Implement the core model first:** two scalar NLS fields and one seven-component spinor, all on the same periodic 2D domain. Use the phase-and-amplitude decoder (Variant A), a six-gene conditional neural architecture, and the Hamiltonian-derived equations below. Use the explicit midpoint frozen-matrix split-step algorithm in §10. The alternative architectures, additional pressure terms, and wave conversion described later are experiments, not required parts of the first implementation.

### Non-negotiable constraints

- Every unknown is a field of $x=(x_1,x_2)$ and time $t$ only. Internal component indices are not additional spatial dimensions.
- The PDE is local in physical space. No spatial convolution, kernel, spatial diffusion, or genome-space integral is part of the model.
- No discrete agents, fixed species, predefined genome families, resource tokens, selection algorithm, fitness function, or artificial birth/death rules.
- No separate advected genome field; the genome is a derived observable of the spinor.
- Use real Hamiltonian interaction energies and the corresponding complex variational derivatives. Do not silently drop the decoder chain-rule terms.
- All genetic variation in the core model comes from deterministic wave dynamics. Randomness is allowed in the initial conditions, not as per-step mutation noise by default.
- Do not use visual complexity as evidence of evolution. Numerical convergence, coherent identity and propagation must be examined independently.

## 1. Why this representation?

A scalar NLS field $\psi=\sqrt\rho e^{iS}$ has density $\rho=|\psi|^2$ and current $j=d\,\operatorname{Im}(\overline\psi\nabla\psi)$. Away from nodes the Madelung velocity is $v=d\nabla S$. This makes quantum hydrodynamics a useful physical language for a continuous substrate that can form droplets, waves, vortices, and interfaces.

Earlier candidate representations reveal important trade-offs:

| Representation | Main problem |
|---|---|
| A separately transported NN parameter field $\theta(x,t)$ | Requires a carrier and a transport law; parameter averaging is not generally phenotype averaging; feedback need not conserve energy. |
| A continuous genomic population $g(x,\theta,t)$ or $\chi(x,\theta,t)$ | Expressive, but a $K$-dimensional genome makes the numerical domain $2+K$ dimensional. |
| Several genomic fluids $\chi_a(x,t)$ with advected $\theta_a(x,t)$ | Imposes a finite number of locally distinguishable genomic channels and a separate transport system. |
| A spinor with a decoded internal state | A single local wave field carries material and information. The system can be fully Hamiltonian, but independent genomes cannot generally coexist at one point without interference. |

We choose the last option and merge the spinor with one of the substrate fluids. Its individual internal components encode information; they do **not** represent species. A genome is a continuous local state, not an externally assigned label.

## 2. General mathematical construction

### 2.1 Domain and fields

Use the periodic square $\Omega=\mathbb T_L^2=[0,L)^2$, with periodic boundary conditions on every field. The model also makes sense formally on $\mathbb R^2$ with appropriate decay or background conditions. All equations below are nondimensional, with $\hbar=1$.

A general substrate could consist of $N$ families $\Psi_i:\Omega\to\mathbb C^{m_i}$, with densities $\rho_i=\Psi_i^\dagger\Psi_i$. Scalar fields have $m_i=1$. At least one family carries an internal state decoded into a real genome $\theta\in\mathbb R^K$.

An admissible general Hamiltonian is

$$
E[\Psi]=\int_\Omega\left[\sum_{i=1}^{N}\left(\frac{d_i}{2}\|\nabla\Psi_i\|^2+U_i(\rho_i)\right)+\mathcal W(\boldsymbol\rho,\theta(\Psi))\right]dx,
\qquad d_i>0.
$$

Here $f_i(\rho)=U_i'(\rho)$ is the baseline NLS potential, and $\mathcal W$ is a real, local interaction energy density. Evolve by

$$i\partial_t\Psi_i=\frac{\delta E}{\delta\overline{\Psi_i}}.$$

We use the usual complex variational convention, treating a field and its complex conjugate as independent variables during differentiation. The energy integral is a definition of the Hamiltonian and a diagnostic; its functional derivatives in this model are local differential/algebraic expressions, not integral operators in the evolution.

### 2.2 Recommended three-family model

Choose $N=3$:

| Family | Wavefunction | Density | Role |
|---|---|---|---|
| 1 | $\psi_1\in\mathbb C$ | $\rho_1=|\psi_1|^2$ | Condensation, finite-density droplets |
| 2 | $Z=(Z_0,\ldots,Z_K)^T\in\mathbb C^{K+1}$ | $\rho_2=n=Z^\dagger Z$ | Defocusing information-bearing fluid |
| 3 | $\psi_3\in\mathbb C$ | $\rho_3=|\psi_3|^2$ | Saturable focusing, localization |

The actual state is $\Psi=(\psi_1,Z_0,\ldots,Z_K,\psi_3)^T\in\mathbb C^{K+3}$. For $K=6$, this is **9 complex fields (18 real fields) per spatial point**. The spinor entries all have the same baseline dispersion $d_2$ and self-interaction. No independent $\theta$ array is evolved.

## 3. Baseline physical nonlinearities

With genetic interactions switched off, use the following independent family equations:

$$
\begin{aligned}
 i\partial_t\psi_1&=-\frac{d_1}{2}\Delta\psi_1+f_1(\rho_1)\psi_1,\\
 i\partial_t Z&=-\frac{d_2}{2}\Delta Z+f_2(n)Z,\\
 i\partial_t\psi_3&=-\frac{d_3}{2}\Delta\psi_3+f_3(\rho_3)\psi_3,
\end{aligned}
$$

where

$$
\boxed{\begin{aligned}
f_1(\rho)&=-a_1\rho+b_1\rho^2,\\
f_2(n)&=a_2 n,\\
f_3(\rho)&=-a_3\frac{\rho}{s_3+\rho}.
\end{aligned}}
$$

All $a_1,b_1,a_2,a_3,s_3$ are positive. Their corresponding energies (zero at zero density) are

$$
\begin{aligned}
U_1(\rho)&=-\frac{a_1}{2}\rho^2+\frac{b_1}{3}\rho^3,\\
U_2(n)&=\frac{a_2}{2}n^2,\\
U_3(\rho)&=-a_3\left[\rho-s_3\log(1+\rho/s_3)\right].
\end{aligned}
$$

Family 1 has a negative low-density pressure and positive high-density repulsion. Its bulk zero-pressure density is $\rho_*=3a_1/(4b_1)$ (neglecting interfaces). Family 3 has bounded attractive potential $-a_3\le f_3\le0$; this gives a different localization mechanism from cubic–quintic condensation. Family 2 supports pressure, waves and internal-state dynamics. Bare cubic focusing in 2D is intentionally avoided because of collapse risk.

### Why choose a defocusing baseline for the information-bearing fluid?

It is important that the information-bearing material does not automatically form self-bound droplets merely because it carries a genome. Its baseline is deliberately simple:

$$p_2(n)=nU_2'(n)-U_2(n)=\frac{a_2}{2}n^2.$$

This common pressure penalizes concentration of the total material but is indifferent to its composition at fixed $n$. An isolated spinor has no intrinsic attractive self-interaction. If it becomes bound in a composite structure, the binding can be traced to the other fluids and the genetically mediated couplings. This makes the scientific hypothesis testable. A linear baseline ($a_2=0$) or stronger defocusing pressure ($f_2(n)=a_2 n^2$) are useful controlled variants; an intrinsically focusing spinor is not the first choice.

## 4. Genome as an internal quantum observable

### 4.1 General construction

For $n=Z^\dagger Z>0$, write $Z=\sqrt n\,z$, where $z^\dagger z=1$. The physical state $z$ is defined up to overall phase for the purposes of decoding information (the phase still matters for currents).

Choose fixed Hermitian matrices $H_k\in\mathbb C^{(K+1)\times(K+1)}$ with $\|H_k\|_{\mathrm{op}}\le1$, and decode

$$\boxed{\theta_k(Z)=\frac{Z^\dagger H_k Z}{n},\qquad k=1,\ldots,K.}$$

The coordinates are real and bounded, $|\theta_k|\le1$. They are invariant under $Z\mapsto cZ$ for any nonzero complex scalar $c$. A change in the amount of material or overall phase therefore does not automatically change the NN weights. The attainable set of genomes depends on the chosen matrices and need not be the full hypercube.

The exact decoder has no value at the vacuum $Z=0$. Since no information-bearing material is present, this is physically acceptable. The coupling energy will vanish there. See §7.3 for a safe evolution formula and an optional smooth regularization.

### 4.2 Variant A — the selected phase-and-amplitude decoder

Let $e_j$ be the standard basis vectors and take

$$H_k=e_0e_k^T+e_ke_0^T.$$

These are real symmetric, Hermitian, norm-one matrices. They couple a shared reference component $Z_0$ to component $Z_k$. The explicit decoder is

$$\boxed{\theta_k=\frac{2\operatorname{Re}(\overline{Z_0}Z_k)}{\sum_{j=0}^K|Z_j|^2}.}$$

This uses relative phases **and** amplitudes. The genome is not the vector of raw complex components and not their absolute densities. There is a continuum of attainable genomes, with no list of initially assigned families.

In this particular decoder,

$$\|\theta\|_2^2\le\frac{4|Z_0|^2(n-|Z_0|^2)}{n^2}\le1.$$

The entire closed real unit ball is attainable: for a target $\theta$ of length $u\le1$, choose $p_0=(1+\sqrt{1-u^2})/2$, set $z_0=\sqrt{p_0}$ and $z_k=\theta_k/(2\sqrt{p_0})$. Then $\|z\|=1$ and the decoder returns $\theta$. This also provides a way to initialize arbitrary smooth genome textures. The decoder is many-to-one: hidden internal phase degrees of freedom can influence subsequent genome evolution even when the decoded genomes agree.

**Variant B (comparison only):** use $H_k=e_ke_k^T-e_0e_0^T$ to obtain $\theta_k=(|Z_k|^2-|Z_0|^2)/n$. This encodes relative densities only. The local nonlinear matrix is diagonal and cannot directly change the density proportions; redistribution by dispersion can still do so. The main implementation should use Variant A, not B.

## 5. Genotype-dependent physical interactions

### 5.1 Bounded density inputs and saturation

Define fixed positive reference densities $r_i$ and

$$q_i=\frac{\rho_i}{r_i+\rho_i},\qquad q_i'=\frac{dq_i}{d\rho_i}=\frac{r_i}{(r_i+\rho_i)^2},\qquad 0\le q_i<1.$$

A neural network $G_\theta(\boldsymbol q)=(G_{12},G_{13},G_{23})$ returns three bounded real coupling coefficients. Use tanh output activations and bounded genome coordinates. The coefficients are not independently evolved fields.

Define

$$\boxed{\begin{aligned}
F(\boldsymbol q,\theta)&=q_1G_{12}+q_3G_{23}+q_1q_3G_{13},\\
\mathcal W(\boldsymbol\rho,\theta)&=\lambda q_2 F(\boldsymbol q,\theta),\quad \lambda\ge0.
\end{aligned}}$$

Equivalently, the energy is the sum of $\lambda q_1q_2G_{12}$, $\lambda q_2q_3G_{23}$, and $\lambda q_1q_2q_3G_{13}$. The 1–3 coupling is mediated by the presence of the information-bearing fluid. The $q_2$ factor simultaneously provides a measure of available genome material and a natural saturation of its influence. No additional genomic concentration field or saturation function is needed.

The energy vanishes when only one family is present. However, the potential for an infinitesimal test component of another family can remain nonzero, as expected for cross interactions. A positive or negative $G_{ij}$ is the sign of a contribution to interaction energy, not automatically the sign of every force or linearized coupling; derivatives of the network and saturation factors matter.

Since $|G_{ij}|\le1$, we have $|F|\le3$, and

$$|\mathcal W|\le3\lambda q_2\le3\lambda,\qquad |\mathcal W|\le (3\lambda/r_2)n.$$

Bounded inputs, finite fixed weight scales, bounded genetic coordinates and smooth tanh activations also bound the relevant derivatives. Merely using a bounded output activation without controlling its weights would not ensure bounded forces.

### 5.2 Why an interaction energy rather than NN output potentials?

Defining the NN at the energy level imposes reciprocal cross-response and gives an autonomous Hamiltonian system. In particular, holding $\theta$ fixed, mixed second derivatives of $\mathcal W$ in the densities agree. The spinor additionally experiences the derivative of the same energy with respect to its internal state. The genotype is thus affected by the phenotype without a separately invented genomic self-interaction or growth rule.

## 6. Explicit neural architectures

### 6.1 Architecture A6 — primary implementation (six genes)

Use the ordered gene vector

$$\theta=(A_{12},B_{12},A_{13},B_{13},A_{23},B_{23})^T.$$

Each pair has a baseline coefficient and a conditional coefficient modulated by the third family:

$$\boxed{\begin{aligned}
u&=G_{12}=\tanh\big[\kappa(A_{12}+B_{12}(q_3-c))\big],\\
w&=G_{13}=\tanh\big[\kappa(A_{13}+B_{13}(q_2-c))\big],\\
v&=G_{23}=\tanh\big[\kappa(A_{23}+B_{23}(q_1-c))\big].
\end{aligned}}$$

The fixed constants are $c=0.5$ and gain $\kappa=2$ initially. The gain is a new fixed design parameter, introduced to compensate for the unit-ball decoder, in which typical coordinates are smaller than one. Setting $\kappa=1$ recovers the earlier architecture exactly. The $A$ genes are biases controlling the baseline interaction; the $B$ genes regulate its density dependence. This is a deliberately specialized small network with no shared hidden layer, not a fully connected NN.

The alternative $G_{ij}=A_{ij}\tanh[B_{ij}(q_k-c)]$ was considered earlier but is less convenient: it forces zero coupling at the threshold and introduces sign redundancy between the two genes. Do not use that form as the default.

### 6.2 Architecture H9 — fixed hidden features, nine genes

A small hidden layer can be added without evolving every parameter. For example, take two fixed nonlinear features

$$
 h_1=\tanh(2(q_1-q_3)),\qquad
 h_2=\tanh(2(q_2-0.5)).
$$

For $p\in\{12,13,23\}$, use

$$G_p=\tanh\big[\kappa_o(\theta_{p,0}+\theta_{p,1}h_1+\theta_{p,2}h_2)\big].$$

Use $\kappa_o=2$ initially. There are nine genes in pair order $12,13,23$, with bias, first hidden weight, second hidden weight for each pair. The spinor has ten entries, and the complete system has 12 complex fields. The fixed hidden features are illustrative design choices, not learned features. Their weights can be changed as fixed physical hyperparameters between runs.

For implementation, $\partial G_p/\partial\theta_{p,j}=\kappa_o(1-G_p^2)(1,h_1,h_2)_j$, and $\partial G_p/\partial q_i=\kappa_o(1-G_p^2)\sum_{a=1}^2\theta_{p,a}\partial_i h_a$. Use ordinary tanh derivatives for the hidden features; all other formulas remain unchanged.

### 6.3 Architecture H24 — fully evolvable hidden layer, 24 genes

For $N=3$, hidden width $H=3$, and three pairwise outputs, define

$$
 h_j=\tanh\left[\kappa_h\left(b_j+\sum_{i=1}^3 W_{ji}(q_i-c)\right)\right],\qquad
 G_p=\tanh\left[\kappa_o\left(e_p+\sum_{j=1}^3 V_{pj}h_j\right)\right].
$$

There are $9+3+9+3=24$ genes: $W$ (row-major), $b$, $V$ (rows ordered $12,13,23$), and $e$. Each scalar is a coordinate of the decoded genome. The initial fixed gains can be $\kappa_h=\kappa_o=3$. They are subject to sensitivity testing; more genes reduce typical coordinate size on the unit ball. The corresponding system has 25 spinor entries plus two scalar fields, or 27 complex fields.

For an arbitrary fully connected width $H$, $N$ inputs, and $P=N(N-1)/2$ outputs, the gene count is $K=(N+1)H+(H+1)P$. All gains and architecture choices are fixed during a run. Do not perform gradient descent or NN training: the genes are generated by the NLS dynamics.

For H24, define $D_p=\kappa_o(1-G_p^2)$ and $T_j=\kappa_h(1-h_j^2)$. Then

$$
\begin{aligned}
\partial_{e_s}G_p&=\delta_{ps}D_p,&\partial_{V_{sj}}G_p&=\delta_{ps}D_ph_j,\\
\partial_{b_j}G_p&=D_p V_{pj}T_j,&\partial_{W_{ji}}G_p&=D_pV_{pj}T_j(q_i-c),\\
\partial_{q_i}G_p&=D_p\sum_j V_{pj}T_jW_{ji}.
\end{aligned}
$$

For any architecture, if $a_p=(q_1,q_1q_3,q_3)_p$ in pair order $12,13,23$, compute $F=\sum_p a_pG_p$, $F_{\theta_k}=\sum_p a_p\partial_{\theta_k}G_p$ and $F_{q_i}=\sum_p[(\partial_{q_i}a_p)G_p+a_p\partial_{q_i}G_p]$. These formulas include both the explicit density factors and the network's input dependence.

**Implementation priority:** build A6 first. H9 and H24 are optional architecture presets with the same Hamiltonian and solver. The rest of the document gives fully explicit A6 formulas.

## 7. The final PDE system

### 7.1 General Hamiltonian derivatives

The energy for the three-family model is

$$\boxed{E=\int_\Omega\left[\frac{d_1}{2}|\nabla\psi_1|^2+\frac{d_2}{2}\|\nabla Z\|^2+\frac{d_3}{2}|\nabla\psi_3|^2+U_1(\rho_1)+U_2(n)+U_3(\rho_3)+\lambda q_2F(\boldsymbol q,\theta(Z))\right]dx.}$$

The genome is a function of $Z$; it must not be held fixed in the *total* derivative with respect to $\overline Z$. At $n>0$,

$$\frac{\partial\theta_k}{\partial\overline Z}=\frac{(H_k-\theta_k I_{K+1})Z}{n}.$$

Thus

$$\begin{aligned}
i\partial_t\psi_1&=-\tfrac{d_1}{2}\Delta\psi_1+\big[f_1(\rho_1)+\partial_{\rho_1}\mathcal W\big]\psi_1,\\
i\partial_t\psi_3&=-\tfrac{d_3}{2}\Delta\psi_3+\big[f_3(\rho_3)+\partial_{\rho_3}\mathcal W\big]\psi_3,\\
i\partial_t Z&=-\tfrac{d_2}{2}\Delta Z+\big[a_2n+\partial_n\mathcal W\big]Z+\frac1n\sum_k\partial_{\theta_k}\mathcal W\,(H_k-\theta_k I_{K+1})Z.
\end{aligned}$$

In the partial derivatives $\partial_n\mathcal W$ and $\partial_{\rho_i}\mathcal W$, the other densities and genome are held fixed. The last term supplies the missing internal-state backreaction.

### 7.2 Explicit A6 derivatives and potentials

Define

$$D_u=\kappa(1-u^2),\quad D_w=\kappa(1-w^2),\quad D_v=\kappa(1-v^2).$$

Then $F=q_1u+q_3v+q_1q_3w$ and its partial derivatives at fixed genome are

$$\boxed{\begin{aligned}
F_{q_1}&=u+q_3D_v B_{23}+q_3w,\\
F_{q_2}&=q_1q_3D_w B_{13},\\
F_{q_3}&=v+q_1D_u B_{12}+q_1w.
\end{aligned}}$$

The six genome derivatives at fixed densities, in gene order, are

$$\boxed{\boldsymbol F_\theta=\left(\begin{array}{c}
q_1D_u\\
q_1D_u(q_3-c)\\
q_1q_3D_w\\
q_1q_3D_w(q_2-c)\\
q_3D_v\\
q_3D_v(q_1-c)
\end{array}\right).}$$

Define the following real scalar potentials and internal coefficients:

$$\boxed{\begin{aligned}
V_1&=-a_1\rho_1+b_1\rho_1^2+\lambda q_2 q_1'F_{q_1},\\
V_3&=-a_3\frac{\rho_3}{s_3+\rho_3}+\lambda q_2 q_3'F_{q_3},\\
b_k^{\mathrm{int}}&=\frac{\lambda}{r_2+n}F_{\theta_k},\quad k=1,\ldots,K,\\
\alpha&=a_2n+\lambda q_2'(F+q_2 F_{q_2})-\sum_{k=1}^K b_k^{\mathrm{int}}\theta_k.
\end{aligned}}$$

The superscript on $b_k^{\mathrm{int}}$ distinguishes it from the physical quintic coefficient $b_1$ and optional NN biases. It uses $q_2/n=1/(r_2+n)$, eliminating an unnecessary singular division.

**Complete explicit PDE, with no external genome evolution equation:**

$$\boxed{\begin{aligned}
i\partial_t\psi_1&=-\frac{d_1}{2}\Delta\psi_1+V_1\psi_1,\\
i\partial_t Z_0&=-\frac{d_2}{2}\Delta Z_0+\alpha Z_0+\sum_{k=1}^K b_k^{\mathrm{int}}Z_k,\\
i\partial_t Z_k&=-\frac{d_2}{2}\Delta Z_k+\alpha Z_k+b_k^{\mathrm{int}} Z_0,\quad k=1,\ldots,K,\\
i\partial_t\psi_3&=-\frac{d_3}{2}\Delta\psi_3+V_3\psi_3.
\end{aligned}}$$

All nonlinear terms are evaluated pointwise from the current wavefunctions. The only differential operator is the spatial Laplacian. This is the model to implement.

The spinor matrix is $\alpha I+S$ with

$$S=\begin{pmatrix}0&\boldsymbol b^T\\\boldsymbol b&0_{K\times K}\end{pmatrix},\qquad \boldsymbol b=(b_1^{\mathrm{int}},\ldots,b_K^{\mathrm{int}})^T.$$

It is Hermitian and has a particularly simple star structure. The scalar term $-\sum b_k^{\mathrm{int}}\theta_k$ in $\alpha$ is essential: it comes from differentiating the normalization of the decoder. Likewise, the $q_2F_{q_2}$ contribution comes from the explicit density dependence of the NN. Omitting either changes the model.

### 7.3 Vacuum convention and optional regularization

For the exact model use $\theta=0$ at $n=0$, and otherwise compute the normalized decoder. All products involving $Z$ vanish at exact vacuum. In particular the internal nonlinear vector is $O(\|Z\|)$ there. The interaction energy has a first derivative at zero, but higher differentiability of the exact direction-dependent nonlinearity is not automatic. Do not claim that the matrix itself has a unique continuous limit independent of approach direction.

For float32, compute ratios using the normalized spinor where feasible. If $n$ falls below a tiny numerical cutoff (e.g. $10^{-20}$ in nondimensional units), one may set $\theta=0$ for evaluation only and track how often this happens. Do not reset $Z$ or artificially add mass. This cutoff is an approximation to the exact model.

If a smooth vacuum model is preferable, consistently redefine $\theta_k^\epsilon=Z^\dagger H_kZ/(n+\epsilon)$, with e.g. $\epsilon=10^{-8}$ relative to typical densities of order one. In that case keep the same energy but use

$$b_k^{\mathrm{int},\epsilon}=\frac{\lambda q_2}{n+\epsilon}F_{\theta_k},\qquad \alpha^\epsilon=a_2n+\lambda q_2'(F+q_2F_{q_2})-\sum_k b_k^{\mathrm{int},\epsilon}\theta_k^\epsilon.$$

Use this regularized decoder and coefficient consistently everywhere, including energy diagnostics. This is a distinct Hamiltonian variant, not simply a division guard. It sacrifices exact density-scale invariance near vacuum. Default to the exact model with numerical cutoff; provide the smooth variant only as a clearly labeled option.

## 8. Genome dynamics, transport, invariants and limitations

### 8.1 There is no separate mutation or transport equation

For the spinor the current is

$$j_2=d_2\operatorname{Im}(Z^\dagger\nabla Z),\qquad \partial_t n+\nabla\cdot j_2=0.$$

The internal state travels and changes through the same wave equation. In general it is not a passive scalar carried by $j_2/n$. Components can have different phase gradients, and overlap of two spinors gives coherent superposition, not independent preservation of their genomes. For a spatially uniform local update, the change in genome is

$$\partial_t\theta_k=i\sum_{\ell=1}^K b_\ell^{\mathrm{int}}z^\dagger[H_\ell,H_k]z,$$

where $[A,B]=AB-BA$ and dispersion has been omitted in this identity. The noncommuting matrices provide genuine phase-sensitive internal evolution. Dispersion adds additional internal currents. This deterministic variation is not automatically a stochastic or heritable mutation mechanism; call it genomic variation until heredity is demonstrated.

### 8.2 Natural energetic cost of incoherence

For $Z=\sqrt n\,z$,

$$\|\nabla Z\|^2=|\nabla\sqrt n|^2+n\|\nabla z\|^2.$$

Consequently, sharp internal-state gradients in dense regions cost kinetic energy. The second term includes both overall phase gradients and gradients of internal orientation. It offers an intrinsic reason for coherent spatial regions to be energetically cheaper, but Hamiltonian dynamics is not gradient descent and does not guarantee their formation or protection from turbulence. Large $d_2$ can also disperse the information-bearing material, so varying $d_2$ is a meaningful experiment.

The underlying interaction and kinetic energies bound certain types of collapse. For example $U_1(\rho)\ge-3a_1^2\rho/(16b_1)$, $U_3(\rho)\ge-a_3\rho$, $U_2\ge0$, and $\mathcal W\ge-3\lambda n/r_2$. With conserved masses, the energy therefore gives a formal bound on total kinetic energy. This is not a proof of global regularity, absence of a cascade to small scales, or a fixed organism size. For a scalar NLS uniform background the standard linear dispersion relation $\omega^2=(dk^2/2)(dk^2/2+2\rho f'(\rho))$ illustrates finite-band modulational instability and high-$k$ stabilization; the coupled spinor problem has a more complicated spectrum. In the numerical model, verify scale selection by resolution refinement rather than adding unreported smoothing.

### 8.3 Conservation laws of the core model

For a sufficiently regular solution, with fixed physical parameters and periodic boundaries, the real autonomous Hamiltonian implies conservation of $E$. There are independent global phase symmetries of $\psi_1$, $Z$ and $\psi_3$, so the three masses are separately conserved:

$$M_1=\int\rho_1dx,\quad M_2=\int n dx,\quad M_3=\int\rho_3dx.$$

The local Hermitian spinor matrix preserves $n$ under the purely nonlinear local evolution, but individual $|Z_k|^2$ need not be conserved. There is no generic conservation of the population of a particular decoded genome. Translation symmetry also gives total momentum conservation $\int\operatorname{Im}(\overline\psi_1\nabla\psi_1+Z^\dagger\nabla Z+\overline\psi_3\nabla\psi_3)dx$ in the continuum. These are valuable numerical diagnostics. A split-step method preserves the three discrete masses up to roundoff but generally does not preserve the energy exactly.

### 8.4 What would count as evolution?

The core system conserves the total amount of information-bearing material. It can redistribute that material, alter its internal state, and possibly form and fragment structures. It does not contain a mechanism proven to create copies of an existing genome or increase total genomic mass. A genome may change rapidly even in a homogeneous spinor due to the local Hermitian dynamics. Further, different overlapping coherent packets do not retain separately readable identities: a finite spinor is not an arbitrary multimodal genome distribution.

There is therefore a real distinction between (a) interesting patterns; (b) physical self-maintenance; (c) persistent heritable internal information; and (d) differential reproduction or propagation. The intended research is to find out which levels this model reaches. Do not claim open-ended Darwinian evolution merely because visual textures form. A closed finite system may instead equilibrate, develop wave turbulence, or exhibit recurring dynamics.

## 9. Concrete initial simulation configuration

The following nondimensional parameters are proposed exploratory defaults, not fitted or validated values. They are intentionally of order one so that time and length scales are accessible on a modest grid.

| Parameter | Default | Meaning |
|---|---:|---|
| $K$ | 6 | A6 genes; spinor length $K+1$ |
| $L$ | 64 | Side length of periodic box |
| $N_x=N_y$ | 256 | FFT grid; 128 for performance tests, 512 for convergence |
| $\Delta t$ | 0.01 | Initial time step; compare 0.005 and 0.0025 |
| $d_1,d_2,d_3$ | 1.0, 0.8, 0.8 | Family dispersion coefficients |
| $a_1,b_1$ | 2.0, 1.5 | Cubic attraction and quintic repulsion; $\rho_*=1$ |
| $a_2$ | 0.7 | Total-density defocusing pressure of spinor |
| $a_3,s_3$ | 1.0, 1.0 | Saturable focusing strength and density scale |
| $r_1,r_2,r_3$ | 1.0, 1.0, 1.0 | Reference densities for NN inputs |
| $\lambda$ | 2.0 | Genomic interaction energy strength; compare 0, 0.5, 1, 2, 4 |
| $c$ | 0.5 | Center of conditional density input |
| $\kappa$ | 2.0 | A6 NN gain; compare 1 and 4 |
| $\epsilon$ | disabled | Optional smooth vacuum decoder parameter |
| seed | 42 | Reproducible initial texture seed |

Grid spacing is $\Delta x=L/N_x$. At the default settings $\Delta x=0.25$. FFT integration handles the kinetic step exactly on the discrete Fourier grid, so no explicit Laplacian CFL limit is imposed by that step. Time resolution of the nonlinear and splitting dynamics still matters; do not assume the proposed time step is sufficient without convergence checks.

### 9.1 Initialization: continuous variation, not genome families

Use reproducible smooth periodic random fields generated from a small band of Fourier modes with random phases. This is initialization only, not a convolution in the evolution. An explicit construction for each real texture is

$$R(x)=\sum_{m=1}^{J}c_m\cos(2\pi\,\boldsymbol\ell_m\cdot x/L+\varphi_m),\qquad \boldsymbol\ell_m\in\mathbb Z^2,\quad 1\le\|\boldsymbol\ell_m\|_\infty\le4,$$

with seeded random phases, $J=12$ (for example), positive $c_m$ summing to one, and independently sampled textures where indicated. This ensures $|R|\le1$. Use an actual seeded PRNG and record the seed.

1. Set $\rho_i(x,0)=\overline\rho_i[1+0.08R_i(x)]$ with $\overline\rho=(0.45,0.55,0.45)$. These positive background densities make the initial genetic field well-defined everywhere; they are not required equilibrium values.
2. Set independent smooth common phases $S_i(x)=0.3R_i^{\mathrm{phase}}(x)$ and $\psi_i(x,0)=\sqrt{\rho_i(x,0)}e^{iS_i(x)}$ for $i=1,3$.
3. Draw six independent smooth real textures $u_k(x)=R_k^{\mathrm{genome}}(x)$. Define a continuous target genome $\theta(x,0)=0.8u(x)/\sqrt{1+\|u(x)\|^2}$, so it remains strictly within the unit ball. Encode it into the real unit spinor via the inverse construction in §4.2, then multiply by $\sqrt{n(x,0)}e^{iS_2(x)}$.
4. Optionally add weak independent relative phases $e^{i\eta_k(x)}$ to the nonreference spinor entries, with $\eta_k=0.15R_k^{\mathrm{relative}}$. This preserves density but changes the decoded initial target genome by factors $\cos\eta_k$. Default: enable this small perturbation and compute the actual decoded initial genome for display and diagnostics. Disable for exact target-genome initialization.

This produces a continuum of local internal states without a predetermined collection of genome families. Avoid initializing every spinor coordinate as independently sampled white noise on the simulation grid: it injects ultraviolet energy and confounds the small-scale problem.

Other useful initial presets: exactly uniform plane wave (unit test), single localized spinor packet in a substrate background (confinement test), and two packets of different smooth internal orientations (collision/heredity test). These are experiments, not embedded species definitions. For all presets use periodic smooth profiles and record masses and energy.

## 10. Numerical method for WebGL2

### 10.1 Fourier split-step integration

Split the evolution into the kinetic operator $T_i=-d_i\Delta/2$ and the pointwise nonlinear operator $\mathcal N(\Psi)$ defined by §7.2. Use a Strang-style symmetric ordering of the kinetic and nonlinear substeps:

$$\Psi^{m+1}\approx\Phi_T^{h/2}\circ\widetilde\Phi_{\mathcal N}^{h}\circ\Phi_T^{h/2}(\Psi^m),\qquad h=\Delta t.$$

For the kinetic substep of duration $\tau$, each scalar complex component is updated by

$$\widehat\psi(\boldsymbol k)\mapsto e^{-i d_i|\boldsymbol k|^2\tau/2}\widehat\psi(\boldsymbol k).$$

Use the same $d_2$ for all spinor entries. On the periodic square, $k_x=2\pi m_x/L$, $k_y=2\pi m_y/L$, where for an even grid the integer FFT indices are $0,1,\ldots,N_x/2-1,-N_x/2,\ldots,-1$ (and analogously for $y$). A half-step has exponent $-i d_i|\boldsymbol k|^2h/4$. Use the forward transform convention $e^{-ikx}$, inverse $e^{+ikx}$ and one consistent inverse normalization.

The kinetic step requires no finite-difference Laplacian and no implicit spatial solve. Fourier transforms are global numerical operations used to solve a **local** PDE; they are not nonlocal physics in the model. Consecutive kinetic half-steps may be combined when no intermediate physical-space state is needed.

### 10.2 Why an ordinary scalar NLS nonlinear step is insufficient

In a scalar NLS with a real density-only potential, density is constant under the local nonlinear flow, so one can simply multiply by a fixed phase. Here all three family densities $\rho_1,n,\rho_3$ are still constant during the exact local flow, but the genome $\theta(Z)$ changes through internal rotations. Thus the spinor matrix, and even the scalar potentials $V_1,V_3$, generally change during the nonlinear step. Freezing the matrix at the beginning for the whole step is only first-order accurate for that local evolution.

Use the following second-order predictor scheme, which needs only two evaluations of the local coefficients per step, and preserves each family's local density in exact arithmetic.

### 10.3 Exact exponential of the frozen star matrix

Given real frozen coefficients $(V_1,V_3,\alpha,\boldsymbol b)$, define $r=\|\boldsymbol b\|_2$ and split $Z=(Z_0,Y)^T$ with $Y=(Z_1,\ldots,Z_K)^T$. For a duration $\tau$ define $s=\boldsymbol b^T Y$ (a complex scalar; no conjugation is needed since $\boldsymbol b$ is real). Because $S^3=r^2 S$,

$$e^{-i\tau S}=I-i\frac{\sin(r\tau)}{r}S+\frac{\cos(r\tau)-1}{r^2}S^2.$$

The update is explicitly

$$\boxed{\begin{aligned}
 Z_0^{\mathrm{out}}&=e^{-i\alpha\tau}\left[\cos(r\tau)Z_0-i\frac{\sin(r\tau)}{r}s\right],\\
 Y^{\mathrm{out}}&=e^{-i\alpha\tau}\left[Y+\frac{\cos(r\tau)-1}{r^2}\boldsymbol b\,s-i\frac{\sin(r\tau)}{r}\boldsymbol b Z_0\right].
\end{aligned}}$$

Both formulas must use the original input $Z_0,Y$, not partly updated entries. The scalar fields update by

$$\psi_1^{\mathrm{out}}=e^{-iV_1\tau}\psi_1,\qquad \psi_3^{\mathrm{out}}=e^{-iV_3\tau}\psi_3.$$

The expression is unitary for frozen coefficients and costs $O(K)$ per point. No general matrix eigensolver or exponential is needed. Handle $r\to0$ stably using

$$\frac{\sin(r\tau)}{r}=\tau\,\mathrm{sinc}(r\tau),\qquad
\frac{\cos(r\tau)-1}{r^2}=-\frac{\tau^2}{2}\,\mathrm{sinc}^2(r\tau/2),$$

where $\mathrm{sinc}(x)=\sin(x)/x$ with value 1 at zero. For small $|x|$, use $1-x^2/6+x^4/120$ (e.g. below $10^{-3}$). At $r=0$ the star part is simply the identity. This also avoids float32 cancellation in $\cos(x)-1$.

### 10.4 Second-order local nonlinear step

Let `coeff(U)` compute the current densities, decoded genome, NN outputs and derivatives, and the potentials from §7.2. Let `frozenAdvance(U, C, tau)` implement §10.3 with coefficients `C`.

```text
function nonlinearStep(U, h):
    C0   = coeff(U)
    Uhalf = frozenAdvance(U, C0, h/2)
    Cmid = coeff(Uhalf)
    return frozenAdvance(U, Cmid, h)

function step(U, h):
    U = kineticStep(U, h/2)
    U = nonlinearStep(U, h)
    U = kineticStep(U, h/2)
    return U
```

The final nonlinear advance starts from `U`, **not** from `Uhalf`. The midpoint prediction approximates the true midpoint to order $h^2$, making the full frozen midpoint update a second-order local integrator for sufficiently smooth solutions. For a state-dependent generator, this follows by expanding the exact local solution to second order: the coefficient derivative appears with weight $h^2/2$, and the midpoint evaluation supplies exactly that term. The scheme is not exactly time-reversible because the local midpoint is explicit, despite the symmetric kinetic-step ordering. Do not claim exact symplecticity or energy conservation. Its important properties here are simplicity, second-order consistency, and preservation of family densities during the local substep.

If implementing an alternative numerical method, validate it independently. A higher-cost implicit midpoint scheme may be of interest later, especially for long-time Hamiltonian accuracy. Do not begin with a forward Euler update of complex amplitudes: it breaks the norm even for a constant Hermitian matrix.

### 10.5 GPU storage and passes

Use WebGL2 with `EXT_color_buffer_float`, explicitly check extension availability and framebuffer completeness. A GPU without the required float render-target support should report a clear unsupported-device message rather than silently use low-precision normalized color textures. Use `highp` float/int in GLSL ES 3.00, `texelFetch` for exact texel access, no blending, nearest-neighbor filtering for numerical textures, and no mipmaps. Use float32 state buffers; use display textures separately.

For A6 there are 9 complex fields. A simple layout packs two complex fields per `RGBA32F` texture (`RG = complex A`, `BA = complex B`):

| Texture | RG | BA |
|---|---|---|
| 0 | $\psi_1$ | $Z_0$ |
| 1 | $Z_1$ | $Z_2$ |
| 2 | $Z_3$ | $Z_4$ |
| 3 | $Z_5$ | $Z_6$ |
| 4 | $\psi_3$ | unused, keep zero |

Use separate textures for input and output (ping-pong). The nonlinear predictor must remain available alongside the original state until the corrector has finished. Avoid feedback loops where an attached render target is sampled in the same draw. The layout is a suggestion, not a physical distinction between channels.

- **FFT:** use radix-2 GPU FFT passes in both dimensions, e.g. Stockham autosort or a correctly permuted Cooley–Tukey implementation. Each pass may transform both complex pairs of a packed texture. For mixed-family textures, multiply each pair by its own kinetic phase factor. Check normalization and signed wave-number indexing explicitly.
- **Nonlinearity:** each fragment computes all required local wavefunction values from the same spatial texel. The predictor uses the original state, and the corrector reads both the original state and predictor state. Output to a distinct texture set. The nine complex fields fit into five RGBA textures, which can exceed some devices' simultaneous color-attachment/draw-buffer capacity. Query `MAX_DRAW_BUFFERS`, `MAX_COLOR_ATTACHMENTS` and texture-unit limits; batch outputs if necessary, never assume that five simultaneous render targets are available. Coefficient or state calculations may be repeated across output batches for simplicity.
- **Efficiency:** keep simulation on the GPU; use reduction shaders for diagnostic sums and read back only small buffers at a modest rate. Batch a configurable number of simulation steps per animation frame independently of simulated time. Separate the physics grid resolution from the canvas display resolution.
- **Architecture expansion:** A6 is the first implementation. H9/H24 may require more texture batches and shader specialization; do not make H24 a requirement for the initial working simulator. Use compile-time sizes for predictable GLSL loops.

### 10.6 Numerical fidelity policy

Do not clamp densities, renormalize every frame, add dissipative filters, or spatially smooth genomes as a default stabilization strategy. Those procedures can hide failure modes and change the physical model. Aliasing is possible because nonlinear products are evaluated on a grid; monitor high-wave-number energy and compare finer grids. Optional spectral filtering or dealiasing can be tested, but label it clearly, document the cutoff, report its effect on mass/energy, and disable it by default. Simple 2/3-rule truncation does not exactly de-alias arbitrary tanh and rational nonlinearities.

Parameter changes during a run make the Hamiltonian explicitly time dependent. Prefer a reset with a saved seed for scientific comparisons. If live parameter sliders are provided, mark the change in diagnostics and do not interpret the resulting energy change as numerical drift.

## 11. Verification, diagnostics and visual design

### 11.1 Minimum mathematical unit tests (before visual experimentation)

1. **Decoder:** compare random normalized spinors to the analytic formula. Check invariance under multiplication by arbitrary nonzero complex scalars and $\|\theta\|_2\le1$; test the inverse encoder. For the regularized variant, test its known density dependence instead.
2. **Hamiltonian derivatives:** implement a small CPU double-precision reference for the local energy. At random nonzero densities compare the real directional derivative of the energy against $2\operatorname{Re}(\overline{\delta\psi_1}V_1\psi_1+\delta Z^\dagger(\alpha I+S)Z+\overline{\delta\psi_3}V_3\psi_3)$. Use central finite differences over several step sizes. This catches omitted chain-rule contributions and sign errors. Also compare the analytic $F_q,F_\theta$ to finite differences with the relevant independent variables held fixed.
3. **Frozen update:** test against a CPU matrix exponential or exact reference for random real coefficients, including $r=0$. Verify all family densities remain constant. Test that the second-order predictor uses the original input for its final update.
4. **FFT:** check forward/inverse round trip, impulse, constant field and a single Fourier mode. With all nonlinearities disabled, a mode must evolve with exactly the specified kinetic phase.
5. **Decoupled limit:** set $\lambda=0$; each family must follow its baseline NLS and a constant spinor orientation with common spatial wavefunction must remain constant. For uniform initial fields, compare to analytic scalar phase evolution and a high-accuracy CPU integration of the local spinor ODE.
6. **Vacuum:** with $Z=0$, the information-bearing fluid must stay zero in the core model, the genetic energy and substrate genetic contributions must vanish, and no NaNs may appear. Test near-vacuum states as well as exact zeros.
7. **Convergence:** at fixed grid, compare $h,h/2,h/4$ over a short fixed time using a common initial field. Expect approximately second-order temporal convergence before float32 or spatial error dominates. At fixed physical domain and sufficiently small $h$, compare 128, 256 and 512 grids using the same continuous initial fields. Avoid demanding trajectory agreement indefinitely in a chaotic regime; compare early-time convergence and long-time statistical behavior separately.

### 11.2 Live diagnostics

At minimum record simulation time, step count, seed, grid size, parameters, the three conserved masses $M_i$, total energy $E$, and their relative deviations from initialization (use a suitable nonzero reference scale for energy near zero). Evaluate kinetic energy from spectral derivatives or Fourier Parseval sums with correct FFT normalization, and local energy from the same decoder and NN as the evolution. Use $\Delta x\Delta y$ in sums. Avoid computing an inconsistent diagnostic energy by using a different decoder approximation or omitting $\mathcal W$.

Useful additional diagnostics:

- Separate kinetic and potential energy, maximum family densities, internal component populations, total momentum and maximum genome norm.
- Fraction of spectral power or kinetic energy near the highest resolved wave numbers, with the chosen band explicitly reported. Rising Nyquist-band occupation is a warning, not proof of continuum instability.
- Density-weighted spatial variation of decoded genes and of the normalized internal spinor. Exclude vacuum from normalized-state statistics or weight by density. A low variation can indicate uniform homogenization rather than coherent organisms.
- Empirical distribution of decoded genomes weighted by $n$; use histograms or low-dimensional projections computed for diagnostics only. A histogram is not a dynamical species assignment. Consider the distribution of actual phenotypes $G_{ij}$ evaluated at common probe inputs, since NN parameter representations may be degenerate.
- Structure size distribution, persistence, interactions, and parent–fragment similarity. If connected-component detection is used, it is post-processing only, never feedback into the PDE.

### 11.3 Suggested simulator interface

The main canvas should show the evolving 2D fields, with display modes that expose the model rather than merely making colorful turbulence:

- Three substrate densities in an RGB composite, with individual grayscale views and selectable normalization.
- Genome visualization, for example signed $A_{12},A_{13},A_{23}$ in RGB and a second view for the $B$ genes. Use a diverging color mapping with zero neutral, and fade to black or transparency in low-$n$ regions. Display the actual decoded genome, not the raw real part of a spinor entry.
- Interaction outputs $G_{12},G_{13},G_{23}$, the actual genetic contributions to $V_1,V_3$, and optionally total interaction energy density.
- Click a location to inspect densities, six genome coordinates, the three couplings, and optionally the three phases or the seven spinor component populations. The genome is meaningful only where the information-bearing density is non-negligible.

Controls: run/pause, one-step, reset with seed, time step, steps per frame, grid size, $L$, $d_i$, baseline nonlinearity coefficients, $\lambda$, and gain $\kappa$. Provide presets for the core and decoupled model, but no user controls that directly spawn organisms or change genomes mid-run in the default scientific mode. Export parameter sets and diagnostic time series as JSON/CSV. Visual display tone mapping must not feed back into numerical values.

## 12. Scientific experiments and criteria for success

The order of experiments matters. Do not jump immediately to long-running highly coupled turbulence and assume that any persistent blob is an organism.

### Stage 1 — Establish the baseline physics

Run $\lambda=0$ with the proposed initial conditions. Examine characteristic scales of the three fluids and confirm that condensation, dispersion, and localization look qualitatively different. Compare numerical resolution and monitor the high-frequency tail.

### Stage 2 — Fixed-genome control

For this control experiment only, choose a constant $\theta^*$ and replace $\theta(Z)$ in the energy by that external constant. Set $\boldsymbol b=0$ and omit its scalar normalization correction, because the prescribed genome has zero derivative with respect to $Z$. Keep the other density derivatives. This is a separate Hamiltonian model with no internal informational feedback. It tests whether given interaction laws can construct stable mixed-fluid structures and confine the intrinsically defocusing information-bearing family. Scan a few reproducible genomes within the admissible ball.

### Stage 3 — Dynamical Variant A

Restore the full derivative and smooth continuous internal textures. Compare with the fixed-genome and $\lambda=0$ controls. Does dynamically changing polarization enable structures that persist, maintain a distinctive phenotype, or reestablish it after disturbance? Compare $d_2$, $a_2$, $\lambda$ and $\kappa$ to explore timescales and interaction strength. In particular, too strong a genome torque may erase genetic memory faster than the substrate responds.

### Stage 4 — Heredity and physical propagation

Track identifiable localized mixed-fluid structures. Measure similarity between parent and fragment genomes, preferably with density weighting and a phenotype distance evaluated on common probe densities. Compare with random pairs and the background distribution. Test whether fragments recover an identifiable phenotype and physical structure after separation, and whether distinct genomes show systematically different persistence or propagation. A candidate organism is a coherent association of substrate and internal information, not a single spinor component.

A strong test is perturbation/recovery: perturb the substrate of a localized structure without directly changing its internal spinor orientation, and see whether the characteristic organization recovers. Compare to perturbations of the genome and to an otherwise identical fixed-genome control. These are experiments, not automatic mechanisms of the PDE.

### Stage 5 — Long-time behavior

Look for persistent populations of distinct internal states, turnover, lineage correlations, and adaptation under changed environmental parameters. The core model need not succeed. If all internal states rapidly mix, if long-lived objects are independent of decoded genes, or if the dominant scale shrinks with grid refinement, regard that as evidence against the current architecture and revise it before adding more mechanisms.

## 13. Optional extensions — not part of the core implementation

### 13.1 Slower or more protected internal dynamics

Variant A has no explicit separation between physical and genetic timescales. Because its decoder is phase sensitive, genome identity can change rapidly, even locally. The initial parameter scans may reveal this as the most serious failure mode. Adjusting $d_2$ affects both translation and spinor dispersion; adjusting $\lambda$ affects the mutual feedback and local internal torque. Neither is an independent mutation-rate control. Do not arbitrarily multiply only the internal chain-rule term by a small number while still claiming the same Hamiltonian. For more independent control, investigate a different Hamiltonian or symplectic structure, or additional local internal-state energy terms, and rederive all equations. Variant B is a simple control with density-only decoding and no local population transfer between spinor entries.

### 13.2 Larger neural networks and alternative physical families

Once the six-gene mechanism has been studied, H9 and H24 provide increasingly expressive context-dependent couplings. The underlying field model and local star exponential stay the same. A reduced two-family model can retain the cubic–quintic field and the defocusing spinor, with a different appropriately reduced network. A four-family model can add a linear or weakly nonlinear scalar field, for dispersion and radiation, and expand the interaction channels. These changes require explicit redefinition of $F$, genome count, and parameter presets; do not implicitly add a biological species.

### 13.3 Coherent amplification / conversion of substrate into information-bearing material

The core model conserves $M_2$. If differential growth cannot arise through redistribution and fragmentation, a possible physical extension is a phase-sensitive wave conversion. It is not a conventional reaction–diffusion growth law or an externally supplied fitness function.

For the merged three-family model, the two non-information-bearing scalar fields can act as the pump. Define fixed $\gamma\ge0$ and

$$R=\sqrt{(r_1+\rho_1)(r_3+\rho_3)},\qquad P=\gamma\frac{\psi_1\psi_3}{R},\qquad C=\sum_{j=0}^K Z_j^2.$$

Add to the local energy

$$\mathcal W_{\rm conv}=\operatorname{Re}(P\overline C).$$

Its derivatives add the following terms to the right-hand sides of the Schrödinger equations (in addition to the entire core model):

$$\begin{aligned}
 i\partial_t Z&=\text{core RHS}+P\overline Z,\\
 i\partial_t\psi_1&=\text{core RHS}+\frac{\gamma\overline\psi_3 C}{2R}-\frac{\psi_1}{2(r_1+\rho_1)}\mathcal W_{\rm conv},\\
 i\partial_t\psi_3&=\text{core RHS}+\frac{\gamma\overline\psi_1 C}{2R}-\frac{\psi_3}{2(r_3+\rho_3)}\mathcal W_{\rm conv}.
\end{aligned}$$

The local source in the spinor continuity equation is $2\operatorname{Im}(P\overline C)$, and each scalar loses material at rate $\operatorname{Im}(P\overline C)$, in addition to its transport. Thus the combined mass $M_1+M_2+M_3$ is conserved, as is the extended Hamiltonian for the continuous system. The separate scalar mass difference $M_1-M_3$ is also conserved. The pump is bounded ($|P|\le\gamma$). The underlying mechanism is resonant, phase-sensitive conversion; the genome affects the environment and therefore may affect the conversion indirectly.

For a single linearized local mode in a constant-pump rotating frame, $i\dot z=\delta z+P\overline z$ has an exponential growth rate $\sqrt{|P|^2-\delta^2}$ when $|P|> |\delta|$. That is a simplified illustration, not a predicted growth rate of the coupled spinor system. The conversion is reversible, may favor simple homogeneous resonances over structures, and generally does **not** preserve an arbitrary complex spinor orientation under amplification. It therefore does not automatically implement faithful genome copying. This is an important unresolved design issue; do not turn on the mechanism in the first simulation. Set $\gamma=0$ in the core.

The frozen-star local solver in §10 cannot directly integrate this extension: the conversion changes the family densities and couples the fields to their complex conjugates. A separate verified local nonlinear integrator for the enlarged system is needed. A high-accuracy CPU reference or implicit midpoint local update is a reasonable starting point; derive and test the conservation laws before deploying on the GPU.

### 13.4 Nonequilibrium environments

The core is an autonomous closed Hamiltonian system. It may settle statistically or lack a long-term source of usable energy. If needed, a future model could use large-scale physical forcing and radiation absorption to maintain nonequilibrium conditions. Such extensions should be explicitly identified as breaking the closed-system invariants, not smuggled into numerical stabilization. They are outside the current specification. The preference remains a local PDE with continuous physical fields, not biological resource-management machinery.

## 14. Codex implementation checklist

Build a working simulation in this order:

- [ ] Create a simple WebGL2 application with GPU float ping-pong buffers, shader compilation/error reporting, and a deterministic seeded initializer.
- [ ] Implement the nine-complex-field layout and verify the 2D FFT independently against CPU references.
- [ ] Implement the A6 decoder and analytic energy derivatives from §§4–7, with CPU reference tests.
- [ ] Implement the unitary frozen star update and the two-evaluation local midpoint predictor, then assemble the full split-step solver.
- [ ] Run mass, vacuum, derivative, decoupled and short-time convergence tests before claiming the simulation is correct.
- [ ] Add visualization modes, parameter controls, numerical diagnostics, reproducible reset and data export.
- [ ] Run the baseline/fixed-genome/dynamical-genome comparisons and examine physical scale versus grid scale.
- [ ] Keep experimental variants separate. Do not add a genome transport equation, genome-space mesh, fixed genomic families, evolutionary optimizer, random per-step mutation, artificial reproduction or nonlocal interactions to the core.

## 15. Background references

These are references for the physical and numerical ingredients, not publications establishing the proposed evolutionary model.

- Y. Kawaguchi and M. Ueda, *Spinor Bose–Einstein condensates*, Physics Reports 520 (2012), 253–381. [arXiv:1001.2072](https://arxiv.org/abs/1001.2072). Background for quantum fluids with internal spinor degrees of freedom.
- J. A. C. Weideman and B. M. Herbst, *Split-step methods for the solution of the nonlinear Schrödinger equation*, SIAM Journal on Numerical Analysis 23 (1986), 485–507. [DOI:10.1137/0723033](https://doi.org/10.1137/0723033). Background for Fourier split-step schemes; the specific state-dependent star-matrix midpoint update in this document is derived for this proposed model.
- Khronos, [WebGL EXT_color_buffer_float specification](https://registry.khronos.org/webgl/extensions/EXT_color_buffer_float/), and MDN, [EXT_color_buffer_float](https://developer.mozilla.org/en-US/docs/Web/API/EXT_color_buffer_float). Float rendering capability requirements for WebGL2.

## 16. Open questions and design status

The core model is completely specified as a local Hamiltonian PDE and has an explicit computational strategy. The architecture, fixed gains, and initial numerical parameters are exploratory choices made for tractability and interpretability, not empirically optimized results. The formulas have not been used here to run a full PDE simulation. No stability, global well-posedness, emergent reproduction or evolutionary outcome is guaranteed.

The main open question is whether internal wave states can support sufficiently robust informational memory while still varying and controlling their environment. The second is whether the resulting structures can propagate with that information intact rather than simply disperse or mix. These questions are the scientific purpose of the project, not details to be fixed by imposing an evolutionary algorithm.

### Algebraic sanity checks performed during specification

A small independent CPU double-precision check of the A6 local formulas was run on 100 seeded random nonzero nine-component complex states and random real-direction perturbations (complex perturbations interpreted as directions in the 18-dimensional real state space). Central finite differences of the local energy with step $10^{-6}$ agreed with the analytic directional derivatives to a maximum absolute discrepancy of approximately $4.9\times10^{-10}$. The frozen star update was also compared with a general matrix exponential on the same 100 states, at duration 0.3, with maximum absolute component discrepancy approximately $2.5\times10^{-16}$. These are checks of the local derivative and exponential formulas only; they do not validate the full midpoint/FFT integrator, WebGL2 code, long-time conservation, or the physical hypothesis.
