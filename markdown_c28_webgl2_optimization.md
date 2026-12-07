# simNLS — C28 WebGL2 performance optimization plan

## Scope

Optimize C28 in the current WebGL2 application, not WebGPU/CUDA. No changes to the Hamiltonian, neural decoder, initialization, defaults, UI meaning, timestep, spectral dispersion, or mathematical midpoint method by default. Keep other architectures working. Preserve current texture banks and public interfaces where practical. The user will perform simulation testing; do not turn this into an extensive validation project.

Reviewed public repo commit `399190b01b342111f95adfe70fcd44a92fb41f9f`: `spinor/gpu.js`, `spinor/shaders.js`, `spinor/c28-shaders.js`, `spinor/model.js`, `spinor/app.js`. The proposals below are source-based, not GPU benchmarks. Implement in stages; do not assume every proposed optimization will win on every driver.

## 1. Current cost and what to preserve

C28 has 31 complex fields, 16 RGBA32F layers; one bank at 256² occupies 16 MiB. `gpu.js::packed` executes a full-grid draw per MRT batch. With 4 draw buffers, there are 4 batches; with 8, 2. `shaders.js::packedPass` calls `prepare(at)` once per fragment per batch. For `local`, `prepare` loads all fields and computes the entire midpoint result, repeated for each batch even though each writes only its layers. With 8 midpoint iterations, `c28-shaders.js::midpointState` plus final rate uses 10 rate evaluations (1 predictor, 8 refinements, 1 final).

The FFT is radix-2, with a combined x/y bit reversal, then 16 butterfly passes at 256². One steady interior timestep has forward FFT (17 passes), kinetic phase (1), inverse FFT (17), and local step (1): 36 full-bank logical passes; 144 draws for MRT=4. Batch boundaries introduce extra half-step work; the code already merges consecutive interior half steps and retains the spectrum across batches. Do not undo those optimizations. Current FFT nominal texture traffic is roughly 1.56 GiB per interior step before cache effects: 32 butterfly passes × 3 × 16 MiB + 3 copy/phase passes × 2 × 16 MiB. It is not a measured DRAM bandwidth number.

## 2. Priority 0: inexpensive GPU timing and reporting

Expose optional per-stage timings (FFT/kinetic, local, render, diagnostics) using `EXT_disjoint_timer_query_webgl2` if supported. Non-overlapping queries; poll availability asynchronously; discard disjoint results. Never call finish or add synchronous waits for profiling. Do not query every step by default. Show measured steps/s and physical time/s (`dt*steps/s`), MRT count, and optional timing breakdown. Use CPU submit timing only as a separate fallback label, not as GPU execution time. Add a simple optional benchmark mode that suppresses display/diagnostics temporarily and counts completed batches, but no exhaustive benchmark suite.

## 3. Priority 1: fused radix-4 FFT stages

Target `solverShaders` and `SpinorGPU.butterflies` in `spinor/shaders.js` and `spinor/gpu.js`. Fuse two consecutive existing radix-2 stages into one fragment pass. Keep combined bit-reversal exactly as before. This is less risky than switching immediately to an entirely new FFT indexing convention. Maintain radix-2 fallback for an odd number of stages and for comparison. Support all currently allowed power-of-two grids and both axes.

For an axis, let h be the first stage's halfBlock. For output coordinate i, `base=floor(i/(4*h))*4*h`, `k=i%h`, `m=floor((i%(4*h))/h)`. Fetch four complex values a,b,c,d at axis locations `base+k+j*h`, j=0..3, retaining other coordinate and layer. Let `sigma=-1` forward, +1 inverse; `w=exp(i*sigma*2*pi*k/(2*h))`, `v=exp(i*sigma*2*pi*k/(4*h))`. The two original butterfly stages give:

```
p = a + w*b; q = a - w*b;
r = c + w*d; s = c - w*d;
y0 = p + v*r;
y2 = p - v*r;
y1 = q + (sigma*i)*v*s;
y3 = q - (sigma*i)*v*s;
```

Here `i` in `sigma*i` is the imaginary unit, not output coordinate. Select by m. Apply to both complex values packed in RGBA. Use the existing twiddle lookup (indices k*N/(2*h) and k*N/(4*h)); compute w from v² if faster, but prefer existing precision at first. Normalize only the final inverse stage of the final axis by N^-2, exactly once. Iterate `h*=4` when two stages remain; if only one remains, use existing radix-2 and `h*=2`. Handle final retained-spectrum inverse path identically.

At 256² this changes 16 butterflies per transform to 8, reducing interior full-bank pass count from 36 to 20. For MRT=4, 144 to 80 draws. Important: four fetches in a fused pass vs two in each of two old passes means nominal read traffic does not halve; intermediate writes and draw calls halve. Actual gain is hardware dependent. The combined bit reversal and kinetic phase remain unchanged initially. Optional second stage of optimization: fuse phase multiplication with inverse bit reversal or last forward butterfly, only if retained spectrum and diagnostics still represent the correct post-kinetic state. Avoid complicated radix-8/16 until radix-4 is measured.

## 4. Priority 2: eliminate avoidable rendering and diagnostic overhead

### Cheap visualization paths

In `shaders.js::display` around line 361, `coefficients(loadWave(...))` is called before density and genetic views. C28's coefficient function evaluates the NN and backpropagation even when outputs are not needed (driver may eliminate some work, do not depend on it). Add explicit early paths / specialized programs:

* Density RGB and individual densities: load wave/densities only. For scalar-only density views fetch only appropriate layer if convenient.
* Individual gene: read Z0 and Zk plus n (all Z layers), use same normalized decoder; no NN.
* Genetic RGB: decode all 28 genes, use precomputed constant cosine projection weights (same color formula, sensitivity, smoothstep density mask). Avoid per-fragment cos of fixed indices if compiler doesn't fold them. No NN/backprop.
* Phase, neighbor variation, coherence: only necessary field reads; preserve masking and output exactly.
* Couplings: forward NN only where no derivatives needed. Potential/energy views retain full required calculations. C28 modes added by shader injection must remain valid; prefer explicit C28 display generator or stable helpers over brittle string replacement.

For display resolution larger than simulation resolution, optionally render the expensive physical-color computation at grid resolution into a texture, then upscale using nearest sampling matching the old cell rendering. Handle viewport mapping and any visual overlays. Do not change displayed numerical meanings.

### Diagnostics

`gpu.js::reduceDiagnostic` does a full-grid first pass, 8 reductions at 256², and synchronous `readPixels`. C28 `diagnostics` runs physical, spectral, transfer, residual, activity reductions, and updates previous density. `app.js::frame` samples about every 1250ms and invokes inspection. These are not inside every C28 step; avoid exaggerating their cost. Nonetheless:

* Combine diagnostics that share field/coefficient evaluation into MRT outputs when practical. Use reduction with component-wise sum/max as appropriate; never sum midpoint residual maxima. Keep physical energy, masses, source signs, coherence, hidden mass and density change semantics. Residual diagnostic is a hypothetical local step evaluated on the sampled state, not the actual last-step residual; preserve label or explicitly distinguish a new actual-step metric.
* Optional use 4×4 reduction tiles (16 reads per output) to reduce pass count; handle final 2×2 or odd levels correctly, preserve sums and max. Float accumulation order can differ.
* Read multiple reduced results via asynchronous PIXEL_PACK_BUFFER + fence where supported, poll on future frames, label with sampled step, and avoid reusing resources before queued operations complete. Otherwise keep current synchronous path. Never mark stale diagnostics as current. Keep previous-density reference updated in sample order, not at every rendered frame.
* Inspector: pack required selected-cell fields into one small 2D output and read once rather than a separate `readPixels` per layer. Preserve full inspector values and export; defer full checkpoint download readback until explicitly requested. Do not alter inspector selection semantics.
* Offer adjustable sampling cadence and rendering cadence; default remains existing cadence unless user opts in. Do not render every batch if display rate is already sufficient; use existing fence scheduling. Preserve pause/reset/step behavior.

## 5. Priority 3: reduce nonlinear computation while preserving midpoint semantics

### A. Optimize the fused local rate

Keep the current fast architecture of computing all iterations in one shader invocation, avoiding intermediate global memory. `c28-shaders.js::rate` builds Local coefficients and Wave rates. Generate a dedicated C28 local-rate shader using only fields needed by evolution (omit diagnostic-only outputs, source calculations, energy, display quantities; compiler may already remove these, profile). Share reductions over Z for n, B and DZ in one loop where possible; use exact existing frequency constants, preserve normalized decoder and derivatives. Reuse common denominators and q slopes. Precompute uniform NN scales and fixed frequency factors on CPU or compile-time; unroll tiny NN loops (3 hidden, 4 output) if driver benefits, avoid indiscriminate unrolling of 29-component loops that increases register pressure. Keep highp/float32; no FP16 approximations or fast-math substitutions that materially change dynamics. Do not remove any reciprocal derivative. Compare performance of generated explicit scalar/vec operations vs arrays, as register spills may dominate. Use specialization for fixed/dynamic only if useful; do not alter fixed-genome physics.

### B. Optional adaptive midpoint iteration (opt-in)

Current GPU local update: `mid=U+h/2*f(U)`; repeat `mid=U+h/2*f(mid)` exactly midpointIterations times; final `U'=U+h*f(mid)`. Preserve this as default and fallback. Add optional convergence mode with max iterations equal to configured cap and user tolerance (initial exploratory relative tolerance 1e-6 to 1e-5, float32). For each candidate evaluate `f(mid)`, compute `next=U+h/2*f(mid)`, and scaled residual `||next-mid||/max(1,||U||)`. If accepted, reuse that rate for `U'=U+h*f(mid)` (not rate from another midpoint). If not accepted, advance mid and repeat. At cap, preserve configured fixed iteration result or flag failure explicitly; no silent claim of convergence. Norm includes all 31 complex fields. Avoid additional full-grid readback per timestep. If using an actual-step failure flag, retain max/failure on GPU and expose in regular diagnostics; if extra MRT/bank costs overwhelm gains, keep fixed iteration mode. Adaptive termination can suffer SIMD divergence; measure before enabling by default. User can also manually lower midpointIterations and monitor energy/mass. This changes numerical approximation, not underlying PDE, and should remain opt-in.

### C. Alternative coefficient-cache layout (experimental; do not assume faster)

MRT batching repeats local computation, but splitting each of 8 midpoint iterations into global texture passes may be worse. Do NOT implement per-iteration cache as the default. Consider a hybrid that computes the complete midpoint once per coefficient-output batch, caches enough final information, then emits field updates cheaply. A mere cache of final `alpha,gamma,P,B,T,V1,V3` is insufficient: final update depends on the midpoint wavefunction too. To avoid materializing it, exploit the identity `U'=2*mid-U` only for an exactly converged implicit midpoint; using this with finite iteration changes the existing numerical map and is not acceptable as a silent replacement. A correct experiment must store the final midpoint plus coefficients (or directly store final outputs), or redesign the numerical solve. Since 28 gamma values and 62 midpoint real values exceed typical MRT capacity, this may not actually remove duplication.

A more plausible optional path is a **coefficient-only fixed-point iteration using a frozen real-linear rate solve**. Given midpoint coefficients, the rate is real-linear in the 31 complex components (diagonal + star coupling + pair conjugation, and 2 scalar mixing). One could solve `(I-h*A(mid)/2) mid_new=U` analytically blockwise (2×2 real blocks plus a small Schur complement for Z0 and scalar pair). This is a different fixed-point iteration for the same implicit equation; it may converge faster but is mathematically and numerically more involved. Defer unless profiling shows local is dominant after simpler changes. No requirement to implement this in the first optimization pass.

### D. Avoid uniform/draw overhead

`gpu.js::packed` repeats program selection, uniform setup and bindings for every output group. Groups with identical `count` share a program and setup except `baseLayer` and framebuffer. Bind source and invariant uniforms once per contiguous same-program group, update only baseLayer/FBO for each draw. Cache stable physics uniforms per program/settings revision and duration separately. Watch texture unit state and program-specific uniforms. Use existing MAX_DRAW_BUFFERS/MAX_COLOR_ATTACHMENTS limits, not hardcoded 4. Avoid allocation of temporary arrays inside hot loops where straightforward. This is a CPU-side improvement; not a substitute for GPU profiling.

## 6. Priority 4: optional deeper FFT and layout optimizations

Only after measuring above, consider tiled 2D atlas or packed MRT variants to improve access locality, specialized C28 kinetic shader with precomputed phase textures, and combining FFT permutation/phase passes. Current `phaseTexture` already caches phases; do not recreate every step. Atlas storage alone cannot magically write 16 RGBA outputs in one fragment, and may make local reads worse. Retain the current implementation unless there is a measured benefit. Keep FP32 fields. Do not replace FFT with finite differences in this task; that changes spatial discretization and timestep constraints.

## 7. Deliverable and implementation order

1. Add optional stage timings and physical throughput reporting.
2. Implement fused radix-4 FFT with radix-2 fallback; keep the default optimized path only if basic checks pass.
3. Implement cheap display branches and remove repeated uniform setup.
4. Improve diagnostic/inspection readbacks where feasible without destabilizing UI.
5. Optimize fused C28 local shader; optional adaptive midpoint control with unchanged default fixed iterations.
6. Consider deeper local/cache/layout changes only if timings justify them.

Expected impact: radix-4 halves butterfly pass count, not total runtime; local optimization and render/diagnostic changes can add gains. A 1.5–3× overall improvement is an aspirational engineering target, not a measured or guaranteed outcome. At high MRT count, local duplication is less severe; at low MRT count, local work may dominate. GPU driver, register pressure and memory caching determine real results. Do not claim a speedup without measurements.

## 8. Minimal checks only

Keep the change buildable and verify shader compilation and a short finite run. A quick forward/inverse FFT round-trip and one existing C28 comparison are useful if easy, especially to catch wrong fused indexing or inverse normalization. Check no obvious regression in mass/energy display and settings import. No extensive test suites, parameter sweeps, or long simulations; the user will handle those. Preserve old path behind a simple switch for comparison. Do not change C28 defaults or architecture equations. No WebGPU conversion or CUDA server in this task.
