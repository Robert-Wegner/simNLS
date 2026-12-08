# simNLS C28 recording viewer

A read-only local viewer for the `simnls-c28-raw-block-v1` output of `C28_CUDA_runner.ipynb` / `c28_cuda_engine.py`. No CUDA, NumPy, npm, or build step on your viewing device. Python 3.9+ (standard library) and a WebGL2-capable browser are required.

## Install and start

Copy these files into `simNLS/viewer/`. Run from that directory:

```sh
python server.py
```

On Windows, `py server.py` also works; on macOS/Linux, use `python3 server.py` if `python` is unavailable. Open **http://127.0.0.1:8765/** on the same device. Keep the terminal open; Ctrl+C stops the server. It listens only on loopback, not the public internet. No internet connection is necessary.

The server creates a `data` directory automatically. Put one or more original `block_*.zip` files or extracted block directories in it, or use `python server.py --data /path/to/recordings --port 8765` to choose another folder. The server scans recursively, groups by run ID, sorts by integer simulation step, and deduplicates matching steps (prefers extracted files). Distinct runs are separate in the run selector, not silently concatenated. For each extracted block keep its own manifest and `.bin` files together; never extract multiple blocks into the same directory because `manifest.json` will be overwritten.

```
viewer/
  server.py
  index.html
  viewer.js
  shaders.js
  style.css
  README.md
  data/
    run1/
      block_000000/manifest.json
      block_000000/frame_000000000000.bin
      block_000000/frame_000000000100.bin
      block_000001.zip
```

Use **Rescan blocks** after adding more data. No changes are made to your recordings. If there are missing frames or inconsistent run settings, check Catalog warnings. ZIPs are decompressed on demand; extracted data can be faster to seek.

## Controls

- Play forward or backward, pause, single-step, seek by frame or physical simulation time, jump to first/last, set playback FPS, loop. FPS is a target; actual playback can be limited by disk, decompression or GPU upload. No interpolated simulation frames, no time evolution, no frame skipping by the playback scheduler. Reverse means viewing recorded frames in reverse order, not solving the PDE backwards.
- Scroll to zoom around the cursor; drag to pan; click to select a grid point. A selected point stays at the same Eulerian coordinate as time changes (not automatic cell tracking). Double-click zoom, reset, fullscreen, height slider or drag lower-right viewport edge. Aspect ratio is preserved.
- Keyboard: Space toggles playback, Left/Right step, Home/End jump (when not editing an input). The view has +x right and +y up, with row zero at the bottom, as in the original GPU viewer.
- Change the visualization while paused or playing; adjustable exposure, tone, gene/component selection, genome sensitivity and density visibility. Optional smoothing only affects the displayed RGB, not numerical data.
- Inspector: exact stored float32 real/imaginary values (formatted for display), decoded genes, local densities, alignment, NN outputs, mixing coefficient, signed conversion and approximate currents. Frame-level mass and relative mass drift come from the manifest. The settings JSON is shown for reference.

## Data layout and physics

The server reads `manifest.json`, validates `[31,N,N,2]`, `<f4`, C order and exact byte length. It serves the encoded payload. The browser reverses the `f32-byte-shuffle-4` encoding when present; `raw-f32` is supported directly. ZIP decompression alone does NOT reverse the byte shuffle. The field order is `psi1`, `Z0` through `Z28`, `psi3`, with real and imaginary adjacent. This is the actual engine format, not a pixel format. Float32 raw data are uploaded as RG32F textures, one layer per field. GPU shaders reconstruct the color image at grid resolution into an RGBA8 display-only texture. Zooming/panning does not rerun the NN. The browser keeps a bounded recently-used decoded frame cache (up to five, target 160 MiB), and prefetches the next frame. One frame itself can exceed that target at large grids, and GPU/CPU temporary buffers are additional.

The equations follow `spinor/model.js`, `c28-shaders.js`, `h30-shaders.js` and `shaders.js` of simNLS, source commit `57bc4057483d840d21bde38bf715519e22e7cc61`. Fixed-genome runs use the fixed NN genes for interactions while displaying actual decoded spinor genes. The viewer includes the simNLS genome projection, density and coupling color laws, signed scalar and pair transfer, individual genes, phases, alignment, overlap, genetic potentials and additional net conversion/current views. Current views are **periodic centered finite differences**, not exact spectral gradients; they can be inaccurate for high-wavenumber structure. Positive pair A/B means mass moves into genome; positive scalar transfer means 3→1. Net sources: Γ1 = scalar − A, Γ2 = A+B, Γ3 = −scalar − B. Colors are not unique genotypes. Some new views and default exposures differ from original simNLS. No spectral energy diagnostic, cell segmentation, tracking, movie export, or editing of the simulation in this first version.

## Verification

Python syntax and JavaScript syntax checked. Tested the HTTP catalog and frame endpoints against blocks generated with the actual engine's `write_block`, including an extracted shuffled block and an unshuffled ZIP; all four decoded frames matched byte-for-byte. Both GLSL ES 3.00 programs compiled and linked via Mesa software OpenGL ES 3. Browser navigation and WebGL2 are restricted in the authoring environment, so full browser UI playback and real-device GPU performance have not yet been verified. No changes to the existing simNLS repository or solver are required.
