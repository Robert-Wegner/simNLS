# simNLS recording viewer (C28 / C34 / C36)

The viewer supports legacy raw/shuffled raw and fixed DensityRGB recordings, plus the new selective visualization format. It reads ZIP archives or individual extracted block folders under `viewer/data/`; no extraction is needed. Duplicate copies of a frame are deduplicated by run ID and timestep. It never writes to the data folder except to create it if missing.

## Run (Windows PowerShell)

From the repository root:

```powershell
python -m pip install numpy
cd viewer
python server.py
```

Open http://127.0.0.1:8765/ in your browser. To use a different dataset directory or port, pass `--data PATH` or `--port 8766`. Keep `../CUDA/visualizations.py` next to the viewer directory, as both the recorder and viewer import this shared catalog. Restart the server after updating files and refresh the browser with Ctrl+F5.

Use Rescan blocks and select a run. The mode menu indicates unavailable modes and fixed RGB images; controls are disabled when they cannot change the image. Numerical modes use the recorded data and available forward dependencies. All normal playback, stepping, loop, time seek, zoom, panning, inspector, resize and fullscreen controls remain. The status does not alternate between Loading and Ready. The browser uses WebGL2 for viewport display; diagnostic evaluation is now shared NumPy code on the local server. Raw-state and complex derived modes may be slower than the previous C28 GPU shader; small fixed RGB recordings are served directly. The point inspector displays available numeric diagnostics, decoded genes and exact raw complex fields only where recorded or derivable.

Hidden neuron activations RGB (`hiddenRGB`) uses a fixed signed-to-color mapping for the three post-tanh activations. It is available for stored RGB, stored numerical `hiddenActivations`, or sufficient network input data (including old full-field archives). Point inspection shows numerical activations when derivable; RGB alone supplies only color bytes.

See `../CUDA/VISUALIZATIONS.md` for the complete recording settings, storage estimates, file format, mathematical definitions and validation limitations. Existing `viewer/data/` is not part of this update and must not be overwritten. Keep it gitignored.

## C36
The new CUDA C36 (canonical conversion) is distinct from the older browser transport model. Its raw archives contain 39 complex fields, and `couplings` contains six channels: G12, G13, G23, C12, C13, C23. New views include conversionRGB, individual C12/C13/C23, collectivePhase, referenceFraction and conjugateMagnitude. The old frequency shift and Gc are unavailable for C36. `referenceFraction` measures |Z0|²/n; a dark region at substantial genomic density warns of the experimental decoder singularity.

## C36-P

C36-P (`c36p`) is the reference-free population-encoded variant. The new viewer recognizes its raw, selective and RGB archives without modifying existing runs. `phaseCoherence` shows |Q|/sqrt(n), `populationConcentration` shows normalized population purity, and `collectivePhase` shows arg Q. ConversionRGB and net sources use the new amplitude Q. Canonical C36 files retain their previous definitions. See `../CUDA/C36P_README.md` for the model and limitations.
