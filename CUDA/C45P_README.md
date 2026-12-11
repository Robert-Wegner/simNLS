C45-P viewer compatibility update

Extract this ZIP at the simNLS repository root, replacing CUDA/visualizations.py. Restart viewer/server.py and rescan. The updated module also supports earlier C28, C34, C36 and C36-P formats. C45-P recordings are baked RGB only; their modes and contrast are fixed when recorded. No raw fields or numerical coefficients can be reconstructed from them. Use the existing selective-format viewer (the version used for C36-P).

The notebook is self-contained and is the only file needed on the GPU instance. This ZIP is for the local viewer and also provides standalone solver source and host-warp test for reference. It does not modify browser simulation code.
