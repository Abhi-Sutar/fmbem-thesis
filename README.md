# Fast Multipole BEM for Finite Periodic Structures

Master's thesis, M.Sc. Computational Science and Engineering, TU Munich (graded 1.0).
PDF: build/main.pdf

A from-scratch FMM-accelerated boundary element solver for 3D exterior Helmholtz
scattering (sound-hard), written in C++ on top of deal.II.

Highlights
- Burton-Miller formulation to remove fictitious-frequency non-uniqueness
  (validated over 100 to 3000 Hz)
- Adaptive octree with Morton (Z-order) encoding
- P2M, M2M, M2L, L2L translation operators from spherical harmonics
- M2L cache: 316 unique matrices per level via octree symmetry
- Matrix-free GMRES on a real 2N wrapper of the complex system,
  block-Jacobi near-field preconditioner
- OpenMP: collapse(3) on the M2L grid, dynamic scheduling, SIMD inner loops

Results (grid of 1 to 169 rigid spheres, plane wave)
- Measured log-log slope 1.13 for FMM vs 2.62 for dense BEM
- 1.06% surface L2 error against the analytical single-sphere solution
- 169 spheres: 16,000 s dense single-threaded vs 900 s FMM on 24 threads
  (combined algorithm + parallel effect)

Limitations: spherical-harmonic expansions degrade at high frequency; flat
panels only; shared memory only (no MPI).

This repository contains the thesis LaTeX source (based on the TUM-Dev thesis
template).
