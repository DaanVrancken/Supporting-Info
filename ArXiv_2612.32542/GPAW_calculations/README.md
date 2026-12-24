# GPAW_calculations

This folder contains the input scripts for geometry relaxation and band-structure
calculations for the material Li<sub>2</sub>CuO<sub>2</sub>. We used GPAW v24.11.0. 
The codebase for performing cRPA calculations with GPAW is available upon request.

## Optimization
Contains input files for geometry optimization.

## Band_structure
Run the scripts in this folder, with the structure in `POSCAR`.

1. Ground state: `python dft.py <nkx> <nky> <nkz> <ecut> <bands> <spinpol>`
   (k-points per direction, plane-wave cutoff in eV, number of bands, `True`/`False`),
   e.g. `python dft.py 11 13 5 1000 192 False`. This writes `energies.gpw` and
   `energies_ED.gpw` (after full diagonalization).
2. Bands: `python compute_bands.py --gpw energies_ED.gpw --structure POSCAR`
   computes the bands along the high-symmetry path and saves them to `bands.npz`.
3. Figure: `python plot_bands_dos.py --gpw energies.gpw --bands bands.npz`
   plots the bands and projected DOS. The Wannier bands are shown if they are
   present in `bands.npz`; see `compute_bands.py --help`.
