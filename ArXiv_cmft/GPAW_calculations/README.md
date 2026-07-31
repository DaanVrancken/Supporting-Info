# GPAW_calculations

This folder contains the input scripts for geometry relaxation and band-structure 
calculations for the material Li<sub>2</sub>CuO<sub>2</sub>. The codebase for 
performing cRPA calculations with GPAW calculations will be made available in an 
upcoming publication.

## Optimization
Contains input files for geometry optimization.

## Band_structure
The script `dft.py` is used to compute the ground state. Run it with the input 
arguments described in the file. Subsequently, `bands.py` can be run 
to compute and plot the band structure.