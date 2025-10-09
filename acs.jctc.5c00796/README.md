# Table of contents
This GitHub repository contains the input and raw output data accompanying the manuscript

**Quantitative description of strongly correlated materials by combining downfolding techniques and tensor networks**

by Daan Vrancken, Simon Ganne, Daan Verraes, Tom Braeckevelt, Lukas Devos, Laurens Vanderstraeten, Jutho Haegeman, and Veronique Van Speybroeck.

It was published in the [Journal of Chemical Theory and Computation](https://pubs.acs.org/doi/10.1021/acs.jctc.5c00796).

The data presented here is licensed under the CC BY-SA 4.0 international license, a copy of which can be found [here](https://creativecommons.org/licenses/by-sa/4.0/). Under this license, you can copy and redistribute the material in any medium or format as long as you give appropriate credit, provide a link to the license, and indicate if changes were made.

Additional information concerning the data is available upon request from the authors.

## HubbardMPS
This directory contains a Julia project for the tensor network calculations of one-dimensional Hubbard models. A version of the code base under active development can be found in the repository [HubbardTN.jl](https://github.com/DaanVrancken/HubbardTN.jl).

## PySCF_calculations
This directory contains the code used for downfolding the materials trans-polyacetylene and polythiophene.

## VASP_calculations
This directory contains the VASP input files for the structure optimizations, hybrid functional calculations for trans-polyacetylene, and the downfolding procedure of Sr<sub>2</sub>CuO<sub>3</sub>. In the calculations, version 6.4.2 has been used.
