# SpinMF

This code base is using the [Julia Language](https://julialang.org/) and
[DrWatson](https://juliadynamics.github.io/DrWatson.jl/stable/)
to make a reproducible scientific project named
> SpinMF

It is authored by Daan Vrancken.

To (locally) reproduce this project, do the following:

0. Download this code base.
1. Open a Julia console and do:
   ```julia
   julia> using Pkg
   julia> Pkg.add("DrWatson") # install globally, for using `quickactivate`
   julia> Pkg.activate("path/to/this/project")
   julia> Pkg.instantiate()
   ```
   This will install all necessary packages for you to be able to run the scripts and
   everything should work out of the box, including correctly finding local paths.

   You may notice that most scripts start with the commands:
   ```julia
   using DrWatson
   @quickactivate "SpinMF"
   ```
   which auto-activate the project and enable local path handling from DrWatson.
2. The file ```/src/MeanFieldUtils.jl``` contains helper functions which implement
   the self-consistent loop for finding the mean-field spin configuration of coupled
   Hubbard chains. Run the scripts in the folder ```scripts``` with the required input
   arguments (as explained in those files) to reproduce the results of the paper.
   Specifically, the data points of the phase diagram (```phasediagram.jl```), the points
   along the three different paths (```paths.jl```), and the model of the quasi-1D 
   material ```Li2CuO2.jl```. The folder ```postproc``` contains the plotting scripts for
   figure 2.
