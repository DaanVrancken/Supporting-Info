using DrWatson
@quickactivate

include(srcdir("MeanFieldUtils.jl"))
using .MeanFieldUtils

using HubbardTN, TensorKit

# --- Parameters ---
length(ARGS) == 4 || error("Usage: julia script.jl <U> <j1> <j2> <init_tag>")

U_val     = parse(Float64, ARGS[1])         # value of U/t
j1        = parse(Float64, ARGS[2])         # value of J⟂
j2        = parse(Float64, ARGS[3])         # value of J'⟂
spins_tag = Symbol(ARGS[4])                 # initial guess spin state: :afm, :fm, :random, :spiral, :zero, or :all
period    = π/2                             # period of spiral (irrelevant for other initial guesses)
svalue     = 5.0                            # Keeps eigenvalues in SVD larger than 10e-svalue
cell_width = 8                              # Number of sites in the unit cell

# --- Construct model ---
symm  = SymmetryConfig(U1Irrep, Trivial, cell_width, 1//1)
model = HubbardParams([0.0, 1.0], [U_val])
J     = build_J_matrix(cell_width, j1, j2)

if spins_tag == :all
    all_seeds = initial_spins_set_nc(cell_width; m=0.5)
else
    all_seeds = Dict(spins_tag => fix_spin_gauge(initial_spins_nc(cell_width, spins_tag; m=0.5, q=period)))
end

# --- Run SCF ---
best_F = Inf
best_results = nothing

for (tag, s_init) in all_seeds
    println("\n>>> Testing Seed: $tag")
    calc0 = CalcConfig(symm, model, SpinMeanField(J, s_init))

    res = run_scf_nc(calc0; max_iter=200, α=0.3, tol=1e-5, svalue=svalue)
    
    # Check if this is the lowest Free Energy found so far
    if res["converged"] && res["F"]<best_F
        global best_F = res["F"]
        global best_results = res
        println("!!! New Global Minimum Found: F = ", best_F)
    end
end

# --- Save ---
if best_results !== nothing
    filename = savename("pd", (U=U_val, j1=j1, j2=j2, init=spins_tag, s=svalue), "jld2")
    filepath = datadir("sims_phasediagram", filename)
    save(filepath, best_results)
    println("Results saved to: ", filepath)
end