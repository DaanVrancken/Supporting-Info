using DrWatson
@quickactivate

include(srcdir("MeanFieldUtils.jl"))
using .MeanFieldUtils

using HubbardTN, TensorKit, MPSKit

# --- Parameters ---
length(ARGS) >= 4 || error("Usage: julia script.jl <U> <svalue> <path> <r>")

U_val     = parse(Float64, ARGS[1])                     # value of U/t
svalue    = parse(Float64, ARGS[2])                     # Keeps eigenvalues in SVD larger than 10e-svalue
cell_width = 8                                          # Number of sites in the unit cell
path      = parse(Int64, ARGS[3])                       # Path 1, 2, or 3 from figure 1
# Which point along the path: 1,...,10 or "all"
ARGS[4]=="all" ? rs=collect(range(0,1,11)) : rs=[(parse(Float64, ARGS[4]))/10]

# --- Construct model ---
symm       = SymmetryConfig(U1Irrep, Trivial, cell_width, 1//1)
model      = HubbardParams([0.0, 1.0], [U_val])

start_end_points = Dict(
            (20.0, 1) => ([0.25, 0.25], [0.35, 0.05]), 
            (20.0, 2) => ([0.34, 0.7], [0.5, 0.7]),
            (20.0, 3) => ([0.85, 0.18], [0.85, 0.30])
        )
start, stop = start_end_points[(U_val, path)]

all_seeds = Dict(
    :afm         => fix_spin_gauge(initial_spins_nc(cell_width, :afm)),
    :fm          => fix_spin_gauge(initial_spins_nc(cell_width, :fm)),
    :spiralxz3d2 => fix_spin_gauge(initial_spins_nc(cell_width, :spiralxz; q=2π/3)),
    :sp4   => fix_spin_gauge(initial_spins_nc(cell_width, :spiralxz; q=π/2)),
    :spiralxz3   => fix_spin_gauge(initial_spins_nc(cell_width, :spiralxz; q=π/3)),
    :sp8   => fix_spin_gauge(initial_spins_nc(cell_width, :spiralxz; q=π/4)),
    :spiralxz8   => fix_spin_gauge(initial_spins_nc(cell_width, :spiralxz; q=π/8))
)

if length(ARGS) > 4
    init_tag = Symbol(ARGS[5])
    all_seeds = Dict(init_tag => all_seeds[init_tag])
end

# --- Run SCF ---
for r in rs
    j1 = start[1]*(1-r) + stop[1]*r
    j2 = start[2]*(1-r) + stop[2]*r
    J = build_J_matrix(cell_width, j1, j2)
    println("\nSTEP r=$r: j=$j1 and j'=$j2")

    for (tag, s_init) in all_seeds
        filename = savename((U=U_val, path=path, j1=j1, j2=j2, init=tag, s=svalue), "jld2")
        filepath = datadir("sims_paths", filename)

        if isfile(filepath)
            println("File already exists: ", filepath)
            d = load(filepath)
            psi = d["psi"]
            S = real(first(entropy(psi)))
            ξ = correlation_length(psi)
            println("S = $S\nξ = $ξ")
            continue
        end

        println("\n>>> Testing Seed: $tag")
        calc0 = CalcConfig(symm, model, SpinMeanField(J, s_init))

        res = run_scf_nc(calc0; max_iter=200, α=0.3, tol=1e-5, svalue=svalue)
        
        if res["converged"]
            save(filepath, res)
            println("Results saved to: ", filepath)
        end
    end
end