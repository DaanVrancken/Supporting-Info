using DrWatson
@quickactivate

include(srcdir("MeanFieldUtils.jl"))
using .MeanFieldUtils

using HubbardTN, TensorKit, LinearAlgebra

# --- Parameters ---
svalue     = 5.0            # Keeps eigenvalues in SVD larger than 10e-svalue
cell_width = 4              # Number of sites in the unit cell

# Intra-chain
t1 = -0.07369409 - 0.016802863387448404
t2 = -0.07845286 - 0.000642424811994547
U  =  3.5120933881588328
V1 =  1.4404735141272085
V2 =  0.7841393241653790
J1 =  0.0277948333268656
J2 =  0.0012679994185123

# Inter-chain
t1p = -0.01775021 - 0.00010722406781335862
V1p =  0.6748666737009643
J1p =  0.0007664237891740
J1_eff = 4*t1p^2 / (U - V1p) - J1p

t2p =  0.04180438 + 0.00014867391127206626
V2p =  0.5800917179363209
J2p =  0.0010595705373011
J2_eff = 4*t2p^2 / (U - V2p) - J2p

u  = Dict((1,1,1,1)=>U/abs(t1), 
          (1,2,2,1)=>V1/abs(t1), (2,1,1,2)=>V1/abs(t1), (1,3,3,1)=>V2/abs(t1), (3,1,1,3)=>V2/abs(t1),
          (1,2,1,2)=>J1/abs(t1), (2,1,2,1)=>J1/abs(t1), (1,1,2,2)=>J1/abs(t1), (2,2,1,1)=>J1/abs(t1),
          (1,3,1,3)=>J2/abs(t1), (3,1,3,1)=>J2/abs(t1), (1,1,3,3)=>J2/abs(t1), (3,3,1,1)=>J2/abs(t1),
        )

# Construct model
symm  = SymmetryConfig(U1Irrep, Trivial, cell_width, 1//1)
model = HubbardParams([0.0, t1/abs(t1), t2/abs(t1)], u)
Jp    = 4 * build_J_matrix2(cell_width, J1_eff/abs(t1), J2_eff/abs(t1))

all_seeds = initial_spins_set_nc(cell_width; m=0.5)

println("\nParameters")
println("----------")
println("t1 = $t1")
println("U  = $U")
println("V1 = $V1")
println("V2 = $V2")
println("J1 = $J1")
println("J2 = $J2\n")
println("J1⟂ = $J1_eff")
println("J2⟂ = $J2_eff\n")
println("svalue = $svalue")
println("cell_width = $cell_width")

println("\nEnergies in units of |t1|: $(abs(t1))")

# --- Run SCF ---
best_F = Inf
best_results = nothing

for (tag, s_init) in all_seeds
    println("\n>>> Testing Seed: $tag")
    calc0 = CalcConfig(symm, model, SpinMeanField(Jp, s_init))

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
    filename = savename("li2cuo2_ext", (t=t1, U=U, V=V1, Vn=V2, J=J1, Jn=J2, Jp=J1_eff, Jnp=J2_eff, init=:all, s=svalue), "jld2")
    filepath = datadir("sims_material", filename)
    save(filepath, best_results)
    println("Results saved to: ", filepath)
end